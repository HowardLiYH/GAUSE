"""Directions for exactly one inherited, globally clipped SGD commit."""
import numpy as np

RULES = ('sgd', 'replay', 'agem')


def direction(current, memory, rule):
    if rule not in RULES:
        raise ValueError(rule)
    g = np.asarray(current, dtype=float)
    if not np.isfinite(g).all():
        raise ValueError('Nonfinite current gradient')
    info = dict(has_memory=memory is not None, conflict=False, projected=False,
                memory_zero=False, memory_near_zero=False, memory_norm=0.,
                dot=0., cosine=0., constraint=0.)
    if memory is None:
        return g.copy(), info
    m = np.asarray(memory, dtype=float)
    if m.shape != g.shape or not np.isfinite(m).all():
        raise ValueError('Invalid memory gradient')
    # Normalize before taking a squared norm: do not add an epsilon to m.m,
    # which would leave a negative residual for an active constraint.
    scale = float(np.max(np.abs(m)))
    if scale == 0:
        info['memory_zero'] = True
        return (.5 * g if rule == 'replay' else g.copy()), info
    unit = m / scale
    unit /= np.linalg.norm(unit)
    mn = scale * float(np.linalg.norm(m / scale))
    dot_unit = float(g @ unit)
    gn = float(np.linalg.norm(g))
    info.update(memory_norm=mn, memory_near_zero=mn < 1e-12,
                dot=dot_unit * mn, cosine=dot_unit / gn if gn else 0.,
                conflict=dot_unit < 0.)
    if rule == 'replay':
        result = .5 * g + .5 * m
    elif rule == 'agem' and dot_unit < 0:
        result = g - dot_unit * unit
        info['projected'] = True
    else:
        result = g.copy()
    info['constraint'] = float(result @ unit)
    return result, info


def clip(direction_, limit):
    v = direction_.copy()
    norm = float(np.linalg.norm(v))
    if norm > limit:
        v *= limit / norm
    return v, norm, norm > limit

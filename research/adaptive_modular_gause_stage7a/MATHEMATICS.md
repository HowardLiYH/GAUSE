# Composition, initialization and restricted gradients

These are specifications/derivations, not neural experiment results. The main scale issue is simple: two independently width-normalized outputs would add twice the intended variance. Instead, split a width-16 predictor into two halves and add those halves. A separate fixed monolith gain also matches expected parameter sensitivity without changing its function class.

## One common initialization pool

For each initialization seed, use the exact two existing `initialize(seed,'homogeneous',identity=i)` streams for i=0,1 in [neural_pilot/core.py](../neural_pilot/core.py). Their random domains are 100 and 101. Both are all-tanh width-16 networks. Independently sampled entries satisfy

$$
W_{ab}\sim N(0,2/(12+16))=N(0,1/14),\qquad
b_a=0,\qquad v_a\sim N(0,1/16).
$$

Preserve W-then-v draw order and both complete streams; do not redraw a width-8 model using a different initializer. Define a canonical pool of 32 units by concatenating expert 0 then expert 1. B/E/F retain the original two parameter vectors. C/D split each original expert's unpacked W rows, b and v into consecutive halves: modules 0/1 from expert 0, 2/3 from expert 1. Repack each module W,b,v; slicing the original flat vector into equal pieces would be wrong.

A concatenates all 32 W rows, b and v, then uses a fixed forward multiplier $c_A=1/\sqrt2$. All other architectures use $c=1$. This is an explicit parameterization choice, not a trained head or learning-rate sweep. The common hidden initialization is the inherited width-16 scale even for widths 8 and 32. No environment seed, component direction or family identity influences the pool or initial route.

Thus initially C's path (0,1) and D's path (0,1) equal expert 0 as mathematical functions; C's (2,3) equals expert 1. C/D's first learning path has the same 16 units and gradients as expert 0 before interference/protection occurs. Different summation grouping can produce floating-point differences; no byte-identical cross-architecture prefix is claimed. A trains 32 active units and is not an identical acquisition control. All arms still receive the same 100 prefix batches and paired streams.

## Why these scales match

Fix an input x, independent of initialized weights. For one hidden unit write $\phi=\tanh(w^Tx)$, with $q(x)=E[\phi^2]$. For an H-unit path write $F_H=c_H\sum_{a=1}^{H}v_a\phi_a$. Each v is independent, centered and has variance 1/16; different units are independent. Therefore cross terms vanish:

$$
E[F_H]=0,\qquad
\operatorname{Var}(F_H\mid x)
=c_H^2\sum_{a=1}^{H} E[v_a^2]E[\phi_a^2]
=c_H^2 H q(x)/16.
$$

Every sparse complete route has H=16,c=1, giving variance q(x). A has H=32,c=1/√2, also giving q(x). An individual width-8 contribution has variance q(x)/2, as intended for an additive half. Ordinary width-8 output scaling would instead give each half q(x), hence a doubled variance after addition.

Matching output variance alone does not necessarily match gradients with respect to the *stored parameters*. Here it also matches the expected squared Jacobian norm. With $\theta=(W,b,v)$, differentiation gives

$$
\frac{\partial F}{\partial v_a}=c_H\phi_a,
\quad \frac{\partial F}{\partial b_a}=c_Hv_a\tanh'(w_a^Tx),
\quad \frac{\partial F}{\partial w_a}=c_Hv_a\tanh'(w_a^Tx)x.
$$

Squaring and summing these disjoint parameter entries gives

$$
E\|\nabla_\theta F_H\|^2
=c_H^2H\left[q(x)+\frac1{16}E[\tanh'(w^Tx)^2](1+\|x\|^2)\right].
$$

Every complete route has $c_H^2H=16$. The equality holds in expectation over initialization at a fixed x. It does **not** assert equal minibatch loss-gradient norms, clipping probabilities, correlations across routes or learned dynamics. In particular, shared routes are initially correlated; this is intrinsic to the proposed topology. Future preflight must report these scales empirically without tuning them after seeing fresh performance.

## Complete-path gradient

For N training examples, $L_R=N^{-1}\sum_n(F_R(x_n)-y_n)^2$. Let $e_n=F_R(x_n)-y_n$, $a_{mn}=W_mx_n+b_m$, $\phi_{mn}=\tanh(a_{mn})$. For every active module m in R,

$$
\nabla_{v_m}L_R=\frac{2c}{N}\sum_n e_n\phi_{mn},
\quad d_{mn}=\frac{2c}{N}e_n\,v_m\odot(1-\phi_{mn}^2),
$$
$$
\nabla_{b_m}L_R=\sum_n d_{mn},\qquad
\nabla_{W_m}L_R=\sum_n d_{mn}x_n^T.
$$

The same composed residual e drives each contributing module. Adding gradients from losses `(f_i-y)^2` and `(f_j-y)^2` is incorrect: it asks both residual modules to predict the entire target. Inactive blocks have exactly zero gradient and receive no write. In A the fixed c=1/√2 appears once through the chain rule in addition to its role inside the prediction.

## Historical restriction and projection

If old route Q intersects active update blocks U, differentiate the **full old function** F_Q and retain only entries in U. For Q={S,E1}, U={S,E2},

$$
\nabla_{\theta_U}L_Q=(\nabla_{\theta_S}L_{S+E1},0_{E2}).
$$

The residual includes E1's current output even though its weights cannot change. Aggregate these restricted gradients over the exact selected replay samples to obtain m. Let g be the current complete-path gradient on U. A-GEM solves

$$
\min_d\tfrac12\|d-g\|^2\quad\text{subject to }m^Td\ge0.
$$

If m=0 or $m^Tg\ge0$, d=g. Otherwise write d=g+αm on the boundary. Setting $m^Td=m^Tg+\alpha\|m\|^2=0$ yields

$$
d=g-\frac{m^Tg}{\|m\|^2}m.
$$

Compute using a safely normalized unit vector, as in the preserved [update rule](../adaptive_modular_gause/core/update_rules.py); do not add epsilon to a tiny denominator. Clip once: $\hat d=d\min(1,10/\|d\|)$, with factor 1 when d=0. Commit $\theta_U\leftarrow\theta_U-.03\hat d$. Nonnegative scaling preserves the sampled aggregate half-space in exact arithmetic. Numerical verification uses scale-aware tolerances and exact zero inactive entries.

The finite loss change obeys a first-order approximation $L(\theta-\eta d)-L(\theta)\approx-\eta\nabla L^Td$, not an exact equality. Even when the sampled aggregate dot product is nonnegative, an individual capability's sampled gradient, an independent distribution gradient, or a nonlinear finite step may show damage. Stage 6B established why these distinctions matter; this architecture experiment must retain them.

#!/usr/bin/env python3
"""Render descriptive levels and all frozen contrast intervals; never fit a model."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'figures'
OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.spines.left': False,
    'text.color': '#132b3d', 'axes.labelcolor': '#132b3d', 'savefig.facecolor': 'white'})
with (ROOT / 'data/clear_configuration_summary.csv').open() as f:
    rows = {r['config']: r for r in csv.DictReader(f)}
keys = ['linear-ER', 'DER++', 'A_agem', 'C_agem', 'F_agem', 'E_agem']
labels = ['Linear ER', 'DER++', 'Monolith + A-GEM', 'Fine-grained C + A-GEM',
    'Whole-expert F + A-GEM', 'Nonempty E + A-GEM']
values = [float(rows[k]['primary_error_percent']) for k in keys]
fig, ax = plt.subplots(figsize=(10, 4.6))
colors = ['#4d6474'] * 6
colors[3] = '#008272'
ax.barh(labels, values, color=colors, height=.57)
ax.invert_yaxis()
ax.set_xlim(0, 14.5)
ax.set_xlabel('Class-balanced online prediction error (%) · lower is better', labelpad=12)
ax.tick_params(axis='y', length=0)
ax.xaxis.grid(True, color='#e5e9ec', zorder=0)
ax.set_axisbelow(True)
for i, v in enumerate(values):
    ax.text(v + .12, i, f'{v:.3f}%', va='center', fontsize=11)
fig.tight_layout(pad=1.5)
for suffix in ('svg', 'png'):
    fig.savefig(OUT / ('clear-selected.' + suffix), dpi=180)
plt.close(fig)
with (ROOT / 'data/clear_tests.csv').open() as f:
    tests = list(csv.DictReader(f))
fig, ax = plt.subplots(figsize=(10, 7))
for i, r in enumerate(tests):
    mean, lo, hi = [float(r[k]) for k in ('mean_pp', 'lower', 'upper')]
    ax.errorbar(mean, i, xerr=[[mean-lo], [hi-mean]], fmt='o', color='#008272' if mean < 0 else '#a65d16', capsize=3)
ax.set_yticks(range(len(tests)), [r['comparison'].replace('_vs_', ' / ').replace('_', ' ') for r in tests])
ax.invert_yaxis()
ax.axvline(0, color='#4d6474', linewidth=.8)
ax.axvline(-2, color='#008272', linestyle='--', linewidth=1)
ax.set_xlabel('C minus reference (percentage points) · negative favors C')
ax.set_title('All 16 frozen contrasts · ordinary 95% paired intervals', loc='left', fontsize=13, pad=16)
ax.grid(axis='x', color='#e5e9ec')
fig.tight_layout(pad=1.5)
for suffix in ('svg', 'png'):
    fig.savefig(OUT / ('clear-contrasts.' + suffix), dpi=180)
print('Rendered descriptive levels and existing intervals; no new significance tests.')

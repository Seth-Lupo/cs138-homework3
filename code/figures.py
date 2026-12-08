"""Builds every figure in results/figures/ and prints the numbers quoted in the report.
  python code/figures.py"""
import json
import os
from collections import Counter

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from cliff import COLS, ROWS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, 'results')
FIG = os.path.join(RES, 'figures')
C = ['#2a78d6', '#eb6834', '#1baf7a', '#8b5cc4']       # categorical slots 1-4, fixed order
INK, MUTED, GRIDC = '#0b0b0b', '#52514e', '#e4e3df'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK,
                     'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRIDC,
                     'grid.linewidth': 0.6, 'legend.frameon': False, 'lines.linewidth': 1.6})
NAMES = ['MC, 1/N (Homework 2)', 'Q-learning, constant $\\alpha$', 'MC, constant $\\alpha$',
         'Q-learning, 1/N']


def band(ax, x, runs, color, label, ls='-'):
    """Mean with a band of one standard error."""
    m = runs.mean(0); se = runs.std(0, ddof=1) / np.sqrt(len(runs))
    ax.fill_between(x, m - se, m + se, color=color, alpha=0.18, lw=0)
    ax.plot(x, m, color=color, label=label, ls=ls)


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, name), bbox_inches='tight'); plt.close(fig)


# ---------------------------------------------------------------- Part 1
def part1():
    z = np.load(os.path.join(RES, 'part1', 'curves.npz')); cfg = json.load(open(os.path.join(RES, 'part1', 'config.json')))
    names = ['Sarsa', 'Q-learning']
    fig, ax = plt.subplots(figsize=(6.5, 2.8))
    k = 10
    for i in range(2):
        m = np.convolve(z['ret'][i].mean(0), np.ones(k) / k, mode='valid')
        ax.plot(np.arange(k, len(m) + k), m, color=C[i], label=names[i])
    ax.set_ylim(-100, -10); ax.set_xlabel('episodes')
    ax.set_ylabel('sum of rewards during episode\n(mean of %d runs, %d-ep. average)' % (cfg['runs'], k))
    ax.legend(loc='lower right')
    save(fig, 'part1_curves.pdf')

    paths = json.load(open(os.path.join(RES, 'part1', 'paths.json')))
    fig, ax = plt.subplots(figsize=(6.5, 2.4))
    img = np.full((ROWS, COLS, 3), matplotlib.colors.to_rgb('#f4f3ef'))
    img[ROWS - 1, 1:COLS - 1] = matplotlib.colors.to_rgb('#3b3a37')
    ax.imshow(img); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for k in np.arange(-0.5, COLS, 1): ax.axvline(k, color='white', lw=1.5)
    for k in np.arange(-0.5, ROWS, 1): ax.axhline(k, color='white', lw=1.5)
    ax.text(0.25, ROWS - 0.75, 'S', ha='center', va='center', color=INK, fontsize=8); ax.text(COLS - 1.25, ROWS - 0.75, 'G', ha='center', va='center', color=INK, fontsize=8)
    ax.text(COLS / 2 - 0.5, ROWS - 1, 'cliff', ha='center', va='center', color='white')
    for i, key in enumerate(['sarsa', 'q']):
        p, n = Counter(tuple(q) for q in paths[key]).most_common(1)[0]
        off = (-0.12, 0.12)[i]
        ax.plot([c % COLS + off for c in p], [c // COLS + off for c in p], '-o', color=C[i], ms=3,
                label=f'{names[i]} (most common greedy path)')
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.02), ncol=2, fontsize=8)
    save(fig, 'part1_paths.pdf')

    print('Part 1')
    for i in range(2):
        g = z['greedy'][i]
        print(f'  {names[i]:10s} online return last 100 ep {z["ret"][i][:, -100:].mean():7.1f}   '
              f'cliff falls / run {z["falls"][i].sum(1).mean():6.1f}   greedy return: '
              + ', '.join(f'{int(v)} x{c}' for v, c in zip(*np.unique(g, return_counts=True))))
        rows = Counter((min(c // COLS for c in q), q[-1] == ROWS * COLS - 1) for q in paths[['sarsa', 'q'][i]])
        print('    greedy paths (highest row reached, reached goal):', dict(rows))


# ---------------------------------------------------------------- Parts 2-3
def load(part):
    z = np.load(os.path.join(RES, part, 'curves.npz')); cfg = json.load(open(os.path.join(RES, part, 'config.json')))
    return z, cfg


def summary(z, name, cells):
    for j, c in enumerate(cells):
        f = z['land'][j][:, -1]
        print(f'  {NAMES[c]:30s} final land {f.mean():5.2f} +- {f.std(ddof=1) / np.sqrt(len(f)):.2f}  '
              f'21: {np.sum(f == 21):2d}  20: {np.sum(f == 20):2d}  <20: {np.sum(f < 20):2d}   '
              f'states seen {100 * z["seen"][j][:, -1].mean():5.1f}%   max Q(start) {z["v0"][j][:, -1].mean():5.2f}')


def curves(ax_land, ax_seen, z, cells, x):
    for j, c in enumerate(cells):
        band(ax_land, x, z['land'][j].astype(float), C[c], NAMES[c])
        if ax_seen is not None: band(ax_seen, x, 100 * z['seen'][j], C[c], NAMES[c])


def part2():
    z, cfg = load('part2')
    x = np.arange(1, z['land'].shape[2] + 1) * cfg['every'] / 1e6
    fig, ax = plt.subplots(figsize=(6.5, 2.6))
    for j, c in enumerate([0, 1]): band(ax, x, z['land'][j].astype(float), C[c], NAMES[c])
    ax.axhline(cfg['optimum'], color=MUTED, ls='--', lw=1)
    ax.text(x[-1], cfg['optimum'] + 0.3, f"proven optimum {cfg['optimum']}", ha='right', va='bottom', color=MUTED)
    ax.set_ylim(0, 23); ax.set_ylabel('greedy final land\n(cells of 25)'); ax.set_xlabel('training episodes (millions)')
    ax.legend(loc='lower right')
    save(fig, 'part2_curves.pdf')
    print('Part 2'); summary(z, 'part2', [0, 1])


def part3():
    z2, cfg = load('part2'); z3, _ = load('part3')
    land = np.concatenate([z2['land'], z3['land']])
    print('Part 3'); summary(z3, 'part3', [2, 3])

    p = os.path.join(RES, 'pilot', 'pilot.json')
    if not os.path.exists(p): return
    sw = json.load(open(p)); f = np.array(sw['final'], float); al = sw['alphas']
    fig, ax = plt.subplots(figsize=(6.5, 2.6))
    for td, c in [(0, 2), (1, 1)]:
        m = f[td].mean(1); se = f[td].std(1, ddof=1) / np.sqrt(f.shape[2])
        ax.errorbar(al, m, se, color=C[c], marker='o', ms=4, capsize=3, label=['MC', 'Q-learning'][td] + ', constant $\\alpha$')
    for c, ls in [(0, '-'), (3, '--')]:
        ax.axhline(land[c][:, -1].mean(), color=C[c], ls=ls, lw=1, label=NAMES[c])
    ax.axhline(cfg['optimum'], color=MUTED, ls=':', lw=1)
    ax.set_xscale('log'); ax.set_xticks(al); ax.set_xticklabels([str(a) for a in al]); ax.set_ylim(10, 22)
    ax.set_xlabel('constant step size $\\alpha$'); ax.set_ylabel('greedy final land\n(mean of %d runs)' % f.shape[2])
    ax.legend(loc='lower left', fontsize=7.5)
    save(fig, 'part3_alpha.pdf')
    print('Step-size sweep (final land; runs reaching 21)')
    for td in (0, 1):
        print('  ' + ['MC', 'Q-learning'][td].ljust(10) + '  '.join(
            f'a={a}: {f[td, i].mean():.2f}+-{f[td, i].std(ddof=1) / np.sqrt(f.shape[2]):.2f} ({int((f[td, i] == 21).sum())}x21, {int((f[td, i] >= 20).sum())}x20+)' for i, a in enumerate(al)))


if __name__ == '__main__':
    for name, f in [('part1', part1), ('part2', part2), ('part3', part3)]:
        if os.path.exists(os.path.join(RES, name, 'curves.npz')): f()

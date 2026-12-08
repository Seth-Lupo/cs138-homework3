"""Runs every experiment and saves raw results under results/. Figures come from figures.py.

  python code/run.py              # all parts
  python code/run.py --part 2     # one part (1, 2, 3, or 0 = step-size pilot)
"""
import argparse
import json
import os
from multiprocessing import Pool

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, 'results')
SEED = 138
WORKERS = 8

P1 = dict(runs=500, episodes=500, alpha=0.5, eps=0.1)
# Parts 2-3: Homework 2's on-policy epsilon-soft settings, unchanged.
P = dict(runs=20, episodes=20_000_000, every=200_000, max_steps=100, eps0=0.2, eps1=0.01, decay=0.8,
         alpha=0.1)
PILOT = dict(runs=10, alphas=[0.01, 0.03, 0.1, 0.3])
# The 2 x 2: (name, td, constant step size?). Part 2 compares the first two, Part 3 adds the others.
CELLS = [('MC, 1/N', 0, False), ('Q-learning, constant', 1, True),
         ('MC, constant', 0, True), ('Q-learning, 1/N', 1, False)]


# ---------------------------------------------------------------- Part 1: cliff walking
def part1_job(args):
    sarsa, run = args
    from cliff import CliffEnv, TDAgent, greedy_path, seed, train
    seed(SEED * 1000 + 100 * sarsa + run)
    env = CliffEnv(); agent = TDAgent(48, P1['alpha'], P1['eps'], sarsa)
    ret, falls = train(env, agent, P1['episodes'])
    path, G = greedy_path(env, agent, 100)
    return sarsa, run, ret, falls, list(path), G


def part1(pool):
    d = os.path.join(RES, 'part1'); os.makedirs(d, exist_ok=True)
    res = sorted(pool.map(part1_job, [(m, r) for m in (1, 0) for r in range(P1['runs'])]),
                 key=lambda x: (x[0], x[1]))
    pick = lambda m, i: np.array([x[i] for x in res if x[0] == m])
    np.savez(os.path.join(d, 'curves.npz'), ret=np.array([pick(1, 2), pick(0, 2)]),
             falls=np.array([pick(1, 3), pick(0, 3)]), greedy=np.array([pick(1, 5), pick(0, 5)]))
    paths = {name: [x[4] for x in res if x[0] == m] for name, m in [('sarsa', 1), ('q', 0)]}
    json.dump(paths, open(os.path.join(d, 'paths.json'), 'w'))
    json.dump(P1, open(os.path.join(d, 'config.json'), 'w'), indent=1)


# ---------------------------------------------------------------- Parts 2-3: territory game
def table():
    d = os.path.join(RES, 'territory')
    if not os.path.exists(os.path.join(d, 'table.npz')):
        from territory.solve import build
        n, opt, line = build(d)
        print(f'{n} reachable states, optimum {opt} cells in {len(line)} ticks', flush=True)
    return np.load(os.path.join(d, 'table.npz'))


def territory_job(args):
    td, alpha, seed = args
    from territory.agents import Agent, TerritoryEnv, greedy_game, seed as nb_seed, train
    z = table()
    nb_seed(seed)
    env = TerritoryEnv(z['ptr'], z['out'], z['area'], P['max_steps'])
    agent = Agent(env.n_obs(), td, alpha, P['eps0'], P['eps1'], P['decay'] * P['episodes'])
    land, seen, v0 = train(env, agent, P['episodes'], P['every'])
    moves = np.empty(P['max_steps'], np.int64)
    final, T = greedy_game(env, agent, moves)
    return dict(land=land, seen=seen, v0=v0, moves=moves[:T].tolist(), final=int(final))


def seed(cell, run):
    """Cell 0 uses Homework 2's epsilon-soft seeds."""
    return SEED * 1000 + run + (0 if cell == 0 else 100 * (cell + 1))


def cells(pool, which, part):
    d = os.path.join(RES, part); os.makedirs(d, exist_ok=True)
    jobs = [(c, r) for c in which for r in range(P['runs'])]
    res = pool.map(territory_job, [(CELLS[c][1], P['alpha'] if CELLS[c][2] else 0.0, seed(c, r))
                                   for c, r in jobs])
    out = {k: np.array([[o[k] for (c2, _), o in zip(jobs, res) if c2 == c] for c in which])
           for k in ('land', 'seen', 'v0')}
    np.savez(os.path.join(d, 'curves.npz'), cells=np.array(which), **out)
    json.dump({f'{c}-{r}': dict(moves=o['moves'], final=o['final']) for (c, r), o in zip(jobs, res)},
              open(os.path.join(d, 'games.json'), 'w'))
    z = table()
    json.dump(dict(P, cells=[CELLS[c][0] for c in which], states=int(len(z['area'])),
                   optimum=int(z['value'][0]), line=z['line'].tolist()),
              open(os.path.join(d, 'config.json'), 'w'), indent=1)


def part2(pool): cells(pool, [0, 1], 'part2')
def part3(pool): cells(pool, [2, 3], 'part3')


def pilot(pool):
    """Step-size sweep: final greedy land for each constant alpha, both methods (full schedule)."""
    d = os.path.join(RES, 'pilot'); os.makedirs(d, exist_ok=True)
    jobs = [(td, a, r) for td in (0, 1) for a in PILOT['alphas'] for r in range(PILOT['runs'])]
    res = pool.map(territory_job, [(td, a, SEED * 1000 + 900 + i)
                                   for i, (td, a, r) in enumerate(jobs)])
    final = np.array([o['land'][-1] for o in res]).reshape(2, len(PILOT['alphas']), PILOT['runs'])
    for td in (0, 1):
        for i, a in enumerate(PILOT['alphas']):
            print(f"  {['MC', 'Q-learning'][td]:10s} alpha={a:<5} final greedy land {final[td, i].tolist()}", flush=True)
    json.dump(dict(PILOT, final=final.tolist()), open(os.path.join(d, 'pilot.json'), 'w'), indent=1)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', type=int, choices=[0, 1, 2, 3])
    a = ap.parse_args()
    parts = [a.part] if a.part is not None else [1, 2, 3, 0]
    table()
    with Pool(WORKERS) as pool:
        for p in parts:
            {0: pilot, 1: part1, 2: part2, 3: part3}[p](pool)
            print(f'part {p} done', flush=True)

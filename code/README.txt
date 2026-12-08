CS 138 Homework 3: Temporal-difference learning on cliff walking and the territory game

Python 3.11 or later. Run these commands from the project folder
(the parent of code/, containing main.tex and results/):

  python3 -m venv .venv
  source .venv/bin/activate
  python -m pip install -r code/requirements.txt
  python -m unittest discover -s code/tests -v
  python code/run.py              # everything (about 25 minutes on 8 cores)
  python code/figures.py          # results/figures/*.pdf, and prints the numbers in the report
  pdflatex main.tex               # the report

run.py --part 1|2|3 runs one part; --part 0 is Part 3's step-size sweep. Every run is seeded from 138.

Files
  cliff.py             Part 1. The 4x12 cliff walk (Example 6.6) and a Sarsa / Q-learning agent.
  territory/game.py    The 5x5 territory game from Homework 2, unchanged.
  territory/solve.py   Homework 2's exact solver: every reachable state, the optimum (21 cells),
                       and the transition table the environment steps through. Unchanged.
  territory/agents.py  Parts 2-3. The environment and one agent for the 2 x 2 experiment:
                       {Monte Carlo, Q-learning} x {step size 1/N, constant step size}.
                       MC with 1/N is Homework 2's epsilon-soft agent.
  play/territory.html  The playable game.
  tests/               Cliff rules and both TD targets; MC and Q-learning updates; seeding repeats a run;
                       territory rules,
                       the optimal line, and a tick-for-tick match against the page (needs node).
  prompts/             Code-generation prompts, one file per part.

Agents only see an observation index and the reward; environments never expose their internals.

Results (results/)
  part1/curves.npz     sum of rewards and cliff falls [method, run, episode], greedy return
  part1/paths.json     greedy path of every run
  part2/, part3/       curves.npz: greedy land, states visited and max Q(start) [cell, run, checkpoint];
                       games.json: final greedy games; config.json: the settings used
  territory/table.npz  the solver's transition table and exact values
  pilot/pilot.json     Part 3's step-size sweep: final greedy land [method, alpha, run]

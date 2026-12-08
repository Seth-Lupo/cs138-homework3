# CS 138 Homework 3

Temporal-difference learning: Sarsa vs Q-learning on cliff walking (Sutton and Barto, Example 6.6), Monte Carlo vs Q-learning on the 5×5 territory game from Homework 2, and a 2×2 experiment that separates bootstrapping from the step size.

## Code and prompts

- `code/`: environments, agents, the territory-game solver, experiment runner, figures, and tests.
- `code/play/territory.html`: the playable game ([online](https://claude.ai/artifact/C4rPs6KtsxpaXBTdWHnDiw)).
- `code/prompts/`: code-generation prompts.
- `code/README.txt`: file list and reproduction commands. References there to the report refer to the accompanying homework package.

## Quick start

Run from the repository root with Python 3.11 or later:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r code/requirements.txt
python -m unittest discover -s code/tests -v
python code/run.py          # all parts, about 25 minutes on 8 cores
python code/figures.py      # results/figures/*.pdf
```

`python code/run.py --part 1|2|3` runs one part; `--part 0` is Part 3's step-size sweep. The territory-page test needs Node.js and is skipped without it.

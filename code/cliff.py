"""Part 1: the cliff-walking gridworld (Example 6.6) and a Sarsa / Q-learning agent (Numba jitclasses).

4 x 12 grid, start bottom-left, goal bottom-right, the cells between them on the bottom row are the
cliff. Reward -1 per step; stepping into the cliff gives -100 and sends the agent back to the start.
The agent sees only a state index (row * 12 + column) and the reward."""
import numpy as np
from numba import int64, float64, njit
from numba.experimental import jitclass

ROWS, COLS = 4, 12
START, GOAL = (ROWS - 1) * COLS, ROWS * COLS - 1
DR = (-1, 1, 0, 0)                    # up, down, left, right
DC = (0, 0, -1, 1)


@njit(cache=False)
def seed(s):
    """Numba keeps its own random generator; np.random.seed only reaches it from inside jitted code."""
    np.random.seed(s)


@jitclass([('s', int64)])
class CliffEnv:
    def __init__(self):
        self.s = START

    def reset(self):
        self.s = START
        return self.s

    def step(self, a):
        """Returns (next state, reward, done, fell into the cliff)."""
        r, c = self.s // COLS, self.s % COLS
        r = min(max(r + DR[a], 0), ROWS - 1); c = min(max(c + DC[a], 0), COLS - 1)
        s = r * COLS + c
        if r == ROWS - 1 and 0 < c < COLS - 1:
            self.s = START
            return START, -100.0, False, True
        self.s = s
        return s, -1.0, s == GOAL, False


@jitclass([('Q', float64[:, :]), ('alpha', float64), ('eps', float64), ('sarsa', int64)])
class TDAgent:
    """sarsa = 1: target r + Q(s', a') with a' the action it will take next (on-policy).
    sarsa = 0: Q-learning, target r + max_a Q(s', a) (off-policy). Both act epsilon-greedily."""

    def __init__(self, n_obs, alpha, eps, sarsa):
        self.Q = np.zeros((n_obs, 4)); self.alpha = alpha; self.eps = eps; self.sarsa = sarsa

    def greedy(self, s):
        best, cnt, pick = -np.inf, 0, 0
        for a in range(4):
            q = self.Q[s, a]
            if q > best: best, cnt, pick = q, 1, a
            elif q == best:
                cnt += 1
                if np.random.randint(cnt) == 0: pick = a        # uniform among ties
        return pick

    def act(self, s):
        if np.random.random() < self.eps: return np.random.randint(4)
        return self.greedy(s)

    def update(self, s, a, r, s2, a2, done):
        target = r
        if not done: target += self.Q[s2, a2] if self.sarsa else self.Q[s2].max()
        self.Q[s, a] += self.alpha * (target - self.Q[s, a])


@njit(cache=False)
def train(env, agent, episodes):
    """Returns the sum of rewards and the number of cliff falls in each training episode."""
    ret = np.zeros(episodes); falls = np.zeros(episodes, np.int64)
    for e in range(episodes):
        s = env.reset(); a = agent.act(s)
        while True:
            s2, r, done, fell = env.step(a)
            a2 = agent.act(s2)
            agent.update(s, a, r, s2, a2, done)
            ret[e] += r; falls[e] += fell
            if done: break
            s, a = s2, a2
    return ret, falls


@njit(cache=False)
def greedy_path(env, agent, cap):
    """Cells visited by the greedy policy from the start (capped), and its return."""
    s = env.reset(); path = [s]; G = 0.0
    for _ in range(cap):
        s, r, done, _ = env.step(agent.greedy(s))
        path.append(s); G += r
        if done: break
    return path, G

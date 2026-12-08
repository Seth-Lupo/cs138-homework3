"""Parts 2-3: the territory environment and one agent class for the 2 x 2 experiment (Numba jitclasses).

  td = 0     first-visit Monte Carlo: after the episode, move Q(s, a) toward the return G
  td = 1     Q-learning: after every tick, move Q(s, a) toward r + max_a' Q(s', a')
  alpha = 0  step size 1/N(s, a) (sample average, as in Homework 2)
  alpha > 0  constant step size alpha (recent targets count more)

Everything else is shared: epsilon-soft behaviour from the real start, epsilon decaying linearly
0.2 -> 0.01 over the first 80% of training, values starting at 0, gamma = 1. The environment
steps through the solver's exact transition table; the agent sees only a state index and the
reward (land gained this tick). With td = 0 and alpha = 0 this is Homework 2's agent."""
import numpy as np
from numba import int64, float64, njit
from numba.experimental import jitclass


@njit(cache=False)
def seed(s):
    """Numba keeps its own random generator; np.random.seed only reaches it from inside jitted code."""
    np.random.seed(s)


@jitclass([('ptr', int64[:]), ('out', int64[:]), ('area', int64[:]), ('s', int64),
           ('t', int64), ('max_steps', int64)])
class TerritoryEnv:
    """Episodes end when the player dies (hunter on the trail, wall, own trail) or after max_steps."""

    def __init__(self, ptr, out, area, max_steps):
        self.ptr = ptr; self.out = out; self.area = area
        self.max_steps = max_steps; self.s = 0; self.t = 0

    def n_obs(self):
        return self.area.shape[0]

    def reset(self, s):
        self.s = s; self.t = 0
        return s

    def step(self, a):
        """Returns (next state or -1 if dead, reward, done)."""
        k = 4 * self.s + a
        lo, hi = self.ptr[k], self.ptr[k + 1]
        o = self.out[lo + np.random.randint(hi - lo)]          # several outcomes only on a respawn
        self.t += 1
        if o < 0: return -1, (-o - 1) - self.area[self.s], True
        r = self.area[o] - self.area[self.s]
        self.s = o
        return o, r, self.t >= self.max_steps


@jitclass([('Q', float64[:, :]), ('N', int64[:, :]), ('stamp', int64[:, :]), ('episode', int64),
           ('eps0', float64), ('eps1', float64), ('decay', float64), ('td', int64), ('alpha', float64)])
class Agent:
    def __init__(self, n_obs, td, alpha, eps0, eps1, decay):
        self.Q = np.zeros((n_obs, 4)); self.N = np.zeros((n_obs, 4), np.int64)
        self.stamp = np.full((n_obs, 4), -1, np.int64)
        self.episode = 0; self.td = td; self.alpha = alpha
        self.eps0 = eps0; self.eps1 = eps1; self.decay = decay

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
        eps = self.eps0 + (self.eps1 - self.eps0) * min(1.0, self.episode / self.decay)
        if np.random.random() < eps: return np.random.randint(4)
        return self.greedy(s)

    def move(self, s, a, target):
        """Q(s, a) <- Q(s, a) + step * (target - Q(s, a))."""
        self.N[s, a] += 1
        if self.alpha > 0: self.Q[s, a] += self.alpha * (target - self.Q[s, a])
        else: self.Q[s, a] += (target - self.Q[s, a]) / self.N[s, a]

    def tick(self, s, a, r, s2, done):
        """Called after every tick. Only Q-learning learns here. Death and the time limit are terminal."""
        if self.td: self.move(s, a, r if done else r + self.Q[s2].max())

    def finish(self, S, A, R, T):
        """Called after every episode. Only MC learns here (first visit, gamma = 1)."""
        e = self.episode
        if not self.td:
            first = np.empty(T, np.bool_)
            for t in range(T):
                first[t] = self.stamp[S[t], A[t]] != e
                self.stamp[S[t], A[t]] = e
            G = 0.0
            for t in range(T - 1, -1, -1):
                G += R[t]
                if first[t]: self.move(S[t], A[t], G)
        self.episode += 1


@njit(cache=False)
def greedy_game(env, agent, moves):
    """Final land of one greedy game from the real start; the moves are written to `moves`."""
    s = env.reset(0); land = env.area[0]; T = 0
    while True:
        a = agent.greedy(s); moves[T] = a; T += 1
        s2, r, done = env.step(a)
        land += r
        if done: return land, T
        s = s2


@njit(cache=False)
def train(env, agent, episodes, every):
    """At each checkpoint: greedy final land, fraction of states visited, and max_a Q(start, a)."""
    cap = env.max_steps
    S = np.empty(cap, np.int64); A = np.empty(cap, np.int64); R = np.empty(cap, np.int64)
    moves = np.empty(cap, np.int64)
    m = episodes // every
    land = np.empty(m, np.int64); seen = np.empty(m); v0 = np.empty(m)
    for e in range(episodes):
        s = env.reset(0); T = 0
        while True:
            a = agent.act(s)
            s2, r, done = env.step(a)
            agent.tick(s, a, r, s2, done)
            S[T] = s; A[T] = a; R[T] = r; T += 1
            if done: break
            s = s2
        agent.finish(S, A, R, T)
        if (e + 1) % every == 0:
            i = (e + 1) // every - 1
            land[i] = greedy_game(env, agent, moves)[0]
            c = 0
            for j in range(env.n_obs()):
                if agent.N[j].sum() > 0: c += 1
            seen[i] = c / env.n_obs()
            v0[i] = agent.Q[0].max()
    return land, seen, v0

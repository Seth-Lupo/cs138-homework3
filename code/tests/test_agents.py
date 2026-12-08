import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cliff import COLS, GOAL, START, CliffEnv, TDAgent, train
from territory.agents import Agent, seed


class CliffTests(unittest.TestCase):
    def test_cliff_sends_back_to_start(self):
        env = CliffEnv(); env.reset()
        s, r, done, fell = env.step(3)                    # right from the start is the cliff
        self.assertEqual((s, r, done, fell), (START, -100.0, False, True))

    def test_goal_ends_episode(self):
        env = CliffEnv(); env.s = GOAL - COLS             # just above the goal
        s, r, done, _ = env.step(1)
        self.assertEqual((s, r, done), (GOAL, -1.0, True))

    def test_walls_keep_the_agent_on_the_grid(self):
        env = CliffEnv(); env.reset()
        self.assertEqual(env.step(2)[0], START)          # left from the start

    def test_sarsa_and_q_learning_targets(self):
        for sarsa, want in [(1, 0.5 * (-1 + 2.0)), (0, 0.5 * (-1 + 5.0))]:
            ag = TDAgent(48, 0.5, 0.1, sarsa)
            ag.Q[1] = [2.0, 5.0, 0.0, 0.0]
            ag.update(0, 0, -1.0, 1, 0, False)            # next action 0 has value 2, the max is 5
            self.assertAlmostEqual(ag.Q[0, 0], want)


class TerritoryAgentTests(unittest.TestCase):
    def test_mc_sample_average(self):
        ag = Agent(3, 0, 0.0, 0.2, 0.01, 10.0)
        for G in (4, 8, 3):                                # one-step episodes with return G
            ag.finish(np.array([0]), np.array([1]), np.array([G]), 1)
        self.assertAlmostEqual(ag.Q[0, 1], 5.0)

    def test_mc_constant_step(self):
        ag = Agent(3, 0, 0.5, 0.2, 0.01, 10.0)
        for G in (4, 8):
            ag.finish(np.array([0]), np.array([1]), np.array([G]), 1)
        self.assertAlmostEqual(ag.Q[0, 1], 5.0)          # 0 -> 2 -> 5

    def test_q_learning_bootstraps_only_before_terminal(self):
        ag = Agent(3, 1, 0.5, 0.2, 0.01, 10.0)
        ag.Q[1] = [1.0, 6.0, 0.0, 0.0]
        ag.tick(0, 2, 2, 1, False); self.assertAlmostEqual(ag.Q[0, 2], 4.0)   # 0.5 * (2 + 6)
        ag.tick(0, 3, 2, -1, True); self.assertAlmostEqual(ag.Q[0, 3], 1.0)   # 0.5 * 2
        ag.finish(np.array([0]), np.array([2]), np.array([100]), 1)          # MC update is off
        self.assertAlmostEqual(ag.Q[0, 2], 4.0)


class SeedTests(unittest.TestCase):
    def test_same_seed_same_run(self):
        out = []
        for _ in range(2):
            seed(7); out.append(train(CliffEnv(), TDAgent(48, 0.5, 0.1, 1), 20)[0])
        np.testing.assert_array_equal(out[0], out[1])


if __name__ == '__main__':
    unittest.main()

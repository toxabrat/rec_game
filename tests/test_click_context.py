"""Checks for the offline study of explicit and implicit click context."""
import unittest

import numpy as np

from backend.bandit.runtime import click_bonus
from experiments.click_context import POLICIES, affinities, bonus, other_pairs, trials


class ClickContextTests(unittest.TestCase):
    def setUp(self):
        vectors = np.random.default_rng(42).normal(size=(12, 4))
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        self.sim = vectors @ vectors.T
        self.index = {str(n): n for n in range(len(vectors))}
        self.features = affinities(self.sim)

    def evaluate(self, policy, votes, clicks):
        return bonus(self.sim, self.index, votes, clicks, features=self.features, policy=policy)

    def test_reference_and_unconfirmed_click_match_frozen_rule(self):
        votes = {"0":"like", "1":"skip", "4":"like"}
        clicks = {"0":.08, "1":.12, "3":.09}
        expected = click_bonus(self.sim, self.index, votes, clicks)
        np.testing.assert_allclose(self.evaluate("current", votes, clicks), expected)
        expected = self.evaluate("current", votes, {"3":.08})
        np.testing.assert_allclose(self.evaluate("hybrid", votes, {"3":.08}), expected)

    def test_veto_and_finite_values(self):
        votes = {"0":"like", "1":"skip", "4":"like"}
        for policy in POLICIES:
            with self.subTest(policy=policy):
                self.assertTrue(np.all(self.evaluate(policy, votes, {"1":.12}) == 0))
                anchors = {"0":.08, "3":.09, "5":.12}
                expected = self.evaluate(policy, votes, anchors)
                self.assertTrue(np.all(np.isfinite(expected)) and np.all(expected >= 0))
                np.testing.assert_allclose(self.evaluate(policy, votes, {**anchors, "1":.12}), expected)
        self.assertTrue(np.isfinite(affinities(np.eye(3))["mutual"]).all())

    def test_hidden_votes_do_not_enter_ranking(self):
        history = {"0":"like", "1":"skip", "2":"like", "3":"skip"}
        cases = list(trials(history))
        self.assertEqual(len(cases), 15)
        for mode, _, votes, signals in cases:
            if mode != "liked":
                self.assertTrue(set(votes).isdisjoint(signals))
            if mode == "pair":
                self.assertEqual(set(signals), {"0","1"})
                self.assertEqual(votes, {"2":"like", "3":"skip"})

    def test_pair_rotation_is_disjoint(self):
        history = {"0":"like", "1":"skip", "2":"like", "3":"skip"}
        extra = list(other_pairs(history))
        self.assertEqual(len(extra), 15)
        self.assertEqual(sum(m == "other_mixed" for m, *_ in extra), 9)
        for _, _, votes, signals in extra:
            self.assertTrue(set(votes).isdisjoint(signals))
            self.assertNotEqual(set(signals), {"0","1"})

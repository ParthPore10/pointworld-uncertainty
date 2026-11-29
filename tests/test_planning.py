import unittest

import torch

from planning import Evaluation, SearchConfig, beam_search
from planning.pointworld import CorrespondingPointGoal, PointWorldEvaluator


class SearchTests(unittest.TestCase):
    def test_reaches_goal(self):
        result = beam_search(lambda _: (-1, 0, 1),
                             lambda p: Evaluation(abs(3 - sum(p)), reached_goal=sum(p) == 3),
                             SearchConfig(horizon=3, beam_width=2))
        self.assertEqual(result.best.actions, (1, 1, 1))
        self.assertEqual(result.status, "goal")

    def test_search_preserves_initially_worse_route(self):
        costs = {("a",): 1, ("b",): 2, ("a", "end"): 10, ("b", "end"): 0}
        result = beam_search(lambda p: ("a", "b") if not p else ("end",),
                             lambda p: Evaluation(costs[p]),
                             SearchConfig(horizon=2, beam_width=2))
        self.assertEqual(result.best.actions, ("b", "end"))

    def test_risk_and_infeasibility(self):
        values = {"risky": Evaluation(0, risk=10), "safe": Evaluation(2),
                  "blocked": Evaluation(0, feasible=False), "nan": Evaluation(float("nan"))}
        result = beam_search(lambda _: values, lambda p: values[p[-1]],
                             SearchConfig(horizon=1, risk_weight=1))
        self.assertEqual(result.first_action, "safe")

    def test_budget_and_ties(self):
        result = beam_search(lambda _: range(10), lambda _: Evaluation(1),
                             SearchConfig(max_evaluations=2))
        self.assertEqual(result.evaluations, 2)
        self.assertEqual(result.first_action, 0)
        self.assertEqual(result.status, "budget")

    def test_dead_end_has_no_action(self):
        result = beam_search(lambda p: (1,) if not p else (), lambda _: Evaluation(1))
        self.assertIsNone(result.first_action)
        self.assertEqual(result.status, "no_feasible_plan")

    def test_invalid_config(self):
        for kwargs in ({"beam_width": 0}, {"horizon": True}, {"risk_weight": float("nan")}):
            with self.assertRaises(ValueError):
                SearchConfig(**kwargs)


class FakePointWorld(torch.nn.Module):
    def forward(self, batch, training=True):
        assert not training and not torch.is_grad_enabled()
        # Absolute scene positions; padded frames deliberately differ from endpoint.
        return {"scene_flows": batch["robot_flows"].clone()}


class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.model = FakePointWorld().eval()
        self.goal = CorrespondingPointGoal(torch.tensor([[2., 0., 0.]]),
                                           torch.tensor([True]))

    def batch(self, prefix):
        return {"robot_flows": torch.tensor([[[[1., 0., 0.]],
                                              [[float(prefix[0]), 0., 0.]],
                                              [[99., 0., 0.]]]]),
                "scene_exists": torch.ones(1, 1, 1, dtype=torch.bool)}, 1

    def test_real_interface_and_absolute_endpoint_coordinates(self):
        evaluator = PointWorldEvaluator(self.model, self.batch, self.goal)
        result = beam_search(lambda _: (1, 2), evaluator, SearchConfig(horizon=1))
        self.assertEqual(result.first_action, 2)
        self.assertEqual(result.status, "goal")
        self.assertEqual(result.best.evaluation.heuristic, 0)

    def test_training_mode_rejected(self):
        self.model.train()
        with self.assertRaises(ValueError):
            PointWorldEvaluator(self.model, self.batch, self.goal)((2,))

    def test_nonfinite_prediction_rejected(self):
        value = PointWorldEvaluator(self.model, self.batch, self.goal)((float("nan"),))
        self.assertFalse(value.feasible)

    def test_missing_goal_points_rejected(self):
        def build(prefix):
            batch, endpoint = self.batch(prefix)
            batch["scene_exists"].zero_()
            return batch, endpoint
        self.assertFalse(PointWorldEvaluator(self.model, build, self.goal)((2,)).feasible)

    def test_empty_goal_rejected(self):
        with self.assertRaises(ValueError):
            CorrespondingPointGoal(torch.zeros(1, 3), torch.tensor([False]))


if __name__ == "__main__":
    unittest.main()

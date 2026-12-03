"""CPU-only tests for scenario-based POMDP planning."""

import copy
import unittest
import numpy as np

from planning.belief import ParticleBelief

from planning.pomdp import (
    POMDPConfig,
    Transition,
    ScenarioPOMDP
)


# ============================================================
# SYNTHETIC WORLD MODEL
# ============================================================

MOTIONS = {
    "forward": np.array([0.020, 0.0, 0.0]),
    "backward": np.array([-0.020, 0.0, 0.0]),
    "left": np.array([0.0, 0.020, 0.0]),
    "right": np.array([0.0, -0.020, 0.0]),
    "hold": np.zeros(3)
}


def transition_model(prefix):

    return Transition(
        displacement=MOTIONS[prefix[-1]].copy(),
        model_risk=0.0,
        feasible=True
    )


def propose_actions(prefix):

    return tuple(MOTIONS.keys())


# ============================================================
# UNIT TESTS
# ============================================================

class TestScenarioPOMDP(unittest.TestCase):

    def make_belief(self, std=0.005):

        return ParticleBelief(
            initial_position=np.zeros(3),
            num_particles=128,
            initial_std=std,
            seed=42
        )

    def make_planner(self, **kwargs):

        config = POMDPConfig(**kwargs)

        return ScenarioPOMDP(
            transition_model=transition_model,
            propose_actions=propose_actions,
            config=config
        )

    # --------------------------------------------------------
    # TEST 1: BASIC GOAL-DIRECTED PLANNING
    # --------------------------------------------------------

    def test_goal_directed_action(self):

        planner = self.make_planner(
            horizon=2
        )

        result = planner.plan(
            belief=self.make_belief(),
            goal=np.array([0.080, 0.0, 0.0])
        )

        self.assertEqual(
            result.first_action,
            "forward"
        )

    # --------------------------------------------------------
    # TEST 2: OBSERVATION BRANCHING
    # --------------------------------------------------------

    def test_observation_branching(self):

        planner = self.make_planner(
            horizon=2,
            observation_samples=3,
            missing_probability=0.3
        )

        result = planner.plan(
            belief=self.make_belief(),
            goal=np.array([0.080, 0.0, 0.0])
        )

        action_node = result.tree.actions[
            result.first_action
        ]

        branches = action_node.branches

        self.assertEqual(len(branches), 4)

        total_probability = sum(
            b["probability"]
            for b in branches
        )

        self.assertAlmostEqual(
            total_probability,
            1.0
        )

        self.assertEqual(
            sum(not b["visible"] for b in branches),
            1
        )

        self.assertEqual(
            sum(b["visible"] for b in branches),
            3
        )

    # --------------------------------------------------------
    # TEST 3: MEASUREMENT REDUCES UNCERTAINTY
    # --------------------------------------------------------

    def test_measurement_correction(self):

        planner = self.make_planner(
            horizon=1,
            missing_probability=0.3,
            observation_samples=8
        )

        belief = self.make_belief(
            std=0.015
        )

        branches = planner.generate_observation_branches(
            predicted_belief=belief,
            action="forward",
            prefix=("forward",),
            currently_visible=True
        )

        visible_uncertainties = [
            b.belief.uncertainty
            for b in branches
            if b.visible
        ]

        missing_uncertainty = next(
            b.belief.uncertainty
            for b in branches
            if not b.visible
        )

        self.assertLess(
            np.mean(visible_uncertainties),
            missing_uncertainty
        )

    # --------------------------------------------------------
    # TEST 4: UNCERTAINTY-AWARE ABSTENTION
    # --------------------------------------------------------

    def test_blind_abstention(self):

        planner = self.make_planner(
            horizon=2,
            max_blind_uncertainty=0.030
        )

        belief = self.make_belief(
            std=0.040
        )

        result = planner.plan(
            belief=belief,
            goal=np.array([0.080, 0.0, 0.0]),
            currently_visible=False
        )

        self.assertEqual(
            result.first_action,
            "hold"
        )

    # --------------------------------------------------------
    # TEST 5: PERSISTENT BELIEF IS NOT MODIFIED
    # --------------------------------------------------------

    def test_belief_preservation(self):

        belief = self.make_belief()

        original_particles = (
            belief.particles.copy()
        )

        original_weights = (
            belief.weights.copy()
        )

        original_rng = copy.deepcopy(
            belief.rng.bit_generator.state
        )

        planner = self.make_planner()

        planner.plan(
            belief=belief,
            goal=np.array([0.080, 0.0, 0.0])
        )

        np.testing.assert_array_equal(
            belief.particles,
            original_particles
        )

        np.testing.assert_array_equal(
            belief.weights,
            original_weights
        )

        self.assertEqual(
            belief.rng.bit_generator.state,
            original_rng
        )

    # --------------------------------------------------------
    # TEST 6: TRANSITION EVALUATION BUDGET
    # --------------------------------------------------------

    def test_evaluation_budget(self):

        planner = self.make_planner(
            horizon=3,
            max_evaluations=10
        )

        result = planner.plan(
            belief=self.make_belief(),
            goal=np.array([0.080, 0.0, 0.0])
        )

        self.assertLessEqual(
            result.evaluations,
            10
        )

        self.assertEqual(
            result.status,
            "budget"
        )

    # --------------------------------------------------------
    # TEST 7: TRANSITION CACHING
    # --------------------------------------------------------

    def test_transition_cache(self):

        planner = self.make_planner()

        prefix = ("forward", "left")

        planner.get_transition(prefix)

        planner.get_transition(prefix)

        self.assertEqual(
            planner.evaluations,
            1
        )

    # --------------------------------------------------------
    # TEST 8: NO MISSING OBSERVATIONS
    # --------------------------------------------------------

    def test_fully_visible_model(self):

        planner = self.make_planner(
            horizon=1,
            observation_samples=3,
            missing_probability=0.0
        )

        result = planner.plan(
            belief=self.make_belief(),
            goal=np.array([0.080, 0.0, 0.0])
        )

        branches = result.tree.actions[
            result.first_action
        ].branches

        self.assertTrue(
            all(b["visible"] for b in branches)
        )

    # --------------------------------------------------------
    # TEST 9: COMPLETE OBSERVATION DROPOUT
    # --------------------------------------------------------

    def test_fully_missing_model(self):

        planner = self.make_planner(
            horizon=1,
            missing_probability=1.0
        )

        result = planner.plan(
            belief=self.make_belief(),
            goal=np.array([0.080, 0.0, 0.0])
        )

        branches = result.tree.actions[
            result.first_action
        ].branches

        self.assertEqual(
            len(branches),
            1
        )

        self.assertFalse(
            branches[0]["visible"]
        )

    # --------------------------------------------------------
    # TEST 10: OBSERVATION-CONTINGENT DECISIONS
    # --------------------------------------------------------

    def test_contingent_decisions(self):

        planner = self.make_planner(
            horizon=2,
            observation_samples=8,
            missing_probability=0.5,
            max_blind_uncertainty=0.030,
            max_evaluations=64
        )

        belief = self.make_belief(
            std=0.040
        )

        result = planner.plan(
            belief=belief,
            goal=np.array([0.150, 0.0, 0.0]),
            currently_visible=True
        )

        selected = result.tree.actions[
            result.first_action
        ]

        missing_actions = [
            branch["node"].best_action
            for branch in selected.branches
            if not branch["visible"]
        ]

        visible_actions = [
            branch["node"].best_action
            for branch in selected.branches
            if branch["visible"]
        ]

        self.assertTrue(
            all(
                action == "hold"
                for action in missing_actions
            )
        )

        self.assertTrue(
            any(
                action not in ("hold", None)
                for action in visible_actions
            )
        )


# ============================================================
# EXAMPLE POMDP TREE
# ============================================================

def demonstrate():

    print("\n" + "=" * 65)
    print("POMDP OBSERVATION-CONTINGENT PLANNING")
    print("=" * 65)

    belief = ParticleBelief(
        initial_position=np.zeros(3),
        num_particles=128,
        initial_std=0.040,
        seed=42
    )

    planner = ScenarioPOMDP(
        transition_model=transition_model,
        propose_actions=propose_actions,
        config=POMDPConfig(
            horizon=2,
            observation_samples=3,
            missing_probability=0.5,
            max_evaluations=64
        )
    )

    result = planner.plan(
        belief=belief,
        goal=np.array([0.150, 0.0, 0.0]),
        currently_visible=True
    )

    print("Selected action:", result.first_action)
    print("Status:", result.status)
    print("Expected cost:", result.expected_cost)
    print("Model evaluations:", result.evaluations)
    print("Belief nodes:", result.belief_nodes)
    print("Observation branches:", result.observation_branches)

    print("\nROOT ACTION VALUES")

    for action, value in result.root_action_values.items():

        print(
            action,
            round(value, 6)
        )

    if result.first_action is None:

        return

    selected = result.tree.actions[
        result.first_action
    ]

    print("\nFUTURE OBSERVATION BRANCHES")

    for branch in selected.branches:

        node = branch["node"]

        print("-" * 50)

        print(
            "Observation:",
            "VISIBLE"
            if branch["visible"]
            else "MISSING"
        )

        print(
            "Probability:",
            round(branch["probability"], 3)
        )

        print(
            "Belief mean (mm):",
            np.round(
                node.belief.mean * 1000,
                2
            )
        )

        print(
            "Belief uncertainty (mm):",
            round(
                node.belief.uncertainty * 1000,
                2
            )
        )

        print(
            "Next action:",
            node.best_action
        )


if __name__ == "__main__":

    demonstrate()

    unittest.main(
        verbosity=2
    )
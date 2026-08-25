"""The engine's beliefs must be separable from the world's true parameters.

Until `build_world_parameters` existed, the simulated world resolved outcomes
by reading the same ACTION_UPLIFT and CURE_HAZARD the ranker prices with. The
agent therefore did not estimate the outcome model, it had it exactly, and
every reported uplift was an oracle-only upper bound. These tests pin the
separation so it cannot silently return.
"""

import ast
import os
import statistics
import unittest

from src import config
from src.adapters.persistence.memory_store import InMemoryLedgerStore
from src.adapters.simulation.world import SimulatedWorld
from src.generator import generate_events
from src.metrics import summarize
from src.runner import run_batch

from .helpers import make_event, silent_logger

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _agent_net(seed, n=400, **kwargs):
    records = run_batch(generate_events(n, seed=seed), seed,
                        InMemoryLedgerStore(), silent_logger(), **kwargs)
    return summarize(records, "agent")["net_incremental"]


class WorldParameterSeparationTests(unittest.TestCase):
    def test_world_does_not_read_the_engines_belief_tables(self):
        """Structural guard: the defect was a shared config reference, so the
        fix has to be checked structurally, not just behaviourally."""
        path = os.path.join(ROOT, "src", "adapters", "simulation", "world.py")
        with open(path) as fh:
            tree = ast.parse(fh.read(), filename=path)

        forbidden = {"ACTION_UPLIFT", "CURE_HAZARD", "SURVIVAL_FROM_DAY", "CURE_TOTAL"}
        offenders = [
            f"config.{node.attr}"
            for node in ast.walk(tree)
            if isinstance(node, ast.Attribute) and node.attr in forbidden
        ]
        self.assertEqual(
            offenders, [],
            "the world must use its own parameters, not the engine's beliefs: "
            + ", ".join(offenders))

    def test_zero_perturbation_reproduces_the_engines_tables(self):
        uplift, hazard = config.build_world_parameters(0.0, seed=1)
        self.assertEqual(uplift, config.ACTION_UPLIFT)
        self.assertEqual(hazard, config.CURE_HAZARD)

    def test_perturbation_actually_moves_the_world(self):
        uplift, hazard = config.build_world_parameters(0.5, seed=1)
        self.assertNotEqual(uplift, config.ACTION_UPLIFT)
        self.assertNotEqual(hazard, config.CURE_HAZARD)

    def test_perturbed_parameters_stay_probabilities(self):
        for model_error, model_bias in ((0.5, 1.0), (0.9, 0.5), (0.25, 2.0)):
            uplift, hazard = config.build_world_parameters(model_error, 3, model_bias)
            for row in uplift.values():
                for value in row.values():
                    self.assertGreaterEqual(value, 0.0)
                    self.assertLessEqual(value, 1.0)
            for row in hazard.values():
                for value in row:
                    self.assertGreaterEqual(value, 0.0)
                    self.assertLessEqual(value, 1.0)

    def test_bias_leaves_the_self_cure_hazard_alone(self):
        """Bias is a belief about how well OUR actions work. It says nothing
        about how often customers pay unprompted -- conflating the two would
        make one knob answer two unrelated questions."""
        _, biased = config.build_world_parameters(0.0, seed=2, model_bias=0.5)
        self.assertEqual(biased, config.CURE_HAZARD)

    def test_bias_scales_intervention_effectiveness_down(self):
        plain, _ = config.build_world_parameters(0.0, seed=2, model_bias=1.0)
        halved, _ = config.build_world_parameters(0.0, seed=2, model_bias=0.5)
        self.assertAlmostEqual(halved["expired_card"]["card_update_prompt"],
                               plain["expired_card"]["card_update_prompt"] * 0.5,
                               places=6)

    def test_the_world_is_still_deterministic_under_perturbation(self):
        a = _agent_net(11, model_error=0.3, model_bias=0.7)
        b = _agent_net(11, model_error=0.3, model_bias=0.7)
        self.assertEqual(a, b)

    def test_different_seeds_draw_different_worlds(self):
        one = SimulatedWorld(1, model_error=0.4)._uplift
        two = SimulatedWorld(2, model_error=0.4)._uplift
        self.assertNotEqual(one, two)


class ModelErrorImpactTests(unittest.TestCase):
    def test_systematic_optimism_costs_real_money(self):
        """The headline is NOT robust to believing interventions work better
        than they do -- and the report must keep saying so."""
        seeds = (5, 6, 7)
        oracle = statistics.median(_agent_net(s) for s in seeds)
        optimistic = statistics.median(
            _agent_net(s, model_error=0.25, model_bias=0.5) for s in seeds)
        self.assertLess(optimistic, oracle * 0.85,
                        "optimism should visibly degrade the headline")

    def test_the_agent_still_beats_the_baseline_when_its_beliefs_are_wrong(self):
        records = run_batch(generate_events(600, seed=8), 8, InMemoryLedgerStore(),
                            silent_logger(), model_error=0.25, model_bias=0.5)
        agent = summarize(records, "agent")["net_incremental"]
        baseline = summarize(records, "baseline")["net_incremental"]
        self.assertGreater(agent, baseline)


if __name__ == "__main__":
    unittest.main()

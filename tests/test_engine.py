"""Diagnosis under ambiguity, marginalised ranking, and the hard gate."""

import unittest

from src import config
from src.engine import candidates as candidates_mod, constraints, ranker
from src.engine.diagnoser import diagnose, posterior_over_causes
from src.engine.policies import AgentPolicy
from src.models import LiveState

from .helpers import make_event


class DiagnosisTests(unittest.TestCase):
    def test_clean_code_yields_a_confident_posterior(self):
        posterior = posterior_over_causes("expired_card")
        self.assertAlmostEqual(sum(posterior.values()), 1.0, places=9)
        self.assertGreater(posterior["expired_card"], 0.95)

    def test_do_not_honor_is_genuinely_ambiguous(self):
        posterior = posterior_over_causes("do_not_honor")
        self.assertAlmostEqual(sum(posterior.values()), 1.0, places=9)
        self.assertEqual(set(posterior),
                         {"insufficient_funds", "fraud_suspected", "velocity_block"})
        # No cause should dominate -- that is what makes confidence meaningful.
        self.assertLess(max(posterior.values()), 0.55)

    def test_generic_decline_is_the_least_informative_code(self):
        generic = posterior_over_causes("generic_decline")
        dnh = posterior_over_causes("do_not_honor")
        self.assertLess(max(generic.values()), max(dnh.values()))

    def test_confidence_is_not_a_constant(self):
        """Gating on confidence is only meaningful if confidence actually
        moves. Four codes are emitted by a single cause and so pin at 1.0;
        the two ambiguous ones must sit well below that."""
        confidences = {
            diagnose(make_event(observed_code=code, true_cause="insufficient_funds")).confidence
            for code in config.OBSERVED_CODES
        }
        self.assertGreater(len(confidences), 1)
        self.assertGreater(max(confidences) - min(confidences), 0.5)
        self.assertLess(min(confidences), config.LOW_CONFIDENCE_THRESHOLD)


class MarginalisedRankerTests(unittest.TestCase):
    def setUp(self):
        self.live = LiveState()

    def test_no_action_is_always_priced_at_zero(self):
        event = make_event()
        c = ranker.price_action(event, posterior_over_causes("expired_card"), "no_action", self.live, day=0)
        self.assertEqual(c.expected_value, 0.0)

    def test_only_incremental_value_is_claimed(self):
        """Value is scaled by P(would NOT have self-cured), so a cause with a
        high self-cure rate yields less credit for the same uplift."""
        event = make_event(amount=1000.0)
        v_funds = ranker.value_under_cause(event, "insufficient_funds", "human_escalation", self.live, day=0)
        v_expired = ranker.value_under_cause(event, "expired_card", "human_escalation", self.live, day=0)
        # expired_card barely self-cures, insufficient_funds often does, and
        # human_escalation has comparable uplift for both.
        self.assertGreater(v_expired, v_funds)

    def test_repeat_of_the_same_action_is_worth_less(self):
        event = make_event(amount=2000.0)
        posterior = posterior_over_causes("expired_card")
        first = ranker.price_action(event, posterior, "card_update_prompt", LiveState(), day=0)
        again = ranker.price_action(event, posterior, "card_update_prompt",
                                    LiveState(action_counts={"card_update_prompt": 2}), day=0)
        self.assertGreater(first.expected_value, again.expected_value)

    def test_ambiguity_penalises_an_action_that_is_harmful_under_one_cause(self):
        """The core of the confidence-aware design: retrying is great for a
        velocity block and dangerous for a genuine fraud block, so under an
        ambiguous code the same action must score lower than it would if we
        knew it was only a velocity block."""
        event = make_event(amount=20000.0, true_cause="velocity_block",
                           observed_code="do_not_honor")
        ambiguous = posterior_over_causes("do_not_honor")
        certain = {"velocity_block": 1.0}

        under_ambiguity = ranker.price_action(event, ambiguous, "retry_now", self.live, day=0)
        under_certainty = ranker.price_action(event, certain, "retry_now", self.live, day=0)
        self.assertLess(under_ambiguity.expected_value, under_certainty.expected_value)

    def test_ranker_declines_to_act_when_nothing_clears_zero(self):
        # Tiny amount: every action's cost outweighs its marginal value.
        event = make_event(amount=55.0, true_cause="fraud_suspected",
                           observed_code="do_not_honor", local_hour=12)
        posterior = posterior_over_causes("do_not_honor")
        best, priced = ranker.rank(event, posterior,
                                   ["retry_now", "human_escalation", "no_action"], self.live, day=0)
        self.assertEqual(best.action, "no_action")


class ConstraintGateTests(unittest.TestCase):
    def setUp(self):
        self.live = LiveState()

    def test_opt_out_blocks_customer_contact_but_not_internal_escalation(self):
        event = make_event(opted_out=True)
        gate = constraints.apply_constraints(
            event, self.live, ["card_update_prompt", "human_escalation", "no_action"], day=0)
        self.assertNotIn("card_update_prompt", gate.survivors)
        self.assertIn("human_escalation", gate.survivors)

    def test_dispute_halts_everything_except_human_review(self):
        event = make_event(disputed=True)
        gate = constraints.apply_constraints(
            event, self.live, ["card_update_prompt", "retry_now", "human_escalation", "no_action"],
            day=0)
        self.assertTrue(gate.disputed)
        self.assertEqual(set(gate.survivors), {"no_action", "human_escalation"})

    def test_contact_cap_counts_live_touches_not_just_prior_ones(self):
        event = make_event(prior_contacts_14d=2)
        live = LiveState(prior_contacts=2, contacts_used=2)   # cap is 4
        gate = constraints.apply_constraints(
            event, live, ["card_update_prompt", "no_action"], day=6)
        self.assertNotIn("card_update_prompt", gate.survivors)
        self.assertIn(("card_update_prompt", "max_contacts_exceeded"), gate.blocked)

    def test_concession_offer_is_capped_like_any_other_contact(self):
        """Regression: concessions are delivered as messages, so they must
        consume the contact budget rather than being unlimited."""
        self.assertIn("installment_offer", config.CUSTOMER_CONTACT_ACTIONS)
        event = make_event(true_cause="insufficient_funds", amount=1000.0)
        live = LiveState(contacts_used=config.MAX_CONTACTS_PER_WINDOW)
        gate = constraints.apply_constraints(event, live, ["installment_offer", "no_action"], day=0)
        self.assertNotIn("installment_offer", gate.survivors)

    def test_agent_time_shifts_out_of_quiet_hours_instead_of_violating(self):
        event = make_event(local_hour=23)
        gate = constraints.apply_constraints(
            event, self.live, ["card_update_prompt", "no_action"], day=0, time_shift=True)
        self.assertFalse(constraints.in_quiet_hours(gate.send_hour))
        self.assertIn("card_update_prompt", gate.survivors)
        self.assertTrue(any("quiet_hours_timeshifted" in n for n in gate.notes))

    def test_fixed_slot_sender_is_blocked_during_quiet_hours(self):
        event = make_event(local_hour=23)
        gate = constraints.apply_constraints(
            event, self.live, ["card_update_prompt", "no_action"], day=0, time_shift=False)
        self.assertNotIn("card_update_prompt", gate.survivors)

    def test_concession_above_ceiling_raises_an_approval_task(self):
        event = make_event(true_cause="insufficient_funds",
                           amount=config.CONCESSION_CEILING + 1, local_hour=12)
        gate = constraints.apply_constraints(
            event, self.live, ["installment_offer", "no_action"], day=0)
        self.assertTrue(gate.force_human_approval)
        self.assertNotIn("installment_offer", gate.survivors)


class CandidateTests(unittest.TestCase):
    def test_candidates_span_every_plausible_cause_not_just_the_top_one(self):
        event = make_event(observed_code="do_not_honor", true_cause="velocity_block")
        diagnosis = diagnose(event)
        actions = candidates_mod.generate_candidates(event, diagnosis)
        # installment_offer only makes sense under insufficient_funds, which is
        # not the argmax cause here, but still carries real posterior weight.
        self.assertIn("installment_offer", actions)
        self.assertIn("no_action", actions)

    def test_tiny_balances_go_straight_to_write_off(self):
        event = make_event(amount=config.WRITE_OFF_THRESHOLD - 1)
        actions = candidates_mod.generate_candidates(event, diagnose(event))
        self.assertEqual(set(actions), {"no_action", "write_off"})


class SecondGateTests(unittest.TestCase):
    def test_low_confidence_on_a_high_value_case_goes_to_a_human(self):
        event = make_event(observed_code="generic_decline", true_cause="velocity_block",
                           amount=config.HIGH_VALUE_AMOUNT + 1, local_hour=12)
        decision = AgentPolicy().decide(event, diagnose(event), LiveState(), day=0)
        self.assertEqual(decision.action, "human_escalation")
        self.assertTrue(decision.human_review)
        self.assertEqual(decision.actor, "human")

    def test_same_ambiguity_on_a_small_case_stays_automated(self):
        event = make_event(observed_code="generic_decline", true_cause="velocity_block",
                           amount=900.0, local_hour=12)
        decision = AgentPolicy().decide(event, diagnose(event), LiveState(), day=0)
        self.assertNotEqual(decision.actor, "human")


if __name__ == "__main__":
    unittest.main()

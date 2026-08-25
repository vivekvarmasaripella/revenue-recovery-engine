"""The simulated world: hazard-driven self-cure and action response windows.

Everything the engine is not allowed to know lives here -- the true root
cause, the day the customer would have paid unprompted, whether a nudge will
land. The engine can only observe it through the ports, exactly as it would
observe a real processor.
"""

import hashlib
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from ... import config


def _rng(seed, event_id, purpose):
    """Fresh RNG stream keyed on (seed, event_id, purpose).

    Two deliberate properties:
    * Replay -- same seed reproduces byte-identically, so a policy-vs-policy
      delta is the policy's effect, not resampling noise.
    * Common random numbers -- the cure draw is keyed on the EVENT only, so
      every arm faces the identical counterfactual customer, and touch k
      faces the same luck in every arm. Variance reduction by construction.
    """
    h = hashlib.sha256(f"{seed}:{event_id}:{purpose}".encode()).hexdigest()
    return random.Random(int(h[:16], 16))


@dataclass
class _Case:
    event_id: str
    true_cause: str
    cure_day: Optional[int]
    resolutions: List[int] = field(default_factory=list)
    action_counts: Dict[str, int] = field(default_factory=dict)
    touch_index: int = 0


class SimulatedWorld:
    def __init__(self, seed, model_error=None, model_bias=None):
        self.seed = seed
        self.model_error = (config.MODEL_ERROR_DEFAULT if model_error is None
                            else model_error)
        self.model_bias = (config.MODEL_BIAS_DEFAULT if model_bias is None
                           else model_bias)
        # The world's OWN parameters. It must never read the engine's belief
        # tables directly: doing so handed the ranker a perfect model of the
        # outcomes it was being scored on.
        self._uplift, self._hazard = config.build_world_parameters(
            self.model_error, seed, self.model_bias)
        self._cases = {}

    # ------------------------------------------------------------ setup ----
    def open_case(self, case_ref, event):
        """Register a case. Called by the composition root, not the engine."""
        cure_day = self._sample_cure_day(event.true_root_cause, event.event_id)
        self._cases[case_ref] = _Case(
            event_id=event.event_id,
            true_cause=event.true_root_cause,
            cure_day=cure_day,
        )

    def _sample_cure_day(self, true_cause, event_id):
        """The day this customer would pay with NO intervention, or None.

        Drawn from a per-cause daily hazard rather than decided as a coin
        flip, so an intervention genuinely races the cure: contacting on day
        2 when the cure was landing on day 3 is a false positive we DISCOVER,
        not one assumed away at generation time.
        """
        rng = _rng(self.seed, event_id, "cure")
        for day, hazard in enumerate(self._hazard[true_cause]):
            if rng.random() < hazard:
                return day
        return None

    # ------------------------------------------------------- intervention ----
    def apply_intervention(self, case_ref, action, day):
        """Register an action and roll whether/when it pays off.

        Success is conditional on the customer not self-curing, decays with
        each repeat of the same action, and resolves over a response window
        instead of instantly -- which is what lets a 14-day contact cap
        actually bind rather than every sequence ending before touch 2.
        """
        case = self._cases[case_ref]
        repeat_index = case.action_counts.get(action, 0)
        case.action_counts[action] = repeat_index + 1
        touch_index = case.touch_index
        case.touch_index += 1

        uplift = self._uplift.get(case.true_cause, {}).get(action, 0.0)
        if uplift <= 0.0:
            return None

        effective = uplift * (config.REPEAT_DECAY ** repeat_index)
        rng = _rng(self.seed, case.event_id, f"action:{touch_index}")
        if rng.random() >= effective:
            return None

        offset = rng.choices(range(len(config.RESPONSE_DECAY)),
                             weights=config.RESPONSE_DECAY, k=1)[0]
        resolved = day + offset
        if resolved > config.HORIZON_DAYS:
            return None
        case.resolutions.append(resolved)
        return resolved

    # ------------------------------------------------------------ observe ----
    def settlement_day(self, case_ref, as_of_day):
        """Earliest day money arrived, by any route, at or before as_of_day."""
        case = self._cases[case_ref]
        days = [d for d in ([case.cure_day] + case.resolutions)
                if d is not None and d <= as_of_day]
        return min(days) if days else None

    # ------------------------------------------------- ground truth oracle ----
    def counterfactual(self, case_ref):
        """SIMULATION ONLY -- what control would have seen for this case.

        Never reachable from engine code; the reporting layer uses it to
        separate incremental recovery from money that was arriving anyway.
        In production this role is played by a real holdout arm.
        """
        case = self._cases[case_ref]
        return {
            "true_root_cause": case.true_cause,
            "cure_day": case.cure_day,
            "would_self_cure": case.cure_day is not None,
        }

    def attribution(self, case_ref):
        """Whether the recovery (if any) was ours or would have happened anyway.

        Ties go to self-cure: if our action resolves the same day the customer
        was going to pay regardless, we do not claim the credit.
        """
        case = self._cases[case_ref]
        settled = self.settlement_day(case_ref, config.HORIZON_DAYS)
        if settled is None:
            return None
        if case.cure_day is not None and settled >= case.cure_day:
            return "self_cure"
        return "action"

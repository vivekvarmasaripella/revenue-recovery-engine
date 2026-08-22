from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class CustomerState:
    """Standing facts about the customer, known before we act."""
    customer_id: str
    opted_out: bool = False
    disputed: bool = False
    prior_contacts_14d: int = 0      # contacts from OTHER campaigns already in the window
    local_hour: int = 12             # their local time when a naive sender would fire
    ltv_tier: str = "standard"       # standard | high


@dataclass
class LiveState:
    """Mutable per-event state that accumulates AS THE AGENT ACTS.

    This is what makes the stopping rules bind: caps are checked against
    prior contacts plus the contacts this run has already spent, not against
    a snapshot frozen at generation time.
    """
    prior_contacts: int = 0
    contacts_used: int = 0
    retries_used: int = 0
    action_counts: Dict[str, int] = field(default_factory=dict)

    @property
    def total_contacts(self):
        return self.prior_contacts + self.contacts_used


@dataclass
class RevenueAtRiskEvent:
    event_id: str
    source: str
    customer_id: str
    amount: float
    currency: str
    occurred_at: str
    observed_code: str               # what the gateway told us
    true_root_cause: str             # ground truth; simulator only, never read by the policy
    raw_payload: dict
    customer: CustomerState


@dataclass
class Diagnosis:
    event_id: str
    posterior: Dict[str, float]      # P(cause | observed code)
    top_cause: str
    confidence: float                # max posterior mass
    evidence: str
    method: str                      # "bayes_rule" | "llm"


@dataclass
class Candidate:
    action: str
    expected_value: float
    per_cause: Dict[str, float] = field(default_factory=dict)
    cost_breakdown: Dict[str, float] = field(default_factory=dict)


@dataclass
class Touch:
    day: int
    action: str
    expected_value: float
    cost: float
    resolves_on: Optional[int]


@dataclass
class Decision:
    event_id: str
    arm: str
    day: int
    candidates_considered: List[dict]
    constraints_applied: List[str]
    chosen_action: str
    expected_value: float
    rationale: str
    actor: str                       # "agent" | "human"
    decision_id: str = ""

    def __post_init__(self):
        if not self.decision_id:
            self.decision_id = f"{self.event_id}:{self.arm}:d{self.day}"


@dataclass
class Execution:
    decision_id: str
    idempotency_key: str
    status: str
    cost_incurred: float
    reversal_path: str

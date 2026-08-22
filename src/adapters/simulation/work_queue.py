"""WorkQueue backed by SimulatedWorld. Swap for Zendesk / Salesforce / console."""

from ...ports.work_queue import WorkItemReceipt, WorkQueue

# Actions that represent real recovery work a human performs on the case.
# Approval and review tasks are governance, not recovery, so they create a
# task without claiming any recovery uplift.
RECOVERY_ACTIONS = frozenset({"human_escalation"})


class SimulatedWorkQueue(WorkQueue):
    def __init__(self, world):
        self._world = world
        self._seen = {}
        self.items = []

    def enqueue(self, request):
        if request.idempotency_key in self._seen:
            return self._seen[request.idempotency_key]

        if request.action in RECOVERY_ACTIONS:
            self._world.apply_intervention(request.case_ref, request.action,
                                           request.requested_day)

        self.items.append(request)
        receipt = WorkItemReceipt(
            accepted=True,
            reference=f"sim_task_{request.idempotency_key[:12]}",
            detail=f"simulated {request.action} task ({request.priority}): {request.reason}",
        )
        self._seen[request.idempotency_key] = receipt
        return receipt

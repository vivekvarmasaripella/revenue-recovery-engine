"""Composition root: wires concrete adapters into the engine.

This is the ONLY module that imports both `engine` and `adapters`. Swapping
the simulator for a real processor is an edit to this file and nothing else.
"""

from .adapters.simulation.channel import SimulatedMessageChannel
from .adapters.simulation.gateway import SimulatedPaymentGateway
from .adapters.simulation.work_queue import SimulatedWorkQueue
from .adapters.simulation.world import SimulatedWorld
from .engine.diagnoser import diagnose
from .engine.executor import Executor
from .engine.orchestrator import RecoveryOrchestrator
from .engine.policies import AgentPolicy, BaselinePolicy, ControlPolicy

POLICIES = {
    "control": ControlPolicy,
    "baseline": BaselinePolicy,
    "agent": AgentPolicy,
}


def run_batch(events, seed, ledger, logger, arms=("control", "baseline", "agent"),
              model_error=None, model_bias=None):
    world = SimulatedWorld(seed, model_error=model_error, model_bias=model_bias)
    gateway = SimulatedPaymentGateway(world)
    channel = SimulatedMessageChannel(world)
    work_queue = SimulatedWorkQueue(world)

    executor = Executor(gateway, channel, work_queue, ledger, logger)
    orchestrator = RecoveryOrchestrator(gateway, executor, logger)

    for arm in arms:
        policy = POLICIES[arm]()
        for event in events:
            case_ref = f"{event.event_id}:{arm}"
            world.open_case(case_ref, event)

            diagnosis = diagnose(event)
            record = orchestrator.run_case(
                event=event, diagnosis=diagnosis, policy=policy,
                arm=arm, case_ref=case_ref,
            )

            # Ground truth is attached HERE, outside the engine, purely for
            # reporting. The policy never had access to any of it. In
            # production these three fields come from a real holdout arm
            # instead of an oracle.
            truth = world.counterfactual(case_ref)
            record["true_root_cause"] = truth["true_root_cause"]
            record["counterfactual_cure_day"] = truth["cure_day"]
            record["would_self_cure"] = truth["would_self_cure"]
            record["attributed_to"] = world.attribution(case_ref)
            record["diagnosis_correct"] = (
                record["diagnosis_top_cause"] == truth["true_root_cause"]
            )

            ledger.append(record)

    return ledger.records()

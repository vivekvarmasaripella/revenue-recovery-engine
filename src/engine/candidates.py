from .. import config


def generate_candidates(event, diagnosis):
    """Actions worth pricing for this event.

    Seeded from the union of actions plausible under any cause carrying
    meaningful posterior weight -- not just the argmax cause. The ranker then
    scores each one against the FULL posterior, so an action that only makes
    sense under a minority hypothesis still gets a fair hearing, and one that
    is harmful under a minority hypothesis still gets penalised.
    """
    if event.amount < config.WRITE_OFF_THRESHOLD:
        return ["no_action", "write_off"]

    actions = set()
    for cause, weight in diagnosis.posterior.items():
        if weight >= config.CANDIDATE_POSTERIOR_FLOOR:
            actions.update(config.ACTION_UPLIFT.get(cause, {}).keys())

    actions.add("no_action")
    return sorted(actions)

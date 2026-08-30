from langgraph.types import Command
from .approval import is_approved
from .audit import log_event


def _handle_apply_interrupt(payload: dict, get_answer) -> str:
    log_event(
        payload["site"], payload["issue_id"], "pending_approval",
        f"requested approval to write {payload['field_name']}="
        f"{payload['new_value']!r} to {payload['path']}",
        reason="restricted tier requires human sign-off before writing to Author",
    )
    answer = get_answer(payload)
    approved = is_approved(answer)
    log_event(
        payload["site"], payload["issue_id"],
        "human_approved" if approved else "human_denied",
        f"human {'approved' if approved else 'denied'} writing "
        f"{payload['field_name']}={payload['new_value']!r}",
        actor="human",
    )
    return answer


def _handle_publish_interrupt(payload: dict, get_answer) -> str:
    # One publish decision covers every issue that contributed a fix to
    # this page, so the same pending/decision events are logged once per
    # issue_id -- a human tracing any one of those issues end-to-end
    # should see the publish outcome in its own timeline, not have to
    # cross-reference a separate page-level log.
    for issue_id in payload["issue_ids"]:
        log_event(
            payload["site"], issue_id, "publish_pending",
            f"requested approval to publish {payload['path']} to Production",
            reason="publish requires human sign-off regardless of tier",
        )
    answer = get_answer(payload)
    approved = is_approved(answer)
    for issue_id in payload["issue_ids"]:
        log_event(
            payload["site"], issue_id,
            "human_approved_publish" if approved else "human_denied_publish",
            f"human {'approved' if approved else 'denied'} publishing {payload['path']}",
            actor="human",
        )
    return answer


def drive_to_completion(app, result: dict, config: dict, get_answer) -> dict:
    """
    Shared tail of a run: interrupt() pauses one issue or one page at a
    time, so a run with several pending decisions (in apply, in publish,
    or both) surfaces several interrupts in sequence -- apply's always
    come first, since apply runs before publish in the graph. Keep
    resuming, one interrupt at a time, until the graph reaches a real
    end state.

    get_answer(payload) -> str decides how each interrupt's answer is
    obtained. main.py passes a callback that prints the interrupt and
    reads real terminal input; tests pass a callback that looks the
    answer up from a dict, so different issues/pages in the same run can
    get different, scripted, repeatable answers without ever touching
    stdin.

    Each interrupt's payload carries a "kind" ("apply_approval" or
    "publish_approval") so this loop knows which audit events to log --
    the two payload shapes are different (one issue_id vs. several) and
    the events they produce are named differently, so dispatching
    explicitly here is clearer than trying to infer it from which keys
    happen to be present.

    pending_approval/human_approved/human_denied (apply) and
    publish_pending/human_approved_publish/human_denied_publish
    (publish) are all logged from here, not from inside their nodes in
    agent/graph.py -- this loop is the only place that observes each
    interrupt and each answer at the moment it actually happens. Logging
    them from a node's pass 2 instead would bunch every pending
    issue/page's timestamp to whenever the *last* one in the run was
    resolved, which is wrong when they're approved at different times
    (see apply()'s and publish()'s docstrings for the full reasoning,
    including the empirically-verified replay-duplication bug this
    two-pass split was designed around).
    """
    while "__interrupt__" in result:
        payload = result["__interrupt__"][0].value
        if payload.get("kind") == "publish_approval":
            answer = _handle_publish_interrupt(payload, get_answer)
        else:
            answer = _handle_apply_interrupt(payload, get_answer)
        result = app.invoke(Command(resume=answer), config=config)
    return result

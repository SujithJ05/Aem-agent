"""
Covers the end-to-end guarantee the audit trail exists for: every issue
that started in detect must have some terminal entry by the time the run
finishes, whatever tier or outcome it ended up with. Nothing should be
able to disappear between detection and the final state.
"""
from agent.audit import read_events

# The audit *event_type* for a human's denial is "human_denied" (logged
# from the driving loop) -- "declined_by_human" is the *apply_status*
# stored in state for that same outcome, not a literal event_type. Both
# names appear below on purpose, each in the layer where it actually
# exists.
EXPECTED_APPLY_STATUS = {
    "ISSUE-001": "applied",             # restricted, approved
    "ISSUE-002": "applied",             # review, LLM succeeds
    "ISSUE-003": "needs_human_fix",     # review, no confident link match
    "ISSUE-777": "declined_by_human",   # restricted, denied
    "ISSUE-555": "needs_human_fix",     # review, LLM call fails
    "ISSUE-333": "needs_human_fix",     # restricted (unrecognized issue_type, fail-safe default), no fix strategy exists either way
}

# Only ISSUE-001 and ISSUE-002 ever reach the publish gate (the only two
# with apply_status == "applied") -- approving one and denying the other
# exercises both of publish's terminal outcomes in the same run, on top
# of apply's own mix of outcomes.
EXPECTED_PUBLISH_STATUS = {
    "ISSUE-001": "published",
    "ISSUE-002": "publish_declined_by_human",
}

TERMINAL_EVENT_TYPES = {
    "fix_applied", "human_denied", "needs_human_fix", "write_failed",
    "published", "publish_declined_by_human", "publish_failed",
}


def test_every_detected_issue_reaches_a_terminal_audit_entry(
    mixed_outcome_adapter, mixed_llm_client, build_app, run_to_completion
):
    adapter = mixed_outcome_adapter
    app = build_app(adapter, mixed_llm_client)

    all_issue_ids = {i.issue_id for i in adapter.get_issues("client-main-site")}
    assert all_issue_ids == set(EXPECTED_APPLY_STATUS)

    result = run_to_completion(
        app,
        answers={"ISSUE-001": "y", "ISSUE-777": "n"},
        publish_answers={"/content/client-main-site/en/services": "y"},
    )

    by_id = {e["issue"].issue_id: e for e in result["classified"]}
    # Nothing disappeared between detect and the final state.
    assert set(by_id.keys()) == all_issue_ids

    for issue_id, expected_status in EXPECTED_APPLY_STATUS.items():
        assert by_id[issue_id]["apply_status"] == expected_status, issue_id

        events = read_events(issue_id=issue_id)
        assert events, f"{issue_id} has no audit trail at all"
        assert events[0].event_type == "issue_detected", (
            f"{issue_id}'s audit trail doesn't start at issue_detected: "
            f"{[e.event_type for e in events]}"
        )
        assert events[-1].event_type in TERMINAL_EVENT_TYPES, (
            f"{issue_id}'s audit trail doesn't end in a terminal event: "
            f"{[e.event_type for e in events]}"
        )

    for issue_id, expected_publish_status in EXPECTED_PUBLISH_STATUS.items():
        assert by_id[issue_id]["publish_status"] == expected_publish_status, issue_id

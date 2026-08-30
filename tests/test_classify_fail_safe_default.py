"""
Locks in classify()'s fail-safe default: an issue_type nothing has an
explicit rule for must classify as "restricted" (maximum caution), never
"safe" (zero caution). This was flipped from an earlier, backwards
default that fell through to "safe" -- an unrecognized issue_type got
the LEAST scrutiny instead of the most, exactly backwards from what a
fail-safe default should do. This test exists so that can't quietly
regress.
"""
from agent.audit import read_events


def test_unrecognized_issue_type_defaults_to_restricted_not_safe(
    unknown_issue_type_adapter, stub_llm_client, build_app, run_to_completion
):
    app = build_app(unknown_issue_type_adapter, stub_llm_client)

    # fix() has no strategy for this issue_type either, so no interrupt
    # is ever raised for it (see apply()'s pass 1: it only calls
    # interrupt() for entries with a valid proposal) -- the answers dict
    # is passed for safety/documentation, not because it's used.
    result = run_to_completion(app, answers={"ISSUE-UNKNOWN": "n"})

    assert len(result["classified"]) == 1
    entry = result["classified"][0]
    assert entry["issue"].issue_id == "ISSUE-UNKNOWN"
    assert entry["tier"] == "restricted"

    # Nothing gets written for it either way -- fix() has no strategy
    # for an unrecognized issue_type, so it's needs_human_fix regardless
    # of tier. That's a separate, pre-existing characteristic (see the
    # TODO in classify()); this test's job is specifically the tier.
    assert entry["apply_status"] == "needs_human_fix"
    assert unknown_issue_type_adapter.update_field_calls == []

    tier_event = next(
        e for e in read_events(issue_id="ISSUE-UNKNOWN") if e.event_type == "tier_assigned"
    )
    assert tier_event.detail == "tier=restricted"
    assert "unrecognized issue_type" in tier_event.reason

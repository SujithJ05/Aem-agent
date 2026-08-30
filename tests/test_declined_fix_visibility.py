"""
Covers the link resolver's "not confident enough to guess" case -- it
should be visible all the way through, never silently absent from the
final state or the audit trail.
"""
from agent.audit import read_events


def test_declined_link_fix_reaches_apply_and_audit_as_needs_human_fix(
    recording_adapter, stub_llm_client, build_app, run_to_completion
):
    app = build_app(recording_adapter, stub_llm_client)

    # ISSUE-003 is the oldpartner.example.com case: "oldpartner" doesn't
    # split into "old"+"partner" (no delimiter between them), so it
    # never matches the "partners" valid page -- resolve_broken_link()
    # correctly declines rather than guessing.
    result = run_to_completion(app, answers={"ISSUE-001": "y"})

    by_id = {e["issue"].issue_id: e for e in result["classified"]}
    assert "ISSUE-003" in by_id  # never silently absent from the final state

    entry = by_id["ISSUE-003"]
    assert entry["fix"] is not None  # a proposal WAS made, just an invalid one
    assert entry["fix"].valid is False
    assert entry["apply_status"] == "needs_human_fix"

    # Nothing was ever written for it.
    written_paths = [call[1] for call in recording_adapter.update_field_calls]
    assert entry["issue"].path not in written_paths

    event_types = [e.event_type for e in read_events(issue_id="ISSUE-003")]
    assert event_types == [
        "issue_detected", "tier_assigned", "fix_declined", "needs_human_fix",
    ]

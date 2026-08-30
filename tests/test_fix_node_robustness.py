"""
Covers the two other bugs found and fixed after the interrupt-replay
issue: an LLM failure crashing the whole run instead of just its own
issue, and get_valid_pages() being re-fetched once per broken-link issue
instead of once per run.
"""
from agent.audit import read_events


def test_llm_failure_is_isolated_to_its_own_issue(
    recording_adapter, failing_llm_client, build_app, run_to_completion
):
    app = build_app(recording_adapter, failing_llm_client)

    # Must not raise -- the original bug was an unhandled exception
    # here taking down the entire run, including unrelated issues.
    result = run_to_completion(app, answers={"ISSUE-001": "y"})

    by_id = {e["issue"].issue_id: e for e in result["classified"]}

    # Unrelated broken-link issues (nothing to do with the LLM) still
    # got processed normally.
    assert by_id["ISSUE-001"]["apply_status"] == "applied"
    assert recording_adapter.update_field_calls == [
        ("client-main-site", "/content/client-main-site/en/services", "broken_url", "/en/pricing")
    ]
    # ISSUE-003 fails for its own, unrelated reason (no confident link
    # match) -- distinguishing this from the LLM failure matters, so the
    # test doesn't accidentally pass for the wrong reason.
    assert by_id["ISSUE-003"]["apply_status"] == "needs_human_fix"
    assert "LLM" not in by_id["ISSUE-003"]["fix"].notes

    # The LLM-dependent issue failed gracefully, not silently and not
    # via a crash.
    assert by_id["ISSUE-002"]["apply_status"] == "needs_human_fix"
    assert by_id["ISSUE-002"]["fix"].valid is False
    assert "LLM call failed" in by_id["ISSUE-002"]["fix"].notes

    event_types = [e.event_type for e in read_events(issue_id="ISSUE-002")]
    assert event_types == [
        "issue_detected", "tier_assigned", "fix_declined", "needs_human_fix",
    ]


def test_get_valid_pages_called_once_per_run_not_once_per_issue(
    counting_adapter, stub_llm_client, build_app, run_to_completion
):
    app = build_app(counting_adapter, stub_llm_client)

    # Base mock data already has two broken_link issues (ISSUE-001,
    # ISSUE-003) -- exactly what's needed to tell "once per run" apart
    # from "once per issue" (a single broken-link issue couldn't).
    run_to_completion(app, answers={"ISSUE-001": "y"})

    assert counting_adapter.get_valid_pages_calls == 1

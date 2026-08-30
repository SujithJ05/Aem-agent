"""
Covers MockAEMAdapter's realism fix: update_field() must mutate the
mock's own state so a resolved issue stops being reported, instead of
the same adapter instance re-detecting and re-processing already-fixed
issues on every subsequent run.
"""
from agent.audit import read_events


def test_second_run_no_longer_reports_issues_resolved_in_first_run(
    recording_adapter, stub_llm_client, build_app, run_to_completion
):
    adapter = recording_adapter
    app = build_app(adapter, stub_llm_client)

    assert len(adapter._issues) == 3  # ISSUE-001, ISSUE-002, ISSUE-003

    # Run 1: resolve ISSUE-001 (broken link, approved at the apply gate)
    # and ISSUE-002 (meta description, always auto-applied at review
    # tier). ISSUE-003 never resolves -- no confident link match for
    # oldpartner.example.com -- so it should legitimately still be
    # reported afterward; it was never actually written.
    result_1 = run_to_completion(
        app,
        answers={"ISSUE-001": "y"},
        publish_answers={
            "/content/client-main-site/en/services": "y",
            "/content/client-main-site/en/blog/hiring-tips": "y",
        },
    )
    by_id_1 = {e["issue"].issue_id: e for e in result_1["classified"]}
    assert by_id_1["ISSUE-001"]["apply_status"] == "applied"
    assert by_id_1["ISSUE-002"]["apply_status"] == "applied"
    assert by_id_1["ISSUE-003"]["apply_status"] == "needs_human_fix"

    # The adapter's own internal state should now reflect the fixes --
    # not just the run's output.
    assert len(adapter._issues) == 1
    assert adapter._issues[0].issue_id == "ISSUE-003"
    assert adapter._pages["/content/client-main-site/en/blog/hiring-tips"]["meta_description"] != ""

    # Run 2: same adapter instance, brand new run. Only ISSUE-003 (never
    # actually resolved) should still be detected.
    result_2 = run_to_completion(app)
    remaining_ids = {e["issue"].issue_id for e in result_2["classified"]}
    assert remaining_ids == {"ISSUE-003"}

    # And it's traceable: ISSUE-001/ISSUE-002 have no second
    # issue_detected event from run 2 (each issue_id's audit trail is
    # append-only across BOTH runs, since they share one log file in
    # this test -- a second issue_detected would mean run 2 re-reported
    # something already fixed).
    for issue_id in ("ISSUE-001", "ISSUE-002"):
        detected_events = [
            e for e in read_events(issue_id=issue_id) if e.event_type == "issue_detected"
        ]
        assert len(detected_events) == 1, f"{issue_id} was re-detected in run 2"

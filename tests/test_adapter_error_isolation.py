"""
Covers the AEMAdapterError contract (aem_adapter/base.py): any adapter
call site in the graph (detect/fix/apply/publish) that raises
TransientAEMError or PermanentAEMError must isolate the failure to the
one issue/page it happened on, landing it at needs_human_fix with the
error logged -- never crashing the whole run. Uses FlakyMockAEMAdapter
(tests/conftest.py) to raise on one specific call while every other call
in the same run behaves normally, proving isolation actually happens
rather than just asserting the exception types exist.
"""
from aem_adapter.base import PermanentAEMError, TransientAEMError
from agent.audit import read_events


def test_get_issues_error_does_not_crash_and_is_flagged_not_silently_zero(
    flaky_adapter, stub_llm_client, build_app, run_to_completion
):
    # get_issues() is a whole-site call, not a per-issue one -- there's
    # nothing to isolate the failure *to* the way there is for a
    # per-issue/per-page call, so this only proves the run-level half of
    # the contract: it must not crash, and it must not silently present
    # as "site has zero issues" either (see
    # test_detect_failure_visibility.py for the dedicated test of that
    # distinction).
    flaky_adapter.fail_on["get_issues"] = {
        "client-main-site": TransientAEMError("Link Checker API unreachable"),
    }
    app = build_app(flaky_adapter, stub_llm_client)

    result = run_to_completion(app)

    assert result["classified"] == []
    assert result["detect_failed"] is True
    assert "Link Checker API unreachable" in result["detect_error"]

    events = read_events(site="client-main-site")
    detect_failed_events = [e for e in events if e.event_type == "detect_failed"]
    assert len(detect_failed_events) == 1
    assert "adapter error" in detect_failed_events[0].reason
    assert "Link Checker API unreachable" in detect_failed_events[0].reason


def test_update_field_error_is_isolated_to_its_own_issue(
    flaky_adapter, stub_llm_client, build_app, run_to_completion
):
    # ISSUE-001 (restricted, nav broken link) is the one being made to
    # fail here -- update_field raises once approved, as if AEM briefly
    # dropped the connection mid-write.
    flaky_adapter.fail_on["update_field"] = {
        "/content/client-main-site/en/services": TransientAEMError("timeout writing to Author"),
    }
    app = build_app(flaky_adapter, stub_llm_client)

    # Must not raise -- the whole point of the contract is that this
    # doesn't take down the run.
    result = run_to_completion(app, answers={"ISSUE-001": "y"})

    by_id = {e["issue"].issue_id: e for e in result["classified"]}

    # The issue whose write failed lands at needs_human_fix, not a crash
    # and not silently dropped.
    assert by_id["ISSUE-001"]["apply_status"] == "needs_human_fix"
    events = read_events(issue_id="ISSUE-001")
    assert events[-1].event_type == "needs_human_fix"
    assert "adapter error" in events[-1].reason
    assert "timeout writing to Author" in events[-1].reason

    # Unrelated issues in the same run were completely unaffected --
    # ISSUE-002 (meta description, review tier) still applied normally.
    assert by_id["ISSUE-002"]["apply_status"] == "applied"
    assert flaky_adapter.update_field_calls[-1] == (
        "client-main-site",
        "/content/client-main-site/en/blog/hiring-tips",
        "meta_description",
        by_id["ISSUE-002"]["fix"].new_value,
    )


def test_trigger_replication_error_is_isolated_to_its_own_page(
    flaky_adapter, stub_llm_client, build_app, run_to_completion
):
    # Both ISSUE-001 and ISSUE-002 get applied and reach the publish
    # gate. Only ISSUE-002's page is made to fail publishing.
    flaky_adapter.fail_on["trigger_replication"] = {
        "/content/client-main-site/en/blog/hiring-tips": PermanentAEMError("replication agent not configured"),
    }
    app = build_app(flaky_adapter, stub_llm_client)

    result = run_to_completion(
        app,
        answers={"ISSUE-001": "y"},
        publish_answers={
            "/content/client-main-site/en/services": "y",
            "/content/client-main-site/en/blog/hiring-tips": "y",
        },
    )

    by_id = {e["issue"].issue_id: e for e in result["classified"]}

    # The page whose publish failed lands at needs_human_fix.
    assert by_id["ISSUE-002"]["publish_status"] == "needs_human_fix"
    events = read_events(issue_id="ISSUE-002")
    assert events[-1].event_type == "needs_human_fix"
    assert "adapter error" in events[-1].reason
    assert "replication agent not configured" in events[-1].reason

    # The other approved page still published normally. (Only the
    # successful call is recorded -- FlakyMockAEMAdapter raises before
    # ever reaching RecordingAdapter's call-recording for the failing
    # one.)
    assert by_id["ISSUE-001"]["publish_status"] == "published"
    assert flaky_adapter.trigger_replication_calls == [
        ("client-main-site", "/content/client-main-site/en/services"),
    ]


def test_get_page_content_error_is_isolated_to_its_own_issue(
    flaky_adapter, stub_llm_client, build_app, run_to_completion
):
    flaky_adapter.fail_on["get_page_content"] = {
        "/content/client-main-site/en/blog/hiring-tips": TransientAEMError("Author unreachable"),
    }
    app = build_app(flaky_adapter, stub_llm_client)

    result = run_to_completion(app, answers={"ISSUE-001": "y"})

    by_id = {e["issue"].issue_id: e for e in result["classified"]}

    assert by_id["ISSUE-002"]["fix"].valid is False
    assert "adapter error" in by_id["ISSUE-002"]["fix"].notes
    assert by_id["ISSUE-002"]["apply_status"] == "needs_human_fix"

    # ISSUE-001, unrelated to this page, still applied normally.
    assert by_id["ISSUE-001"]["apply_status"] == "applied"


def test_get_valid_pages_error_is_isolated_to_broken_link_issues(
    flaky_adapter, stub_llm_client, build_app, run_to_completion
):
    flaky_adapter.fail_on["get_valid_pages"] = {
        "client-main-site": TransientAEMError("sitemap service unavailable"),
    }
    app = build_app(flaky_adapter, stub_llm_client)

    result = run_to_completion(app)

    by_id = {e["issue"].issue_id: e for e in result["classified"]}

    # Both broken-link issues (ISSUE-001, ISSUE-003) fail gracefully.
    for issue_id in ("ISSUE-001", "ISSUE-003"):
        assert by_id[issue_id]["fix"].valid is False
        assert "adapter error" in by_id[issue_id]["fix"].notes
        assert by_id[issue_id]["apply_status"] == "needs_human_fix"

    # The unrelated meta-description issue is completely unaffected --
    # it never calls get_valid_pages at all.
    assert by_id["ISSUE-002"]["apply_status"] == "applied"

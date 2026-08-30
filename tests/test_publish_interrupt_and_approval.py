"""
Mirrors test_interrupt_and_approval.py, but for the publish gate: the
same two-pass structure as apply() is used in publish() from the start,
specifically to prevent the duplicate-trigger bug that was found (and
fixed) in apply() from reappearing here. These tests exist so that stays
true, not just believed.
"""
import uuid

from langgraph.types import Command

from agent.audit import read_events

# TwoRestrictedAdapter (base MockAEMAdapter + ISSUE-999) gives 3 distinct
# applied pages once both restricted issues are approved at the apply
# gate: ISSUE-001's page, ISSUE-999's page, and ISSUE-002's page (review
# tier, always auto-applied regardless of the restricted issues). That's
# exactly what's needed here -- 3 pages pending publish approval in one
# run, not just 1.
SERVICES_PATH = "/content/client-main-site/en/services"
ABOUT_PATH = "/content/client-main-site/en/about"
HIRING_TIPS_PATH = "/content/client-main-site/en/blog/hiring-tips"


def _apply_both(app, config):
    """Fast-forwards through both apply-gate interrupts (approving both),
    landing at the first publish-gate interrupt. Not the focus of these
    tests, so factored out rather than repeated in every test."""
    result = app.invoke(
        {"site": "client-main-site", "issues": [], "classified": []}, config=config
    )
    assert result["__interrupt__"][0].value["kind"] == "apply_approval"
    result = app.invoke(Command(resume="y"), config=config)
    assert result["__interrupt__"][0].value["kind"] == "apply_approval"
    result = app.invoke(Command(resume="y"), config=config)
    return result


def test_multiple_pages_each_publish_exactly_once(
    two_restricted_adapter, stub_llm_client, build_app, run_to_completion
):
    adapter = two_restricted_adapter
    app = build_app(adapter, stub_llm_client)

    result = run_to_completion(
        app,
        answers={"ISSUE-001": "y", "ISSUE-999": "y"},
        publish_answers={SERVICES_PATH: "y", ABOUT_PATH: "y", HIRING_TIPS_PATH: "y"},
    )

    by_id = {e["issue"].issue_id: e for e in result["classified"]}
    assert by_id["ISSUE-001"]["publish_status"] == "published"
    assert by_id["ISSUE-999"]["publish_status"] == "published"
    assert by_id["ISSUE-002"]["publish_status"] == "published"

    # The bug this structure exists to prevent: a trigger_replication()
    # call positioned before a later interrupt() in the same node
    # replaying once per subsequent resume. With 3 pending pages there
    # are 2 "later" resumes to replay against -- a regression here would
    # show up as more than 3 calls, or a page published more than once.
    assert len(adapter.trigger_replication_calls) == 3
    assert len(set(adapter.trigger_replication_calls)) == 3
    assert {call[1] for call in adapter.trigger_replication_calls} == {
        SERVICES_PATH, ABOUT_PATH, HIRING_TIPS_PATH,
    }

    for issue_id in ("ISSUE-001", "ISSUE-999", "ISSUE-002"):
        event_types = [e.event_type for e in read_events(issue_id=issue_id)]
        assert event_types.count("published") == 1
        assert event_types.count("publish_pending") == 1
        assert event_types.count("human_approved_publish") == 1


def test_approving_one_page_does_not_retrigger_another_pending_page(
    two_restricted_adapter, stub_llm_client, build_app
):
    """
    Drives all 3 publish interrupts one at a time by hand, proving the
    two-pass deferral directly (not just its end result): pass 1 (see
    publish()'s docstring in agent/graph.py) collects every pending
    page's decision before pass 2 calls trigger_replication() for any of
    them, so nothing is published until every pending page in the run is
    resolved -- not "each page publishes right after its own interrupt
    is answered," which would be the intuitive-but-wrong expectation
    (the same one apply()'s equivalent test guards against).
    """
    adapter = two_restricted_adapter
    app = build_app(adapter, stub_llm_client)
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}

    result = _apply_both(app, config)

    assert adapter.trigger_replication_calls == []
    assert result["__interrupt__"][0].value["kind"] == "publish_approval"
    first_path = result["__interrupt__"][0].value["path"]

    result = app.invoke(Command(resume="y"), config=config)
    assert adapter.trigger_replication_calls == []  # pass 2 hasn't run yet
    assert result["__interrupt__"][0].value["kind"] == "publish_approval"
    second_path = result["__interrupt__"][0].value["path"]
    assert second_path != first_path

    result = app.invoke(Command(resume="y"), config=config)
    assert adapter.trigger_replication_calls == []  # still one more page pending
    assert result["__interrupt__"][0].value["kind"] == "publish_approval"
    third_path = result["__interrupt__"][0].value["path"]
    assert third_path not in (first_path, second_path)

    result = app.invoke(Command(resume="y"), config=config)
    # All 3 decisions now resolved -- pass 2 runs once, publishing all 3
    # pages together, each exactly once.
    assert "__interrupt__" not in result
    assert len(adapter.trigger_replication_calls) == 3
    assert {call[1] for call in adapter.trigger_replication_calls} == {
        first_path, second_path, third_path
    }


def test_mixed_publish_approve_one_deny_another(
    two_restricted_adapter, stub_llm_client, build_app, run_to_completion
):
    adapter = two_restricted_adapter
    app = build_app(adapter, stub_llm_client)

    result = run_to_completion(
        app,
        answers={"ISSUE-001": "y", "ISSUE-999": "y"},
        publish_answers={
            SERVICES_PATH: "y",       # ISSUE-001's page -> approve
            ABOUT_PATH: "n",          # ISSUE-999's page -> deny
            HIRING_TIPS_PATH: "y",    # ISSUE-002's page -> approve
        },
    )

    by_id = {e["issue"].issue_id: e for e in result["classified"]}
    assert by_id["ISSUE-001"]["publish_status"] == "published"
    assert by_id["ISSUE-999"]["publish_status"] == "publish_declined_by_human"
    assert by_id["ISSUE-002"]["publish_status"] == "published"

    # Only the approved pages were published, each exactly once. The
    # denied page's write (from apply, unrelated to publish) still
    # happened -- publish only ever governs trigger_replication(), never
    # update_field() -- but it was never published.
    published_paths = {call[1] for call in adapter.trigger_replication_calls}
    assert published_paths == {SERVICES_PATH, HIRING_TIPS_PATH}
    assert len(adapter.trigger_replication_calls) == 2  # not published twice each either

    approved_page_events = [e.event_type for e in read_events(issue_id="ISSUE-001")]
    denied_page_events = [e.event_type for e in read_events(issue_id="ISSUE-999")]
    assert approved_page_events[-1] == "published"
    assert denied_page_events[-1] == "publish_declined_by_human"
    assert "published" not in denied_page_events


def test_publish_only_considers_applied_issues_not_declined_or_needs_human_fix(
    two_restricted_adapter, stub_llm_client, build_app, run_to_completion
):
    """
    ISSUE-003 (declined fix, review tier, needs_human_fix) and whichever
    restricted issue gets denied at apply never reach "applied" -- so
    neither should ever trigger a publish_pending interrupt at all.
    """
    adapter = two_restricted_adapter
    app = build_app(adapter, stub_llm_client)

    result = run_to_completion(
        app,
        answers={"ISSUE-001": "y", "ISSUE-999": "n"},
        publish_answers={SERVICES_PATH: "y", HIRING_TIPS_PATH: "y"},
    )

    by_id = {e["issue"].issue_id: e for e in result["classified"]}
    assert "publish_status" not in by_id["ISSUE-003"]
    assert "publish_status" not in by_id["ISSUE-999"]  # denied at apply, never reached publish

    for issue_id in ("ISSUE-003", "ISSUE-999"):
        event_types = [e.event_type for e in read_events(issue_id=issue_id)]
        assert "publish_pending" not in event_types

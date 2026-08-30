"""
Covers the exact bug found and fixed while building the apply node: a
side effect (a write, an audit log entry) placed before or between
interrupt() calls in a loop re-executes on every later resume in the
same run. See apply()'s docstring in agent/graph.py for the full story.
These tests exist so that bug can't come back silently.
"""
import uuid

from langgraph.types import Command

from agent.audit import read_events
from conftest import GOOD_META_DESCRIPTION

# TwoRestrictedAdapter is MockAEMAdapter plus ISSUE-999. The base mock
# data's ISSUE-002 (missing_meta_description, review tier) is present in
# every one of these runs too, and gets auto-applied independently of
# whatever happens to the restricted issues -- every expected call list
# below accounts for it explicitly, rather than assuming these two
# restricted issues are the only things being written.
ISSUE_001_WRITE = ("client-main-site", "/content/client-main-site/en/services", "broken_url", "/en/pricing")
ISSUE_002_WRITE = ("client-main-site", "/content/client-main-site/en/blog/hiring-tips", "meta_description", GOOD_META_DESCRIPTION)
ISSUE_999_WRITE = ("client-main-site", "/content/client-main-site/en/about", "broken_url", "/en/services")


def test_two_restricted_issues_each_write_and_log_exactly_once(
    two_restricted_adapter, stub_llm_client, build_app, run_to_completion
):
    adapter = two_restricted_adapter
    app = build_app(adapter, stub_llm_client)

    # Also approve publish for all 3 resulting pages, so this test can
    # assert on the full, clean end-to-end trail through both gates --
    # exactly-once behavior matters just as much for publish's
    # trigger_replication() as it does for apply's update_field(), and
    # publish uses the identical two-pass structure for the same reason.
    result = run_to_completion(
        app,
        answers={"ISSUE-001": "y", "ISSUE-999": "y"},
        publish_answers={
            "/content/client-main-site/en/services": "y",
            "/content/client-main-site/en/blog/hiring-tips": "y",
            "/content/client-main-site/en/about": "y",
        },
    )

    by_id = {e["issue"].issue_id: e for e in result["classified"]}
    assert by_id["ISSUE-001"]["apply_status"] == "applied"
    assert by_id["ISSUE-999"]["apply_status"] == "applied"
    assert by_id["ISSUE-001"]["publish_status"] == "published"
    assert by_id["ISSUE-999"]["publish_status"] == "published"

    # The actual bug: a side effect positioned before a later interrupt()
    # in the same node replayed once per subsequent resume. With 2
    # restricted issues (apply) and 3 pending pages (publish) there's
    # always at least one "later" resume to replay against -- a
    # regression here would show up as extra calls, not these exact
    # sequences.
    assert adapter.update_field_calls == [ISSUE_001_WRITE, ISSUE_002_WRITE, ISSUE_999_WRITE]
    assert len(adapter.trigger_replication_calls) == 3
    assert len(set(adapter.trigger_replication_calls)) == 3  # each page exactly once

    # Same duplication risk applies to audit log entries, not just the
    # underlying writes/publishes -- no event_type should repeat for
    # either issue across the whole trail, apply AND publish stages.
    for issue_id in ("ISSUE-001", "ISSUE-999"):
        event_types = [e.event_type for e in read_events(issue_id=issue_id)]
        assert len(event_types) == len(set(event_types)), (
            f"{issue_id} has duplicate audit event types: {event_types}"
        )
        assert event_types == [
            "issue_detected", "tier_assigned", "fix_proposed",
            "pending_approval", "human_approved", "fix_applied",
            "publish_pending", "human_approved_publish", "published",
        ]


def test_approving_one_restricted_issue_does_not_retrigger_another(
    two_restricted_adapter, stub_llm_client, build_app
):
    """
    Drives the two interrupts one at a time by hand. This also proves
    the two-pass design directly, not just its end result: pass 1 (see
    apply()'s docstring in agent/graph.py) collects every restricted-tier
    decision before pass 2 writes anything at all, so resuming ISSUE-001
    alone does NOT write ISSUE-001's fix yet -- ISSUE-999's interrupt is
    still unresolved, so pass 2 hasn't run. Only once both are resolved
    does pass 2 run, once, writing everything together.

    (The intuitive-but-wrong expectation here would be "each write
    happens right after its own interrupt is answered" -- that's not
    how the fix is structured, and this test exists partly to make that
    explicit rather than leave it implicit in the docstring alone.)
    """
    adapter = two_restricted_adapter
    app = build_app(adapter, stub_llm_client)
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}

    result = app.invoke(
        {"site": "client-main-site", "issues": [], "classified": []}, config=config
    )
    assert "__interrupt__" in result
    assert result["__interrupt__"][0].value["issue_id"] == "ISSUE-001"

    result = app.invoke(Command(resume="y"), config=config)
    assert adapter.update_field_calls == []  # pass 2 hasn't run yet
    assert "__interrupt__" in result
    assert result["__interrupt__"][0].value["issue_id"] == "ISSUE-999"

    result = app.invoke(Command(resume="y"), config=config)
    # Now that both restricted decisions are resolved, pass 2 runs once
    # and writes everything -- ISSUE-001, ISSUE-002 (unrelated review
    # issue), and ISSUE-999 -- each exactly once.
    assert adapter.update_field_calls == [ISSUE_001_WRITE, ISSUE_002_WRITE, ISSUE_999_WRITE]


def test_restricted_issue_denied_leaves_it_unwritten(
    two_restricted_adapter, stub_llm_client, build_app, run_to_completion
):
    adapter = two_restricted_adapter
    app = build_app(adapter, stub_llm_client)

    result = run_to_completion(app, answers={"ISSUE-001": "n", "ISSUE-999": "n"})

    by_id = {e["issue"].issue_id: e for e in result["classified"]}
    assert by_id["ISSUE-001"]["apply_status"] == "declined_by_human"
    assert by_id["ISSUE-999"]["apply_status"] == "declined_by_human"
    # Neither restricted issue was written -- only ISSUE-002 (review
    # tier, unrelated to either denial) still gets auto-applied.
    assert adapter.update_field_calls == [ISSUE_002_WRITE]

    for issue_id in ("ISSUE-001", "ISSUE-999"):
        event_types = [e.event_type for e in read_events(issue_id=issue_id)]
        assert event_types == [
            "issue_detected", "tier_assigned", "fix_proposed",
            "pending_approval", "human_denied",
        ]
        assert "fix_applied" not in event_types


def test_mixed_run_one_approved_one_denied(
    two_restricted_adapter, stub_llm_client, build_app, run_to_completion
):
    adapter = two_restricted_adapter
    app = build_app(adapter, stub_llm_client)

    result = run_to_completion(app, answers={"ISSUE-001": "y", "ISSUE-999": "n"})

    by_id = {e["issue"].issue_id: e for e in result["classified"]}
    assert by_id["ISSUE-001"]["apply_status"] == "applied"
    assert by_id["ISSUE-999"]["apply_status"] == "declined_by_human"

    # The approved restricted issue and the unrelated review issue both
    # get written; the denied restricted issue does not.
    assert adapter.update_field_calls == [ISSUE_001_WRITE, ISSUE_002_WRITE]

    approved_events = [e.event_type for e in read_events(issue_id="ISSUE-001")]
    denied_events = [e.event_type for e in read_events(issue_id="ISSUE-999")]
    # ISSUE-001 got applied, so its page reaches the (separate) publish
    # gate too -- no publish_answers given here, so it defaults to
    # denied there. That's fine: this test's focus is the apply-stage
    # approve/deny mix, so it checks human_approved is immediately
    # followed by fix_applied wherever that lands in the trail, rather
    # than asserting the trail's exact final events.
    fix_applied_idx = approved_events.index("fix_applied")
    assert approved_events[fix_applied_idx - 1] == "human_approved"
    # ISSUE-999 was denied at apply and never reaches publish at all --
    # human_denied really is its last, terminal event.
    assert denied_events[-1] == "human_denied"
    assert "fix_applied" not in denied_events

"""
Covers the bounded retry added to _fix_missing_meta_description: a draft
that fails validation gets exactly one retry against the same prompt and
the same strict validator, not zero and not unbounded. Both attempts must
show up in the audit trail (event_type="fix_retry") so a human reading
the trail can see a retry happened, not just the final outcome.
"""
from agent.audit import read_events
from llm_client.base import LLMClient

# Deliberately fails validate_meta_description(): contains a preamble
# pattern ("Here's") that the validator rejects outright regardless of
# content, so it's an unambiguous "bad draft", not a borderline case.
BAD_DRAFT = "Here's a meta description: hiring tips for founders."

# Grounded in MockAEMAdapter's hiring-tips page content (see conftest.py's
# GOOD_META_DESCRIPTION) so it passes validate_meta_description() cleanly.
GOOD_DRAFT = (
    "Hiring tips for startup founders: lessons learned scaling from 2 to 40 people."
)


class FailOnceThenSucceedLLMClient(LLMClient):
    """Returns a draft that fails validation on the first call, then a
    good draft on every call after that -- proves the retry path is
    actually exercised (not just present in the code) and that the
    second attempt's result is the one that ships."""

    def __init__(self):
        self.calls = 0

    def generate(self, prompt, *, system=None):
        self.calls += 1
        if self.calls == 1:
            return BAD_DRAFT
        return GOOD_DRAFT


class AlwaysFailValidationLLMClient(LLMClient):
    """Returns a draft that fails validation on every call -- proves the
    retry budget is exactly one, not unbounded: exactly 2 calls total,
    landing at needs_human_fix rather than looping."""

    def __init__(self):
        self.calls = 0

    def generate(self, prompt, *, system=None):
        self.calls += 1
        return BAD_DRAFT


def test_retry_recovers_from_one_failed_validation(
    recording_adapter, build_app, run_to_completion
):
    llm_client = FailOnceThenSucceedLLMClient()
    app = build_app(recording_adapter, llm_client)

    result = run_to_completion(app, answers={"ISSUE-001": "y"})

    by_id = {e["issue"].issue_id: e for e in result["classified"]}
    entry = by_id["ISSUE-002"]

    # The retry path was actually exercised: generate() was called
    # twice, not once.
    assert llm_client.calls == 2

    # And it landed correctly fixed, using the second (good) draft.
    assert entry["fix"].valid is True
    assert entry["fix"].new_value == GOOD_DRAFT
    assert entry["apply_status"] == "applied"
    assert (
        "client-main-site",
        "/content/client-main-site/en/blog/hiring-tips",
        "meta_description",
        GOOD_DRAFT,
    ) in recording_adapter.update_field_calls

    # Both attempts are visible in the audit trail, not just the final
    # outcome: the failed first draft and the recovered second one.
    events = read_events(issue_id="ISSUE-002")
    retry_events = [e for e in events if e.event_type == "fix_retry"]
    assert len(retry_events) == 2
    assert "attempt=1 failed validation, retrying once" in retry_events[0].detail
    assert "attempt=2 passed validation after retry" in retry_events[1].detail
    # Only the detect/classify/fix/apply portion of the trail is asserted
    # here -- ISSUE-002 goes on to the publish gate too since it was
    # applied, which isn't what this test is about.
    event_types = [e.event_type for e in events][:6]
    assert event_types == [
        "issue_detected", "tier_assigned", "fix_retry", "fix_retry",
        "fix_proposed", "fix_applied",
    ]


def test_retry_gives_up_after_exactly_one_retry(
    recording_adapter, build_app, run_to_completion
):
    llm_client = AlwaysFailValidationLLMClient()
    app = build_app(recording_adapter, llm_client)

    result = run_to_completion(app, answers={"ISSUE-001": "y"})

    by_id = {e["issue"].issue_id: e for e in result["classified"]}
    entry = by_id["ISSUE-002"]

    # Exactly one retry -- 2 calls total, never more.
    assert llm_client.calls == 2

    assert entry["fix"].valid is False
    assert entry["apply_status"] == "needs_human_fix"

    events = read_events(issue_id="ISSUE-002")
    retry_events = [e for e in events if e.event_type == "fix_retry"]
    assert len(retry_events) == 2
    assert "attempt=1 failed validation, retrying once" in retry_events[0].detail
    assert "attempt=2 failed validation, giving up after retry" in retry_events[1].detail
    event_types = [e.event_type for e in events]
    assert event_types == [
        "issue_detected", "tier_assigned", "fix_retry", "fix_retry",
        "fix_declined", "needs_human_fix",
    ]

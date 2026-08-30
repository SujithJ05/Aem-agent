import sqlite3
import uuid
from typing import Dict

import pytest

from aem_adapter.base import Issue
from aem_adapter.mock import MockAEMAdapter
from llm_client.base import LLMClient
from agent import audit as audit_module
from agent import generation_examples as generation_examples_module
from agent import pending_runs as pending_runs_module
from agent.checkpoint import make_checkpointer
from agent.generation import build_generation_graph
from agent.graph import build_graph
from agent.runner import drive_to_completion

# The exact fixed response used throughout manual testing while building
# the fix/apply nodes -- grounded in the mock's hiring-tips page content,
# so it passes validate_meta_description() as-is.
GOOD_META_DESCRIPTION = (
    "Hiring tips for startup founders: lessons learned scaling from 2 to 40 people."
)

# Embedding this in a page's title makes MixedLLMClient (below) fail for
# that one page's prompt, without needing per-issue wiring into the LLM
# client itself -- the client only ever sees a rendered prompt string.
FAIL_MARKER = "TRIGGER_LLM_FAILURE_MARKER"


class StubLLMClient(LLMClient):
    """Always returns GOOD_META_DESCRIPTION -- the same stand-in used
    throughout manual testing in place of a live Ollama server."""

    def generate(self, prompt, *, system=None):
        return GOOD_META_DESCRIPTION


class FailingLLMClient(LLMClient):
    """Simulates the LLM backend being completely unreachable, for every
    call -- same as the manual test that found the original bug."""

    def generate(self, prompt, *, system=None):
        raise ConnectionError("Ollama is not reachable (simulated)")


class MixedLLMClient(LLMClient):
    """Succeeds like StubLLMClient, except for a prompt built from a page
    whose title contains FAIL_MARKER -- lets one run exercise both a
    successful and a failed LLM call side by side."""

    def generate(self, prompt, *, system=None):
        if FAIL_MARKER in prompt:
            raise ConnectionError("Ollama is not reachable (simulated)")
        return GOOD_META_DESCRIPTION


class RecordingAdapter(MockAEMAdapter):
    """
    MockAEMAdapter that records every update_field() and
    trigger_replication() call. The final `classified` state looks the
    same whether a field was written (or a page published) once or three
    times -- it wouldn't have caught the interrupt-replay duplication
    bug this project actually hit, twice (once in apply, structurally
    prevented in publish from the start using the same fix). Recording
    calls lets tests assert *how many times* and *with what arguments*,
    not just the end result. Every specialized adapter below builds on
    this rather than MockAEMAdapter directly, so call recording is never
    something a test has to opt into separately.
    """

    def __init__(self):
        super().__init__()
        self.update_field_calls = []
        self.trigger_replication_calls = []
        self.create_page_calls = []

    def update_field(self, site, path, field_name, value):
        self.update_field_calls.append((site, path, field_name, value))
        return super().update_field(site, path, field_name, value)

    def trigger_replication(self, site, path):
        self.trigger_replication_calls.append((site, path))
        return super().trigger_replication(site, path)

    def create_page(self, site, path, content):
        self.create_page_calls.append((site, path, content))
        return super().create_page(site, path, content)


class FlakyMockAEMAdapter(RecordingAdapter):
    """
    RecordingAdapter that can be told to raise a specific AEMAdapterError
    on a specific call, so a test can prove adapter-error isolation
    actually happens for one issue/page -- not just that
    TransientAEMError/PermanentAEMError exist as types -- while every
    other call in the same run behaves normally.

    fail_on maps a method name ("get_issues", "get_page_content",
    "get_valid_pages", "update_field", "trigger_replication") to a dict
    of {identifying_key: exception_to_raise}. The identifying key is
    `site` for get_issues/get_valid_pages (whole-site calls) and `path`
    for the rest (per-issue/per-page calls) -- whatever argument
    actually distinguishes one call to that method from another. A call
    whose key isn't in the configured dict behaves exactly like the
    underlying RecordingAdapter/MockAEMAdapter, so a test only has to
    configure the one call it wants to fail.
    """

    def __init__(self):
        super().__init__()
        self.fail_on: Dict[str, Dict[str, Exception]] = {}

    def _maybe_raise(self, method: str, key: str) -> None:
        exc = self.fail_on.get(method, {}).get(key)
        if exc is not None:
            raise exc

    def get_issues(self, site):
        self._maybe_raise("get_issues", site)
        return super().get_issues(site)

    def get_page_content(self, site, path):
        self._maybe_raise("get_page_content", path)
        return super().get_page_content(site, path)

    def get_valid_pages(self, site):
        self._maybe_raise("get_valid_pages", site)
        return super().get_valid_pages(site)

    def update_field(self, site, path, field_name, value):
        self._maybe_raise("update_field", path)
        return super().update_field(site, path, field_name, value)

    def trigger_replication(self, site, path):
        self._maybe_raise("trigger_replication", path)
        return super().trigger_replication(site, path)


class TwoRestrictedAdapter(RecordingAdapter):
    """RecordingAdapter plus a second nav-broken-link issue, so a run has
    two restricted-tier issues instead of one. One restricted issue alone
    can't exercise the interrupt-replay duplication bug that was actually
    found in this project -- that only shows up with two or more
    interrupts in the same run (see apply()'s docstring in
    agent/graph.py). Resolves deterministically to /en/services, the
    same way ISSUE-001 resolves to /en/pricing."""

    def __init__(self):
        super().__init__()
        self._issues.append(
            Issue(
                issue_id="ISSUE-999",
                site="client-main-site",
                path="/content/client-main-site/en/about",
                issue_type="broken_link",
                detail="Second nav link, for testing multiple restricted issues",
                evidence={"broken_url": "/en/old-services", "found_in": "nav"},
            )
        )


class UnknownIssueTypeAdapter(RecordingAdapter):
    """A single issue whose issue_type nothing in classify() or fix()
    has a rule for. Used to lock in classify()'s fail-safe default:
    an unrecognized issue_type must classify as "restricted" (maximum
    caution), never "safe" (zero caution) -- nobody has reasoned about
    it yet, so it shouldn't get the least scrutiny. Replaces the issue
    list entirely rather than appending, so the test stays focused on
    this one issue instead of also asserting on the base mock's three."""

    def __init__(self):
        super().__init__()
        self._issues = [
            Issue(
                issue_id="ISSUE-UNKNOWN",
                site="client-main-site",
                path="/content/client-main-site/en/mystery-page",
                issue_type="made_up_issue_type",
                detail="An issue type nothing in classify()/fix() has a rule for",
                evidence={},
            )
        ]


class CountingAdapter(RecordingAdapter):
    """RecordingAdapter that also counts get_valid_pages() calls. No
    extra issues needed -- the base mock data already has two
    broken_link issues (ISSUE-001, ISSUE-003), which is exactly what's
    needed to tell "once per run" apart from "once per issue"."""

    def __init__(self):
        super().__init__()
        self.get_valid_pages_calls = 0

    def get_valid_pages(self, site):
        self.get_valid_pages_calls += 1
        return super().get_valid_pages(site)


class MixedOutcomeAdapter(RecordingAdapter):
    """
    A richer mix of issues for the end-to-end audit-completeness test:
    restricted+approved, restricted+denied, review+applied,
    review+declined-fix, review+LLM-failure, and one unrecognized
    issue_type. Every combination here is one the real classify() /
    fix() / apply() code can actually produce.

    The unrecognized-issue_type case (ISSUE-333) exercises classify()'s
    fail-safe default, which assigns "restricted" (not "safe") to any
    issue_type nothing has an explicit rule for -- see
    test_classify_fail_safe_default.py for the dedicated test of that
    behavior itself. fix() has no strategy for it either way (it only
    knows "broken_link" and "missing_meta_description"), so it still
    ends up needs_human_fix regardless of tier -- this fixture is just
    making sure that outcome is visible end-to-end, not testing the tier
    assignment again.

    Note "safe" tier is currently unreachable by any rule in classify()
    at all -- see the TODO on its default branch: which issue types are
    genuinely safe enough for zero-touch autonomy is a deliberate future
    decision, not something any rule defaults into today.
    """

    def __init__(self):
        super().__init__()
        self._issues.append(
            Issue(
                issue_id="ISSUE-777",
                site="client-main-site",
                path="/content/client-main-site/en/contact",
                issue_type="broken_link",
                detail="Second restricted link, to be denied in this test",
                evidence={"broken_url": "/en/old-about", "found_in": "nav"},
            )
        )
        self._issues.append(
            Issue(
                issue_id="ISSUE-555",
                site="client-main-site",
                path="/content/client-main-site/en/blog/failing-page",
                issue_type="missing_meta_description",
                detail="Page whose LLM draft will fail",
                evidence={},
            )
        )
        self._pages["/content/client-main-site/en/blog/failing-page"] = {
            "title": FAIL_MARKER,
            "body": "Content that's never reached because the LLM call fails first.",
            "meta_description": "",
        }
        self._issues.append(
            Issue(
                issue_id="ISSUE-333",
                site="client-main-site",
                path="/content/client-main-site/en/duplicate-page",
                issue_type="duplicate_content",
                detail="Unhandled issue type, for completeness testing",
                evidence={},
            )
        )


@pytest.fixture(autouse=True)
def isolated_audit_log(tmp_path, monkeypatch):
    """
    Every test gets its own throwaway audit log file, never the real
    audit_log.jsonl. Autouse so a new test can't be added later that
    forgets to isolate itself. log_event()/read_events() look up
    AUDIT_LOG_PATH from agent.audit's module globals on every call (not
    a value captured once at import time), so patching the module
    attribute here reliably redirects every call made during the test,
    regardless of which module imported the function.
    """
    log_path = tmp_path / "audit_log.jsonl"
    monkeypatch.setattr(audit_module, "AUDIT_LOG_PATH", str(log_path))
    return log_path


@pytest.fixture(autouse=True)
def isolated_generation_examples(tmp_path, monkeypatch):
    """
    Every test gets its own throwaway approved-examples store, never the
    real generation_examples.json -- same reasoning, and same pattern,
    as isolated_audit_log above. Autouse so a test can't forget to
    isolate itself and accidentally read or pollute real approved
    examples (which, unlike the audit log, actively steers future
    drafts via few-shot context -- see agent/generation.py).
    """
    examples_path = tmp_path / "generation_examples.json"
    monkeypatch.setattr(generation_examples_module, "GENERATION_EXAMPLES_PATH", str(examples_path))
    return examples_path


@pytest.fixture
def isolated_main(tmp_path, monkeypatch):
    """
    For tests that call main.run()/main.resume() directly, rather than
    building a graph via build_app (as the rest of the suite does).
    main.py's adapter, per-site app cache, and checkpoint directory are
    module-level globals that live for the entire pytest process --
    without resetting them, one test's resolved issues (MockAEMAdapter
    now mutates its own state) or cached checkpointer would leak into
    the next test that also calls main.run(). Also swaps the real
    OllamaLLMClient for the stub, since main._llm_client defaults to
    pointing at a real local Ollama server that won't be running here.

    Returns the main module itself, already patched, for the test to
    call main.run()/main.resume() on directly.

    close_all_apps() runs both before and after swapping in a fresh
    _apps_by_site: before, so whatever the previous test using this
    fixture left cached is closed rather than just dropped (unclosed)
    when its entries are replaced; after, so this test's own connections
    don't outlive it either, rather than relying on process-exit cleanup
    or the garbage collector to eventually get to them.
    """
    import main as main_module

    main_module.close_all_apps()
    monkeypatch.setattr(main_module, "CHECKPOINT_DB_DIR", str(tmp_path))
    monkeypatch.setattr(main_module, "_adapter", MockAEMAdapter())
    monkeypatch.setattr(main_module, "_llm_client", StubLLMClient())
    monkeypatch.setattr(main_module, "_apps_by_site", {})
    monkeypatch.setattr(pending_runs_module, "PENDING_RUNS_PATH", str(tmp_path / "pending_runs.json"))
    yield main_module
    main_module.close_all_apps()


@pytest.fixture
def mock_adapter():
    """A fresh MockAEMAdapter -- the same fake AEM backend used
    throughout manual testing, reused directly rather than a new
    test-only double."""
    return MockAEMAdapter()


@pytest.fixture
def recording_adapter():
    return RecordingAdapter()


@pytest.fixture
def flaky_adapter():
    return FlakyMockAEMAdapter()


@pytest.fixture
def two_restricted_adapter():
    return TwoRestrictedAdapter()


@pytest.fixture
def unknown_issue_type_adapter():
    return UnknownIssueTypeAdapter()


@pytest.fixture
def counting_adapter():
    return CountingAdapter()


@pytest.fixture
def mixed_outcome_adapter():
    return MixedOutcomeAdapter()


@pytest.fixture
def stub_llm_client():
    return StubLLMClient()


@pytest.fixture
def failing_llm_client():
    return FailingLLMClient()


@pytest.fixture
def mixed_llm_client():
    return MixedLLMClient()


@pytest.fixture
def build_app():
    """
    Factory fixture: build_app(adapter, llm_client) -> compiled graph,
    backed by a fresh in-memory checkpointer -- never a real file. Uses
    make_checkpointer() from agent/checkpoint.py, the exact same
    production code path main.py uses, so tests exercise the real
    serializer setup rather than a simplified stand-in.
    """
    def _build(adapter, llm_client):
        conn = sqlite3.connect(":memory:", check_same_thread=False)
        checkpointer = make_checkpointer(conn)
        return build_graph(adapter, llm_client, checkpointer)

    return _build


@pytest.fixture
def run_to_completion():
    """
    Factory fixture: run_to_completion(app, answers={issue_id: "y"/"n"},
    publish_answers={path: "y"/"n"}) starts a fresh run and drives it
    through every interrupt -- both apply's (keyed by issue_id) and
    publish's (keyed by page path, since publish decisions are per page,
    not per issue) -- using drive_to_completion() from agent/runner.py,
    the same production driving loop main.py uses (including its
    pending_approval/human_approved/human_denied and
    publish_pending/human_approved_publish/human_denied_publish audit
    logging), not a reimplemented test-only loop that could drift from it.

    An issue or page with no entry in the relevant dict defaults to "n"
    (deny) on purpose: a test that forgets to specify an answer fails
    loud by leaving that issue/page declined, rather than silently
    auto-approving something the test never asked for -- including
    silently auto-publishing a page a test didn't intend to.
    """
    def _run(app, site="client-main-site", answers=None, publish_answers=None):
        answers = answers or {}
        publish_answers = publish_answers or {}
        config = {"configurable": {"thread_id": str(uuid.uuid4())}}
        result = app.invoke(
            {"site": site, "issues": [], "classified": []}, config=config
        )

        def get_answer(payload):
            if payload.get("kind") == "publish_approval":
                return publish_answers.get(payload["path"], "n")
            return answers.get(payload["issue_id"], "n")

        return drive_to_completion(app, result, config, get_answer)

    return _run


@pytest.fixture
def build_generation_app():
    """
    Factory fixture: build_generation_app(adapter, llm_client) ->
    compiled generation graph, backed by a fresh in-memory checkpointer
    -- the generation-pipeline counterpart to build_app above. Same
    real make_checkpointer() production code path, same reasoning.
    """
    def _build(adapter, llm_client):
        conn = sqlite3.connect(":memory:", check_same_thread=False)
        checkpointer = make_checkpointer(conn)
        return build_generation_graph(adapter, llm_client, checkpointer)

    return _build


@pytest.fixture
def run_generation_to_completion():
    """
    Factory fixture: run_generation_to_completion(app, request,
    apply_answer="y"/"n", publish_answer="y"/"n") starts a fresh
    generation run for one GenerationRequest and drives it through both
    interrupts (apply, then publish) using the same
    drive_to_completion() the fix pipeline's run_to_completion above
    uses -- reused unmodified, per agent/generation.py's design.

    Only one request per run (matching the "smallest working slice"
    this feature was built to), so a single y/n per gate is enough --
    unlike run_to_completion's per-issue/per-path dicts, which exist to
    let several issues/pages in one run get different answers.
    """
    def _run(app, request, apply_answer="n", publish_answer="n"):
        config = {"configurable": {"thread_id": str(uuid.uuid4())}}
        result = app.invoke(
            {"site": request.site, "request": request, "classified": []}, config=config
        )

        def get_answer(payload):
            if payload.get("kind") == "publish_approval":
                return publish_answer
            return apply_answer

        return drive_to_completion(app, result, config, get_answer)

    return _run

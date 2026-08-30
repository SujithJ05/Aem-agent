"""
demo.py -- narrated, end-to-end walkthrough for a client recording.

NOT production code (see main.py for that). This exists purely to drive
one MockAEMAdapter run through every case worth showing on camera:

  - a restricted-tier fix (nav broken link) requiring human approval
    before it's written to Author
  - a review-tier, LLM-assisted fix (missing meta description)
  - two SEPARATE publish approvals, on two different pages -- one
    approved, one declined -- to make clear that publish is always its
    own gate, independent of whatever happened at apply
  - a broken link (an external partner URL) the deterministic resolver
    correctly refuses to guess a replacement for, with the reason
    printed on screen
  - the full audit trail, read back at the end via print_timeline()

Run it with:

    python demo.py

Two of the three approval prompts require typing y/n at the terminal
for real -- nothing is scripted or pre-answered. See the bottom of this
file for the exact prompt sequence and a timing estimate.
"""
import os
import sqlite3
import time
import uuid

_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

# The demo gets its own audit log, isolated from the real one main.py
# writes to -- this MUST be set before importing anything under agent/,
# since AUDIT_LOG_PATH is read once at import time, not looked up fresh
# on every call. Deleted first so the timeline printed at the end
# reflects only this run, not every rehearsal stacked on top of the
# last one.
DEMO_AUDIT_LOG_PATH = os.path.join(_PROJECT_ROOT, "demo_audit_log.jsonl")
if os.path.exists(DEMO_AUDIT_LOG_PATH):
    os.remove(DEMO_AUDIT_LOG_PATH)
os.environ["AUDIT_LOG_PATH"] = DEMO_AUDIT_LOG_PATH

import requests

from aem_adapter.mock import MockAEMAdapter
from llm_client.base import LLMClient
from llm_client.ollama import OllamaLLMClient
from agent.graph import build_graph
from agent.checkpoint import make_checkpointer
from agent.runner import drive_to_completion
from agent.approval import is_approved, is_recognized_answer
from agent.audit import print_timeline

SITE = "client-main-site"

OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "gemma4:e4b")
OLLAMA_TIMEOUT = float(os.environ.get("OLLAMA_TIMEOUT", "180"))

# Grounded in MockAEMAdapter's hiring-tips page content -- used only if
# a real Ollama server isn't reachable, so the review-tier / LLM-fix
# part of the demo still has something real to show instead of stalling
# out on a connection error on camera.
STUB_META_DESCRIPTION = (
    "Hiring tips for startup founders: lessons learned scaling from 2 to 40 people."
)


class StubLLMClient(LLMClient):
    def generate(self, prompt, *, system=None):
        return STUB_META_DESCRIPTION


class TimingLLMClient(LLMClient):
    """Wraps whichever LLMClient is actually in use and prints how long
    each generate() call took -- so both the recording and this
    script's own closing summary show real, observed latency instead of
    a guess."""

    def __init__(self, inner: LLMClient, label: str):
        self._inner = inner
        self._label = label
        self.calls = []

    def generate(self, prompt, *, system=None):
        print(f"    [llm] calling {self._label} -- this can take a while on a real local model...")
        start = time.perf_counter()
        result = self._inner.generate(prompt, system=system)
        elapsed = time.perf_counter() - start
        self.calls.append(elapsed)
        print(f"    [llm] {self._label} responded in {elapsed:.1f}s")
        return result


def _ollama_reachable(base_url: str, timeout: float = 2.0) -> bool:
    try:
        response = requests.get(f"{base_url}/api/tags", timeout=timeout)
        return response.ok
    except requests.RequestException:
        return False


def _build_llm_client() -> LLMClient:
    print(f"[demo] checking whether Ollama is reachable at {OLLAMA_BASE_URL} ...")
    if _ollama_reachable(OLLAMA_BASE_URL):
        print(f"[demo] Ollama is reachable -- using the REAL model ({OLLAMA_MODEL}).")
        inner = OllamaLLMClient(base_url=OLLAMA_BASE_URL, model=OLLAMA_MODEL, timeout=OLLAMA_TIMEOUT)
        return TimingLLMClient(inner, f"real Ollama ({OLLAMA_MODEL})")

    print(
        "\n" + "*" * 70 + "\n"
        f"*  NOTE: Ollama is NOT reachable at {OLLAMA_BASE_URL}.\n"
        "*  Falling back to a canned stub response for the meta-description\n"
        "*  draft below -- this is NOT a real model call.\n"
        + "*" * 70 + "\n"
    )
    return TimingLLMClient(StubLLMClient(), "stub (Ollama unreachable)")


def _banner(title: str) -> None:
    print("\n" + "=" * 70)
    print(f" {title}")
    print("=" * 70)


def _demo_get_answer(payload: dict) -> str:
    """Prints the interrupt payload with extra narration for the demo,
    then reads a REAL answer from the terminal -- nothing here is
    scripted or pre-answered. Re-prompts on anything that isn't a clean
    y/yes/n/no, exactly like main.py's driving loop does."""
    kind = payload.get("kind")

    if kind == "apply_approval":
        _banner("HUMAN APPROVAL REQUIRED -- writing to AEM Author")
        print(f"  Issue:     {payload['issue_id']} ({payload['issue_type']})")
        print(f"  Page:      {payload['path']}")
        print(f"  Field:     {payload['field_name']}")
        print(f"  Current:   {payload['old_value']!r}")
        print(f"  Proposed:  {payload['new_value']!r}")
        print(f"  Why:       {payload['notes']}")
    else:
        _banner("PUBLISH APPROVAL REQUIRED -- pushing Author to Production")
        print("  >>> This is a SEPARATE, independent decision from the Author-write")
        print("  >>> approval already given. Approving a write to Author never")
        print("  >>> auto-publishes it -- nothing reaches Production without this.")
        print(f"  Page:      {payload['path']}")
        print("  Fixes on this page:")
        for fx in payload["fixes"]:
            print(f"    - {fx['issue_id']}: {fx['field_name']} -> {fx['new_value']!r}")
    print("-" * 70)

    prompt = payload.get("prompt", "Approve? (y/n): ")
    while True:
        answer = input(prompt)
        if is_recognized_answer(answer):
            break
        print(f"  Didn't understand {answer!r} -- please answer y/yes or n/no.")

    approved = is_approved(answer)
    if kind == "publish_approval":
        marker, outcome = (
            ("PUBLISHED", "pushed live to Production") if approved
            else ("NOT PUBLISHED", "declined -- stays on Author only, Production unchanged")
        )
    else:
        marker, outcome = (
            ("APPROVED", "will be written to Author") if approved
            else ("DECLINED", "NOT written to Author")
        )
    print(f"  >>> {marker}: {outcome}\n")
    return answer


def main() -> None:
    total_start = time.perf_counter()

    _banner("DEMO: AEM SEO / Link-Health Agent -- client-main-site")
    print(
        "This run walks through:\n"
        "  1. Detection of three real-world issue types\n"
        "  2. A deterministic fix vs. an LLM-assisted fix\n"
        "  3. Tiered human approval (restricted vs. review)\n"
        "  4. A SEPARATE publish approval gate, per page\n"
        "  5. The agent explicitly declining to guess a broken link\n"
        "  6. The full, tamper-evident audit trail\n"
    )

    adapter = MockAEMAdapter()
    llm_client = _build_llm_client()

    # In-memory checkpointer -- this is a single, uninterrupted process
    # for the whole recording, so there's nothing to resume across a
    # restart the way main.py's file-backed one supports.
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    checkpointer = make_checkpointer(conn)
    app = build_graph(adapter, llm_client, checkpointer)

    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    _banner("STEP 1-3: detect -> classify -> fix")
    print(
        "Watch for:\n"
        "  - ISSUE-001 (nav broken link)                     -> tier=restricted\n"
        "  - ISSUE-002 (missing meta description)             -> tier=review, LLM-drafted\n"
        "  - ISSUE-003 (footer link to oldpartner.example.com) -> tier=review, but the\n"
        "    resolver has no known-good page to confidently point it at\n"
    )

    result = app.invoke({"site": SITE, "issues": [], "classified": []}, config=config)
    final_state = drive_to_completion(app, result, config, _demo_get_answer)

    _banner("STEP 4: why the oldpartner.example.com link was NOT auto-fixed")
    by_id = {e["issue"].issue_id: e for e in final_state["classified"]}
    declined = by_id.get("ISSUE-003")
    if declined is not None and declined.get("fix") is not None:
        print(f"  Broken link:      {declined['issue'].evidence.get('broken_url')}")
        print(f"  Resolver result:  REJECTED -- {declined['fix'].notes}")
        print(
            "  Why: 'oldpartner.example.com' is an external partner site, not a page\n"
            "  on this site at all -- it shares no meaningful keywords with any of\n"
            "  the known-good pages (services, pricing, about, partners, blog). The\n"
            "  resolver only ever proposes a replacement when exactly one known-good\n"
            "  page has an unambiguous keyword match; finding none here, it correctly\n"
            "  declines rather than fabricate a link and risk pointing it at the wrong\n"
            "  page. It's flagged needs_human_fix for a person to resolve by hand."
        )

    _banner("STEP 5: full audit trail for this run")
    print_timeline(site=SITE)

    total_elapsed = time.perf_counter() - total_start
    llm_calls = getattr(llm_client, "calls", [])

    _banner("DONE")
    print(f"Wall-clock time for the whole script: {total_elapsed:.1f}s")
    print("  (this includes however long you spent typing at the y/n prompts above)")
    if llm_calls:
        print(f"  of which LLM generate() time: {sum(llm_calls):.1f}s across {len(llm_calls)} call(s)")
    print(f"Full audit log written to: {DEMO_AUDIT_LOG_PATH}")


if __name__ == "__main__":
    main()


# ---------------------------------------------------------------------
# Recording notes
# ---------------------------------------------------------------------
#
# Run with:
#
#     python demo.py
#
# To force the real-Ollama path (rather than auto-detecting), make sure
# `ollama serve` is running and the model in OLLAMA_MODEL is pulled
# first, e.g.:
#
#     ollama pull llama3.1:8b
#     OLLAMA_MODEL=llama3.1:8b python demo.py
#
# Prompt sequence (exactly 3 real terminal prompts, in this order):
#   1. apply_approval  for ISSUE-001 (nav link)        -> answer "y"
#   2. publish_approval for /en/services (ISSUE-001)    -> answer "y"
#   3. publish_approval for /en/blog/hiring-tips (ISSUE-002) -> answer "n"
#
# Timing: everything except the LLM call and your own time at the three
# prompts is deterministic Python/SQLite work and finishes in well under
# a second. The one variable is the meta-description draft for
# ISSUE-002:
#   - Stub fallback (Ollama unreachable): effectively instant.
#   - Real Ollama: llm_client/ollama.py's own comments record a single
#     generate() call taking 60-100+ seconds even warm, against a real
#     local 8B model on modest hardware during this project's original
#     development -- which is why that client's timeout defaults to
#     180s. Budget roughly 1-2 minutes for that one call if you're
#     running against a real local model; TimingLLMClient above prints
#     the actual elapsed time for it on screen either way, so you don't
#     have to guess during the recording itself.

import atexit
import os
import re
import sqlite3
import uuid
from typing import Dict, Tuple

from langgraph.types import Command

from aem_adapter.mock import MockAEMAdapter
from llm_client.ollama import OllamaLLMClient
from agent.graph import build_graph
from agent.checkpoint import make_checkpointer
from agent.runner import drive_to_completion
from agent.approval import is_recognized_answer
from agent.generation import format_draft_for_review
from agent.pending_runs import (
    get_pending_thread_id, mark_pending, mark_resolved,
    PendingRunExistsError, UnknownPendingRunError,
)

# Anchored to this file's own directory (the project root), not the
# process's current working directory -- a "." default would silently
# start a fresh, disconnected set of checkpoint DBs (and lose track of
# any paused run) every time main.py is launched from a different cwd.
_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

# Directory holding one checkpoint DB per site, not one shared file for
# every site. Each client website gets its own pending-approval queue
# and run history, isolated from every other site's -- approving or
# clearing one site's restricted issues should never touch another's.
CHECKPOINT_DB_DIR = os.environ.get("CHECKPOINT_DB_DIR", _PROJECT_ROOT)

# Adapter and LLM client are shared infrastructure, not per-site state --
# MockAEMAdapter already partitions its data by the `site` argument on
# every call, and there's no per-site LLM requirement today.
_adapter = MockAEMAdapter()
_llm_client = OllamaLLMClient(
    base_url=os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434"),
    model=os.environ.get("OLLAMA_MODEL", "gemma4:e4b"),
    timeout=float(os.environ.get("OLLAMA_TIMEOUT", "180")),
)

# site -> (raw sqlite3 connection, compiled graph). The connection is
# kept alongside the graph, not just handed to the checkpointer and
# forgotten, so it's actually reachable to close later -- see
# close_all_apps() below.
_apps_by_site: Dict[str, Tuple[sqlite3.Connection, object]] = {}


def _checkpoint_db_path(site: str) -> str:
    safe_site = re.sub(r"[^A-Za-z0-9_-]", "_", site)
    return os.path.join(CHECKPOINT_DB_DIR, f"aem_agent_checkpoints_{safe_site}.sqlite3")


def _get_app(site: str):
    """
    One compiled graph per site, built lazily on first use and cached.
    Each site gets its own checkpoint DB (via _checkpoint_db_path), so
    a compiled graph is specific to a site because its checkpointer is.
    """
    if site not in _apps_by_site:
        conn = sqlite3.connect(_checkpoint_db_path(site), check_same_thread=False)
        checkpointer = make_checkpointer(conn)
        graph = build_graph(_adapter, _llm_client, checkpointer)
        _apps_by_site[site] = (conn, graph)
    return _apps_by_site[site][1]


def close_all_apps() -> None:
    """
    Closes every cached site's underlying sqlite3 connection and empties
    the cache. Registered to run automatically at process exit (below),
    so a normal run never leaves a connection open past the life of the
    process. Also useful directly for a caller that wants to force the
    cache to rebuild mid-process (e.g. a test that swaps in a fresh
    _apps_by_site between runs) -- without this, the connection that
    cache entry held would just be dropped, unclosed, and left to
    whenever (if ever) the garbage collector gets to it.
    """
    for conn, _graph in _apps_by_site.values():
        conn.close()
    _apps_by_site.clear()


atexit.register(close_all_apps)


def _print_summary(state: dict) -> None:
    # A run where detection itself failed must never look like a run
    # that found zero issues -- those mean completely different things
    # (unknown issue count vs. confidently clean) and someone glancing
    # at the end of a run has to be able to tell them apart without
    # reading the audit log. So this checks state["detect_failed"]
    # explicitly (set by the "detect" node -- see agent/state.py), not
    # an empty classified list, and prints an unmissable banner before
    # anything else when it's True.
    if state.get("detect_failed"):
        print(
            f"\n{'!' * 70}\n"
            f"!!  DETECTION FAILED for this run -- the issue count below is "
            f"UNKNOWN, NOT zero.\n"
            f"!!  reason: {state.get('detect_error')}\n"
            f"!!  This is NOT a clean site -- re-run once the adapter/AEM "
            f"connection is fixed.\n"
            f"{'!' * 70}"
        )

    print("\n--- Final classified issues ---")
    if state.get("detect_failed"):
        print("(none processed -- detection failed before any issue could be found; see warning above)")
    elif not state["classified"]:
        print("(zero issues found -- detection ran successfully; site is clean)")
    for entry in state["classified"]:
        issue = entry["issue"]
        fix = entry.get("fix")
        fix_summary = (
            f"fix={fix.strategy} valid={fix.valid} new_value={fix.new_value!r}"
            if fix
            else "no fix proposed"
        )
        notice = " [NEEDS VISIBILITY]" if entry.get("applied_notice") else ""
        print(
            f"{issue.issue_id}: {issue.issue_type} on {issue.path} -> "
            f"tier={entry['tier']} | {fix_summary} | "
            f"apply_status={entry.get('apply_status')}{notice}"
        )


def _terminal_get_answer(payload: dict) -> str:
    """The CLI's way of answering an interrupt: print it and read real
    terminal input. This is the only part of the driving loop that's
    specific to running as a terminal script -- the actual approval
    logic lives in agent.runner.drive_to_completion, which doesn't care
    how an answer was obtained. Handles both interrupt kinds generically
    (apply's payload has one issue_id and a field/old/new value; publish's
    has several issue_ids and a page path) by just printing whatever
    keys are actually present, rather than hardcoding one shape.

    Re-prompts on anything that isn't a recognized y/yes/n/no -- an empty
    Enter press, a typo, or genuine hesitation ("maybe") must never be
    silently read as a deliberate decision. is_approved() alone can't
    tell "typo" from "no" (everything not y/yes reads as a denial by
    design), so validation happens here, before that ambiguity is ever
    created."""
    print("\n" + "=" * 60)
    if payload.get("kind") == "publish_approval":
        print("PUBLISH APPROVAL REQUIRED (regardless of tier)")
    else:
        print("HUMAN APPROVAL REQUIRED (restricted tier)")
    for key, value in payload.items():
        if key in ("kind", "prompt"):
            continue
        # A content-generation draft's new_value is stored as
        # json.dumps(content) (see agent/generation.py) -- readable
        # enough for the machinery that round-trips it, but not for a
        # human judging whether a whole new page is fit to write.
        # Pretty-print it here for DISPLAY only; the payload itself, and
        # everything downstream of this prompt, still carries the raw
        # JSON string untouched. Covers both interrupt shapes: apply's
        # top-level new_value/issue_type, and publish's "fixes" list
        # (each entry now carries its own issue_type -- see publish()'s
        # fixes construction in agent/graph.py) -- a page reaching
        # publish can only have gotten there via generation's apply
        # gate, but the check is per-entry regardless, not assumed from
        # one payload-wide flag.
        if key == "new_value" and payload.get("issue_type") == "page_generation":
            print(f"  {key}:{format_draft_for_review(value)}")
        elif key == "fixes":
            print(f"  {key}:")
            for fx in value:
                if fx.get("issue_type") == "page_generation":
                    print(f"    - {fx['issue_id']}: {fx['field_name']}:{format_draft_for_review(fx['new_value'])}")
                else:
                    print(f"    - {fx['issue_id']}: {fx['field_name']} = {fx['new_value']!r}")
        else:
            print(f"  {key}: {value}")
    print("=" * 60)

    prompt = payload.get("prompt", "Approve? (y/n): ")
    while True:
        answer = input(prompt)
        if is_recognized_answer(answer):
            return answer
        print(f"  Didn't understand {answer!r} -- please answer y/yes or n/no.")


def run(site: str, thread_id: str = None) -> dict:
    """
    Start a new run for a given site and drive it to completion,
    transparently resuming past any apply/publish interrupts by reading
    y/n from the terminal. Checkpoints persist to that site's own DB (see
    _checkpoint_db_path), so if this process dies while paused, the
    thread_id printed below can be handed to resume() -- along with the
    same site -- in a fresh process to pick the run back up.

    Refuses to start if this site already has a pending, unresolved run
    on record (see agent/pending_runs.py) -- without this, a second call
    for the same site (another terminal, a re-run, a scheduled job that
    overlapped) would proceed completely independently, unaware of the
    first, re-detecting and re-processing the same issues in parallel
    while the first run sits paused and forgotten.
    """
    existing_thread_id = get_pending_thread_id(site)
    if existing_thread_id is not None:
        raise PendingRunExistsError(site, existing_thread_id)

    app = _get_app(site)
    thread_id = thread_id or str(uuid.uuid4())
    # Written before the graph is even invoked, not after -- if this
    # process dies (or the human just never answers) before the run
    # reaches a terminal state, the site is still correctly seen as
    # pending on the next attempt, not silently available again.
    mark_pending(site, thread_id)
    print(f"[site={site} thread_id={thread_id}]")
    config = {"configurable": {"thread_id": thread_id}}
    initial_state = {"site": site, "issues": [], "classified": []}
    result = app.invoke(initial_state, config=config)
    final_state = drive_to_completion(app, result, config, _terminal_get_answer)
    mark_resolved(site)
    return final_state


def resume(site: str, thread_id: str, answer: str) -> dict:
    """
    Resume a run that's paused at apply or publish, in a fresh process
    that never saw the original initial_state -- the checkpointer
    restores everything from that site's checkpoint DB using just the
    thread_id. `site` is required (not inferred) because each site now
    has its own checkpoint DB -- there's no single shared file to look
    the thread up in anymore.

    Validates thread_id against the pending-run registry before doing
    anything else -- a mismatched or nonexistent record is rejected
    outright (UnknownPendingRunError), never silently proceeded past or
    guessed around. Without this, a stale or mistyped thread_id would
    still reach mark_resolved(site) at the end and clear the registry
    for whatever run IS actually still pending on that site, even though
    that real run's underlying LangGraph thread would remain genuinely
    stuck -- quietly reopening the exact problem run()'s pending-run
    check exists to prevent.

    Clears the site's pending-run record once this resume drives the run
    to a real terminal state (no interrupts left), the same as run()
    does.
    """
    recorded_thread_id = get_pending_thread_id(site)
    if recorded_thread_id != thread_id:
        raise UnknownPendingRunError(site, thread_id, recorded_thread_id)

    app = _get_app(site)
    config = {"configurable": {"thread_id": thread_id}}
    result = app.invoke(Command(resume=answer), config=config)
    final_state = drive_to_completion(app, result, config, _terminal_get_answer)
    mark_resolved(site)
    return final_state


def main():
    final_state = run("client-main-site")
    _print_summary(final_state)


if __name__ == "__main__":
    main()

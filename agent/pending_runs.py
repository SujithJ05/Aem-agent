import json
import os
from typing import Dict, Optional

# Anchored to the project directory (two levels up from this file:
# agent/pending_runs.py -> agent/ -> project root), not the process's
# current working directory -- see agent/audit.py for the same reasoning
# behind AUDIT_LOG_PATH's default.
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# A small side-registry of which thread is currently pending per site --
# NOT a historical log like agent/audit.py. This only ever needs to
# answer "is a run in progress for this site right now, and if so what's
# its thread_id," so it's a plain JSON dict, overwritten in place, not
# an append-only file.
PENDING_RUNS_PATH = os.environ.get("PENDING_RUNS_PATH", os.path.join(_PROJECT_ROOT, "pending_runs.json"))


class PendingRunExistsError(Exception):
    """
    Raised when a new run is requested for a site that already has a
    paused, unresolved run in progress. Carries the existing thread_id
    so the caller can report it and point the operator at resume()
    instead of silently starting a second, independent run alongside it.
    """

    def __init__(self, site: str, thread_id: str):
        self.site = site
        self.thread_id = thread_id
        super().__init__(
            f"Site {site!r} already has a pending run (thread_id={thread_id!r}). "
            f"Resolve it first -- e.g. main.resume({site!r}, {thread_id!r}, 'y') -- "
            f"before starting a new run for this site."
        )


class UnknownPendingRunError(Exception):
    """
    Raised when resume() is asked to continue a thread_id that doesn't
    match what's actually on record as pending for that site -- either
    nothing is pending for the site at all, or a different thread_id is.

    Rejecting outright here (not warning, not proceeding, not silently
    clearing the record) matches how the rest of the codebase declines
    rather than guesses when something isn't confidently correct (see
    e.g. resolve_broken_link() refusing an ambiguous match). Silently
    proceeding with a mismatched thread_id would still clear the
    registry for whatever run IS actually still pending on that site,
    even though its underlying LangGraph thread would remain genuinely
    stuck -- quietly reopening the exact problem the pending-run
    registry exists to prevent.
    """

    def __init__(self, site: str, given_thread_id: str, recorded_thread_id: Optional[str]):
        self.site = site
        self.given_thread_id = given_thread_id
        self.recorded_thread_id = recorded_thread_id
        if recorded_thread_id is None:
            message = (
                f"No pending run is recorded for site {site!r} at all -- "
                f"refusing to resume thread_id={given_thread_id!r}."
            )
        else:
            message = (
                f"thread_id={given_thread_id!r} does not match the pending run "
                f"recorded for site {site!r} (thread_id={recorded_thread_id!r}). "
                f"Refusing to resume -- pass the correct thread_id."
            )
        super().__init__(message)


def _load() -> Dict[str, dict]:
    if not os.path.exists(PENDING_RUNS_PATH):
        return {}
    with open(PENDING_RUNS_PATH, "r", encoding="utf-8") as f:
        content = f.read().strip()
    return json.loads(content) if content else {}


def _save(data: Dict[str, dict]) -> None:
    with open(PENDING_RUNS_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def get_pending_thread_id(site: str) -> Optional[str]:
    """Returns the thread_id of a still-pending run for this site, if
    one is on record, else None."""
    return _load().get(site, {}).get("thread_id")


def mark_pending(site: str, thread_id: str) -> None:
    """
    Records that this site has a run in progress. Written before the
    graph is invoked for the first time (see main.run()), not after --
    if the process dies, or the human never answers, this is still on
    record, and the site is correctly seen as having a pending run on
    the next attempt. Same crash-safety reasoning as logging
    "pending_approval" before interrupt() pauses in agent/runner.py.
    """
    data = _load()
    data[site] = {"thread_id": thread_id}
    _save(data)


def mark_resolved(site: str) -> None:
    """
    Clears the pending record for a site once its run reaches a terminal
    state (no interrupts left to resolve). Also usable as a manual
    escape hatch if a run's process died and its marker is stuck:
    `python -c "from agent.pending_runs import mark_resolved; mark_resolved('site')"`.
    """
    data = _load()
    data.pop(site, None)
    _save(data)


def list_pending() -> Dict[str, dict]:
    """Every site with a currently pending run on record -- operator
    visibility into what's waiting on approval right now, across every
    site, not just one you already suspect."""
    return _load()

import json
import os
from datetime import datetime, timezone
from typing import Any, Dict, List

# Anchored to the project directory, not the process's current working
# directory -- same reasoning as AUDIT_LOG_PATH (agent/audit.py) and
# PENDING_RUNS_PATH (agent/pending_runs.py). Overridable via env var.
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GENERATION_EXAMPLES_PATH = os.environ.get(
    "GENERATION_EXAMPLES_PATH", os.path.join(_PROJECT_ROOT, "generation_examples.json")
)

# How many of a site's most recently approved examples get fed back in
# as few-shot context for the next draft (see agent/generation.py's
# _generation_prompt()). A module-level constant, not a per-call
# default buried in one function, so every caller agrees on what
# "recent" means without having to pass the same number around.
RECENT_EXAMPLE_COUNT = 3

# Simplest possible persistence for now: one JSON file, {site: [example,
# ...]}, read-modify-written whole on every call. Deliberately separate
# from agent/audit.py's audit log: the audit log is an append-only,
# read-only-after-the-fact historical trail of EVERYTHING that
# happened; this store's entire purpose is to be read back by the NEXT
# generation request, and must hold only outcomes a human actually
# approved -- see add_example()'s docstring.


def _load() -> Dict[str, List[Dict[str, Any]]]:
    if not os.path.exists(GENERATION_EXAMPLES_PATH):
        return {}
    with open(GENERATION_EXAMPLES_PATH, "r", encoding="utf-8") as f:
        content = f.read().strip()
    return json.loads(content) if content else {}


def _save(data: Dict[str, List[Dict[str, Any]]]) -> None:
    with open(GENERATION_EXAMPLES_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def add_example(site: str, brief: str, generated_content: Dict[str, Any]) -> None:
    """
    Appends one approved {brief, generated_content} pair for a site.

    Callers must only call this AFTER a human has actually approved the
    content (see agent/generation.py's apply-gate node) -- never
    speculatively, and never for a draft that failed validation or was
    declined. A bad example here doesn't just sit unused; it actively
    steers every future draft for this site toward it via few-shot
    context (see get_recent_examples()), so this store must only ever
    contain outcomes a human has actually vetted.

    Appended in insertion order (oldest first), so get_recent_examples()
    can just take the last N.
    """
    data = _load()
    data.setdefault(site, []).append({
        "brief": brief,
        "generated_content": generated_content,
        "approved_at": datetime.now(timezone.utc).isoformat(),
    })
    _save(data)


def get_recent_examples(site: str, n: int = RECENT_EXAMPLE_COUNT) -> List[Dict[str, Any]]:
    """
    Returns the N most recently approved examples for a site, oldest of
    the N first, or an empty list if none exist yet. An empty list is a
    normal, expected outcome (a site's first-ever generation request,
    or every past request having been declined) -- callers treat it as
    "no brand guide exists yet" and fall back to generic style guidance
    instead of few-shot examples, they don't treat it as an error.
    """
    if n <= 0:
        return []
    return _load().get(site, [])[-n:]

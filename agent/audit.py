import json
import os
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import List, Optional

# Anchored to the project directory (two levels up from this file:
# agent/audit.py -> agent/ -> project root), not the process's current
# working directory -- a relative default would silently start a fresh,
# disconnected log every time this is run from a different cwd instead
# of finding the one from the last run.
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# One shared log across every site, not partitioned per site like the
# checkpoint DBs. The checkpointer needed physical isolation for an
# operational reason (one site's pending-approval queue must never mix
# with another's). The audit log exists to be *read* -- across one
# issue, one site, or the whole history at once -- so a single
# append-only store with `site` as a filterable field, not a partition,
# is the right shape for that job.
AUDIT_LOG_PATH = os.environ.get("AUDIT_LOG_PATH", os.path.join(_PROJECT_ROOT, "audit_log.jsonl"))


@dataclass
class AuditEvent:
    timestamp: str
    site: str
    issue_id: str
    event_type: str
    detail: str
    reason: Optional[str]
    actor: str


def log_event(
    site: str,
    issue_id: str,
    event_type: str,
    detail: str,
    reason: Optional[str] = None,
    actor: str = "agent",
) -> None:
    """
    Appends one structured, timestamped record to the audit log.

    Deliberately separate from the SqliteSaver checkpointer: the
    checkpointer's internal state exists to resume a paused run and
    isn't meant to be read directly, let alone by a human. This is a
    plain, append-only JSON-lines file specifically so it's readable
    with nothing more than a text editor or `cat`, in addition to
    print_timeline() below.
    """
    event = AuditEvent(
        timestamp=datetime.now(timezone.utc).isoformat(),
        site=site,
        issue_id=issue_id,
        event_type=event_type,
        detail=detail,
        reason=reason,
        actor=actor,
    )
    with open(AUDIT_LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(asdict(event)) + "\n")


def read_events(site: Optional[str] = None, issue_id: Optional[str] = None) -> List[AuditEvent]:
    """
    Reads every event from the audit log, optionally filtered by site
    and/or issue_id. A plain linear scan -- this is a trail meant to be
    read occasionally by a human, not a query engine, so there's no
    index to build or maintain.
    """
    if not os.path.exists(AUDIT_LOG_PATH):
        return []

    events = []
    with open(AUDIT_LOG_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            event = AuditEvent(**json.loads(line))
            if site is not None and event.site != site:
                continue
            if issue_id is not None and event.issue_id != issue_id:
                continue
            events.append(event)
    return events


def print_timeline(site: Optional[str] = None, issue_id: Optional[str] = None) -> None:
    """
    Prints a readable, chronological timeline of audit events for a site
    and/or a single issue -- the "read it back" tool. Pass just site to
    see everything that happened on that site; pass just issue_id to
    trace one issue end-to-end regardless of site.
    """
    events = read_events(site=site, issue_id=issue_id)
    if not events:
        print("(no matching audit events)")
        return

    for event in events:
        # detect_failed means the run never even got a real issue count
        # for this site -- worth making impossible to skim past in a
        # timeline full of ordinary per-issue entries.
        marker = "!!! " if event.event_type == "detect_failed" else ""
        reason_part = f"\n      reason: {event.reason}" if event.reason else ""
        print(
            f"{marker}[{event.timestamp}] {event.site} / {event.issue_id} "
            f"-- {event.event_type} ({event.actor}): {event.detail}{reason_part}"
        )

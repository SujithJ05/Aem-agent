# AEM Automation Agent

## What this is
An AI agent that detects and fixes content issues (broken links, missing SEO
metadata) on AEM-managed websites, built for a client who is setting up
AEM as a Cloud Service. Agent works freely on the Author environment;
a human always reviews before anything reaches Publish (production).

## Architecture principle
Nothing in this codebase talks to AEM directly except `aem_adapter/`.
Everything else — detection, classification, fixing — only knows the
`AEMAdapter` interface (see `aem_adapter/base.py`). This lets us build
and test the whole agent against `MockAEMAdapter` before the client's
real AEM instance is provisioned, and swap in a `RealAEMAdapter` later
without touching any other file.

The same quarantine principle applies to the LLM backend: nothing
outside `llm_client/` knows it's talking to Ollama specifically. Fix
nodes only call `LLMClient.generate()` (see `llm_client/base.py`), so
pointing at a cloud-hosted Ollama instance later is a config change
(`OLLAMA_BASE_URL`), not a code change.

## Structure
- `aem_adapter/base.py` — the AEMAdapter contract (5 methods) + Issue schema
- `aem_adapter/mock.py` — fake AEM backend with realistic sample issues
  and a sample "valid pages" list used to resolve broken links
- `llm_client/base.py` — the LLMClient contract (1 method)
- `llm_client/ollama.py` — client for a local or cloud-hosted Ollama server
- `agent/state.py` — shared state passed between LangGraph nodes
- `agent/fixes.py` — the FixProposal schema attached to classified issues
- `agent/link_resolver.py` — deterministic broken-link matching (no LLM)
- `agent/validation.py` — strict validation of LLM-drafted meta descriptions
- `agent/approval.py` — the one place a raw human y/n answer is interpreted
- `agent/audit.py` — the audit trail: `log_event`, `read_events`, `print_timeline`
- `agent/checkpoint.py` — builds the SqliteSaver + serializer, shared by
  main.py and by tests so both use the exact same setup
- `agent/runner.py` — `drive_to_completion`: the interrupt-driving loop,
  shared by main.py and by tests for the same reason. Dispatches on each
  interrupt's `"kind"` (`apply_approval` or `publish_approval`) and logs
  that gate's pending/decision events from here, not from inside the node
- `agent/graph.py` — the LangGraph flow (detect -> classify -> fix -> apply -> publish)
- `agent/pending_runs.py` — the pending-run registry: which thread is
  currently in progress per site, checked before `run()` starts a new one
- `main.py` — entry point; wires MockAEMAdapter + OllamaLLMClient +
  a per-site checkpointer into the graph, and drives run()/resume()
  through any interrupts via agent/runner.py
- `tests/` — pytest suite; see **Tests** below

## Current status
Detect -> Classify -> Fix -> Apply slice is working:
- Classification is rule-based risk tiering (safe / review / restricted),
  no LLM involved on purpose.
- Fix proposals are attached to each classified issue:
  - `broken_link` -> deterministic keyword-match against the adapter's
    known-good pages. Declines to propose anything rather than guess if
    there's no match or the match is ambiguous.
  - `missing_meta_description` -> drafted by the local LLM (Ollama,
    configurable model/endpoint), then validated (length, format, and a
    check that words/numbers in the draft are grounded in the page's
    actual content) before being marked valid.
- Apply writes accepted fixes to Author only (never Publish):
  - `safe` / `review` tiers write immediately via `adapter.update_field`;
    `review` is additionally flagged `applied_notice=True` for visibility.
  - `restricted` tier pauses via LangGraph's `interrupt()` and waits for
    a human y/n before writing anything. Backed by a `SqliteSaver`
    checkpointer keyed on `thread_id`, so a paused run survives a process
    restart — `main.resume(site, thread_id, answer)` picks it back up.
    Each site gets its own checkpoint DB (see `CHECKPOINT_DB_DIR`), so
    one site's pending-approval queue is never mixed with another's —
    that's also why `resume()` takes `site` explicitly rather than
    inferring it from `thread_id` alone.
  - No fix proposal, or a fix that failed validation, is marked
    `needs_human_fix` regardless of tier — never silently dropped.
- Publish writes accepted fixes from Author to Production — a SEPARATE
  gate from apply's, that a human always approves regardless of tier,
  including safe/review-tier issues that were auto-applied to Author
  without any human touching apply at all:
  - Applied issues are grouped by page (a page can have several fixed
    issues; there's one publish decision per page, not one per issue).
  - Every page with at least one applied fix pauses via `interrupt()`
    and waits for a human y/n before `adapter.trigger_replication` is
    ever called. Uses the exact same two-pass structure as apply, for
    the exact same reason (see `agent/graph.py`'s docstrings): a side
    effect placed before/between `interrupt()` calls in a loop replays
    on every later resume in the same run — verified empirically for
    both apply and publish while building this — so all triggers and
    audit logging happen only in a second pass that runs once every
    pending page's decision is already collected.
  - Declined/failed pages are marked `publish_declined_by_human` /
    `publish_failed` on each contributing issue — distinct from apply,
    publish logs an explicit final-outcome event for every page (not
    just the human's raw answer), since publishing to Production is the
    more consequential action.
- Every node logs to a persistent audit trail (`agent/audit.py`) as it
  makes each decision, with the reasoning behind it: `issue_detected`,
  `tier_assigned`, `fix_proposed` / `fix_declined`, `pending_approval`,
  `human_approved` / `human_denied`, `fix_applied`, `needs_human_fix`,
  `write_failed`, `publish_pending`, `human_approved_publish` /
  `human_denied_publish`, `published`, `publish_declined_by_human`,
  `publish_failed`. One append-only JSON-lines file
  (`AUDIT_LOG_PATH`, default `audit_log.jsonl`), separate from the
  SqliteSaver checkpointer — the checkpointer resumes paused runs and
  isn't meant to be read directly; this file exists to be read. It's a
  single shared log across every site (unlike the per-site checkpoint
  DBs) since its job is cross-cutting queries — trace one issue, or one
  site's whole history — not operational isolation. Publish's events are
  page-level but are logged once per contributing issue_id, so tracing
  any one issue end-to-end always shows its page's publish outcome too.
  `print_timeline(site=..., issue_id=...)` prints it back out readably.
- Terminal approval prompts (`main.py`'s `_terminal_get_answer`) re-prompt
  on anything that isn't a recognized `y`/`yes`/`n`/`no` — an empty Enter
  press or a typo is never silently treated as a decision.
- `MockAEMAdapter.update_field` mutates its own `self._pages` and removes
  the corresponding entry from `self._issues` — a resolved issue stops
  being reported by `get_issues()`, the way a real AEM Link Checker/SEO
  panel would stop flagging it after re-crawling. Known limitation:
  `update_field`'s signature carries no `issue_id`, only
  `(path, field_name, value)` — if a page ever had two issues of the same
  `issue_type`, fixing one would incorrectly resolve both. Not reachable
  with today's sample data.
- `run(site)` refuses to start if that site already has a pending,
  unresolved run on record (`agent/pending_runs.py`), reporting the
  existing `thread_id` instead of silently starting an independent
  second run alongside it. The registry is a small JSON side-file
  (`PENDING_RUNS_PATH`, default `pending_runs.json`) — a *current-status*
  lookup, unlike `agent/audit.py`'s append-only historical log — marked
  pending before the graph is even invoked (so a crash or an
  indefinitely-unanswered prompt still leaves the site correctly marked
  pending) and cleared once `run()`/`resume()` reaches a real terminal
  state. If a process dies while paused, clear the stale marker by hand:
  `python -c "from agent.pending_runs import mark_resolved; mark_resolved('site')"`.
  `resume(site, thread_id, answer)` validates `thread_id` against the
  registry before doing anything else — a mismatched or nonexistent
  record raises `UnknownPendingRunError` outright rather than proceeding
  or silently clearing the record for whatever run *is* actually still
  pending on that site.

## Not yet built
- RealAEMAdapter (blocked until client's AEM Cloud Service instance and
  developer access are provisioned)
- Audit trail storage doesn't scale past "a human reads it occasionally"
  (plain linear-scan JSON-lines file) — fine for now, would need
  revisiting for high-volume, many-site production use

## Run it
Requires a running Ollama server for the meta-description path
(`ollama serve`, with the model set via `OLLAMA_MODEL` pulled locally).

```
pip install -r requirements.txt
python3 main.py
```

If a restricted-tier issue comes up, or any issue gets applied to
Author, you'll be prompted in the terminal to approve/deny it (apply)
and then separately to approve/deny publishing its page to Production
(publish) — two independent gates, so an issue that skipped apply's
pause entirely (safe/review tier) can still pause at publish. A site +
thread_id is printed at the start of each run — if the process is killed
while paused, resume it later from a Python shell (same site is
required, not just the thread_id — see above):
```
python3 -c "import main; main.resume('client-main-site', '<thread_id>', 'y')"
```

To read the audit trail back:
```
python3 -c "from agent.audit import print_timeline; print_timeline(issue_id='ISSUE-001')"
python3 -c "from agent.audit import print_timeline; print_timeline(site='client-main-site')"
```

Config env vars (all optional, default to local Ollama + one sqlite file per site + one shared audit log, all in the current directory):
- `OLLAMA_BASE_URL` — default `http://localhost:11434`
- `OLLAMA_MODEL` — default `gemma4:e4b`
- `OLLAMA_TIMEOUT` — default `180` (seconds). Measured against a real
  local 8B model on modest hardware: a single `generate()` call took
  60-100+ seconds even warm (model already loaded) — a typical
  single-digit-second HTTP timeout would fail every real call.
- `CHECKPOINT_DB_DIR` — default `.` (checkpoint files are named
  `aem_agent_checkpoints_<site>.sqlite3` inside this directory)
- `AUDIT_LOG_PATH` — default `audit_log.jsonl`
- `PENDING_RUNS_PATH` — default `pending_runs.json`

Note: on a Windows terminal that isn't UTF-8 (e.g. some `cmd.exe`/legacy
PowerShell setups), the em dashes in printed reasons may display as `�`.
The stored data is unaffected — `json.dumps` escapes non-ASCII characters
as `\uXXXX` in the file regardless of platform — it's purely a terminal
rendering quirk when printing the value back out.

## Tests
```
pip install -r requirements.txt
pytest
```
No live Ollama server or real files needed — the suite uses a stub/failing
`LLMClient` (see `tests/conftest.py`) instead of Ollama, and every test
gets an in-memory checkpointer and a throwaway temp-file audit log
(`tests/conftest.py`'s autouse `isolated_audit_log` fixture), never the
real `audit_log.jsonl` or a real `*.sqlite3`.

Coverage is deliberately weighted toward the exact conditions where real
bugs were found and fixed in this project, not generic line coverage:
- `test_interrupt_and_approval.py` — two-or-more restricted issues in one
  run, approved and/or denied across separate resume calls: each write
  and each audit entry happens exactly once, and approving one issue
  doesn't retrigger another's write (the interrupt-replay duplication bug).
- `test_fix_node_robustness.py` — an LLM failure stays isolated to its
  own issue instead of crashing the run; `get_valid_pages()` is called
  once per run, not once per broken-link issue.
- `test_declined_fix_visibility.py` — the link resolver's "not confident
  enough to guess" case still reaches `apply` and the audit trail as
  `needs_human_fix`, never silently dropped.
- `test_audit_trail_completeness.py` — a run mixing every outcome
  (applied, declined-by-human, needs-human-fix for three different
  reasons, published, publish-declined) still leaves every detected
  issue with a terminal audit entry.
- `test_classify_fail_safe_default.py` — an unrecognized issue_type
  classifies as `restricted` (maximum caution), never `safe`.
- `test_publish_interrupt_and_approval.py` — mirrors
  `test_interrupt_and_approval.py` for the publish gate: multiple pages
  pending publish approval, approved/denied across separate resume
  calls, each page's `trigger_replication()` call happens exactly once
  and only for approved pages, and approving one page doesn't affect
  another still pending. Also confirms declined/needs-human-fix issues
  never reach the publish gate at all.
- `test_terminal_answer_validation.py` — the terminal approval prompt
  re-prompts on empty/invalid input rather than silently defaulting.
- `test_adapter_idempotency.py` — running the pipeline twice against the
  same `MockAEMAdapter` instance: the second run no longer reports issues
  the first run actually resolved, but still reports ones it didn't.
- `test_pending_run_registry.py` — a second `run()` for a site with an
  already-pending run is refused, surfacing the existing `thread_id`;
  resolving that run clears the registry and allows a new one;
  `resume()` with a wrong or nonexistent `thread_id` for a site is
  rejected outright, and — the important part — the registry still
  correctly shows the real pending run afterward, proving the rejection
  didn't have the side effect it exists to prevent. Uses the
  `isolated_main` fixture (`tests/conftest.py`) to reset `main.py`'s
  module-level adapter/app-cache/checkpoint-dir state between tests,
  since those are process-lifetime globals that would otherwise leak
  between tests that call `main.run()`/`main.resume()` directly.

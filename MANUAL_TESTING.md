# Manual Testing Guide

Hands-on verification of the AEM agent, at the keyboard. Every command below
was actually run against this codebase to capture the exact output shown —
this is what "correct" looks like, not a guess.

All commands assume PowerShell, in the project directory, with the
`aem-agent` conda environment active:

```powershell
conda activate aem-agent
cd "E:\Sujith\FoxePro\AEM Agent\TrialBuild\aem-agent"
```

## Reset state (run before *any* scenario below)

Every scenario starts from a clean slate. The agent's persistent state lives
in four files at the project root, all safe to delete — each is recreated
automatically on next use:

```powershell
Remove-Item audit_log.jsonl, pending_runs.json, generation_examples.json, aem_agent_checkpoints_client-main-site.sqlite3 -ErrorAction SilentlyContinue
```

- `audit_log.jsonl` — the append-only audit trail (scenario 7)
- `pending_runs.json` — which sites currently have a paused, unresolved run
- `aem_agent_checkpoints_client-main-site.sqlite3` — LangGraph's checkpoint
  DB for `client-main-site` (holds paused-run state; needed to `resume()`)
- `generation_examples.json` — approved content-generation examples (only
  relevant to scenario 5)

You do **not** need to reset anything else: `MockAEMAdapter`'s sample issues
are hard-coded and reset automatically every time a fresh `python` process
starts. Scenarios are independent and can be run in any order, as long as
you reset first.

The sample data used throughout (from `aem_adapter/mock.py`), so you know
what to expect regardless of which scenario you run:

| Issue | Type | Tier | Page | What happens automatically |
|---|---|---|---|---|
| ISSUE-001 | broken_link (nav) | **restricted** | `/en/services` | Deterministically resolved to `/en/pricing`; needs your approval to write |
| ISSUE-002 | missing_meta_description | **review** | `/en/blog/hiring-tips` | LLM drafts a description; auto-written to Author, but still needs your approval to *publish* |
| ISSUE-003 | broken_link (footer) | **review** | `/en/about` | Link resolver finds no confident match (external partner URL) — declines automatically, no prompt at all |

Note: the codebase also has a `safe` tier defined, but no sample issue
currently classifies into it (see the `TODO` in `agent/graph.py`'s
`classify()`) — every run you do will only ever show `restricted` and
`review`, never `safe`.

---

## 1. Golden-path run (approve everything)

```powershell
python -c "import main; main.main()"
```

You'll be prompted **three times**, in this order. Answer `y` each time:

1. **Apply approval for ISSUE-001** (restricted — writing `/en/pricing` to
   `/en/services`)
2. **Publish approval for `/en/services`** (ISSUE-001's page)
3. **Publish approval for `/en/blog/hiring-tips`** (ISSUE-002's page — this
   is a genuinely separate prompt, even though ISSUE-002 never paused at
   the apply step)

### What "correct" looks like

- Before any prompt: three `[fix]` lines, one per issue — ISSUE-001 and
  ISSUE-002 say `(valid)`, ISSUE-003 says `(REJECTED)`.
- Each approval prompt shows a `====...====` banner, then `HUMAN APPROVAL
  REQUIRED (restricted tier)` or `PUBLISH APPROVAL REQUIRED (regardless of
  tier)`, then every payload field (`site`, `issue_id`, `path`,
  `old_value`/`new_value`, etc.) printed underneath, then another
  `====...====` line before the actual `Approve...? (y/n):` prompt.
- Right after you type `y` to the first prompt, you should see
  `[MOCK WRITE] /content/client-main-site/en/services -> broken_url = '/en/pricing'`
  appear immediately — proof the write actually happened, not just that the
  prompt was answered.
- The final `--- Final classified issues ---` block should read:
  - `ISSUE-001: ... apply_status=applied`
  - `ISSUE-002: ... apply_status=applied [NEEDS VISIBILITY]`
  - `ISSUE-003: ... apply_status=needs_human_fix`
- No traceback, no `EOFError`, no crash — the process exits cleanly after
  printing the summary.

---

## 2. Deny an approval — confirm nothing happened

```powershell
python -c "import main; main.main()"
```

This time answer `n` to **both** prompts you're asked (there are only two
this run, because denying ISSUE-001 at the apply step means its page never
reaches the publish gate at all — ISSUE-002 still gets its own independent
publish prompt regardless, since it auto-applied to Author on its own):

1. Apply approval for ISSUE-001 → type `n`
2. Publish approval for `/en/blog/hiring-tips` (ISSUE-002) → type `n`

### What confirms nothing happened

- Immediately after typing `n` to the first prompt, you should see
  `[apply] ISSUE-001 -> declined_by_human` — and critically, **no**
  `[MOCK WRITE]` line for `/en/services` anywhere in the output. If you see
  a `[MOCK WRITE]` line for that page, the denial didn't actually block
  the write — that would be a real bug.
- Similarly, after the second `n`, you should see
  `[publish] /content/client-main-site/en/blog/hiring-tips -> publish_declined_by_human`
  and **no** `[MOCK REPLICATE]` line for that page.
- The final summary should read:
  - `ISSUE-001: ... apply_status=declined_by_human`
  - `ISSUE-002: ... apply_status=applied [NEEDS VISIBILITY]` (it *was*
    written to Author — review tier auto-applies — just never published)
  - `ISSUE-003: ... apply_status=needs_human_fix`
- For the strongest confirmation, follow this immediately with scenario 7
  (audit trail) — you should see `human_denied` for ISSUE-001 and
  `publish_declined_by_human` for ISSUE-002, and critically **no**
  `fix_applied` event for ISSUE-001 anywhere in the trail.

---

## 3. Invalid answer at a prompt — confirm it re-asks

```powershell
python -c "import main; main.main()"
```

At the **first** prompt (apply approval for ISSUE-001), type something that
isn't y/yes/n/no — e.g. `maybe` — then press Enter. Then answer the
remaining prompts normally (`y`, `y`, `y`) to let the run finish cleanly.

### What "correct" looks like

- After typing `maybe`, you should see exactly this line, then the **exact
  same** `Approve writing...` question printed again, still waiting for
  input:
  ```
    Didn't understand 'maybe' -- please answer y/yes or n/no.
  ```
- The process must **not** treat `maybe` as a "no" — if you then answer
  `y` and see `[MOCK WRITE] ... broken_url = '/en/pricing'` appear, that
  confirms the invalid input was discarded rather than silently
  interpreted as a denial.
- Try an empty Enter press too (just hit Enter with no text) — same
  re-prompt behavior should occur.

---

## 4. Concurrent run refusal

This one genuinely needs **two separate terminal windows**, both
`cd`'d into the project directory with the conda env active — the
protection this test verifies is specifically about two independent
processes, not something you can trigger from a single blocking terminal.

**Terminal A** — start a run and stop at the first prompt, but **do not
answer it**:

```powershell
python -c "import main; main.main()"
```

Wait for the `Approve writing broken_url=...` prompt to appear, then leave
it sitting there unanswered.

**Terminal B** — while Terminal A is still paused, run the exact same
command:

```powershell
python -c "import main; main.main()"
```

### What "correct" looks like

Terminal B should fail immediately with a traceback ending in:

```
agent.pending_runs.PendingRunExistsError: Site 'client-main-site' already has a pending run (thread_id='<some-uuid>'). Resolve it first -- e.g. main.resume('client-main-site', '<some-uuid>', 'y') -- before starting a new run for this site.
```

The UUID will differ each time — that's expected, it's Terminal A's actual
`thread_id` (also printed at the very top of Terminal A's output as
`[site=client-main-site thread_id=...]`). Terminal B must **not** proceed
to detect/classify/fix anything — the refusal happens before any of that.

Afterward, go back to Terminal A and answer its prompts (or press
`Ctrl+C` to abandon it), then reset state before the next scenario — a
`Ctrl+C`'d run leaves a stale entry in `pending_runs.json` that the reset
command clears.

---

## 5. GenerationRequest approval prompt — readable draft, not raw JSON

Content generation isn't wired into `main.py` yet, so this uses a small
dedicated script instead (`manual_test_generation.py`, already in the
project root):

```powershell
python manual_test_generation.py
```

It auto-detects whether a real local Ollama server is reachable and prints
a clear note either way; either path reaches the same prompt. Answer `y`
to both prompts (apply, then publish).

### What "correct" looks like

The **apply approval prompt** (`HUMAN APPROVAL REQUIRED (restricted
tier)`) must show the drafted page laid out like this — `TITLE:` first,
then `BODY:`, indented, plain text:

```
  new_value:
      TITLE: <a real title>
      BODY: <a real paragraph of body text>
```

**Not** this (the bug this was checking for):

```
  new_value: {"body": "...", "title": "..."}
```

If you see a `{`, a `\"`, or `"title":` anywhere in that block, the fix
regressed — flag it.

The **publish approval prompt** (`PUBLISH APPROVAL REQUIRED`) shows the
same readable layout inside its `fixes:` list — each entry indented under
its `issue_id`/`field_name`, `TITLE:`/`BODY:` laid out the same way as the
apply prompt:

```
  fixes:
    - GEN-xxxxxxxx: content:
      TITLE: <a real title>
      BODY: <a real paragraph of body text>
```

If instead you see `'new_value': '{"body": ...'` inside that list, the fix
regressed — flag it.

Also confirm the write actually happened: after your first `y`, look for
`[MOCK CREATE PAGE] /content/client-main-site/en/careers (client-main-site) <- {...}`.

---

## 6. Simulated Ollama failure mid-run

Two ways to do this — pick whichever is easier for you:

- **If you have a real local Ollama running**: stop it (close the
  `ollama serve` process / stop the Ollama service) before running the
  command below.
- **Otherwise (works regardless of whether Ollama is installed at all)**:
  point the agent at an address nothing is listening on. This is the more
  reliable, reproducible option and is what was used to verify this
  scenario:

```powershell
$env:OLLAMA_BASE_URL = "http://localhost:1"
python -c "import main; main.main()"
```

Answer `y` to both prompts you're asked (there are only two this run —
see below for why).

**Afterward, unset the override** so it doesn't silently affect later
scenarios in the same PowerShell session:

```powershell
Remove-Item Env:\OLLAMA_BASE_URL
```

### What "correct" looks like

- In the `[fix]` section, ISSUE-002 shows `(REJECTED)` with a connection
  error, e.g.:
  ```
  [fix] ISSUE-002 -> llm_meta_description (REJECTED): LLM call failed: HTTPConnectionPool(host='localhost', port=1): Max retries exceeded ...
  ```
  This happens on the **first** attempt only — a connection failure is not
  retried (only a *validation* failure gets the one bounded retry), so
  you won't see a `generation_retry`-style message here.
- ISSUE-001 and ISSUE-003 are completely unaffected: ISSUE-001 still shows
  `(valid)` and still prompts you for approval normally; ISSUE-003 still
  shows its own, unrelated `(REJECTED)` reason (`No confident replacement
  found...`), not an LLM error.
- You're only asked **two** prompts this run (apply for ISSUE-001, publish
  for `/en/services`) — not three, because ISSUE-002 never got applied
  (no valid fix), so it never reaches the publish gate at all.
- The run reaches a normal final summary and exits cleanly — **no crash,
  no traceback** — with:
  - `ISSUE-001: ... apply_status=applied`
  - `ISSUE-002: ... apply_status=needs_human_fix`
  - `ISSUE-003: ... apply_status=needs_human_fix`

  This is the actual point of the test: one issue's LLM backend being down
  must not take the rest of the run down with it.

---

## 7. Full audit trail / timeline

Run this after any of the scenarios above (don't reset state first if you
want to see that scenario's events):

```powershell
python -c "from agent.audit import print_timeline; print_timeline(site='client-main-site')"
```

To trace one issue across its whole lifecycle instead of the whole site:

```powershell
python -c "from agent.audit import print_timeline; print_timeline(issue_id='ISSUE-001')"
```

### What a complete, trustworthy trace should contain

Each line is `[timestamp] site / issue_id -- event_type (actor): detail`,
with a `reason: ...` line underneath wherever a reason was given. For a
golden-path run (scenario 1), you should see, **in this order, for each
issue**:

- `issue_detected` — every issue starts here, always
- `tier_assigned` — with a `reason` explaining *why* that tier
- `fix_proposed` or `fix_declined` — with the strategy and outcome
- for ISSUE-001 only: `pending_approval` → `human_approved` (actor:
  `human`) → `fix_applied`
- for ISSUE-002: `fix_applied` directly (review tier auto-applies, no
  apply-gate prompt)
- for ISSUE-003: `needs_human_fix` (no fix to apply)
- for any page that reached publish: `publish_pending` →
  `human_approved_publish` (or `human_denied_publish`) → `published` (or
  `publish_declined_by_human`)

**Red flags** — any of these mean something is wrong, not just cosmetically
off:

- An issue with **no** `issue_detected` line at all (nothing should ever
  disappear silently)
- A trail that doesn't end in one of: `fix_applied`, `human_denied`,
  `needs_human_fix`, `write_failed`, `published`,
  `publish_declined_by_human`, `publish_failed` — i.e. it just stops
  mid-flow
- A `fix_applied` or `published` event with **no** preceding
  `human_approved`/`human_approved_publish` for a restricted-tier issue —
  that would mean something got written without ever actually being
  approved
- Two `issue_detected` events for the same `issue_id` in one continuous
  trail — that would mean something got re-detected after already being
  resolved

**Cosmetic note, not a bug**: on a default PowerShell/console codepage, the
em dashes (`—`) in a couple of `reason` strings (e.g. "broken link found in
nav — high-visibility placement...") may render as `�`. If it bothers you,
run `$env:PYTHONIOENCODING = "utf-8"` once per session before these
commands — confirmed to fix it.

---

## Files this guide relies on

- `main.py` — `run()`/`resume()`/`main()`, and `_terminal_get_answer()`
  (the actual interactive prompt code)
- `manual_test_generation.py` — standalone script for scenario 5 (not
  production code, not covered by the automated test suite; it exists
  purely so you can reach a real generation approval prompt, since
  `main.py` has no generation entry point yet)
- `agent/audit.py` — `print_timeline()`, `read_events()`
- `aem_adapter/mock.py` — the sample issue data every scenario is built on

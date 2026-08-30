import functools

from langgraph.graph import StateGraph, END
from langgraph.types import interrupt
from aem_adapter.base import AEMAdapter, AEMAdapterError, Issue
from llm_client.base import LLMClient
from .state import AgentState
from .fixes import FixProposal
from .link_resolver import resolve_broken_link
from .validation import validate_meta_description
from .approval import is_approved
from .audit import log_event


def _meta_description_prompt(page_content: dict) -> str:
    title = page_content.get("title", "")
    body = page_content.get("body", "")
    return (
        "Write an SEO meta description for the following web page.\n"
        f"Title: {title}\n"
        f"Body: {body}\n\n"
        "Rules:\n"
        "- Respond with ONLY the meta description text, nothing else.\n"
        "- No preamble, no quotes, no markdown, no explanation.\n"
        "- One sentence, plain text, maximum 155 characters.\n"
        "- Only use facts that appear in the title or body above. Do not "
        "invent statistics, dates, names, or claims that aren't there."
    )


def _fix_broken_link(valid_pages: list, issue: Issue) -> FixProposal:
    broken_url = issue.evidence.get("broken_url", "")
    match = resolve_broken_link(broken_url, valid_pages)

    if match is None:
        return FixProposal(
            issue_id=issue.issue_id,
            strategy="deterministic_link_lookup",
            field_name="broken_url",
            old_value=broken_url,
            new_value="",
            valid=False,
            notes="No confident replacement found among known valid pages",
        )

    return FixProposal(
        issue_id=issue.issue_id,
        strategy="deterministic_link_lookup",
        field_name="broken_url",
        old_value=broken_url,
        new_value=match["url"],
        valid=True,
        notes=f"Matched by keyword overlap with {match['path']}",
    )


def _fix_missing_meta_description(adapter: AEMAdapter, llm_client: LLMClient, issue: Issue) -> FixProposal:
    try:
        page_content = adapter.get_page_content(issue.site, issue.path)
    except AEMAdapterError as exc:
        return FixProposal(
            issue_id=issue.issue_id,
            strategy="llm_meta_description",
            field_name="meta_description",
            old_value="",
            new_value="",
            valid=False,
            notes=f"adapter error: {exc}",
        )
    old_value = page_content.get("meta_description", "")
    prompt = _meta_description_prompt(page_content)

    # A local/small-model LLM server can legitimately be down, slow, or
    # unreachable. That's a fact about this one issue, not a reason to
    # abort every other issue in the run -- so a failure here is treated
    # exactly like a validation failure: an invalid proposal with the
    # error as the reason, not a propagated exception. This is a
    # distinct failure mode from a rejected draft, though -- a backend
    # that's down or unreachable right now isn't likely to come back up
    # in the time it takes to retry, so a call failure returns
    # immediately rather than consuming the retry budget below.
    #
    # Retrying is bounded at exactly one extra attempt when the LLM DOES
    # respond but the draft fails validation, not looped until success --
    # a small local model that fails validation once is not reliably
    # going to succeed no matter how many times it's asked, and this
    # must never become an unbounded (or even large-N) retry loop. The
    # validator itself is never loosened between attempts; the retry
    # only gives the model a second independent sample against the exact
    # same strict bar.
    is_valid = False
    reason = ""
    cleaned = ""
    for attempt in (1, 2):
        try:
            raw_output = llm_client.generate(prompt)
        except Exception as exc:
            return FixProposal(
                issue_id=issue.issue_id,
                strategy="llm_meta_description",
                field_name="meta_description",
                old_value=old_value,
                new_value="",
                valid=False,
                notes=f"LLM call failed: {exc}",
            )

        is_valid, reason, cleaned = validate_meta_description(raw_output, page_content)

        if is_valid:
            if attempt == 2:
                log_event(
                    site=issue.site,
                    issue_id=issue.issue_id,
                    event_type="fix_retry",
                    detail="strategy=llm_meta_description attempt=2 passed validation after retry",
                    reason=reason,
                )
            break

        if attempt == 1:
            log_event(
                site=issue.site,
                issue_id=issue.issue_id,
                event_type="fix_retry",
                detail="strategy=llm_meta_description attempt=1 failed validation, retrying once",
                reason=reason,
            )
        else:
            log_event(
                site=issue.site,
                issue_id=issue.issue_id,
                event_type="fix_retry",
                detail="strategy=llm_meta_description attempt=2 failed validation, giving up after retry",
                reason=reason,
            )

    return FixProposal(
        issue_id=issue.issue_id,
        strategy="llm_meta_description",
        field_name="meta_description",
        old_value=old_value,
        new_value=cleaned if is_valid else "",
        valid=is_valid,
        notes=reason,
    )


def publish(state: AgentState, adapter: AEMAdapter) -> AgentState:
    """
    The publish gate: a human always approves before anything reaches
    Production, regardless of tier — including safe/review-tier
    issues that were auto-applied to Author without any human
    touching apply at all. This is a SEPARATE gate from apply's
    tier-based one; every page with at least one applied fix ends up
    here, no matter how lightly (or not at all) its Author-side
    write was gated.

    Grouped by page, not by issue: a page can have several fixed
    issues, but there's one publish decision per page, not one per
    fix — approving a page publishes everything that page's applied
    fixes changed, together.

    Same two-pass structure as apply(), for the same reason: this
    node can call interrupt() once per pending page, in a loop, in
    one node execution, and LangGraph replays the whole node from
    the top on every resume. Any side effect placed before or
    between interrupt() calls in that loop would replay too, once
    per later resume in the same run — that's the exact
    duplicate-trigger bug already found and fixed in apply() (see
    its docstring). Pass 1 does nothing but collect decisions via
    interrupt(); pass 2 — which only ever runs once every interrupt
    collected above is already resolved — is where every
    trigger_replication() call and every audit log entry actually
    happens, exactly once per page.

    publish_pending / human_approved_publish / human_denied_publish
    are logged from main.py's driving loop, not from here, for the
    same reason apply's equivalent events are: that loop is the only
    place that observes each interrupt and each answer at the moment
    it actually happens, not bunched to whenever the *last* pending
    page in the run happens to be resolved.

    published / publish_declined_by_human / publish_failed ARE
    logged from pass 2 here (unlike apply, which never logs a
    distinct "declined_by_human" audit event, relying on
    main.py's "human_denied" as that issue's terminal entry).
    Publishing to Production is the more consequential action, so
    this trail deliberately records an explicit final outcome for
    every page, not just the human's raw answer.

    A standalone, module-level function (not a closure inside
    build_graph()) specifically so agent/generation.py's content-
    generation pipeline can add this exact same node, unmodified, to
    its own separate graph -- see build_generation_graph() there. This
    function only ever reads state["site"]/state["classified"]
    generically (a list of {"issue", "fix", "apply_status"} dicts
    grouped by page path) and calls adapter.trigger_replication(); it
    has no idea, and needs no idea, whether a given entry came from a
    detected-and-fixed issue or a freshly generated page, so there is
    nothing here to special-case for the generation pipeline to reuse.
    adapter is passed explicitly (not closed over) for exactly that
    reason -- this function belongs to neither pipeline in particular.
    """
    applied_by_path: dict = {}
    for entry in state["classified"]:
        if entry.get("apply_status") == "applied":
            applied_by_path.setdefault(entry["issue"].path, []).append(entry)

    decisions = {}  # path -> bool

    for path, entries in applied_by_path.items():
        issue_ids = [e["issue"].issue_id for e in entries]
        fixes = [
            {
                "issue_id": e["issue"].issue_id,
                # issue_type rides along here purely as display metadata
                # -- e.g. so main.py's _terminal_get_answer can render a
                # page_generation entry's new_value readably (see
                # format_draft_for_review() in agent/generation.py)
                # without this function needing to know or care what
                # that means. Generic for both pipelines: a fix-pipeline
                # entry gets its ordinary issue_type here too.
                "issue_type": e["issue"].issue_type,
                "field_name": e["fix"].field_name,
                "new_value": e["fix"].new_value,
            }
            for e in entries
        ]
        decision = interrupt(
            {
                "kind": "publish_approval",
                "site": state["site"],
                "path": path,
                "issue_ids": issue_ids,
                "fixes": fixes,
                "prompt": (
                    f"Approve publishing {path} to Production? "
                    f"(fixes for {', '.join(issue_ids)}) (y/n): "
                ),
            }
        )
        decisions[path] = is_approved(decision)

    for path, entries in applied_by_path.items():
        issue_ids = [e["issue"].issue_id for e in entries]

        if not decisions[path]:
            for entry in entries:
                entry["publish_status"] = "publish_declined_by_human"
            for issue_id in issue_ids:
                log_event(
                    state["site"], issue_id, "publish_declined_by_human",
                    f"human denied publishing {path}",
                    reason="publish requires human sign-off regardless of tier",
                )
            print(f"[publish] {path} -> publish_declined_by_human")
            continue

        try:
            success = adapter.trigger_replication(state["site"], path)
        except AEMAdapterError as exc:
            for entry in entries:
                entry["publish_status"] = "needs_human_fix"
            for issue_id in issue_ids:
                log_event(
                    state["site"], issue_id, "needs_human_fix",
                    f"adapter.trigger_replication raised for {path}",
                    reason=f"adapter error: {exc}",
                )
            print(f"[publish] {path} -> needs_human_fix (adapter error)")
            continue
        if not success:
            for entry in entries:
                entry["publish_status"] = "publish_failed"
            for issue_id in issue_ids:
                log_event(
                    state["site"], issue_id, "publish_failed",
                    f"trigger_replication failed for {path}",
                    reason="adapter reported the publish did not succeed",
                )
            print(f"[publish] {path} -> publish_failed")
            continue

        for entry in entries:
            entry["publish_status"] = "published"
        for issue_id in issue_ids:
            log_event(
                state["site"], issue_id, "published",
                f"published {path} to Production",
                reason="approved by human",
            )
        print(f"[publish] {path} -> published")

    return state


def build_graph(adapter: AEMAdapter, llm_client: LLMClient, checkpointer):
    """
    Builds the agent graph. The adapter, LLM client, and checkpointer are
    all injected here — this function doesn't care whether it's talking
    to mocks or the real thing later, or where checkpoints are stored.

    A checkpointer is required (not optional) because the apply node uses
    interrupt() for restricted-tier issues. interrupt() only works with a
    checkpointer compiled into the graph -- it's what lets the paused
    state survive between the invoke() call that hits the interrupt and
    the later invoke(Command(resume=...)) call that continues it.
    """

    def detect(state: AgentState) -> AgentState:
        # get_issues() is a whole-site call, not a per-issue one -- there
        # are no issues yet to isolate a failure to. So the isolation
        # here is at the run level: a detect failure must not crash the
        # process. But an empty issues list must NEVER be the only trace
        # of that failure -- "detection broke" and "site is genuinely
        # clean" are completely different outcomes (one means the issue
        # count is unknown, the other means it's confidently zero), and
        # collapsing them into the same state["issues"] == [] shape would
        # let a flaky/broken adapter connection quietly masquerade as a
        # clean bill of health to anyone reading the result. So this sets
        # a dedicated state["detect_failed"] flag (checked explicitly by
        # main.py's terminal summary, not inferred from an empty list)
        # and logs a dedicated "detect_failed" event_type -- never
        # "needs_human_fix", which already has a specific, different,
        # per-issue meaning everywhere else in this trail and would bury
        # a run-level failure as just one more ordinary entry among many.
        try:
            issues = adapter.get_issues(state["site"])
        except AEMAdapterError as exc:
            print(
                f"\n{'!' * 70}\n"
                f"!! DETECTION FAILED for site={state['site']!r} -- "
                f"issue count is UNKNOWN, NOT zero.\n"
                f"!! reason: {exc}\n"
                f"{'!' * 70}\n"
            )
            log_event(
                site=state["site"],
                issue_id="(site)",
                event_type="detect_failed",
                detail=f"adapter.get_issues failed for {state['site']}",
                reason=f"adapter error: {exc}",
            )
            state["issues"] = []
            state["detect_failed"] = True
            state["detect_error"] = str(exc)
            return state
        print(f"[detect] Found {len(issues)} issue(s) on {state['site']}")
        for issue in issues:
            log_event(
                site=issue.site,
                issue_id=issue.issue_id,
                event_type="issue_detected",
                detail=f"{issue.issue_type}: {issue.detail}",
            )
        state["issues"] = issues
        state["detect_failed"] = False
        return state

    def classify(state: AgentState) -> AgentState:
        """
        Rule-based tiering — no LLM involved here on purpose. Risk
        classification should be deterministic and explainable, not
        a model's guess.
        """
        classified = []
        for issue in state["issues"]:
            if issue.issue_type == "broken_link" and issue.evidence.get("found_in") == "nav":
                tier = "restricted"
                reason = "broken link found in nav — high-visibility placement, requires human approval before writing"
            elif issue.issue_type == "broken_link":
                tier = "review"
                reason = "broken link outside nav — lower visibility, auto-fix allowed but flagged for visibility"
            elif issue.issue_type == "missing_meta_description":
                tier = "review"
                reason = "missing SEO metadata — auto-fix allowed but flagged for visibility"
            else:
                # Fail-safe default: an issue_type nobody has explicitly
                # reasoned about yet gets the MOST caution, not the
                # least. "safe" must be an affirmative, deliberate
                # classification for a specific issue_type, never a
                # fallback for the unknown.
                # TODO: "safe" tier currently has no issue_type mapped to
                # it with a working fix strategy in fix() -- deciding
                # which issue types are genuinely safe enough for
                # zero-touch autonomy is a deliberate future decision,
                # not something to default into here.
                tier = "restricted"
                reason = "unrecognized issue_type — no classification rule matched, defaulting to maximum caution"

            classified.append({"issue": issue, "tier": tier})
            print(f"[classify] {issue.issue_id} ({issue.issue_type}) -> tier={tier}")
            log_event(
                site=issue.site,
                issue_id=issue.issue_id,
                event_type="tier_assigned",
                detail=f"tier={tier}",
                reason=reason,
            )

        state["classified"] = classified
        return state

    def fix(state: AgentState) -> AgentState:
        """
        Attaches a proposed fix to each classified issue. Broken links are
        resolved deterministically against the adapter's known-good page
        list; missing meta descriptions are drafted by the LLM and then
        validated before being accepted. Nothing is written back to AEM
        here — that's the approval gate's job, later.
        """
        # Fetched once per run, not once per broken-link issue -- every
        # issue on this run is for the same site, so the list would be
        # identical on every call. Against the mock this only saves a
        # dict lookup, but against a RealAEMAdapter later it turns N
        # redundant sitemap API calls into 1.
        #
        # If this one call fails, there's no valid_pages list for any
        # broken-link issue in this run to use -- so the failure is
        # isolated per issue below (each broken_link issue gets its own
        # invalid FixProposal citing the adapter error) rather than
        # raising here and taking down fix() -- and therefore the whole
        # run -- for issues that have nothing to do with broken links.
        try:
            valid_pages = adapter.get_valid_pages(state["site"])
            valid_pages_error = None
        except AEMAdapterError as exc:
            valid_pages = []
            valid_pages_error = exc

        for entry in state["classified"]:
            issue = entry["issue"]

            if issue.issue_type == "broken_link" and valid_pages_error is not None:
                entry["fix"] = FixProposal(
                    issue_id=issue.issue_id,
                    strategy="deterministic_link_lookup",
                    field_name="broken_url",
                    old_value=issue.evidence.get("broken_url", ""),
                    new_value="",
                    valid=False,
                    notes=f"adapter error: {valid_pages_error}",
                )
            elif issue.issue_type == "broken_link":
                entry["fix"] = _fix_broken_link(valid_pages, issue)
            elif issue.issue_type == "missing_meta_description":
                entry["fix"] = _fix_missing_meta_description(adapter, llm_client, issue)
            else:
                entry["fix"] = None

            proposal = entry["fix"]
            if proposal:
                status = "valid" if proposal.valid else "REJECTED"
                print(f"[fix] {issue.issue_id} -> {proposal.strategy} ({status}): {proposal.notes}")
                log_event(
                    site=issue.site,
                    issue_id=issue.issue_id,
                    event_type="fix_proposed" if proposal.valid else "fix_declined",
                    detail=f"strategy={proposal.strategy} new_value={proposal.new_value!r}"
                    if proposal.valid
                    else f"strategy={proposal.strategy}",
                    reason=proposal.notes,
                )
            else:
                log_event(
                    site=issue.site,
                    issue_id=issue.issue_id,
                    event_type="fix_declined",
                    detail="no fix strategy for this issue_type",
                    reason=f"issue_type={issue.issue_type!r} is not handled by the fix node",
                )

        return state

    def apply(state: AgentState) -> AgentState:
        """
        Writes accepted fixes to Author. This node governs writes to
        Author ONLY — publishing to Production is a separate, later gate
        with its own human-approval rule regardless of tier, and nothing
        here calls trigger_replication.

        - safe / review tiers: written immediately, no pause. review is
          additionally flagged with applied_notice=True so it's easy to
          surface prominently later, even though it wasn't blocked.
        - restricted tier: nothing is written until a human approves via
          interrupt(). A denial leaves the issue unapplied.
        - no fix proposal (link resolver declined) or a fix that failed
          validation: there's nothing valid to write regardless of tier —
          marked needs_human_fix so it passes through visibly rather than
          being silently dropped.

        Split into two passes on purpose. LangGraph replays this entire
        node from the top on every resume — an already-answered
        interrupt() just returns its cached value instantly, so replaying
        the loop that calls it is harmless *by itself*. But any other
        side effect placed before or between interrupt() calls in that
        same loop replays too, every time a later interrupt in the same
        run is resumed (verified empirically while building this: with
        two restricted issues, a write placed before the loop's first
        interrupt() fired 3 times, not once). So pass 1 does nothing but
        collect decisions via interrupt(); pass 2 — which only ever runs
        once every interrupt collected above is already resolved — is
        where every write and audit log entry actually happens, exactly
        once per issue, no matter how many restricted issues (and
        therefore separate resume cycles) were in this run.

        pending_approval / human_approved / human_denied are logged from
        main.py's driving loop, not from here — that loop is the only
        place that observes each interrupt and each answer at the actual
        moment it happens. Logging them from pass 2 instead would bunch
        every restricted issue's timestamp to whenever the *last* one in
        the run was resolved, which is wrong when issues are approved at
        different times.
        """
        decisions = {}  # issue_id -> bool, only for restricted issues with a valid fix

        for entry in state["classified"]:
            issue = entry["issue"]
            proposal = entry.get("fix")
            if proposal and proposal.valid and entry["tier"] == "restricted":
                decision = interrupt(
                    {
                        "kind": "apply_approval",
                        "site": issue.site,
                        "issue_id": issue.issue_id,
                        "issue_type": issue.issue_type,
                        "path": issue.path,
                        "field_name": proposal.field_name,
                        "old_value": proposal.old_value,
                        "new_value": proposal.new_value,
                        "notes": proposal.notes,
                        "prompt": (
                            f"Approve writing {proposal.field_name}="
                            f"{proposal.new_value!r} to {issue.path}? (y/n): "
                        ),
                    }
                )
                decisions[issue.issue_id] = is_approved(decision)

        for entry in state["classified"]:
            issue = entry["issue"]
            proposal = entry.get("fix")

            if proposal is None or not proposal.valid:
                entry["apply_status"] = "needs_human_fix"
                reason = proposal.notes if proposal else f"issue_type={issue.issue_type!r} has no fix strategy"
                print(f"[apply] {issue.issue_id} -> needs_human_fix")
                log_event(issue.site, issue.issue_id, "needs_human_fix", "no valid fix to apply", reason=reason)
                continue

            tier = entry["tier"]

            if tier == "restricted" and not decisions[issue.issue_id]:
                entry["apply_status"] = "declined_by_human"
                print(f"[apply] {issue.issue_id} -> declined_by_human")
                continue

            try:
                success = adapter.update_field(
                    issue.site, issue.path, proposal.field_name, proposal.new_value
                )
            except AEMAdapterError as exc:
                entry["apply_status"] = "needs_human_fix"
                print(f"[apply] {issue.issue_id} -> needs_human_fix (adapter error)")
                log_event(
                    issue.site, issue.issue_id, "needs_human_fix",
                    f"adapter.update_field raised for {proposal.field_name}",
                    reason=f"adapter error: {exc}",
                )
                continue
            if not success:
                entry["apply_status"] = "write_failed"
                print(f"[apply] {issue.issue_id} -> write_failed")
                log_event(
                    issue.site, issue.issue_id, "write_failed",
                    f"adapter.update_field failed for {proposal.field_name}",
                    reason="adapter reported the write did not succeed",
                )
                continue

            entry["apply_status"] = "applied"
            if tier == "review":
                entry["applied_notice"] = True
            print(f"[apply] {issue.issue_id} -> applied (tier={tier})")
            log_event(
                issue.site, issue.issue_id, "fix_applied",
                f"wrote {proposal.field_name}={proposal.new_value!r} to Author",
                reason=("applied after human approval" if tier == "restricted"
                        else f"auto-applied (tier={tier})"),
            )

        return state

    graph = StateGraph(AgentState)
    graph.add_node("detect", detect)
    graph.add_node("classify", classify)
    graph.add_node("fix", fix)
    graph.add_node("apply", apply)
    # functools.partial, not the bare function, because publish() is now
    # a module-level function (see its own docstring) shared with
    # agent/generation.py's build_generation_graph() -- adapter has to
    # be bound explicitly here since publish() no longer closes over it.
    graph.add_node("publish", functools.partial(publish, adapter=adapter))
    graph.set_entry_point("detect")
    graph.add_edge("detect", "classify")
    graph.add_edge("classify", "fix")
    graph.add_edge("fix", "apply")
    graph.add_edge("apply", "publish")
    graph.add_edge("publish", END)
    return graph.compile(checkpointer=checkpointer)

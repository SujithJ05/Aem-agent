"""
Content generation for entirely new pages -- a capability that runs
PARALLEL to the existing detect/classify/fix/apply/publish pipeline in
agent/graph.py, not merged into it.

A GenerationRequest never flows through detect() or classify(): there is
no existing page to detect a problem on (the page doesn't exist yet),
and no tiering decision to make -- every generation request is
restricted, unconditionally, by design (see build_generation_graph()).
So this module builds its own separate graph, with its own state type
and its own entry point, rather than teaching the existing graph a new
issue_type.

Where a piece of the existing pipeline is genuinely the same shape and
behavior for a generated page as for a fixed one, this reuses it
directly instead of reimplementing it:
  - Issue and FixProposal (agent/fixes.py, aem_adapter/base.py) are
    already generic dataclasses -- issue_type/strategy are plain
    strings, not closed enums -- so a generation request's synthetic
    "issue" and drafted content are represented with the same two
    types, not new parallel ones.
  - publish() (agent/graph.py) is reused completely unmodified as this
    graph's own publish node -- see build_generation_graph()'s
    docstring for why that's safe.
  - agent.runner.drive_to_completion is reused unmodified too, by
    keeping this module's interrupt() payloads shaped exactly like the
    fix pipeline's ("kind": "apply_approval"/"publish_approval" plus
    the same field names) -- it only ever inspects payload["kind"] and
    generic dict keys, so it has no idea a request came from here.

Only what's genuinely different gets new code: drafting a whole new
page's content (not patching one field on a page that already exists),
and the apply gate, which is unconditionally restricted and calls
adapter.create_page() instead of adapter.update_field().
"""
import functools
import json
import re
import uuid
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple, TypedDict

from langgraph.graph import StateGraph, END
from langgraph.types import interrupt

from aem_adapter.base import AEMAdapter, AEMAdapterError, Issue
from llm_client.base import LLMClient
from .fixes import FixProposal
from .approval import is_approved
from .audit import log_event
from .graph import publish
from .validation import _normalize, _significant_words
from . import generation_examples


@dataclass
class GenerationRequest:
    """
    A request to draft an entirely new page -- as opposed to an Issue,
    which describes something wrong with a page that already exists.

    brief is a short, free-text description of what's wanted, and is
    the ONLY source of truth a draft is allowed to pull facts from (see
    validate_generated_content) -- there's no existing page content to
    ground against the way a meta-description fix grounds against the
    page it's already on.
    """
    site: str
    path: str
    page_type: str
    brief: str


class GenerationState(TypedDict):
    site: str
    request: GenerationRequest
    # Deliberately the SAME shape as AgentState's classified list (a
    # list of {"issue", "tier"?, "fix", "apply_status", "publish_status"}
    # dicts grouped by page path) -- not because this is secretly the
    # same state type (it isn't; this is its own independent TypedDict),
    # but because publish() (agent/graph.py, reused unmodified below)
    # reads state["classified"] generically and needs nothing more than
    # this shape to work. Holds exactly one entry for now -- one
    # GenerationRequest, one page -- see build_generation_graph().
    classified: List[Dict[str, Any]]


MIN_TITLE_LENGTH = 8
MAX_TITLE_LENGTH = 70
MIN_BODY_LENGTH = 40
MAX_BODY_LENGTH = 700

# Looser than validate_meta_description's MAX_NOVEL_WORD_RATIO (0.35):
# that function grounds a SUMMARY against an EXISTING page's actual
# text, where staying close to the source is the entire point. This
# grounds freshly DRAFTED body copy against a short brief -- some
# elaboration beyond the brief's literal wording is expected and
# desired, not a defect. What must never happen is a fabricated
# concrete fact (a number, in particular); that's checked separately
# and just as strictly as the meta-description path below.
MAX_NOVEL_WORD_RATIO = 0.75

# A bounded, non-exhaustive list of unsubstantiated superlative/
# certification-style marketing phrases -- the category of legal risk in
# generated copy the numeric-fabrication check above doesn't catch (no
# number involved, so nothing there flags "industry-leading" or
# "guaranteed"). Rejected unconditionally, regardless of whether the
# phrase also happens to appear in the brief: unlike a number (where
# "the brief said so" is a legitimate source for a fact), a brief typing
# "industry-leading" is not evidence FOR that claim -- it's still an
# unsubstantiated superlative once it's in published page copy, so the
# grounding-against-the-brief logic that applies to numbers deliberately
# does NOT apply here. A short brief from whoever requested the page is
# not a citation, a certification, or proof of a #1 ranking.
_UNSUBSTANTIATED_CLAIM_PATTERNS = [
    r"\bindustry[- ]leading\b",
    r"\bbest[- ]in[- ]class\b",
    r"\bworld[- ]class\b",
    r"\bworld'?s\s+best\b",
    r"\baward[- ]winning\b",
    r"\bguarantee(?:d|s)?\b",
    r"\brisk[- ]free\b",
    r"\btrusted\s+by\b",
    r"\bcertified\b",
    r"#\s?1\b",
    r"\bnumber\s+one\b",
    r"\btop[- ]rated\b",
    r"\bleading\s+provider\b",
    r"\bproven\b",
    r"\b100%\s*(?:satisfaction|guaranteed)\b",
]


def format_draft_for_review(new_value: str) -> str:
    """
    Pretty-prints a generation draft for a human reviewing it at the
    apply_approval prompt. new_value is stored as json.dumps(content)
    (see _draft_page_content()'s docstring for that convention) -- fine
    for round-tripping through FixProposal and the checkpointer, but not
    something a non-technical reviewer should have to read as an escaped
    JSON string to judge whether a page is fit to write. This is a
    DISPLAY-ONLY transform: it never touches the stored representation
    (FixProposal.new_value stays json.dumps(content) everywhere else --
    apply_generated_page's json.loads(proposal.new_value) round-trip is
    unaffected; only what a caller chooses to print is).

    Falls back to the raw string unchanged if it isn't a JSON object --
    e.g. if a caller applies this to some other node's new_value, which
    is a plain field value, not JSON. Callers decide WHEN to call this
    (see main.py's _terminal_get_answer, which only does so for a
    page_generation payload); this function doesn't guess.
    """
    try:
        content = json.loads(new_value)
    except (json.JSONDecodeError, TypeError):
        return new_value
    if not isinstance(content, dict):
        return new_value
    # "title" first if present -- content's key order here is
    # alphabetical (from _draft_page_content's json.dumps(...,
    # sort_keys=True)), which puts "body" before "title" and reads
    # backwards for a human reviewer.
    ordered_keys = sorted(content.keys(), key=lambda k: (k != "title", k))
    lines = "\n".join(f"      {key.upper()}: {content[key]}" for key in ordered_keys)
    return f"\n{lines}"


def _generation_prompt(request: GenerationRequest, examples: List[Dict[str, Any]]) -> str:
    if examples:
        examples_block = "\n\n".join(
            f"Example brief: {ex['brief']}\n"
            f"Example TITLE: {ex['generated_content'].get('title', '')}\n"
            f"Example BODY: {ex['generated_content'].get('body', '')}"
            for ex in examples
        )
        style_guidance = (
            "Match the tone, structure, and length of the approved examples "
            "below -- they are this site's own previously-approved pages, and "
            "the closest thing to a brand guide that exists right now.\n\n"
            f"{examples_block}"
        )
    else:
        # No brand guide and no approved examples yet -- fall back to a
        # plain, generic default rather than inventing a "voice" with
        # nothing real to base it on.
        style_guidance = (
            "No approved examples exist yet for this site, so use a plain, "
            "professional, factual tone. Do not invent a distinctive brand "
            "voice -- there is nothing to base one on yet."
        )

    return (
        f"Draft a new {request.page_type} page for the following brief.\n"
        f"Brief: {request.brief}\n\n"
        f"{style_guidance}\n\n"
        "Rules:\n"
        "- Respond in EXACTLY this format, nothing else:\n"
        "  TITLE: <page title>\n"
        "  BODY: <page body text>\n"
        "- No preamble, no markdown, no explanation outside those two lines.\n"
        "- Only use facts that appear in the brief above. Do not invent "
        "statistics, dates, names, or claims that aren't there.\n"
        f"- Title: {MIN_TITLE_LENGTH}-{MAX_TITLE_LENGTH} characters. "
        f"Body: {MIN_BODY_LENGTH}-{MAX_BODY_LENGTH} characters."
    )


def validate_generated_content(
    raw_output: str, request: GenerationRequest
) -> Tuple[bool, str, Dict[str, str]]:
    """
    Strict, deterministic validation of an LLM-drafted page -- same
    spirit as agent/validation.py's validate_meta_description: checks
    structure as well as content, since a well-formatted but fabricated
    draft should fail just as loudly as a rambling one.

    Returns (is_valid, reason, content). content is only meaningful when
    is_valid is True, and is exactly the {"title", "body"} dict that
    would be written via adapter.create_page().
    """
    text = raw_output.strip()
    if not text:
        return False, "empty output", {}

    lines = text.splitlines()
    if not lines[0].strip().upper().startswith("TITLE:"):
        return False, "output does not start with a 'TITLE:' line (model likely added preamble/commentary)", {}
    title = lines[0].split(":", 1)[1].strip()

    body_line_index = None
    for i, line in enumerate(lines[1:], start=1):
        if line.strip().upper().startswith("BODY:"):
            body_line_index = i
            break
    if body_line_index is None:
        return False, "output has no 'BODY:' line", {}

    # Anything between TITLE: and BODY: that isn't blank is unexpected
    # commentary, not content -- reject rather than silently drop it.
    between = [l for l in lines[1:body_line_index] if l.strip()]
    if between:
        return False, "unexpected content between the TITLE: and BODY: lines", {}

    first_body_line = lines[body_line_index].split(":", 1)[1].strip()
    body = "\n".join([first_body_line] + lines[body_line_index + 1:]).strip()

    if not title:
        return False, "title is empty", {}
    if not (MIN_TITLE_LENGTH <= len(title) <= MAX_TITLE_LENGTH):
        return False, f"title length {len(title)} outside [{MIN_TITLE_LENGTH}, {MAX_TITLE_LENGTH}]", {}
    if not (MIN_BODY_LENGTH <= len(body) <= MAX_BODY_LENGTH):
        return False, f"body length {len(body)} outside [{MIN_BODY_LENGTH}, {MAX_BODY_LENGTH}]", {}

    source_text = f"{request.brief} {request.page_type}"
    candidate_text = f"{title} {body}"

    # The sharpest, cheapest signal for "fabricated fact about the
    # company": a concrete number that appears nowhere in the brief.
    # Checked strictly, with zero tolerance -- unlike the looser
    # word-level grounding check below, there is no legitimate reason
    # for a draft to introduce a number the brief never mentioned.
    source_numbers = set(re.findall(r"\d+", source_text))
    candidate_numbers = set(re.findall(r"\d+", candidate_text))
    fabricated_numbers = candidate_numbers - source_numbers
    if fabricated_numbers:
        return False, f"contains numbers not present in the brief: {sorted(fabricated_numbers)}", {}

    # Unsubstantiated superlative/certification-style claims -- the
    # sharpest signal for legal risk that doesn't involve a number at
    # all (see _UNSUBSTANTIATED_CLAIM_PATTERNS above for why this is
    # unconditional, not grounded against the brief the way numbers are).
    candidate_lower = candidate_text.lower()
    for pattern in _UNSUBSTANTIATED_CLAIM_PATTERNS:
        match = re.search(pattern, candidate_lower)
        if match:
            return False, f"contains an unsubstantiated claim: {match.group(0)!r}", {}

    source_words = {_normalize(w) for w in _significant_words(source_text)}
    candidate_words = {_normalize(w) for w in _significant_words(candidate_text)}
    novel_words = candidate_words - source_words
    novel_ratio = (len(novel_words) / len(candidate_words)) if candidate_words else 0.0
    if novel_ratio > MAX_NOVEL_WORD_RATIO:
        return False, f"too many words not grounded in the brief: {sorted(novel_words)[:10]}", {}

    return True, "passed format, length, and grounding checks", {"title": title, "body": body}


def _draft_page_content(llm_client: LLMClient, request: GenerationRequest, issue_id: str) -> FixProposal:
    """
    Drafts a new page's content and validates it, with exactly the same
    bounded-retry shape as agent/graph.py's _fix_missing_meta_description:
    a draft that fails validation gets exactly one retry against the
    same prompt and the same strict validator (never a loosened one). An
    LLM call failure (the backend itself unreachable) returns
    immediately without consuming that retry -- a backend that's down
    right now isn't likely to recover in the time it takes to retry.

    Returns a FixProposal even though nothing here "fixes" anything --
    reused (not reinvented) because a generation draft and a fix draft
    are the same shape: a proposed value, whether it's valid, and why.
    new_value carries json.dumps(content) rather than a single field's
    new value, since a whole new page has more than one field
    (title/body) where a fix pipeline proposal only ever has one --
    the apply node below (which round-trips it with json.loads) is the
    only other place that needs to know that convention.
    """
    examples = generation_examples.get_recent_examples(request.site)
    prompt = _generation_prompt(request, examples)

    is_valid = False
    reason = ""
    content: Dict[str, str] = {}
    for attempt in (1, 2):
        try:
            raw_output = llm_client.generate(prompt)
        except Exception as exc:
            return FixProposal(
                issue_id=issue_id,
                strategy="llm_page_generation",
                field_name="content",
                old_value="",
                new_value="",
                valid=False,
                notes=f"LLM call failed: {exc}",
            )

        is_valid, reason, content = validate_generated_content(raw_output, request)

        if is_valid:
            if attempt == 2:
                log_event(
                    site=request.site, issue_id=issue_id, event_type="generation_retry",
                    detail="attempt=2 passed validation after retry", reason=reason,
                )
            break

        if attempt == 1:
            log_event(
                site=request.site, issue_id=issue_id, event_type="generation_retry",
                detail="attempt=1 failed validation, retrying once", reason=reason,
            )
        else:
            log_event(
                site=request.site, issue_id=issue_id, event_type="generation_retry",
                detail="attempt=2 failed validation, giving up after retry", reason=reason,
            )

    return FixProposal(
        issue_id=issue_id,
        strategy="llm_page_generation",
        field_name="content",
        old_value="",
        new_value=json.dumps(content, sort_keys=True) if is_valid else "",
        valid=is_valid,
        notes=reason,
    )


def build_generation_graph(adapter: AEMAdapter, llm_client: LLMClient, checkpointer):
    """
    Builds the content-generation graph: generate -> apply -> publish.
    Separate StateGraph, separate entry point, separate state type from
    agent/graph.py's build_graph() -- a GenerationRequest never touches
    detect()/classify()/fix(). See this module's docstring for what's
    reused vs. new.

    Every generation request is restricted, unconditionally -- there is
    no classify() step making a tiering decision the way the fix
    pipeline does. Drafting a whole new page is inherently higher-stakes
    than patching one already-live field: it always gets a human's eyes
    before adapter.create_page() is ever called, with no auto-apply
    tier at all (unlike the fix pipeline's safe/review tiers).
    """

    def generate(state: GenerationState) -> GenerationState:
        request = state["request"]
        issue_id = f"GEN-{uuid.uuid4().hex[:8]}"

        log_event(
            site=request.site, issue_id=issue_id, event_type="request_received",
            detail=f"page_type={request.page_type} path={request.path}",
            reason=request.brief,
        )
        print(f"[generate] request received: {request.page_type} at {request.path}")

        proposal = _draft_page_content(llm_client, request, issue_id)

        status = "valid" if proposal.valid else "REJECTED"
        print(f"[generate] {issue_id} -> {proposal.strategy} ({status}): {proposal.notes}")
        log_event(
            site=request.site, issue_id=issue_id,
            event_type="draft_generated" if proposal.valid else "draft_rejected",
            detail=f"strategy={proposal.strategy}",
            reason=proposal.notes,
        )

        synthetic_issue = Issue(
            issue_id=issue_id,
            site=request.site,
            path=request.path,
            issue_type="page_generation",
            detail=request.brief,
            evidence={"page_type": request.page_type},
        )
        state["site"] = request.site
        state["classified"] = [{"issue": synthetic_issue, "fix": proposal}]
        return state

    def apply_generated_page(state: GenerationState) -> GenerationState:
        """
        Writes an approved draft to Author as a brand-new page. Always
        restricted -- unlike agent/graph.py's apply(), there is no tier
        to check; every entry here pauses for interrupt() if it has a
        valid draft, full stop.

        Same two-pass split as apply()/publish() (agent/graph.py), for
        the same reason documented there: LangGraph replays this whole
        node from the top on every resume, so any write or audit log
        entry placed before or between interrupt() calls in a loop would
        replay too, once per later resume in the same run. Today's
        "loop" only ever has 0 or 1 entries (one GenerationRequest, one
        page), so the hazard can't actually manifest yet -- but the
        structure is kept identical to apply()/publish() rather than
        collapsed to a single pass, both for consistency and so this
        keeps working correctly unmodified if multiple requests are ever
        processed in one run.

        On approval, appends {brief, generated_content} to the approved-
        examples store (agent/generation_examples.py) -- deliberately
        here, at the apply gate, not at publish. Apply is the point
        where a human is actually reviewing the drafted CONTENT itself
        before anything is written; publish is a separate, always-
        required gate about production timing ("is now the right
        moment"), not content quality -- the same distinction
        publish()'s own docstring draws ("publish requires human sign-
        off regardless of tier"). Appending here also means a page that
        gets applied but never published (or published much later) still
        teaches future drafts what "approved" looks like right away,
        rather than only if and when it happens to go live.
        """
        decisions = {}  # issue_id -> bool, collected before any write happens

        for entry in state["classified"]:
            issue = entry["issue"]
            proposal = entry["fix"]
            if proposal.valid:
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
                            f"Approve creating new page {issue.path} "
                            f"({issue.evidence.get('page_type', '')}) with this "
                            f"drafted content? (y/n): "
                        ),
                    }
                )
                decisions[issue.issue_id] = is_approved(decision)

        for entry in state["classified"]:
            issue = entry["issue"]
            proposal = entry["fix"]

            if not proposal.valid:
                entry["apply_status"] = "needs_human_fix"
                print(f"[generate/apply] {issue.issue_id} -> needs_human_fix")
                log_event(
                    issue.site, issue.issue_id, "needs_human_fix",
                    "no valid draft to apply", reason=proposal.notes,
                )
                continue

            if not decisions[issue.issue_id]:
                entry["apply_status"] = "declined_by_human"
                print(f"[generate/apply] {issue.issue_id} -> declined_by_human")
                continue

            content = json.loads(proposal.new_value)
            try:
                success = adapter.create_page(issue.site, issue.path, content)
            except AEMAdapterError as exc:
                entry["apply_status"] = "needs_human_fix"
                print(f"[generate/apply] {issue.issue_id} -> needs_human_fix (adapter error)")
                log_event(
                    issue.site, issue.issue_id, "needs_human_fix",
                    "adapter.create_page raised", reason=f"adapter error: {exc}",
                )
                continue

            if not success:
                entry["apply_status"] = "write_failed"
                print(f"[generate/apply] {issue.issue_id} -> write_failed")
                log_event(
                    issue.site, issue.issue_id, "write_failed",
                    "adapter.create_page failed",
                    reason="adapter reported the write did not succeed",
                )
                continue

            entry["apply_status"] = "applied"
            generation_examples.add_example(issue.site, state["request"].brief, content)
            print(f"[generate/apply] {issue.issue_id} -> applied (page created)")
            log_event(
                issue.site, issue.issue_id, "page_created",
                f"created {issue.path} with drafted content",
                reason="applied after human approval",
            )

        return state

    graph = StateGraph(GenerationState)
    graph.add_node("generate", generate)
    graph.add_node("apply", apply_generated_page)
    # The literal same publish() function agent/graph.py's fix pipeline
    # uses -- see this module's docstring and publish()'s own for why
    # that's safe to share unmodified.
    graph.add_node("publish", functools.partial(publish, adapter=adapter))
    graph.set_entry_point("generate")
    graph.add_edge("generate", "apply")
    graph.add_edge("apply", "publish")
    graph.add_edge("publish", END)
    return graph.compile(checkpointer=checkpointer)

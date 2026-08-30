"""
Covers the content-generation pipeline (agent/generation.py): the
approved-examples round-trip (a human-approved draft is fetched as
few-shot context for the next request on the same site), and that a
draft which never passes validation -- even after the one bounded
retry -- is never treated as approved: no page gets created, and
nothing gets added to the approved-examples store.
"""
import json

from agent import generation_examples
from agent.generation import GenerationRequest
from agent.audit import read_events
from llm_client.base import LLMClient

VALID_OUTPUT = (
    "TITLE: Flexible Pricing for Growing Teams\n"
    "BODY: We offer flexible monthly pricing plans for growing teams, with "
    "transparent billing and no long-term contracts."
)

# Fails validate_generated_content() outright: no TITLE:/BODY: markers at
# all, just commentary -- an unambiguous "bad draft", not a borderline
# case, so this isolates the retry/rejection behavior from any question
# of where exactly the length/grounding thresholds sit.
INVALID_OUTPUT = "Sure, here's a page about pricing for your site!"


class FixedGenerationLLMClient(LLMClient):
    """Always returns the same valid TITLE:/BODY: draft."""

    def __init__(self, output: str = VALID_OUTPUT):
        self.output = output
        self.calls = 0
        self.prompts = []

    def generate(self, prompt, *, system=None):
        self.calls += 1
        self.prompts.append(prompt)
        return self.output


class AlwaysInvalidGenerationLLMClient(LLMClient):
    """Never produces a draft that passes validate_generated_content()."""

    def __init__(self):
        self.calls = 0

    def generate(self, prompt, *, system=None):
        self.calls += 1
        return INVALID_OUTPUT


def test_approved_example_is_fetched_as_few_shot_context_for_the_next_request(
    recording_adapter, build_generation_app, run_generation_to_completion
):
    site = "client-main-site"

    # Request 1: drafted, approved at apply. publish is DENIED on
    # purpose -- proves the example is captured at the apply gate, not
    # the publish gate (see agent/generation.py's apply_generated_page
    # docstring for why that's the deliberate choice).
    request_1 = GenerationRequest(
        site=site,
        path="/content/client-main-site/en/pricing-2026",
        page_type="pricing",
        brief="A new pricing page describing flexible monthly plans with no long-term contracts.",
    )
    llm_1 = FixedGenerationLLMClient()
    app_1 = build_generation_app(recording_adapter, llm_1)
    result_1 = run_generation_to_completion(
        app_1, request_1, apply_answer="y", publish_answer="n",
    )

    entry_1 = result_1["classified"][0]
    assert entry_1["apply_status"] == "applied"
    assert entry_1["publish_status"] == "publish_declined_by_human"
    assert recording_adapter.create_page_calls == [
        (site, request_1.path, {"title": "Flexible Pricing for Growing Teams", "body": VALID_OUTPUT.split("BODY: ", 1)[1]})
    ]

    # The approved-examples store now has exactly this one example for
    # the site -- round trip step 1.
    examples = generation_examples.get_recent_examples(site)
    assert len(examples) == 1
    assert examples[0]["brief"] == request_1.brief
    assert examples[0]["generated_content"]["title"] == "Flexible Pricing for Growing Teams"

    # Request 2: a different brief/page, same site. Its prompt must
    # include request 1's approved example as few-shot context -- round
    # trip step 2, proving get_recent_examples() output actually reaches
    # the LLM call, not just that the store holds the right data.
    request_2 = GenerationRequest(
        site=site,
        path="/content/client-main-site/en/about-2026",
        page_type="about",
        brief="An about-us page for the same company, describing our team and our mission.",
    )
    llm_2 = FixedGenerationLLMClient(
        output="TITLE: About Our Team And Mission\nBODY: This about-us page for the company "
        "describes our team and our mission."
    )
    app_2 = build_generation_app(recording_adapter, llm_2)
    run_generation_to_completion(app_2, request_2, apply_answer="n", publish_answer="n")

    assert llm_2.calls == 1
    prompt_2 = llm_2.prompts[0]
    assert "approved examples" in prompt_2
    assert request_1.brief in prompt_2
    assert "Flexible Pricing for Growing Teams" in prompt_2

    # Request 2 was declined at apply -- it must NOT have added a second
    # example. The store still holds only request 1's.
    examples_after = generation_examples.get_recent_examples(site)
    assert len(examples_after) == 1
    assert examples_after[0]["brief"] == request_1.brief


def test_rejected_draft_after_retry_never_treated_as_approved(
    recording_adapter, build_generation_app, run_generation_to_completion
):
    site = "client-main-site"
    request = GenerationRequest(
        site=site,
        path="/content/client-main-site/en/new-page",
        page_type="landing",
        brief="A landing page for a new product launch.",
    )
    llm = AlwaysInvalidGenerationLLMClient()
    app = build_generation_app(recording_adapter, llm)

    # No interrupt ever fires for an invalid draft (apply_generated_page
    # only calls interrupt() for a valid proposal) -- the answers here
    # are irrelevant to the outcome, which is exactly what this test is
    # confirming: a bad draft can't be "approved" because there's never
    # even an approval step offered for it.
    result = run_generation_to_completion(app, request, apply_answer="y", publish_answer="y")

    entry = result["classified"][0]
    assert entry["fix"].valid is False
    assert entry["apply_status"] == "needs_human_fix"
    assert "publish_status" not in entry

    # Exactly one retry -- bounded, not unbounded: 2 calls total.
    assert llm.calls == 2

    # Nothing was ever written, and nothing was ever approved.
    assert recording_adapter.create_page_calls == []
    assert generation_examples.get_recent_examples(site) == []

    # The audit trail shows the retry and the rejection, but no
    # page_created, no pending_approval, no human_approved -- there was
    # genuinely no approval step to record.
    events = [e.event_type for e in read_events(site=site, issue_id=entry["issue"].issue_id)]
    assert events == [
        "request_received", "generation_retry", "generation_retry",
        "draft_rejected", "needs_human_fix",
    ]
    assert "page_created" not in events
    assert "pending_approval" not in events
    assert "human_approved" not in events

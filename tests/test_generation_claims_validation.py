"""
Covers the unsubstantiated-claims check in validate_generated_content()
(agent/generation.py): the numeric-fabrication check catches invented
statistics but has nothing to say about superlative/certification-style
marketing claims with no number involved ("industry-leading",
"guaranteed", "trusted by top brands", etc.) -- exactly the category of
legal risk in generated marketing copy. This must reject a draft
containing one of those phrases the same way the numeric check does,
without false-positiving on a draft that's simply confident but makes
no unverifiable claim.
"""
from agent.generation import GenerationRequest, validate_generated_content
from agent.audit import read_events
from llm_client.base import LLMClient

BRIEF = (
    "A careers page about hiring across engineering and design roles, "
    "with competitive benefits and a collaborative team culture."
)

REQUEST = GenerationRequest(
    site="client-main-site",
    path="/content/client-main-site/en/careers",
    page_type="careers",
    brief=BRIEF,
)

# Confident, well-written, entirely grounded in the brief -- no
# superlative/certification phrase, no invented number. Must NOT be
# rejected by the claims check (or any other check).
CONFIDENT_NO_CLAIM_OUTPUT = (
    "TITLE: Careers at Our Company\n"
    "BODY: We are hiring across engineering and design roles, offering "
    "competitive benefits and a collaborative team culture."
)

# Same brief, same shape, but with an unsubstantiated superlative claim
# and no numbers -- must be rejected specifically for the claim, not
# for length/format/numeric-fabrication reasons.
UNSUBSTANTIATED_CLAIM_OUTPUT = (
    "TITLE: Careers at Our Company\n"
    "BODY: We are the industry-leading employer for engineering and "
    "design talent, with competitive benefits and a collaborative team."
)


class FixedOutputLLMClient(LLMClient):
    def __init__(self, output: str):
        self.output = output
        self.calls = 0

    def generate(self, prompt, *, system=None):
        self.calls += 1
        return self.output


def test_validator_rejects_unsubstantiated_claim_with_no_number_involved():
    is_valid, reason, content = validate_generated_content(UNSUBSTANTIATED_CLAIM_OUTPUT, REQUEST)

    assert is_valid is False
    assert "unsubstantiated claim" in reason
    assert "industry-leading" in reason
    assert content == {}


def test_validator_does_not_false_positive_on_confident_claim_free_draft():
    is_valid, reason, content = validate_generated_content(CONFIDENT_NO_CLAIM_OUTPUT, REQUEST)

    assert is_valid is True
    assert content == {
        "title": "Careers at Our Company",
        "body": "We are hiring across engineering and design roles, offering "
        "competitive benefits and a collaborative team culture.",
    }


def test_claim_is_rejected_even_when_it_would_otherwise_pass_grounding():
    # Confirms the claims check fires independently of the novel-word
    # grounding check -- "industry-leading" alone isn't enough novel
    # vocabulary to fail MAX_NOVEL_WORD_RATIO on its own, so if this
    # passed it would mean the claims check silently isn't running, not
    # that the draft is genuinely fine.
    is_valid, reason, _ = validate_generated_content(UNSUBSTANTIATED_CLAIM_OUTPUT, REQUEST)
    assert is_valid is False
    assert "not grounded in the brief" not in reason  # rejected for the RIGHT reason


def test_end_to_end_unsubstantiated_claim_is_rejected_after_bounded_retry(
    recording_adapter, build_generation_app, run_generation_to_completion
):
    llm = FixedOutputLLMClient(UNSUBSTANTIATED_CLAIM_OUTPUT)
    app = build_generation_app(recording_adapter, llm)

    result = run_generation_to_completion(app, REQUEST, apply_answer="y", publish_answer="y")

    entry = result["classified"][0]
    assert entry["fix"].valid is False
    assert "unsubstantiated claim" in entry["fix"].notes
    assert entry["apply_status"] == "needs_human_fix"

    # Same bounded-retry contract as every other rejection path: exactly
    # one retry, never more.
    assert llm.calls == 2
    assert recording_adapter.create_page_calls == []

    events = [e.event_type for e in read_events(site=REQUEST.site, issue_id=entry["issue"].issue_id)]
    assert events == [
        "request_received", "generation_retry", "generation_retry",
        "draft_rejected", "needs_human_fix",
    ]

"""
Covers a specific readability bug: a content-generation draft's
FixProposal.new_value is stored as json.dumps(content) (see
agent/generation.py's _draft_page_content docstring) -- fine for
round-tripping through the checkpointer, but main.py's
_terminal_get_answer used to print it verbatim, so a human reviewing an
apply_approval prompt for a generated page saw a raw, escaped JSON
string instead of the actual title/body laid out. format_draft_for_review()
(agent/generation.py) fixes the DISPLAY only -- the stored representation
must stay exactly as json.dumps(content) everywhere else.

Covers the same bug at the SEPARATE publish_approval prompt too -- that
payload's "fixes" list is built generically by the reused publish() node
(agent/graph.py), so each entry now carries its own issue_type
(agent/graph.py's publish() fixes construction) letting
_terminal_get_answer apply the same page_generation-only formatting
there as well, without publish() itself knowing anything about
generation.
"""
import sqlite3
import uuid

from langgraph.types import Command

from aem_adapter.mock import MockAEMAdapter
from agent.checkpoint import make_checkpointer
from agent.generation import GenerationRequest, build_generation_graph, format_draft_for_review
from llm_client.base import LLMClient

import main as main_module


class FixedGenerationLLMClient(LLMClient):
    def generate(self, prompt, *, system=None):
        return (
            "TITLE: New Careers Page\n"
            "BODY: We are hiring across engineering and design roles with "
            "competitive benefits."
        )


def _generation_apply_payload():
    """Drives a real generation graph to its apply_approval interrupt
    and returns the actual payload -- not a hand-built stand-in, so this
    test exercises the exact shape production code produces."""
    adapter = MockAEMAdapter()
    llm = FixedGenerationLLMClient()
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    app = build_generation_graph(adapter, llm, make_checkpointer(conn))
    request = GenerationRequest(
        site="client-main-site",
        path="/content/client-main-site/en/careers",
        page_type="careers",
        brief="A careers page about hiring across engineering and design roles with competitive benefits.",
    )
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    result = app.invoke(
        {"site": request.site, "request": request, "classified": []}, config=config
    )
    return result["__interrupt__"][0].value


def _generation_publish_payload():
    """Drives a real generation graph past its apply_approval interrupt
    (auto-approved with "y") to its publish_approval interrupt, and
    returns that actual payload -- not a hand-built stand-in."""
    adapter = MockAEMAdapter()
    llm = FixedGenerationLLMClient()
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    app = build_generation_graph(adapter, llm, make_checkpointer(conn))
    request = GenerationRequest(
        site="client-main-site",
        path="/content/client-main-site/en/careers",
        page_type="careers",
        brief="A careers page about hiring across engineering and design roles with competitive benefits.",
    )
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    app.invoke(
        {"site": request.site, "request": request, "classified": []}, config=config
    )
    result = app.invoke(Command(resume="y"), config=config)
    return result["__interrupt__"][0].value


def test_format_draft_for_review_lays_out_title_and_body_readably():
    payload = _generation_apply_payload()

    # The stored value really is raw, escaped JSON -- confirms this test
    # is exercising the actual bug, not a hypothetical.
    assert payload["new_value"].startswith("{")
    assert '\\"' not in payload["new_value"]  # sanity: it's a plain str, not double-escaped
    assert "TITLE" not in payload["new_value"]

    formatted = format_draft_for_review(payload["new_value"])

    assert "TITLE: New Careers Page" in formatted
    assert "BODY: We are hiring across engineering and design roles" in formatted
    # Title reads first, the way a human expects a page to be reviewed --
    # not alphabetical (which would put BODY first).
    assert formatted.index("TITLE:") < formatted.index("BODY:")
    # No raw JSON punctuation left for a reviewer to parse.
    assert "{" not in formatted
    assert '"title"' not in formatted


def test_format_draft_for_review_falls_back_unchanged_for_non_json_input():
    # A normal fix-pipeline new_value (e.g. a broken-link replacement
    # URL) is a plain string, not JSON -- must pass through untouched,
    # not get mangled or raise.
    assert format_draft_for_review("/en/pricing") == "/en/pricing"


def test_terminal_get_answer_prints_readable_content_for_a_generation_draft(
    monkeypatch, capsys
):
    payload = _generation_apply_payload()
    monkeypatch.setattr("builtins.input", lambda prompt="": "n")

    main_module._terminal_get_answer(payload)
    output = capsys.readouterr().out

    # A human reading the terminal sees the actual title/body, laid out
    # -- not an escaped JSON blob.
    assert "TITLE: New Careers Page" in output
    assert "BODY: We are hiring across engineering and design roles" in output
    assert '{"body"' not in output
    assert "\\\"" not in output

    # The underlying stored representation is untouched -- this is a
    # display-only fix. Confirmed independently by the two tests above,
    # and re-checked here against the exact payload this test used.
    assert payload["new_value"] == (
        '{"body": "We are hiring across engineering and design roles with '
        'competitive benefits.", "title": "New Careers Page"}'
    )


def test_terminal_get_answer_prints_readable_content_at_publish_gate_for_a_generation_draft(
    monkeypatch, capsys
):
    """The publish_approval prompt is a SEPARATE interrupt payload shape
    (a "fixes" list, not a top-level new_value) -- this confirms the same
    readable-draft fix reaches it too, not just the apply gate."""
    payload = _generation_publish_payload()
    monkeypatch.setattr("builtins.input", lambda prompt="": "n")

    main_module._terminal_get_answer(payload)
    output = capsys.readouterr().out

    # A human reading the PUBLISH prompt sees the actual title/body too
    # -- not the raw json.dumps(content) string this used to show.
    assert "TITLE: New Careers Page" in output
    assert "BODY: We are hiring across engineering and design roles" in output
    assert '{"body"' not in output
    assert "\\\"" not in output

    # The underlying stored representation inside the fixes list is
    # untouched -- still a display-only fix, same as the apply gate.
    assert payload["fixes"][0]["new_value"] == (
        '{"body": "We are hiring across engineering and design roles with '
        'competitive benefits.", "title": "New Careers Page"}'
    )

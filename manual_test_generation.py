"""
manual_test_generation.py -- exercises ONE GenerationRequest against a
real terminal approval prompt, for manual testing (see
MANUAL_TESTING.md, scenario 5). Not production code, and not part of
any automated test -- main.py has no CLI entry point for content
generation yet (see agent/generation.py's own docstring), so this
exists purely to let a human reach the real apply_approval prompt
through main.py's actual terminal-answer function
(main._terminal_get_answer) -- the exact code path that renders a
generation draft for review -- so what you see here is genuinely
representative of what main.py would show, not a simulation of it.

Run with:

    python manual_test_generation.py

Uses the real audit_log.jsonl and generation_examples.json (not
isolated temp files), so this composes with the rest of
MANUAL_TESTING.md -- e.g. print_timeline() afterward shows this run's
events too. Uses an in-memory checkpoint DB (this is a single,
uninterrupted process, so there's nothing to resume across a restart).

Auto-detects a real local Ollama server the same way demo.py does; if
one isn't reachable, falls back to a canned stub draft with a clear
on-screen note, so this scenario is reachable either way.
"""
import sqlite3
import uuid
import os

import requests

from aem_adapter.mock import MockAEMAdapter
from llm_client.base import LLMClient
from llm_client.ollama import OllamaLLMClient
from agent.checkpoint import make_checkpointer
from agent.generation import GenerationRequest, build_generation_graph
from agent.runner import drive_to_completion

import main as main_module

OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "gemma4:e4b")
OLLAMA_TIMEOUT = float(os.environ.get("OLLAMA_TIMEOUT", "180"))

STUB_OUTPUT = (
    "TITLE: Careers at Our Company\n"
    "BODY: We are hiring across engineering and design roles, offering "
    "competitive benefits and a collaborative team culture."
)


class StubLLMClient(LLMClient):
    def generate(self, prompt, *, system=None):
        return STUB_OUTPUT


def _ollama_reachable(base_url: str, timeout: float = 2.0) -> bool:
    try:
        return requests.get(f"{base_url}/api/tags", timeout=timeout).ok
    except requests.RequestException:
        return False


def _build_llm_client() -> LLMClient:
    if _ollama_reachable(OLLAMA_BASE_URL):
        print(f"[manual_test_generation] Ollama reachable at {OLLAMA_BASE_URL} -- using {OLLAMA_MODEL}.")
        return OllamaLLMClient(base_url=OLLAMA_BASE_URL, model=OLLAMA_MODEL, timeout=OLLAMA_TIMEOUT)
    print(
        f"[manual_test_generation] Ollama NOT reachable at {OLLAMA_BASE_URL} -- "
        "using a canned stub draft instead (not a real model call)."
    )
    return StubLLMClient()


def main():
    adapter = MockAEMAdapter()
    llm_client = _build_llm_client()

    conn = sqlite3.connect(":memory:", check_same_thread=False)
    app = build_generation_graph(adapter, llm_client, make_checkpointer(conn))

    request = GenerationRequest(
        site="client-main-site",
        path="/content/client-main-site/en/careers",
        page_type="careers",
        brief=(
            "A careers page for the company, describing open roles in "
            "engineering and design, with competitive benefits and a "
            "collaborative team culture."
        ),
    )

    print(f"\nSubmitting GenerationRequest: {request.page_type} page at {request.path}\n")
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    result = app.invoke(
        {"site": request.site, "request": request, "classified": []}, config=config
    )
    final_state = drive_to_completion(app, result, config, main_module._terminal_get_answer)

    entry = final_state["classified"][0]
    print("\n--- Result ---")
    print(f"apply_status:   {entry.get('apply_status')}")
    print(f"publish_status: {entry.get('publish_status')}")


if __name__ == "__main__":
    main()

from abc import ABC, abstractmethod
from typing import Optional


class LLMClient(ABC):
    """
    The contract for whatever LLM backend is currently running — today a
    local Ollama server, later a cloud-hosted Ollama instance, possibly a
    different backend after that.

    Nothing outside this module is allowed to know how a specific backend
    is actually called (HTTP payload shape, auth headers, model-specific
    options, etc.). Everything goes through generate(). Same reasoning as
    AEMAdapter: quarantine the thing that's expected to change behind one
    narrow interface, so swapping the backend later is a config change in
    one place, not an edit scattered across every caller.
    """

    @abstractmethod
    def generate(self, prompt: str, *, system: Optional[str] = None) -> str:
        """
        Return the model's raw text completion for a prompt.

        This makes no promises about format compliance — callers (and
        especially callers using a small local model) are responsible for
        validating whatever comes back before trusting it.
        """
        ...

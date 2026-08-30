from typing import Optional

import requests

from .base import LLMClient


class OllamaLLMClient(LLMClient):
    """
    Talks to an Ollama-compatible /api/generate endpoint. The same class
    works for a local `ollama serve` today and a cloud-hosted Ollama
    instance later — only base_url changes, and that's a constructor
    argument (wired from an env var in main.py), never hardcoded here.
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        timeout: float = 180.0,
        temperature: float = 0.2,
    ):
        # 180s, not the more typical single-digit-seconds default for an
        # HTTP client: measured against a real local 8B model on modest
        # hardware, a single generate() call took 60-100+ seconds even
        # warm (model already loaded), and the original 60s default
        # genuinely timed out on the first real run while building this.
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        # Low temperature on purpose: this client is used for grounded
        # generation (e.g. meta descriptions) where sticking close to the
        # source content matters more than variety.
        self.temperature = temperature

    def generate(self, prompt: str, *, system: Optional[str] = None) -> str:
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": self.temperature},
        }
        if system:
            payload["system"] = system

        response = requests.post(
            f"{self.base_url}/api/generate", json=payload, timeout=self.timeout
        )
        response.raise_for_status()
        return response.json().get("response", "")

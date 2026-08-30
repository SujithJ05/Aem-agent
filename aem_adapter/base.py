from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Dict, Any


@dataclass
class Issue:
    """A single detected problem on a page, normalized into one shape
    regardless of which AEM tool originally flagged it (Link Checker,
    SEO panel, workflow inbox, etc.)."""
    issue_id: str
    site: str
    path: str
    issue_type: str  # e.g. "broken_link", "missing_meta_description"
    detail: str
    evidence: Dict[str, Any] = field(default_factory=dict)


class AEMAdapterError(Exception):
    """
    Base class for every error an AEMAdapter implementation can raise.
    Callers in the agent (detect/fix/apply/publish) catch this, not a
    bare Exception, so an adapter failure is isolated to the one
    issue/page it happened on -- exactly like an LLM call failure is
    already isolated -- while a genuine programming bug elsewhere still
    surfaces as an uncaught exception instead of being silently
    swallowed by too broad a catch.
    """


class TransientAEMError(AEMAdapterError):
    """
    A failure that's about this one attempt, not about the request
    itself -- a network blip, a timeout, AEM being briefly unavailable.
    Nothing retries automatically today, but the distinction is drawn
    here (rather than folding everything into one error type) so a
    future retry-with-backoff policy has something specific to key off
    without needing every adapter and call site to change shape again.
    """


class PermanentAEMError(AEMAdapterError):
    """
    A failure where retrying the exact same request won't help -- bad
    credentials, a path that doesn't exist, a field AEM rejects as
    invalid. Kept distinct from TransientAEMError for the same forward-
    looking reason: once retry logic exists, it should never waste a
    retry budget on a request that's permanently doomed.
    """


class AEMAdapter(ABC):
    """
    The contract every AEM integration must satisfy — whether it's a mock
    for local development, or a real adapter talking to a live AEMaaCS
    instance later.

    Nothing else in the agent is allowed to know AEM-specific details
    (Sling paths, JCR nodes, GraphQL queries, etc.). Everything goes
    through these methods. This is what lets us build and test the
    whole agent today, and swap in a RealAEMAdapter later without
    touching any other file.
    """

    @abstractmethod
    def get_issues(self, site: str) -> List[Issue]:
        """Return currently known issues for a given site."""
        ...

    @abstractmethod
    def get_page_content(self, site: str, path: str) -> Dict[str, Any]:
        """Return the current content/component data for a page."""
        ...

    @abstractmethod
    def get_valid_pages(self, site: str) -> List[Dict[str, Any]]:
        """Return known-good, currently published pages for a site, as
        [{"path": ..., "url": ..., "title": ...}, ...]. Used as candidates
        when resolving a broken link deterministically — the agent should
        never guess a replacement URL out of thin air."""
        ...

    @abstractmethod
    def update_field(self, site: str, path: str, field_name: str, value: str) -> bool:
        """Write a corrected value to a specific field on Author. Returns success."""
        ...

    @abstractmethod
    def trigger_replication(self, site: str, path: str) -> bool:
        """Push a page from Author to Publish (production)."""
        ...

    @abstractmethod
    def create_page(self, site: str, path: str, content: Dict[str, Any]) -> bool:
        """
        Create an entirely new page on Author at `path` with the given
        structured content (e.g. {"title": ..., "body": ...}). Returns
        success. Used only by the content-generation pipeline
        (agent/generation.py), never by the fix pipeline (agent/graph.py)
        -- fixing an issue only ever patches one field on a page that
        already exists (update_field), it never creates one.
        """
        ...

import re
from typing import Any, Dict, List, Optional

# Words that carry no identifying signal for matching purposes. "en" and
# "old" show up in almost every broken URL in this dataset and would
# otherwise swamp the real signal (e.g. "pricing").
_STOPWORDS = {"en", "old", "com", "www", "https", "http", "content", "our"}


def _tokenize(text: str) -> List[str]:
    words = re.split(r"[/_\-.:]+", text.lower())
    return [w for w in words if w and w not in _STOPWORDS]


def resolve_broken_link(broken_url: str, valid_pages: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """
    Deterministically match a broken URL against known-good pages by
    token overlap — e.g. "/en/old-pricing" -> {"pricing"} matches a page
    whose path contains "pricing". No LLM involved: this is exactly the
    kind of thing that should be computed, not guessed.

    Returns the single best-matching page, or None if there's no overlap
    at all, or if two-or-more pages tie for the top score. Either way we'd
    rather propose nothing than propose a wrong link with false
    confidence — a plain substring/fuzzy match would be more "helpful"
    but also more likely to silently pick the wrong page.
    """
    broken_tokens = set(_tokenize(broken_url))
    if not broken_tokens:
        return None

    scored = []
    for page in valid_pages:
        page_tokens = set(_tokenize(page.get("path", ""))) | set(_tokenize(page.get("title", "")))
        overlap = len(broken_tokens & page_tokens)
        if overlap > 0:
            scored.append((overlap, page))

    if not scored:
        return None

    top_score = max(score for score, _ in scored)
    tied = [page for score, page in scored if score == top_score]
    if len(tied) != 1:
        return None

    return tied[0]

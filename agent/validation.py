import re
from typing import Any, Dict, Tuple

MAX_LENGTH = 160
MIN_LENGTH = 20
MAX_NOVEL_WORD_RATIO = 0.35

_STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "of", "to", "in", "on", "for",
    "with", "is", "are", "was", "were", "be", "been", "at", "by", "from",
    "as", "it", "its", "this", "that", "these", "those", "we", "our",
    "you", "your", "here",
}

# Small local models frequently answer with a label or lead-in even when
# told not to. These patterns catch that so we reject rather than ship a
# description that starts with "Here's a meta description:".
_PREAMBLE_PATTERNS = [
    r"^here'?s\b",
    r"^here is\b",
    r"^meta description\s*:",
    r"^description\s*:",
    r"^sure[,!]",
    r"^certainly[,!]",
]


def _significant_words(text: str):
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {w for w in words if w not in _STOPWORDS and len(w) > 2}


def _normalize(word: str) -> str:
    # Naive singular/plural folding (founder/founders) so the grounding
    # check isn't tripped up by simple pluralization — not real stemming,
    # just enough to avoid the most common false positive.
    if len(word) > 4 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def validate_meta_description(raw_output: str, page_content: Dict[str, Any]) -> Tuple[bool, str, str]:
    """
    Strict, deterministic validation of an LLM-drafted meta description.

    A small local model won't reliably follow "respond with only the
    description" on the first try, so this checks structure as well as
    content: a well-formatted but fabricated description should fail just
    as loudly as a rambling one.

    Returns (is_valid, reason, cleaned_value). cleaned_value is only
    meaningful when is_valid is True.
    """
    candidate = raw_output.strip()

    if not candidate:
        return False, "empty output", candidate

    if "\n" in candidate:
        return False, "output has multiple lines (model likely added commentary)", candidate

    for pattern in _PREAMBLE_PATTERNS:
        if re.match(pattern, candidate, re.IGNORECASE):
            return False, "output has a preamble/label instead of a clean description", candidate

    # Wrapping quotes are harmless formatting, not a content problem —
    # strip them rather than rejecting.
    if len(candidate) >= 2 and candidate[0] == candidate[-1] and candidate[0] in "\"'":
        candidate = candidate[1:-1].strip()

    if len(candidate) > MAX_LENGTH:
        return False, f"too long ({len(candidate)} chars, limit {MAX_LENGTH})", candidate
    if len(candidate) < MIN_LENGTH:
        return False, f"too short ({len(candidate)} chars, minimum {MIN_LENGTH})", candidate

    source_text = f"{page_content.get('title', '')} {page_content.get('body', '')}"
    source_words = {_normalize(w) for w in _significant_words(source_text)}
    candidate_words = {_normalize(w) for w in _significant_words(candidate)}

    novel_words = candidate_words - source_words
    novel_ratio = (len(novel_words) / len(candidate_words)) if candidate_words else 0.0
    if novel_ratio > MAX_NOVEL_WORD_RATIO:
        return False, f"too many words not grounded in page content: {sorted(novel_words)}", candidate

    source_numbers = set(re.findall(r"\d+", source_text))
    candidate_numbers = set(re.findall(r"\d+", candidate))
    fabricated_numbers = candidate_numbers - source_numbers
    if fabricated_numbers:
        return False, f"contains numbers not present in page content: {sorted(fabricated_numbers)}", candidate

    return True, "passed length, format, and grounding checks", candidate

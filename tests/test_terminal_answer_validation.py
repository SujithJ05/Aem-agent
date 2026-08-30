"""
Covers main.py's terminal input loop: an approval prompt must re-prompt
on anything that isn't a recognized y/yes/n/no, never silently treat a
typo or an empty Enter press as a deliberate decision.
"""
from unittest.mock import patch

import main


def test_reprompts_on_empty_and_invalid_input_before_accepting_valid_answer():
    payload = {"kind": "apply_approval", "issue_id": "ISSUE-001", "prompt": "Approve? (y/n): "}

    with patch("builtins.input", side_effect=["", "maybe", "yep", "y"]) as mock_input:
        answer = main._terminal_get_answer(payload)

    assert answer == "y"
    assert mock_input.call_count == 4  # 3 rejected, 1 accepted -- never short-circuited


def test_accepts_various_recognized_forms_on_the_first_try():
    payload = {"prompt": "Approve? (y/n): "}

    for raw, expected in [("y", True), ("Y", True), ("yes", True), (" YES ", True),
                           ("n", False), ("N", False), ("no", False), (" No ", False)]:
        with patch("builtins.input", return_value=raw) as mock_input:
            answer = main._terminal_get_answer(payload)
        assert mock_input.call_count == 1, f"{raw!r} should not have triggered a re-prompt"
        from agent.approval import is_approved
        assert is_approved(answer) is expected, raw


def test_never_returns_without_a_recognized_answer():
    """A run of pure garbage should keep re-prompting indefinitely rather
    than ever falling through to some default -- proven by making the
    garbage list long and confirming input() was called for every one of
    them plus the final valid answer, not fewer."""
    garbage = ["", "   ", "sure", "nope!", "1", "true", "approve"]
    payload = {"prompt": "Approve? (y/n): "}

    with patch("builtins.input", side_effect=[*garbage, "n"]) as mock_input:
        answer = main._terminal_get_answer(payload)

    assert answer == "n"
    assert mock_input.call_count == len(garbage) + 1

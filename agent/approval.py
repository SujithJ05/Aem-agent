_VALID_ANSWERS = {"y", "yes", "n", "no"}


def is_recognized_answer(answer) -> bool:
    """
    Whether a raw answer is one of the forms is_approved() actually
    understands. Used by an interactive input loop to decide whether to
    accept an answer or re-prompt -- is_approved() itself has no concept
    of "invalid," it just treats anything that isn't y/yes as a denial,
    which is the right behavior for a human-in-the-loop approval flow
    ("unsure" should never mean "yes") but the wrong behavior for
    silently accepting a typo or an empty Enter press as a deliberate
    "no" without telling the human their input didn't register.
    """
    return str(answer).strip().lower() in _VALID_ANSWERS


def is_approved(answer) -> bool:
    """
    The single place that interprets a raw human answer as approve/deny.
    Used both by the apply/publish nodes (to decide whether to write /
    publish) and by the driving loop in main.py (to log the decision) --
    keeping the interpretation in one place means the audit log and the
    actual action can never disagree about what a given answer meant.
    """
    return str(answer).strip().lower() in ("y", "yes")

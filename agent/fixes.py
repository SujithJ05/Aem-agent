from dataclasses import dataclass


@dataclass
class FixProposal:
    """
    A proposed correction attached to a classified issue. This is only a
    suggestion plus the evidence behind it — nothing writes it to AEM.
    That happens later, once an approval gate exists to review it first.
    """

    issue_id: str
    strategy: str        # "deterministic_link_lookup" | "llm_meta_description"
    field_name: str      # which field this would eventually be written to
    old_value: str
    new_value: str        # empty when valid=False — there's nothing to apply
    valid: bool           # did the proposal pass validation?
    notes: str            # human-readable reason, for review

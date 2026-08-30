from typing import TypedDict, List, Dict, Any, NotRequired
from aem_adapter.base import Issue


class AgentState(TypedDict):
    site: str
    issues: List[Issue]
    # {"issue": Issue, "tier": str, "fix": FixProposal | None,
    #  "apply_status": str, "applied_notice": bool,     (set by "apply")
    #  "publish_status": str}                           (set by "publish", only
    #                                                     present when apply_status == "applied")
    classified: List[Dict[str, Any]]
    # Set by "detect" (not present in the initial_state literal that
    # kicks off a run -- NotRequired, not just Optional, for that
    # reason). True only when adapter.get_issues() itself raised
    # AEMAdapterError -- an empty `issues`/`classified` list alone must
    # never be read as "site is clean," since that's indistinguishable
    # from "detection broke and the real issue count is unknown." Any
    # caller printing or summarizing a run's results must check this
    # explicitly rather than inferring it from an empty list. detect_error
    # carries the adapter's error message when this is True.
    detect_failed: NotRequired[bool]
    detect_error: NotRequired[str]

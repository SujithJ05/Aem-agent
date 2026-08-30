"""
Covers the fix for a specific ambiguity: a run where adapter.get_issues()
itself fails must never be mistaken, at a glance, for a run that found a
genuinely clean site. Both end up with an empty issues/classified list,
so state["detect_failed"] (agent/state.py) is the only thing that tells
them apart -- and this asserts that distinction actually surfaces where a
human would look: main.py's end-of-run terminal summary and the audit
trail's event_type, not just as a flag buried in the state dict.
"""
from aem_adapter.base import TransientAEMError
from aem_adapter.mock import MockAEMAdapter
from agent.audit import read_events


class CleanSiteAdapter(MockAEMAdapter):
    """A genuinely clean site: get_issues() succeeds and returns nothing
    -- the real "zero issues" case, as opposed to detection failing."""

    def __init__(self):
        super().__init__()
        self._issues = []


class DetectFailsAdapter(MockAEMAdapter):
    """get_issues() always raises, simulating the Link Checker/SEO panel
    API being unreachable at detection time -- the issue count is
    unknown, not zero."""

    def get_issues(self, site):
        raise TransientAEMError("AEM Link Checker API unreachable (simulated)")


def test_clean_site_and_failed_detection_are_distinguishable_in_state(
    isolated_main,
):
    main_module = isolated_main

    main_module._adapter = CleanSiteAdapter()
    clean_state = main_module.run("client-main-site")

    main_module.close_all_apps()
    main_module._adapter = DetectFailsAdapter()
    failed_state = main_module.run("client-main-site")

    # Both end up with an empty issue list -- that's exactly why a
    # dedicated flag, not list emptiness, has to carry the distinction.
    assert clean_state["classified"] == []
    assert failed_state["classified"] == []

    assert clean_state["detect_failed"] is False
    assert failed_state["detect_failed"] is True
    assert "AEM Link Checker API unreachable" in failed_state["detect_error"]


def test_clean_site_and_failed_detection_produce_visibly_different_terminal_output(
    isolated_main, capsys,
):
    main_module = isolated_main

    main_module._adapter = CleanSiteAdapter()
    clean_state = main_module.run("client-main-site")
    capsys.readouterr()  # discard run()'s own [detect]/[site=...] chatter
    main_module._print_summary(clean_state)
    clean_output = capsys.readouterr().out

    main_module.close_all_apps()
    main_module._adapter = DetectFailsAdapter()
    failed_state = main_module.run("client-main-site")
    capsys.readouterr()
    main_module._print_summary(failed_state)
    failed_output = capsys.readouterr().out

    # The failed run's summary must be unmissable: a loud banner calling
    # out that the count is unknown, not zero.
    assert "DETECTION FAILED" in failed_output
    assert "UNKNOWN" in failed_output
    assert "AEM Link Checker API unreachable" in failed_output

    # The clean run's summary must say, just as explicitly, that this
    # zero came from a successful detection -- not merely omit the
    # warning (an absence a reader could easily miss).
    assert "DETECTION FAILED" not in clean_output
    assert "site is clean" in clean_output

    # And the two outputs must not be the same shape by accident.
    assert clean_output != failed_output
    assert "(zero issues found" in clean_output
    assert "(zero issues found" not in failed_output
    assert "(none processed" in failed_output
    assert "(none processed" not in clean_output


def test_clean_site_and_failed_detection_use_different_audit_event_types(
    isolated_main,
):
    main_module = isolated_main

    main_module._adapter = CleanSiteAdapter()
    main_module.run("client-main-site")
    clean_events = read_events(site="client-main-site")

    main_module.close_all_apps()
    main_module._adapter = DetectFailsAdapter()
    main_module.run("client-main-site")
    all_events = read_events(site="client-main-site")
    failed_run_events = all_events[len(clean_events):]

    # The clean run produced no detect_failed event at all -- there's
    # nothing wrong to log.
    assert not any(e.event_type == "detect_failed" for e in clean_events)

    # The failed run's event is a dedicated event_type, not the generic
    # needs_human_fix bucket every per-issue failure elsewhere lands in
    # -- so filtering/scanning the trail for event_type alone is enough
    # to find it, without having to also inspect issue_id or detail.
    detect_failed_events = [e for e in failed_run_events if e.event_type == "detect_failed"]
    assert len(detect_failed_events) == 1
    assert detect_failed_events[0].issue_id == "(site)"
    assert "AEM Link Checker API unreachable" in detect_failed_events[0].reason
    assert not any(e.event_type == "needs_human_fix" for e in failed_run_events)

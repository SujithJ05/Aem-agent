"""
Covers the pending-run registry: a second run for a site that already
has a paused, unresolved run must be refused, not silently start an
independent parallel run alongside it.
"""
from unittest.mock import patch

import pytest

from agent.pending_runs import PendingRunExistsError, UnknownPendingRunError, get_pending_thread_id


class _SimulatedWalkAway(Exception):
    """Simulates a human leaving mid-approval, or the process dying
    while paused -- input() is never actually answered. Because
    main.run() only calls agent.pending_runs.mark_resolved() AFTER
    drive_to_completion() returns normally, letting this propagate out
    of run() leaves the site correctly still marked pending -- the same
    real-world state a genuinely-interrupted run would leave behind."""


def test_second_run_for_same_site_is_refused_while_first_is_pending(isolated_main):
    main = isolated_main

    assert get_pending_thread_id("client-main-site") is None

    # Start a run and let it genuinely reach the first interrupt
    # (ISSUE-001's apply-approval) -- then "walk away" instead of
    # answering it.
    with patch("builtins.input", side_effect=_SimulatedWalkAway):
        with pytest.raises(_SimulatedWalkAway):
            main.run("client-main-site")

    pending_thread_id = get_pending_thread_id("client-main-site")
    assert pending_thread_id is not None

    # A second attempt must be refused outright -- never silently start
    # an independent second run alongside the first.
    with patch("builtins.input", side_effect=_SimulatedWalkAway) as mock_input:
        with pytest.raises(PendingRunExistsError) as exc_info:
            main.run("client-main-site")

    assert exc_info.value.site == "client-main-site"
    assert exc_info.value.thread_id == pending_thread_id
    mock_input.assert_not_called()  # refused before ever reaching the graph


def test_resolving_the_pending_run_clears_it_and_allows_a_new_one(isolated_main):
    main = isolated_main

    with patch("builtins.input", side_effect=_SimulatedWalkAway):
        with pytest.raises(_SimulatedWalkAway):
            main.run("client-main-site")

    pending_thread_id = get_pending_thread_id("client-main-site")
    assert pending_thread_id is not None

    # Resolve it: "y" answers the already-pending apply interrupt, then
    # "y" for every publish interrupt drive_to_completion hits next.
    with patch("builtins.input", return_value="y"):
        main.resume("client-main-site", pending_thread_id, "y")

    assert get_pending_thread_id("client-main-site") is None

    # A brand new run is now allowed again -- must not raise.
    with patch("builtins.input", return_value="y"):
        main.run("client-main-site")

    assert get_pending_thread_id("client-main-site") is None  # this one ran to completion too


def test_resume_with_wrong_thread_id_is_rejected_and_registry_unaffected(isolated_main):
    main = isolated_main

    with patch("builtins.input", side_effect=_SimulatedWalkAway):
        with pytest.raises(_SimulatedWalkAway):
            main.run("client-main-site")

    real_thread_id = get_pending_thread_id("client-main-site")
    assert real_thread_id is not None

    wrong_thread_id = "not-the-real-thread-id"
    assert wrong_thread_id != real_thread_id

    # Must be rejected outright -- never proceed, never guess, never
    # silently clear the registry for the run that's genuinely pending.
    with patch("builtins.input", side_effect=_SimulatedWalkAway) as mock_input:
        with pytest.raises(UnknownPendingRunError) as exc_info:
            main.resume("client-main-site", wrong_thread_id, "y")

    assert exc_info.value.site == "client-main-site"
    assert exc_info.value.given_thread_id == wrong_thread_id
    assert exc_info.value.recorded_thread_id == real_thread_id
    mock_input.assert_not_called()  # rejected before ever touching the graph

    # The important assertion: the rejection must not have had the side
    # effect it exists to prevent -- the real pending run must still be
    # on record afterward, exactly as it was.
    assert get_pending_thread_id("client-main-site") == real_thread_id


def test_resume_when_nothing_pending_for_site_is_rejected(isolated_main):
    main = isolated_main

    assert get_pending_thread_id("client-main-site") is None

    with pytest.raises(UnknownPendingRunError) as exc_info:
        main.resume("client-main-site", "some-thread-id", "y")

    assert exc_info.value.site == "client-main-site"
    assert exc_info.value.given_thread_id == "some-thread-id"
    assert exc_info.value.recorded_thread_id is None
    assert get_pending_thread_id("client-main-site") is None

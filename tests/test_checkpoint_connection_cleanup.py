"""
Covers main.py's per-site checkpoint connection cache (_apps_by_site):
each site's sqlite3 connection must be reachable and actually closed,
not just dropped for the garbage collector to maybe get to eventually.
A closed sqlite3.Connection raises sqlite3.ProgrammingError on any
further use, which is what proves close_all_apps() genuinely closed it
rather than merely emptying the cache dict.
"""
import sqlite3

import pytest


def test_close_all_apps_closes_the_underlying_sqlite_connections(isolated_main):
    isolated_main._get_app("client-main-site")
    isolated_main._get_app("second-site")

    assert len(isolated_main._apps_by_site) == 2
    conns = [conn for conn, _graph in isolated_main._apps_by_site.values()]
    for conn in conns:
        conn.execute("SELECT 1")  # still usable before cleanup

    isolated_main.close_all_apps()

    assert isolated_main._apps_by_site == {}
    for conn in conns:
        with pytest.raises(sqlite3.ProgrammingError):
            conn.execute("SELECT 1")


def test_get_app_reopens_a_fresh_connection_after_close(isolated_main):
    isolated_main._get_app("client-main-site")
    first_conn, _first_graph = isolated_main._apps_by_site["client-main-site"]

    isolated_main.close_all_apps()
    isolated_main._get_app("client-main-site")
    second_conn, _second_graph = isolated_main._apps_by_site["client-main-site"]

    assert first_conn is not second_conn
    with pytest.raises(sqlite3.ProgrammingError):
        first_conn.execute("SELECT 1")
    second_conn.execute("SELECT 1")  # the new one is live

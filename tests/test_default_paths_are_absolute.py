"""
Covers CHECKPOINT_DB_DIR, AUDIT_LOG_PATH, and PENDING_RUNS_PATH defaults:
they must be absolute paths anchored to the project directory (derived
from __file__), not "." -- so a process started from a different working
directory still finds the same checkpoint DBs, audit log, and pending-run
registry as a process started from the project root, instead of silently
starting with fresh, disconnected state.

Run in a real subprocess with cwd set to an unrelated tmp_path, not just
monkeypatched in-process, because a relative "." default would only
actually misbehave once the process's real working directory differs --
patching os.getcwd() in-process wouldn't prove the module-level default
itself is cwd-independent.
"""
import json
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _run_in_subprocess(tmp_path, code: str) -> dict:
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, f"stdout={result.stdout!r} stderr={result.stderr!r}"
    return json.loads(result.stdout.strip().splitlines()[-1])


def test_audit_log_path_defaults_to_project_root_regardless_of_cwd(tmp_path):
    code = (
        f"import sys, json; sys.path.insert(0, {str(PROJECT_ROOT)!r}); "
        "from agent.audit import AUDIT_LOG_PATH; "
        "print(json.dumps({'path': AUDIT_LOG_PATH}))"
    )
    out = _run_in_subprocess(tmp_path, code)
    path = Path(out["path"])
    assert path.is_absolute()
    assert path == PROJECT_ROOT / "audit_log.jsonl"
    # And definitely not resolved against the tmp_path cwd it was
    # launched from -- that's the exact bug this default fixes.
    assert not str(path).startswith(str(tmp_path))


def test_pending_runs_path_defaults_to_project_root_regardless_of_cwd(tmp_path):
    code = (
        f"import sys, json; sys.path.insert(0, {str(PROJECT_ROOT)!r}); "
        "from agent.pending_runs import PENDING_RUNS_PATH; "
        "print(json.dumps({'path': PENDING_RUNS_PATH}))"
    )
    out = _run_in_subprocess(tmp_path, code)
    path = Path(out["path"])
    assert path.is_absolute()
    assert path == PROJECT_ROOT / "pending_runs.json"
    assert not str(path).startswith(str(tmp_path))


def test_checkpoint_db_dir_defaults_to_project_root_regardless_of_cwd(tmp_path):
    code = (
        f"import sys, json; sys.path.insert(0, {str(PROJECT_ROOT)!r}); "
        "import main; "
        "print(json.dumps({'path': main.CHECKPOINT_DB_DIR}))"
    )
    out = _run_in_subprocess(tmp_path, code)
    path = Path(out["path"])
    assert path.is_absolute()
    assert path == PROJECT_ROOT
    assert not str(path).startswith(str(tmp_path))


def test_env_var_override_still_wins_over_the_default(tmp_path, monkeypatch):
    # The defaults changed, but overriding via env var must still work
    # exactly as before -- this is the "keep them overridable" half of
    # the requirement.
    override = str(tmp_path / "custom_audit.jsonl")
    monkeypatch.setenv("AUDIT_LOG_PATH", override)
    code = (
        f"import sys, json; sys.path.insert(0, {str(PROJECT_ROOT)!r}); "
        "from agent.audit import AUDIT_LOG_PATH; "
        "print(json.dumps({'path': AUDIT_LOG_PATH}))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, f"stdout={result.stdout!r} stderr={result.stderr!r}"
    out = json.loads(result.stdout.strip().splitlines()[-1])
    assert out["path"] == override

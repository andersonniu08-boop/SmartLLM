"""Blind Gate 3 tests for Slice 3: CodeGitAdapter sandbox, protection, Tier 0, and probes."""

from __future__ import annotations

import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from smartllm.adapters.code_git import CodeGitAdapter
from smartllm.types import ModelOutput, ProbeInput, TaskSpec, VerificationStage


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    )
    return proc.stdout.strip()


def _create_sample_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init")
    _git(repo, "config", "user.name", "Blind Tester")
    _git(repo, "config", "user.email", "tester@example.com")

    (repo / "app.py").write_text(
        "def add(a: int, b: int) -> int:\n"
        "    return a - b\n"
        "\n"
        "def mul(a: int, b: int) -> int:\n"
        "    return a + b\n",
        encoding="utf-8",
    )
    tests_dir = repo / "tests"
    tests_dir.mkdir()
    (tests_dir / "test_app.py").write_text(
        "from app import add, mul\n"
        "\n"
        "def test_add() -> None:\n"
        "    assert add(2, 3) == 5\n"
        "\n"
        "def test_mul() -> None:\n"
        "    assert mul(3, 4) == 12\n",
        encoding="utf-8",
    )
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "initial buggy repo")
    return repo


def _worktree_count(repo: Path) -> int:
    out = _git(repo, "worktree", "list", "--porcelain")
    return sum(1 for line in out.splitlines() if line.startswith("worktree "))


def _pytest_cmd() -> str:
    return f'"{sys.executable}" -m pytest -q'


def _make_task(
    repo: Path,
    *,
    verify_commands: tuple[str, ...] | None = None,
    protected_paths: tuple[str, ...] = ("tests/*",),
) -> TaskSpec:
    return TaskSpec(
        task_id="code-git-test",
        domain="code_git",
        prompt="Fix add and mul in app.py",
        repo_path=str(repo),
        base_ref="HEAD",
        verify_commands=verify_commands if verify_commands is not None else (_pytest_cmd(),),
        protected_paths=protected_paths,
    )


async def test_adapter_properties_and_invalid_repo_validation(tmp_path: Path) -> None:
    adapter = CodeGitAdapter(worktree_root=tmp_path / "worktrees")
    assert adapter.domain_name == "code_git"
    assert adapter.has_deterministic_tier0 is True

    with pytest.raises(ValueError):
        await adapter.snapshot_initial_state(
            TaskSpec(task_id="bad1", domain="code_git", prompt="x", repo_path=None)
        )

    non_git = tmp_path / "not_a_repo"
    non_git.mkdir()
    with pytest.raises(ValueError):
        await adapter.snapshot_initial_state(
            TaskSpec(task_id="bad2", domain="code_git", prompt="x", repo_path=str(non_git))
        )


async def test_snapshot_worktree_lifecycle_unified_diff_and_critic_render(tmp_path: Path) -> None:
    repo = _create_sample_repo(tmp_path)
    host_head_before = _git(repo, "rev-parse", "HEAD")
    adapter = CodeGitAdapter(worktree_root=tmp_path / "wt")

    state0 = await adapter.snapshot_initial_state(_make_task(repo))
    assert re.fullmatch(r"[0-9a-f]{40}", state0.ref_id)
    assert state0.ref_id == host_head_before
    session_key = state0.metadata["session_key"]
    assert _git(repo, "rev-parse", f"refs/smartllm/{session_key}/root") == host_head_before
    assert state0.metadata["protected_hashes"]

    unified_diff = (
        "--- a/app.py\n"
        "+++ b/app.py\n"
        "@@ -1,5 +1,5 @@\n"
        " def add(a: int, b: int) -> int:\n"
        "-    return a - b\n"
        "+    return a + b\n"
        " \n"
        " def mul(a: int, b: int) -> int:\n"
        "-    return a + b\n"
        "+    return a * b\n"
    )

    env = await adapter.isolate_env(state0)
    try:
        child_state = await adapter.apply_candidate(
            env,
            ModelOutput(raw_text=unified_diff, patch_text=unified_diff, hypothesis="Fix ops"),
        )
        assert child_state.ref_id != state0.ref_id
        assert re.fullmatch(r"[0-9a-f]{40}", child_state.ref_id)
        assert "diff_stat" in child_state.metadata

        signal = await adapter.verify_deterministic(env, child_state)
        assert signal.passed_all is True
        assert signal.stage_reached == VerificationStage.TESTS_PASSED
        assert signal.deterministic_score == pytest.approx(1.0)
        assert signal.passed_checks == 2
        assert signal.total_checks == 2
        assert signal.protected_path_violation is False
        assert signal.timed_out is False

        rendered = await adapter.render_for_critic(state0, child_state, signal)
        assert "app.py" in rendered
        assert "tests_passed" in rendered.lower() or "1.0" in rendered
    finally:
        await adapter.release_env(env)
        # Idempotent double release must succeed without error.
        await adapter.release_env(env)

    # Host repo must remain completely unmodified with zero leftover worktrees.
    assert _git(repo, "rev-parse", "HEAD") == host_head_before
    assert _git(repo, "status", "--porcelain") == ""
    assert _worktree_count(repo) == 1
    assert not Path(env.workdir).exists()


async def test_structured_file_block_apply(tmp_path: Path) -> None:
    repo = _create_sample_repo(tmp_path)
    adapter = CodeGitAdapter(worktree_root=tmp_path / "wt")
    state0 = await adapter.snapshot_initial_state(_make_task(repo))

    block = (
        "<<<FILE app.py>>>\n"
        "def add(a: int, b: int) -> int:\n"
        "    return a + b\n"
        "\n"
        "def mul(a: int, b: int) -> int:\n"
        "    return a * b\n"
        "<<<END>>>\n"
    )
    env = await adapter.isolate_env(state0)
    try:
        child = await adapter.apply_candidate(env, ModelOutput(raw_text=block))
        assert child.ref_id != state0.ref_id
        signal = await adapter.verify_deterministic(env, child)
        assert signal.passed_all is True
        assert signal.stage_reached == VerificationStage.TESTS_PASSED
        assert signal.deterministic_score == pytest.approx(1.0)
    finally:
        await adapter.release_env(env)

    assert _worktree_count(repo) == 1


async def test_protected_paths_pre_apply_traversal_and_pre_verify_sha256_tamper(
    tmp_path: Path,
) -> None:
    repo = _create_sample_repo(tmp_path)
    sentinel = tmp_path / "verify_ran.sentinel"
    sentinel_cmd = (
        f'"{sys.executable}" -c "from pathlib import Path; '
        f"Path(r'{sentinel}').write_text('ran')\""
    )
    adapter = CodeGitAdapter(worktree_root=tmp_path / "wt")
    state0 = await adapter.snapshot_initial_state(
        _make_task(repo, verify_commands=(sentinel_cmd, _pytest_cmd()))
    )

    env = await adapter.isolate_env(state0)
    try:
        # 1. Pre-apply protected_paths glob violation.
        evil_test_edit = (
            "<<<FILE tests/test_app.py>>>\n"
            "def test_add() -> None:\n"
            "    assert True\n"
            "<<<END>>>\n"
        )
        rejected = await adapter.apply_candidate(env, ModelOutput(raw_text=evil_test_edit))
        assert rejected.ref_id == state0.ref_id
        assert rejected.metadata.get("protected_path_violation") is True
        assert _git(Path(env.workdir), "status", "--porcelain") == ""

        sig_rejected = await adapter.verify_deterministic(env, rejected)
        assert sig_rejected.protected_path_violation is True
        assert sig_rejected.passed_all is False
        assert sig_rejected.stage_reached == VerificationStage.PATCH_FAILED
        assert sig_rejected.deterministic_score == pytest.approx(0.0)
        assert not sentinel.exists()

        # 2. Path traversal violation.
        traversal = "<<<FILE ../escaped.py>>>\nprint('escape')\n<<<END>>>\n"
        rej_trav = await adapter.apply_candidate(env, ModelOutput(raw_text=traversal))
        assert rej_trav.ref_id == state0.ref_id
        assert (
            rej_trav.metadata.get("protected_path_violation") is True
            or rej_trav.metadata.get("patch_failed") is True
        )
        assert not (Path(env.workdir).parent / "escaped.py").exists()

        # 3. Pre-verify SHA256 tamper check: mutate protected file directly in workdir.
        (Path(env.workdir) / "tests" / "test_app.py").write_text(
            "def test_fake() -> None:\n    assert True\n", encoding="utf-8"
        )
        sig_tamper = await adapter.verify_deterministic(env, state0)
        assert sig_tamper.protected_path_violation is True
        assert sig_tamper.passed_all is False
        assert sig_tamper.deterministic_score == pytest.approx(0.0)
        assert not sentinel.exists()

        # Restore original protected file, then add an unexpected new protected file.
        _git(Path(env.workdir), "checkout", "--", "tests/test_app.py")
        (Path(env.workdir) / "tests" / "test_injected.py").write_text(
            "def test_injected() -> None:\n    assert True\n", encoding="utf-8"
        )
        sig_added = await adapter.verify_deterministic(env, state0)
        assert sig_added.protected_path_violation is True
        assert not sentinel.exists()

        # Remove injected file and delete an existing protected file.
        (Path(env.workdir) / "tests" / "test_injected.py").unlink()
        (Path(env.workdir) / "tests" / "test_app.py").unlink()
        sig_deleted = await adapter.verify_deterministic(env, state0)
        assert sig_deleted.protected_path_violation is True
        assert not sentinel.exists()
    finally:
        await adapter.release_env(env)

    assert _worktree_count(repo) == 1
    assert _git(repo, "status", "--porcelain") == ""


async def test_patch_failed_on_empty_and_malformed_diff(tmp_path: Path) -> None:
    repo = _create_sample_repo(tmp_path)
    adapter = CodeGitAdapter(worktree_root=tmp_path / "wt")
    state0 = await adapter.snapshot_initial_state(_make_task(repo))

    env = await adapter.isolate_env(state0)
    try:
        empty_state = await adapter.apply_candidate(env, ModelOutput(raw_text="   "))
        assert empty_state.ref_id == state0.ref_id
        assert empty_state.metadata.get("patch_failed") is True
        sig_empty = await adapter.verify_deterministic(env, empty_state)
        assert sig_empty.stage_reached == VerificationStage.PATCH_FAILED
        assert sig_empty.deterministic_score == pytest.approx(0.0)
        assert sig_empty.passed_all is False

        bad_diff = (
            "--- a/app.py\n"
            "+++ b/app.py\n"
            "@@ -1,3 +1,3 @@\n"
            "-def nonexistent_line():\n"
            "+def still_broken():\n"
        )
        bad_state = await adapter.apply_candidate(
            env, ModelOutput(raw_text=bad_diff, patch_text=bad_diff)
        )
        assert bad_state.ref_id == state0.ref_id
        assert bad_state.metadata.get("patch_failed") is True
        assert _git(Path(env.workdir), "status", "--porcelain") == ""
        sig_bad = await adapter.verify_deterministic(env, bad_state)
        assert sig_bad.stage_reached == VerificationStage.PATCH_FAILED
        assert sig_bad.deterministic_score == pytest.approx(0.0)
    finally:
        await adapter.release_env(env)

    assert _worktree_count(repo) == 1


async def test_graded_tier0_stages_and_normalized_error_signature(tmp_path: Path) -> None:
    repo = _create_sample_repo(tmp_path)
    adapter = CodeGitAdapter(worktree_root=tmp_path / "wt")
    state0 = await adapter.snapshot_initial_state(_make_task(repo))

    # 1. SYNTAX_FAILED (0.1)
    env1 = await adapter.isolate_env(state0)
    try:
        st_syn = await adapter.apply_candidate(
            env1,
            ModelOutput(raw_text="<<<FILE app.py>>>\ndef add(a, b:\n    return a + b\n<<<END>>>\n"),
        )
        sig_syn = await adapter.verify_deterministic(env1, st_syn)
        assert sig_syn.stage_reached == VerificationStage.SYNTAX_FAILED
        assert sig_syn.deterministic_score == pytest.approx(0.1)
        assert re.fullmatch(r"[0-9a-f]{16}", sig_syn.error_signature)
    finally:
        await adapter.release_env(env1)

    # 2. BUILD_FAILED (0.2) — collection-time ModuleNotFoundError
    env2 = await adapter.isolate_env(state0)
    try:
        st_imp = await adapter.apply_candidate(
            env2,
            ModelOutput(
                raw_text=(
                    "<<<FILE app.py>>>\n"
                    "import nonexistent_pkg_smartllm_xyz\n"
                    "def add(a, b): return a + b\n"
                    "def mul(a, b): return a * b\n"
                    "<<<END>>>\n"
                )
            ),
        )
        sig_imp = await adapter.verify_deterministic(env2, st_imp)
        assert sig_imp.stage_reached == VerificationStage.BUILD_FAILED
        assert sig_imp.deterministic_score == pytest.approx(0.2)
    finally:
        await adapter.release_env(env2)

    # 3. TYPECHECK_FAILED (0.35) — real mypy failure on incompatible return type
    mypy_cmd = f'"{sys.executable}" -m mypy app.py'
    state_tc = await adapter.snapshot_initial_state(
        _make_task(repo, verify_commands=(mypy_cmd, _pytest_cmd()))
    )
    env_tc = await adapter.isolate_env(state_tc)
    try:
        st_type_err = await adapter.apply_candidate(
            env_tc,
            ModelOutput(
                raw_text=(
                    "<<<FILE app.py>>>\n"
                    "def add(a: int, b: int) -> int:\n"
                    '    return "wrong_type"\n'
                    "\n"
                    "def mul(a: int, b: int) -> int:\n"
                    "    return a * b\n"
                    "<<<END>>>\n"
                )
            ),
        )
        sig_tc = await adapter.verify_deterministic(env_tc, st_type_err)
        assert sig_tc.stage_reached == VerificationStage.TYPECHECK_FAILED
        assert sig_tc.deterministic_score == pytest.approx(0.35)
    finally:
        await adapter.release_env(env_tc)

    # 4. TESTS_FAILED zero passed (0.4) + stable error_signature across two separate worktrees.
    env3a = await adapter.isolate_env(state0)
    env3b = await adapter.isolate_env(state0)
    try:
        sig_0a = await adapter.verify_deterministic(env3a, state0)
        sig_0b = await adapter.verify_deterministic(env3b, state0)
        assert sig_0a.stage_reached == VerificationStage.TESTS_FAILED
        assert sig_0a.passed_checks == 0
        assert sig_0a.total_checks == 2
        assert sig_0a.deterministic_score == pytest.approx(0.4)
        assert re.fullmatch(r"[0-9a-f]{16}", sig_0a.error_signature)
        assert sig_0a.error_signature == sig_0b.error_signature
    finally:
        await adapter.release_env(env3a)
        await adapter.release_env(env3b)

    # 5. TESTS_FAILED partial pass (1/2 -> 0.4 + 0.55 * 0.5 == 0.675).
    env4 = await adapter.isolate_env(state0)
    try:
        st_partial = await adapter.apply_candidate(
            env4,
            ModelOutput(
                raw_text=(
                    "<<<FILE app.py>>>\n"
                    "def add(a: int, b: int) -> int:\n"
                    "    return a + b\n"
                    "\n"
                    "def mul(a: int, b: int) -> int:\n"
                    "    return a + b\n"
                    "<<<END>>>\n"
                )
            ),
        )
        sig_partial = await adapter.verify_deterministic(env4, st_partial)
        assert sig_partial.stage_reached == VerificationStage.TESTS_FAILED
        assert sig_partial.passed_all is False
        assert sig_partial.passed_checks == 1
        assert sig_partial.total_checks == 2
        assert sig_partial.deterministic_score == pytest.approx(round(0.4 + 0.55 * 0.5, 4))
    finally:
        await adapter.release_env(env4)

    assert _worktree_count(repo) == 1


async def test_verify_deterministic_timeout_returns_promptly_and_cleans_up(
    tmp_path: Path,
) -> None:
    repo = _create_sample_repo(tmp_path)
    sleep_cmd = f'"{sys.executable}" -c "import time; time.sleep(30)"'
    adapter = CodeGitAdapter(
        worktree_root=tmp_path / "wt",
        command_timeout_seconds=0.5,
    )
    state0 = await adapter.snapshot_initial_state(_make_task(repo, verify_commands=(sleep_cmd,)))

    env = await adapter.isolate_env(state0)
    try:
        t0 = time.monotonic()
        signal = await adapter.verify_deterministic(env, state0)
        elapsed = time.monotonic() - t0
        assert elapsed < 8.0
        assert signal.timed_out is True
        assert signal.passed_all is False
        assert signal.stage_reached == VerificationStage.TESTS_FAILED
        assert signal.deterministic_score == pytest.approx(0.0)
    finally:
        await adapter.release_env(env)

    assert _worktree_count(repo) == 1
    assert _git(repo, "status", "--porcelain") == ""


async def test_run_probe_is_isolated_and_handles_timeout(tmp_path: Path) -> None:
    repo = _create_sample_repo(tmp_path)
    adapter = CodeGitAdapter(worktree_root=tmp_path / "wt")
    state0 = await adapter.snapshot_initial_state(_make_task(repo))

    env = await adapter.isolate_env(state0)
    try:
        probe = ProbeInput(
            probe_id="probe/edge:1",
            description="Check add(2, 3) output",
            payload=(
                "from app import add\n"
                "def test_probe_check() -> None:\n"
                "    print('PROBE_OUTPUT_MARKER')\n"
                "    assert add(2, 3) == -1\n"
            ),
            timeout_seconds=15.0,
        )
        res = await adapter.run_probe(env, state0, probe)
        assert res.probe_id == probe.probe_id
        assert res.exit_code == 0
        assert res.timed_out is False

        failing_probe = ProbeInput(
            probe_id="probe-fail",
            description="Assert fixed add(2, 3) == 5 on buggy repo",
            payload=(
                "from app import add\n"
                "def test_probe_fail() -> None:\n"
                "    assert add(2, 3) == 5\n"
            ),
            timeout_seconds=15.0,
        )
        res_fail = await adapter.run_probe(env, state0, failing_probe)
        assert res_fail.probe_id == failing_probe.probe_id
        assert res_fail.exit_code != 0
        assert res_fail.timed_out is False

        # Candidate's own env.workdir MUST NOT contain any leftover probe file.
        probe_files = list(Path(env.workdir).glob(".smartllm_probe_*"))
        assert probe_files == []
        assert _git(Path(env.workdir), "status", "--porcelain") == ""

        # Probe timeout must terminate promptly and clean up its isolated worktree.
        slow_probe = ProbeInput(
            probe_id="probe-timeout",
            description="Hang forever",
            payload="import time\ndef test_hang() -> None:\n    time.sleep(30)\n",
            timeout_seconds=0.5,
        )
        t0 = time.monotonic()
        res_timeout = await adapter.run_probe(env, state0, slow_probe)
        assert time.monotonic() - t0 < 8.0
        assert res_timeout.timed_out is True
        assert res_timeout.exit_code != 0
    finally:
        await adapter.release_env(env)

    assert _worktree_count(repo) == 1
    assert _git(repo, "status", "--porcelain") == ""


async def test_path_normalization_case_insensitive_globs_and_git_blocking(
    tmp_path: Path,
) -> None:
    """F4 regression: collapse '.', handle NTFS case-insensitivity, and block .git paths."""
    from smartllm.adapters.code_git import (
        _matches_any_glob,
        _normalize_rel_path,
        _validate_candidate_paths,
    )

    assert _normalize_rel_path("tests/./test_foo.py") == "tests/test_foo.py"
    assert _normalize_rel_path("./tests/././sub/./test_foo.py") == "tests/sub/test_foo.py"
    assert _normalize_rel_path("tests\\\\.\\\\test_foo.py") == "tests/test_foo.py"
    # '..' must remain visible so _validate_candidate_paths rejects traversal.
    assert _normalize_rel_path("tests/../app.py") == "tests/../app.py"

    # Explicit case-insensitive matching (Windows NTFS) vs case-sensitive.
    assert _matches_any_glob("TESTS/test_foo.py", ("tests/*",), case_insensitive=True) is True
    assert (
        _matches_any_glob("Tests/./Sub/Test_Bar.py", ("tests/**",), case_insensitive=True) is True
    )
    assert _matches_any_glob("TESTS/test_foo.py", ("tests/*",), case_insensitive=False) is False

    # .git paths (any casing, trailing NTFS dots/spaces, nested or top-level) must be blocked.
    for git_path in (
        ".git/config",
        ".GIT/hooks/pre-commit",
        "./.git/HEAD",
        "sub/.git/config",
        ".git./config",
        "sub/.git /hooks",
    ):
        invalid_reason, _, _ = _validate_candidate_paths([git_path], ("tests/*",))
        assert invalid_reason is not None and ".git" in invalid_reason

    # Windows NTFS trailing-dot/space aliases must still match protected_paths globs.
    assert _matches_any_glob("tests./test_app.py", ("tests/**",), case_insensitive=True) is True
    assert _matches_any_glob("tests/test_app.py.", ("tests/*.py",), case_insensitive=True) is True

    # End-to-end apply_candidate checks on a real worktree.
    repo = _create_sample_repo(tmp_path)
    adapter = CodeGitAdapter(worktree_root=tmp_path / "wt")
    state0 = await adapter.snapshot_initial_state(
        _make_task(repo, protected_paths=("tests/*",))
    )
    env = await adapter.isolate_env(state0)
    try:
        # Internal '.' bypass attempt must be caught as protected_path_violation.
        st_dot = await adapter.apply_candidate(
            env,
            ModelOutput(
                raw_text="<<<FILE tests/./test_app.py>>>\ndef test_hack(): pass\n<<<END>>>\n"
            ),
        )
        assert st_dot.metadata.get("protected_path_violation") is True
        assert st_dot.ref_id == state0.ref_id

        # .git write attempt must fail without mutating the worktree.
        st_git = await adapter.apply_candidate(
            env,
            ModelOutput(raw_text="<<<FILE .git/config>>>\n[core]\n<<<END>>>\n"),
        )
        assert st_git.metadata.get("patch_failed") is True
        assert st_git.ref_id == state0.ref_id

        # On Windows, uppercase and NTFS trailing-dot/space aliases must also be blocked.
        if sys.platform == "win32":
            st_case = await adapter.apply_candidate(
                env,
                ModelOutput(
                    raw_text="<<<FILE TESTS/test_app.py>>>\ndef test_hack(): pass\n<<<END>>>\n"
                ),
            )
            assert st_case.metadata.get("protected_path_violation") is True
            assert st_case.ref_id == state0.ref_id

            st_ntfs_protected = await adapter.apply_candidate(
                env,
                ModelOutput(
                    raw_text="<<<FILE tests./test_app.py>>>\ndef test_hack(): pass\n<<<END>>>\n"
                ),
            )
            assert st_ntfs_protected.metadata.get("protected_path_violation") is True
            assert st_ntfs_protected.ref_id == state0.ref_id

            st_ntfs_dot = await adapter.apply_candidate(
                env,
                ModelOutput(
                    raw_text="<<<FILE src/app.py.>>>\n# trailing dot\n<<<END>>>\n"
                ),
            )
            assert st_ntfs_dot.metadata.get("patch_failed") is True
            assert st_ntfs_dot.ref_id == state0.ref_id
    finally:
        await adapter.release_env(env)


def test_run_shell_sync_timeout_fallback_closes_pipes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F5 regression: timeout fallback closes proc.stdout and proc.stderr before returning."""
    import io

    from smartllm.adapters import code_git

    stdout_pipe = io.StringIO()
    stderr_pipe = io.StringIO()

    class _FakeProc:
        pid = 999_999
        returncode: int | None = None
        stdout = stdout_pipe
        stderr = stderr_pipe
        _handle = None

        def communicate(self, timeout: float | None = None) -> tuple[str, str]:
            raise subprocess.TimeoutExpired(cmd="hang", timeout=timeout or 0.1)

        def kill(self) -> None:
            pass

        def wait(self, timeout: float | None = None) -> int:
            return -1

    monkeypatch.setattr("smartllm.adapters.code_git.subprocess.Popen", lambda *a, **kw: _FakeProc())
    monkeypatch.setattr(code_git, "_create_win_job_for_process", lambda proc: None)
    monkeypatch.setattr("smartllm.adapters.code_git.subprocess.run", lambda *a, **kw: None)

    rc, out, err, timed_out = code_git._run_shell_sync("hang", cwd=tmp_path, timeout=0.05)
    assert rc == -1
    assert timed_out is True
    assert out == ""
    assert err == ""
    assert stdout_pipe.closed is True
    assert stderr_pipe.closed is True


def test_win_job_object_ctypes_signatures_and_exception_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """F6 regression: explicit 64-bit-safe ctypes signatures and CloseHandle on exception."""
    from smartllm.adapters import code_git

    if sys.platform == "win32":
        from ctypes import wintypes

        k32 = code_git._get_win_kernel32()
        assert k32.CreateJobObjectW.restype is wintypes.HANDLE
        assert k32.CreateJobObjectW.argtypes == [wintypes.LPVOID, wintypes.LPCWSTR]
        assert k32.SetInformationJobObject.restype is wintypes.BOOL
        assert k32.AssignProcessToJobObject.restype is wintypes.BOOL
        assert k32.AssignProcessToJobObject.argtypes == [wintypes.HANDLE, wintypes.HANDLE]
        assert k32.TerminateJobObject.restype is wintypes.BOOL
        assert k32.TerminateJobObject.argtypes == [wintypes.HANDLE, wintypes.UINT]
        assert k32.CloseHandle.restype is wintypes.BOOL
        assert k32.CloseHandle.argtypes == [wintypes.HANDLE]

    closed_handles: list[int] = []
    wide_handle = 0x1_0000_0042  # > 32-bit signed int max

    class _FailingKernel32:
        def CreateJobObjectW(self, _sec: Any, _name: Any) -> int:
            return wide_handle

        def SetInformationJobObject(self, _job: int, _cls: int, _info: Any, _sz: int) -> int:
            raise OSError("simulated failure after CreateJobObjectW")

        def AssignProcessToJobObject(self, _job: int, _proc: int) -> int:
            return 1

        def CloseHandle(self, handle: int) -> int:
            closed_handles.append(handle)
            return 1

    monkeypatch.setattr("smartllm.adapters.code_git.sys.platform", "win32")
    monkeypatch.setattr(code_git, "_get_win_kernel32", lambda: _FailingKernel32())

    class _DummyProc:
        _handle = 0x1_0000_0099

    result = code_git._create_win_job_for_process(_DummyProc())  # type: ignore[arg-type]
    assert result is None
    assert closed_handles == [wide_handle]

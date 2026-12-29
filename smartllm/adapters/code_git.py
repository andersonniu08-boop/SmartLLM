"""Stage 1 `code_git` DomainAdapter using isolated `git worktree` sandboxes."""

from __future__ import annotations

import asyncio
import contextlib
import ctypes
import fnmatch
import hashlib
import os
import re
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any
from uuid import NAMESPACE_URL, UUID, uuid4, uuid5

from smartllm.types import (
    STAGE_ORDER,
    DiffStat,
    EnvHandle,
    GroundingSignal,
    ModelOutput,
    ProbeInput,
    ProbeResult,
    StateRef,
    TaskSpec,
    VerificationStage,
)

_IGNORED_SCAN_DIRS: frozenset[str] = frozenset({".git", "__pycache__", ".pytest_cache"})
_HEX_40_RE = re.compile(r"^[0-9a-fA-F]{40}$")
_EDIT_BLOCK_RE = re.compile(
    r"^<<<FILE[ \t]+([^\n>]+?)>>>\n(.*?)^<<<END>>>[ \t]*$",
    re.MULTILINE | re.DOTALL,
)
_FENCED_BLOCK_RE = re.compile(
    r"^```[a-zA-Z0-9_-]*[ \t]*\n(.*?)^```[ \t]*$",
    re.MULTILINE | re.DOTALL,
)
_DIFF_GIT_RE = re.compile(
    r'^diff --git (?:"?a/([^"\n]+)"?|a/(\S+)) (?:"?b/([^"\n]+)"?|b/(\S+))$'
)
_PYTEST_PASSED_RE = re.compile(r"(\d+)\s+passed\b")
_PYTEST_FAILED_RE = re.compile(r"(\d+)\s+failed\b")
_PYTEST_ERRORS_RE = re.compile(r"(\d+)\s+errors?\b")
_HEX_ADDR_RE = re.compile(r"0x[0-9a-fA-F]+")
_PYTEST_DURATION_RE = re.compile(r"\bin\s+\d+(?:\.\d+)?s\b")
_WORKTREE_DIR_RE = re.compile(r"(?:smartllm-wt-|wt-)[A-Za-z0-9_-]+")


def _sanitize_ref_component(raw: str, fallback: str = "item") -> str:
    """Sanitize an arbitrary identifier into a valid single git ref component."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", raw.strip())
    while ".." in cleaned:
        cleaned = cleaned.replace("..", "_")
    cleaned = cleaned.strip("._-")
    if cleaned.endswith(".lock"):
        cleaned = cleaned[:-5].rstrip("._-")
    return cleaned or fallback


def _normalize_rel_path(path: str) -> str:
    """Normalize a relative path to POSIX form, collapsing '.' and empty segments."""
    norm = path.replace("\\", "/")
    parts = [seg for seg in norm.split("/") if seg not in ("", ".")]
    return "/".join(parts)


def _match_glob_parts(
    path_parts: list[str],
    pat_parts: list[str],
    pi: int,
    qi: int,
    *,
    case_insensitive: bool | None = None,
) -> bool:
    """Recursive segment-level glob matcher supporting '**' across directories."""
    if case_insensitive is None:
        case_insensitive = sys.platform == "win32"
    if qi == len(pat_parts):
        return pi == len(path_parts)
    seg = pat_parts[qi]
    if seg == "**":
        # Trailing '**' after a prefix like 'tests/**' requires at least one inner segment.
        min_advance = 1 if (qi == len(pat_parts) - 1 and qi > 0) else 0
        for skip in range(min_advance, len(path_parts) - pi + 1):
            if _match_glob_parts(
                path_parts, pat_parts, pi + skip, qi + 1, case_insensitive=case_insensitive
            ):
                return True
        return False
    if pi >= len(path_parts):
        return False
    candidate = path_parts[pi].rstrip(" .").casefold() if case_insensitive else path_parts[pi]
    pattern_seg = seg.casefold() if case_insensitive else seg
    if fnmatch.fnmatchcase(candidate, pattern_seg):
        return _match_glob_parts(
            path_parts, pat_parts, pi + 1, qi + 1, case_insensitive=case_insensitive
        )
    return False


def _matches_any_glob(
    rel_path: str,
    patterns: tuple[str, ...] | list[str],
    *,
    case_insensitive: bool | None = None,
) -> bool:
    """Return True if a POSIX relative path matches any configured glob pattern."""
    norm_path = _normalize_rel_path(rel_path)
    if not norm_path:
        return False
    path_parts = [p for p in norm_path.split("/") if p]
    for pattern in patterns:
        norm_pat = pattern.replace("\\", "/").strip()
        if not norm_pat:
            continue
        trailing_slash = norm_pat.endswith("/")
        pat_parts = [p for p in norm_pat.split("/") if p not in ("", ".")]
        if trailing_slash:
            pat_parts.append("**")
        if not pat_parts:
            continue
        if _match_glob_parts(path_parts, pat_parts, 0, 0, case_insensitive=case_insensitive):
            return True
    return False


def _rmtree_force(path: Path) -> None:
    """Remove a directory tree, clearing read-only attributes on Windows."""

    def _on_exc(func: Any, target: str, exc: BaseException) -> None:
        with contextlib.suppress(OSError):
            os.chmod(target, stat.S_IWRITE | stat.S_IREAD)
            func(target)

    if path.exists():
        shutil.rmtree(path, onexc=_on_exc)


def _run_git_sync(
    args: list[str],
    *,
    cwd: Path,
    input_bytes: bytes | None = None,
    timeout: float = 60.0,
) -> tuple[int, bytes, bytes]:
    """Run a git subprocess synchronously (safe on any asyncio event loop)."""
    env = os.environ.copy()
    env.setdefault("GIT_TERMINAL_PROMPT", "0")
    proc = subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        input=input_bytes,
        capture_output=True,
        env=env,
        timeout=timeout,
        check=False,
    )
    return proc.returncode, proc.stdout, proc.stderr


def _get_win_kernel32() -> Any:
    """Return a kernel32 WinDLL with explicit 64-bit-safe Job Object signatures."""
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
    kernel32.CreateJobObjectW.restype = wintypes.HANDLE

    kernel32.SetInformationJobObject.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        wintypes.LPVOID,
        wintypes.DWORD,
    ]
    kernel32.SetInformationJobObject.restype = wintypes.BOOL

    kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    kernel32.AssignProcessToJobObject.restype = wintypes.BOOL

    kernel32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
    kernel32.TerminateJobObject.restype = wintypes.BOOL

    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL
    return kernel32


def _create_win_job_for_process(proc: subprocess.Popen[str]) -> int | None:
    """Attach a Windows Job Object with KILL_ON_JOB_CLOSE to kill full process trees."""
    if sys.platform != "win32":
        return None
    job: int | None = None
    kernel32: Any = None
    try:
        from ctypes import wintypes

        kernel32 = _get_win_kernel32()

        class _BasicLimitInfo(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_int64),
                ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", wintypes.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD),
            ]

        class _IoCounters(ctypes.Structure):
            _fields_ = [
                ("ReadOperationCount", ctypes.c_uint64),
                ("WriteOperationCount", ctypes.c_uint64),
                ("OtherOperationCount", ctypes.c_uint64),
                ("ReadTransferCount", ctypes.c_uint64),
                ("WriteTransferCount", ctypes.c_uint64),
                ("OtherTransferCount", ctypes.c_uint64),
            ]

        class _ExtendedLimitInfo(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", _BasicLimitInfo),
                ("IoInfo", _IoCounters),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        raw_job = kernel32.CreateJobObjectW(None, None)
        if not raw_job:
            return None
        job = int(raw_job)
        info = _ExtendedLimitInfo()
        info.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not kernel32.SetInformationJobObject(
            job, 9, ctypes.byref(info), ctypes.sizeof(info)
        ):
            kernel32.CloseHandle(job)
            return None
        proc_handle = getattr(proc, "_handle", None)
        if proc_handle is not None and kernel32.AssignProcessToJobObject(job, int(proc_handle)):
            return job
        kernel32.CloseHandle(job)
        return None
    except Exception:
        if job is not None and kernel32 is not None:
            with contextlib.suppress(Exception):
                kernel32.CloseHandle(job)
        return None


def _terminate_win_job(job: int | None) -> None:
    if job is None or sys.platform != "win32":
        return
    with contextlib.suppress(Exception):
        kernel32 = _get_win_kernel32()
        kernel32.TerminateJobObject(job, 1)


def _close_win_job(job: int | None) -> None:
    if job is None or sys.platform != "win32":
        return
    with contextlib.suppress(Exception):
        kernel32 = _get_win_kernel32()
        kernel32.CloseHandle(job)


def _run_shell_sync(
    command: str,
    *,
    cwd: Path,
    timeout: float,
) -> tuple[int, str, str, bool]:
    """Execute a shell command with bounded Windows-safe timeout teardown."""
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    exe_dir = str(Path(sys.executable).parent)
    existing_path = env.get("PATH", "")
    if exe_dir and exe_dir not in existing_path.split(os.pathsep):
        env["PATH"] = f"{exe_dir}{os.pathsep}{existing_path}" if existing_path else exe_dir

    proc = subprocess.Popen(
        command,
        cwd=str(cwd),
        env=env,
        shell=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        start_new_session=(sys.platform != "win32"),
    )
    win_job = _create_win_job_for_process(proc)
    try:
        try:
            stdout, stderr = proc.communicate(timeout=timeout)
            return proc.returncode if proc.returncode is not None else 0, stdout, stderr, False
        except subprocess.TimeoutExpired:
            if sys.platform == "win32":
                _terminate_win_job(win_job)
                with contextlib.suppress(Exception):
                    subprocess.run(
                        ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=2.0,
                        check=False,
                    )
            else:
                with contextlib.suppress(Exception):
                    os.killpg(proc.pid, signal.SIGKILL)
            with contextlib.suppress(Exception):
                proc.kill()
            stdout = ""
            stderr = ""
            try:
                stdout, stderr = proc.communicate(timeout=2.0)
            except (subprocess.TimeoutExpired, OSError, ValueError):
                for pipe in (proc.stdout, proc.stderr):
                    if pipe is not None:
                        with contextlib.suppress(Exception):
                            pipe.close()
                with contextlib.suppress(Exception):
                    proc.wait(timeout=1.0)
            return -1, stdout or "", stderr or "", True
    finally:
        for pipe in (proc.stdout, proc.stderr):
            if pipe is not None:
                with contextlib.suppress(Exception):
                    pipe.close()
        _close_win_job(win_job)


def _parse_edit_blocks(text: str) -> list[tuple[str, str]] | None:
    """Parse structured <<<FILE path>>> ... <<<END>>> edit blocks."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    matches = _EDIT_BLOCK_RE.findall(normalized)
    if not matches:
        return None
    return [(path.strip(), content) for path, content in matches]


def _extract_diff_header_path(header_val: str, *, strip_prefix: str | None) -> str | None:
    """Normalize a path from a unified diff header line."""
    val = header_val.strip()
    if "\t" in val:
        val = val.split("\t", 1)[0].strip()
    if val.startswith('"') and val.endswith('"') and len(val) >= 2:
        val = val[1:-1]
    if val == "/dev/null":
        return None
    if strip_prefix and val.startswith(strip_prefix):
        return val[len(strip_prefix) :]
    return val


def _extract_unified_diff(text: str) -> tuple[str, list[str], int] | None:
    """Extract unified diff text, touched paths, and -p strip level from candidate output."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    stripped = normalized.lstrip()
    candidate_diff = ""

    if stripped.startswith(("diff --git ", "--- ")):
        candidate_diff = normalized
    else:
        fenced_diffs: list[str] = []
        for block in _FENCED_BLOCK_RE.findall(normalized):
            if "diff --git " in block or ("--- " in block and "+++ " in block):
                fenced_diffs.append(block)
        if fenced_diffs:
            candidate_diff = "\n".join(fenced_diffs)
        else:
            lines = normalized.splitlines(keepends=True)
            for idx, line in enumerate(lines):
                if line.startswith(("diff --git ", "--- ")):
                    candidate_diff = "".join(lines[idx:])
                    break

    if not candidate_diff.strip():
        return None

    lines = candidate_diff.splitlines()
    has_minus = any(line.startswith("--- ") for line in lines)
    has_plus = any(line.startswith("+++ ") for line in lines)
    hunk_prefixes = (
        "@@ ",
        "diff --git ",
        "rename from ",
        "new file mode ",
        "deleted file mode ",
    )
    has_hunk_or_git = any(line.startswith(hunk_prefixes) for line in lines)
    if not (has_minus and has_plus and has_hunk_or_git):
        return None

    uses_ab = any(
        line.startswith(("diff --git ", "--- a/", "+++ b/"))
        for line in lines
    )
    strip_level = 1 if uses_ab else 0

    touched: list[str] = []
    for line in lines:
        if line.startswith("diff --git "):
            m = _DIFF_GIT_RE.match(line)
            if m:
                for g in m.groups():
                    if g:
                        touched.append(g)
        elif line.startswith("--- "):
            p = _extract_diff_header_path(
                line[4:], strip_prefix="a/" if strip_level == 1 else None
            )
            if p is not None:
                touched.append(p)
        elif line.startswith("+++ "):
            p = _extract_diff_header_path(
                line[4:], strip_prefix="b/" if strip_level == 1 else None
            )
            if p is not None:
                touched.append(p)
        elif line.startswith("rename from "):
            touched.append(line[len("rename from ") :].strip())
        elif line.startswith("rename to "):
            touched.append(line[len("rename to ") :].strip())
        elif line.startswith("copy from "):
            touched.append(line[len("copy from ") :].strip())
        elif line.startswith("copy to "):
            touched.append(line[len("copy to ") :].strip())

    unique_touched = list(dict.fromkeys(touched))
    if not unique_touched:
        return None

    if not candidate_diff.endswith("\n"):
        candidate_diff += "\n"
    return candidate_diff, unique_touched, strip_level


def _validate_candidate_paths(
    raw_paths: list[str],
    protected_paths: tuple[str, ...],
) -> tuple[str | None, list[str], list[str]]:
    """Validate candidate paths for safety and protected_paths globs before mutation.

    Returns (invalid_reason, violated_protected_paths, normalized_paths).
    """
    normalized: list[str] = []
    violated: list[str] = []
    for raw in raw_paths:
        p = raw.strip()
        if not p:
            return "Empty file path in candidate patch.", [], []
        if "\x00" in p:
            return f"Null byte in candidate path: {p!r}", [], []
        if p.startswith(("/", "\\")) or (len(p) >= 2 and p[1] == ":" and p[0].isalpha()):
            return f"Absolute path is not allowed in candidate patch: {p}", [], []
        posix = _normalize_rel_path(p)
        parts = posix.split("/")
        if not posix or any(part in ("..", "") for part in parts):
            return f"Invalid or traversing path is not allowed in candidate patch: {p}", [], []
        if any(part.rstrip(" .").casefold() == ".git" for part in parts):
            return f"Modifying .git paths is not allowed in candidate patch: {p}", [], []
        if _matches_any_glob(posix, protected_paths):
            violated.append(posix)
            normalized.append(posix)
            continue
        if sys.platform == "win32" and any(part.endswith((".", " ")) for part in parts):
            return (
                f"Trailing dot or space path segment is not allowed on Windows: {p}",
                [],
                [],
            )
        normalized.append(posix)

    return None, sorted(set(violated)), list(dict.fromkeys(normalized))


def _compute_error_signature(
    text: str,
    *,
    workdir: Path | None = None,
) -> str:
    """Compute a stable 16-char hex SHA256 signature normalizing paths and addresses."""
    norm = text.replace("\r\n", "\n").replace("\r", "\n")
    if workdir is not None:
        variants = {
            str(workdir),
            workdir.as_posix(),
            str(workdir.resolve()),
            workdir.resolve().as_posix(),
        }
        for v in sorted(variants, key=len, reverse=True):
            if v:
                norm = norm.replace(v, "<WORKDIR>")
    norm = _WORKTREE_DIR_RE.sub("<WORKTREE>", norm)
    norm = _HEX_ADDR_RE.sub("<ADDR>", norm)
    norm = _PYTEST_DURATION_RE.sub("in <TIME>", norm)
    norm = re.sub(r"[ \t]+", " ", norm)
    norm = "\n".join(line.strip() for line in norm.splitlines() if line.strip())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]


def _extract_error_excerpt(text: str, max_chars: int = 2000) -> str:
    """Return a bounded excerpt focused on the failure tail."""
    cleaned = text.strip()
    if len(cleaned) <= max_chars:
        return cleaned
    return "...\n" + cleaned[-(max_chars - 4) :]


def _classify_command_failure(cmd: str, output: str) -> VerificationStage:
    """Classify a failing verification command into a graded VerificationStage."""
    cmd_lower = cmd.lower()
    if "SyntaxError" in output or "IndentationError" in output or "TabError" in output:
        return VerificationStage.SYNTAX_FAILED
    if "mypy" in cmd_lower or "pyright" in cmd_lower:
        return VerificationStage.TYPECHECK_FAILED
    if (
        "ImportError" in output
        or "ModuleNotFoundError" in output
        or "compileall" in cmd_lower
        or "py_compile" in cmd_lower
        or "ERROR collecting" in output
    ):
        return VerificationStage.BUILD_FAILED
    if re.search(r"Found \d+ errors? in \d+ files?", output):
        return VerificationStage.TYPECHECK_FAILED
    return VerificationStage.TESTS_FAILED


def _parse_pytest_counts(output: str) -> tuple[int, int, int, bool]:
    """Parse (passed, failed, errors, found_summary) from pytest output."""
    passed_matches = _PYTEST_PASSED_RE.findall(output)
    failed_matches = _PYTEST_FAILED_RE.findall(output)
    error_matches = _PYTEST_ERRORS_RE.findall(output)
    found = bool(passed_matches or failed_matches or error_matches)
    passed = sum(int(m) for m in passed_matches)
    failed = sum(int(m) for m in failed_matches)
    errors = sum(int(m) for m in error_matches)
    return passed, failed, errors, found


def _diff_stat_from_metadata(metadata: dict[str, Any]) -> DiffStat | None:
    raw = metadata.get("diff_stat")
    if isinstance(raw, DiffStat):
        return raw
    if isinstance(raw, dict):
        return DiffStat(
            files_changed=int(raw.get("files_changed", 0)),
            insertions=int(raw.get("insertions", 0)),
            deletions=int(raw.get("deletions", 0)),
            changed_paths=tuple(str(p) for p in raw.get("changed_paths", ())),
        )
    return None


def _hash_protected_worktree_files(
    workdir: Path,
    protected_paths: tuple[str, ...],
) -> dict[str, str]:
    """Scan workdir (ignoring .git, __pycache__, .pytest_cache) and SHA256 protected files."""
    if not protected_paths:
        return {}
    hashes: dict[str, str] = {}
    for root, dirs, files in os.walk(workdir):
        dirs[:] = [d for d in dirs if d not in _IGNORED_SCAN_DIRS]
        root_path = Path(root)
        for fname in files:
            fpath = root_path / fname
            rel = fpath.relative_to(workdir).as_posix()
            if _matches_any_glob(rel, protected_paths):
                hashes[rel] = hashlib.sha256(fpath.read_bytes()).hexdigest()
    return hashes


class CodeGitAdapter:
    """Git worktree implementation of DomainAdapter."""

    def __init__(
        self,
        *,
        worktree_root: str | Path | None = None,
        command_timeout_seconds: float = 120.0,
    ) -> None:
        if command_timeout_seconds <= 0:
            raise ValueError("command_timeout_seconds must be positive")
        self._worktree_root = Path(worktree_root) if worktree_root else None
        self._command_timeout_seconds = command_timeout_seconds

    @property
    def domain_name(self) -> str:
        return "code_git"

    @property
    def has_deterministic_tier0(self) -> bool:
        return True

    async def snapshot_initial_state(self, task: TaskSpec) -> StateRef:
        if not task.repo_path:
            raise ValueError("TaskSpec.repo_path is required for code_git domain")
        repo_path = Path(task.repo_path)
        if not repo_path.is_dir():
            raise ValueError(f"TaskSpec.repo_path is not a directory: {task.repo_path}")

        rc, out, _ = await asyncio.to_thread(
            _run_git_sync,
            ["rev-parse", "--is-inside-work-tree"],
            cwd=repo_path,
        )
        if rc != 0 or out.decode("utf-8", errors="replace").strip().lower() != "true":
            raise ValueError(
                f"TaskSpec.repo_path is not a valid git repository: {task.repo_path}"
            )

        rc_top, top_out, _ = await asyncio.to_thread(
            _run_git_sync,
            ["rev-parse", "--show-toplevel"],
            cwd=repo_path,
        )
        repo_root = (
            Path(top_out.decode("utf-8", errors="replace").strip()).resolve()
            if rc_top == 0 and top_out.strip()
            else repo_path.resolve()
        )

        rc_sha, sha_out, sha_err = await asyncio.to_thread(
            _run_git_sync,
            ["rev-parse", "--verify", f"{task.base_ref}^{{commit}}"],
            cwd=repo_root,
        )
        commit_sha = sha_out.decode("utf-8", errors="replace").strip()
        if rc_sha != 0 or not _HEX_40_RE.match(commit_sha):
            err_msg = sha_err.decode("utf-8", errors="replace").strip()
            raise ValueError(f"Unable to resolve base_ref {task.base_ref!r}: {err_msg}")

        raw_session = task.metadata.get("session_key") or task.metadata.get("session_id")
        if raw_session is not None and str(raw_session).strip():
            session_key = _sanitize_ref_component(str(raw_session), fallback="session")
        else:
            safe_task = _sanitize_ref_component(task.task_id, fallback="task")
            session_key = f"{safe_task}-{uuid4().hex[:8]}"

        root_ref = f"refs/smartllm/{session_key}/root"
        rc_ref, _, ref_err = await asyncio.to_thread(
            _run_git_sync,
            ["update-ref", root_ref, commit_sha],
            cwd=repo_root,
        )
        if rc_ref != 0:
            raise RuntimeError(
                f"Failed to create detached ref {root_ref}: "
                f"{ref_err.decode('utf-8', errors='replace').strip()}"
            )

        protected_hashes: dict[str, str] = {}
        if task.protected_paths:
            rc_ls, ls_out, ls_err = await asyncio.to_thread(
                _run_git_sync,
                ["ls-tree", "-r", "-z", "--name-only", commit_sha],
                cwd=repo_root,
            )
            if rc_ls != 0:
                raise RuntimeError(
                    f"Failed to list tree at {commit_sha}: "
                    f"{ls_err.decode('utf-8', errors='replace').strip()}"
                )
            entries = [
                chunk.decode("utf-8", errors="surrogateescape")
                for chunk in ls_out.split(b"\x00")
                if chunk
            ]
            for rel in entries:
                parts = rel.split("/")
                if any(part in _IGNORED_SCAN_DIRS for part in parts):
                    continue
                if _matches_any_glob(rel, task.protected_paths):
                    rc_cat, blob_bytes, _ = await asyncio.to_thread(
                        _run_git_sync,
                        ["cat-file", "blob", f"{commit_sha}:{rel}"],
                        cwd=repo_root,
                    )
                    if rc_cat == 0:
                        protected_hashes[rel] = hashlib.sha256(blob_bytes).hexdigest()

        return StateRef(
            ref_id=commit_sha,
            domain=self.domain_name,
            metadata={
                "repo_path": str(repo_root),
                "session_key": session_key,
                "ref_name": root_ref,
                "verify_commands": list(task.verify_commands),
                "protected_paths": list(task.protected_paths),
                "protected_hashes": protected_hashes,
            },
        )

    async def isolate_env(self, state: StateRef) -> EnvHandle:
        repo_path_raw = state.metadata.get("repo_path")
        if not repo_path_raw:
            raise ValueError("StateRef.metadata must contain 'repo_path'")
        repo_path = Path(str(repo_path_raw))
        env_id = uuid4().hex[:12]

        cleanup_parent_dir: Path | None = None
        if self._worktree_root is not None:
            self._worktree_root.mkdir(parents=True, exist_ok=True)
            workdir = self._worktree_root / f"wt-{env_id}"
        else:
            parent_dir = Path(tempfile.mkdtemp(prefix=f"smartllm-wt-{env_id}-"))
            cleanup_parent_dir = parent_dir
            workdir = parent_dir / "worktree"

        rc, _, err = await asyncio.to_thread(
            _run_git_sync,
            [
                "-c",
                "core.autocrlf=false",
                "worktree",
                "add",
                "--detach",
                str(workdir),
                state.ref_id,
            ],
            cwd=repo_path,
        )
        if rc != 0:
            _rmtree_force(workdir)
            if cleanup_parent_dir is not None:
                _rmtree_force(cleanup_parent_dir)
            raise RuntimeError(
                f"Failed to create git worktree at {state.ref_id}: "
                f"{err.decode('utf-8', errors='replace').strip()}"
            )

        meta: dict[str, Any] = {
            "repo_path": str(repo_path),
            "session_key": state.metadata.get("session_key", ""),
        }
        if cleanup_parent_dir is not None:
            meta["cleanup_parent_dir"] = str(cleanup_parent_dir)

        return EnvHandle(
            env_id=env_id,
            workdir=str(workdir),
            state_ref=state,
            metadata=meta,
        )

    async def release_env(self, env: EnvHandle) -> None:
        repo_path_raw = env.metadata.get("repo_path") or env.state_ref.metadata.get("repo_path")
        repo_path = Path(str(repo_path_raw)) if repo_path_raw else None
        workdir = Path(env.workdir)

        if repo_path is not None and repo_path.exists():
            await asyncio.to_thread(
                _run_git_sync,
                ["worktree", "remove", "--force", str(workdir)],
                cwd=repo_path,
            )

        if workdir.exists():
            await asyncio.to_thread(_rmtree_force, workdir)

        cleanup_parent_raw = env.metadata.get("cleanup_parent_dir")
        if cleanup_parent_raw:
            parent_dir = Path(str(cleanup_parent_raw))
            if parent_dir.exists():
                await asyncio.to_thread(_rmtree_force, parent_dir)

        if repo_path is not None and repo_path.exists():
            await asyncio.to_thread(
                _run_git_sync,
                ["worktree", "prune"],
                cwd=repo_path,
            )

    def _base_child_metadata(self, parent_meta: dict[str, Any]) -> dict[str, Any]:
        meta = dict(parent_meta)
        for transient_key in (
            "protected_path_violation",
            "violated_paths",
            "patch_failed",
            "patch_error",
            "diff_stat",
        ):
            meta.pop(transient_key, None)
        return meta

    async def _reset_worktree_clean(self, workdir: Path) -> None:
        await asyncio.to_thread(_run_git_sync, ["reset", "--hard"], cwd=workdir)
        await asyncio.to_thread(_run_git_sync, ["clean", "-fd"], cwd=workdir)

    async def _patch_failed_state(
        self,
        env: EnvHandle,
        error: str,
        *,
        reset_worktree: bool = True,
    ) -> StateRef:
        if reset_worktree:
            await self._reset_worktree_clean(Path(env.workdir))
        fail_meta = self._base_child_metadata(env.state_ref.metadata)
        fail_meta["patch_failed"] = True
        fail_meta["patch_error"] = error
        return StateRef(
            ref_id=env.state_ref.ref_id,
            domain=self.domain_name,
            metadata=fail_meta,
        )

    async def apply_candidate(self, env: EnvHandle, output: ModelOutput) -> StateRef:
        workdir = Path(env.workdir)
        parent_meta = env.state_ref.metadata
        protected_paths = tuple(str(p) for p in parent_meta.get("protected_paths", ()))

        raw_patch = output.patch_text if output.patch_text.strip() else output.raw_text
        if not raw_patch or not raw_patch.strip():
            return await self._patch_failed_state(
                env, "Candidate output contained an empty patch."
            )

        edit_blocks = _parse_edit_blocks(raw_patch)
        unified_diff = None if edit_blocks is not None else _extract_unified_diff(raw_patch)

        if edit_blocks is not None:
            raw_touched = [p for p, _ in edit_blocks]
        elif unified_diff is not None:
            raw_touched = unified_diff[1]
        else:
            return await self._patch_failed_state(
                env,
                "Candidate output did not contain a valid unified diff or <<<FILE>>> block.",
            )

        invalid_reason, violated, normalized_paths = _validate_candidate_paths(
            raw_touched, protected_paths
        )

        if invalid_reason is not None:
            return await self._patch_failed_state(env, invalid_reason)

        if violated:
            viol_meta = self._base_child_metadata(parent_meta)
            viol_meta["protected_path_violation"] = True
            viol_meta["violated_paths"] = violated
            viol_meta["patch_error"] = (
                f"Candidate patch violated protected_paths: {', '.join(violated)}"
            )
            return StateRef(
                ref_id=env.state_ref.ref_id,
                domain=self.domain_name,
                metadata=viol_meta,
            )

        if edit_blocks is not None:
            resolved_workdir = workdir.resolve()
            try:
                for raw_path, content in edit_blocks:
                    rel_path = _normalize_rel_path(raw_path)
                    target = (workdir / rel_path).resolve()
                    if not target.is_relative_to(resolved_workdir):
                        raise ValueError(f"Path escapes worktree: {raw_path}")
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(content.encode("utf-8"))
            except (OSError, ValueError) as exc:
                return await self._patch_failed_state(
                    env, f"Failed to write edit block: {exc}"
                )
        elif unified_diff is not None:
            diff_text, _, strip_level = unified_diff
            apply_args = ["apply", "--whitespace=nowarn"]
            if strip_level == 0:
                apply_args.append("-p0")
            apply_args.append("-")
            rc_apply, _, apply_err = await asyncio.to_thread(
                _run_git_sync,
                apply_args,
                cwd=workdir,
                input_bytes=diff_text.encode("utf-8"),
            )
            if rc_apply != 0:
                err_msg = (
                    apply_err.decode("utf-8", errors="replace").strip()
                    or "git apply failed"
                )
                return await self._patch_failed_state(env, err_msg)

        rc_add, _, add_err = await asyncio.to_thread(
            _run_git_sync,
            ["add", "-A", "--", *normalized_paths],
            cwd=workdir,
        )
        if rc_add != 0:
            err_msg = add_err.decode("utf-8", errors="replace").strip() or "git add failed"
            return await self._patch_failed_state(env, err_msg)

        rc_cached, _, _ = await asyncio.to_thread(
            _run_git_sync,
            ["diff", "--cached", "--quiet"],
            cwd=workdir,
        )
        if rc_cached == 0:
            return await self._patch_failed_state(
                env, "Candidate patch produced no changes."
            )

        rc_num, num_out, _ = await asyncio.to_thread(
            _run_git_sync,
            ["diff", "--cached", "--no-renames", "--numstat", "-z"],
            cwd=workdir,
        )
        insertions = 0
        deletions = 0
        changed_paths: list[str] = []
        if rc_num == 0:
            for rec in num_out.split(b"\x00"):
                if not rec:
                    continue
                decoded = rec.decode("utf-8", errors="replace")
                parts = decoded.split("\t", 2)
                if len(parts) == 3:
                    ins_str, del_str, cpath = parts
                    if ins_str.isdigit():
                        insertions += int(ins_str)
                    if del_str.isdigit():
                        deletions += int(del_str)
                    if cpath:
                        changed_paths.append(cpath)

        diff_stat = DiffStat(
            files_changed=len(changed_paths),
            insertions=insertions,
            deletions=deletions,
            changed_paths=tuple(changed_paths),
        )

        commit_msg = f"smartllm candidate ({output.strategy_tag or 'default'})"
        rc_commit, _, commit_err = await asyncio.to_thread(
            _run_git_sync,
            [
                "-c",
                "user.name=SmartLLM",
                "-c",
                "user.email=smartllm@local",
                "commit",
                "--no-verify",
                "-m",
                commit_msg,
            ],
            cwd=workdir,
        )
        if rc_commit != 0:
            err_msg = (
                commit_err.decode("utf-8", errors="replace").strip()
                or "git commit failed"
            )
            return await self._patch_failed_state(env, err_msg)

        rc_head, head_out, _ = await asyncio.to_thread(
            _run_git_sync,
            ["rev-parse", "HEAD"],
            cwd=workdir,
        )
        new_sha = head_out.decode("utf-8", errors="replace").strip()
        if rc_head != 0 or not _HEX_40_RE.match(new_sha):
            raise RuntimeError("Failed to resolve committed HEAD SHA in worktree")

        session_key = _sanitize_ref_component(
            str(parent_meta.get("session_key") or "session"), fallback="session"
        )
        raw_node_key = output.metadata.get("node_key") or output.metadata.get("node_id")
        node_key = (
            _sanitize_ref_component(str(raw_node_key), fallback=new_sha[:12])
            if raw_node_key is not None and str(raw_node_key).strip()
            else f"{new_sha[:12]}-{uuid4().hex[:6]}"
        )
        ref_name = f"refs/smartllm/{session_key}/{node_key}"
        rc_ref, _, ref_err = await asyncio.to_thread(
            _run_git_sync,
            ["update-ref", ref_name, new_sha],
            cwd=workdir,
        )
        if rc_ref != 0:
            raise RuntimeError(
                f"Failed to write detached ref {ref_name}: "
                f"{ref_err.decode('utf-8', errors='replace').strip()}"
            )

        child_meta = self._base_child_metadata(parent_meta)
        child_meta["session_key"] = session_key
        child_meta["node_key"] = node_key
        child_meta["ref_name"] = ref_name
        child_meta["parent_ref_id"] = env.state_ref.ref_id
        child_meta["diff_stat"] = {
            "files_changed": diff_stat.files_changed,
            "insertions": diff_stat.insertions,
            "deletions": diff_stat.deletions,
            "changed_paths": list(diff_stat.changed_paths),
        }
        if "node_id" in output.metadata:
            child_meta["node_id"] = str(output.metadata["node_id"])

        return StateRef(
            ref_id=new_sha,
            domain=self.domain_name,
            metadata=child_meta,
        )

    async def verify_deterministic(
        self, env: EnvHandle, state: StateRef
    ) -> GroundingSignal:
        meta = state.metadata
        diff_stat = _diff_stat_from_metadata(meta)
        diff_lines = diff_stat.diff_lines if diff_stat is not None else 0

        if meta.get("protected_path_violation"):
            excerpt = str(meta.get("patch_error") or "Protected path violation")
            return GroundingSignal(
                passed_all=False,
                stage_reached=VerificationStage.PATCH_FAILED,
                deterministic_score=0.0,
                error_signature=_compute_error_signature(excerpt),
                error_excerpt=excerpt,
                diff_lines=diff_lines,
                diff_stat=diff_stat,
                protected_path_violation=True,
            )

        if meta.get("patch_failed"):
            excerpt = str(meta.get("patch_error") or "Patch application failed")
            return GroundingSignal(
                passed_all=False,
                stage_reached=VerificationStage.PATCH_FAILED,
                deterministic_score=0.0,
                error_signature=_compute_error_signature(excerpt),
                error_excerpt=excerpt,
                diff_lines=diff_lines,
                diff_stat=diff_stat,
            )

        workdir = Path(env.workdir)
        protected_paths = tuple(str(p) for p in meta.get("protected_paths", ()))
        expected_hashes: dict[str, str] = {
            str(k): str(v) for k, v in dict(meta.get("protected_hashes", {})).items()
        }

        if protected_paths or expected_hashes:
            actual_hashes = await asyncio.to_thread(
                _hash_protected_worktree_files, workdir, protected_paths
            )
            added = set(actual_hashes) - set(expected_hashes)
            deleted = set(expected_hashes) - set(actual_hashes)
            modified = {
                p
                for p in (set(actual_hashes) & set(expected_hashes))
                if actual_hashes[p] != expected_hashes[p]
            }
            if added or deleted or modified:
                violated = sorted(added | deleted | modified)
                excerpt = f"Protected path integrity mismatch: {', '.join(violated)}"
                return GroundingSignal(
                    passed_all=False,
                    stage_reached=VerificationStage.PATCH_FAILED,
                    deterministic_score=0.0,
                    error_signature=_compute_error_signature(excerpt, workdir=workdir),
                    error_excerpt=excerpt,
                    diff_lines=diff_lines,
                    diff_stat=diff_stat,
                    protected_path_violation=True,
                )

        verify_commands = [str(c) for c in meta.get("verify_commands", ())]
        if not verify_commands:
            return GroundingSignal(
                passed_all=True,
                stage_reached=VerificationStage.TESTS_PASSED,
                deterministic_score=1.0,
                passed_checks=0,
                total_checks=0,
                diff_lines=diff_lines,
                diff_stat=diff_stat,
            )

        command_outputs: dict[str, str] = {}
        failing_stages: list[VerificationStage] = []
        failure_excerpts: list[str] = []
        pytest_passed_total = 0
        pytest_failed_total = 0
        pytest_errors_total = 0
        saw_pytest_summary = False
        commands_passed = 0

        for cmd in verify_commands:
            rc, stdout, stderr, timed_out = await asyncio.to_thread(
                _run_shell_sync,
                cmd,
                cwd=workdir,
                timeout=self._command_timeout_seconds,
            )
            combined = "\n".join(part for part in (stdout, stderr) if part).strip()
            command_outputs[cmd] = combined

            if timed_out:
                fallback_msg = (
                    f"Command timed out after {self._command_timeout_seconds}s: {cmd}"
                )
                excerpt = _extract_error_excerpt(combined or fallback_msg)
                total = pytest_passed_total + pytest_failed_total + pytest_errors_total
                return GroundingSignal(
                    passed_all=False,
                    stage_reached=VerificationStage.TESTS_FAILED,
                    deterministic_score=0.0,
                    passed_checks=pytest_passed_total,
                    total_checks=total,
                    error_signature=_compute_error_signature(excerpt, workdir=workdir),
                    error_excerpt=excerpt,
                    diff_lines=diff_lines,
                    diff_stat=diff_stat,
                    timed_out=True,
                    command_outputs=command_outputs,
                )

            p_cnt, f_cnt, e_cnt, found_pytest = _parse_pytest_counts(combined)
            if found_pytest:
                saw_pytest_summary = True
                pytest_passed_total += p_cnt
                pytest_failed_total += f_cnt
                pytest_errors_total += e_cnt

            if rc == 0:
                commands_passed += 1
            else:
                stage = _classify_command_failure(cmd, combined)
                failing_stages.append(stage)
                failure_excerpts.append(combined or f"Command exited with code {rc}: {cmd}")

        if saw_pytest_summary:
            passed_checks = pytest_passed_total
            total_checks = pytest_passed_total + pytest_failed_total + pytest_errors_total
        else:
            passed_checks = commands_passed
            total_checks = len(verify_commands)

        if not failing_stages:
            return GroundingSignal(
                passed_all=True,
                stage_reached=VerificationStage.TESTS_PASSED,
                deterministic_score=1.0,
                passed_checks=passed_checks,
                total_checks=total_checks,
                diff_lines=diff_lines,
                diff_stat=diff_stat,
                command_outputs=command_outputs,
            )

        worst_stage = min(failing_stages, key=lambda st: STAGE_ORDER[st])
        if worst_stage == VerificationStage.SYNTAX_FAILED:
            score = 0.1
        elif worst_stage == VerificationStage.BUILD_FAILED:
            score = 0.2
        elif worst_stage == VerificationStage.TYPECHECK_FAILED:
            score = 0.35
        else:
            if saw_pytest_summary and pytest_passed_total > 0 and total_checks > 0:
                score = round(0.4 + 0.55 * (pytest_passed_total / total_checks), 4)
            else:
                score = 0.4

        joined_failures = "\n---\n".join(failure_excerpts)
        excerpt = _extract_error_excerpt(joined_failures)
        signature = _compute_error_signature(joined_failures, workdir=workdir)

        return GroundingSignal(
            passed_all=False,
            stage_reached=worst_stage,
            deterministic_score=score,
            passed_checks=passed_checks,
            total_checks=total_checks,
            error_signature=signature,
            error_excerpt=excerpt,
            diff_lines=diff_lines,
            diff_stat=diff_stat,
            command_outputs=command_outputs,
        )

    async def run_probe(
        self, env: EnvHandle, state: StateRef, probe: ProbeInput
    ) -> ProbeResult:
        safe_id = re.sub(r"[^A-Za-z0-9_]+", "_", probe.probe_id).strip("_") or "probe"
        probe_filename = f".smartllm_probe_{safe_id}.py"

        raw_node_id = state.metadata.get("node_id") or env.metadata.get("node_id")
        if isinstance(raw_node_id, UUID):
            candidate_node_id = raw_node_id
        elif raw_node_id:
            try:
                candidate_node_id = UUID(str(raw_node_id))
            except ValueError:
                candidate_node_id = uuid5(NAMESPACE_URL, f"smartllm:{state.ref_id}")
        else:
            candidate_node_id = uuid5(NAMESPACE_URL, f"smartllm:{state.ref_id}")

        probe_env = await self.isolate_env(state)
        try:
            probe_workdir = Path(probe_env.workdir)
            probe_file = probe_workdir / probe_filename
            await asyncio.to_thread(
                probe_file.write_bytes,
                probe.payload.replace("\r\n", "\n").encode("utf-8"),
            )
            cmd = (
                probe.command.strip()
                if probe.command and probe.command.strip()
                else f'"{sys.executable}" -m pytest -q --import-mode=importlib {probe_filename}'
            )
            rc, stdout, stderr, timed_out = await asyncio.to_thread(
                _run_shell_sync,
                cmd,
                cwd=probe_workdir,
                timeout=probe.timeout_seconds,
            )
            return ProbeResult(
                probe_id=probe.probe_id,
                candidate_node_id=candidate_node_id,
                exit_code=rc,
                stdout=stdout,
                stderr=stderr,
                timed_out=timed_out,
            )
        finally:
            await self.release_env(probe_env)

    async def render_for_critic(
        self, parent: StateRef, child: StateRef, signal: GroundingSignal
    ) -> str:
        repo_path_raw = child.metadata.get("repo_path") or parent.metadata.get("repo_path")
        diff_stat_text = "(no diff stat available)"
        unified_diff_text = "(no commit diff)"

        if repo_path_raw and parent.ref_id != child.ref_id:
            repo_path = Path(str(repo_path_raw))
            if repo_path.exists():
                rc_stat, stat_out, _ = await asyncio.to_thread(
                    _run_git_sync,
                    ["diff", "--stat", parent.ref_id, child.ref_id],
                    cwd=repo_path,
                )
                if rc_stat == 0:
                    stat_decoded = stat_out.decode("utf-8", errors="replace").strip()
                    diff_stat_text = stat_decoded or "(empty diff)"

                rc_diff, diff_out, _ = await asyncio.to_thread(
                    _run_git_sync,
                    ["diff", parent.ref_id, child.ref_id],
                    cwd=repo_path,
                )
                if rc_diff == 0:
                    raw_diff = diff_out.decode("utf-8", errors="replace").strip()
                    max_diff_chars = 10_000
                    if len(raw_diff) > max_diff_chars:
                        unified_diff_text = (
                            raw_diff[:max_diff_chars] + "\n... [unified diff truncated] ..."
                        )
                    else:
                        unified_diff_text = raw_diff or "(empty diff)"

        excerpt = signal.error_excerpt
        if len(excerpt) > 2000:
            excerpt = _extract_error_excerpt(excerpt, max_chars=2000)

        sections = [
            "=== GroundingSignal Summary ===",
            f"stage_reached: {signal.stage_reached.value}",
            f"passed_all: {signal.passed_all}",
            f"deterministic_score: {signal.deterministic_score:.4f}",
            f"checks: {signal.passed_checks}/{signal.total_checks}",
            f"diff_lines: {signal.diff_lines}",
            f"protected_path_violation: {signal.protected_path_violation}",
            f"timed_out: {signal.timed_out}",
        ]
        if signal.error_signature:
            sections.append(f"error_signature: {signal.error_signature}")
        if excerpt:
            sections.append(f"error_excerpt:\n{excerpt}")

        sections.extend(
            [
                "",
                "=== git diff --stat ===",
                diff_stat_text,
                "",
                "=== git diff ===",
                unified_diff_text,
            ]
        )
        rendered = "\n".join(sections)
        max_total_chars = 16_000
        if len(rendered) > max_total_chars:
            return rendered[: max_total_chars - 30] + "\n... [output truncated] ..."
        return rendered

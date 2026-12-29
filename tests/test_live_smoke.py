"""Opt-in live smoke tests gated behind SMARTLLM_LIVE_TESTS=1."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from smartllm.adapters.code_git import CodeGitAdapter
from smartllm.providers.base import ModelClient, ModelPricing, ModelRequest
from smartllm.providers.google_genai import GoogleGenAIModelClient
from smartllm.providers.openai_compat import OpenAICompatModelClient
from smartllm.types import (
    EffortLevel,
    ModelOutput,
    Role,
    RoleSlot,
    TaskSpec,
    VerificationStage,
)

LIVE_ENABLED = os.environ.get("SMARTLLM_LIVE_TESTS") == "1"

pytestmark = pytest.mark.skipif(
    not LIVE_ENABLED,
    reason="Opt-in live smoke tests require SMARTLLM_LIVE_TESTS=1",
)


def _build_live_client() -> tuple[ModelClient, str]:
    """Return a configured live ModelClient and model name, or skip if no creds are set."""
    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if gemini_key:
        model = os.environ.get("SMARTLLM_DEFAULT_MODEL", "gemini-helium")
        pricing = ModelPricing(
            input_per_1m_usd=0.5,
            output_per_1m_usd=3.0,
            thought_per_1m_usd=3.0,
            cached_input_per_1m_usd=0.1,
        )
        return (
            GoogleGenAIModelClient(api_key=gemini_key, pricing_by_model={model: pricing}),
            model,
        )

    base_url = os.environ.get("SMARTLLM_LIVE_BASE_URL", "").strip()
    if base_url:
        model = os.environ.get("SMARTLLM_LIVE_MODEL", "qwen2.5-coder:7b")
        api_key = os.environ.get("OPENAI_API_KEY", "local-key")
        return OpenAICompatModelClient(base_url=base_url, api_key=api_key), model

    pytest.skip("Set GEMINI_API_KEY or SMARTLLM_LIVE_BASE_URL to run live smoke tests")


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    )
    return proc.stdout.strip()


async def test_live_provider_token_and_thought_normalization() -> None:
    client, model = _build_live_client()
    req = ModelRequest(
        role_slot=RoleSlot.WORKER_MODEL,
        role=Role.EXPANDER,
        model=model,
        shared_prefix="You are a concise software engineering assistant.",
        prompt="Reply with the single word: OK",
        effort=EffortLevel.LOW,
        max_output_tokens=256,
    )
    resp = await client.generate(req)
    assert resp.text.strip() != ""
    assert resp.usage.input_tokens > 0
    assert resp.usage.output_tokens > 0
    assert resp.usage.thought_tokens >= 0
    assert resp.usage.cached_tokens >= 0
    assert resp.usage.usd_cost >= 0.0
    assert resp.usage.latency_ms >= 0


async def test_live_provider_diff_apply_and_tier0_verify(tmp_path: Path) -> None:
    client, model = _build_live_client()
    repo = tmp_path / "live_repo"
    repo.mkdir()
    _git(repo, "init")
    _git(repo, "config", "user.name", "Live Smoke")
    _git(repo, "config", "user.email", "smoke@example.com")

    (repo / "math_util.py").write_text(
        "def double(n: int) -> int:\n    return n + 1\n",
        encoding="utf-8",
    )
    tests_dir = repo / "tests"
    tests_dir.mkdir()
    (tests_dir / "test_math_util.py").write_text(
        "from math_util import double\n"
        "\n"
        "def test_double() -> None:\n"
        "    assert double(5) == 10\n",
        encoding="utf-8",
    )
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "initial buggy math_util")

    req = ModelRequest(
        role_slot=RoleSlot.WORKER_MODEL,
        role=Role.EXPANDER,
        model=model,
        shared_prefix=(
            "Return ONLY a unified diff (--- a/math_util.py / +++ b/math_util.py) "
            "or a <<<FILE math_util.py>>> ... <<<END>>> block with no prose."
        ),
        prompt=(
            "Fix math_util.py so double(n) returns n * 2 instead of n + 1.\n"
            "Current math_util.py:\n"
            "def double(n: int) -> int:\n"
            "    return n + 1\n"
        ),
        effort=EffortLevel.LOW,
        max_output_tokens=512,
    )
    resp = await client.generate(req)
    assert resp.usage.input_tokens > 0

    adapter = CodeGitAdapter(worktree_root=tmp_path / "wt")
    task = TaskSpec(
        task_id="live-smoke-double",
        domain="code_git",
        prompt="Fix double(n)",
        repo_path=str(repo),
        base_ref="HEAD",
        verify_commands=(f'"{sys.executable}" -m pytest -q',),
        protected_paths=("tests/*",),
    )
    state0 = await adapter.snapshot_initial_state(task)
    env = await adapter.isolate_env(state0)
    try:
        child = await adapter.apply_candidate(env, ModelOutput(raw_text=resp.text))
        signal = await adapter.verify_deterministic(env, child)
        assert signal.protected_path_violation is False
        assert signal.stage_reached in set(VerificationStage)
    finally:
        await adapter.release_env(env)

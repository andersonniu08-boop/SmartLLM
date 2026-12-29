"""Blind Gate 2 tests for Slice 2: config, providers, embeddings, router, and budget."""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from uuid import uuid4

import httpx
import openai
import pydantic
import pytest

from smartllm.config import SmartLLMConfig, load_config, preset_config
from smartllm.core.budget import (
    BudgetController,
    IterationSignal,
    StagnationCircuitBreaker,
)
from smartllm.core.router import (
    DEFAULT_STRATEGY_TEMPLATES,
    EffortRouter,
    EscalationBlockedError,
    build_stable_prompt_prefix,
)
from smartllm.memory.models import SessionCaps
from smartllm.providers.base import (
    EmbeddingTask,
    ModelClient,
    ModelPricing,
    ModelRequest,
    RateLimitError,
)
from smartllm.providers.embeddings import (
    GoogleGenAIEmbeddingClient,
    OpenAICompatEmbeddingClient,
    l2_normalize,
)
from smartllm.providers.google_genai import (
    GoogleGenAIModelClient,
    resolve_gemini_thinking_level,
)
from smartllm.providers.openai_compat import OpenAICompatModelClient
from smartllm.types import (
    ROLE_TO_SLOT,
    EconomicMode,
    EffortLevel,
    FailureLesson,
    Role,
    RoleSlot,
    RubricCriterion,
    SessionHint,
    TaskSpec,
    UsageRecord,
    VerificationStage,
)
from tests.fakes import MockModelClient

# ---------------------------------------------------------------------------
# 1. Config & Presets
# ---------------------------------------------------------------------------


def test_presets_and_effective_max_concurrency() -> None:
    flash = preset_config("flash_effort_split")
    assert isinstance(flash, SmartLLMConfig)
    assert flash.session.mode == EconomicMode.METERED_API
    assert flash.models.worker_model.model == "gemini-helium"
    assert flash.models.worker_model.reasoning_effort == EffortLevel.LOW
    assert flash.models.worker_model.supports_temperature_with_thinking is False
    assert flash.models.critic_model.model == "gemini-helium"
    assert flash.models.critic_model.reasoning_effort == EffortLevel.HIGH
    assert flash.models.critic_model.supports_temperature_with_thinking is False
    assert flash.models.probe_model.model == "gemini-helium"
    assert flash.models.probe_model.reasoning_effort == EffortLevel.HIGH
    assert flash.models.compressor_model.model == "gemini-3.5-flash-lite"
    assert flash.models.compressor_model.reasoning_effort == EffortLevel.MINIMAL
    assert flash.models.escalate_model.model == "gemini-4-neon"
    assert flash.models.escalate_model.reasoning_effort == EffortLevel.HIGH
    assert flash.effective_max_concurrency() == flash.concurrency.max_concurrency

    hybrid = preset_config("hybrid_frontier_byok")
    assert hybrid.session.mode == EconomicMode.METERED_API
    assert hybrid.models.worker_model.model
    assert hybrid.models.escalate_model.model

    local = preset_config("overnight_local")
    assert local.session.mode == EconomicMode.OVERNIGHT_LOCAL
    assert local.models.worker_model.base_url == "http://localhost:11434/v1"
    assert local.concurrency.max_concurrency == 1
    assert local.session.max_usd_budget == pytest.approx(0.0)
    assert local.session.max_wall_clock_minutes == pytest.approx(480.0)
    assert local.embeddings.dimensions == 768
    assert local.effective_max_concurrency() == 1

    # OVERNIGHT_LOCAL caps effective_max_concurrency at <= 2 even if configured higher.
    overridden = local.model_copy(
        update={"concurrency": local.concurrency.model_copy(update={"max_concurrency": 8})}
    )
    assert overridden.effective_max_concurrency() == 2

    with pytest.raises((ValueError, KeyError)):
        preset_config(cast(Any, "nonexistent_preset_xyz"))


def test_load_config_valid_missing_and_invalid(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.toml"
    with pytest.raises(FileNotFoundError):
        load_config(missing)

    valid_toml = tmp_path / "smartllm.toml"
    valid_toml.write_text(
        """
[session]
mode = "metered_api"
max_usd_budget = 3.5
max_total_tokens = 250000
max_wall_clock_minutes = 45.0
max_iterations = 20
stagnation_window_k = 3

[concurrency]
max_concurrency = 4
max_retries = 2

[models.worker_model]
provider = "google_genai"
model = "gemini-helium"
reasoning_effort = "low"

[models.critic_model]
provider = "google_genai"
model = "gemini-helium"
reasoning_effort = "high"

[models.probe_model]
provider = "google_genai"
model = "gemini-helium"
reasoning_effort = "high"

[models.compressor_model]
provider = "google_genai"
model = "gemini-3.5-flash-lite"
reasoning_effort = "minimal"

[models.escalate_model]
provider = "google_genai"
model = "gemini-4-neon"
reasoning_effort = "high"
""",
        encoding="utf-8",
    )
    cfg = load_config(valid_toml)
    assert cfg.session.mode == EconomicMode.METERED_API
    assert cfg.session.max_usd_budget == pytest.approx(3.5)
    assert cfg.concurrency.max_concurrency == 4

    invalid_toml = tmp_path / "invalid.toml"
    invalid_toml.write_text(
        """
[session]
mode = "not_a_real_mode"
max_usd_budget = -10.0
""",
        encoding="utf-8",
    )
    with pytest.raises(pydantic.ValidationError):
        load_config(invalid_toml)


# ---------------------------------------------------------------------------
# 2. OpenAI-Compatible Stateless Provider
# ---------------------------------------------------------------------------


async def test_openai_compat_stateless_temperature_reasoning_usage_and_429() -> None:
    captured_kwargs: list[dict[str, Any]] = []

    class _FakeCompletions:
        def __init__(self, responses: list[Any]) -> None:
            self._responses = list(responses)

        async def create(self, **kwargs: Any) -> Any:
            captured_kwargs.append(kwargs)
            nxt = self._responses.pop(0)
            if isinstance(nxt, BaseException):
                raise nxt
            return nxt

    msg_direct = SimpleNamespace(
        content="patch-text-1",
        reasoning_content="step-by-step reasoning",
        model_extra=None,
    )
    resp1 = SimpleNamespace(
        id="chatcmpl-1",
        choices=[SimpleNamespace(message=msg_direct)],
        usage=SimpleNamespace(
            prompt_tokens=1000,
            completion_tokens=200,
            completion_tokens_details=SimpleNamespace(reasoning_tokens=300),
            prompt_tokens_details=SimpleNamespace(cached_tokens=400),
        ),
    )
    msg_extra = SimpleNamespace(
        content="patch-text-2",
        model_extra={"reasoning_content": "extra reasoning trace"},
    )
    resp2 = SimpleNamespace(
        id="chatcmpl-2",
        choices=[SimpleNamespace(message=msg_extra)],
        usage=SimpleNamespace(
            prompt_tokens=500,
            completion_tokens=100,
            completion_tokens_details=None,
            prompt_tokens_details=None,
        ),
    )

    fake_http_req = httpx.Request("POST", "https://api.example.com/v1/chat/completions")
    fake_http_resp = httpx.Response(
        429,
        headers={"retry-after": "2.5"},
        request=fake_http_req,
    )
    oai_429 = openai.RateLimitError(
        "rate limited",
        response=cast(Any, fake_http_resp),
        body={"error": {"message": "too many requests"}},
    )

    fake_sdk = SimpleNamespace(
        chat=SimpleNamespace(completions=_FakeCompletions([resp1, resp2, oai_429]))
    )
    pricing = ModelPricing(
        input_per_1m_usd=2.0,
        output_per_1m_usd=8.0,
        thought_per_1m_usd=8.0,
        cached_input_per_1m_usd=0.5,
    )
    client = OpenAICompatModelClient(
        base_url="https://api.example.com/v1",
        api_key="test-key",
        pricing_by_model={"gpt-5-mini": pricing, "gpt-5-nano": pricing},
        supports_temperature_with_thinking=False,
        async_client=fake_sdk,
    )

    req1 = ModelRequest(
        role_slot=RoleSlot.WORKER_MODEL,
        role=Role.EXPANDER,
        model="gpt-5-mini",
        shared_prefix="SHARED PREFIX",
        prompt="USER PROMPT",
        system_instruction="SYSTEM INST",
        effort=EffortLevel.HIGH,
        temperature=0.7,  # Must be omitted because supports_temperature_with_thinking=False
        seed=42,
        max_output_tokens=2048,
    )
    out1 = await client.generate(req1)
    assert out1.text == "patch-text-1"
    assert out1.reasoning_content == "step-by-step reasoning"
    assert out1.usage.input_tokens == 1000
    assert out1.usage.output_tokens == 200
    assert out1.usage.thought_tokens == 300
    assert out1.usage.cached_tokens == 400
    assert out1.usage.latency_ms >= 0
    expected_usd = pricing.estimate_usd(
        input_tokens=1000, output_tokens=200, thought_tokens=300, cached_tokens=400
    )
    assert out1.usage.usd_cost == pytest.approx(expected_usd)

    kw1 = captured_kwargs[0]
    assert "temperature" not in kw1
    assert kw1["reasoning_effort"] == "high"
    assert kw1["seed"] == 42
    assert kw1["max_tokens"] == 2048
    assert kw1["messages"] == [
        {"role": "system", "content": "SYSTEM INST"},
        {"role": "user", "content": req1.assembled_prompt()},
    ]

    # Second call: effort=None with temperature set -> temperature should be passed;
    # missing token details default to 0; reasoning_content extracted from model_extra.
    req2 = ModelRequest(
        role_slot=RoleSlot.COMPRESSOR_MODEL,
        role=Role.COMPRESSOR,
        model="gpt-5-nano",
        prompt="compress this",
        effort=None,
        temperature=0.2,
    )
    out2 = await client.generate(req2)
    assert out2.text == "patch-text-2"
    assert out2.reasoning_content == "extra reasoning trace"
    assert out2.usage.thought_tokens == 0
    assert out2.usage.cached_tokens == 0
    assert captured_kwargs[1]["temperature"] == pytest.approx(0.2)
    assert "reasoning_effort" not in captured_kwargs[1]

    # Third call: HTTP 429 mapped to RateLimitError preserving retry_after_seconds.
    with pytest.raises(RateLimitError) as exc_info:
        await client.generate(req1)
    assert exc_info.value.retry_after_seconds == pytest.approx(2.5)

    # Fourth check: supports_temperature_with_thinking=True preserves temperature with effort.
    captured_temp_kwargs: list[dict[str, Any]] = []

    class _TempCompletions:
        async def create(self, **kwargs: Any) -> Any:
            captured_temp_kwargs.append(kwargs)
            return resp1

    temp_client = OpenAICompatModelClient(
        base_url="https://api.example.com/v1",
        api_key="test-key",
        pricing_by_model={"gpt-5-mini": pricing},
        supports_temperature_with_thinking=True,
        async_client=SimpleNamespace(chat=SimpleNamespace(completions=_TempCompletions())),
    )
    await temp_client.generate(req1)
    assert captured_temp_kwargs[0]["temperature"] == pytest.approx(0.7)


# ---------------------------------------------------------------------------
# 3. Google Gemini Interactions API Provider
# ---------------------------------------------------------------------------


def test_resolve_gemini_thinking_level() -> None:
    assert resolve_gemini_thinking_level("gemini-helium", EffortLevel.MINIMAL) == "low"
    assert resolve_gemini_thinking_level("gemini-4-neon", EffortLevel.MINIMAL) == "low"
    assert resolve_gemini_thinking_level("gemini-3.5-flash-lite", EffortLevel.MINIMAL) == "minimal"
    assert resolve_gemini_thinking_level("GEMINI-3.5-FLASH-LITE", EffortLevel.MINIMAL) == "minimal"
    assert resolve_gemini_thinking_level("gemini-helium", EffortLevel.LOW) == "low"
    assert resolve_gemini_thinking_level("gemini-helium", EffortLevel.MEDIUM) == "medium"
    assert resolve_gemini_thinking_level("gemini-helium", EffortLevel.HIGH) == "high"


async def test_google_genai_interactions_stateless_usage_and_429() -> None:
    captured_calls: list[dict[str, Any]] = []

    class _FakeInteractions:
        def __init__(self, responses: list[Any]) -> None:
            self._responses = list(responses)

        def create(self, **kwargs: Any) -> Any:
            captured_calls.append(kwargs)
            nxt = self._responses.pop(0)
            if isinstance(nxt, BaseException):
                raise nxt
            return nxt

    inter1 = SimpleNamespace(
        id="inter-1",
        output_text="gemini-answer-1",
        steps=[
            SimpleNamespace(
                type="thought",
                summary=[SimpleNamespace(type="text", text="thinking summary 1")],
            ),
            SimpleNamespace(
                type="model_output",
                content=[SimpleNamespace(type="text", text="gemini-answer-1")],
            ),
        ],
        usage=SimpleNamespace(
            total_input_tokens=800,
            total_output_tokens=120,
            total_thought_tokens=250,
            total_cached_tokens=300,
        ),
    )
    # Fallback when output_text is None/empty and usage fields are None.
    inter2 = SimpleNamespace(
        id="inter-2",
        output_text=None,
        steps=[
            SimpleNamespace(
                type="model_output",
                content=[
                    SimpleNamespace(type="text", text="part-A "),
                    SimpleNamespace(type="text", text="part-B"),
                ],
            ),
        ],
        usage=SimpleNamespace(
            total_input_tokens=100,
            total_output_tokens=20,
            total_thought_tokens=None,
            total_cached_tokens=None,
        ),
    )

    class _FakeQuotaError(RuntimeError):
        status_code = 429

    fake_sdk = SimpleNamespace(
        interactions=_FakeInteractions(
            [inter1, inter2, _FakeQuotaError("429 RESOURCE_EXHAUSTED: quota exceeded")]
        )
    )
    pricing = ModelPricing(
        input_per_1m_usd=0.5,
        output_per_1m_usd=3.0,
        thought_per_1m_usd=3.0,
        cached_input_per_1m_usd=0.1,
    )
    client = GoogleGenAIModelClient(
        api_key="fake-key",
        pricing_by_model={"gemini-helium": pricing, "gemini-3.5-flash-lite": pricing},
        client=fake_sdk,
    )

    req1 = ModelRequest(
        role_slot=RoleSlot.WORKER_MODEL,
        role=Role.EXPANDER,
        model="gemini-helium",
        shared_prefix="STABLE PREFIX",
        prompt="SOLVE TASK",
        effort=EffortLevel.MINIMAL,  # Must map to "low" for gemini-helium
        temperature=0.8,  # Must be omitted when effort is not None
        seed=7,
        max_output_tokens=4096,
    )
    resp1 = await client.generate(req1)
    assert resp1.text == "gemini-answer-1"
    assert resp1.provider_interaction_id == "inter-1"
    assert resp1.usage.input_tokens == 800
    assert resp1.usage.output_tokens == 120
    assert resp1.usage.thought_tokens == 250
    assert resp1.usage.cached_tokens == 300
    assert resp1.usage.latency_ms >= 0
    assert resp1.usage.usd_cost == pytest.approx(
        pricing.estimate_usd(
            input_tokens=800, output_tokens=120, thought_tokens=250, cached_tokens=300
        )
    )

    call1 = captured_calls[0]
    assert call1["store"] is False
    assert call1["model"] == "gemini-helium"
    assert call1["input"] == req1.assembled_prompt()
    gen_cfg = call1["generation_config"]
    if isinstance(gen_cfg, dict):
        assert gen_cfg["thinking_level"] == "low"
        assert gen_cfg["max_output_tokens"] == 4096
        assert gen_cfg["seed"] == 7
        assert "temperature" not in gen_cfg
    else:
        assert getattr(gen_cfg, "thinking_level", None) == "low"
        assert getattr(gen_cfg, "max_output_tokens", None) == 4096
        assert getattr(gen_cfg, "seed", None) == 7
        assert getattr(gen_cfg, "temperature", None) is None

    # Second call: fallback text concatenation + None token normalization.
    req2 = ModelRequest(
        role_slot=RoleSlot.COMPRESSOR_MODEL,
        role=Role.COMPRESSOR,
        model="gemini-3.5-flash-lite",
        prompt="summarize",
        effort=EffortLevel.MINIMAL,
    )
    resp2 = await client.generate(req2)
    assert "part-A" in resp2.text and "part-B" in resp2.text
    assert resp2.usage.thought_tokens == 0
    assert resp2.usage.cached_tokens == 0
    gen_cfg2 = captured_calls[1]["generation_config"]
    thinking2 = (
        gen_cfg2["thinking_level"]
        if isinstance(gen_cfg2, dict)
        else getattr(gen_cfg2, "thinking_level", None)
    )
    assert thinking2 == "minimal"

    # Third call: 429 / RESOURCE_EXHAUSTED -> RateLimitError.
    with pytest.raises(RateLimitError):
        await client.generate(req1)


# ---------------------------------------------------------------------------
# 4. Embeddings & L2 Normalization
# ---------------------------------------------------------------------------


def test_l2_normalize_edge_cases() -> None:
    assert l2_normalize([]) == ()
    assert l2_normalize([0.0, 0.0, 0.0]) == (0.0, 0.0, 0.0)
    unit = l2_normalize([3.0, 4.0])
    assert len(unit) == 2
    assert unit[0] == pytest.approx(0.6)
    assert unit[1] == pytest.approx(0.8)
    assert math.sqrt(sum(v * v for v in unit)) == pytest.approx(1.0)


async def test_google_and_openai_embedding_clients() -> None:
    g_calls: list[dict[str, Any]] = []

    class _FakeModels:
        def embed_content(self, **kwargs: Any) -> Any:
            g_calls.append(kwargs)
            return SimpleNamespace(embeddings=[SimpleNamespace(values=[3.0, 4.0, 0.0, 0.0])])

    g_client = GoogleGenAIEmbeddingClient(
        model="gemini-embedding-001",
        dimensions=4,
        client=SimpleNamespace(models=_FakeModels()),
    )
    vec_doc = await g_client.embed("deadlock in mutex", EmbeddingTask.DOCUMENT)
    vec_qry = await g_client.embed("mutex deadlock", EmbeddingTask.QUERY)
    assert len(vec_doc) == 4
    assert math.sqrt(sum(v * v for v in vec_doc)) == pytest.approx(1.0)
    assert len(vec_qry) == 4
    assert len(g_calls) == 2
    assert "RETRIEVAL_DOCUMENT" in str(g_calls[0]["config"])
    assert "RETRIEVAL_QUERY" in str(g_calls[1]["config"])

    o_calls: list[dict[str, Any]] = []

    class _FakeEmbeddings:
        async def create(self, **kwargs: Any) -> Any:
            o_calls.append(kwargs)
            return SimpleNamespace(data=[SimpleNamespace(embedding=[0.0, 6.0, 8.0, 0.0])])

    o_client = OpenAICompatEmbeddingClient(
        base_url="http://localhost:11434/v1",
        model="nomic-embed-text",
        dimensions=4,
        async_client=SimpleNamespace(embeddings=_FakeEmbeddings()),
    )
    o_vec = await o_client.embed("test error", EmbeddingTask.QUERY)
    assert len(o_vec) == 4
    assert math.sqrt(sum(v * v for v in o_vec)) == pytest.approx(1.0)
    assert o_vec[1] == pytest.approx(0.6)
    assert o_vec[2] == pytest.approx(0.8)


# ---------------------------------------------------------------------------
# 5. EffortRouter: Prefix Stability, Orthogonal Templates, Escalation, Backoff
# ---------------------------------------------------------------------------


def test_build_stable_prompt_prefix_is_byte_identical_across_reordering() -> None:
    sid = uuid4()
    t0 = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)
    t1 = t0 + timedelta(seconds=10)
    h1 = SessionHint(session_id=sid, guidance="First hint", hint_id=uuid4(), created_at=t0)
    h1_tie = SessionHint(session_id=sid, guidance="Tie hint", hint_id=uuid4(), created_at=t0)
    h2 = SessionHint(session_id=sid, guidance="Second hint", hint_id=uuid4(), created_at=t1)

    c1 = RubricCriterion(criterion_id="a", description="Criterion A")
    c2 = RubricCriterion(criterion_id="b", description="Criterion B")

    task_a = TaskSpec(
        task_id="task-prefix",
        domain="code_git",
        prompt="Fix bug",
        protected_paths=("tests/b.py", "tests/a.py"),
        rubric_criteria=(c2, c1),
    )
    task_b = TaskSpec(
        task_id="task-prefix",
        domain="code_git",
        prompt="Fix bug",
        protected_paths=("tests/a.py", "tests/b.py"),
        rubric_criteria=(c1, c2),
    )

    p1 = build_stable_prompt_prefix(task_a, hints=[h2, h1_tie, h1])
    p2 = build_stable_prompt_prefix(task_b, hints=[h1, h1_tie, h2])
    assert p1 == p2
    assert p1.encode("utf-8") == p2.encode("utf-8")


async def test_effort_router_roles_escalation_gen_requests_backoff_and_concurrency() -> None:
    cfg = preset_config("flash_effort_split")
    caps = SessionCaps(max_usd_budget=0.10, max_total_tokens=100_000)
    budget = BudgetController(caps, mode=EconomicMode.METERED_API)

    mock_client = MockModelClient(
        fail_with_rate_limit_times=2,
        retry_after_seconds=0.05,
        delay_seconds=0.01,
    )
    clients: dict[RoleSlot, ModelClient] = {slot: mock_client for slot in RoleSlot}
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    # Configure temperature on worker_model with supports_temperature_with_thinking=False
    # so we verify build_request strips temperature when reasoning_effort is set.
    cfg_with_temp = cfg.model_copy(
        update={
            "models": cfg.models.model_copy(
                update={
                    "worker_model": cfg.models.worker_model.model_copy(
                        update={
                            "temperature": 0.9,
                            "supports_temperature_with_thinking": False,
                        }
                    )
                }
            )
        }
    )
    router = EffortRouter(
        cfg_with_temp,
        clients=clients,
        budget_controller=budget,
        sleep_fn=fake_sleep,
    )

    # Every logical Role maps to ROLE_TO_SLOT and drops temperature when thinking enabled.
    for role, expected_slot in ROLE_TO_SLOT.items():
        if role == Role.ESCALATION_WORKER:
            continue
        req = router.build_request(role, "solve it")
        assert req.role_slot == expected_slot
        assert req.temperature is None

    # Escalation blocked unless allow_escalation=True.
    with pytest.raises(EscalationBlockedError):
        router.build_request(Role.ESCALATION_WORKER, "hard bug", allow_escalation=False)

    # Escalation allowed when headroom >= 0.05.
    esc_req = router.build_request(Role.ESCALATION_WORKER, "hard bug", allow_escalation=True)
    assert esc_req.role_slot == RoleSlot.ESCALATE_MODEL

    # Exhaust escalation headroom (< $0.05 remaining) -> EscalationBlockedError.
    budget.record_usage(
        UsageRecord(
            role_slot=RoleSlot.WORKER_MODEL,
            role=Role.EXPANDER,
            provider="mock",
            model="m",
            input_tokens=10,
            output_tokens=10,
            usd_cost=0.08,
        )
    )
    with pytest.raises(EscalationBlockedError):
        router.build_request(Role.ESCALATION_WORKER, "hard bug", allow_escalation=True)

    # build_gen_requests: branch_width <= 0 raises ValueError.
    task = TaskSpec(task_id="t-gen", domain="code_git", prompt="Fix parser")
    with pytest.raises(ValueError):
        router.build_gen_requests(task, "node ctx", branch_width=0)
    with pytest.raises(ValueError):
        router.build_gen_requests(task, "node ctx", branch_width=-2)

    sid = uuid4()
    lessons = tuple(
        FailureLesson(
            session_id=sid,
            domain="code_git",
            hypothesis=f"hyp-{i}",
            error_signature=f"sig-{i}",
            root_cause_lesson=f"lesson-{i}",
            embedding_model="mock",
        )
        for i in range(4)
    )
    gen_reqs = router.build_gen_requests(
        task,
        "Current failing test output",
        branch_width=4,
        failure_lessons=lessons,
    )
    assert len(gen_reqs) == 4
    assert len(DEFAULT_STRATEGY_TEMPLATES) >= 4
    # All siblings share byte-identical shared_prefix, but have distinct prompts.
    prefixes = {r.shared_prefix for r in gen_reqs}
    assert len(prefixes) == 1
    assert len({r.prompt for r in gen_reqs}) == 4

    # Invoke retries 2 RateLimitErrors using retry_after_seconds and records usage on budget.
    resp = await router.invoke(
        Role.EXPANDER,
        gen_reqs[0].prompt,
        shared_prefix=gen_reqs[0].shared_prefix,
    )
    assert resp.text.startswith("mock-response:")
    assert sleeps == [pytest.approx(0.05), pytest.approx(0.05)]
    assert budget.snapshot().total_tokens > 10

    # Exhausting max_retries re-raises RateLimitError.
    always_429 = MockModelClient(fail_with_rate_limit_times=10, retry_after_seconds=None)
    backoff_sleeps: list[float] = []

    async def record_backoff(delay: float) -> None:
        backoff_sleeps.append(delay)

    cfg_retry = cfg.model_copy(
        update={
            "concurrency": cfg.concurrency.model_copy(
                update={"max_retries": 2, "base_backoff_seconds": 0.1, "max_backoff_seconds": 0.15}
            )
        }
    )
    retry_router = EffortRouter(
        cfg_retry,
        clients={slot: always_429 for slot in RoleSlot},
        sleep_fn=record_backoff,
    )
    with pytest.raises(RateLimitError):
        await retry_router.invoke(
            Role.EXPANDER,
            gen_reqs[0].prompt,
            shared_prefix=gen_reqs[0].shared_prefix,
        )
    assert len(backoff_sleeps) == 2
    assert backoff_sleeps[0] == pytest.approx(0.1)
    assert backoff_sleeps[1] == pytest.approx(0.15)  # Capped at max_backoff_seconds

    # OVERNIGHT_LOCAL concurrency cap <= 2 even if configured max_concurrency=6.
    local_cfg = preset_config("overnight_local")
    local_cfg = local_cfg.model_copy(
        update={"concurrency": local_cfg.concurrency.model_copy(update={"max_concurrency": 6})}
    )
    slow_mock = MockModelClient(delay_seconds=0.03)
    local_router = EffortRouter(local_cfg, clients={slot: slow_mock for slot in RoleSlot})
    batch = local_router.build_gen_requests(task, "ctx", branch_width=6)
    results = await local_router.fan_out(batch)
    assert len(results) == 6
    assert slow_mock.peak_in_flight <= 2


# ---------------------------------------------------------------------------
# 6. BudgetController & StagnationCircuitBreaker
# ---------------------------------------------------------------------------


def test_budget_controller_caps_priority_and_overnight_local_zero_usd() -> None:
    # OVERNIGHT_LOCAL with max_usd_budget == 0.0 must NOT trip usd_budget_exhausted at $0.00.
    local_caps = SessionCaps(
        max_usd_budget=0.0,
        max_total_tokens=10_000,
        max_wall_clock_minutes=480.0,
        max_iterations=100,
    )
    local_bc = BudgetController(local_caps, mode=EconomicMode.OVERNIGHT_LOCAL)
    snap = local_bc.snapshot()
    assert snap.exhausted is False
    assert snap.stop_reason is None
    assert local_bc.has_escalation_headroom() is True

    # Negative active compute or budget extension raises ValueError.
    with pytest.raises(ValueError):
        local_bc.add_active_compute_seconds(-0.1)
    with pytest.raises(ValueError):
        local_bc.extend_budget(add_usd=-1.0)
    with pytest.raises(ValueError):
        local_bc.extend_budget(add_tokens=-5)
    with pytest.raises(ValueError):
        local_bc.extend_budget(add_minutes=-1.0)
    with pytest.raises(ValueError):
        local_bc.extend_budget(add_iterations=-1)

    # Deterministic priority order: usd > token > wall_clock > iterations.
    caps = SessionCaps(
        max_usd_budget=1.0,
        max_total_tokens=1000,
        max_wall_clock_minutes=1.0,
        max_iterations=2,
    )
    bc = BudgetController(caps, mode=EconomicMode.METERED_API)
    bc.record_iteration()
    bc.record_iteration()
    assert bc.snapshot().stop_reason == "max_iterations_reached"

    bc.add_active_compute_seconds(60.0)
    assert bc.snapshot().stop_reason == "wall_clock_exhausted"

    bc.record_usage(
        UsageRecord(
            role_slot=RoleSlot.WORKER_MODEL,
            role=Role.EXPANDER,
            provider="mock",
            model="m",
            input_tokens=600,
            output_tokens=200,
            thought_tokens=200,
            usd_cost=0.5,
        )
    )
    assert bc.snapshot().stop_reason == "token_budget_exhausted"

    bc.record_usage(
        UsageRecord(
            role_slot=RoleSlot.WORKER_MODEL,
            role=Role.EXPANDER,
            provider="mock",
            model="m",
            input_tokens=10,
            output_tokens=10,
            usd_cost=0.5,
        )
    )
    assert bc.snapshot().stop_reason == "usd_budget_exhausted"
    assert bc.has_escalation_headroom() is False

    # Extending all caps un-exhausts the controller.
    bc.extend_budget(add_usd=2.0, add_tokens=5000, add_minutes=10.0, add_iterations=5)
    assert bc.snapshot().exhausted is False
    assert bc.has_escalation_headroom(min_usd_headroom=0.05) is True


def test_stagnation_circuit_breaker_progress_regression_and_reset() -> None:
    with pytest.raises(ValueError):
        StagnationCircuitBreaker(window_k=0)
    with pytest.raises(ValueError):
        StagnationCircuitBreaker(window_k=2, epsilon=-0.01)

    cb = StagnationCircuitBreaker(window_k=2, epsilon=0.02)

    # First observation establishes baseline at TESTS_FAILED, 1 passed check, score 0.50.
    s1 = cb.observe(
        IterationSignal(
            stage_reached=VerificationStage.TESTS_FAILED,
            passed_checks=1,
            best_score=0.50,
            error_signatures=("sig_assert_1",),
        )
    )
    assert s1.tripped is False
    assert s1.stagnant_iterations == 0

    # Novel error signature at a LOWER stage (SYNTAX_FAILED) MUST NOT reset stagnation!
    s2 = cb.observe(
        IterationSignal(
            stage_reached=VerificationStage.SYNTAX_FAILED,
            passed_checks=0,
            best_score=0.10,
            error_signatures=("sig_brand_new_syntax",),
        )
    )
    assert s2.stagnant_iterations == 1
    assert s2.tripped is False

    # Score delta <= epsilon (0.52 - 0.50 == 0.02) with same stage & known signature -> trips!
    s3 = cb.observe(
        IterationSignal(
            stage_reached=VerificationStage.TESTS_FAILED,
            passed_checks=1,
            best_score=0.52,
            error_signatures=("sig_assert_1",),
        )
    )
    assert s3.stagnant_iterations == 2
    assert s3.tripped is True

    # Novel error signature at >= best_stage resets stagnation.
    s4 = cb.observe(
        IterationSignal(
            stage_reached=VerificationStage.TESTS_FAILED,
            passed_checks=1,
            best_score=0.50,
            error_signatures=("sig_assert_2",),
        )
    )
    assert s4.stagnant_iterations == 0
    assert s4.tripped is False

    # Same stage with higher passed_checks resets stagnation.
    s5 = cb.observe(
        IterationSignal(
            stage_reached=VerificationStage.TESTS_FAILED,
            passed_checks=2,
            best_score=0.50,
            error_signatures=("sig_assert_2",),
        )
    )
    assert s5.stagnant_iterations == 0
    assert s5.tripped is False

    # Score improvement > epsilon resets stagnation.
    s6 = cb.observe(
        IterationSignal(
            stage_reached=VerificationStage.TESTS_FAILED,
            passed_checks=2,
            best_score=0.70,
            error_signatures=("sig_assert_2",),
        )
    )
    assert s6.stagnant_iterations == 0

    # Force stagnation then call reset(): high-water marks must be preserved.
    cb.observe(
        IterationSignal(
            stage_reached=VerificationStage.TESTS_FAILED,
            passed_checks=2,
            best_score=0.70,
            error_signatures=("sig_assert_2",),
        )
    )
    cb.observe(
        IterationSignal(
            stage_reached=VerificationStage.TESTS_FAILED,
            passed_checks=2,
            best_score=0.70,
            error_signatures=("sig_assert_2",),
        )
    )
    cb.reset()
    # Re-observing the same old high-water mark immediately increments stagnant_iterations to 1.
    after_reset = cb.observe(
        IterationSignal(
            stage_reached=VerificationStage.TESTS_FAILED,
            passed_checks=2,
            best_score=0.70,
            error_signatures=("sig_assert_2",),
        )
    )
    assert after_reset.stagnant_iterations == 1
    assert after_reset.tripped is False


def test_extract_retry_after_rejects_non_finite_values() -> None:
    """Slice 2 NIT guard: _extract_retry_after ignores NaN, inf, -inf, and negatives."""
    from smartllm.providers.openai_compat import _extract_retry_after

    for raw in ("inf", "-inf", "Infinity", "nan", "NaN", "-1.0", "not-a-number"):
        resp = SimpleNamespace(headers={"Retry-After": raw})
        assert _extract_retry_after(resp) is None

    assert _extract_retry_after(SimpleNamespace(headers={"Retry-After": "0"})) == pytest.approx(0.0)
    assert _extract_retry_after(SimpleNamespace(headers={"retry-after": "2.5"})) == pytest.approx(
        2.5
    )


def test_budget_controller_rejects_non_finite_float_inputs() -> None:
    """Slice 2 NIT guard: BudgetController rejects NaN and inf across all float entry points."""
    non_finite = (float("nan"), float("inf"), float("-inf"))

    for bad in non_finite:
        with pytest.raises(ValueError):
            BudgetController(SessionCaps(max_usd_budget=bad))
        with pytest.raises(ValueError):
            BudgetController(SessionCaps(max_wall_clock_minutes=bad))
        with pytest.raises(ValueError):
            BudgetController(SessionCaps(), initial_usd=bad)
        with pytest.raises(ValueError):
            BudgetController(SessionCaps(), initial_active_seconds=bad)

    ctrl = BudgetController(SessionCaps(max_usd_budget=1.0))
    for bad in non_finite:
        with pytest.raises(ValueError):
            ctrl.record_usage(
                UsageRecord(
                    role_slot=RoleSlot.WORKER_MODEL,
                    role=Role.EXPANDER,
                    provider="mock",
                    model="mock-model",
                    usd_cost=bad,
                )
            )
        with pytest.raises(ValueError):
            ctrl.add_active_compute_seconds(bad)
        with pytest.raises(ValueError):
            ctrl.extend_budget(add_usd=bad)
        with pytest.raises(ValueError):
            ctrl.extend_budget(add_minutes=bad)
        with pytest.raises(ValueError):
            ctrl.has_escalation_headroom(min_usd_headroom=bad)

    # Confirm valid state was never poisoned by any rejected call.
    snap = ctrl.snapshot()
    assert snap.total_usd == pytest.approx(0.0)
    assert snap.active_compute_seconds == pytest.approx(0.0)
    assert snap.exhausted is False

    # StagnationCircuitBreaker must also reject non-finite epsilon and best_score.
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            StagnationCircuitBreaker(window_k=3, epsilon=bad)
        breaker = StagnationCircuitBreaker(window_k=3)
        with pytest.raises(ValueError):
            breaker.observe(
                IterationSignal(
                    stage_reached=VerificationStage.TESTS_FAILED,
                    best_score=bad,
                )
            )

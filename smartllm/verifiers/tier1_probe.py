"""Tier 1 active probing: synthesize distinguishing inputs as Arbiter evidence."""

from __future__ import annotations

import json
import math
import re
from dataclasses import replace
from typing import Any

from smartllm.adapters.base import DomainAdapter
from smartllm.core.router import EffortRouter
from smartllm.types import ProbeEvidence, ProbeInput, ProbeResult, Role, SearchNode, UsageRecord

_FENCED_JSON_RE = re.compile(r"```json\s*([\s\S]*?)```", flags=re.IGNORECASE)
_FENCED_ANY_RE = re.compile(r"```\s*([\s\S]*?)```")


def extract_json_value(text: str, *, prefer_array: bool = False) -> Any:
    """Parse raw JSON, fenced JSON blocks, or embedded JSON objects/arrays resiliently."""
    stripped = text.strip()
    if not stripped:
        return None

    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        pass

    for pattern in (_FENCED_JSON_RE, _FENCED_ANY_RE):
        for match in pattern.finditer(stripped):
            block = match.group(1).strip()
            if not block:
                continue
            try:
                return json.loads(block)
            except json.JSONDecodeError:
                continue

    decoder = json.JSONDecoder()
    openers = ("[", "{") if prefer_array else ("{", "[")
    for opener in openers:
        start = 0
        while True:
            idx = stripped.find(opener, start)
            if idx == -1:
                break
            try:
                value, _ = decoder.raw_decode(stripped, idx)
                return value
            except json.JSONDecodeError:
                start = idx + 1
    return None


def _build_probe_prompt(
    task_prompt: str,
    candidates: list[SearchNode],
    *,
    max_probes: int,
) -> str:
    lines = [
        "Synthesize distinguishing edge-case probes to separate surviving Tier 0 candidates.",
        f"Return a JSON array of at most {max_probes} probe objects.",
        "Each object must contain:",
        '- "probe_id": short unique identifier string',
        '- "description": what edge case or invariant the probe tests',
        '- "payload": probe source/input payload string',
        '- "command": optional command string to execute the probe',
        '- "expected_behavior": optional description of expected correct behavior',
        "",
        "Task:",
        task_prompt,
        "",
        "Candidates:",
    ]
    for idx, node in enumerate(candidates, start=1):
        lines.append(
            f"- Candidate {idx} (node_id={node.node_id}, strategy={node.strategy_tag}, "
            f"ref={node.state_ref.ref_id}):"
        )
        if node.hypothesis:
            lines.append(f"  hypothesis: {node.hypothesis}")
        if node.distilled_summary:
            lines.append(f"  summary: {node.distilled_summary}")
        if node.grounding is not None:
            lines.append(
                f"  tier0: stage={node.grounding.stage_reached.value}, "
                f"score={node.grounding.deterministic_score:.3f}, "
                f"checks={node.grounding.passed_checks}/{node.grounding.total_checks}, "
                f"diff_lines={node.grounding.diff_lines}"
            )
    return "\n".join(lines)


def _parse_probes(raw_text: str, *, max_probes: int) -> list[ProbeInput]:
    parsed = extract_json_value(raw_text, prefer_array=True)
    if isinstance(parsed, dict) and isinstance(parsed.get("probes"), list):
        items = parsed["probes"]
    elif isinstance(parsed, list):
        items = parsed
    else:
        return []

    probes: list[ProbeInput] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        raw_payload = item.get("payload")
        raw_command = item.get("command")
        if not isinstance(raw_payload, str) and not (
            isinstance(raw_command, str) and raw_command.strip()
        ):
            continue
        payload = raw_payload if isinstance(raw_payload, str) else ""
        command = raw_command if isinstance(raw_command, str) else ""
        probe_id = str(item.get("probe_id") or "").strip() or f"probe_{len(probes) + 1}"
        description = str(item.get("description") or "").strip()
        expected = str(item.get("expected_behavior") or "").strip()
        raw_timeout = item.get("timeout_seconds", 30.0)
        timeout = 30.0
        if (
            isinstance(raw_timeout, (int, float))
            and not isinstance(raw_timeout, bool)
            and math.isfinite(float(raw_timeout))
            and float(raw_timeout) > 0.0
        ):
            timeout = float(raw_timeout)

        probes.append(
            ProbeInput(
                probe_id=probe_id,
                description=description,
                payload=payload,
                command=command,
                expected_behavior=expected,
                timeout_seconds=timeout,
            )
        )
        if len(probes) >= max_probes:
            break
    return probes


class ProbeVerifier:
    """Synthesizes distinguishing probes and executes surviving candidates to gather evidence.

    By design, Tier 1 probes emit `ProbeEvidence` for the Tier 2 GenRM Arbiter rather than
    acting as hard automatic filters, avoiding false rejections from buggy generated probes.
    """

    def __init__(self, router: EffortRouter, adapter: DomainAdapter) -> None:
        self._router = router
        self._adapter = adapter
        self.last_usage: list[UsageRecord] = []

    async def synthesize_probes(
        self,
        task_prompt: str,
        candidates: list[SearchNode],
        *,
        max_probes: int = 3,
        shared_prefix: str = "",
    ) -> list[ProbeInput]:
        """Prompt PROBE_SYNTHESIZER to generate up to `max_probes` distinguishing inputs."""
        self.last_usage = []
        if max_probes <= 0 or len(candidates) < 2:
            return []

        prompt = _build_probe_prompt(task_prompt, candidates, max_probes=max_probes)
        response = await self._router.invoke(
            Role.PROBE_SYNTHESIZER,
            prompt,
            shared_prefix=shared_prefix,
        )
        self.last_usage = [response.usage]
        return _parse_probes(response.text, max_probes=max_probes)

    async def gather_evidence(
        self,
        task_prompt: str,
        candidates: list[SearchNode],
        *,
        max_probes: int = 3,
        shared_prefix: str = "",
    ) -> list[ProbeEvidence]:
        """Execute synthesized probes across isolated candidate envs and return ProbeEvidence."""
        probes = await self.synthesize_probes(
            task_prompt,
            candidates,
            max_probes=max_probes,
            shared_prefix=shared_prefix,
        )
        if not probes:
            return []

        results_per_probe: list[list[ProbeResult]] = [[] for _ in probes]
        for candidate in candidates:
            env = await self._adapter.isolate_env(candidate.state_ref)
            try:
                for idx, probe in enumerate(probes):
                    result = await self._adapter.run_probe(env, candidate.state_ref, probe)
                    results_per_probe[idx].append(
                        replace(result, candidate_node_id=candidate.node_id)
                    )
            finally:
                await self._adapter.release_env(env)

        evidence: list[ProbeEvidence] = []
        for idx, probe in enumerate(probes):
            results = tuple(results_per_probe[idx])
            fingerprints = {
                (r.exit_code, r.stdout.strip(), r.stderr.strip(), r.timed_out)
                for r in results
            }
            evidence.append(
                ProbeEvidence(
                    probe=probe,
                    results=results,
                    outputs_diverge=len(fingerprints) >= 2,
                )
            )
        return evidence

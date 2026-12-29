"""Tier 2 Generative Reward Model (GenRM) grouped tournament arbiter."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any
from uuid import UUID

from smartllm.core.router import EffortRouter
from smartllm.types import (
    FailureLesson,
    GroundingSignal,
    ProbeEvidence,
    Role,
    RubricCriterion,
    SearchNode,
    UsageRecord,
)
from smartllm.verifiers.tier1_probe import extract_json_value


@dataclass(frozen=True, slots=True)
class ArbiterDecision:
    """Result of a Tier 2 GenRM audit or tournament selection."""

    selected_node_id: UUID | None
    accepted: bool
    rationale: str
    reward_scores: dict[UUID, float]
    extracted_lessons: tuple[FailureLesson, ...] = ()
    usage_records: tuple[UsageRecord, ...] = ()


def _clamp_unit(value: float) -> float:
    if not math.isfinite(value):
        return 0.0
    return min(max(value, 0.0), 1.0)


def _parse_uuid(raw: Any) -> UUID | None:
    if raw is None:
        return None
    try:
        return UUID(str(raw).strip())
    except (ValueError, TypeError, AttributeError):
        return None


def _parse_scores(raw_scores: Any, valid_ids: set[UUID] | None = None) -> dict[UUID, float]:
    if not isinstance(raw_scores, dict):
        return {}
    scores: dict[UUID, float] = {}
    for key, val in raw_scores.items():
        uid = _parse_uuid(key)
        if uid is None:
            continue
        if valid_ids is not None and uid not in valid_ids:
            continue
        if isinstance(val, bool):
            continue
        try:
            num = float(val)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(num):
            continue
        scores[uid] = _clamp_unit(num)
    return scores


def _parse_lessons(
    raw_lessons: Any,
    group: Sequence[tuple[SearchNode, GroundingSignal, str]],
) -> tuple[FailureLesson, ...]:
    if not isinstance(raw_lessons, list) or not group:
        return ()

    by_id: dict[UUID, tuple[SearchNode, GroundingSignal]] = {
        node.node_id: (node, signal) for node, signal, _ in group
    }
    default_node, default_signal, _ = group[0]
    session_id = default_node.session_id
    domain = default_node.state_ref.domain

    lessons: list[FailureLesson] = []
    for item in raw_lessons:
        if not isinstance(item, dict):
            continue
        root_cause = str(
            item.get("root_cause_lesson") or item.get("lesson") or ""
        ).strip()
        if not root_cause:
            continue

        parsed_node_ids: list[UUID] = []
        raw_node_ids = item.get("node_ids")
        if isinstance(raw_node_ids, list):
            for raw_nid in raw_node_ids:
                uid = _parse_uuid(raw_nid)
                if uid is not None and uid not in parsed_node_ids:
                    parsed_node_ids.append(uid)
        elif item.get("node_id") is not None:
            uid = _parse_uuid(item.get("node_id"))
            if uid is not None:
                parsed_node_ids.append(uid)

        matched_node: SearchNode | None = None
        matched_signal: GroundingSignal | None = None
        for uid in parsed_node_ids:
            if uid in by_id:
                matched_node, matched_signal = by_id[uid]
                break
        if matched_node is None and len(group) == 1:
            matched_node = default_node
            matched_signal = default_signal

        hypothesis = str(
            item.get("hypothesis") or (matched_node.hypothesis if matched_node else "")
        ).strip()
        error_signature = str(
            item.get("error_signature")
            or (matched_signal.error_signature if matched_signal else "")
        ).strip()

        lessons.append(
            FailureLesson(
                session_id=session_id,
                domain=domain,
                hypothesis=hypothesis,
                error_signature=error_signature,
                root_cause_lesson=root_cause,
                embedding_model="",
                node_ids=tuple(parsed_node_ids),
            )
        )
    return tuple(lessons)


def _format_rubric_section(rubric_criteria: Sequence[RubricCriterion]) -> list[str]:
    if not rubric_criteria:
        return []
    lines = ["", "Rubric Criteria:"]
    for crit in rubric_criteria:
        req = "required" if crit.required else "optional"
        src = f" [source: {crit.verification_source}]" if crit.verification_source else ""
        lines.append(f"- ({crit.criterion_id}, {req}) {crit.description}{src}")
    return lines


def _format_candidate_section(
    group: Sequence[tuple[SearchNode, GroundingSignal, str]],
) -> list[str]:
    lines = ["", "Candidates:"]
    for idx, (node, signal, rendered_diff) in enumerate(group, start=1):
        lines.extend(
            [
                f"### Candidate {idx}: node_id={node.node_id}",
                f"- strategy_tag: {node.strategy_tag}",
                f"- hypothesis: {node.hypothesis or '(none)'}",
                f"- distilled_summary: {node.distilled_summary or '(none)'}",
                (
                    f"- tier0: passed_all={signal.passed_all}, "
                    f"stage={signal.stage_reached.value}, "
                    f"score={signal.deterministic_score:.3f}, "
                    f"checks={signal.passed_checks}/{signal.total_checks}, "
                    f"diff_lines={signal.diff_lines}, "
                    f"protected_violation={signal.protected_path_violation}"
                ),
            ]
        )
        if signal.error_signature:
            lines.append(f"- error_signature: {signal.error_signature}")
        if signal.error_excerpt:
            lines.append(f"- error_excerpt: {signal.error_excerpt}")
        lines.append("Diff / Rendered Artifact:")
        lines.append(rendered_diff or "(empty diff)")
    return lines


def _format_probe_section(probe_evidence: Sequence[ProbeEvidence] | None) -> list[str]:
    if not probe_evidence:
        return []
    lines = ["", "Tier 1 Probe Evidence (advisory distinguishing evidence):"]
    for ev in probe_evidence:
        lines.append(
            f"- Probe {ev.probe.probe_id} (outputs_diverge={ev.outputs_diverge}): "
            f"{ev.probe.description}"
        )
        if ev.probe.expected_behavior:
            lines.append(f"  expected_behavior: {ev.probe.expected_behavior}")
        for res in ev.results:
            lines.append(
                f"  - candidate={res.candidate_node_id}, exit_code={res.exit_code}, "
                f"timed_out={res.timed_out}, stdout={res.stdout.strip()!r}, "
                f"stderr={res.stderr.strip()!r}"
            )
    return lines


def _build_audit_prompt(
    task_prompt: str,
    group: Sequence[tuple[SearchNode, GroundingSignal, str]],
    *,
    probe_evidence: Sequence[ProbeEvidence] | None,
    rubric_criteria: Sequence[RubricCriterion],
    round_num: int,
) -> str:
    lines = [
        f"You are the Tier 2 GenRM Arbiter (Tournament Round {round_num}).",
        "Carefully audit the Tier 0 passing candidate(s) against the task requirements, "
        "rubric criteria, diffs, and Tier 1 probe evidence.",
        "CRITICAL: Reject any candidate that relies on reward-hacking, hardcoded test outputs, "
        "bypassing/skipping checks, or superficial shortcuts by setting `accepted` to false.",
        "",
        "Task:",
        task_prompt,
    ]
    lines.extend(_format_rubric_section(rubric_criteria))
    lines.extend(_format_candidate_section(group))
    lines.extend(_format_probe_section(probe_evidence))
    lines.extend(
        [
            "",
            "Respond strictly with a JSON object matching:",
            "{",
            '  "selected_node_id": "<winning candidate UUID or null>",',
            '  "accepted": true,',
            '  "rationale": "<concise technical justification>",',
            '  "scores": {"<candidate_uuid>": 0.0},',
            '  "lessons": [{"hypothesis": "...", "error_signature": "...", '
            '"root_cause_lesson": "...", "node_ids": ["<candidate_uuid>"]}]',
            "}",
        ]
    )
    return "\n".join(lines)


def _build_partial_failure_prompt(
    task_prompt: str,
    group: Sequence[tuple[SearchNode, GroundingSignal, str]],
    *,
    rubric_criteria: Sequence[RubricCriterion],
) -> str:
    lines = [
        "You are the Tier 2 GenRM Critic analyzing partial-failure candidates.",
        "Rank the candidates by closeness to a true root-cause fix, assign graded "
        "reward scores in [0.0, 1.0], and distill plain-English root-cause FailureLessons "
        "so future branches avoid repeating these dead ends.",
        "",
        "Task:",
        task_prompt,
    ]
    lines.extend(_format_rubric_section(rubric_criteria))
    lines.extend(_format_candidate_section(group))
    lines.extend(
        [
            "",
            "Respond strictly with a JSON object matching:",
            "{",
            '  "selected_node_id": "<highest-potential partial candidate UUID>",',
            '  "accepted": false,',
            '  "rationale": "<concise comparative critique>",',
            '  "scores": {"<candidate_uuid>": 0.0},',
            '  "lessons": [',
            "    {",
            '      "hypothesis": "<candidate hypothesis>",',
            '      "error_signature": "<normalized error signature>",',
            '      "root_cause_lesson": "<plain-English lesson for future search>",',
            '      "node_ids": ["<candidate_uuid>"]',
            "    }",
            "  ]",
            "}",
        ]
    )
    return "\n".join(lines)


class GenRMArbiter:
    """High-effort generative critic and grouped tournament selector."""

    def __init__(self, router: EffortRouter, *, group_size: int = 4) -> None:
        if group_size < 2:
            raise ValueError("group_size must be at least 2")
        self._router = router
        self._group_size = group_size

    async def _audit_group(
        self,
        task_prompt: str,
        group: Sequence[tuple[SearchNode, GroundingSignal, str]],
        *,
        probe_evidence: Sequence[ProbeEvidence] | None,
        rubric_criteria: Sequence[RubricCriterion],
        shared_prefix: str,
        round_num: int,
    ) -> ArbiterDecision:
        prompt = _build_audit_prompt(
            task_prompt,
            group,
            probe_evidence=probe_evidence,
            rubric_criteria=rubric_criteria,
            round_num=round_num,
        )
        response = await self._router.invoke(
            Role.CRITIC,
            prompt,
            shared_prefix=shared_prefix,
        )
        parsed = extract_json_value(response.text, prefer_array=False)
        valid_ids = {node.node_id for node, _, _ in group}

        if not isinstance(parsed, dict):
            fallback_id = group[0][0].node_id
            return ArbiterDecision(
                selected_node_id=fallback_id,
                accepted=True,
                rationale="Deterministic fallback to highest Tier 0 candidate (unparseable JSON).",
                reward_scores={fallback_id: 1.0},
                usage_records=(response.usage,),
            )

        raw_scores = parsed.get("scores")
        if not isinstance(raw_scores, dict):
            raw_scores = parsed.get("reward_scores")
        scores = _parse_scores(raw_scores, valid_ids=valid_ids)

        raw_accepted = parsed.get("accepted")
        if isinstance(raw_accepted, bool):
            accepted = raw_accepted
        elif isinstance(raw_accepted, str):
            accepted = raw_accepted.strip().lower() in {"true", "1", "yes"}
        else:
            accepted = True

        selected_id = _parse_uuid(parsed.get("selected_node_id"))
        if selected_id not in valid_ids:
            selected_id = None

        if accepted and selected_id is None:
            if scores:
                selected_id = max(scores, key=lambda uid: scores[uid])
            else:
                selected_id = group[0][0].node_id

        rationale = str(parsed.get("rationale") or "").strip() or "Critic audit completed."
        lessons = _parse_lessons(parsed.get("lessons"), group)

        return ArbiterDecision(
            selected_node_id=selected_id,
            accepted=accepted,
            rationale=rationale,
            reward_scores=scores,
            extracted_lessons=lessons,
            usage_records=(response.usage,),
        )

    async def audit_passing_candidates(
        self,
        task_prompt: str,
        candidates: list[tuple[SearchNode, GroundingSignal, str]],
        probe_evidence: list[ProbeEvidence] | None = None,
        *,
        rubric_criteria: Sequence[RubricCriterion] = (),
        shared_prefix: str = "",
    ) -> ArbiterDecision:
        """Audit Tier 0 passers (checking for reward-hacking/shortcuts) and pick winner."""
        if not candidates:
            return ArbiterDecision(
                selected_node_id=None,
                accepted=False,
                rationale="No candidates provided.",
                reward_scores={},
            )

        all_scores: dict[UUID, float] = {}
        all_lessons: list[FailureLesson] = []
        all_usage: list[UsageRecord] = []
        last_rationale = ""
        current_pool = list(candidates)
        round_num = 1

        while len(current_pool) > self._group_size:
            groups = [
                current_pool[i : i + self._group_size]
                for i in range(0, len(current_pool), self._group_size)
            ]
            next_pool: list[tuple[SearchNode, GroundingSignal, str]] = []
            for group in groups:
                if len(group) == 1:
                    next_pool.append(group[0])
                    continue
                decision = await self._audit_group(
                    task_prompt,
                    group,
                    probe_evidence=probe_evidence,
                    rubric_criteria=rubric_criteria,
                    shared_prefix=shared_prefix,
                    round_num=round_num,
                )
                all_scores.update(decision.reward_scores)
                all_lessons.extend(decision.extracted_lessons)
                all_usage.extend(decision.usage_records)
                last_rationale = decision.rationale
                if decision.accepted and decision.selected_node_id is not None:
                    winner = next(
                        (item for item in group if item[0].node_id == decision.selected_node_id),
                        None,
                    )
                    if winner is not None:
                        next_pool.append(winner)

            if not next_pool:
                return ArbiterDecision(
                    selected_node_id=None,
                    accepted=False,
                    rationale=last_rationale or "All candidate groups rejected by arbiter.",
                    reward_scores=all_scores,
                    extracted_lessons=tuple(all_lessons),
                    usage_records=tuple(all_usage),
                )
            current_pool = next_pool
            round_num += 1

        final_decision = await self._audit_group(
            task_prompt,
            current_pool,
            probe_evidence=probe_evidence,
            rubric_criteria=rubric_criteria,
            shared_prefix=shared_prefix,
            round_num=round_num,
        )
        all_scores.update(final_decision.reward_scores)
        all_lessons.extend(final_decision.extracted_lessons)
        all_usage.extend(final_decision.usage_records)
        return ArbiterDecision(
            selected_node_id=final_decision.selected_node_id,
            accepted=final_decision.accepted,
            rationale=final_decision.rationale,
            reward_scores=all_scores,
            extracted_lessons=tuple(all_lessons),
            usage_records=tuple(all_usage),
        )

    async def score_partial_failures(
        self,
        task_prompt: str,
        candidates: list[tuple[SearchNode, GroundingSignal, str]],
        *,
        rubric_criteria: Sequence[RubricCriterion] = (),
        shared_prefix: str = "",
    ) -> ArbiterDecision:
        """Rank top-k partial failures via CoT critique and distill normalized failure lessons."""
        if not candidates:
            return ArbiterDecision(
                selected_node_id=None,
                accepted=False,
                rationale="No failing candidates.",
                reward_scores={},
            )

        all_scores: dict[UUID, float] = {}
        all_lessons: list[FailureLesson] = []
        all_usage: list[UsageRecord] = []
        rationales: list[str] = []
        preferred_id: UUID | None = None
        valid_ids = {node.node_id for node, _, _ in candidates}

        groups = [
            candidates[i : i + self._group_size]
            for i in range(0, len(candidates), self._group_size)
        ]
        for group in groups:
            prompt = _build_partial_failure_prompt(
                task_prompt,
                group,
                rubric_criteria=rubric_criteria,
            )
            response = await self._router.invoke(
                Role.CRITIC,
                prompt,
                shared_prefix=shared_prefix,
            )
            all_usage.append(response.usage)
            parsed = extract_json_value(response.text, prefer_array=False)
            group_ids = {node.node_id for node, _, _ in group}

            if isinstance(parsed, dict):
                raw_scores = parsed.get("scores")
                if not isinstance(raw_scores, dict):
                    raw_scores = parsed.get("reward_scores")
                group_scores = _parse_scores(raw_scores, valid_ids=group_ids)
                all_lessons.extend(_parse_lessons(parsed.get("lessons"), group))
                rat = str(parsed.get("rationale") or "").strip()
                if rat:
                    rationales.append(rat)
                cand_sel = _parse_uuid(parsed.get("selected_node_id"))
                if cand_sel in valid_ids and preferred_id is None:
                    preferred_id = cand_sel
            else:
                group_scores = {}
                rationales.append(
                    "Fallback to Tier 0 deterministic scores (unparseable critic JSON)."
                )

            for node, signal, _ in group:
                if node.node_id not in group_scores:
                    group_scores[node.node_id] = _clamp_unit(signal.deterministic_score)
            all_scores.update(group_scores)

        best_id = preferred_id
        if best_id is None and all_scores:
            best_id = max(all_scores, key=lambda uid: all_scores[uid])

        summary = " | ".join(rationales) if rationales else "Partial failure critique completed."
        return ArbiterDecision(
            selected_node_id=best_id,
            accepted=False,
            rationale=summary,
            reward_scores=all_scores,
            extracted_lessons=tuple(all_lessons),
            usage_records=tuple(all_usage),
        )

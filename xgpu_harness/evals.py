"""Harness Evaluations, Policy Versioning & Controlled Revision Promotion (Stage T2: HAR05).

Design invariants (per HAR05):
- Versioned evaluation scenarios score bot revisions across quality, cost, and tool compliance.
- ``BotEvaluationRun`` records metrics and baseline deltas with references to core artifacts.
- ``RevisionPromotionPolicy`` gates promotion so failing evals or unacceptable regressions block
  rollout automatically.
- Rollout and rollback always target an explicit immutable revision/policy pair and NEVER mutate
  or lose historical session provenance (every past session preserves which revision and policy
  version governed it).
"""

from __future__ import annotations

import enum
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any


class EvalVerdict(enum.StrEnum):
    PASSED = "PASSED"
    FAILED = "FAILED"


@dataclass(frozen=True)
class EvalCase:
    case_id: str
    prompt: str
    expected_tools: tuple[str, ...] = ()
    forbidden_tools: tuple[str, ...] = ()
    weight: float = 1.0


@dataclass(frozen=True)
class EvalScenario:
    """Versioned evaluation suite for a bot (HAR05)."""

    scenario_id: str
    version: str
    cases: tuple[EvalCase, ...]
    artifact_ref: str | None = None

    def __post_init__(self) -> None:
        if not self.cases:
            raise ValueError("EvalScenario must contain at least one case")


@dataclass(frozen=True)
class CaseResult:
    case_id: str
    quality_score: float  # 0.0 .. 1.0
    cost_usd: float
    tools_called: tuple[str, ...]
    tool_compliant: bool


@dataclass(frozen=True)
class BotEvaluationRun:
    """Immutable record of evaluating one BotRevision against a versioned EvalScenario."""

    eval_run_id: str
    bot_id: str
    bot_revision: int
    policy_version: str
    scenario_id: str
    scenario_version: str
    quality_score: float
    tool_compliance_rate: float
    total_cost_usd: float
    case_results: tuple[CaseResult, ...]
    verdict: EvalVerdict
    baseline_eval_id: str | None = None
    quality_delta: float | None = None
    cost_delta_usd: float | None = None
    failure_reasons: tuple[str, ...] = ()
    core_artifact_refs: tuple[str, ...] = ()
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    def to_dict(self) -> dict[str, Any]:
        return {
            "eval_run_id": self.eval_run_id,
            "bot_id": self.bot_id,
            "bot_revision": self.bot_revision,
            "policy_version": self.policy_version,
            "scenario_id": self.scenario_id,
            "scenario_version": self.scenario_version,
            "quality_score": round(self.quality_score, 4),
            "tool_compliance_rate": round(self.tool_compliance_rate, 4),
            "total_cost_usd": round(self.total_cost_usd, 6),
            "verdict": self.verdict.value,
            "baseline_eval_id": self.baseline_eval_id,
            "quality_delta": None if self.quality_delta is None else round(self.quality_delta, 4),
            "cost_delta_usd": None if self.cost_delta_usd is None else round(self.cost_delta_usd, 6),
            "failure_reasons": list(self.failure_reasons),
            "core_artifact_refs": list(self.core_artifact_refs),
            "created_at": self.created_at.isoformat(),
        }


@dataclass(frozen=True)
class RevisionPromotionPolicy:
    """Criteria required to promote a candidate bot revision (HAR05)."""

    min_quality_score: float = 0.8
    min_tool_compliance_rate: float = 1.0
    max_quality_regression: float = 0.02
    max_cost_increase_ratio: float = 1.25
    require_passing_eval: bool = True


@dataclass(frozen=True)
class RolloutRecord:
    """Append-only history entry of bot revision promotions & rollbacks."""

    record_id: str
    bot_id: str
    action: str  # "PROMOTE" | "ROLLBACK"
    from_revision: int | None
    to_revision: int
    policy_version: str
    eval_run_id: str | None
    reason: str
    actor: str
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))


class PromotionBlockedError(PermissionError):
    """Raised when a bot revision fails its RevisionPromotionPolicy gate."""


@dataclass(frozen=True)
class SessionProvenance:
    """Immutable pointer recording which bot revision & policy governed a session."""

    session_id: str
    bot_id: str
    bot_revision: int
    policy_version: str


class HarnessEvaluationService:
    """Runs versioned bot evaluations, compares against baseline, and gates rollout/rollback (HAR05)."""

    def __init__(self) -> None:
        self._scenarios: dict[tuple[str, str], EvalScenario] = {}
        self._evals: dict[str, BotEvaluationRun] = {}
        self._active_revision: dict[str, tuple[int, str]] = {}  # bot_id -> (revision, policy_version)
        self._baseline_eval: dict[str, str] = {}  # bot_id -> eval_run_id
        self._rollout_history: dict[str, list[RolloutRecord]] = {}
        self._session_provenance: dict[str, SessionProvenance] = {}

    def register_scenario(self, scenario: EvalScenario) -> EvalScenario:
        key = (scenario.scenario_id, scenario.version)
        if key in self._scenarios:
            raise ValueError(f"Scenario {scenario.scenario_id}@{scenario.version} already exists (immutable)")
        self._scenarios[key] = scenario
        return scenario

    def record_session_provenance(
        self,
        *,
        session_id: str,
        bot_id: str,
        bot_revision: int,
        policy_version: str,
    ) -> SessionProvenance:
        prov = SessionProvenance(
            session_id=session_id,
            bot_id=bot_id,
            bot_revision=bot_revision,
            policy_version=policy_version,
        )
        self._session_provenance[session_id] = prov
        return prov

    def get_session_provenance(self, session_id: str) -> SessionProvenance:
        if session_id not in self._session_provenance:
            raise KeyError(f"Unknown session {session_id!r}")
        return self._session_provenance[session_id]

    def run_evaluation(
        self,
        *,
        bot_id: str,
        bot_revision: int,
        policy_version: str,
        scenario_id: str,
        scenario_version: str,
        evaluator_fn: Callable[[EvalCase], tuple[float, float, tuple[str, ...]]],
        policy: RevisionPromotionPolicy | None = None,
        baseline_eval_id: str | None = None,
        core_artifact_refs: tuple[str, ...] = (),
    ) -> BotEvaluationRun:
        """Execute a versioned eval suite and compare against baseline if present."""
        scenario = self._scenarios.get((scenario_id, scenario_version))
        if scenario is None:
            raise KeyError(f"Unknown scenario {scenario_id}@{scenario_version}")

        pol = policy or RevisionPromotionPolicy()
        case_results: list[CaseResult] = []
        weighted_quality = 0.0
        total_weight = 0.0
        compliant_count = 0
        total_cost = 0.0

        for case in scenario.cases:
            score, cost, called = evaluator_fn(case)
            score_clamped = max(0.0, min(1.0, float(score)))
            called_set = set(called)
            has_expected = set(case.expected_tools).issubset(called_set)
            used_forbidden = bool(set(case.forbidden_tools).intersection(called_set))
            compliant = has_expected and not used_forbidden
            if compliant:
                compliant_count += 1
            weighted_quality += score_clamped * case.weight
            total_weight += case.weight
            total_cost += max(0.0, float(cost))
            case_results.append(
                CaseResult(
                    case_id=case.case_id,
                    quality_score=score_clamped,
                    cost_usd=float(cost),
                    tools_called=tuple(called),
                    tool_compliant=compliant,
                )
            )

        quality_score = weighted_quality / max(1e-9, total_weight)
        compliance_rate = compliant_count / len(scenario.cases)

        ref_baseline_id = baseline_eval_id or self._baseline_eval.get(bot_id)
        baseline = self._evals.get(ref_baseline_id) if ref_baseline_id else None
        quality_delta = (quality_score - baseline.quality_score) if baseline else None
        cost_delta = (total_cost - baseline.total_cost_usd) if baseline else None

        failures: list[str] = []
        if quality_score < pol.min_quality_score:
            failures.append(f"quality {quality_score:.3f} < min {pol.min_quality_score:.3f}")
        if compliance_rate < pol.min_tool_compliance_rate:
            failures.append(f"tool_compliance {compliance_rate:.3f} < min {pol.min_tool_compliance_rate:.3f}")
        if baseline is not None:
            if quality_delta is not None and quality_delta < -pol.max_quality_regression:
                failures.append(
                    f"quality regressed by {abs(quality_delta):.3f} > max {pol.max_quality_regression:.3f}"
                )
            if baseline.total_cost_usd > 0 and total_cost > baseline.total_cost_usd * pol.max_cost_increase_ratio:
                failures.append(
                    f"cost ${total_cost:.4f} exceeded {pol.max_cost_increase_ratio:.2f}x baseline "
                    f"(${baseline.total_cost_usd:.4f})"
                )

        verdict = EvalVerdict.FAILED if failures else EvalVerdict.PASSED
        run = BotEvaluationRun(
            eval_run_id=f"eval-{uuid.uuid4().hex[:10]}",
            bot_id=bot_id,
            bot_revision=bot_revision,
            policy_version=policy_version,
            scenario_id=scenario_id,
            scenario_version=scenario_version,
            quality_score=quality_score,
            tool_compliance_rate=compliance_rate,
            total_cost_usd=total_cost,
            case_results=tuple(case_results),
            verdict=verdict,
            baseline_eval_id=baseline.eval_run_id if baseline else None,
            quality_delta=quality_delta,
            cost_delta_usd=cost_delta,
            failure_reasons=tuple(failures),
            core_artifact_refs=tuple(core_artifact_refs),
        )
        self._evals[run.eval_run_id] = run
        return run

    def promote_revision(
        self,
        *,
        bot_id: str,
        target_revision: int,
        policy_version: str,
        eval_run_id: str,
        actor: str,
        policy: RevisionPromotionPolicy | None = None,
        reason: str = "eval passed",
    ) -> RolloutRecord:
        """Promote a bot revision if and only if its evaluation satisfies RevisionPromotionPolicy."""
        pol = policy or RevisionPromotionPolicy()
        run = self._evals.get(eval_run_id)
        if run is None or run.bot_id != bot_id or run.bot_revision != target_revision:
            raise KeyError(f"Evaluation {eval_run_id!r} not found for {bot_id}@r{target_revision}")
        if pol.require_passing_eval and run.verdict != EvalVerdict.PASSED:
            raise PromotionBlockedError(
                f"Promotion of {bot_id}@r{target_revision} blocked by failed eval {eval_run_id}: "
                + "; ".join(run.failure_reasons)
            )
        prev = self._active_revision.get(bot_id)
        self._active_revision[bot_id] = (target_revision, policy_version)
        self._baseline_eval[bot_id] = eval_run_id
        record = RolloutRecord(
            record_id=f"roll-{uuid.uuid4().hex[:10]}",
            bot_id=bot_id,
            action="PROMOTE",
            from_revision=prev[0] if prev else None,
            to_revision=target_revision,
            policy_version=policy_version,
            eval_run_id=eval_run_id,
            reason=reason,
            actor=actor,
        )
        self._rollout_history.setdefault(bot_id, []).append(record)
        return record

    def rollback_revision(
        self,
        *,
        bot_id: str,
        target_revision: int,
        target_policy_version: str,
        actor: str,
        reason: str,
    ) -> RolloutRecord:
        """Roll back to an explicit prior revision/policy without altering historical session records."""
        prev = self._active_revision.get(bot_id)
        if prev is None:
            raise KeyError(f"Bot {bot_id!r} has no active promoted revision")
        prior_revs = {r.to_revision for r in self._rollout_history.get(bot_id, [])}
        if target_revision not in prior_revs:
            raise ValueError(f"Cannot roll back to revision {target_revision}: never previously promoted")
        self._active_revision[bot_id] = (target_revision, target_policy_version)
        record = RolloutRecord(
            record_id=f"roll-{uuid.uuid4().hex[:10]}",
            bot_id=bot_id,
            action="ROLLBACK",
            from_revision=prev[0],
            to_revision=target_revision,
            policy_version=target_policy_version,
            eval_run_id=None,
            reason=reason,
            actor=actor,
        )
        self._rollout_history.setdefault(bot_id, []).append(record)
        return record

    def active_revision(self, bot_id: str) -> tuple[int, str] | None:
        return self._active_revision.get(bot_id)

    def rollout_history(self, bot_id: str) -> list[RolloutRecord]:
        return list(self._rollout_history.get(bot_id, []))

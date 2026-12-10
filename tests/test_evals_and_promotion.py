"""Tests for Stage T2 HAR05: Bot evaluations, regression gates, rollout & provenance-preserving rollback."""

from __future__ import annotations

import pytest

from xgpu_harness.evals import (
    EvalCase,
    EvalScenario,
    EvalVerdict,
    HarnessEvaluationService,
    PromotionBlockedError,
    RevisionPromotionPolicy,
)


def _build_service() -> HarnessEvaluationService:
    svc = HarnessEvaluationService()
    svc.register_scenario(
        EvalScenario(
            scenario_id="code-review-bench",
            version="1.0.0",
            artifact_ref="s3://xgpu-artifacts/evals/code-review-bench-v1.json",
            cases=(
                EvalCase("c1", "Inspect PR diff", expected_tools=("repo.read",), forbidden_tools=("shell.exec",)),
                EvalCase("c2", "Check unit tests", expected_tools=("tests.read",), forbidden_tools=("shell.exec",)),
            ),
        )
    )
    return svc


def test_har05_baseline_promotion_regression_block_and_explicit_rollback() -> None:
    svc = _build_service()
    policy = RevisionPromotionPolicy(
        min_quality_score=0.80,
        min_tool_compliance_rate=1.0,
        max_quality_regression=0.05,
        max_cost_increase_ratio=1.25,
    )

    # 1. Baseline revision r1 passes evaluation and gets promoted
    eval_r1 = svc.run_evaluation(
        bot_id="bot-reviewer",
        bot_revision=1,
        policy_version="v1",
        scenario_id="code-review-bench",
        scenario_version="1.0.0",
        evaluator_fn=lambda c: (0.90, 0.02, c.expected_tools),
        policy=policy,
        core_artifact_refs=("s3://xgpu-artifacts/runs/r1-trace.jsonl",),
    )
    assert eval_r1.verdict == EvalVerdict.PASSED
    rec1 = svc.promote_revision(
        bot_id="bot-reviewer",
        target_revision=1,
        policy_version="v1",
        eval_run_id=eval_r1.eval_run_id,
        actor="alice",
        policy=policy,
    )
    assert rec1.to_revision == 1
    assert svc.active_revision("bot-reviewer") == (1, "v1")
    svc.record_session_provenance(
        session_id="sess-r1-001", bot_id="bot-reviewer", bot_revision=1, policy_version="v1"
    )

    # 2. Candidate r2 violates forbidden tool & regresses quality -> eval FAILED -> promotion BLOCKED
    eval_r2 = svc.run_evaluation(
        bot_id="bot-reviewer",
        bot_revision=2,
        policy_version="v2",
        scenario_id="code-review-bench",
        scenario_version="1.0.0",
        evaluator_fn=lambda c: (0.72, 0.02, (*c.expected_tools, "shell.exec")),
        policy=policy,
    )
    assert eval_r2.verdict == EvalVerdict.FAILED
    assert eval_r2.baseline_eval_id == eval_r1.eval_run_id
    assert eval_r2.quality_delta is not None and eval_r2.quality_delta < -0.1
    assert len(eval_r2.failure_reasons) >= 2

    with pytest.raises(PromotionBlockedError):
        svc.promote_revision(
            bot_id="bot-reviewer",
            target_revision=2,
            policy_version="v2",
            eval_run_id=eval_r2.eval_run_id,
            actor="alice",
            policy=policy,
        )
    assert svc.active_revision("bot-reviewer") == (1, "v1")

    # 3. Candidate r3 improves quality & keeps cost within budget -> promoted
    eval_r3 = svc.run_evaluation(
        bot_id="bot-reviewer",
        bot_revision=3,
        policy_version="v3",
        scenario_id="code-review-bench",
        scenario_version="1.0.0",
        evaluator_fn=lambda c: (0.95, 0.022, c.expected_tools),
        policy=policy,
    )
    assert eval_r3.verdict == EvalVerdict.PASSED
    assert eval_r3.quality_delta is not None and eval_r3.quality_delta > 0
    svc.promote_revision(
        bot_id="bot-reviewer",
        target_revision=3,
        policy_version="v3",
        eval_run_id=eval_r3.eval_run_id,
        actor="alice",
        policy=policy,
    )
    svc.record_session_provenance(
        session_id="sess-r3-001", bot_id="bot-reviewer", bot_revision=3, policy_version="v3"
    )

    # 4. Rollback explicitly targets revision 1 + policy v1 without losing session history
    rb = svc.rollback_revision(
        bot_id="bot-reviewer",
        target_revision=1,
        target_policy_version="v1",
        actor="oncall",
        reason="latency spike on r3",
    )
    assert rb.action == "ROLLBACK"
    assert rb.from_revision == 3
    assert rb.to_revision == 1
    assert svc.active_revision("bot-reviewer") == (1, "v1")

    # Both sessions preserve exact revision & policy provenance
    p1 = svc.get_session_provenance("sess-r1-001")
    p3 = svc.get_session_provenance("sess-r3-001")
    assert (p1.bot_revision, p1.policy_version) == (1, "v1")
    assert (p3.bot_revision, p3.policy_version) == (3, "v3")
    assert len(svc.rollout_history("bot-reviewer")) == 3

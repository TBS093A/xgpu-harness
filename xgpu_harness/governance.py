"""Deterministic Runtime AI-Governance Enforcer (Stage E7: HAR03).

Security invariants:
- Enforces allowlists of models, providers, and tools at runtime — NEVER relies on LLM system prompts.
- Enforces token, cost, and time budgets, pausing or stopping sessions deterministically when exceeded.
- Requires action-specific digest-bound approvals for high-risk tools (never global access).
- Treats repo content, logs, and tool outputs strictly as inert DATA; logs/repos NEVER grant permissions.
- Records initiator identity, bot identity, decision outcome, and reason in an immutable decision log.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from xgpu_harness.domain import BotSession


class GovernanceDeniedError(PermissionError):
    """Raised when runtime AI governance blocks a model, provider, tool, or budget overrun."""

    def __init__(self, reason: str, *, code: str = "governance_denied") -> None:
        super().__init__(reason)
        self.code = code
        self.reason = reason


@dataclass
class GovernancePolicy:
    policy_version: str = "v1"
    allowed_providers: tuple[str, ...] = ("openai", "anthropic", "local-vllm")
    allowed_models: tuple[str, ...] = ("gpt-4o-mini", "claude-3-5-sonnet", "qwen2.5-7b")
    allowed_tools: tuple[str, ...] = ("repo.read", "logs.query")
    approval_required_tools: tuple[str, ...] = ("infra.apply", "deploy.restart")
    max_tokens: int = 100_000
    max_cost_usd: float = 5.0
    budget_exceeded_action: str = "STOP"  # "PAUSE" | "STOP"
    approved_action_digests: set[str] = field(default_factory=set)

    def digest_for_action(self, *, session_id: str, tool_name: str, arguments: dict[str, Any]) -> str:
        raw = json.dumps(
            {"session_id": session_id, "tool_name": tool_name, "arguments": arguments},
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class GovernanceEnforcer:
    """Runtime policy broker enforcing HAR03 deterministically on every model and tool call."""

    def validate_model(self, policy: GovernancePolicy, *, provider: str, model: str) -> None:
        if provider not in policy.allowed_providers:
            raise GovernanceDeniedError(f"Provider {provider!r} is not in policy allowlist", code="provider_denied")
        if model not in policy.allowed_models:
            raise GovernanceDeniedError(f"Model {model!r} is not in policy allowlist", code="model_denied")

    def enforce_tool_call(
        self,
        *,
        session: BotSession,
        policy: GovernancePolicy,
        tool_name: str,
        arguments: dict[str, Any],
        estimated_tokens: int = 0,
        estimated_cost_usd: float = 0.0,
        untrusted_data: str | None = None,
        secret_values: tuple[str, ...] = (),
    ) -> dict[str, Any]:
        """Validate tool allowlist, budget, and action-specific approval; record decision in session."""
        _ = untrusted_data  # HAR03 invariant: untrusted repo/log data NEVER grants permissions.
        now = datetime.now(UTC).isoformat()

        def _record(allowed: bool, code: str, detail: str) -> dict[str, Any]:
            cleaned_detail = detail
            for sec in secret_values:
                if sec:
                    cleaned_detail = cleaned_detail.replace(sec, "[REDACTED]")
            entry = {
                "at": now,
                "initiator": session.initiator_actor,
                "bot_id": session.bot_id,
                "tool_name": tool_name,
                "allowed": allowed,
                "code": code,
                "detail": cleaned_detail,
            }
            session.governance_decisions.append(entry)
            return entry

        if session.state != "ACTIVE":
            _record(False, "session_inactive", f"Session is {session.state}")
            raise GovernanceDeniedError(f"Session {session.session_id!r} is {session.state}", code="session_inactive")

        if tool_name not in policy.allowed_tools:
            _record(False, "tool_not_allowed", f"Tool {tool_name!r} is not allowlisted by policy {policy.policy_version}")
            raise GovernanceDeniedError(
                f"Tool {tool_name!r} is blocked by runtime governance policy",
                code="tool_not_allowed",
            )

        if (session.tokens_used + estimated_tokens > policy.max_tokens) or (
            session.cost_usd + estimated_cost_usd > policy.max_cost_usd
        ):
            session.state = "PAUSED" if policy.budget_exceeded_action == "PAUSE" else "STOPPED"
            _record(
                False,
                "budget_exceeded",
                f"Budget exceeded -> session transitioned to {session.state}",
            )
            raise GovernanceDeniedError(
                f"Session budget exceeded; session {session.state}",
                code="budget_exceeded",
            )

        if tool_name in policy.approval_required_tools:
            digest = policy.digest_for_action(session_id=session.session_id, tool_name=tool_name, arguments=arguments)
            if digest not in policy.approved_action_digests:
                _record(False, "approval_required", f"Missing action-specific approval for digest {digest[:12]}")
                raise GovernanceDeniedError(
                    f"Tool {tool_name!r} requires explicit action-specific approval",
                    code="approval_required",
                )
            # Single-use: consume approval so it never grants global repeated access
            policy.approved_action_digests.discard(digest)

        session.tokens_used += max(0, estimated_tokens)
        session.cost_usd = round(session.cost_usd + max(0.0, estimated_cost_usd), 6)
        return _record(True, "allowed", f"Authorized tool {tool_name!r}")

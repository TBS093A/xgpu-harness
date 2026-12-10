"""Pure domain models for BotDefinition, BotRevision, EngineDescriptor, and Deployment/Session state (HAR01, HAR07, HAR08)."""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any


class RuntimeCapability(enum.StrEnum):
    START = "start"
    STOP = "stop"
    STATUS = "status"
    HEALTH = "health"
    EVENTS = "events"
    PAUSE = "pause"
    CHECKPOINT = "checkpoint"
    EXPORT = "export"
    TOOLS = "tools"


class DeploymentState(enum.StrEnum):
    PLANNED = "PLANNED"
    RUNNING = "RUNNING"
    PAUSED = "PAUSED"
    STOPPED = "STOPPED"
    FAILED = "FAILED"


@dataclass(frozen=True)
class ApprovedArtifactRef:
    repo_url: str
    commit_sha: str
    artifact_digest: str
    adapter_version: str
    runtime_profile: str = "untrusted_workload"
    scan_status: str = "CLEAN"

    def to_dict(self) -> dict[str, Any]:
        return {
            "repo_url": self.repo_url,
            "commit_sha": self.commit_sha,
            "artifact_digest": self.artifact_digest,
            "adapter_version": self.adapter_version,
            "runtime_profile": self.runtime_profile,
            "scan_status": self.scan_status,
        }


@dataclass(frozen=True)
class EngineDescriptor:
    """Versioned trusted descriptor of a swappable runtime harness engine (HAR07, HAR09)."""

    engine_id: str
    adapter_id: str
    adapter_revision: str
    name: str
    supported_targets: tuple[str, ...]  # e.g. ("vm", "kubernetes", "bare-metal")
    required_scopes: tuple[str, ...]
    capabilities: frozenset[RuntimeCapability]
    config_schema: dict[str, Any]
    approved_artifact_ref: ApprovedArtifactRef

    def supports(self, cap: RuntimeCapability) -> bool:
        return cap in self.capabilities

    def to_dict(self) -> dict[str, Any]:
        all_caps = [c.value for c in RuntimeCapability]
        supported = sorted(c.value for c in self.capabilities)
        unsupported = sorted(c for c in all_caps if c not in supported)
        return {
            "engine_id": self.engine_id,
            "adapter_id": self.adapter_id,
            "adapter_revision": self.adapter_revision,
            "name": self.name,
            "supported_targets": list(self.supported_targets),
            "required_scopes": list(self.required_scopes),
            "capabilities": supported,
            "unsupported_capabilities": unsupported,
            "config_schema": dict(self.config_schema),
            "approved_artifact_ref": self.approved_artifact_ref.to_dict(),
        }


@dataclass(frozen=True)
class BotRevision:
    """Immutable versioned bot configuration separate from its runtime deployments & sessions (HAR01)."""

    bot_id: str
    revision: int
    project_id: int
    name: str
    provider: str  # chosen independently of harness engine (HAR07)
    model: str
    model_revision: str
    engine_id: str
    config: dict[str, Any] = field(default_factory=dict)
    tools: tuple[str, ...] = ()
    policy_version: str = "v1"
    target_site: str = "local-lab"
    target_kind: str = "vm"
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    def to_dict(self) -> dict[str, Any]:
        return {
            "bot_id": self.bot_id,
            "revision": self.revision,
            "project_id": self.project_id,
            "name": self.name,
            "provider": self.provider,
            "model": self.model,
            "model_revision": self.model_revision,
            "engine_id": self.engine_id,
            "config": dict(self.config),
            "tools": list(self.tools),
            "policy_version": self.policy_version,
            "target_site": self.target_site,
            "target_kind": self.target_kind,
            "created_at": self.created_at.isoformat(),
        }


@dataclass
class BotDeployment:
    deployment_id: str
    bot_id: str
    bot_revision: int
    project_id: int
    engine_id: str
    adapter_revision: str
    artifact_digest: str
    target_site: str
    target_kind: str
    state: DeploymentState = DeploymentState.RUNNING
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    def to_dict(self) -> dict[str, Any]:
        return {
            "deployment_id": self.deployment_id,
            "bot_id": self.bot_id,
            "bot_revision": self.bot_revision,
            "project_id": self.project_id,
            "engine_id": self.engine_id,
            "adapter_revision": self.adapter_revision,
            "artifact_digest": self.artifact_digest,
            "target_site": self.target_site,
            "target_kind": self.target_kind,
            "state": self.state.value,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
        }


@dataclass
class BotSession:
    """Session bound permanently to the engine_id/revision that created it (HAR08, HAR10)."""

    session_id: str
    deployment_id: str
    bot_id: str
    bot_revision: int
    project_id: int
    engine_id: str
    adapter_revision: str
    initiator_actor: str
    state: str = "ACTIVE"  # ACTIVE | PAUSED | STOPPED
    tokens_used: int = 0
    cost_usd: float = 0.0
    governance_decisions: list[dict[str, Any]] = field(default_factory=list)
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "deployment_id": self.deployment_id,
            "bot_id": self.bot_id,
            "bot_revision": self.bot_revision,
            "project_id": self.project_id,
            "engine_id": self.engine_id,
            "adapter_revision": self.adapter_revision,
            "initiator_actor": self.initiator_actor,
            "state": self.state,
            "tokens_used": self.tokens_used,
            "cost_usd": self.cost_usd,
            "governance_decisions": list(self.governance_decisions),
            "created_at": self.created_at.isoformat(),
        }

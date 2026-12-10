"""Application service for xgpu-harness: versioned bots, deployment lifecycle, engine switch, governance & cache (HAR01-HAR10)."""

from __future__ import annotations

import hashlib
import json
import uuid
from typing import Any

from xgpu_harness.domain import BotDeployment, BotRevision, BotSession, DeploymentState, RuntimeCapability
from xgpu_harness.engines import EngineCatalog
from xgpu_harness.governance import GovernanceEnforcer, GovernancePolicy
from xgpu_harness.ports import (
    AdmissionVerifierPort,
    CacheKey,
    CacheProviderPort,
    ExactContextCache,
    InfraEnvironmentProvider,
    UnsupportedCapabilityError,
)


class HarnessService:
    """Orchestrates BotRevisions, controlled deployments & engine switches, governance, and scoped cache."""

    def __init__(
        self,
        *,
        catalog: EngineCatalog,
        infra: InfraEnvironmentProvider,
        admission: AdmissionVerifierPort,
        cache: CacheProviderPort | None = None,
    ) -> None:
        self.catalog = catalog
        self.infra = infra
        self.admission = admission
        self.cache: CacheProviderPort = cache or ExactContextCache()
        self.governance = GovernanceEnforcer()

        self._revisions: dict[str, list[BotRevision]] = {}  # bot_id -> version history
        self._policies: dict[str, GovernancePolicy] = {}  # bot_id -> active policy
        self._deployments: dict[str, BotDeployment] = {}
        self._sessions: dict[str, BotSession] = {}

    def define_bot(
        self,
        *,
        bot_id: str,
        project_id: int,
        name: str,
        provider: str,
        model: str,
        model_revision: str,
        engine_id: str,
        target_site: str = "local-lab",
        target_kind: str = "vm",
        tools: tuple[str, ...] = ("repo.read",),
        config: dict[str, Any] | None = None,
        policy: GovernancePolicy | None = None,
    ) -> BotRevision:
        """Create a new immutable BotRevision; model/provider are chosen independently of harness engine (HAR01, HAR07)."""
        pol = policy or self._policies.get(bot_id) or GovernancePolicy()
        self.governance.validate_model(pol, provider=provider, model=model)
        self.catalog.validate_compatibility(engine_id=engine_id, target_kind=target_kind)
        self._policies[bot_id] = pol

        history = self._revisions.setdefault(bot_id, [])
        rev = BotRevision(
            bot_id=bot_id,
            revision=len(history) + 1,
            project_id=project_id,
            name=name,
            provider=provider,
            model=model,
            model_revision=model_revision,
            engine_id=engine_id,
            config=dict(config or {}),
            tools=tuple(tools),
            policy_version=pol.policy_version,
            target_site=target_site,
            target_kind=target_kind,
        )
        history.append(rev)
        return rev

    def list_bots(self, *, project_id: int | None = None) -> list[dict[str, Any]]:
        out = []
        for history in self._revisions.values():
            latest = history[-1]
            if project_id is not None and latest.project_id != project_id:
                continue
            out.append(latest.to_dict())
        return out

    def plan_deployment(
        self,
        *,
        bot_id: str,
        engine_id: str,
        project_id: int,
        target_site: str,
        target_kind: str = "vm",
        required_capabilities: tuple[RuntimeCapability, ...] = (),
    ) -> dict[str, Any]:
        """Validate target, engine capabilities, and SEC08 admission BEFORE deploying or switching engines (HAR08, HAR09)."""
        rev = self._latest_revision(bot_id, project_id)
        desc = self.catalog.validate_compatibility(
            engine_id=engine_id,
            target_kind=target_kind,
            required_capabilities=required_capabilities,
        )
        target = self.infra.verify_target(project_id=project_id, site=target_site, target_kind=target_kind)
        adm = self.admission.verify(project_id=project_id, ref=desc.approved_artifact_ref)

        active_deps = [
            d for d in self._deployments.values() if d.bot_id == bot_id and d.state == DeploymentState.RUNNING
        ]
        switching_engine = any(d.engine_id != engine_id for d in active_deps)
        return {
            "bot_id": bot_id,
            "bot_revision": rev.revision,
            "engine": desc.to_dict(),
            "target": target,
            "admission": adm,
            "switching_engine": switching_engine,
            "session_migration_supported": False if switching_engine else True,
        }

    def deploy_bot(
        self,
        *,
        bot_id: str,
        engine_id: str,
        project_id: int,
        target_site: str,
        target_kind: str = "vm",
        required_capabilities: tuple[RuntimeCapability, ...] = (),
    ) -> BotDeployment:
        """Deploy or switch a bot onto an existing verified target (HAR02, HAR08)."""
        plan = self.plan_deployment(
            bot_id=bot_id,
            engine_id=engine_id,
            project_id=project_id,
            target_site=target_site,
            target_kind=target_kind,
            required_capabilities=required_capabilities,
        )
        rev = self._latest_revision(bot_id, project_id)
        adapter = self.catalog.get_adapter(engine_id)
        desc = adapter.descriptor()

        # Controlled engine switch: cleanly stop prior active deployment without corrupting old session provenance
        if plan["switching_engine"]:
            for old in self._deployments.values():
                if old.bot_id == bot_id and old.state == DeploymentState.RUNNING:
                    self.stop_bot(deployment_id=old.deployment_id, project_id=project_id)

        dep_id = f"dep-{uuid.uuid4().hex[:10]}"
        adapter.start(deployment_id=dep_id, config=rev.config)
        dep = BotDeployment(
            deployment_id=dep_id,
            bot_id=bot_id,
            bot_revision=rev.revision,
            project_id=project_id,
            engine_id=desc.engine_id,
            adapter_revision=desc.adapter_revision,
            artifact_digest=desc.approved_artifact_ref.artifact_digest,
            target_site=target_site,
            target_kind=target_kind,
            state=DeploymentState.RUNNING,
        )
        self._deployments[dep_id] = dep
        return dep

    def stop_bot(self, *, deployment_id: str, project_id: int) -> BotDeployment:
        dep = self._require_deployment(deployment_id, project_id)
        adapter = self.catalog.get_adapter(dep.engine_id)
        adapter.stop(deployment_id=dep.deployment_id)
        dep.state = DeploymentState.STOPPED
        return dep

    def pause_bot(self, *, deployment_id: str, project_id: int) -> BotDeployment:
        """Pause deployment ONLY if the active engine supports PAUSE (rejects unsupported without side effects, HAR10)."""
        dep = self._require_deployment(deployment_id, project_id)
        adapter = self.catalog.get_adapter(dep.engine_id)
        if not adapter.descriptor().supports(RuntimeCapability.PAUSE):
            raise UnsupportedCapabilityError(f"Engine {dep.engine_id!r} does not support pause")
        adapter.pause(deployment_id=dep.deployment_id)
        dep.state = DeploymentState.PAUSED
        return dep

    def start_session(self, *, deployment_id: str, project_id: int, initiator_actor: str) -> BotSession:
        dep = self._require_deployment(deployment_id, project_id)
        if dep.state != DeploymentState.RUNNING:
            raise RuntimeError(f"Cannot start session on deployment in state {dep.state.value}")
        sess = BotSession(
            session_id=f"sess-{uuid.uuid4().hex[:10]}",
            deployment_id=dep.deployment_id,
            bot_id=dep.bot_id,
            bot_revision=dep.bot_revision,
            project_id=project_id,
            engine_id=dep.engine_id,
            adapter_revision=dep.adapter_revision,
            initiator_actor=initiator_actor,
        )
        self._sessions[sess.session_id] = sess
        return sess

    def inspect_session(self, *, session_id: str, project_id: int) -> dict[str, Any]:
        sess = self._sessions.get(session_id)
        if sess is None or sess.project_id != project_id:
            raise KeyError(f"Session {session_id!r} not found in project {project_id}")
        return sess.to_dict()

    def update_policy(
        self,
        *,
        bot_id: str,
        project_id: int,
        allowed_models: list[str] | None = None,
        allowed_tools: list[str] | None = None,
        max_cost_usd: float | None = None,
    ) -> dict[str, Any]:
        self._latest_revision(bot_id, project_id)
        pol = self._policies.setdefault(bot_id, GovernancePolicy())
        if allowed_models is not None:
            pol.allowed_models = tuple(allowed_models)
        if allowed_tools is not None:
            pol.allowed_tools = tuple(allowed_tools)
        if max_cost_usd is not None:
            pol.max_cost_usd = float(max_cost_usd)
        # Bump policy version to invalidate stale context cache entries (HAR04)
        ver_num = int(pol.policy_version.lstrip("v")) + 1 if pol.policy_version.startswith("v") else 2
        pol.policy_version = f"v{ver_num}"
        return {
            "bot_id": bot_id,
            "policy_version": pol.policy_version,
            "allowed_models": list(pol.allowed_models),
            "allowed_tools": list(pol.allowed_tools),
            "max_cost_usd": pol.max_cost_usd,
        }

    def execute_session_tool(
        self,
        *,
        session_id: str,
        project_id: int,
        tool_name: str,
        arguments: dict[str, Any],
        mutating: bool = False,
        estimated_tokens: int = 100,
        estimated_cost_usd: float = 0.01,
        untrusted_data: str | None = None,
        secret_values: tuple[str, ...] = (),
        executor_fn=None,
    ) -> dict[str, Any]:
        """Run a session tool through HAR03 GovernanceEnforcer and HAR04 ExactContextCache."""
        sess = self._sessions.get(session_id)
        if sess is None or sess.project_id != project_id:
            raise KeyError(f"Session {session_id!r} not found in project {project_id}")
        rev = self._latest_revision(sess.bot_id, project_id)
        pol = self._policies[sess.bot_id]

        decision = self.governance.enforce_tool_call(
            session=sess,
            policy=pol,
            tool_name=tool_name,
            arguments=arguments,
            estimated_tokens=estimated_tokens,
            estimated_cost_usd=estimated_cost_usd,
            untrusted_data=untrusted_data,
            secret_values=secret_values,
        )

        input_hash = hashlib.sha256(
            json.dumps({"tool": tool_name, "args": arguments}, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        cache_key = CacheKey(
            project_id=project_id,
            kind="readonly_tool",
            model_revision=rev.model_revision,
            policy_version=pol.policy_version,
            input_hash=input_hash,
        )
        if not mutating:
            cached = self.cache.get(cache_key)
            if cached is not None:
                return {"cached": True, "output": cached, "decision": decision}

        result = executor_fn(arguments) if executor_fn else {"ok": True, "tool": tool_name, "args": arguments}
        self.cache.put(cache_key, result, mutating=mutating)
        return {"cached": False, "output": result, "decision": decision}

    def _latest_revision(self, bot_id: str, project_id: int) -> BotRevision:
        history = self._revisions.get(bot_id)
        if not history or history[-1].project_id != project_id:
            raise KeyError(f"Bot {bot_id!r} not found in project {project_id}")
        return history[-1]

    def _require_deployment(self, deployment_id: str, project_id: int) -> BotDeployment:
        dep = self._deployments.get(deployment_id)
        if dep is None or dep.project_id != project_id:
            raise KeyError(f"Deployment {deployment_id!r} not found in project {project_id}")
        return dep

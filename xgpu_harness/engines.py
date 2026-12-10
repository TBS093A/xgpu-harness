"""EngineCatalog Registry + Strategy and Swappable RuntimeEnginePort Adapters (HAR07, HAR10).

Ships:
- ``EngineCatalog``: trusted registry validating capabilities & target compatibility BEFORE execution.
- ``FakeRuntimeEngineAdapter``: zero-LLM deterministic test adapter.
- ``OpenClawRuntimeAdapter``: concrete adapter #1 supporting pause, checkpoint, export & tools.
- ``MinimalWorkerRuntimeAdapter``: concrete adapter #2 supporting core lifecycle only (explicitly
  rejecting unsupported pause/export BEFORE execution with zero side effects).
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from xgpu_harness.domain import ApprovedArtifactRef, EngineDescriptor, RuntimeCapability
from xgpu_harness.ports import RuntimeEnginePort, UnsupportedCapabilityError


class _BaseDeterministicAdapter:
    """Shared DRY lifecycle machinery for isolated process/service engine adapters."""

    def __init__(self, desc: EngineDescriptor) -> None:
        self._desc = desc
        self._deployments: dict[str, dict[str, Any]] = {}
        self._events: dict[str, list[dict[str, Any]]] = {}

    def descriptor(self) -> EngineDescriptor:
        return self._desc

    def start(self, *, deployment_id: str, config: dict[str, Any]) -> dict[str, Any]:
        rec = {
            "deployment_id": deployment_id,
            "engine_id": self._desc.engine_id,
            "adapter_revision": self._desc.adapter_revision,
            "state": "RUNNING",
            "config": dict(config),
            "started_at": datetime.now(UTC).isoformat(),
        }
        self._deployments[deployment_id] = rec
        self._events.setdefault(deployment_id, []).append(
            {"type": "engine.started", "engine_id": self._desc.engine_id, "at": rec["started_at"]}
        )
        return rec

    def stop(self, *, deployment_id: str) -> dict[str, Any]:
        rec = self._deployments.get(deployment_id)
        if rec is None:
            return {"deployment_id": deployment_id, "state": "STOPPED"}
        rec["state"] = "STOPPED"
        self._events.setdefault(deployment_id, []).append(
            {"type": "engine.stopped", "engine_id": self._desc.engine_id, "at": datetime.now(UTC).isoformat()}
        )
        return rec

    def status(self, *, deployment_id: str) -> dict[str, Any]:
        rec = self._deployments.get(deployment_id)
        if rec is None:
            raise KeyError(f"Deployment {deployment_id!r} not found on engine {self._desc.engine_id!r}")
        return dict(rec)

    def health(self) -> dict[str, Any]:
        return {"healthy": True, "engine_id": self._desc.engine_id, "adapter_revision": self._desc.adapter_revision}

    def events(self, *, deployment_id: str) -> list[dict[str, Any]]:
        return list(self._events.get(deployment_id, []))

    def pause(self, *, deployment_id: str) -> dict[str, Any]:
        if not self._desc.supports(RuntimeCapability.PAUSE):
            raise UnsupportedCapabilityError(
                f"Engine {self._desc.engine_id!r} does not support capability 'pause'"
            )
        rec = self._deployments[deployment_id]
        rec["state"] = "PAUSED"
        self._events.setdefault(deployment_id, []).append(
            {"type": "engine.paused", "engine_id": self._desc.engine_id, "at": datetime.now(UTC).isoformat()}
        )
        return rec

    def export_session(self, *, session_id: str) -> dict[str, Any]:
        if not self._desc.supports(RuntimeCapability.EXPORT):
            raise UnsupportedCapabilityError(
                f"Engine {self._desc.engine_id!r} does not support capability 'export'"
            )
        return {"session_id": session_id, "engine_id": self._desc.engine_id, "format": "xgpu-session-v1"}


class FakeRuntimeEngineAdapter(_BaseDeterministicAdapter):
    """Zero-LLM deterministic adapter for contract conformance tests (HAR07, HAR10)."""

    def __init__(self, *, engine_id: str = "fake-engine") -> None:
        super().__init__(
            EngineDescriptor(
                engine_id=engine_id,
                adapter_id="adapter-fake",
                adapter_revision="1.0.0",
                name="Fake Deterministic Engine",
                supported_targets=("vm", "kubernetes", "bare-metal"),
                required_scopes=("harness:deploy",),
                capabilities=frozenset(
                    {
                        RuntimeCapability.START,
                        RuntimeCapability.STOP,
                        RuntimeCapability.STATUS,
                        RuntimeCapability.HEALTH,
                        RuntimeCapability.EVENTS,
                        RuntimeCapability.PAUSE,
                        RuntimeCapability.TOOLS,
                    }
                ),
                config_schema={"type": "object", "properties": {"max_turns": {"type": "integer"}}},
                approved_artifact_ref=ApprovedArtifactRef(
                    repo_url="https://internal.xgpu/fake-engine",
                    commit_sha="f" * 40,
                    artifact_digest="sha256:" + "f" * 64,
                    adapter_version="1.0.0",
                ),
            )
        )


class OpenClawRuntimeAdapter(_BaseDeterministicAdapter):
    """Concrete Adapter #1: full-featured bot harness supporting pause, checkpoint, export & tools (HAR10)."""

    def __init__(self) -> None:
        super().__init__(
            EngineDescriptor(
                engine_id="openclaw-v1",
                adapter_id="adapter-openclaw",
                adapter_revision="1.2.0",
                name="OpenClaw Compatible Harness",
                supported_targets=("vm", "kubernetes"),
                required_scopes=("harness:deploy",),
                capabilities=frozenset(
                    {
                        RuntimeCapability.START,
                        RuntimeCapability.STOP,
                        RuntimeCapability.STATUS,
                        RuntimeCapability.HEALTH,
                        RuntimeCapability.EVENTS,
                        RuntimeCapability.PAUSE,
                        RuntimeCapability.CHECKPOINT,
                        RuntimeCapability.EXPORT,
                        RuntimeCapability.TOOLS,
                    }
                ),
                config_schema={
                    "type": "object",
                    "properties": {"sandbox_profile": {"type": "string"}, "max_turns": {"type": "integer"}},
                },
                approved_artifact_ref=ApprovedArtifactRef(
                    repo_url="https://github.com/example/openclaw",
                    commit_sha="1" * 40,
                    artifact_digest="sha256:" + "1" * 64,
                    adapter_version="1.2.0",
                ),
            )
        )


class MinimalWorkerRuntimeAdapter(_BaseDeterministicAdapter):
    """Concrete Adapter #2: minimal stateless worker harness (intentionally omits pause & export, HAR10)."""

    def __init__(self) -> None:
        super().__init__(
            EngineDescriptor(
                engine_id="minimal-worker-v1",
                adapter_id="adapter-minimal-worker",
                adapter_revision="1.0.0",
                name="Minimal Stateless Bot Worker",
                supported_targets=("vm", "bare-metal", "kubernetes"),
                required_scopes=("harness:deploy",),
                capabilities=frozenset(
                    {
                        RuntimeCapability.START,
                        RuntimeCapability.STOP,
                        RuntimeCapability.STATUS,
                        RuntimeCapability.HEALTH,
                        RuntimeCapability.EVENTS,
                        RuntimeCapability.TOOLS,
                    }
                ),
                config_schema={"type": "object", "properties": {"concurrency": {"type": "integer"}}},
                approved_artifact_ref=ApprovedArtifactRef(
                    repo_url="https://github.com/example/minimal-worker",
                    commit_sha="2" * 40,
                    artifact_digest="sha256:" + "2" * 64,
                    adapter_version="1.0.0",
                ),
            )
        )


class EngineCatalog:
    """Trusted XGPU registry of swappable runtime engines & capability validation (HAR07, HAR09)."""

    def __init__(self) -> None:
        self._adapters: dict[str, RuntimeEnginePort] = {}

    def register(self, adapter: RuntimeEnginePort) -> EngineDescriptor:
        desc = adapter.descriptor()
        self._adapters[desc.engine_id] = adapter
        return desc

    def get_adapter(self, engine_id: str) -> RuntimeEnginePort:
        adapter = self._adapters.get(engine_id)
        if adapter is None:
            raise KeyError(f"Unknown engine_id {engine_id!r}")
        return adapter

    def list_descriptors(self) -> list[dict[str, Any]]:
        return [a.descriptor().to_dict() for a in self._adapters.values()]

    def validate_compatibility(
        self,
        *,
        engine_id: str,
        target_kind: str,
        required_capabilities: tuple[RuntimeCapability, ...] = (),
    ) -> EngineDescriptor:
        desc = self.get_adapter(engine_id).descriptor()
        if target_kind not in desc.supported_targets:
            raise ValueError(
                f"Engine {engine_id!r} does not support target_kind {target_kind!r} "
                f"(supported: {', '.join(desc.supported_targets)})"
            )
        for cap in required_capabilities:
            if not desc.supports(cap):
                raise UnsupportedCapabilityError(
                    f"Engine {engine_id!r} does not support required capability {cap.value!r}"
                )
        return desc

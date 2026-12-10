"""Clean Architecture Ports: InfraEnvironmentProvider, AdmissionVerifierPort, RuntimeEnginePort & CacheProviderPort (HAR01, HAR04, HAR07)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Protocol

from xgpu_harness.domain import ApprovedArtifactRef, EngineDescriptor


class UnsupportedCapabilityError(NotImplementedError):
    """Raised BEFORE execution when an adapter does not support a requested optional capability (HAR07, HAR10)."""


class AdmissionBlockedError(PermissionError):
    """Raised when SEC08 digest-pinned admission rejects a deployment or engine switch (HAR02, HAR08, HAR09)."""


class InfraTargetNotFoundError(PermissionError):
    """Raised when an infra target does not exist or belongs to another project (HAR01)."""


class InfraEnvironmentProvider(Protocol):
    """Port consuming xgpu-infra strictly through versioned capability contracts — NEVER DB tables or tfstate (HAR01)."""

    def verify_target(self, *, project_id: int, site: str, target_kind: str) -> dict[str, Any]: ...


class InMemoryInfraProvider:
    """Project-scoped local-lab / test adapter for InfraEnvironmentProvider."""

    def __init__(self, targets: list[dict[str, Any]] | None = None) -> None:
        self._targets: list[dict[str, Any]] = list(targets or [])

    def register_target(self, *, project_id: int, site: str, target_kind: str, online: bool = True) -> None:
        self._targets.append({"project_id": project_id, "site": site, "target_kind": target_kind, "online": online})

    def verify_target(self, *, project_id: int, site: str, target_kind: str) -> dict[str, Any]:
        for t in self._targets:
            if t["project_id"] == project_id and t["site"] == site and t["target_kind"] == target_kind:
                if not t.get("online", True):
                    raise InfraTargetNotFoundError(f"Target {site!r} ({target_kind}) is offline")
                return dict(t)
        raise InfraTargetNotFoundError(
            f"No authorized target found for project={project_id}, site={site!r}, kind={target_kind!r}"
        )


class AdmissionVerifierPort(Protocol):
    """Port verifying ApprovedArtifactRef against Core SEC08 AdmissionGate before every deploy/start/switch."""

    def verify(self, *, project_id: int, ref: ApprovedArtifactRef) -> dict[str, Any]: ...


class InMemoryAdmissionVerifier:
    """Deterministic SEC08 admission verifier for conformance tests and local lab."""

    def __init__(self) -> None:
        self._approved: set[tuple[int, str, str, str]] = set()
        self._revoked: dict[str, str] = {}

    def approve(self, *, project_id: int, ref: ApprovedArtifactRef) -> None:
        self._approved.add((project_id, ref.artifact_digest, ref.adapter_version, ref.runtime_profile))
        self._revoked.pop(ref.artifact_digest, None)

    def revoke(self, artifact_digest: str, reason: str = "CVE revoked") -> None:
        self._revoked[artifact_digest] = reason

    def verify(self, *, project_id: int, ref: ApprovedArtifactRef) -> dict[str, Any]:
        if ref.artifact_digest in self._revoked:
            raise AdmissionBlockedError(f"Artifact {ref.artifact_digest} REVOKED: {self._revoked[ref.artifact_digest]}")
        key = (project_id, ref.artifact_digest, ref.adapter_version, ref.runtime_profile)
        if key not in self._approved:
            raise AdmissionBlockedError(
                f"Artifact {ref.artifact_digest} is not APPROVED for project={project_id}, profile={ref.runtime_profile!r}"
            )
        return {"admitted": True, "artifact_digest": ref.artifact_digest}


class RuntimeEnginePort(Protocol):
    """Swappable runtime harness engine contract (HAR07, HAR10)."""

    def descriptor(self) -> EngineDescriptor: ...
    def start(self, *, deployment_id: str, config: dict[str, Any]) -> dict[str, Any]: ...
    def stop(self, *, deployment_id: str) -> dict[str, Any]: ...
    def status(self, *, deployment_id: str) -> dict[str, Any]: ...
    def health(self) -> dict[str, Any]: ...
    def events(self, *, deployment_id: str) -> list[dict[str, Any]]: ...
    def pause(self, *, deployment_id: str) -> dict[str, Any]: ...
    def export_session(self, *, session_id: str) -> dict[str, Any]: ...


@dataclass(frozen=True)
class CacheKey:
    """Tenant-, model-, policy-, and kind-partitioned exact cache key (HAR04)."""

    project_id: int
    kind: str  # "llm_response" | "readonly_tool"
    model_revision: str
    policy_version: str
    input_hash: str


class CacheProviderPort(Protocol):
    def get(self, key: CacheKey, *, now: datetime | None = None) -> Any | None: ...
    def put(self, key: CacheKey, value: Any, *, ttl_seconds: int = 300, mutating: bool = False, now: datetime | None = None) -> bool: ...
    def invalidate_project(self, project_id: int) -> int: ...


class ExactContextCache:
    """Project-isolated exact cache for LLM responses & read-only tool outputs (HAR04).

    Never crosses project boundaries, invalidates automatically when model_revision or policy_version
    changes, and unconditionally refuses to cache side-effecting (mutating) tools.
    """

    def __init__(self) -> None:
        self._store: dict[CacheKey, tuple[datetime, Any]] = {}

    def get(self, key: CacheKey, *, now: datetime | None = None) -> Any | None:
        now = now or datetime.now(UTC)
        entry = self._store.get(key)
        if entry is None:
            return None
        expires_at, value = entry
        if now >= expires_at:
            self._store.pop(key, None)
            return None
        return value

    def put(
        self,
        key: CacheKey,
        value: Any,
        *,
        ttl_seconds: int = 300,
        mutating: bool = False,
        now: datetime | None = None,
    ) -> bool:
        if mutating:
            # HAR04 invariant: side-effecting tools are NEVER cached automatically.
            return False
        now = now or datetime.now(UTC)
        self._store[key] = (now + timedelta(seconds=max(1, ttl_seconds)), value)
        return True

    def invalidate_project(self, project_id: int) -> int:
        to_delete = [k for k in self._store if k.project_id == project_id]
        for k in to_delete:
            del self._store[k]
        return len(to_delete)

"""Out-of-process FastAPI plugin service for xgpu-harness exposing /health, /manifest, /operations/execute & /capabilities (HAR06, HAR09)."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from xgpu_harness.delegation import (
    DelegationAuthError,
    extract_bearer_token,
    is_delegation_secret_required,
    require_delegation_secret_on_startup,
    resolve_delegation_secret,
    verify_delegation_token,
)
from xgpu_harness.engines import (
    EngineCatalog,
    FakeRuntimeEngineAdapter,
    MinimalWorkerRuntimeAdapter,
    OpenClawRuntimeAdapter,
    SubprocessRuntimeEngineAdapter,
)
from xgpu_harness.governance import GovernanceDeniedError
from xgpu_harness.ports import (
    AdmissionBlockedError,
    InfraTargetNotFoundError,
    InMemoryAdmissionVerifier,
    InMemoryInfraProvider,
    UnsupportedCapabilityError,
)
from xgpu_harness.service import HarnessService

MANIFEST_PATH = Path(__file__).resolve().parent.parent / "plugin.manifest.json"


class OperationExecuteIn(BaseModel):
    operation_id: str = Field(default="")
    operation_name: str
    input: dict[str, Any] = Field(default_factory=dict)


def build_default_service() -> HarnessService:
    catalog = EngineCatalog()
    openclaw = OpenClawRuntimeAdapter()
    minimal = MinimalWorkerRuntimeAdapter()
    subprocess_adapter = SubprocessRuntimeEngineAdapter()
    fake = FakeRuntimeEngineAdapter()
    for adapter in (openclaw, minimal, subprocess_adapter, fake):
        catalog.register(adapter)
    infra = InMemoryInfraProvider()
    admission = InMemoryAdmissionVerifier()
    return HarnessService(catalog=catalog, infra=infra, admission=admission)


def create_app(
    service: HarnessService | None = None,
    *,
    delegation_secret: str | None = None,
    _defer_startup_check: bool = False,
) -> FastAPI:
    if not _defer_startup_check:
        require_delegation_secret_on_startup(delegation_secret)
    svc = service or build_default_service()
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    op_scopes = {
        op["name"]: tuple(op.get("required_scopes") or ())
        for op in manifest.get("operations", [])
    }

    @asynccontextmanager
    async def _lifespan(_app: FastAPI):
        require_delegation_secret_on_startup(delegation_secret)
        yield

    app = FastAPI(title="xgpu-harness", version=manifest["version"], lifespan=_lifespan)
    app.state.harness_service = svc

    def _enforce_delegation(
        authorization: str | None,
        *,
        required_scopes: tuple[str, ...],
        project_id: int | None = None,
    ) -> None:
        secret = resolve_delegation_secret(delegation_secret)
        if secret is None:
            if is_delegation_secret_required():
                raise HTTPException(status_code=503, detail="Delegation secret is required in production")
            return
        token = extract_bearer_token(authorization)
        if not token:
            raise HTTPException(status_code=401, detail="Missing Bearer delegation token")
        try:
            verify_delegation_token(
                token,
                secret=secret,
                expected_audience=manifest["id"],
                expected_project_id=project_id,
                required_scopes=required_scopes,
            )
        except DelegationAuthError as exc:
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "plugin_id": manifest["id"],
            "version": manifest["version"],
            "engines": [e["engine_id"] for e in svc.catalog.list_descriptors()],
        }

    @app.get("/manifest")
    def get_manifest() -> dict[str, Any]:
        return manifest

    @app.post("/operations/execute")
    def execute_operation(
        req: OperationExecuteIn,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        op = req.operation_name
        inp = req.input or {}
        pid = int(inp["project_id"]) if inp.get("project_id") is not None else None
        _enforce_delegation(authorization, required_scopes=op_scopes.get(op, ()), project_id=pid)
        try:
            if op == "harness.list_engines":
                return {
                    "status": "SUCCEEDED",
                    "progress": 1.0,
                    "steps": [{"name": "list_engines", "status": "SUCCEEDED"}],
                    "output": {"engines": svc.catalog.list_descriptors()},
                }
            if op == "harness.inspect_engine":
                desc = svc.catalog.get_adapter(str(inp["engine_id"])).descriptor().to_dict()
                return {
                    "status": "SUCCEEDED",
                    "progress": 1.0,
                    "steps": [{"name": "inspect_engine", "status": "SUCCEEDED"}],
                    "output": desc,
                }
            if op == "harness.list_bots":
                pid = int(inp["project_id"]) if inp.get("project_id") is not None else None
                return {
                    "status": "SUCCEEDED",
                    "progress": 1.0,
                    "steps": [{"name": "list_bots", "status": "SUCCEEDED"}],
                    "output": {"items": svc.list_bots(project_id=pid)},
                }
            if op == "harness.plan_deployment":
                plan = svc.plan_deployment(
                    bot_id=str(inp["bot_id"]),
                    engine_id=str(inp["engine_id"]),
                    project_id=int(inp["project_id"]),
                    target_site=str(inp["target_site"]),
                    target_kind=str(inp.get("target_kind", "vm")),
                )
                return {
                    "status": "SUCCEEDED",
                    "progress": 1.0,
                    "steps": [{"name": "plan_deployment", "status": "SUCCEEDED"}],
                    "output": plan,
                }
            if op == "harness.deploy_bot":
                dep = svc.deploy_bot(
                    bot_id=str(inp["bot_id"]),
                    engine_id=str(inp["engine_id"]),
                    project_id=int(inp["project_id"]),
                    target_site=str(inp["target_site"]),
                    target_kind=str(inp.get("target_kind", "vm")),
                )
                return {
                    "status": "SUCCEEDED",
                    "progress": 1.0,
                    "steps": [{"name": "deploy_bot", "status": "SUCCEEDED"}],
                    "output": dep.to_dict(),
                }
            if op == "harness.inspect_session":
                data = svc.inspect_session(session_id=str(inp["session_id"]), project_id=int(inp["project_id"]))
                return {
                    "status": "SUCCEEDED",
                    "progress": 1.0,
                    "steps": [{"name": "inspect_session", "status": "SUCCEEDED"}],
                    "output": data,
                }
            if op == "harness.update_policy":
                out = svc.update_policy(
                    bot_id=str(inp["bot_id"]),
                    project_id=int(inp["project_id"]),
                    allowed_models=inp.get("allowed_models"),
                    allowed_tools=inp.get("allowed_tools"),
                    max_cost_usd=inp.get("max_cost_usd"),
                )
                return {
                    "status": "SUCCEEDED",
                    "progress": 1.0,
                    "steps": [{"name": "update_policy", "status": "SUCCEEDED"}],
                    "output": out,
                }
            if op == "harness.stop_bot":
                dep = svc.stop_bot(deployment_id=str(inp["deployment_id"]), project_id=int(inp["project_id"]))
                return {
                    "status": "SUCCEEDED",
                    "progress": 1.0,
                    "steps": [{"name": "stop_bot", "status": "SUCCEEDED"}],
                    "output": dep.to_dict(),
                }
        except (AdmissionBlockedError, InfraTargetNotFoundError, GovernanceDeniedError) as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except UnsupportedCapabilityError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        raise HTTPException(status_code=404, detail=f"Unsupported operation: {op}")

    return app


app = create_app(_defer_startup_check=True)

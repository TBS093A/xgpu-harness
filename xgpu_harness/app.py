"""Out-of-process FastAPI plugin service for xgpu-harness exposing /health, /manifest, /operations/execute & /capabilities (HAR06, HAR09)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from xgpu_harness.engines import (
    EngineCatalog,
    FakeRuntimeEngineAdapter,
    MinimalWorkerRuntimeAdapter,
    OpenClawRuntimeAdapter,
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
    fake = FakeRuntimeEngineAdapter()
    for adapter in (openclaw, minimal, fake):
        catalog.register(adapter)
    infra = InMemoryInfraProvider()
    admission = InMemoryAdmissionVerifier()
    return HarnessService(catalog=catalog, infra=infra, admission=admission)


def create_app(service: HarnessService | None = None) -> FastAPI:
    svc = service or build_default_service()
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

    app = FastAPI(title="xgpu-harness", version=manifest["version"])
    app.state.harness_service = svc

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
    def execute_operation(req: OperationExecuteIn) -> dict[str, Any]:
        op = req.operation_name
        inp = req.input or {}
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


app = create_app()

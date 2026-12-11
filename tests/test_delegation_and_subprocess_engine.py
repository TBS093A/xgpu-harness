"""Receiver-side delegation verification and real SubprocessRuntimeEngineAdapter tests for xgpu-plugin-harness."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import sys
import time

from fastapi.testclient import TestClient

from xgpu_harness.app import create_app
from xgpu_harness.engines import SubprocessRuntimeEngineAdapter


def _mint_core_delegation_token(
    *,
    secret: str,
    audience: str,
    scopes: list[str],
    project_id: int | None = 7,
    ttl_seconds: int = 60,
    now_ts: int | None = None,
) -> str:
    iat = int(time.time()) if now_ts is None else int(now_ts)
    payload = {
        "iss": "xgpu-core",
        "aud": audience,
        "actor_type": "user",
        "actor_id": "10",
        "caller_plugin_id": None,
        "project_id": project_id,
        "scopes": sorted(set(scopes)),
        "correlation_id": "corr-harness-test",
        "iat": iat,
        "exp": iat + ttl_seconds,
    }
    body = base64.urlsafe_b64encode(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).rstrip(b"=").decode("ascii")
    key = hashlib.sha256(f"xgpu-plugin-delegation-v1:{secret}".encode()).digest()
    sig = base64.urlsafe_b64encode(hmac.new(key, body.encode("ascii"), hashlib.sha256).digest()).rstrip(b"=").decode("ascii")
    return f"xgpu_dlg_v1.{body}.{sig}"


def test_subprocess_runtime_engine_real_process_lifecycle() -> None:
    adapter = SubprocessRuntimeEngineAdapter()
    started = adapter.start(
        deployment_id="dep-subproc-1",
        config={"command": [sys.executable, "-c", "import time; time.sleep(30)"]},
    )
    try:
        assert started["state"] == "RUNNING"
        assert isinstance(started["pid"], int) and started["pid"] > 0
        assert adapter.health()["active_subprocesses"] == 1
        assert adapter.status(deployment_id="dep-subproc-1")["state"] == "RUNNING"
    finally:
        stopped = adapter.stop(deployment_id="dep-subproc-1")

    assert stopped["state"] == "STOPPED"
    assert adapter.health()["active_subprocesses"] == 0
    assert len(adapter.events(deployment_id="dep-subproc-1")) == 2


def test_harness_enforces_receiver_side_core_delegation_token() -> None:
    secret = "shared-core-harness-secret"
    client = TestClient(create_app(delegation_secret=secret))

    health = client.get("/health")
    assert health.status_code == 200
    assert "subprocess-worker-v1" in health.json()["engines"]

    # Missing token -> 401
    r_missing = client.post(
        "/operations/execute",
        json={"operation_id": "op-1", "operation_name": "harness.list_engines", "input": {}},
    )
    assert r_missing.status_code == 401

    # Wrong audience -> 403
    wrong_aud = _mint_core_delegation_token(secret=secret, audience="xgpu-infra", scopes=["harness:read"])
    r_aud = client.post(
        "/operations/execute",
        json={"operation_id": "op-2", "operation_name": "harness.list_engines", "input": {}},
        headers={"Authorization": f"Bearer {wrong_aud}"},
    )
    assert r_aud.status_code == 403

    # Insufficient scope (harness:read cannot call harness.deploy_bot requiring harness:deploy) -> 403
    read_tok = _mint_core_delegation_token(secret=secret, audience="xgpu-harness", scopes=["harness:read"], project_id=7)
    r_scope = client.post(
        "/operations/execute",
        json={
            "operation_id": "op-3",
            "operation_name": "harness.deploy_bot",
            "input": {"bot_id": "b1", "engine_id": "subprocess-worker-v1", "project_id": 7, "target_site": "lab"},
        },
        headers={"Authorization": f"Bearer {read_tok}"},
    )
    assert r_scope.status_code == 403

    # Valid Core-signed token with harness:read -> 200
    r_ok = client.post(
        "/operations/execute",
        json={"operation_id": "op-4", "operation_name": "harness.list_engines", "input": {}},
        headers={"Authorization": f"Bearer {read_tok}"},
    )
    assert r_ok.status_code == 200
    engine_ids = [e["engine_id"] for e in r_ok.json()["output"]["engines"]]
    assert "subprocess-worker-v1" in engine_ids


def test_production_startup_requires_delegation_secret(monkeypatch):
    import pytest

    monkeypatch.delenv("XGPU_DELEGATION_SECRET", raising=False)
    monkeypatch.setenv("XGPU_ENV", "production")
    with pytest.raises(RuntimeError, match="XGPU_DELEGATION_SECRET"):
        create_app()

    # Deferred default ASGI app still fails closed on ASGI startup (lifespan)
    deferred = create_app(_defer_startup_check=True)
    with pytest.raises(RuntimeError, match="XGPU_DELEGATION_SECRET"), TestClient(deferred):
        pass

    # Programmatic secret injection works cleanly even when env var is unset
    injected = create_app(delegation_secret="programmatic-secret")
    with TestClient(injected) as c:
        assert c.get("/health").status_code == 200



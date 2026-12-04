import os
import pytest
import httpx
from datetime import datetime

os.environ["DATABASE_URL"] = "sqlite+aiosqlite:///:memory:"

from ai_observability.app.main import app
from ai_observability.app.persistence.db import SessionLocal
from ai_observability.app.persistence.models import LLMEval, LLMRequest

AUTH_A = {"Authorization": "Bearer test-token-tenant-a"}
AUTH_B = {"Authorization": "Bearer test-token-tenant-b"}
AUTH_METRICS = {"Authorization": "Bearer metrics-token"}
AUTH_INVALID = {"Authorization": "Bearer invalid-token-xyz"}


@pytest.mark.asyncio
async def test_unauthenticated_requests_rejected():
    transport = httpx.ASGITransport(app=app)
    async with app.router.lifespan_context(app), httpx.AsyncClient(
        transport=transport, base_url="http://test"
    ) as client:
        r1 = await client.post("/llm/proxy", json={"model": "dummy-llm", "input": "hi"})
        assert r1.status_code == 401
        assert "WWW-Authenticate" in r1.headers

        r2 = await client.get("/dashboard")
        assert r2.status_code == 401

        r3 = await client.get("/evals/recent")
        assert r3.status_code == 401

        r4 = await client.get("/evals/1")
        assert r4.status_code == 401

        r5 = await client.get("/metrics")
        assert r5.status_code == 401


@pytest.mark.asyncio
async def test_invalid_bearer_token_rejected():
    transport = httpx.ASGITransport(app=app)
    async with app.router.lifespan_context(app), httpx.AsyncClient(
        transport=transport, base_url="http://test"
    ) as client:
        r1 = await client.post(
            "/llm/proxy",
            json={"model": "dummy-llm", "input": "hi"},
            headers=AUTH_INVALID,
        )
        assert r1.status_code == 401

        r2 = await client.get("/dashboard", headers=AUTH_INVALID)
        assert r2.status_code == 401

        r3 = await client.get("/metrics", headers=AUTH_INVALID)
        assert r3.status_code == 401


@pytest.mark.asyncio
async def test_global_metrics_protection_separates_tenant_and_admin():
    transport = httpx.ASGITransport(app=app)
    async with app.router.lifespan_context(app), httpx.AsyncClient(
        transport=transport, base_url="http://test"
    ) as client:
        # Tenant tokens cannot access global prometheus metrics
        resp_a = await client.get("/metrics", headers=AUTH_A)
        assert resp_a.status_code == 403

        resp_b = await client.get("/metrics", headers=AUTH_B)
        assert resp_b.status_code == 403

        # Dedicated metrics token succeeds
        resp_metrics = await client.get("/metrics", headers=AUTH_METRICS)
        assert resp_metrics.status_code == 200
        assert "llm_requests_total" in resp_metrics.text


@pytest.mark.asyncio
async def test_static_eval_route_precedence():
    transport = httpx.ASGITransport(app=app)
    async with app.router.lifespan_context(app), httpx.AsyncClient(
        transport=transport, base_url="http://test"
    ) as client:
        # /evals/recent must route to evals_recent (200), not match /evals/{request_id} with 422
        resp = await client.get("/evals/recent", headers=AUTH_A)
        assert resp.status_code == 200
        assert isinstance(resp.json(), list)


@pytest.mark.asyncio
async def test_two_tenant_proxy_storage_and_query_isolation():
    transport = httpx.ASGITransport(app=app)
    async with app.router.lifespan_context(app), httpx.AsyncClient(
        transport=transport, base_url="http://test"
    ) as client:
        resp_a = await client.post(
            "/llm/proxy",
            json={"model": "dummy-llm", "input": "Prompt from Tenant A"},
            headers=AUTH_A,
        )
        assert resp_a.status_code == 200

        resp_b = await client.post(
            "/llm/proxy",
            json={"model": "dummy-llm", "input": "Prompt from Tenant B"},
            headers=AUTH_B,
        )
        assert resp_b.status_code == 200

        # Query dashboard as Tenant A
        dash_a = (await client.get("/dashboard", headers=AUTH_A)).json()
        requests_a = dash_a["recent_requests"]
        assert len(requests_a) >= 1
        req_id_a = requests_a[0]["id"]

        # Query dashboard as Tenant B
        dash_b = (await client.get("/dashboard", headers=AUTH_B)).json()
        requests_b = dash_b["recent_requests"]
        assert len(requests_b) >= 1
        req_id_b = requests_b[0]["id"]

        # Isolation checks: IDs must be distinct and non-overlapping in dashboards
        assert req_id_a != req_id_b
        assert all(r["id"] != req_id_b for r in requests_a)
        assert all(r["id"] != req_id_a for r in requests_b)

        # Tenant A cannot access Tenant B's evals by request ID
        cross_resp_a = await client.get(f"/evals/{req_id_b}", headers=AUTH_A)
        assert cross_resp_a.status_code == 404

        # Tenant B cannot access Tenant A's evals by request ID
        cross_resp_b = await client.get(f"/evals/{req_id_a}", headers=AUTH_B)
        assert cross_resp_b.status_code == 404

        # Own eval lookup succeeds
        own_resp_a = await client.get(f"/evals/{req_id_a}", headers=AUTH_A)
        assert own_resp_a.status_code == 200

        own_resp_b = await client.get(f"/evals/{req_id_b}", headers=AUTH_B)
        assert own_resp_b.status_code == 200


@pytest.mark.asyncio
async def test_hide_legacy_ownerless_rows():
    transport = httpx.ASGITransport(app=app)
    async with app.router.lifespan_context(app), httpx.AsyncClient(
        transport=transport, base_url="http://test"
    ) as client:
        # Seed an unowned / ownerless legacy request and eval
        async with SessionLocal() as session:
            legacy_req = LLMRequest(
                tenant_id=None,
                model="legacy-llm",
                input_text="Legacy prompt",
                output_text="Legacy response",
                latency_ms=10.0,
                prompt_tokens=5,
                completion_tokens=5,
                metadata_json={},
                timestamp=datetime.utcnow(),
            )
            session.add(legacy_req)
            await session.commit()
            await session.refresh(legacy_req)

            legacy_eval = LLMEval(
                tenant_id=None,
                request_id=legacy_req.id,
                eval_type="hallucination",
                score=0.99,
                details={"legacy": True},
                created_at=datetime.utcnow(),
            )
            session.add(legacy_eval)
            await session.commit()
            await session.refresh(legacy_eval)
            legacy_req_id = legacy_req.id
            legacy_eval_id = legacy_eval.id

        # Tenant A dashboard must hide the legacy row
        dash_a = (await client.get("/dashboard", headers=AUTH_A)).json()
        assert all(r["id"] != legacy_req_id for r in dash_a["recent_requests"])
        assert "legacy-llm" not in dash_a["requests_by_model"]
        assert all(e["id"] != legacy_eval_id for e in dash_a["recent_evals"])

        # Tenant B dashboard must hide the legacy row
        dash_b = (await client.get("/dashboard", headers=AUTH_B)).json()
        assert all(r["id"] != legacy_req_id for r in dash_b["recent_requests"])
        assert "legacy-llm" not in dash_b["requests_by_model"]

        # Tenant evals/recent must hide legacy evals
        evals_recent_a = (await client.get("/evals/recent", headers=AUTH_A)).json()
        assert all(e["id"] != legacy_eval_id for e in evals_recent_a)

        # Cross-request lookup of legacy ownerless request must return 404
        eval_lookup_a = await client.get(f"/evals/{legacy_req_id}", headers=AUTH_A)
        assert eval_lookup_a.status_code == 404

        eval_lookup_b = await client.get(f"/evals/{legacy_req_id}", headers=AUTH_B)
        assert eval_lookup_b.status_code == 404

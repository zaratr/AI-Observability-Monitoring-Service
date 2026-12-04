"""Tests for distributed Redis-backed tenant rate limiting."""
import pytest
import httpx
from unittest.mock import AsyncMock, MagicMock, patch

from redis.exceptions import ConnectionError

from ai_observability.app.main import app
from ai_observability.app.core.limiter import set_redis_client


@pytest.mark.asyncio
async def test_tenant_quota_exhaustion_and_cross_tenant_isolation():
    """Exhaust Tenant A's quota, assert 429, and assert Tenant B remains unblocked."""
    transport = httpx.ASGITransport(app=app)
    async with app.router.lifespan_context(app), httpx.AsyncClient(
        transport=transport, base_url="http://test"
    ) as client:
        # Tenant A quota is 2
        for _ in range(2):
            resp = await client.post(
                "/llm/proxy",
                json={"model": "dummy-llm", "input": "Hello from A"},
                headers={"Authorization": "Bearer test-token-tenant-a"},
            )
            assert resp.status_code == 200, resp.text

        # 3rd request for Tenant A exceeds quota. If model were called, test would fail.
        with patch(
            "ai_observability.app.llm.dummy_client.DummyLLMClient.generate",
            side_effect=AssertionError("Model must not be called when rate limited!"),
        ):
            exceeded_resp = await client.post(
                "/llm/proxy",
                json={"model": "dummy-llm", "input": "Blocked attempt"},
                headers={"Authorization": "Bearer test-token-tenant-a"},
            )
            assert exceeded_resp.status_code == 429
            assert "Rate limit exceeded" in exceeded_resp.json()["detail"]
            assert 1 <= int(exceeded_resp.headers["Retry-After"]) <= 60

        # Tenant B has separate quota and remains unblocked
        tenant_b_resp = await client.post(
            "/llm/proxy",
            json={"model": "dummy-llm", "input": "Hello from B"},
            headers={"Authorization": "Bearer test-token-tenant-b"},
        )
        assert tenant_b_resp.status_code == 200


@pytest.mark.asyncio
async def test_two_instances_share_same_redis_quota():
    """Simulate two proxy app instances connected to the same Redis instance."""
    transport_1 = httpx.ASGITransport(app=app)
    transport_2 = httpx.ASGITransport(app=app)

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=transport_1, base_url="http://instance-1") as c1, \
                   httpx.AsyncClient(transport=transport_2, base_url="http://instance-2") as c2:
            # Instance 1 consumes 1 for Tenant A
            r1 = await c1.post(
                "/llm/proxy",
                json={"model": "dummy-llm", "input": "Ping 1"},
                headers={"Authorization": "Bearer test-token-tenant-a"},
            )
            assert r1.status_code == 200

            # Instance 2 consumes 2nd (reaches quota of 2 for Tenant A)
            r2 = await c2.post(
                "/llm/proxy",
                json={"model": "dummy-llm", "input": "Ping 2"},
                headers={"Authorization": "Bearer test-token-tenant-a"},
            )
            assert r2.status_code == 200

            # Instance 1 tries 3rd for Tenant A -> blocked across instances
            r3 = await c1.post(
                "/llm/proxy",
                json={"model": "dummy-llm", "input": "Ping 3"},
                headers={"Authorization": "Bearer test-token-tenant-a"},
            )
            assert r3.status_code == 429


@pytest.mark.asyncio
async def test_redis_failure_fails_closed():
    """When Redis is unreachable, fail closed with HTTP 503 instead of bypassing limiter."""
    broken_client = MagicMock(aclose=AsyncMock())
    broken_pipeline = MagicMock()
    broken_pipeline.__aenter__.return_value = broken_pipeline
    broken_pipeline.execute = AsyncMock(side_effect=ConnectionError("Redis connection refused"))
    broken_client.pipeline.return_value = broken_pipeline
    set_redis_client(broken_client)

    transport = httpx.ASGITransport(app=app)
    async with app.router.lifespan_context(app), httpx.AsyncClient(
        transport=transport, base_url="http://test"
    ) as client:
        resp = await client.post(
            "/llm/proxy",
            json={"model": "dummy-llm", "input": "Attempt during Redis down"},
            headers={"Authorization": "Bearer test-token-tenant-a"},
        )
        assert resp.status_code == 503
        assert "Rate limit service unavailable" in resp.json()["detail"]
        broken_pipeline.execute.assert_awaited_once()

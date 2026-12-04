import os
import pytest
import httpx
from unittest.mock import AsyncMock, patch

os.environ["DATABASE_URL"] = "sqlite+aiosqlite:///:memory:"

from ai_observability.app.main import app  # noqa: E402
from ai_observability.app.llm.base import LLMResponse
from ai_observability.app.persistence.repositories import (  # noqa: E402
    recent_requests,
    request_counts_by_model,
)


@pytest.mark.asyncio
async def test_proxy_logs_and_metrics():
    transport = httpx.ASGITransport(app=app)
    async with app.router.lifespan_context(app), httpx.AsyncClient(
        transport=transport, base_url="http://test"
    ) as client:
        resp = await client.post(
            "/llm/proxy",
            json={"model": "dummy-llm", "input": "Hello world", "metadata": {"use_case": "test"}},
            headers={"Authorization": "Bearer test-token-tenant-a"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["model"] == "dummy-llm"
        assert "latency_ms" in data

        metrics_resp = await client.get(
            "/metrics",
            headers={"Authorization": "Bearer metrics-token"},
        )
        assert metrics_resp.status_code == 200
        assert "llm_requests_total" in metrics_resp.text
        assert 'tenant="tenant-a"' in metrics_resp.text
        assert "llm_tokens_total" in metrics_resp.text

        assert await request_counts_by_model(tenant_id="tenant-a") == {"dummy-llm": 1}
        [record] = await recent_requests(tenant_id="tenant-a")
        assert record.id == data["request_id"]
        assert record.tenant_id == "tenant-a"
        assert record.prompt_tokens is None
        assert record.completion_tokens is None


@pytest.mark.asyncio
async def test_provider_token_auditing_exact_and_null_preservation():
    """Verify exact token auditing and that missing provider counts persist as NULL, not 0."""
    transport = httpx.ASGITransport(app=app)
    async with app.router.lifespan_context(app), httpx.AsyncClient(
        transport=transport, base_url="http://test"
    ) as client:
        # Case A: Real/mock provider with exact tokens (prompt=42, completion=18)
        mock_response_exact = LLMResponse(
            text="Exact token response",
            model="ollama-test",
            prompt_tokens=42,
            completion_tokens=18,
        )
        with patch("ai_observability.app.llm.dummy_client.DummyLLMClient.generate", new=AsyncMock(return_value=mock_response_exact)):
            resp = await client.post(
                "/llm/proxy",
                json={"model": "ollama-test", "input": "Query exact tokens"},
                headers={"Authorization": "Bearer test-token-tenant-b"},
            )
            assert resp.status_code == 200

        # Case B: Provider with unavailable token counts (None)
        mock_response_none = LLMResponse(
            text="Unknown tokens response",
            model="ollama-test",
            prompt_tokens=None,
            completion_tokens=None,
        )
        with patch("ai_observability.app.llm.dummy_client.DummyLLMClient.generate", new=AsyncMock(return_value=mock_response_none)):
            resp = await client.post(
                "/llm/proxy",
                json={"model": "ollama-test", "input": "Query unknown tokens"},
                headers={"Authorization": "Bearer test-token-tenant-b"},
            )
            assert resp.status_code == 200

        # Verify database records
        records = await recent_requests(limit=2, tenant_id="tenant-b")
        assert len(records) == 2

        # Newest first
        unknown_record = records[0]
        assert unknown_record.prompt_tokens is None  # Must NOT be 0
        assert unknown_record.completion_tokens is None

        exact_record = records[1]
        assert exact_record.prompt_tokens == 42
        assert exact_record.completion_tokens == 18
        assert exact_record.tenant_id == "tenant-b"

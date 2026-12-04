"""Pytest fixtures for ai_observability tests."""
import os
import pytest_asyncio
import fakeredis.aioredis

from ai_observability.app.config import get_settings
from ai_observability.app.core.limiter import set_redis_client

os.environ["DATABASE_URL"] = "sqlite+aiosqlite:///:memory:"


@pytest_asyncio.fixture(autouse=True, loop_scope="function")
async def setup_test_environment(monkeypatch):
    """Ensure clean test environment with in-memory database and fake Redis."""
    monkeypatch.setenv("API_TOKENS", '{"test-token-tenant-a":"tenant-a","test-token-tenant-b":"tenant-b"}')
    monkeypatch.setenv("METRICS_TOKEN", "metrics-token")
    monkeypatch.setenv("LLM_PROVIDER", "dummy")
    monkeypatch.setenv("LLM_MODELS", '["dummy-llm","ollama-test"]')
    monkeypatch.setenv("TENANT_RATE_LIMITS", '{"tenant-a": 2, "tenant-b": 5}')
    monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "10")
    get_settings.cache_clear()

    server = fakeredis.FakeServer()
    fake_client = fakeredis.aioredis.FakeRedis(server=server, decode_responses=True)
    set_redis_client(fake_client)

    yield fake_client

    set_redis_client(None)
    get_settings.cache_clear()
    await fake_client.aclose()

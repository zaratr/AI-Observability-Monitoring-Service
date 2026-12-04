import os
from time import perf_counter
from unittest.mock import AsyncMock

import httpx
import pytest

from ai_observability.app.main import app
from ai_observability.app.llm.base import LLMResponse
from ai_observability.app.llm.dummy_client import DummyLLMClient
from ai_observability.app.observability import drift
from ai_observability.app.persistence import repositories

PROMPT = "What does the gateway require before it serves a request?"
BASELINE = "The server accepts requests only after verifying a bearer token."
PARAPHRASE = "Clients must present a verified access credential before the gateway processes their calls."
UNRELATED = "A coral reef shelters countless marine species from ocean waves."


@pytest.mark.asyncio
async def test_proxy_reports_semantic_drift_and_uses_its_own_tenant_baseline(monkeypatch):
    async def generate(self, model, prompt):
        return LLMResponse(text=PARAPHRASE, model=model)

    monkeypatch.setattr(DummyLLMClient, "generate", generate)
    matched = [1.0] + [0.0] * 767
    unrelated = [0.0, 1.0] + [0.0] * 766
    embed = AsyncMock(return_value=matched)
    monkeypatch.setattr(drift, "fetch_embedding", embed, raising=False)
    async with app.router.lifespan_context(app), httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        body = {"model": "dummy-llm", "input": PROMPT, "metadata": {"input_signature": "ignored"}}
        response = await client.post("/llm/proxy", json=body, headers={"Authorization": "Bearer test-token-tenant-a"})
        assert response.status_code == 200
        assert response.json()["drift"]["evaluated"] is False
        assert response.json()["drift"]["similarity"] is None
        embed.assert_not_awaited()

        await repositories.seed_baseline("dummy-llm", "default", drift.text_signature(PROMPT), matched, tenant_id="tenant-a")
        await repositories.seed_baseline("dummy-llm", "default", drift.text_signature(PROMPT), unrelated, tenant_id="tenant-b")
        for tenant, expected in (("tenant-a", False), ("tenant-b", True)):
            auth = {"Authorization": f"Bearer test-token-{tenant}"}
            response = (await client.post("/llm/proxy", json=body, headers=auth)).json()
            assert response["drift"]["evaluated"] is True
            assert response["drift"]["is_drift"] is expected
            evals = (await client.get(f"/evals/{response['request_id']}", headers=auth)).json()
            assert next(e for e in evals if e["eval_type"] == "drift")["details"] == response["drift"]
        assert embed.await_count == 2

        response = await client.post(
            "/llm/proxy", json={**body, "input": f"{PROMPT} A different query."},
            headers={"Authorization": "Bearer test-token-tenant-b"},
        )
        assert response.json()["drift"]["reason"] == "no_baseline"

        embed.return_value = None
        response = (await client.post("/llm/proxy", json=body, headers={"Authorization": "Bearer test-token-tenant-b"})).json()
        assert response["drift"]["reason"] == "embedding_unavailable"
        assert response["drift"]["is_drift"] is None


@pytest.mark.skipif(not os.environ.get("OLLAMA_SMOKE_URL"), reason="requires a real Ollama embedding model")
@pytest.mark.asyncio
async def test_live_embedding_benchmark():
    url = os.environ["OLLAMA_SMOKE_URL"]
    threshold = drift.get_settings().drift_threshold
    cases = [
        (BASELINE, PARAPHRASE, UNRELATED),
        ("The cat is resting on the couch.", "A feline is napping on the sofa.", "The bus is stopping on the road."),
    ]
    for baseline, paraphrase, unrelated in cases:
        assert len(baseline) == len(unrelated)
        started = perf_counter()
        vectors = [await drift.fetch_embedding(text, url) for text in (baseline, paraphrase, unrelated)]
        assert all(v is not None for v in vectors)
        same, other = (drift.cosine_similarity(vectors[0], vector) for vector in vectors[1:])
        assert same is not None and other is not None
        assert other < threshold <= same
        elapsed_ms = (perf_counter() - started) * 1000
        print(f"nomic-embed-text: paraphrase={same:.4f}, unrelated={other:.4f}, threshold={threshold:.2f}, batch_ms={elapsed_ms:.0f}")

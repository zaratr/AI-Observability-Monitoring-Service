import json
from unittest.mock import AsyncMock

import httpx
import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode, format_span_id, format_trace_id

from ai_observability.app import main
from ai_observability.app.llm.base import LLMResponse
from ai_observability.app.persistence.repositories import recent_requests


@pytest.mark.asyncio
async def test_export_links_gateway_model_and_audit_without_content(monkeypatch):
    exporter = InMemorySpanExporter()
    provider = TracerProvider(shutdown_on_exit=False)
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(main, "make_trace_provider", lambda: provider, raising=False)
    generate = AsyncMock(side_effect=[
        LLMResponse("synthetic-output-marker", "dummy-llm", 0, 12),
        httpx.ReadTimeout("synthetic-upstream-error-marker"),
    ])
    monkeypatch.setattr(main.DummyLLMClient, "generate", generate)
    auth = {"Authorization": "Bearer test-token-tenant-a"}
    payload = {
        "model": "dummy-llm", "input": "synthetic-input-marker",
        "metadata": {"reference_text": "synthetic-reference-marker"},
    }
    async with main.app.router.lifespan_context(main.app), httpx.AsyncClient(
        transport=httpx.ASGITransport(app=main.app), base_url="http://test",
    ) as client:
        response = await client.post("/llm/proxy", json=payload, headers=auth)
        assert response.status_code == 200
        assert (await client.post("/llm/proxy", json=payload, headers=auth)).status_code == 502
        [record] = await recent_requests(tenant_id="tenant-a")
        spans = exporter.get_finished_spans()
        [root] = [s for s in spans if s.attributes.get("app.request_id") == record.id]
        assert record.id == response.json()["request_id"]
        assert record.metadata_json == {
            "trace_id": format_trace_id(root.context.trace_id),
            "span_id": format_span_id(root.context.span_id),
        }
        assert record.prompt_tokens == 0 and record.completion_tokens == 12
        assert record.input_text == record.output_text == ""
        [upstream] = [s for s in spans if s.name == "llm.generate" and s.parent == root.context]
        assert upstream.context.trace_id == root.context.trace_id
        assert upstream.attributes["gen_ai.request.model"] == "dummy-llm"
        assert root.start_time <= upstream.start_time <= upstream.end_time <= root.end_time
        assert any(s.name == "llm.generate" and s.status.status_code is StatusCode.ERROR for s in spans)
        export = json.dumps([s.to_json() for s in spans])
        for value in (payload["input"], payload["metadata"]["reference_text"], auth["Authorization"],
                      "test-token-tenant-a", "synthetic-output-marker", "synthetic-upstream-error-marker"):
            assert value not in export

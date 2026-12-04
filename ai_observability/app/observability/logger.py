"""Persistence-aware logging helpers."""
from __future__ import annotations

from ..persistence import repositories


async def log_request(
    model: str,
    latency_ms: float,
    *,
    tenant_id: str,
    trace_id: str,
    span_id: str,
    prompt_tokens: int | None = None,
    completion_tokens: int | None = None,
) -> int:
    """Persist metadata only and return the audit request ID."""

    record = await repositories.create_request(
        tenant_id=tenant_id,
        model=model,
        latency_ms=latency_ms,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        trace_id=trace_id,
        span_id=span_id,
    )
    return record.id

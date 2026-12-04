"""Compare an LLM response against its tenant's semantic baseline."""
from __future__ import annotations

import asyncio
import hashlib
import math

import httpx

from ..config import get_settings
from ..core.models import DriftResult
from ..persistence import repositories
from .privacy import mask_pii


def text_signature(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


async def embedding_similarity(text: str, baseline: str, base_url: str) -> float | None:
    # ponytail: embed the pair in one call; cache baseline vectors if repeat traffic warrants it.
    # Nomic's symmetric clustering prefix keeps both inputs in the same space.
    try:
        async with asyncio.timeout(5), httpx.AsyncClient(trust_env=False) as client:
            response = await client.post(
                f"{base_url.rstrip('/')}/api/embed",
                json={
                    "model": "nomic-embed-text",
                    "input": [f"clustering: {mask_pii(text)}", f"clustering: {mask_pii(baseline)}"],
                    "truncate": False,
                },
            )
            response.raise_for_status()
            data = response.json()
        vectors = data.get("embeddings") if isinstance(data, dict) else None
        if not isinstance(vectors, list) or len(vectors) != 2:
            return None
        a, b = vectors
        if not all(isinstance(v, list) and len(v) == 768 for v in (a, b)):
            return None
        if any(type(x) not in (int, float) or not math.isfinite(x) for v in (a, b) for x in v):
            return None
        norm_a, norm_b = math.hypot(*a), math.hypot(*b)
        if not (0 < norm_a < math.inf and 0 < norm_b < math.inf):
            return None
        cosine = math.fsum((x / norm_a) * (y / norm_b) for x, y in zip(a, b))
        return max(-1.0, min(1.0, cosine))
    except (httpx.HTTPError, ValueError, OverflowError, TimeoutError):
        return None


async def check_drift(
    model: str, use_case: str, input_signature: str, response_text: str, *, tenant_id: str,
) -> DriftResult:
    settings = get_settings()
    threshold = settings.drift_threshold
    baseline = await repositories.get_baseline(model, use_case, input_signature, tenant_id=tenant_id)
    if baseline is None:
        return DriftResult(threshold=threshold, baseline_id=None, evaluated=False, reason="no_baseline")

    similarity = await embedding_similarity(response_text, baseline.expected_output, settings.ollama_base_url)
    return DriftResult(
        similarity=similarity,
        is_drift=similarity < threshold if similarity is not None else None,
        threshold=threshold,
        baseline_id=baseline.id,
        evaluated=similarity is not None,
        reason="embedding_unavailable" if similarity is None else None,
    )

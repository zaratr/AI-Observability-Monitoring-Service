"""Evaluation pipeline for LLM requests."""
from __future__ import annotations

from typing import Any, Dict

from ..config import get_settings
from ..observability import hallucination, metrics
from ..persistence import repositories


async def run_evals_for_request(
    request_id: int,
    model: str,
    response_text: str,
    metadata: Dict[str, Any],
    tenant_id: str | None = None,
) -> None:
    """Run configured evaluations for a request."""

    settings = get_settings()
    if not settings.enable_evals:
        return

    reference_text = metadata.get("reference_text")
    if not isinstance(reference_text, str):
        reference_text = None
    hallucination_result = hallucination.compute_hallucination_score(response_text, reference_text)
    await repositories.create_eval(
        request_id=request_id,
        eval_type="hallucination",
        score=hallucination_result["score"],
        details=hallucination_result,
        tenant_id=tenant_id,
    )
    metrics.HALLUCINATION_SCORE.labels(model=model, eval_type="hallucination").set(hallucination_result["score"])

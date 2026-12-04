"""Pydantic schemas for API requests and responses."""
from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, Optional

from pydantic import BaseModel, Field

from ..config import ModelName


class ProxyMetadata(BaseModel):
    use_case: str = Field("default", max_length=100, pattern=r"^[A-Za-z0-9_.-]+$")
    reference_text: str | None = Field(None, max_length=4096)


class LLMProxyRequest(BaseModel):
    """Schema for incoming LLM proxy requests."""

    model: ModelName
    input: str = Field(min_length=1, max_length=32768, description="Prompt or user message")
    metadata: ProxyMetadata | None = None


class LLMProxyResponse(BaseModel):
    """Schema for outgoing LLM proxy responses."""

    model: str
    request_id: int
    latency_ms: float
    output: str
    eval_status: str
    drift: DriftResult | None = None


class EvalResult(BaseModel):
    """Schema representing an evaluation result."""

    id: int
    request_id: int
    eval_type: str
    score: float
    details: Dict[str, Any]
    created_at: datetime


class DriftResult(BaseModel):
    """Result of drift detection."""

    is_drift: bool | None = None
    similarity: float | None = None
    threshold: float
    baseline_id: Optional[int]
    evaluated: bool
    reason: str | None = None

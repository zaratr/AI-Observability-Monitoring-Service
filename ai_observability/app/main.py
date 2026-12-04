"""FastAPI entrypoint."""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from hmac import compare_digest
from time import perf_counter
from typing import Any, Dict

import httpx
from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from opentelemetry.trace import SpanKind, StatusCode, format_span_id, format_trace_id, get_current_span
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from .config import get_settings
from .core.limiter import check_rate_limit, get_redis_client, set_redis_client
from .core.logging import setup_logging
from .core.telemetry import ProxyTracingMiddleware, SPAN_OPTIONS, make_trace_provider
from .llm.dummy_client import DummyLLMClient
from .llm.ollama_client import OllamaLLMClient
from .llm.openai_client import OpenAILLMClient
from .observability import metrics
from .observability.drift import check_drift, text_signature
from .observability.evals import run_evals_for_request
from .observability.logger import log_request
from .observability.privacy import apply_privacy
from .persistence.db import Base, engine
from .persistence.repositories import create_eval, get_recent_evals, recent_requests, request_counts_by_model
from .core.models import LLMProxyRequest, LLMProxyResponse, ProxyMetadata
from .llm.base import LLMClient


logger = logging.getLogger(__name__)
setup_logging()


bearer_scheme = HTTPBearer(auto_error=False)


async def get_current_tenant(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
) -> str:
    if not credentials or credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid bearer token",
            headers={"WWW-Authenticate": "Bearer"},
        )
    settings = get_settings()
    tenant_id = settings.api_tokens.get(credentials.credentials)
    if not tenant_id:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid bearer token",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return tenant_id


async def verify_metrics_access(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
) -> None:
    if not credentials or credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid bearer token",
            headers={"WWW-Authenticate": "Bearer"},
        )
    settings = get_settings()
    token = credentials.credentials
    if token in settings.api_tokens:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Tenant tokens cannot access global metrics",
        )
    if settings.metrics_token and compare_digest(token.encode(), settings.metrics_token.get_secret_value().encode()):
        return
    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid bearer token",
        headers={"WWW-Authenticate": "Bearer"},
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    async with engine.begin() as conn:
        await conn.exec_driver_sql("BEGIN IMMEDIATE")
        await conn.run_sync(Base.metadata.create_all)
        for table in ("llm_requests", "llm_evals", "llm_baselines"):
            res = await conn.exec_driver_sql(f"PRAGMA table_info({table})")
            cols = [row[1] for row in res.fetchall()]
            if "tenant_id" not in cols:
                await conn.exec_driver_sql(f"ALTER TABLE {table} ADD COLUMN tenant_id VARCHAR(100)")
    logger.info("Database tables ensured")
    provider = make_trace_provider()
    app.state.tracer = provider.get_tracer(__name__)
    app.state.llm_client = build_llm_client()
    redis_client = get_redis_client()
    try:
        yield
    finally:
        provider.shutdown()
        if isinstance(app.state.llm_client, OllamaLLMClient):
            await app.state.llm_client.aclose()
        await redis_client.aclose()
        set_redis_client(None)
        await engine.dispose()


def build_llm_client() -> LLMClient:
    settings = get_settings()
    if settings.llm_provider == "openai":
        return OpenAILLMClient()
    if settings.llm_provider == "ollama":
        return OllamaLLMClient(base_url=settings.ollama_base_url)
    return DummyLLMClient()


def get_llm_client(request: Request) -> LLMClient:
    return request.app.state.llm_client


app = FastAPI(title=get_settings().app_name, lifespan=lifespan)
app.add_middleware(ProxyTracingMiddleware)


@app.exception_handler(RequestValidationError)
async def reject_invalid_request(_request: Request, _exc: RequestValidationError):
    # FastAPI's default response echoes invalid input, which can contain prompts or secrets.
    return JSONResponse({"detail": "Invalid request"}, status_code=422)


@app.post("/llm/proxy", response_model=LLMProxyResponse)
async def llm_proxy(
    request: LLMProxyRequest,
    background_tasks: BackgroundTasks,
    http_request: Request,
    tenant_id: str = Depends(get_current_tenant),
    client: LLMClient = Depends(get_llm_client),
) -> LLMProxyResponse:
    """Proxy endpoint that wraps LLM calls with observability hooks."""

    await check_rate_limit(tenant_id)
    settings = get_settings()
    if request.model not in settings.llm_models:
        raise HTTPException(status_code=403, detail="Model not allowed")
    prompt = apply_privacy(request.input)
    proxy_span = get_current_span()
    context = proxy_span.get_span_context()
    with http_request.app.state.tracer.start_as_current_span(
        "llm.generate", kind=SpanKind.CLIENT,
        attributes={"gen_ai.request.model": request.model}, **SPAN_OPTIONS,
    ) as upstream_span:
        start = perf_counter()
        try:
            response = await client.generate(model=request.model, prompt=prompt)
        except (httpx.HTTPError, ValueError):
            upstream_span.set_status(StatusCode.ERROR)
            raise HTTPException(status_code=502, detail="Model provider failed") from None
    latency_ms = (perf_counter() - start) * 1000

    metrics.REQUEST_COUNT.labels(tenant=tenant_id, model=request.model, endpoint="llm_proxy").inc()
    metrics.LATENCY_MS.labels(model=request.model, endpoint="llm_proxy").observe(latency_ms)
    if response.prompt_tokens is not None:
        metrics.TOKENS_TOTAL.labels(tenant=tenant_id, model=request.model, kind="prompt").inc(response.prompt_tokens)
    if response.completion_tokens is not None:
        metrics.TOKENS_TOTAL.labels(tenant=tenant_id, model=request.model, kind="completion").inc(response.completion_tokens)

    request_id = await log_request(
        model=request.model,
        latency_ms=latency_ms,
        prompt_tokens=response.prompt_tokens,
        completion_tokens=response.completion_tokens,
        tenant_id=tenant_id,
        trace_id=format_trace_id(context.trace_id),
        span_id=format_span_id(context.span_id),
    )
    proxy_span.set_attribute("app.request_id", request_id)

    drift = None
    eval_status = "skipped"
    if settings.enable_evals:
        metadata = request.metadata or ProxyMetadata()
        with http_request.app.state.tracer.start_as_current_span("llm.drift", **SPAN_OPTIONS):
            drift = await check_drift(
                request.model, metadata.use_case, text_signature(request.input),
                response.text, tenant_id=tenant_id,
            )
        if drift.similarity is not None:
            await create_eval(
                request_id=request_id, eval_type="drift", score=1 - drift.similarity,
                details=drift.model_dump(), tenant_id=tenant_id,
            )
            if drift.is_drift:
                metrics.DRIFT_ALERTS.labels(model=request.model).inc()
        background_tasks.add_task(
            run_evals_for_request,
            request_id,
            request.model,
            response.text,
            metadata.model_dump(),
            tenant_id=tenant_id,
        )
        eval_status = "pending"

    return LLMProxyResponse(
        model=request.model, request_id=request_id, latency_ms=latency_ms,
        output=response.text, eval_status=eval_status, drift=drift,
    )


@app.get("/metrics")
async def metrics_endpoint(_: None = Depends(verify_metrics_access)) -> Response:
    """Expose Prometheus metrics."""

    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/dashboard")
async def dashboard(tenant_id: str = Depends(get_current_tenant)) -> Dict[str, Any]:
    """Basic dashboard information as JSON."""

    counts = await request_counts_by_model(tenant_id=tenant_id)
    recent = await recent_requests(tenant_id=tenant_id)
    evals = await get_recent_evals(tenant_id=tenant_id)
    return {
        "requests_by_model": counts,
        "recent_requests": [
            {
                "id": r.id,
                "model": r.model,
                "latency_ms": r.latency_ms,
                "timestamp": r.timestamp.isoformat(),
            }
            for r in recent
        ],
        "recent_evals": [
            {
                "id": e.id,
                "eval_type": e.eval_type,
                "score": e.score,
                "request_id": e.request_id,
                "created_at": e.created_at.isoformat(),
            }
            for e in evals
        ],
    }


@app.get("/evals/recent")
async def evals_recent(tenant_id: str = Depends(get_current_tenant)):
    """Return recent evaluations."""

    records = await get_recent_evals(tenant_id=tenant_id)
    return [
        {
            "id": r.id,
            "eval_type": r.eval_type,
            "score": r.score,
            "request_id": r.request_id,
            "created_at": r.created_at.isoformat(),
        }
        for r in records
    ]


@app.get("/evals/{request_id}")
async def evals_for_request(request_id: int, tenant_id: str = Depends(get_current_tenant)):
    """Return evals for a specific request."""

    from .persistence.repositories import get_eval

    records = await get_eval(request_id, tenant_id=tenant_id)
    if records is None:
        raise HTTPException(status_code=404, detail="Request not found")
    return [
        {
            "id": r.id,
            "eval_type": r.eval_type,
            "score": r.score,
            "details": r.details,
            "created_at": r.created_at.isoformat(),
        }
        for r in records
    ]

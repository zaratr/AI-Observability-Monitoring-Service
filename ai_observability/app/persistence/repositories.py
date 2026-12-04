"""Data access helpers."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from .audit import append_event
from .db import SessionLocal
from .models import LLMBaseline, LLMEval, LLMRequest


async def create_request(
    *,
    model: str,
    latency_ms: float,
    prompt_tokens: int | None,
    completion_tokens: int | None,
    tenant_id: str,
    trace_id: str,
    span_id: str,
) -> LLMRequest:
    request = LLMRequest(
        tenant_id=tenant_id,
        model=model,
        input_text="",
        output_text="",
        latency_ms=latency_ms,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        metadata_json={"trace_id": trace_id, "span_id": span_id},
    )
    async with SessionLocal.begin() as session:
        session.add(request)
        await session.flush()
        await append_event(session, request)
    return request


async def create_eval(
    *,
    request_id: int,
    eval_type: str,
    score: float,
    details: Dict[str, Any],
    tenant_id: Optional[str] = None,
    session: Optional[AsyncSession] = None,
) -> LLMEval:
    owns_session = session is None
    session = session or SessionLocal()
    record = LLMEval(
        tenant_id=tenant_id,
        request_id=request_id,
        eval_type=eval_type,
        score=score,
        details=details,
    )
    session.add(record)
    await session.commit()
    await session.refresh(record)
    if owns_session:
        await session.close()
    return record


async def get_eval(request_id: int, tenant_id: Optional[str] = None) -> Optional[List[LLMEval]]:
    async with SessionLocal() as session:
        if tenant_id is not None:
            req = await session.get(LLMRequest, request_id)
            if req is None or req.tenant_id != tenant_id:
                return None
            result = await session.execute(
                select(LLMEval).where(
                    LLMEval.request_id == request_id,
                    LLMEval.tenant_id == tenant_id,
                )
            )
            return list(result.scalars().all())
        result = await session.execute(select(LLMEval).where(LLMEval.request_id == request_id))
        return list(result.scalars().all())


async def get_recent_evals(limit: int = 20, tenant_id: Optional[str] = None) -> List[LLMEval]:
    async with SessionLocal() as session:
        stmt = select(LLMEval).order_by(LLMEval.created_at.desc()).limit(limit)
        if tenant_id is not None:
            stmt = stmt.where(LLMEval.tenant_id == tenant_id)
        result = await session.execute(stmt)
        return list(result.scalars().all())


async def get_baseline(model: str, use_case: str, input_signature: str, *, tenant_id: str) -> Optional[LLMBaseline]:
    async with SessionLocal() as session:
        stmt = select(LLMBaseline).where(
            LLMBaseline.tenant_id == tenant_id,
            LLMBaseline.model == model,
            LLMBaseline.use_case == use_case,
            LLMBaseline.input_signature == input_signature,
        ).order_by(LLMBaseline.id.desc()).limit(1)
        result = await session.execute(stmt)
        return result.scalar_one_or_none()


async def seed_baseline(model: str, use_case: str, input_signature: str, expected_output: str, *, tenant_id: str) -> LLMBaseline:
    async with SessionLocal() as session:
        baseline = LLMBaseline(
            tenant_id=tenant_id,
            model=model,
            use_case=use_case,
            input_signature=input_signature,
            expected_output=expected_output,
        )
        session.add(baseline)
        await session.commit()
        await session.refresh(baseline)
        return baseline


async def request_counts_by_model(tenant_id: Optional[str] = None) -> Dict[str, int]:
    async with SessionLocal() as session:
        stmt = select(LLMRequest.model, LLMRequest.id)
        if tenant_id is not None:
            stmt = stmt.where(LLMRequest.tenant_id == tenant_id)
        results = await session.execute(stmt)
        counts: Dict[str, int] = {}
        for model, _ in results.all():
            counts[model] = counts.get(model, 0) + 1
        return counts


async def recent_requests(limit: int = 10, tenant_id: Optional[str] = None) -> List[LLMRequest]:
    async with SessionLocal() as session:
        stmt = select(LLMRequest).order_by(LLMRequest.timestamp.desc()).limit(limit)
        if tenant_id is not None:
            stmt = stmt.where(LLMRequest.tenant_id == tenant_id)
        result = await session.execute(stmt)
        return list(result.scalars().all())

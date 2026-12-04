import httpx
import pytest
from sqlalchemy import delete, update

from ai_observability.app.main import app
from ai_observability.app.persistence import audit
from ai_observability.app.persistence.db import SessionLocal
from ai_observability.app.persistence.models import LLMAuditEvent, LLMRequest


@pytest.mark.asyncio
async def test_operator_checkpoint_rejects_edits_gaps_truncation_and_reordering(tmp_path):
    async with app.router.lifespan_context(app), httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test",
    ) as client:
        ids = []
        for tenant in ("a", "a", "b"):
            response = await client.post(
                "/llm/proxy", json={"model": "dummy-llm", "input": "Benign test query"},
                headers={"Authorization": f"Bearer test-token-tenant-{tenant}"},
            )
            assert response.status_code == 200
            ids.append(response.json()["request_id"])

        path = tmp_path / "operator-checkpoint.json"
        async with SessionLocal() as session:
            checkpoint = await audit.verify_chain(session)
            assert checkpoint.sequence == 3
            audit.write_checkpoint(path, checkpoint)
        trusted = audit.read_checkpoint(path)
        async with SessionLocal() as session:
            assert await audit.verify_chain(session, trusted) == trusted

        for change in (
            update(LLMRequest).where(LLMRequest.id == ids[0]).values(prompt_tokens=123),
            update(LLMRequest).where(LLMRequest.id == ids[0]).values(metadata_json={"trace_id": "0" * 32, "span_id": "0" * 16}),
            delete(LLMAuditEvent).where(LLMAuditEvent.sequence == 2),
            delete(LLMRequest).where(LLMRequest.id == ids[1]),
        ):
            async with SessionLocal() as session:
                await session.execute(change)
                with pytest.raises(audit.AuditIntegrityError):
                    await audit.verify_chain(session, trusted)
                await session.rollback()

        async with SessionLocal() as session:
            await session.execute(delete(LLMAuditEvent).where(LLMAuditEvent.sequence == 3))
            await session.execute(delete(LLMRequest).where(LLMRequest.id == ids[2]))
            assert (await audit.verify_chain(session)).sequence == 2  # Unanchored prefix still looks valid.
            with pytest.raises(audit.AuditIntegrityError, match="checkpoint"):
                await audit.verify_chain(session, trusted)
            await session.rollback()

        async with SessionLocal() as session:
            for source, target in ((1, 4), (2, 1), (4, 2)):
                await session.execute(update(LLMAuditEvent).where(LLMAuditEvent.sequence == source).values(sequence=target))
            with pytest.raises(audit.AuditIntegrityError):
                await audit.verify_chain(session, trusted)


@pytest.mark.asyncio
async def test_failed_audit_append_rolls_back_the_request(monkeypatch):
    from sqlalchemy import func, select

    from ai_observability.app.persistence import repositories

    async def fail(*args):
        raise audit.AuditIntegrityError("synthetic failure")

    monkeypatch.setattr(repositories, "append_event", fail)
    async with app.router.lifespan_context(app), httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app, raise_app_exceptions=False), base_url="http://test",
    ) as client:
        response = await client.post(
            "/llm/proxy", json={"model": "dummy-llm", "input": "Benign test query"},
            headers={"Authorization": "Bearer test-token-tenant-a"},
        )
        assert response.status_code >= 500
        async with SessionLocal() as session:
            assert await session.scalar(select(func.count()).select_from(LLMRequest)) == 0
            assert await audit.verify_chain(session) == audit.GENESIS

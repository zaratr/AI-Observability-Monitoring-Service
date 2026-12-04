"""Verify successful proxy events against an independently held checkpoint."""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from .db import SessionLocal
from .models import LLMAuditEvent, LLMRequest


class AuditIntegrityError(ValueError):
    pass


@dataclass(frozen=True)
class Checkpoint:
    sequence: int
    record_hash: str


GENESIS = Checkpoint(0, "0" * 64)


def record_hash(sequence: int, previous_hash: str, request: LLMRequest) -> str:
    event = {
        "schema": "llm.request.completed.v1",
        "sequence": sequence,
        "previous_hash": previous_hash,
        "request_id": request.id,
        "timestamp": request.timestamp.isoformat(),
        "tenant_id": request.tenant_id,
        "model": request.model,
        "prompt_tokens": request.prompt_tokens,
        "completion_tokens": request.completion_tokens,
        "latency_ms": request.latency_ms,
        "trace_id": request.metadata_json["trace_id"],
        "span_id": request.metadata_json["span_id"],
    }
    payload = json.dumps(event, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


async def append_event(session: AsyncSession, request: LLMRequest) -> None:
    # ponytail: the preceding INSERT holds SQLite's writer lock; use a locked head row if moving to a multi-writer database.
    tail = await session.scalar(select(LLMAuditEvent).order_by(LLMAuditEvent.sequence.desc()).limit(1))
    sequence, previous_hash = (tail.sequence + 1, tail.record_hash) if tail else (1, GENESIS.record_hash)
    session.add(LLMAuditEvent(
        sequence=sequence, request_id=request.id, previous_hash=previous_hash,
        record_hash=record_hash(sequence, previous_hash, request),
    ))


async def verify_chain(session: AsyncSession, trusted: Checkpoint | None = None) -> Checkpoint:
    head = GENESIS
    if trusted and trusted.sequence == 0 and trusted != head:
        raise AuditIntegrityError("Checkpoint does not match genesis")
    # ponytail: linear offline verification; archive and anchor segments if full scans become too expensive.
    rows = await session.stream(
        select(LLMAuditEvent, LLMRequest).outerjoin(LLMRequest).order_by(LLMAuditEvent.sequence)
    )
    async for event, request in rows:
        if event.sequence != head.sequence + 1 or event.previous_hash != head.record_hash or request is None:
            raise AuditIntegrityError(f"Broken chain at sequence {head.sequence + 1}")
        try:
            if request.input_text or request.output_text or set(request.metadata_json) != {"trace_id", "span_id"}:
                raise ValueError
            digest = record_hash(event.sequence, event.previous_hash, request)
        except (AttributeError, KeyError, TypeError, ValueError):
            raise AuditIntegrityError(f"Invalid audit record at sequence {event.sequence}") from None
        if event.record_hash != digest:
            raise AuditIntegrityError(f"Record changed at sequence {event.sequence}")
        head = Checkpoint(event.sequence, digest)
        if trusted and head.sequence == trusted.sequence and head != trusted:
            raise AuditIntegrityError("Chain does not match trusted checkpoint")
    if trusted and head.sequence < trusted.sequence:
        raise AuditIntegrityError("Chain ended before trusted checkpoint")
    return head


def write_checkpoint(path: Path, checkpoint: Checkpoint) -> None:
    with path.open("x", encoding="utf-8") as file:
        json.dump(asdict(checkpoint), file)
        file.write("\n")


def read_checkpoint(path: Path) -> Checkpoint:
    data = json.loads(path.read_text(encoding="utf-8"))
    if (not isinstance(data, dict) or set(data) != {"sequence", "record_hash"}
            or type(data["sequence"]) is not int or data["sequence"] < 0
            or not isinstance(data["record_hash"], str) or not re.fullmatch(r"[0-9a-f]{64}", data["record_hash"])):
        raise AuditIntegrityError("Invalid checkpoint")
    return Checkpoint(**data)


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("verify").add_argument("path", type=Path)
    checkpoint = commands.add_parser("checkpoint")
    checkpoint.add_argument("path", type=Path)
    source = checkpoint.add_mutually_exclusive_group(required=True)
    source.add_argument("--bootstrap", action="store_true", help="Trust this database and create its first checkpoint")
    source.add_argument("--previous", type=Path, help="Verify the previous checkpoint before advancing")
    args = parser.parse_args()
    try:
        async with SessionLocal() as session:
            if args.command == "verify":
                trusted = read_checkpoint(args.path)
                head = await verify_chain(session, trusted)
                print(f"Verified through {trusted.sequence}; {head.sequence - trusted.sequence} unanchored event(s)")
            else:
                trusted = read_checkpoint(args.previous) if args.previous else None
                head = await verify_chain(session, trusted)
                write_checkpoint(args.path, head)
                print(f"Checkpoint saved at sequence {head.sequence}")
    except (OSError, SQLAlchemyError, ValueError) as exc:
        parser.exit(1, f"Audit failed: {exc if isinstance(exc, AuditIntegrityError) else type(exc).__name__}\n")


if __name__ == "__main__":
    asyncio.run(main())

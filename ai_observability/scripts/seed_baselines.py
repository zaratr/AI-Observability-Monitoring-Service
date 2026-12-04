"""Seed baseline records for drift detection."""
from __future__ import annotations

import argparse
import asyncio

from ai_observability.app.core.models import LLMProxyRequest
from ai_observability.app.observability.drift import text_signature
from ai_observability.app.observability.privacy import mask_pii
from ai_observability.app.persistence.db import engine
from ai_observability.app.persistence.repositories import seed_baseline


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("tenant", "model", "prompt", "expected"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--use-case", default="default")
    args = parser.parse_args()
    if not args.expected.strip():
        parser.error("--expected must not be empty")
    request = LLMProxyRequest(model=args.model, input=args.prompt, metadata={"use_case": args.use_case})
    try:
        baseline = await seed_baseline(
            model=request.model,
            use_case=args.use_case,
            input_signature=text_signature(request.input),
            expected_output=mask_pii(args.expected),
            tenant_id=args.tenant,
        )
    finally:
        await engine.dispose()
    print(f"Seeded baseline {baseline.id}")


if __name__ == "__main__":
    asyncio.run(main())

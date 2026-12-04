"""Redis-backed distributed rate limiter for tenant LLM proxy requests."""
from __future__ import annotations

import asyncio
from typing import Optional
from fastapi import HTTPException, status
import redis.asyncio as aioredis
from redis.exceptions import RedisError

from ..config import get_settings

_redis_client: Optional[aioredis.Redis] = None


def get_redis_client() -> aioredis.Redis:
    global _redis_client
    if _redis_client is None:
        settings = get_settings()
        _redis_client = aioredis.from_url(settings.redis_url, decode_responses=True)
    return _redis_client


def set_redis_client(client: Optional[aioredis.Redis]) -> None:
    """Allow injecting a mock/test client."""
    global _redis_client
    _redis_client = client


async def check_rate_limit(tenant_id: str, client: Optional[aioredis.Redis] = None) -> None:
    """Atomically increment and check tenant request quota in Redis.
    
    Fails closed (HTTP 503) if Redis is unreachable.
    Returns HTTP 429 if the tenant's rate limit for the window is exceeded.
    """
    settings = get_settings()
    limit = settings.tenant_rate_limits.get(tenant_id, settings.rate_limit_per_minute)
    r = client or get_redis_client()

    # ponytail: fixed 60s Redis window; use a sliding window if boundary bursts matter.
    key = f"rate_limit:{tenant_id}"

    try:
        async with asyncio.timeout(2), r.pipeline(transaction=True) as pipe:
            pipe.incr(key)
            pipe.expire(key, 60, nx=True)
            pipe.ttl(key)
            current_count, _, ttl = await pipe.execute()
    except (RedisError, TimeoutError) as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Rate limit service unavailable",
        ) from exc

    if current_count > limit:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"Rate limit exceeded for tenant {tenant_id}: quota is {limit} requests per minute",
            headers={"Retry-After": str(max(1, ttl))},
        )

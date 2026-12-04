"""Stub OpenAI-like client."""
from __future__ import annotations

from typing import Any

from .base import LLMClient, LLMResponse


class OpenAILLMClient:
    """Offline OpenAI echo stub."""

    async def generate(self, model: str, prompt: str, **kwargs: Any) -> LLMResponse:
        text = f"[OpenAI:{model}] Echo: {prompt}"
        return LLMResponse(text=text, model=model)

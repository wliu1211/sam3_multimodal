"""
backend/services/openai_provider.py

OpenAI vision adapter for Prove-it, kept separate from the Anthropic code in
audit.py. The client is built lazily: a missing OPENAI_API_KEY only makes this
provider unavailable and never breaks app startup.

The model is configurable via AUDIT_OPENAI_MODEL. Set it to the current OpenAI
vision model you want to audit.
"""

from __future__ import annotations

import base64
import os

OPENAI_MODEL = os.getenv("AUDIT_OPENAI_MODEL", "gpt-4o")
REQUEST_TIMEOUT_S = 45.0
MAX_RETRIES = 1

_client = None


def available() -> bool:
    return bool(os.getenv("OPENAI_API_KEY"))


def _get_client():
    global _client
    if _client is None:
        from openai import AsyncOpenAI   # lazy import: openai is optional
        _client = AsyncOpenAI(timeout=REQUEST_TIMEOUT_S, max_retries=MAX_RETRIES)
    return _client


def _image_part(image_bytes: bytes, media_type: str) -> dict:
    data = base64.standard_b64encode(image_bytes).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:{media_type};base64,{data}"}}


async def ask(image_bytes: bytes, media_type: str, prompt: str, max_tokens: int = 800) -> str:
    resp = await _get_client().chat.completions.create(
        model=OPENAI_MODEL,
        max_tokens=max_tokens,
        messages=[{"role": "user", "content": [{"type": "text", "text": prompt}, _image_part(image_bytes, media_type)]}],
    )
    return (resp.choices[0].message.content or "").strip()

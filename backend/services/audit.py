"""
backend/services/audit.py

Prove-it audit orchestration:

    VLM describe (Claude / OpenAI, concurrent)  ┐  network phase,
    claim extraction (Claude, text only)        ┘  NO GPU lock held
                    │
                    ▼
    GpuQueue: verifier.verify_claims (SAM 3 once per image + mask geometry)
                    │
                    ▼
    per-provider claims with SUPPORTED / CONTRADICTED / UNVERIFIABLE verdicts

Claude only ever reads text in claim extraction. Verdicts come from geometry.
Every network call has a hard PROVIDER_DEADLINE_S deadline. A failing provider becomes
an error entry, and the other providers still render.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import os
from contextlib import asynccontextmanager
from typing import Awaitable, Callable

import numpy as np

from services import openai_provider
from services.geometry import (
    Claim, SUPPORTED, CONTRADICTED, UNVERIFIABLE, all_relations, DEPTH_RELATIONS, PRESENCE,
)

CLAUDE_MODEL = os.getenv("AUDIT_CLAUDE_MODEL", "claude-opus-5-5")
EXTRACT_MODEL = os.getenv("AUDIT_EXTRACT_MODEL", "claude-opus-5-5")
REQUEST_TIMEOUT_S = 45.0
MAX_RETRIES = 1
PROVIDER_DEADLINE_S = 45.0
USER_PROVIDER = "you"
NO_ANTHROPIC_KEY = "claim extraction requires ANTHROPIC_API_KEY"

DESCRIBE_PROMPT = (
    "Describe this photo in 4-8 plain sentences. Name the objects that are present and say "
    "where they are relative to each other (left of, right of, above, below, on, under, in, "
    "next to, behind, in front of). Only describe what you can see."
)


class ClaimExtractionError(Exception):
    pass


# ── Anthropic client (lazy) ────────────────────────────────────────────────────

_anthropic_client = None


def has_anthropic_key() -> bool:
    return bool(os.getenv("ANTHROPIC_API_KEY"))


def _anthropic():
    global _anthropic_client
    if _anthropic_client is None:
        from anthropic import AsyncAnthropic
        _anthropic_client = AsyncAnthropic(timeout=REQUEST_TIMEOUT_S, max_retries=MAX_RETRIES)
    return _anthropic_client


def _text_of(response) -> str:
    return "".join(b.text for b in response.content if getattr(b, "type", "") == "text").strip()


async def ask_claude(image_bytes: bytes, media_type: str, prompt: str, max_tokens: int = 1500) -> str:
    data = base64.standard_b64encode(image_bytes).decode("ascii")
    response = await _anthropic().messages.create(
        model=CLAUDE_MODEL,
        max_tokens=max_tokens,
        extra_body={"output_config": {"effort": "low"}},
        messages=[{"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": media_type, "data": data}},
            {"type": "text", "text": prompt},
        ]}],
    )
    if response.stop_reason == "refusal":
        raise RuntimeError("Claude declined to describe this image")
    return _text_of(response)


# ── Providers ─────────────────────────────────────────────────────────────────

AskFn = Callable[[bytes, str, str], Awaitable[str]]
PROVIDERS: dict[str, AskFn] = {
    "claude": ask_claude,
    "openai": openai_provider.ask,
}
_PROVIDER_KEYS = {"claude": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY"}


def available_providers() -> dict[str, bool]:
    return {"claude": has_anthropic_key(), "openai": openai_provider.available()}


async def _with_deadline(coro):
    return await asyncio.wait_for(coro, timeout=PROVIDER_DEADLINE_S)


# ── Claim extraction ──────────────────────────────────────────────────────────

def build_extraction_prompt() -> str:
    relations = ", ".join(all_relations())
    return (
        "Extract every factual visual claim from the description below as JSON.\n"
        f"Allowed relations: {relations}.\n"
        f'Use "{PRESENCE}" for "there is a X" (object null). Map phrasing to the closest allowed '
        'relation ("on top of"->on, "beside"/"near"->next_to, "inside"->in, "beneath"->under, '
        '"to the left of"->left_of). Use the most specific common noun for subject and object, '
        "singular, lowercase, no adjectives. Skip claims about colour, count, actions, or anything "
        "not expressible with the allowed relations.\n"
        'Reply with ONLY a JSON array: [{"subject": str, "relation": str, "object": str|null, '
        '"text": str}] where text is the original sentence fragment.\n\nDescription:\n'
    )


EXTRACTION_PROMPT = build_extraction_prompt()


def parse_claims_json(raw: str) -> list[Claim]:
    """Parses the extractor's reply. Raises ClaimExtractionError if no JSON array is found."""
    start, end = raw.find("["), raw.rfind("]")
    if start == -1 or end <= start:
        raise ClaimExtractionError("extractor returned no JSON array")
    try:
        items = json.loads(raw[start:end + 1])
    except ValueError as e:
        raise ClaimExtractionError(f"extractor returned malformed JSON: {e}") from e
    if not isinstance(items, list):
        raise ClaimExtractionError("extractor JSON is not a list")
    claims: list[Claim] = []
    for it in items:
        if not isinstance(it, dict) or not it.get("subject") or not it.get("relation"):
            continue
        claims.append(Claim(subject=str(it["subject"]), relation=str(it["relation"]),
                            object=(str(it["object"]) if it.get("object") else None),
                            text=str(it.get("text") or "")))
    return claims


async def extract_claims(text: str) -> list[Claim]:
    if not text.strip():
        return []
    response = await _anthropic().messages.create(
        model=EXTRACT_MODEL,
        max_tokens=4000,
        extra_body={"output_config": {"effort": "low"}},
        messages=[{"role": "user", "content": EXTRACTION_PROMPT + text}],
    )
    return parse_claims_json(_text_of(response))


# ── GPU phase ─────────────────────────────────────────────────────────────────

@asynccontextmanager
async def gpu_section():
    from middleware.queue import GpuQueue
    async with GpuQueue():
        yield


def _verify(claims: list[Claim], image_bytes: bytes, models: dict):
    from PIL import Image
    from services.verifier import verify_claims
    image_pil = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    verdicts, dets = verify_claims(claims, image_pil, models)
    return verdicts, dets, image_pil.size


def encode_rle(mask: np.ndarray) -> list[int]:
    """Same format as vision._encode_mask_rle (alternating bg/fg counts, starting with bg), vectorised."""
    flat = np.asarray(mask).astype(bool).ravel()
    if flat.size == 0:
        return [0]
    change = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    bounds = np.concatenate(([0], change, [flat.size]))
    runs = np.diff(bounds).tolist()
    if flat[0]:
        runs = [0] + runs
    return [int(r) for r in runs]


# ── Orchestration ─────────────────────────────────────────────────────────────

def _err(provider: str, message: str) -> dict:
    return {"provider": provider, "status": "error", "error": message, "description": None, "claims": []}


def _short_error(e: BaseException) -> str:
    if isinstance(e, asyncio.TimeoutError):
        return f"timed out after {int(PROVIDER_DEADLINE_S)}s"
    if isinstance(e, ClaimExtractionError):
        return f"claim_extraction_failed: {e}"
    return f"{type(e).__name__}: {e}"[:300]


async def run_audit(image_bytes: bytes, media_type: str, providers: list[str],
                    user_claims_text: str, models: dict) -> dict:
    requested = [p for p in dict.fromkeys(providers) if p]
    entries: dict[str, dict] = {}

    if not has_anthropic_key():
        names = requested + ([USER_PROVIDER] if user_claims_text.strip() else [])
        return _build_response([_err(p, NO_ANTHROPIC_KEY) for p in names], {}, None)

    # 1) Network phase: describe concurrently (outside the GPU lock).
    runnable: list[str] = []
    for p in requested:
        if p not in PROVIDERS:
            entries[p] = _err(p, f"unknown provider '{p}'")
        elif not available_providers().get(p, False):
            entries[p] = _err(p, f"{_PROVIDER_KEYS[p]} is not set")
        else:
            runnable.append(p)

    descs = await asyncio.gather(
        *[_with_deadline(PROVIDERS[p](image_bytes, media_type, DESCRIBE_PROMPT)) for p in runnable],
        return_exceptions=True,
    )
    texts: dict[str, str] = {}
    for p, d in zip(runnable, descs):
        if isinstance(d, BaseException):
            entries[p] = _err(p, _short_error(d))
        else:
            texts[p] = d
    if user_claims_text.strip():
        texts[USER_PROVIDER] = user_claims_text.strip()

    # 2) Network phase: extract claims (text-only Claude call), still outside the lock.
    names = list(texts)
    extracted = await asyncio.gather(*[_with_deadline(extract_claims(texts[n])) for n in names],
                                     return_exceptions=True)
    claims_by: dict[str, list[Claim]] = {}
    for n, r in zip(names, extracted):
        if isinstance(r, BaseException):
            entries[n] = {**_err(n, _short_error(r)), "description": texts[n] if n != USER_PROVIDER else None}
        else:
            claims_by[n] = r

    # 3) GPU phase: one detection pass for all claims, under GpuQueue.
    all_claims = [c for cs in claims_by.values() for c in cs]
    verdicts, dets, size = [], {}, None
    if all_claims:
        async with gpu_section():
            verdicts, dets, size = await asyncio.to_thread(_verify, all_claims, image_bytes, models)

    it = iter(verdicts)
    for n, cs in claims_by.items():
        entries[n] = {
            "provider": n, "status": "ok", "error": None,
            "description": texts[n] if n != USER_PROVIDER else None,
            "claims": [next(it).to_dict() for _ in cs],
        }

    order = requested + [USER_PROVIDER]
    ordered = [entries[n] for n in order if n in entries]
    return _build_response(ordered, dets, size)


def _build_response(entries: list[dict], dets: dict, size) -> dict:
    referenced = {cid for e in entries for c in e["claims"] for cid in (c["subject_id"], c["object_id"]) if cid}
    instances = {}
    for noun, d in dets.items():
        for inst in d["instances"]:
            if inst.id in referenced:
                st = inst.stats
                instances[inst.id] = {
                    "noun": noun, "score": round(inst.score, 4),
                    "bounding_box": {"x1": st["x0"], "y1": st["y0"], "x2": st["x1"], "y2": st["y1"]},
                    "mask_rle": encode_rle(inst.mask),
                }
    summary = {SUPPORTED: 0, CONTRADICTED: 0, UNVERIFIABLE: 0}
    for e in entries:
        for c in e["claims"]:
            summary[c["status"]] += 1
    return {
        "providers": entries,
        "instances": instances,
        "summary": summary,
        "image_size": list(size) if size else None,
        "available_providers": available_providers(),
    }


__all__ = ["run_audit", "extract_claims", "parse_claims_json", "available_providers",
           "ask_claude", "ClaimExtractionError", "EXTRACTION_PROMPT", "DEPTH_RELATIONS", "encode_rle"]

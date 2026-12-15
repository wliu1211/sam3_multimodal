"""
backend/services/verifier.py

Prove-it verifier entry point. It takes claims and an image and returns verdicts
with the geometry evidence behind each one.

This module does detection orchestration only. It runs SAM 3 once per image through
vision.detect_nouns, and all verdict rules live in services.geometry
(numpy-only). vision is imported lazily, so importing this module does not pull
in torch.

Synchronous: callers must hold GpuQueue around verify_claims().
"""

from __future__ import annotations

from services.geometry import (
    Claim, Instance, Verdict, PRESENCE, DEPTH_RELATIONS, RELATION_RULES,
    judge, to_instances, load_presence_thresholds, load_relation_thresholds,
)


def nouns_to_detect(claims: list[Claim]) -> list[str]:
    """Nouns whose masks a verdict may need. Depth and unsupported relations need none."""
    nouns: list[str] = []
    for c in claims:
        if c.relation == PRESENCE or c.relation in RELATION_RULES:
            for n in c.nouns():
                if n not in nouns:
                    nouns.append(n)
    return nouns


def verify_with_detections(claims: list[Claim], dets: dict[str, dict],
                           presence_thresholds: dict | None = None,
                           relation_thresholds: dict | None = None) -> list[Verdict]:
    return [judge(c, dets, presence_thresholds, relation_thresholds) for c in claims]


def verify_claims(claims: list[Claim], image_pil, models: dict) -> tuple[list[Verdict], dict[str, dict]]:
    """
    Returns (verdicts, dets) where dets is {noun: {"max_prob", "instances": [Instance]}}.
    """
    from services.vision import detect_nouns   # lazy: keeps torch out of geometry tests

    nouns = nouns_to_detect(claims)
    dets = to_instances(detect_nouns(image_pil, nouns, models)) if nouns else {}
    verdicts = verify_with_detections(
        claims, dets,
        presence_thresholds=load_presence_thresholds(),
        relation_thresholds=load_relation_thresholds(),
    )
    return verdicts, dets


__all__ = ["Claim", "Instance", "Verdict", "DEPTH_RELATIONS", "verify_claims",
           "verify_with_detections", "nouns_to_detect"]

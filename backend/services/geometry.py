"""
backend/services/geometry.py

Prove-it verdict geometry. Imports numpy only, so the rules are testable on CPU
without torch.

A claim is (subject, relation, object). For each relation, a measurement turns
one subject mask plus one object mask into a signed margin m in [-1, 1]:
    m >= t_support  -> the pair supports the claim
    m <= t_contra   -> the pair contradicts the claim
    otherwise       -> ambiguous
Across instance pairs, the verdict is SUPPORTED if ANY pair supports, and
CONTRADICTED only if EVERY pair contradicts. Anything else is UNVERIFIABLE.

RELATION_RULES is the single source of truth for the v1 relation vocabulary.
The extraction prompt and the VSR mapping are derived from it or checked against it.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

SUPPORTED = "SUPPORTED"
CONTRADICTED = "CONTRADICTED"
UNVERIFIABLE = "UNVERIFIABLE"

PRESENCE = "exists"
DEPTH_RELATIONS = ("behind", "in_front_of")

_EPS = 1e-6
_THIS_DIR = Path(__file__).resolve().parent
PRESENCE_THRESHOLDS_PATH = Path(os.getenv("PRESENCE_THRESHOLDS_PATH", _THIS_DIR / "presence_thresholds.json"))
RELATION_THRESHOLDS_PATH = Path(os.getenv("RELATION_THRESHOLDS_PATH", _THIS_DIR / "relation_thresholds.json"))


# ── Data types ────────────────────────────────────────────────────────────────

@dataclass
class Instance:
    id: str
    noun: str
    mask: np.ndarray          # bool/uint8 H×W at original image size
    score: float
    _stats: dict | None = field(default=None, repr=False)

    @property
    def stats(self) -> dict:
        if self._stats is None:
            self._stats = mask_stats(self.mask)
        return self._stats


@dataclass
class Claim:
    subject: str
    relation: str
    object: str | None = None
    text: str = ""

    def __post_init__(self):
        self.subject = (self.subject or "").strip().lower()
        self.relation = (self.relation or "").strip().lower().replace(" ", "_")
        self.object = (self.object or "").strip().lower() or None
        if not self.text:
            obj = f" {self.object}" if self.object else ""
            self.text = f"{self.subject} {self.relation.replace('_', ' ')}{obj}".strip()

    def nouns(self) -> list[str]:
        return [n for n in (self.subject, self.object) if n]


@dataclass
class Verdict:
    claim: Claim
    status: str
    reason: str
    measurements: dict = field(default_factory=dict)
    thresholds: dict = field(default_factory=dict)
    subject_id: str | None = None
    object_id: str | None = None
    rule_trace: str = ""

    def to_dict(self) -> dict:
        return {
            "text": self.claim.text,
            "subject": self.claim.subject,
            "relation": self.claim.relation,
            "object": self.claim.object,
            "status": self.status,
            "reason": self.reason,
            "measurements": self.measurements,
            "thresholds": self.thresholds,
            "subject_id": self.subject_id,
            "object_id": self.object_id,
            "rule_trace": self.rule_trace,
        }


# ── Mask statistics ───────────────────────────────────────────────────────────

def mask_stats(mask: np.ndarray) -> dict:
    m = np.asarray(mask).astype(bool)
    ys, xs = np.nonzero(m)
    if xs.size == 0:
        return {"area": 0, "cx": 0.0, "cy": 0.0, "x0": 0, "x1": 0, "y0": 0, "y1": 0, "w": 0, "h": 0}
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
    return {
        "area": int(xs.size),
        "cx": float(xs.mean()), "cy": float(ys.mean()),
        "x0": x0, "x1": x1, "y0": y0, "y1": y1,
        "w": x1 - x0 + 1, "h": y1 - y0 + 1,
    }


def _clip(v: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return float(max(lo, min(hi, v)))


def _interval_overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0) + 1)


def row_span_fill(mask: np.ndarray) -> np.ndarray:
    """Fills each row between its leftmost and rightmost pixel. This approximates the
    'hull' of open containers (bowls, cups) so contents count as inside."""
    m = np.asarray(mask).astype(bool)
    out = np.zeros_like(m)
    rows = np.nonzero(m.any(axis=1))[0]
    for r in rows:
        cols = np.nonzero(m[r])[0]
        out[r, cols[0]:cols[-1] + 1] = True
    return out


# ── Relation measurements: (subject, object) -> (margin, measurements) ─────────

def _horizontal(s: Instance, o: Instance, sign: float) -> tuple[float, dict]:
    a, b = s.stats, o.stats
    scale = (a["w"] + b["w"]) / 2.0 + _EPS
    dx = (b["cx"] - a["cx"]) * sign
    m = _clip(dx / scale)
    return m, {"centroid_dx_px": round(dx, 1), "avg_width_px": round(scale, 1)}


def _vertical(s: Instance, o: Instance, sign: float) -> tuple[float, dict]:
    a, b = s.stats, o.stats
    scale = (a["h"] + b["h"]) / 2.0 + _EPS
    dy = (b["cy"] - a["cy"]) * sign          # sign=+1: subject above object (smaller y)
    m = _clip(dy / scale)
    return m, {"centroid_dy_px": round(dy, 1), "avg_height_px": round(scale, 1)}


def measure_left_of(s, o):  return _horizontal(s, o, +1.0)
def measure_right_of(s, o): return _horizontal(s, o, -1.0)
def measure_above(s, o):    return _vertical(s, o, +1.0)
def measure_below(s, o):    return _vertical(s, o, -1.0)


def _hov_score(a: dict, b: dict) -> tuple[float, float]:
    hov = _interval_overlap(a["x0"], a["x1"], b["x0"], b["x1"]) / (a["w"] + _EPS)
    return 2.0 * _clip(hov / 0.5, 0.0, 1.0) - 1.0, hov


def measure_on(s: Instance, o: Instance) -> tuple[float, dict]:
    """Subject rests on object: horizontally over it, centroid above it, and its
    bottom edge sits in the object's upper band [top, centroid]."""
    a, b = s.stats, o.stats
    hov_s, hov = _hov_score(a, b)
    above_s = _clip((b["cy"] - a["cy"]) / (b["h"] / 2.0 + _EPS))
    bottom = a["y1"]
    band_lo, band_hi = b["y0"], b["cy"]
    d = 0.0 if band_lo - 0 <= bottom <= band_hi else min(abs(bottom - band_lo), abs(bottom - band_hi))
    ref = max(a["h"], b["h"]) + _EPS
    contact_s = 1.0 - 2.0 * _clip(d / (0.2 * ref), 0.0, 1.0)
    m = min(hov_s, above_s, contact_s)
    return m, {
        "horizontal_overlap": round(hov, 3),
        "contact_gap_px": round(d, 1),
        "subject_bottom_y": bottom, "object_top_y": b["y0"],
    }


def measure_under(s: Instance, o: Instance) -> tuple[float, dict]:
    a, b = s.stats, o.stats
    hov_s, hov = _hov_score(a, b)
    below_s = _clip((a["cy"] - b["cy"]) / (b["h"] / 2.0 + _EPS))
    m = min(hov_s, below_s)
    return m, {"horizontal_overlap": round(hov, 3), "centroid_dy_px": round(a["cy"] - b["cy"], 1)}


def measure_in(s: Instance, o: Instance) -> tuple[float, dict]:
    sm = np.asarray(s.mask).astype(bool)
    area = sm.sum()
    if area == 0:
        return -1.0, {"containment": 0.0}
    hull = row_span_fill(o.mask)
    c = float((sm & hull).sum() / area)
    return _clip(2.0 * c - 1.0), {"containment": round(c, 3)}


def measure_next_to(s: Instance, o: Instance) -> tuple[float, dict]:
    a, b = s.stats, o.stats
    gx = max(0, max(a["x0"] - b["x1"], b["x0"] - a["x1"]))
    gy = max(0, max(a["y0"] - b["y1"], b["y0"] - a["y1"]))
    gap = float(np.hypot(gx, gy))
    size = max(a["w"], a["h"], b["w"], b["h"]) + _EPS
    dist_s = 1.0 - 2.0 * _clip((gap / size) / 0.5, 0.0, 1.0)
    vov = _interval_overlap(a["y0"], a["y1"], b["y0"], b["y1"]) / (min(a["h"], b["h"]) + _EPS)
    band_s = 2.0 * _clip(vov / 0.3, 0.0, 1.0) - 1.0
    contain, _ = measure_in(s, o)
    contain_frac = (contain + 1.0) / 2.0
    notin_s = 1.0 - 2.0 * _clip(contain_frac / 0.6, 0.0, 1.0)
    m = min(dist_s, band_s, notin_s)
    return m, {"edge_gap_px": round(gap, 1), "vertical_overlap": round(vov, 3), "containment": round(contain_frac, 3)}


@dataclass(frozen=True)
class RelationRule:
    measure: Callable[[Instance, Instance], tuple[float, dict]]
    t_support: float
    t_contra: float
    description: str


RELATION_RULES: dict[str, RelationRule] = {
    "left_of":  RelationRule(measure_left_of,  0.5, -0.25, "subject centroid left of object by ≥ half their average width"),
    "right_of": RelationRule(measure_right_of, 0.5, -0.25, "subject centroid right of object by ≥ half their average width"),
    "above":    RelationRule(measure_above,    0.5, -0.25, "subject centroid above object by ≥ half their average height"),
    "below":    RelationRule(measure_below,    0.5, -0.25, "subject centroid below object by ≥ half their average height"),
    "on":       RelationRule(measure_on,       0.3, -0.3,  "subject over object, centroid above, bottom edge in object's upper band"),
    "under":    RelationRule(measure_under,    0.3, -0.3,  "subject horizontally overlaps object and sits below its centroid"),
    "in":       RelationRule(measure_in,       0.6, -0.6,  "≥80% of subject inside object's row-span hull (≤20% contradicts)"),
    "next_to":  RelationRule(measure_next_to,  0.3, -0.3,  "masks close, share a vertical band, and subject not contained"),
}


def all_relations() -> list[str]:
    """Every relation name the extractor may emit: presence, v1 rules, and depth relations."""
    return [PRESENCE, *RELATION_RULES.keys(), *DEPTH_RELATIONS]


# ── Threshold overrides (written by scripts/bench_vsr.py tuning on dev) ────────

def _load_json(path: Path) -> dict | None:
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def load_presence_thresholds(path: Path | None = None) -> dict | None:
    """Tuned presence thresholds {"t_support", "t_contra", ...} or None if untuned."""
    data = _load_json(path or PRESENCE_THRESHOLDS_PATH)
    if not data or "t_contra" not in data:
        return None
    return data


def load_relation_thresholds(path: Path | None = None) -> dict:
    data = _load_json(path or RELATION_THRESHOLDS_PATH) or {}
    return {k: v for k, v in data.items() if k in RELATION_RULES and isinstance(v, dict)}


# ── Judging ───────────────────────────────────────────────────────────────────

PRESENCE_SUPPORT_DEFAULT = 0.5


def judge_presence(claim: Claim, max_prob: float, instances: list[Instance],
                   presence_thresholds: dict | None) -> Verdict:
    t_support = (presence_thresholds or {}).get("t_support", PRESENCE_SUPPORT_DEFAULT)
    t_contra = (presence_thresholds or {}).get("t_contra")
    thresholds = {"t_support": t_support, "t_contra": t_contra, "tuned": t_contra is not None}
    best = max(instances, key=lambda i: i.score) if instances else None
    meas = {"max_prob": round(float(max_prob), 4), "instances": len(instances)}
    if best is not None and best.score >= t_support:
        return Verdict(claim, SUPPORTED, "detected", meas, thresholds, subject_id=best.id,
                       rule_trace=f"best score {best.score:.2f} ≥ {t_support}")
    if t_contra is not None and max_prob <= t_contra:
        return Verdict(claim, CONTRADICTED, "not_detected", meas, thresholds,
                       rule_trace=f"max score {max_prob:.3f} ≤ tuned t_contra {t_contra}")
    reason = "presence_untuned" if t_contra is None else "ambiguous_presence"
    return Verdict(claim, UNVERIFIABLE, reason, meas, thresholds,
                   rule_trace=f"max score {max_prob:.3f}; no confident detection")


def judge(claim: Claim,
          dets: dict[str, dict],
          presence_thresholds: dict | None = None,
          relation_thresholds: dict | None = None) -> Verdict:
    """
    dets: {noun: {"max_prob": float, "instances": [Instance, ...]}}. Instances must
    already be filtered to score >= 0.5 and deduplicated (vision.detect_nouns).
    """
    rel = claim.relation
    if rel == PRESENCE:
        d = dets.get(claim.subject, {"max_prob": 0.0, "instances": []})
        return judge_presence(claim, d.get("max_prob", 0.0), d.get("instances", []), presence_thresholds)

    if rel in DEPTH_RELATIONS:
        return Verdict(claim, UNVERIFIABLE, "needs_depth", rule_trace="depth relations need 3D cues; 2D masks cannot settle them")
    rule = RELATION_RULES.get(rel)
    if rule is None:
        return Verdict(claim, UNVERIFIABLE, "unsupported_relation", rule_trace=f"'{rel}' is not a v1 relation")
    if not claim.object:
        return Verdict(claim, UNVERIFIABLE, "unsupported_relation", rule_trace="relation claim without an object")

    overrides = (relation_thresholds or {}).get(rel, {})
    t_support = float(overrides.get("t_support", rule.t_support))
    t_contra = float(overrides.get("t_contra", rule.t_contra))
    thresholds = {"t_support": t_support, "t_contra": t_contra}

    subs = dets.get(claim.subject, {}).get("instances", [])
    objs = dets.get(claim.object, {}).get("instances", [])
    same_noun = claim.subject == claim.object
    pairs = [(s, o) for s in subs for o in objs if not (same_noun and s.id == o.id)]
    if not subs or not objs or not pairs:
        missing = [n for n, insts in ((claim.subject, subs), (claim.object, objs)) if not insts]
        if same_noun and subs and not pairs:
            missing = [claim.subject + " (needs 2 instances)"]
        return Verdict(claim, UNVERIFIABLE, "entity_not_found", {"missing": missing}, thresholds,
                       rule_trace="no confident detection for: " + ", ".join(missing))

    scored = []
    for s, o in pairs:
        m, meas = rule.measure(s, o)
        scored.append((m, meas, s, o))
    best_m, best_meas, bs, bo = max(scored, key=lambda t: t[0])
    meas = {"margin": round(best_m, 3), "pairs": len(scored), **best_meas}

    if best_m >= t_support:
        status, reason = SUPPORTED, "geometry_supports"
        trace = f"best pair margin {best_m:.2f} ≥ {t_support}: {rule.description}"
    elif all(m <= t_contra for m, *_ in scored):
        status, reason = CONTRADICTED, "geometry_contradicts"
        trace = f"all {len(scored)} pair(s) margin ≤ {t_contra} (best {best_m:.2f}): {rule.description}"
    else:
        status, reason = UNVERIFIABLE, "ambiguous_geometry"
        trace = f"best margin {best_m:.2f} between {t_contra} and {t_support}"
    return Verdict(claim, status, reason, meas, thresholds, subject_id=bs.id, object_id=bo.id, rule_trace=trace)


def to_instances(dets_raw: dict[str, dict]) -> dict[str, dict]:
    """Converts vision.detect_nouns output (dict instances) into geometry Instances."""
    out: dict[str, dict] = {}
    for noun, d in dets_raw.items():
        insts = [Instance(id=i["id"], noun=noun, mask=np.asarray(i["mask"]).astype(bool), score=float(i["confidence"]))
                 for i in d.get("instances", [])]
        out[noun] = {"max_prob": float(d.get("max_prob", 0.0)), "instances": insts}
    return out

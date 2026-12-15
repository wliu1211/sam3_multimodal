"""Geometry verdict tests. Synthetic numpy masks only, with no torch needed (CI runs these)."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from services.geometry import (
    Claim, Instance, judge, SUPPORTED, CONTRADICTED, UNVERIFIABLE, RELATION_RULES,
    load_presence_thresholds, load_relation_thresholds, row_span_fill,
)

H = W = 100


def rect(x0, y0, x1, y1):
    m = np.zeros((H, W), bool)
    m[y0:y1 + 1, x0:x1 + 1] = True
    return m


def bowl():
    m = np.zeros((H, W), bool)
    m[50:81, 20:26] = True      # left wall
    m[50:81, 75:81] = True      # right wall
    m[75:81, 20:81] = True      # bottom
    return m


def dets(**nouns):
    """dets(cat=[mask, ...], bed=[mask]) -> judge-ready detections (all score 0.9)."""
    out = {}
    for noun, masks in nouns.items():
        insts = [Instance(id=f"{noun}#{i}", noun=noun, mask=m, score=0.9) for i, m in enumerate(masks)]
        out[noun] = {"max_prob": 0.9 if masks else 0.0, "instances": insts}
    return out


def v(rel, subj_mask, obj_mask, **kw):
    return judge(Claim("a", rel, "b"), dets(a=[subj_mask], b=[obj_mask]), **kw)


# (relation, subject mask, object mask, expected status)
CASES = [
    ("left_of", rect(5, 40, 20, 60), rect(70, 40, 90, 60), SUPPORTED),
    ("left_of", rect(70, 40, 90, 60), rect(5, 40, 20, 60), CONTRADICTED),
    ("left_of", rect(40, 40, 55, 60), rect(45, 40, 60, 60), UNVERIFIABLE),
    ("right_of", rect(70, 40, 90, 60), rect(5, 40, 20, 60), SUPPORTED),
    ("right_of", rect(5, 40, 20, 60), rect(70, 40, 90, 60), CONTRADICTED),
    ("right_of", rect(45, 40, 60, 60), rect(40, 40, 55, 60), UNVERIFIABLE),
    ("above", rect(40, 5, 60, 20), rect(40, 70, 60, 90), SUPPORTED),
    ("above", rect(40, 70, 60, 90), rect(40, 5, 60, 20), CONTRADICTED),
    ("above", rect(40, 40, 60, 55), rect(40, 45, 60, 60), UNVERIFIABLE),
    ("below", rect(40, 70, 60, 90), rect(40, 5, 60, 20), SUPPORTED),
    ("below", rect(40, 5, 60, 20), rect(40, 70, 60, 90), CONTRADICTED),
    ("below", rect(40, 45, 60, 60), rect(40, 40, 60, 55), UNVERIFIABLE),
    ("on", rect(40, 30, 60, 49), rect(10, 50, 90, 80), SUPPORTED),          # cup resting on table
    ("on", rect(0, 30, 10, 49), rect(30, 50, 90, 80), CONTRADICTED),        # not over the table
    ("on", rect(40, 28, 60, 47), rect(10, 50, 90, 80), UNVERIFIABLE),       # hovering 3px above
    ("under", rect(40, 60, 60, 90), rect(10, 20, 90, 40), SUPPORTED),       # dog under table
    ("under", rect(40, 0, 60, 15), rect(10, 20, 90, 40), CONTRADICTED),
    ("under", rect(40, 22, 60, 42), rect(10, 20, 90, 40), UNVERIFIABLE),
    ("in", rect(40, 55, 60, 70), bowl(), SUPPORTED),                        # apple in bowl (hull fill)
    ("in", rect(40, 5, 60, 15), bowl(), CONTRADICTED),
    ("in", rect(40, 40, 60, 59), bowl(), UNVERIFIABLE),                     # half in
    ("next_to", rect(10, 30, 40, 60), rect(43, 30, 73, 60), SUPPORTED),
    ("next_to", rect(0, 0, 10, 10), rect(85, 85, 99, 99), CONTRADICTED),
    ("next_to", rect(10, 30, 40, 60), rect(49, 30, 79, 60), UNVERIFIABLE),
]


def test_every_relation_has_all_three_outcomes():
    covered = {(rel, status) for rel, _, _, status in CASES}
    for rel in RELATION_RULES:
        for status in (SUPPORTED, CONTRADICTED, UNVERIFIABLE):
            assert (rel, status) in covered, f"missing test row: {rel} → {status}"


@pytest.mark.parametrize("rel,subj,obj,expected", CASES, ids=[f"{c[0]}-{c[3]}" for c in CASES])
def test_relation_verdicts(rel, subj, obj, expected):
    verdict = v(rel, subj, obj)
    assert verdict.status == expected, verdict.rule_trace
    assert "margin" in verdict.measurements
    assert verdict.subject_id == "a#0" and verdict.object_id == "b#0"


def test_row_span_fill_closes_open_container():
    filled = row_span_fill(bowl())
    assert filled[60, 50] and not bowl()[60, 50]


# ── presence ────────────────────────────────────────────────────────────────

def test_presence_supported_when_confident_instance():
    assert judge(Claim("dog", "exists"), dets(dog=[rect(1, 1, 20, 20)])).status == SUPPORTED


def test_presence_never_contradicted_until_tuned():
    vd = judge(Claim("unicorn", "exists"), {"unicorn": {"max_prob": 0.01, "instances": []}})
    assert vd.status == UNVERIFIABLE and vd.reason == "presence_untuned"


def test_presence_contradicted_with_tuned_threshold():
    tuned = {"t_support": 0.5, "t_contra": 0.1}
    low = judge(Claim("unicorn", "exists"), {"unicorn": {"max_prob": 0.02, "instances": []}}, presence_thresholds=tuned)
    mid = judge(Claim("unicorn", "exists"), {"unicorn": {"max_prob": 0.3, "instances": []}}, presence_thresholds=tuned)
    assert low.status == CONTRADICTED
    assert mid.status == UNVERIFIABLE and mid.reason == "ambiguous_presence"


# ── edge cases (D9) ─────────────────────────────────────────────────────────

def test_depth_relations_are_unverifiable():
    vd = v("behind", rect(1, 1, 5, 5), rect(50, 50, 60, 60))
    assert vd.status == UNVERIFIABLE and vd.reason == "needs_depth"


def test_unsupported_relation():
    vd = v("beneath", rect(1, 1, 5, 5), rect(50, 50, 60, 60))
    assert vd.status == UNVERIFIABLE and vd.reason == "unsupported_relation"


def test_missing_entity():
    vd = judge(Claim("cat", "on", "bed"), dets(cat=[rect(1, 1, 5, 5)], bed=[]))
    assert vd.status == UNVERIFIABLE and vd.reason == "entity_not_found"
    assert vd.measurements["missing"] == ["bed"]


def test_same_noun_single_instance_never_pairs_with_itself():
    vd = judge(Claim("dog", "next_to", "dog"), dets(dog=[rect(10, 30, 40, 60)]))
    assert vd.status == UNVERIFIABLE and vd.reason == "entity_not_found"


def test_same_noun_two_instances():
    vd = judge(Claim("dog", "next_to", "dog"), dets(dog=[rect(10, 30, 40, 60), rect(43, 30, 73, 60)]))
    assert vd.status == SUPPORTED and vd.subject_id != vd.object_id


# ── pair aggregation ────────────────────────────────────────────────────────

def test_any_pair_supports():
    d = dets(cat=[rect(80, 40, 95, 60), rect(5, 40, 20, 60)], dog=[rect(45, 40, 60, 60)])
    assert judge(Claim("cat", "left_of", "dog"), d).status == SUPPORTED


def test_contradicted_requires_all_pairs():
    d = dets(cat=[rect(80, 40, 95, 60), rect(42, 40, 57, 60)], dog=[rect(40, 40, 55, 60)])
    assert judge(Claim("cat", "left_of", "dog"), d).status == UNVERIFIABLE
    d2 = dets(cat=[rect(80, 40, 95, 60), rect(70, 40, 78, 60)], dog=[rect(5, 40, 20, 60)])
    assert judge(Claim("cat", "left_of", "dog"), d2).status == CONTRADICTED


# ── threshold overrides ─────────────────────────────────────────────────────

def test_relation_threshold_override(tmp_path):
    p = tmp_path / "rel.json"
    p.write_text(json.dumps({"left_of": {"t_support": 0.95, "t_contra": -0.9}, "bogus": {}}))
    th = load_relation_thresholds(p)
    assert set(th) == {"left_of"}
    assert v("left_of", rect(40, 40, 55, 60), rect(52, 40, 67, 60)).status == SUPPORTED
    vd = v("left_of", rect(40, 40, 55, 60), rect(52, 40, 67, 60), relation_thresholds=th)
    assert vd.status == UNVERIFIABLE and vd.thresholds["t_support"] == 0.95


def test_presence_thresholds_file(tmp_path):
    assert load_presence_thresholds(tmp_path / "missing.json") is None
    p = tmp_path / "p.json"
    p.write_text(json.dumps({"t_support": 0.5, "t_contra": None}))
    assert load_presence_thresholds(p)["t_contra"] is None
    p.write_text(json.dumps({"t_support": 0.5}))
    assert load_presence_thresholds(p) is None


# ── import boundary (D20) ───────────────────────────────────────────────────

def test_geometry_and_verifier_import_without_torch():
    backend = Path(__file__).resolve().parents[1] / "backend"
    code = ("import sys; sys.path.insert(0, %r); import services.geometry, services.verifier; "
            "bad = [m for m in ('torch', 'anthropic', 'services.vision') if m in sys.modules]; "
            "assert not bad, bad") % str(backend)
    subprocess.run([sys.executable, "-c", code], check=True)

"""scripts/bench_vsr.py: mapping, parsing, caching, resumable baselines, metrics. numpy only."""
import asyncio
import json

import numpy as np
import pytest

import bench_vsr as B
from services.geometry import RELATION_RULES, DEPTH_RELATIONS, SUPPORTED, CONTRADICTED, UNVERIFIABLE


def test_vsr_map_values_are_known_relations():
    allowed = set(RELATION_RULES) | set(DEPTH_RELATIONS)
    bad = {k: v for k, v in B.VSR_RELATION_MAP.items() if v[0] not in allowed}
    assert not bad, f"VSR map points at relations the verifier doesn't know: {bad}"


@pytest.mark.parametrize("caption,expected", [
    ("The cat is on the bed.", ("cat", "on", "bed")),
    ("The cat is on top of the bed.", ("cat", "on top of", "bed")),
    ("The teddy bear is at the left side of the person.", ("teddy bear", "at the left side of", "person")),
    ("The bowl contains the apple.", ("bowl", "contains", "apple")),
    ("The dogs are next to the couch.", ("dogs", "next to", "couch")),
    ("The cat is facing the dog.", None),
])
def test_parse_caption(caption, expected):
    assert B.parse_caption(caption) == expected


def test_map_example_swaps_contains_and_groups():
    m = B.map_example({"image": "1.jpg", "caption": "The bowl contains the apple.", "label": 1, "relation": "contains"})
    assert (m["claim"].subject, m["claim"].relation, m["claim"].object) == ("apple", "in", "bowl")
    assert m["group"] == "headline" and m["label"] is True
    lr = B.map_example({"image": "1.jpg", "caption": "The cat is left of the dog.", "label": 0})
    assert lr["group"] == "left_right" and lr["label"] is False
    assert B.map_example({"image": "1.jpg", "caption": "The car is behind the man.", "label": 1})["group"] == "depth"
    assert B.map_example({"image": "1.jpg", "caption": "The cat is facing the dog.", "label": 1}) is None


class FakeImage:
    size = (20, 10)


def _det(noun, boxes):
    insts = []
    for i, (x0, y0, x1, y1) in enumerate(boxes):
        m = np.zeros((10, 20), np.uint8); m[y0:y1, x0:x1] = 1
        insts.append({"id": f"{noun}#{i}", "confidence": 0.9, "mask": m})
    return {"max_prob": 0.9 if boxes else 0.01, "instances": insts}


def _items():
    return [B.map_example({"image": "a.jpg", "caption": "The cat is left of the dog.", "label": 1}),
            B.map_example({"image": "a.jpg", "caption": "The dog is left of the cat.", "label": 0}),
            B.map_example({"image": "a.jpg", "caption": "The cat is on the unicorn.", "label": 0})]


def test_cached_rerun_makes_no_detector_calls(tmp_path):
    calls = []

    def detector(img, nouns):
        calls.append(list(nouns))
        world = {"cat": [(1, 2, 5, 8)], "dog": [(14, 2, 18, 8)], "unicorn": []}
        return {n: _det(n, world[n]) for n in nouns}

    cache = B.DetectionCache(tmp_path)
    rows1 = B.run_verifier(_items(), detector, cache, image_loader=lambda it: FakeImage())
    assert calls == [["cat", "dog", "unicorn"]]          # one detector call per image
    rows2 = B.run_verifier(_items(), detector, cache, image_loader=lambda it: FakeImage())
    assert calls == [["cat", "dog", "unicorn"]]          # fully cached: zero new calls
    assert [r["status"] for r in rows1] == [r["status"] for r in rows2] == [SUPPORTED, CONTRADICTED, UNVERIFIABLE]

    B.run_verifier(_items(), detector, B.DetectionCache(tmp_path, enabled=False), image_loader=lambda it: FakeImage())
    assert len(calls) == 2                               # --no-cache recomputes


def test_baselines_resume_skips_done_keys(tmp_path):
    items = _items()[:2]
    path = tmp_path / "b.jsonl"
    path.write_text(json.dumps({"id": items[0]["id"], "provider": "claude", "answer": True}) + "\n")
    asked = []

    async def ask(prov, data, mt, prompt):
        asked.append((prov, prompt))
        return "False"

    res = asyncio.run(B.run_baselines(items, ["claude"], path, ask, image_bytes=lambda it: (b"x", "image/jpeg")))
    assert len(asked) == 1 and items[1]["caption"] in asked[0][1]
    assert res["claude"] == {items[0]["id"]: True, items[1]["id"]: False}
    asked.clear()
    asyncio.run(B.run_baselines(items, ["claude"], path, ask, image_bytes=lambda it: (b"x", "image/jpeg")))
    assert asked == []


def test_metrics_contract():
    rows = ([{"id": f"s{i}", "label": True, "status": SUPPORTED} for i in range(30)]
            + [{"id": f"c{i}", "label": False, "status": CONTRADICTED} for i in range(40)]
            + [{"id": "bad", "label": True, "status": CONTRADICTED}]
            + [{"id": f"u{i}", "label": False, "status": UNVERIFIABLE} for i in range(29)])
    vlm = {"claude": {r["id"]: True for r in rows}}
    m = B.compute_metrics(rows, vlm)
    assert m["coverage"] == pytest.approx(71 / 100)
    assert m["n_contradicted"] == 41 and not m["headline_valid"]          # < 50 CONTRADICTED
    assert m["contradicted_precision"] == pytest.approx(40 / 41)
    assert m["false_caption_recall"] == pytest.approx(40 / 69)
    assert m["vlm"]["claude"]["accuracy_all"] == pytest.approx(31 / 100)
    assert m["vlm"]["claude"]["accuracy_covered"] == pytest.approx(31 / 71)   # same covered subset
    assert "left/right" not in B.render_table("dev", {"headline": m}).split("\n")[4]


def test_tune_relations_respects_precision():
    rows = ([{"relation": "on", "margin": -0.8, "label": False}] * 20
            + [{"relation": "on", "margin": 0.6, "label": True}] * 20
            + [{"relation": "on", "margin": 0.0, "label": True}] * 5)
    for target in (0.8, 0.9):
        t = B.tune_relations(rows, min_precision=target)["on"]
        sel = [r for r in rows if r["margin"] <= t["t_contra"]]
        assert sel and sum(r["label"] is False for r in sel) / len(sel) >= target
        sup = [r for r in rows if r["margin"] >= t["t_support"]]
        assert sup and sum(r["label"] is True for r in sup) / len(sup) >= target
    assert B.tune_relations(rows, min_precision=0.9)["on"]["t_contra"] < 0


def test_tune_presence():
    scores = [(0.01, False)] * 30 + [(0.05, True)] * 2 + [(0.6, True)] * 30
    res = B.tune_presence(scores)
    assert res["t_contra"] is not None and res["contradicted_precision"] >= 0.9


def test_tune_refused_on_test_split():
    with pytest.raises(SystemExit):
        B.main(["--split", "test", "--tune"])


def test_label_report(tmp_path, monkeypatch):
    import label_real_claims as L
    rows = [
        {"image": "a.jpg", "status": "CONTRADICTED", "label": False},   # correct bust
        {"image": "a.jpg", "status": "CONTRADICTED", "label": True},    # false bust
        {"image": "b.jpg", "status": "SUPPORTED", "label": True},
        {"image": "b.jpg", "status": "SUPPORTED", "label": True},
        {"image": "b.jpg", "status": "UNVERIFIABLE", "label": None},
    ]
    p = tmp_path / "labels.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    monkeypatch.setattr(L, "LABELS", p)
    md = L.report()
    assert "| 2 | 4 | 0.250 | 2 | 0.500 | 0.333 |" in md and "1 claims left unlabelled" in md

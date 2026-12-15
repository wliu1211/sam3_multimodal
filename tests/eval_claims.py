"""
Golden eval for claim extraction (audit.extract_claims). This is a live Claude call that costs a few cents.

Run on every change to the extraction prompt:
    pytest -m eval tests/eval_claims.py -s

Each case is a VLM-style description plus the (subject, relation, object) triples
that must be extracted. Precision and recall are computed over the whole set; the
test fails below the floors, and the per-case misses are printed.
"""
import asyncio
import os
from pathlib import Path

import pytest
from dotenv import load_dotenv

_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(_ROOT / "backend" / ".env")   # same key source as the app
load_dotenv(_ROOT / ".env")

pytestmark = [
    pytest.mark.eval,
    pytest.mark.skipif(not os.getenv("ANTHROPIC_API_KEY"), reason="needs ANTHROPIC_API_KEY"),
]

PRECISION_FLOOR = 0.80
RECALL_FLOOR = 0.80

CASES: list[tuple[str, set[tuple[str, str, str | None]]]] = [
    ("A cat is sleeping on a red couch.", {("cat", "on", "couch")}),
    ("There is a dog to the left of the bicycle.", {("dog", "left_of", "bicycle")}),
    ("A laptop sits on the desk, and a mug is next to the laptop.", {("laptop", "on", "desk"), ("mug", "next_to", "laptop")}),
    ("Two apples are inside a wooden bowl.", {("apple", "in", "bowl")}),
    ("The lamp is behind the sofa.", {("lamp", "behind", "sofa")}),
    ("A small boat floats under the bridge.", {("boat", "under", "bridge")}),
    ("The clock hangs above the fireplace.", {("clock", "above", "fireplace")}),
    ("A man stands to the right of a woman.", {("man", "right_of", "woman")}),
    ("There is a pizza on the table and a glass of wine beside it.", {("pizza", "on", "table"), ("glass", "next_to", "pizza")}),
    ("The car is parked in front of the house.", {("car", "in_front_of", "house")}),
    ("A bird is perched on top of the fence.", {("bird", "on", "fence")}),
    ("Beneath the tree there is a bench.", {("bench", "under", "tree")}),
    ("A child holds a red balloon.", set()),                                      # action, not spatial
    ("The keyboard is below the monitor.", {("keyboard", "below", "monitor")}),
    ("A teddy bear is in the shopping cart.", {("teddy bear", "in", "cart")}),
    ("The suitcase is to the left of the bed.", {("suitcase", "left_of", "bed")}),
    ("There is an umbrella.", {("umbrella", "exists", None)}),
    ("A cup sits on a saucer next to a spoon.", {("cup", "on", "saucer"), ("cup", "next_to", "spoon")}),
    ("The horse is in front of the barn, and a dog is under the horse.", {("horse", "in_front_of", "barn"), ("dog", "under", "horse")}),
    ("The sky is blue and the grass is green.", set()),                           # colours only
]

# Accept common noun variants the extractor may choose.
SYNONYMS = {"couch": "sofa", "bike": "bicycle", "shopping cart": "cart", "wine glass": "glass", "glass of wine": "glass",
            "apples": "apple", "teddy": "teddy bear"}


def _norm(n):
    n = (n or "").strip().lower()
    return SYNONYMS.get(n, n) if n else None


def _triples(claims):
    out = set()
    for c in claims:
        out.add((_norm(c.subject), c.relation, _norm(c.object)))
    return out


def _gold(g):
    return {(_norm(s), r, _norm(o)) for s, r, o in g}


async def _run_all():
    from services.audit import extract_claims
    return await asyncio.gather(*[extract_claims(text) for text, _ in CASES])


def test_extraction_precision_recall():
    results = asyncio.run(_run_all())
    tp = fp = fn = 0
    for (text, gold), claims in zip(CASES, results):
        got, want = _triples(claims), _gold(gold)
        tp += len(got & want)
        fp += len(got - want)
        fn += len(want - got)
        if got != want:
            print(f"\n• {text}\n    missing: {sorted(want - got, key=str)}\n    extra:   {sorted(got - want, key=str)}")
    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / (tp + fn) if tp + fn else 1.0
    print(f"\nextraction precision={precision:.3f} recall={recall:.3f} (tp={tp} fp={fp} fn={fn})")
    assert precision >= PRECISION_FLOOR and recall >= RECALL_FLOOR

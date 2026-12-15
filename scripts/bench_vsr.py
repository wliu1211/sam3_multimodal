"""
scripts/bench_vsr.py — Prove-it benchmark on VSR (Visual Spatial Reasoning).

Each VSR caption ("The cat is on the bed.") is a true/false spatial claim about a
COCO image. This script maps captions onto the verifier's v1 relations, runs the
same geometry the /audit endpoint uses, and reports the agreed metrics:

  * coverage, i.e. the share of claims that got a non-UNVERIFIABLE verdict
  * accuracy on covered claims
  * CONTRADICTED precision, #CONTRADICTED, and recall over false captions
    (the headline counts only with >= 50 CONTRADICTED verdicts)
  * left/right in its own row, excluded from the headline (VSR mixes frames of reference)
  * optional VLM baselines (--baselines), on all claims AND on the covered subset

Rules (eng review D11, D16, D18, D19, D21):
  * Tune thresholds on dev only (--tune). Test is evaluated with the saved thresholds.
  * SAM 3 detections are cached per (image, noun) under bench/cache/, so tuning reruns are
    geometry-only. --no-cache forces recompute.
  * VLM baselines are opt-in and resumable, keyed by (caption_id, provider).
  * --presence builds a COCO-val presence set and tunes presence thresholds.

Usage (from repo root, venv active):
  python scripts/bench_vsr.py --split dev --limit 50
  python scripts/bench_vsr.py --split dev --tune
  python scripts/bench_vsr.py --split test --baselines --providers claude,openai
  python scripts/bench_vsr.py --presence --presence-n 200
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import re
import sys
from pathlib import Path
from typing import Callable, Iterable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "backend"
for p in (str(BACKEND), str(ROOT / "sam3")):
    if p not in sys.path:
        sys.path.insert(0, p)

from services.geometry import (   # noqa: E402  (numpy-only import)
    Claim, Instance, RELATION_RULES, DEPTH_RELATIONS, PRESENCE,
    SUPPORTED, CONTRADICTED, UNVERIFIABLE, judge,
    RELATION_THRESHOLDS_PATH, PRESENCE_THRESHOLDS_PATH, load_relation_thresholds,
)

BENCH_DIR = ROOT / "bench"
CACHE_DIR = BENCH_DIR / "cache"
IMAGES_DIR = BENCH_DIR / "images"
COCO_DIR = BENCH_DIR / "coco"
VSR_REPO = "cambridgeltl/vsr_random"
HEADLINE_MIN_CONTRADICTED = 50
LEFT_RIGHT = {"left_of", "right_of"}

# VSR relation phrase -> (v1 relation, swap subject/object). Values must be
# RELATION_RULES keys or depth relations (enforced by tests/test_bench_mapping.py).
VSR_RELATION_MAP: dict[str, tuple[str, bool]] = {
    "left of": ("left_of", False),
    "at the left side of": ("left_of", False),
    "right of": ("right_of", False),
    "at the right side of": ("right_of", False),
    "above": ("above", False),
    "below": ("below", False),
    "on": ("on", False),
    "on top of": ("on", False),
    "under": ("under", False),
    "beneath": ("under", False),
    "in": ("in", False),
    "inside": ("in", False),
    "within": ("in", False),
    "contains": ("in", True),
    "next to": ("next_to", False),
    "beside": ("next_to", False),
    "adjacent to": ("next_to", False),
    "behind": ("behind", False),
    "in front of": ("in_front_of", False),
}
_PHRASES = sorted(VSR_RELATION_MAP, key=len, reverse=True)


# ── Caption parsing & mapping ─────────────────────────────────────────────────

def _clean_noun(s: str) -> str:
    s = s.strip().strip(".").strip().lower()
    return re.sub(r"^(the|a|an)\s+", "", s)


def parse_caption(caption: str) -> tuple[str, str, str] | None:
    """'The cat is on top of the bed.' -> ('cat', 'on top of', 'bed'). None if no known relation."""
    text = caption.strip().rstrip(".").strip()
    low = text.lower()
    for phrase in _PHRASES:
        for verb in (" is ", " are "):
            marker = f"{verb}{phrase} "
            idx = low.find(marker)
            if idx > 0:
                subj = _clean_noun(text[:idx])
                obj = _clean_noun(text[idx + len(marker):])
                if subj and obj:
                    return subj, phrase, obj
        marker = f" {phrase} "      # e.g. "The bowl contains the apple."
        idx = low.find(marker)
        if phrase == "contains" and idx > 0:
            return _clean_noun(text[:idx]), phrase, _clean_noun(text[idx + len(marker):])
    return None


def map_example(ex: dict) -> dict | None:
    """Turns a VSR row into a benchmark item, or None if its relation is out of scope."""
    caption = ex.get("caption", "")
    parsed = parse_caption(caption)
    phrase = (ex.get("relation") or (parsed[1] if parsed else "")).strip().lower()
    if phrase not in VSR_RELATION_MAP:
        return None
    subj = _clean_noun(ex.get("subj") or (parsed[0] if parsed else ""))
    obj = _clean_noun(ex.get("obj") or (parsed[2] if parsed else ""))
    if not subj or not obj:
        return None
    relation, swap = VSR_RELATION_MAP[phrase]
    if swap:
        subj, obj = obj, subj
    group = "depth" if relation in DEPTH_RELATIONS else ("left_right" if relation in LEFT_RIGHT else "headline")
    image = ex.get("image") or Path(ex.get("image_link", "")).name
    return {
        "id": f"{image}::{caption}",
        "image": image,
        "image_link": ex.get("image_link", ""),
        "caption": caption,
        "label": bool(int(ex["label"])) if "label" in ex else None,
        "vsr_relation": phrase,
        "claim": Claim(subject=subj, relation=relation, object=obj, text=caption),
        "group": group,
    }


def load_vsr(split: str) -> list[dict]:
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(repo_id=VSR_REPO, filename=f"{split}.jsonl", repo_type="dataset")
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def ensure_image(item: dict) -> Path:
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    dest = IMAGES_DIR / item["image"]
    if not dest.exists():
        import httpx
        url = item["image_link"] or f"http://images.cocodataset.org/train2017/{item['image']}"
        r = httpx.get(url, timeout=60, follow_redirects=True)
        r.raise_for_status()
        dest.write_bytes(r.content)
    return dest


# ── Detection cache ───────────────────────────────────────────────────────────

def _safe(s: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_.-]+", "_", s)


class DetectionCache:
    def __init__(self, root: Path = CACHE_DIR, enabled: bool = True):
        self.root = root
        self.enabled = enabled

    def path(self, image: str, noun: str) -> Path:
        return self.root / f"{_safe(Path(image).stem)}__{_safe(noun)}.npz"

    def load(self, image: str, noun: str) -> dict | None:
        p = self.path(image, noun)
        if not self.enabled or not p.exists():
            return None
        z = np.load(p, allow_pickle=False)
        shape = tuple(int(v) for v in z["shape"])
        n = int(z["scores"].shape[0])
        masks = np.unpackbits(z["masks"], count=n * shape[0] * shape[1]).reshape((n, *shape)) if n else np.zeros((0, *shape), np.uint8)
        return {
            "max_prob": float(z["max_prob"]),
            "instances": [{"id": f"{re.sub('[^a-z0-9]+', '-', noun.lower()).strip('-')}#{i}", "confidence": float(z["scores"][i]), "mask": masks[i]}
                          for i in range(n)],
        }

    def save(self, image: str, noun: str, det: dict, shape: tuple[int, int]) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        insts = det.get("instances", [])
        masks = np.stack([np.asarray(i["mask"]).astype(bool) for i in insts]) if insts else np.zeros((0, *shape), bool)
        np.savez_compressed(
            self.path(image, noun),
            max_prob=np.float32(det.get("max_prob", 0.0)),
            scores=np.array([i["confidence"] for i in insts], np.float32),
            shape=np.array(shape, np.int32),
            masks=np.packbits(masks.ravel()),
        )


Detector = Callable[[object, list[str]], dict]


def get_detections(image_name: str, nouns: list[str], load_image: Callable[[], object],
                   detector: Detector, cache: DetectionCache) -> dict:
    """Returns raw detections for every noun. Runs the detector once, only for uncached nouns."""
    out, missing = {}, []
    for n in dict.fromkeys(nouns):
        hit = cache.load(image_name, n)
        if hit is None:
            missing.append(n)
        else:
            out[n] = hit
    if missing:
        img = load_image()
        fresh = detector(img, missing)
        shape = (img.size[1], img.size[0])
        for n in missing:
            d = fresh.get(n, {"max_prob": 0.0, "instances": []})
            cache.save(image_name, n, d, shape)
            out[n] = d
    return out


def to_geometry(raw: dict) -> dict:
    return {noun: {"max_prob": d["max_prob"],
                   "instances": [Instance(id=i["id"], noun=noun, mask=np.asarray(i["mask"]).astype(bool),
                                          score=float(i["confidence"])) for i in d["instances"]]}
            for noun, d in raw.items()}


# ── Verifier run ──────────────────────────────────────────────────────────────

def run_verifier(items: list[dict], detector: Detector, cache: DetectionCache,
                 relation_thresholds: dict | None = None,
                 instance_filter: Callable[[dict, str, dict], dict] | None = None,
                 image_loader: Callable[[dict], object] | None = None) -> list[dict]:
    from collections import defaultdict
    by_image: dict[str, list[dict]] = defaultdict(list)
    for it in items:
        by_image[it["image"]].append(it)

    def _load(it):
        if image_loader:
            return image_loader(it)
        from PIL import Image
        return Image.open(ensure_image(it)).convert("RGB")

    rows = []
    for image, group in by_image.items():
        nouns = [n for it in group if it["claim"].relation in RELATION_RULES for n in it["claim"].nouns()]
        raw = get_detections(image, nouns, lambda: _load(group[0]), detector, cache) if nouns else {}
        if instance_filter and raw:
            raw = instance_filter(group[0], image, raw)
        dets = to_geometry(raw)
        for it in group:
            v = judge(it["claim"], dets, relation_thresholds=relation_thresholds)
            rows.append({
                "id": it["id"], "caption": it["caption"], "label": it["label"], "group": it["group"],
                "relation": it["claim"].relation, "status": v.status, "reason": v.reason,
                "margin": v.measurements.get("margin"),
            })
    return rows


def status_from_margin(margin, t_support: float, t_contra: float, original: str) -> str:
    if margin is None:
        return original
    if margin >= t_support:
        return SUPPORTED
    if margin <= t_contra:
        return CONTRADICTED
    return UNVERIFIABLE


# ── Metrics ───────────────────────────────────────────────────────────────────

def compute_metrics(rows: list[dict], baselines: dict[str, dict[str, bool | None]] | None = None) -> dict:
    n = len(rows)
    covered = [r for r in rows if r["status"] != UNVERIFIABLE]
    correct = [r for r in covered if (r["status"] == SUPPORTED) == bool(r["label"])]
    contra = [r for r in rows if r["status"] == CONTRADICTED]
    contra_ok = [r for r in contra if r["label"] is False]
    false_caps = [r for r in rows if r["label"] is False]
    m = {
        "n": n,
        "coverage": len(covered) / n if n else 0.0,
        "accuracy_covered": len(correct) / len(covered) if covered else None,
        "n_contradicted": len(contra),
        "contradicted_precision": len(contra_ok) / len(contra) if contra else None,
        "false_caption_recall": len(contra_ok) / len(false_caps) if false_caps else None,
        "headline_valid": len(contra) >= HEADLINE_MIN_CONTRADICTED,
        "vlm": {},
    }
    covered_ids = {r["id"] for r in covered}
    for prov, answers in (baselines or {}).items():
        def acc(subset):
            scored = [(answers.get(r["id"]), r["label"]) for r in subset if answers.get(r["id"]) is not None]
            return (sum(a == l for a, l in scored) / len(scored)) if scored else None
        m["vlm"][prov] = {"accuracy_all": acc(rows), "accuracy_covered": acc([r for r in rows if r["id"] in covered_ids])}
    return m


def _fmt(v) -> str:
    return "—" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))


def render_table(split: str, groups: dict[str, dict]) -> str:
    lines = [f"### VSR {split} — Prove-it verifier", "",
             "| Slice | n | coverage | acc. (covered) | #CONTRA | CONTRA precision | false-caption recall | headline valid |",
             "|---|---|---|---|---|---|---|---|"]
    for name, m in groups.items():
        lines.append(f"| {name} | {m['n']} | {_fmt(m['coverage'])} | {_fmt(m['accuracy_covered'])} | "
                     f"{m['n_contradicted']} | {_fmt(m['contradicted_precision'])} | {_fmt(m['false_caption_recall'])} | "
                     f"{'yes' if m['headline_valid'] else 'no (<' + str(HEADLINE_MIN_CONTRADICTED) + ')'} |")
    vlm_rows = [(name, prov, v) for name, m in groups.items() for prov, v in m["vlm"].items()]
    if vlm_rows:
        lines += ["", "| Slice | VLM | accuracy (all) | accuracy (verifier-covered subset) |", "|---|---|---|---|"]
        lines += [f"| {name} | {prov} | {_fmt(v['accuracy_all'])} | {_fmt(v['accuracy_covered'])} |" for name, prov, v in vlm_rows]
    lines += ["", "Headline = on/under/in/next_to/above/below. Left/right reported separately (VSR mixes frames of "
              "reference). Depth relations are always UNVERIFIABLE and excluded. Thresholds tuned on dev only."]
    return "\n".join(lines) + "\n"


# ── Threshold tuning (dev only) ───────────────────────────────────────────────

def tune_relations(rows: list[dict], min_precision: float = 0.8, min_count: int = 10) -> dict:
    grid = [round(x, 2) for x in np.arange(-1.0, 1.0001, 0.05)]
    out = {}
    for rel in RELATION_RULES:
        rr = [r for r in rows if r["relation"] == rel and r["margin"] is not None]
        if not rr:
            continue
        best_c = None
        for t in grid:
            if t > 0:
                break
            sel = [r for r in rr if r["margin"] <= t]
            if len(sel) >= min_count and sum(r["label"] is False for r in sel) / len(sel) >= min_precision:
                best_c = t
        best_s = None
        for t in reversed(grid):
            if best_c is not None and t <= best_c:
                break
            sel = [r for r in rr if r["margin"] >= t]
            if len(sel) >= min_count and sum(r["label"] is True for r in sel) / len(sel) >= min_precision:
                best_s = t
        rule = RELATION_RULES[rel]
        out[rel] = {"t_support": best_s if best_s is not None else rule.t_support,
                    "t_contra": best_c if best_c is not None else -1.01, "n_dev": len(rr)}
    return out


# ── VLM baselines (resumable) ─────────────────────────────────────────────────

def baseline_prompt(caption: str) -> str:
    return (f'Is this statement about the image true or false?\n"{caption}"\n'
            "Answer with exactly one word: true or false.")


def parse_true_false(text: str) -> bool | None:
    t = text.strip().lower()
    if t.startswith("true"):
        return True
    if t.startswith("false"):
        return False
    return None


def load_done(path: Path) -> dict[tuple[str, str], bool | None]:
    done = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done[(r["id"], r["provider"])] = r["answer"]
    return done


async def run_baselines(items: list[dict], providers: list[str], path: Path,
                        ask: Callable[[str, bytes, str, str], "asyncio.Future"], concurrency: int = 4,
                        image_bytes: Callable[[dict], tuple[bytes, str]] | None = None) -> dict[str, dict[str, bool | None]]:
    done = load_done(path)
    sem = asyncio.Semaphore(concurrency)
    path.parent.mkdir(parents=True, exist_ok=True)

    def _img(it):
        if image_bytes:
            return image_bytes(it)
        p = ensure_image(it)
        return p.read_bytes(), "image/png" if p.suffix.lower() == ".png" else "image/jpeg"

    async def one(it, prov):
        async with sem:
            data, mt = _img(it)
            try:
                ans = parse_true_false(await ask(prov, data, mt, baseline_prompt(it["caption"])))
            except Exception as e:   # recorded as unanswered, retried on next run
                print(f"[baseline] {prov} failed on {it['id']}: {e}")
                return
            done[(it["id"], prov)] = ans
            with open(path, "a") as f:
                f.write(json.dumps({"id": it["id"], "provider": prov, "answer": ans}) + "\n")

    todo = [(it, p) for it in items for p in providers if (it["id"], p) not in done]
    await asyncio.gather(*[one(it, p) for it, p in todo])
    result: dict[str, dict[str, bool | None]] = {p: {} for p in providers}
    for (cid, p), a in done.items():
        if p in result:
            result[p][cid] = a
    return result


async def _ask_provider(provider: str, data: bytes, media_type: str, prompt: str) -> str:
    from services import audit, openai_provider
    if provider == "claude":
        return await audit.ask_claude(data, media_type, prompt, max_tokens=50)
    if provider == "openai":
        return await openai_provider.ask(data, media_type, prompt, max_tokens=10)
    raise ValueError(provider)


# ── Presence set (COCO val) ───────────────────────────────────────────────────

def build_presence_set(n_images: int, seed: int = 0) -> list[dict]:
    """~n_images COCO val2017 images, each with up to 2 present and 2 absent categories."""
    ann = COCO_DIR / "annotations" / "instances_val2017.json"
    if not ann.exists():
        import httpx, zipfile, io
        COCO_DIR.mkdir(parents=True, exist_ok=True)
        print("[presence] downloading COCO annotations (~240MB, one time)...")
        r = httpx.get("http://images.cocodataset.org/annotations/annotations_trainval2017.zip", timeout=600)
        r.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(r.content)) as z:
            z.extract("annotations/instances_val2017.json", COCO_DIR)
    data = json.loads(ann.read_text())
    cats = {c["id"]: c["name"] for c in data["categories"]}
    present: dict[int, set] = {}
    for a in data["annotations"]:
        present.setdefault(a["image_id"], set()).add(cats[a["category_id"]])
    imgs = {i["id"]: i for i in data["images"] if i["id"] in present}
    rng = random.Random(seed)
    chosen = rng.sample(sorted(imgs), min(n_images, len(imgs)))
    items = []
    for iid in chosen:
        info = imgs[iid]
        pos = rng.sample(sorted(present[iid]), min(2, len(present[iid])))
        neg = rng.sample(sorted(set(cats.values()) - present[iid]), 2)
        for noun, label in [(p, True) for p in pos] + [(q, False) for q in neg]:
            items.append({"id": f"{info['file_name']}::{noun}", "image": info["file_name"], "image_link": info["coco_url"],
                          "caption": f"there is a {noun}", "label": label, "group": "presence",
                          "claim": Claim(subject=noun, relation=PRESENCE)})
    return items


def tune_presence(scores: list[tuple[float, bool]], min_precision: float = 0.9, min_count: int = 20) -> dict:
    best = None
    for t in [round(x, 3) for x in np.arange(0.0, 0.5, 0.01)]:
        sel = [lab for s, lab in scores if s <= t]
        if len(sel) >= min_count and sum(not l for l in sel) / len(sel) >= min_precision:
            best = t
    sel = [lab for s, lab in scores if best is not None and s <= best]
    return {"t_support": 0.5, "t_contra": best, "n": len(scores),
            "contradicted_precision": (sum(not l for l in sel) / len(sel)) if sel else None,
            "n_contradicted": len(sel)}


# ── Models / detector ─────────────────────────────────────────────────────────

def make_detector(clip: bool = False):
    from main import load_models
    from services.vision import detect_nouns
    models = load_models(include_ram=False)
    if models.get("sam3") is None:
        raise SystemExit("SAM 3 failed to load; see logs above.")
    return (lambda img, nouns: detect_nouns(img, nouns, models)), models


def make_clip_filter(models: dict, min_score: float = 0.5):
    from PIL import Image
    from services.vision import clip_score

    def _filter(item: dict, image: str, raw: dict) -> dict:
        img = Image.open(ensure_image(item)).convert("RGB")
        out = {}
        for noun, d in raw.items():
            keep = []
            for inst in d["instances"]:
                ys, xs = np.nonzero(inst["mask"])
                if xs.size == 0:
                    continue
                crop = img.crop((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))
                if clip_score(crop, noun, models) >= min_score:
                    keep.append(inst)
            out[noun] = {"max_prob": d["max_prob"], "instances": keep}
        return out
    return _filter


# ── CLI ───────────────────────────────────────────────────────────────────────

def main(argv: Iterable[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="dev", choices=["dev", "test", "train"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--tune", action="store_true", help="fit relation thresholds (dev only)")
    ap.add_argument("--clip", action="store_true", help="ablation: CLIP-filter instances")
    ap.add_argument("--baselines", action="store_true")
    ap.add_argument("--providers", default="claude,openai")
    ap.add_argument("--presence", action="store_true", help="build COCO presence set and tune presence thresholds")
    ap.add_argument("--presence-n", type=int, default=200)
    args = ap.parse_args(list(argv) if argv is not None else None)

    BENCH_DIR.mkdir(exist_ok=True)
    cache = DetectionCache(enabled=not args.no_cache)
    detector_state: dict = {}

    def detector(img, nouns):
        if "fn" not in detector_state:
            detector_state["fn"], detector_state["models"] = make_detector()
        return detector_state["fn"](img, nouns)

    if args.presence:
        items = build_presence_set(args.presence_n)
        scores = []
        for it in items:
            raw = get_detections(it["image"], [it["claim"].subject],
                                 lambda it=it: __import__("PIL.Image", fromlist=["Image"]).open(ensure_image(it)).convert("RGB"),
                                 detector, cache)
            scores.append((raw[it["claim"].subject]["max_prob"], it["label"]))
        res = tune_presence(scores)
        PRESENCE_THRESHOLDS_PATH.write_text(json.dumps(res, indent=2))
        print(json.dumps(res, indent=2))
        print(f"[presence] wrote {PRESENCE_THRESHOLDS_PATH}")
        return

    if args.tune and args.split != "dev":
        raise SystemExit("--tune is only allowed on the dev split (test is evaluated once).")

    items = [m for m in (map_example(ex) for ex in load_vsr(args.split)) if m]
    if args.limit:
        items = items[: args.limit]
    print(f"[bench] {len(items)} mapped VSR {args.split} claims")

    inst_filter = None
    if args.clip:
        if "fn" not in detector_state:
            detector_state["fn"], detector_state["models"] = make_detector()
        inst_filter = make_clip_filter(detector_state["models"])

    rel_thresholds = {} if args.tune else load_relation_thresholds()
    rows = run_verifier(items, detector, cache, relation_thresholds=rel_thresholds, instance_filter=inst_filter)

    if args.tune:
        tuned = tune_relations(rows)
        RELATION_THRESHOLDS_PATH.write_text(json.dumps(tuned, indent=2))
        print(f"[tune] wrote {RELATION_THRESHOLDS_PATH}")
        for r in rows:
            t = tuned.get(r["relation"])
            if t:
                r["status"] = status_from_margin(r["margin"], t["t_support"], t["t_contra"], r["status"])

    suffix = "_clip" if args.clip else ""
    (BENCH_DIR / f"results_{args.split}{suffix}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))

    baselines = None
    if args.baselines:
        provs = [p.strip() for p in args.providers.split(",") if p.strip()]
        baselines = asyncio.run(run_baselines(items, provs, BENCH_DIR / f"baselines_{args.split}.jsonl", _ask_provider))

    groups = {
        "headline": [r for r in rows if r["group"] == "headline"],
        "left/right": [r for r in rows if r["group"] == "left_right"],
    }
    metrics = {k: compute_metrics(v, baselines) for k, v in groups.items() if v}
    table = render_table(args.split + (" (+CLIP)" if args.clip else ""), metrics)
    (BENCH_DIR / f"README_table_{args.split}{suffix}.md").write_text(table)
    print(table)


if __name__ == "__main__":
    main()

"""
scripts/label_real_claims.py — real-description precision (eng review D15).

VSR is about 50% false captions. Real Claude/GPT descriptions are mostly true, so
VSR precision overstates how often a demo "bust" is right. This tool measures it
on real VLM output:

  1. collect: run /audit's pipeline on every image in a folder (e.g. 10 demo
     photos + 10 random COCO val photos) and write one JSONL row per claim to
     bench/real_claims_labels.jsonl with "label": null.
  2. label by hand: set "label" to true (the claim is correct about the photo)
     or false, looking at the image. Leave null to skip a claim.
  3. report: print CONTRADICTED precision and the false-CONTRADICTED rate on real
     descriptions, plus a markdown block to paste into the README next to the VSR table.

Usage:
  python scripts/label_real_claims.py collect --images path/to/photos --providers claude,openai
  python scripts/label_real_claims.py report
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT / "backend"), str(ROOT / "sam3")):
    if p not in sys.path:
        sys.path.insert(0, p)

LABELS = ROOT / "bench" / "real_claims_labels.jsonl"
EXTS = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp"}


def collect(images_dir: Path, providers: list[str]) -> None:
    from main import load_models
    from services.audit import run_audit

    models = load_models(include_ram=False)
    done = set()
    if LABELS.exists():
        done = {json.loads(l)["image"] for l in LABELS.read_text().splitlines() if l.strip()}
    LABELS.parent.mkdir(parents=True, exist_ok=True)
    for img in sorted(images_dir.iterdir()):
        if img.suffix.lower() not in EXTS or img.name in done:
            continue
        print(f"[collect] {img.name}")
        out = asyncio.run(run_audit(img.read_bytes(), EXTS[img.suffix.lower()], providers, "", models))
        with open(LABELS, "a") as f:
            for entry in out["providers"]:
                if entry["status"] != "ok":
                    print(f"   {entry['provider']}: {entry['error']}")
                for c in entry["claims"]:
                    f.write(json.dumps({"image": img.name, "provider": entry["provider"], "text": c["text"],
                                        "subject": c["subject"], "relation": c["relation"], "object": c["object"],
                                        "status": c["status"], "reason": c["reason"], "label": None}) + "\n")
    print(f"[collect] wrote {LABELS} — now set each \"label\" to true/false by looking at the photos.")


def report() -> str:
    rows = [json.loads(l) for l in LABELS.read_text().splitlines() if l.strip()]
    labelled = [r for r in rows if r["label"] is not None]
    contra = [r for r in labelled if r["status"] == "CONTRADICTED"]
    true_claims = [r for r in labelled if r["label"] is True]
    false_claims = [r for r in labelled if r["label"] is False]
    false_busts = [r for r in contra if r["label"] is True]
    prec = (len(contra) - len(false_busts)) / len(contra) if contra else None
    fc_rate = len(false_busts) / len(true_claims) if true_claims else None
    vlm_err = len(false_claims) / len(labelled) if labelled else None
    images = len({r["image"] for r in labelled})
    fmt = lambda v: "—" if v is None else f"{v:.3f}"
    md = "\n".join([
        "### Real VLM descriptions (hand-labelled)", "",
        "| images | labelled claims | VLM error rate | #CONTRADICTED | CONTRADICTED precision | false-CONTRADICTED rate (on true claims) |",
        "|---|---|---|---|---|---|",
        f"| {images} | {len(labelled)} | {fmt(vlm_err)} | {len(contra)} | {fmt(prec)} | {fmt(fc_rate)} |",
        "",
        f"{len(rows) - len(labelled)} claims left unlabelled.",
    ])
    print(md)
    return md


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--images", type=Path, required=True)
    c.add_argument("--providers", default="claude,openai")
    sub.add_parser("report")
    args = ap.parse_args()
    if args.cmd == "collect":
        collect(args.images, [p.strip() for p in args.providers.split(",") if p.strip()])
    else:
        report()


if __name__ == "__main__":
    main()

# sam3_enhanced

Natural-language visual queries on top of SAM 3: compositional search ("house with car in driveway"),
scene graphs, activity discovery, and **Prove-it**, an auditor that checks what vision-language
models say about an image against pixel masks.

## Prove-it: pixel-grounded verdicts for VLM claims

Ask Claude and GPT to describe a photo. Prove-it extracts their spatial claims and checks each one
against SAM 3 masks:

- **SUPPORTED** — the geometry agrees
- **CONTRADICTED** — every detected subject/object pair disagrees
- **UNVERIFIABLE** — borderline geometry, objects not confidently found, or depth relations
  (behind / in front of) that 2D masks can't settle

Verdicts come from explicit mask measurements, not another model. Click a claim to see both masks
and the numbers behind the verdict, for example "contact gap 142 px".

v1 relations: `left_of, right_of, above, below, on, under, in, next_to`, plus presence (`exists`).
The rules live in [`backend/services/geometry.py`](backend/services/geometry.py) (numpy only).

### Run it

```bash
./run.sh                 # backend :8000 + frontend :5173, then open the "Prove-it" tab
```

Keys (in `backend/.env`):
- `ANTHROPIC_API_KEY` is **required** for any audit, because claim extraction always uses Claude.
- `OPENAI_API_KEY` is optional; without it, GPT is shown as unavailable.

Models can be overridden with `AUDIT_CLAUDE_MODEL`, `AUDIT_EXTRACT_MODEL` and `AUDIT_OPENAI_MODEL`
(defaults: `claude-opus-5-5`, `claude-opus-5-5`, `gpt-4o`).

API: `POST /api/audit` (multipart: `image`, `providers=claude,openai`, optional `claims`),
`GET /api/audit/providers`, `GET /api/audit/{id}` (in-memory, 10 min).

### Benchmark (VSR)

```bash
python scripts/bench_vsr.py --split dev --limit 50      # smoke run
python scripts/bench_vsr.py --split dev --tune           # fit thresholds (dev only)
python scripts/bench_vsr.py --split test                 # evaluate once with saved thresholds
python scripts/bench_vsr.py --split test --baselines     # + Claude/GPT true/false baselines (paid, resumable)
python scripts/bench_vsr.py --split dev --clip           # ablation: CLIP-filter instances
python scripts/bench_vsr.py --presence                   # COCO-val presence set -> presence thresholds
```

Reporting rules:
- Headline numbers exclude left/right, because VSR mixes frames of reference. Left/right gets its own row.
- The headline counts only with ≥ 50 CONTRADICTED verdicts.
- VLM accuracy is reported on all claims **and** on the verifier-covered subset.
- SAM 3 detections are cached in `bench/cache/`, so tuning reruns are geometry-only.
- Presence CONTRADICTED stays off until `--presence` writes tuned thresholds.

| Result | Status |
|---|---|
| VSR test table (`bench/README_table_test.md`) | _not run yet_ |
| Real-description precision (`scripts/label_real_claims.py report`) | _not labelled yet_ |

Why the second row matters: VSR is about 50% false captions, while real VLM descriptions are mostly
true, so VSR precision overstates how often a demo "bust" is right. `scripts/label_real_claims.py`
collects every claim from real Claude/GPT descriptions for you to hand-label, then reports
real-world CONTRADICTED precision.

### Tests

```bash
pytest                                  # unit tests (fast; geometry tests need numpy only)
pytest -m eval tests/eval_claims.py -s  # live claim-extraction eval (needs ANTHROPIC_API_KEY, costs cents)
```

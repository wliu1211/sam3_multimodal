# TODOS

## Prove-it

### Local open-weights VLM baseline (Qwen-VL)

**What:** Add an open-weights VLM provider to `backend/services/audit.py` and a matching VSR baseline row.

**Why:** An open model row makes the benchmark table more complete and reproducible without API keys.

**Context:** Deferred during the 2026-12-14 eng review (D1) because of out-of-memory risk next to SAM3 + CLIP + RAM++ on a shared GPU. It would be very slow on this CUDA-less Mac. Start by measuring memory headroom on a CUDA box, then load the model lazily, only on request.

**Effort:** M
**Priority:** P3
**Depends on:** M2 bench harness with resumable baselines (D11)

### Persistent audit history (audit_log table)

**What:** An `audit_log` table (id, providers, claim/verdict counts, created_at), an insert on `/audit`, a history endpoint and a UI list.

**Why:** Lets you revisit past audits and collect real-world busts over time, which could feed future labeled data.

**Context:** Dropped from v1 in D22 because `query_log` requires `prompt`/`base_class` NOT NULL (`backend/db/database.py:19-29`). Start from the `insert_query_log` pattern in `backend/db/queries.py`.

**Effort:** M
**Priority:** P3
**Depends on:** M3 `/audit` endpoint

## Completed

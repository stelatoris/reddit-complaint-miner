# Mission

> The thread. Read first, always. Update whenever reality drifts from what's written here.

---

## Overall Goal

A personal tool for continuous pain point discovery. Scans Reddit daily for complaints, accumulates them over time, clusters them by underlying job, scores them by potential, and surfaces the most promising product opportunities through an intuitive dashboard. The gold nuggets should be impossible to miss.

**Who it's for:** Hasan — feeding his product discovery pipeline.
**Not a product:** This is a personal tool. No multi-user, no auth, no monetization.

---

## Current Phase

**Phase 2 — v2 Architecture (Living Accumulator)** — Phase 1 (scan → markdown report) is complete and working. Now evolving into a persistent system with SQLite storage, clustering, scoring, and a dashboard.

---

## Active Task

Design and build v2 — the living accumulator. Key changes:

1. SQLite database replaces standalone markdown reports — pain points accumulate across scans
2. Enriched extraction prompt — capture workaround signals, existing solutions mentioned, WTP indicators per post
3. Clustering module — LLM groups pain points by underlying job, scores clusters
4. Dashboard as primary view — bubble chart (frequency × severity × engagement), ranked cluster cards with signal tags and scoring bars
5. Scan config moves to secondary page; dashboard is the landing page
6. Markdown reports become exports, not primary output

---

## Architecture (v2)

### Data Model (SQLite)

- `posts` — id, subreddit, title, body, score, num_comments, url, created_utc, author, vader_compound, scanned_at
- `pain_points` — id, canonical_text, category, severity, embedding (BLOB, 384 floats), first_seen, last_seen, sighting_count
- `sightings` — id, pain_point_id, post_id, quote, workaround, existing_solutions, wtp_signal, extracted_at
- `clusters` — id, name, job_description, composite_score, created_at, updated_at
- `cluster_members` — pain_point_id, cluster_id

**Key change from initial design:** Pain points and sightings are now separate tables. A "pain point" is a unique complaint (e.g., "calendar tools don't sync reliably"). Each Reddit post that expresses that complaint is a "sighting." This enables accurate frequency counting and preserves per-post evidence while deduplicating the underlying pain.

### Pain Point Deduplication (Semantic Matching)

**Problem:** Each scan extracts pain points from new posts. Many will express complaints we've already captured. We need to merge duplicates without sending the entire pain point list to the LLM (context grows unbounded, expensive).

**Solution:** Local sentence embeddings for cheap semantic matching.

- **Model:** `all-MiniLM-L6-v2` via `sentence-transformers` — 80MB model, runs on CPU, ~10ms per sentence, produces 384-dim vectors
- **Storage:** Embedding stored as BLOB in `pain_points.embedding` column (~1.5KB per pain point)
- **Match flow per extracted pain:**
  1. Haiku extracts pain point from post (same as v1 — LLM never sees existing list)
  2. Compute embedding locally via sentence-transformers
  3. Load all existing embeddings from DB, compute cosine similarity
  4. If similarity > **0.82** → match. Add as new sighting to existing pain point, increment `sighting_count`, update `last_seen`
  5. If similarity **0.75–0.82** → flag as "possible duplicate" for manual review
  6. If similarity < **0.75** → new pain point. Insert with its embedding.

**Why this over LLM-based matching:**
- Cost: $0 (runs locally) vs. growing token costs as pain list expands
- Speed: cosine similarity over 10K embeddings takes <1 second
- Scale: works fine up to ~100K pain points. Beyond that, add approximate nearest neighbor (FAISS/Annoy), but that's a much-later problem.

**Thresholds (0.82 / 0.75) are starting points.** Will tune based on observed merge quality. The review zone (0.75–0.82) prevents bad auto-merges while we calibrate.

**Dependency:** `sentence-transformers` added to requirements. First run downloads model (~80MB), then cached locally.

### Pipeline (daily flow)

1. Scanner runs → new posts fetched (dedup by post URL)
2. VADER pre-filter → negative posts sent to Haiku for pain point extraction
3. Each extracted pain point → embed locally → cosine match against existing pain points in DB
4. Match → new sighting linked to existing pain point. No match → new pain point created.
5. Unclustered pain points get assigned to existing clusters or seed new ones (LLM pass — future module)
6. Cluster scores recalculate (frequency, avg severity, total engagement, WTP signals, solution gap, subreddit spread)
7. Dashboard reflects current state

### Scoring Dimensions (per cluster)

- **Frequency** — count of independent voices (unique posts)
- **Avg severity** — mean severity across pain points (1-5)
- **Total engagement** — sum of (upvotes + comments) across posts
- **Subreddit spread** — distinct subreddits (universality signal)
- **Willingness to pay** — workarounds described, paying for bad solutions, explicit WTP language
- **Solution gap** — existing tools mentioned negatively, failed solutions cited
- **Composite score** — weighted combination, 0-100

### Dashboard Design (mockup approved)

- Top: metric cards (clusters, pain points, avg severity, high-potential count)
- Middle: bubble chart — x=frequency, y=severity, size=engagement. Top-right = gold zone
- Bottom: cluster cards ranked by composite score, scoring bars + signal tags
- "Generate brief" button per cluster → one-pager for product discovery

### Tech Stack

- Python, FastAPI, SQLite (single file DB)
- httpx for Reddit public JSON (no API key needed)
- VADER for sentiment pre-filter
- Anthropic Claude Haiku for extraction + clustering
- Jinja2 templates + vanilla JS for UI

---

## Key Decisions

1. **No Reddit API key** — public `.json` endpoints. 10 req/min by IP. Reddit killed self-service keys Nov 2025.
2. **Browser User-Agent** — Cloudflare blocks bot UAs on Reddit .json endpoints. Using Safari UA.
3. **Fresh httpx client per subreddit** — Cloudflare flags reused connections across subs as bot traffic.
4. **VADER + LLM two-stage** — VADER pre-filter is fast/free, LLM only processes negatives. ~$5-10/month.
5. **Personal tool** — no auth, no multi-user, no commercial API tier.
6. **Enriched extraction prompt** — v2 adds workaround, existing_solutions, wtp_signal fields (not yet implemented).
7. **Local sentence embeddings for dedup** — `all-MiniLM-L6-v2` (384-dim, CPU, ~10ms/sentence). Avoids sending growing pain point list to LLM. Cosine similarity matching with 0.82 auto-merge threshold and 0.75–0.82 review zone.
8. **Pain points vs. sightings split** — a pain point is a unique complaint; sightings are individual Reddit posts expressing it. Enables accurate frequency counting without double-counting rephrased duplicates.

---

## Tangent Stack

_(empty)_

---

## Last Session Ended

- **Completed:** v1 built and working. Reworked from PRAW to public JSON endpoints. Moved to AI-Apps. Designed v2 architecture. Dashboard mockup approved. Identified data gaps. Project memory scaffolded. Designed pain point dedup system (sentence embeddings + cosine similarity). Split data model into pain_points + sightings tables. **Modules 1–5 shipped test-first** — `db.py` (25), `extraction.py` (26), `embeddings.py` (17), `dedup.py` (11), `pipeline.py` (8), and **Module 5 API + UI**: `/api/pain-points` with sort/filter/pagination, `/api/pain-points/{id}` with sightings joined to posts, `/api/scans`, plus `/pain-points` HTML page with sortable card list, filters, and click-through detail modal. Tab nav on both pages. 14 new API tests using FastAPI TestClient + monkeypatched DB_PATH. Real-data threshold calibration applied (0.70/0.55), three real scans validated end-to-end, including the post-skip filter and the emit-before-write fix. 103/103 tests green.
- **Next:** Module 6 — scan history view as a third tab (lightweight table). Then Module 7 — clustering module (LLM groups pain_points by underlying job). Then Module 8 — dashboard with bubble chart + composite scores. Then automation (cron-style scheduled runs).
- **Blocked on:** Nothing.

---

## Build Order (v2 modules)

1. **SQLite layer** — schema, migrations, CRUD helpers for new data model
2. **Enriched extraction prompt** — workaround, existing_solutions, wtp_signal fields
3. **Embedding + dedup module** — sentence-transformers integration, cosine matching, sighting merge logic
4. **Pain point list view** — the fundamental UI showing accumulated pain points, sortable by frequency/severity/recency
5. **Clustering module** — LLM groups pain points by underlying job
6. **Dashboard** — bubble chart, cluster cards, composite scores
7. **Daily scan automation** — cron/scheduler for hands-off daily runs

Each module is independently testable. 1–3 are backend, 4–6 are frontend, 7 is ops.

---

## Change Log

- **2026-05-04** — Project created. v1 complete (scan → markdown). v2 architecture designed. Project memory scaffolded.
- **2026-05-04** — Designed pain point dedup system: sentence embeddings (all-MiniLM-L6-v2), cosine similarity matching, 0.82/0.75 thresholds. Split data model into pain_points + sightings. Documented build order.
- **2026-05-04** — Module 1 (`db.py`) shipped test-first. Adopted TDD for all v2 modules going forward. Two architectural decisions logged that diverge from SPEC-V2: (1) compute pain_point aggregates on read instead of caching; (2) enforce SQLite foreign keys on every connection. Added `tests/` directory and `requirements-dev.txt` with pytest.
- **2026-05-04** — Module 2 (`extraction.py`) shipped test-first. Carved prompt + parse + normalize out of app.py (770 → 663 lines). Added v2 fields `workaround`, `existing_solutions`, `wtp_signal` to the extraction schema with non-null examples in 3 of 5 few-shot demonstrations. 26 new tests, 51/51 passing total.
- **2026-05-04** — Module 3 (`embeddings.py`) shipped test-first. Wraps sentence-transformers `all-MiniLM-L6-v2` with `embed_text`/`embed_batch`/`cosine_similarity`/`find_best_match`/`embedding_to_bytes`/`bytes_to_embedding` plus a session-scoped pytest fixture for the model. Added `sentence-transformers==3.3.1` and `numpy>=1.26` to requirements (pulls torch). Semantic-sanity test confirms our 0.82/0.75 thresholds discriminate a real OneDrive-Explorer-crash pair from an unrelated Linux question. 17 new tests, 68/68 passing total.
- **2026-05-05** — Module 4 (`dedup.py` + pipeline wiring) shipped test-first. `classify_pain_match` is a pure decision function: takes pain text + embed_fn + db_path, returns `{action, pain_point_id, similarity, embedding}`. Tests use synthetic unit vectors with known cosine to a reference, exercising boundaries and inactive-pain handling. `app.py` now opens a scan record on start, runs `_persist_and_dedup` after extraction, and closes the scan record with new/matched/review counts. DB writes are best-effort under a `DB_ENABLED` flag. UI receives `dedup` events live. 11 new tests, 79/79 passing.
- **2026-05-05** — Real-data calibration patch after two consecutive r/software scans showed thresholds were too tight. Three changes test-first: (1) lowered AUTO_MERGE_THRESHOLD 0.82→0.70, REVIEW_THRESHOLD 0.75→0.55 — decision logged with calibration data. (2) Added `db.get_processed_post_ids()` and `pipeline.filter_already_extracted()` to skip re-extraction of posts already mined in earlier scans (avoids wasted LLM calls and dup-sighting churn). (3) Extracted `_persist_and_dedup` → `pipeline.persist_and_dedup` so it's importable in tests; in the move, fixed a cosmetic bug where dedup events were silently dropped when the sighting write hit UNIQUE(pp, post) — now the dedup event always fires, the write may then fail and log separately. 10 new tests (2 in test_db, 8 in test_pipeline), 89/89 passing.
- **2026-05-05** — Module 5 (pain-points list view) shipped test-first. New routes: `/pain-points` (HTML), `/api/pain-points` (sort/filter/pagination), `/api/pain-points/{id}` (sightings joined to posts), `/api/scans`. Extended `db.get_pain_points` with `category`, `min_severity` filters and a `subreddit_spread` aggregate. New template `pain_points.html` with stats bar, filter row, sortable card list, and click-through detail modal showing all sightings with workaround/existing_solutions/wtp_signal/product_idea per sighting. Tab nav added to both index and pain_points pages. 14 new API tests using `fastapi.testclient.TestClient` with a monkeypatched `app.DB_PATH` per-test fixture. 103/103 passing.
- **2026-05-10** — Saved-subreddits library shipped test-first (UX feature, not a numbered module). New `saved_subreddits` table + `add/list/remove_saved_subreddit` helpers with name normalization (lowercase, strip `r/`, strip whitespace) and `get_last_subreddits()` derived from the most recent `scans` row. New endpoints: `GET/POST /api/saved-subreddits`, `DELETE /api/saved-subreddits/{name:path}`, `GET /api/last-subreddits`. Form on `/` now pre-fills with last-used subs and shows the saved library as click-to-toggle chips below the input; `+ Save` button stores the field, `×` on each chip removes from the library. 19 new tests (10 db + 9 api), 122/122 passing. Note `:path` converter on the DELETE route — without it FastAPI/Starlette routes URL-encoded `%2F` as a path separator and the handler 404s.

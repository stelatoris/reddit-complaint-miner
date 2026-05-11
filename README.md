# Reddit Complaint Miner

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A continuous pain-point discovery tool. Scans Reddit for complaints, extracts pain points with an LLM, deduplicates them semantically across scans, and surfaces the most promising product opportunities through a local web UI.

Built as a personal product-discovery tool — single-user, no auth, no hosted version. Runs on your laptop against the subreddits you care about. MIT-licensed; fork and adapt freely.

---

## What it does

1. **Fetches** posts from a list of subreddits via Reddit's public `.json` endpoints (no API key needed)
2. **Filters** by sentiment with VADER (cheap, runs locally) so the LLM only sees plausible complaints
3. **Extracts** structured pain points with Claude Haiku — each pain comes with severity, category, mentioned workarounds, existing solutions, and willingness-to-pay signals
4. **Deduplicates** new pain points against everything mined before using local sentence embeddings (`all-MiniLM-L6-v2`) — no growing prompt context, no growing LLM cost
5. **Accumulates** everything in a single SQLite file that grows over time
6. **Surfaces** the data through three tabs: scan config + live log, accumulated pain-point list (with solution-density signals), and a per-scan funnel diagnostics page

---

## Quickstart

Requires Python 3.10+.

```bash
git clone <this-repo> reddit-complaint-miner
cd reddit-complaint-miner

python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

cp config.example.json config.json
# Edit config.json — paste your Anthropic API key

python app.py
# → http://localhost:8899
```

First run downloads the ~80 MB `all-MiniLM-L6-v2` model and initialises `data/miner.db`. Both are git-ignored.

---

## The three tabs

### Scan (`/`)

Configure subreddits, keywords, time range, VADER threshold, and filter mode, then run. Streams a live NDJSON log so you can watch each post be fetched, scored, sent to the LLM, and classified by dedup. Saved-subreddit chips below the input let you pick from a persistent library; the field auto-fills with the last-used set.

### Pain Points (`/pain-points`)

The accumulated list, sorted by sightings, severity, recency, or **open opportunities** (fewest existing solutions mentioned). Each card shows three solution-awareness badges:
- 📦 N **solutions** — sightings that mentioned an existing tool
- 🛠️ N **workarounds** — sightings that described a workaround
- 💰 N **WTP** — sightings with willingness-to-pay signal

Click a card for the full sighting-by-sighting breakdown. Filter by category, min severity, or max solutions to focus on greenfield pains.

### Diagnostics (`/diagnostics`)

Per-scan funnel showing where posts are lost: **Fetched → Skipped (already mined) → Into VADER → Dropped → Sent to LLM → 0 pains → ≥1 pain → Total pains → new / matched / review**. Inline alerts fire when any stage drops >85% or the LLM returns zero on >60% of inputs. Every stage row is clickable — the modal shows the actual posts (with body preview + persisted VADER score) or sightings (with workaround / existing-solutions / WTP signals + dedup-action badge), so you can audit recall directly.

---

## Architecture

```
fetch_posts (httpx + Reddit .json)
       ↓
filter_already_extracted   ← skips posts already mined in prior scans
       ↓
filter_by_sentiment (VADER)
       ↓
extract_pain_points (Claude Haiku)
       ↓
persist_and_dedup
   ├─ embed each pain locally (sentence-transformers)
   ├─ cosine-match against existing pain_points
   ├─ merge into existing (matched) or create new (new / review)
   └─ write sighting + scan_post records
```

**Data model** (single SQLite file at `data/miner.db`):

| Table | Purpose |
|---|---|
| `posts` | Catalog of every Reddit post we've ever fetched |
| `pain_points` | Unique complaints, with embedding for dedup |
| `sightings` | Individual post-expressions of a pain point — preserves per-post evidence |
| `scans` | One row per scan run, with funnel counts |
| `scan_posts` | (scan_id, post_id, stage) — backs the clickable funnel modal |
| `saved_subreddits` | Persistent library of subreddits |

**Pain points vs. sightings.** A pain point is the unique complaint ("calendar tools don't sync reliably"). A sighting is one Reddit post expressing it. This split lets us count distinct voices accurately while still showing per-post evidence — and gives us natural grouping for solution-awareness signals.

**Dedup thresholds.** Currently `auto-merge ≥ 0.70` cosine, `review zone 0.55–0.70`, `< 0.55 = new`. Calibrated against real r/software paraphrases — see `docs/decisions/dedup-thresholds-tuning.md`.

---

## Configuration

`config.json` (copy from `config.example.json`):

```json
{
  "anthropic": {
    "api_key": "sk-ant-...",
    "model": "claude-haiku-4-5-20251001"
  },
  "defaults": {
    "subreddits": ["software"],
    "keywords": ["frustrated", "annoying", "hate", "..."],
    "posts_per_subreddit": 50,
    "vader_threshold": -0.3,
    "time_filter": "week"
  }
}
```

`config.json` is git-ignored. Multi-word keywords are auto-quoted before being sent to Reddit's search — see `docs/quirks/reddit-search-multiword-keywords.md`.

---

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```

Test files mirror the modules: `test_db.py`, `test_extraction.py`, `test_embeddings.py`, `test_dedup.py`, `test_pipeline.py`, `test_api.py`. The project is built test-first — see `docs/recipes/tdd-loop-for-v2-modules.md`.

---

## Project documentation

Living docs are in `docs/`:

- `MISSION.md` — overall goal, current phase, change log
- `INDEX.md` — auto-generated index of every entry below (regenerate with `python3 ~/Documents/claude-workspace/scripts/regen-project-index.py .`)
- `decisions/` — architectural choices with reasoning
- `quirks/` — non-obvious external behavior (Reddit Cloudflare detection, sentence-transformers paraphrase ceiling, multi-word keyword quoting)
- `recipes/` — verified procedures (TDD loop)

---

## License

MIT — see [LICENSE](LICENSE). You can use, modify, and redistribute this freely; just keep the copyright notice.

---

## What's next

See `docs/MISSION.md`. Short list:

- **Clustering** — LLM groups related pain points by underlying job, computes a composite score per cluster
- **Dashboard** — bubble chart (frequency × severity × engagement) replacing the list view as the landing page
- **Daily automation** — cron-style scheduled scans
- **Accuracy work** — VADER hold-out audit, manual labeling queue, comparative re-extraction with Sonnet

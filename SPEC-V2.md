# Reddit Complaint Miner — v2 Build Spec

> Hand this file to Claude Code. It contains everything needed to build v2.
> Project root: `~/Documents/Apps/AI-Apps/reddit-complaint-miner/`

---

## What Exists (v1 — DO NOT BREAK)

A working FastAPI web app that scans Reddit for complaints and produces markdown reports.

**Files:**
- `app.py` — the entire backend (770 lines). FastAPI app on port 8899.
- `templates/index.html` — dark-themed web UI with config panel, live log, markdown viewer, saved reports.
- `config.json` / `config.example.json` — only needs Anthropic API key. No Reddit credentials.
- `requirements.txt` — fastapi, uvicorn, httpx, vaderSentiment, anthropic, jinja2, python-multipart.
- `output/` — scan reports (`.md`) and activity logs (`.log`).
- `docs/` — project memory (MISSION.md, decisions, quirks). Read-only reference, don't modify.

**Current pipeline:**
1. Fetch posts from Reddit via public `.json` endpoints (no API key — see quirks below)
2. VADER sentiment pre-filter (three modes: compound, neg, none)
3. Claude Haiku extracts structured pain points (concurrent, 6 threads)
4. Generate markdown report, save to `output/`
5. Stream all events to UI via NDJSON

**Critical quirks (already handled in v1 code, preserve this behavior):**
- Reddit Cloudflare blocks bot User-Agents → use browser UA string (Safari)
- Cloudflare flags connection reuse across subreddits → fresh `httpx.Client` per subreddit
- 6.5s delay between Reddit requests (10 req/min IP limit)

**v1 stays functional.** The scan page must keep working exactly as it does now. v2 adds persistence and new views alongside it.

---

## What to Build (v2)

Transform the one-shot scan tool into a **living accumulator** — pain points persist in SQLite, deduplicate across scans via semantic embeddings, and surface through a sortable/filterable list view.

### Build Order

Build these modules sequentially. Each is independently testable.

1. **SQLite database layer** (`db.py`)
2. **Enriched extraction prompt** (modify existing prompt in `app.py`)
3. **Embedding + dedup module** (`embeddings.py`)
4. **Wire into pipeline** (modify `app.py` to store results in DB after each scan)
5. **Pain point list view** (new page/tab in the UI)
6. **Scan history view** (lightweight — list of past scans with stats)

Modules 1–4 are backend. Module 5–6 are frontend.

---

## Module 1: SQLite Database Layer (`db.py`)

Create `db.py` in project root. Single-file module, no ORM.

### Schema

```sql
CREATE TABLE IF NOT EXISTS posts (
    id TEXT PRIMARY KEY,              -- Reddit post ID (e.g., "1k3x9f")
    subreddit TEXT NOT NULL,
    title TEXT NOT NULL,
    body TEXT,
    score INTEGER DEFAULT 0,
    num_comments INTEGER DEFAULT 0,
    url TEXT NOT NULL UNIQUE,
    created_utc TEXT,                 -- ISO 8601
    author TEXT,
    vader_compound REAL,
    scanned_at TEXT NOT NULL          -- ISO 8601, when we fetched it
);

CREATE TABLE IF NOT EXISTS pain_points (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    canonical_text TEXT NOT NULL,      -- the "pain" string from first sighting
    category TEXT NOT NULL,            -- UX, pricing, missing-feature, etc.
    severity REAL NOT NULL,            -- avg severity across sightings (1-5)
    embedding BLOB,                   -- 384 x float32 = 1536 bytes
    first_seen TEXT NOT NULL,          -- ISO 8601
    last_seen TEXT NOT NULL,           -- ISO 8601
    sighting_count INTEGER DEFAULT 1,
    status TEXT DEFAULT 'active'       -- active, reviewed, archived
);

CREATE TABLE IF NOT EXISTS sightings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    pain_point_id INTEGER NOT NULL REFERENCES pain_points(id),
    post_id TEXT NOT NULL REFERENCES posts(id),
    quote TEXT,                        -- verbatim quote from post
    pain_text TEXT NOT NULL,           -- the extracted pain string for this sighting
    severity INTEGER NOT NULL,         -- severity for THIS sighting (1-5)
    category TEXT NOT NULL,
    affected_software TEXT,
    product_idea TEXT,                 -- nullable
    workaround TEXT,                   -- new v2 field
    existing_solutions TEXT,           -- new v2 field
    wtp_signal TEXT,                   -- new v2 field (willingness to pay)
    extracted_at TEXT NOT NULL,        -- ISO 8601
    UNIQUE(pain_point_id, post_id)    -- one sighting per pain per post
);

CREATE TABLE IF NOT EXISTS scans (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at TEXT NOT NULL,
    completed_at TEXT,
    subreddits TEXT NOT NULL,          -- JSON array
    keywords TEXT NOT NULL,            -- JSON array
    posts_per_sub INTEGER,
    time_filter TEXT,
    vader_threshold REAL,
    filter_mode TEXT,
    posts_fetched INTEGER DEFAULT 0,
    posts_after_vader INTEGER DEFAULT 0,
    pain_points_found INTEGER DEFAULT 0,
    new_pain_points INTEGER DEFAULT 0, -- newly created (not matched to existing)
    matched_sightings INTEGER DEFAULT 0, -- matched to existing pain points
    status TEXT DEFAULT 'running'      -- running, completed, failed
);

-- Performance indexes
CREATE INDEX IF NOT EXISTS idx_sightings_pain_point ON sightings(pain_point_id);
CREATE INDEX IF NOT EXISTS idx_sightings_post ON sightings(post_id);
CREATE INDEX IF NOT EXISTS idx_pain_points_status ON pain_points(status);
CREATE INDEX IF NOT EXISTS idx_posts_url ON posts(url);
```

### API (functions to export)

```python
def init_db(db_path: str = "data/miner.db") -> None
    """Create tables if they don't exist. Create data/ dir if needed."""

def get_db() -> sqlite3.Connection
    """Return a connection. Use as context manager."""

# --- Posts ---
def upsert_post(post: dict) -> bool
    """Insert post or ignore if URL already exists. Return True if new."""

# --- Pain Points ---
def get_all_embeddings() -> list[tuple[int, bytes]]
    """Return [(pain_point_id, embedding_blob), ...] for all active pain points."""

def create_pain_point(canonical_text: str, category: str, severity: int, embedding: bytes) -> int
    """Insert new pain point, return its ID."""

def add_sighting(pain_point_id: int, post_id: str, sighting_data: dict) -> None
    """Insert sighting row. Update pain_point's last_seen, sighting_count, and rolling avg severity."""

def get_pain_points(sort_by: str = "sighting_count", order: str = "desc", limit: int = 100, offset: int = 0) -> list[dict]
    """Return pain points with aggregated stats. Sortable by: sighting_count, severity, first_seen, last_seen."""

def get_pain_point_detail(pain_point_id: int) -> dict
    """Return pain point with all its sightings (joined with post data)."""

# --- Scans ---
def create_scan(config: dict) -> int
    """Insert scan record, return ID."""

def update_scan(scan_id: int, updates: dict) -> None
    """Update scan stats and status."""

def get_scans(limit: int = 20) -> list[dict]
    """Return recent scans with stats."""
```

### Notes
- DB file lives at `data/miner.db` (add `data/` to `.gitignore`)
- Use `sqlite3.Row` for dict-like access
- All timestamps are ISO 8601 UTC
- `severity` on `pain_points` is a rolling average: `((old_avg * old_count) + new_severity) / new_count`
- Embedding is stored as raw bytes: `struct.pack(f'{len(vec)}f', *vec)` and unpacked with `struct.unpack`

---

## Module 2: Enriched Extraction Prompt

Modify the existing `EXTRACTION_PROMPT` in `app.py` to also extract three new fields per pain point:

```
"workaround": "what the user is currently doing instead (null if not mentioned)",
"existing_solutions": "tools/products the user mentioned trying (null if none)",
"wtp_signal": "any indication of willingness to pay — paying for bad tools, budget mentioned, time wasted quantified (null if none)"
```

Update the JSON schema section of the prompt to include these. Update the examples to show them (can be null in most examples — that's realistic).

Update `_normalize_extraction()` to pass through these three new fields (default to `None` if missing).

The existing fields stay exactly as they are. This is additive only.

---

## Module 3: Embedding + Dedup Module (`embeddings.py`)

Create `embeddings.py` in project root.

### Dependencies

Add to `requirements.txt`:
```
sentence-transformers==3.3.1
```

Note: this pulls in torch. It's a large install but one-time. The model itself is ~80MB and downloads on first use.

### API

```python
MODEL_NAME = "all-MiniLM-L6-v2"

def get_model() -> SentenceTransformer
    """Lazy-load the model. Singleton pattern — load once, reuse."""

def embed_text(text: str) -> list[float]
    """Return 384-dim embedding for a pain point text string."""

def embed_batch(texts: list[str]) -> list[list[float]]
    """Batch embed multiple texts. More efficient than one-by-one."""

def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float
    """Cosine similarity between two vectors. Returns 0-1."""

def find_best_match(new_embedding: list[float], existing: list[tuple[int, list[float]]]) -> tuple[int | None, float]
    """Compare new embedding against all existing pain point embeddings.
    Returns (best_match_id, best_similarity_score).
    Returns (None, 0.0) if existing is empty."""

# Thresholds (module-level constants)
AUTO_MERGE_THRESHOLD = 0.82    # above this → same pain point
REVIEW_THRESHOLD = 0.75        # between this and auto-merge → flag for review
# below REVIEW_THRESHOLD → new pain point
```

### Implementation notes
- Use numpy for cosine similarity (it's already a transitive dependency of sentence-transformers)
- `find_best_match` does brute-force comparison. At <100K pain points this is fine (~1s). Don't over-engineer.
- Embeddings stored as bytes in DB. Provide `embedding_to_bytes(vec)` and `bytes_to_embedding(blob)` helpers using `struct.pack/unpack`.
- Model loads lazily on first call. Print a message when downloading.

---

## Module 4: Wire Into Pipeline

Modify `app.py` to store results in DB after each scan. This is the integration step.

### Changes to `app.py`

**Import new modules:**
```python
from db import init_db, upsert_post, get_all_embeddings, create_pain_point, add_sighting, create_scan, update_scan
from embeddings import embed_text, find_best_match, embedding_to_bytes, bytes_to_embedding, AUTO_MERGE_THRESHOLD, REVIEW_THRESHOLD
```

**Init DB on startup:**
```python
init_db()  # after CONFIG loading, before app = FastAPI(...)
```

**In `run_pipeline()` function, after extraction completes:**

1. Create a scan record: `scan_id = create_scan({...})`
2. For each post with pain points:
   a. `upsert_post(post)` — store the Reddit post
   b. For each extracted pain point:
      - Compute embedding: `vec = embed_text(pain["pain"])`
      - Get existing: `existing = get_all_embeddings()` (deserialize blobs to vectors)
      - Find match: `match_id, sim = find_best_match(vec, existing)`
      - If `sim >= AUTO_MERGE_THRESHOLD`: add sighting to existing pain point
      - If `sim >= REVIEW_THRESHOLD`: add sighting but flag (add a `match_confidence` field to sighting, or a `needs_review` flag on the pain point — your call on the simplest approach)
      - If `sim < REVIEW_THRESHOLD`: create new pain point with embedding
3. Update scan record with final stats
4. Emit dedup stats in the done event (new pain points vs. matched sightings)

**Keep markdown generation working.** The existing markdown report generation continues to work from the in-memory `results` list — don't change that flow. DB storage is a parallel write path, not a replacement.

**Emit new event types for the live log:**
```python
{"type": "dedup", "pain": "...", "action": "new", "pain_point_id": 123}
{"type": "dedup", "pain": "...", "action": "matched", "pain_point_id": 45, "similarity": 0.87, "existing_pain": "..."}
{"type": "dedup", "pain": "...", "action": "review", "pain_point_id": 45, "similarity": 0.78, "existing_pain": "..."}
```

---

## Module 5: Pain Point List View

New page accessible from the main nav. This is the core v2 view — where Hasan sees accumulated pain points across all scans.

### Route

```python
@app.get("/pain-points", response_class=HTMLResponse)
```

### API Endpoints

```python
@app.get("/api/pain-points")
# Query params: sort_by (sighting_count|severity|first_seen|last_seen), order (asc|desc), limit, offset, category (filter), min_severity (filter)
# Returns JSON list of pain points with stats

@app.get("/api/pain-points/{id}")
# Returns pain point detail with all sightings and source posts
```

### UI Design

Same dark theme as existing UI (reuse CSS variables from `index.html`). Can be a separate template or same template with tab navigation — your call on what's cleanest.

**Layout:**

```
┌─────────────────────────────────────────────────────┐
│  Reddit Complaint Miner    [Scan]  [Pain Points]    │  ← tab nav
├─────────────────────────────────────────────────────┤
│  Stats bar: Total pain points | Avg severity |      │
│             New this week | Top category             │
├─────────────────────────────────────────────────────┤
│  Filters: [Category ▼] [Min severity ▼] [Sort ▼]   │
├─────────────────────────────────────────────────────┤
│                                                     │
│  ┌─ Pain Point Card ──────────────────────────────┐ │
│  │ "Calendar tools don't sync reliably"           │ │
│  │                                                │ │
│  │ ██████░░░░ 14 sightings  │  Sev: 3.4/5       │ │
│  │ Category: reliability     │  Spread: 4 subs   │ │
│  │ First: 2026-04-20        │  Last: 2026-05-03  │ │
│  │                                                │ │
│  │ Latest quote: "Google Calendar just randomly   │ │
│  │ stops syncing with Outlook and nobody..."      │ │
│  │                                                │ │
│  │ 💡 Top product idea: "Cross-calendar sync      │ │
│  │    that actually works"                        │ │
│  │                                         [View] │ │
│  └────────────────────────────────────────────────┘ │
│                                                     │
│  ┌─ Pain Point Card ──────────────────────────────┐ │
│  │ ...                                            │ │
│  └────────────────────────────────────────────────┘ │
│                                                     │
│  [Load more]                                        │
└─────────────────────────────────────────────────────┘
```

**Pain point card shows:**
- Canonical pain text (the main label)
- Sighting count with a visual bar (relative to the highest count on the page)
- Average severity (number + small visual)
- Category badge
- Subreddit spread (count of distinct subs from sightings — query this from sightings JOIN posts)
- First seen / last seen dates
- Latest quote from most recent sighting
- Top product idea (most common non-null product_idea across sightings, or the most recent one)
- "View" link → detail view

**Detail view** (can be a modal or separate page):
- Full pain point info
- All sightings listed chronologically
- Each sighting shows: post title (linked to Reddit), subreddit, date, severity, quote, workaround, existing_solutions, wtp_signal, product_idea
- Edit canonical text (simple inline edit — POST to `/api/pain-points/{id}` with updated text)

**Filters:**
- Category dropdown (populated from DB)
- Minimum severity slider or dropdown
- Sort: Most sightings, Highest severity, Most recent, Oldest

**No pagination needed initially** — load 100, add "Load more" button. Keep it simple.

### Navigation

Add a simple tab bar to the top of both pages:

```html
<nav>
  <a href="/" class="{{ 'active' if page == 'scan' }}">Scan</a>
  <a href="/pain-points" class="{{ 'active' if page == 'pain-points' }}">Pain Points</a>
</nav>
```

Style it minimal — two links, underline on active. Don't over-design navigation yet.

---

## Module 6: Scan History View

Lightweight addition to the pain points page or as a third tab.

### Route

```python
@app.get("/api/scans")
# Returns list of scans with stats
```

### UI

Simple table or card list showing:
- Date/time
- Subreddits scanned
- Posts fetched / after VADER / pain points found
- New pain points vs. matched sightings
- Status (completed/failed)

This is secondary to the pain points view. Keep it simple — a table with the data, minimal styling.

---

## General Implementation Notes

### File structure after v2:

```
reddit-complaint-miner/
├── app.py               # FastAPI app (modified)
├── db.py                # NEW — SQLite layer
├── embeddings.py        # NEW — sentence-transformers + dedup
├── config.json          # Anthropic API key
├── config.example.json
├── requirements.txt     # Updated with sentence-transformers
├── data/                # NEW — SQLite DB lives here
│   └── miner.db
├── output/              # Markdown reports + logs (v1, still works)
├── templates/
│   ├── index.html       # Scan page (modified — add nav)
│   └── pain_points.html # NEW — pain points list view
├── static/              # (may need for shared CSS if extracting)
├── docs/                # Project memory (read-only reference)
└── .gitignore           # Add data/ line
```

### Style guide
- Same dark theme. Reuse the CSS variables from index.html.
- Vanilla JS only. No React, no build step.
- Jinja2 templates. Server-rendered pages, JS for interactivity (sorting, filtering, loading more).
- Keep it simple. This is a personal tool. Don't over-engineer.

### Error handling
- If `sentence-transformers` is not installed, the scan should still work — just skip the DB storage/dedup step and fall back to markdown-only output. Print a warning.
- If the DB is corrupted or missing, `init_db()` recreates it. Don't crash on startup.
- If embedding fails for a single pain point, log the error and store the pain point without an embedding (it won't participate in dedup but is still visible in the list).

### Testing approach
- Module 1: Run `python -c "from db import init_db; init_db()"` — should create `data/miner.db` with correct schema.
- Module 3: Run `python -c "from embeddings import embed_text; print(len(embed_text('test')))"` — should print `384`.
- Module 4: Run a scan through the UI, then check `data/miner.db` with `sqlite3` to verify posts and pain points are stored.
- Module 5: Visit `/pain-points` — should show accumulated data.

### What NOT to do
- Don't refactor v1 code unless necessary for integration. The scan pipeline works — just add the DB write path alongside it.
- Don't add authentication, rate limiting, or multi-user features.
- Don't use an ORM. Raw SQL is fine for this scale.
- Don't add WebSocket — NDJSON streaming already works.
- Don't create a separate API server. Everything runs on the same FastAPI app, same port.
- Don't remove the markdown report generation. It still works as an export.
- Don't rename or restructure existing files without reason.

---

## Reference: Key Decisions

These are documented in `docs/decisions/` and explain WHY certain choices were made:

1. **Public JSON over PRAW** — Reddit killed self-service API keys Nov 2025. Public `.json` endpoints work without credentials.
2. **Local embeddings over LLM matching** — `all-MiniLM-L6-v2` gives cheap semantic matching without unbounded LLM context growth.
3. **Pain points vs. sightings split** — unique complaints vs. individual posts expressing them. Enables frequency counting.

Read `docs/MISSION.md` for the full architecture context if needed.

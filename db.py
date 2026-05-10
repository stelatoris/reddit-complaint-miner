"""
SQLite layer for the v2 living accumulator.

Single-file module, raw SQL, no ORM. Two important architectural choices encoded here:

1. Aggregates on `pain_points` (sighting_count, severity, last_seen) are computed on
   read via SQL aggregates over `sightings`. They are NOT cached columns.
   See: docs/decisions/compute-pain-point-aggregates-on-read.md

2. Foreign-key enforcement is turned on for every connection. SQLite ignores
   REFERENCES clauses by default; the PRAGMA is per-connection, not per-DB.
   See: docs/decisions/sqlite-foreign-keys-enforced.md

DB file lives at data/miner.db unless db_path is overridden (tests use temp paths).
"""

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

DEFAULT_DB_PATH = "data/miner.db"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS posts (
    id TEXT PRIMARY KEY,
    subreddit TEXT NOT NULL,
    title TEXT NOT NULL,
    body TEXT,
    score INTEGER DEFAULT 0,
    num_comments INTEGER DEFAULT 0,
    url TEXT NOT NULL UNIQUE,
    created_utc TEXT,
    author TEXT,
    vader_compound REAL,
    scanned_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS pain_points (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    canonical_text TEXT NOT NULL,
    category TEXT NOT NULL,
    embedding BLOB,
    first_seen TEXT NOT NULL,
    status TEXT DEFAULT 'active'
);

CREATE TABLE IF NOT EXISTS sightings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    pain_point_id INTEGER NOT NULL REFERENCES pain_points(id),
    post_id TEXT NOT NULL REFERENCES posts(id),
    quote TEXT,
    pain_text TEXT NOT NULL,
    severity INTEGER NOT NULL,
    category TEXT NOT NULL,
    affected_software TEXT,
    product_idea TEXT,
    workaround TEXT,
    existing_solutions TEXT,
    wtp_signal TEXT,
    extracted_at TEXT NOT NULL,
    scan_id INTEGER REFERENCES scans(id),
    dedup_action TEXT,
    UNIQUE(pain_point_id, post_id)
);

CREATE TABLE IF NOT EXISTS scans (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at TEXT NOT NULL,
    completed_at TEXT,
    subreddits TEXT NOT NULL,
    keywords TEXT NOT NULL,
    posts_per_sub INTEGER,
    time_filter TEXT,
    vader_threshold REAL,
    filter_mode TEXT,
    posts_fetched INTEGER DEFAULT 0,
    posts_after_vader INTEGER DEFAULT 0,
    pain_points_found INTEGER DEFAULT 0,
    new_pain_points INTEGER DEFAULT 0,
    matched_sightings INTEGER DEFAULT 0,
    posts_skipped_already_mined INTEGER DEFAULT 0,
    llm_posts_in INTEGER DEFAULT 0,
    llm_posts_with_pain INTEGER DEFAULT 0,
    review_sightings INTEGER DEFAULT 0,
    status TEXT DEFAULT 'running'
);

CREATE TABLE IF NOT EXISTS saved_subreddits (
    name TEXT PRIMARY KEY,
    added_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS scan_posts (
    scan_id INTEGER NOT NULL REFERENCES scans(id),
    post_id TEXT NOT NULL REFERENCES posts(id),
    stage TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (scan_id, post_id, stage)
);

CREATE INDEX IF NOT EXISTS idx_sightings_pain_point ON sightings(pain_point_id);
CREATE INDEX IF NOT EXISTS idx_sightings_post ON sightings(post_id);
CREATE INDEX IF NOT EXISTS idx_pain_points_status ON pain_points(status);
CREATE INDEX IF NOT EXISTS idx_posts_url ON posts(url);
CREATE INDEX IF NOT EXISTS idx_scan_posts_scan_stage ON scan_posts(scan_id, stage);
"""

# Indexes that depend on migration-added columns. Created AFTER the migration
# step in init_db so they don't fail on legacy DBs.
_POST_MIGRATION_INDEXES = """
CREATE INDEX IF NOT EXISTS idx_sightings_scan ON sightings(scan_id);
"""

# Whitelist of columns we allow callers to sort by, mapped to their SQL expression.
# Both stored columns and computed aggregates are valid sort keys here.
_SORT_EXPRS = {
    "sighting_count": "sighting_count",
    "severity": "severity",
    "first_seen": "pp.first_seen",
    "last_seen": "last_seen",
    "solutions_count": "solutions_count",
    "workarounds_count": "workarounds_count",
    "wtp_count": "wtp_count",
}

# SQL for the three "signal" aggregates over sightings. NULL or empty/whitespace
# strings count as "no signal" — the LLM emits "" when it found nothing.
_SIGNAL_AGGS = """
    SUM(CASE WHEN s.existing_solutions IS NOT NULL AND TRIM(s.existing_solutions) != '' THEN 1 ELSE 0 END) AS solutions_count,
    SUM(CASE WHEN s.workaround        IS NOT NULL AND TRIM(s.workaround)        != '' THEN 1 ELSE 0 END) AS workarounds_count,
    SUM(CASE WHEN s.wtp_signal        IS NOT NULL AND TRIM(s.wtp_signal)        != '' THEN 1 ELSE 0 END) AS wtp_count
"""


def init_db(db_path: str = DEFAULT_DB_PATH) -> None:
    """Create tables and indexes if they don't exist. Creates parent dir if needed.

    Also runs additive migrations — `CREATE TABLE IF NOT EXISTS` can't add columns
    to a pre-existing table, so for each `scans` column we want we check
    `PRAGMA table_info` and `ALTER TABLE ADD COLUMN` if missing.
    """
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    with get_db(db_path) as conn:
        conn.executescript(_SCHEMA)
        # Additive migrations for scans funnel columns. Idempotent.
        existing = {row[1] for row in conn.execute("PRAGMA table_info(scans)")}
        scan_migrations = [
            ("posts_skipped_already_mined", "INTEGER DEFAULT 0"),
            ("llm_posts_in", "INTEGER DEFAULT 0"),
            ("llm_posts_with_pain", "INTEGER DEFAULT 0"),
            ("review_sightings", "INTEGER DEFAULT 0"),
        ]
        for col, decl in scan_migrations:
            if col not in existing:
                conn.execute(f"ALTER TABLE scans ADD COLUMN {col} {decl}")
        # Additive migrations for sightings — track which scan produced a sighting
        # and whether the dedup classified it as new / matched / review.
        sighting_cols = {row[1] for row in conn.execute("PRAGMA table_info(sightings)")}
        sighting_migrations = [
            ("scan_id", "INTEGER REFERENCES scans(id)"),
            ("dedup_action", "TEXT"),
        ]
        for col, decl in sighting_migrations:
            if col not in sighting_cols:
                conn.execute(f"ALTER TABLE sightings ADD COLUMN {col} {decl}")
        # Indexes that depend on migration-added cols.
        conn.executescript(_POST_MIGRATION_INDEXES)
        conn.commit()


@contextmanager
def get_db(db_path: str = DEFAULT_DB_PATH) -> Iterator[sqlite3.Connection]:
    """Yield a connection with row_factory and FK enforcement set."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
    finally:
        conn.close()


# ---------- Posts ----------

def set_post_vader(post_id: str, compound: float, db_path: str = DEFAULT_DB_PATH) -> None:
    """Update vader_compound on an existing post. Posts are upserted at fetch
    time (before VADER runs), so this fills in the score after the fact so the
    diagnostics modal can show it."""
    with get_db(db_path) as conn:
        conn.execute("UPDATE posts SET vader_compound = ? WHERE id = ?", (compound, post_id))
        conn.commit()


def upsert_post(post: dict, db_path: str = DEFAULT_DB_PATH) -> bool:
    """Insert post; return True if newly inserted, False if URL already exists.

    Uses INSERT OR IGNORE on the unique URL constraint. The `id` PRIMARY KEY
    would also conflict on duplicate Reddit IDs, which is the same outcome.
    """
    from datetime import datetime, timezone
    scanned_at = datetime.now(timezone.utc).isoformat()
    with get_db(db_path) as conn:
        cur = conn.execute(
            """
            INSERT OR IGNORE INTO posts
              (id, subreddit, title, body, score, num_comments, url,
               created_utc, author, vader_compound, scanned_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                post["id"],
                post["subreddit"],
                post["title"],
                post.get("body", ""),
                post.get("score", 0),
                post.get("num_comments", 0),
                post["url"],
                post.get("created_utc"),
                post.get("author"),
                post.get("vader_compound"),
                scanned_at,
            ),
        )
        conn.commit()
        return cur.rowcount > 0


# ---------- Pain points ----------

def create_pain_point(
    canonical_text: str,
    category: str,
    embedding: bytes,
    first_seen: str,
    db_path: str = DEFAULT_DB_PATH,
) -> int:
    """Insert a new pain point; return its row ID."""
    with get_db(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO pain_points (canonical_text, category, embedding, first_seen)
            VALUES (?, ?, ?, ?)
            """,
            (canonical_text, category, embedding, first_seen),
        )
        conn.commit()
        return cur.lastrowid


def get_all_embeddings(db_path: str = DEFAULT_DB_PATH) -> list[tuple[int, bytes]]:
    """Return [(pain_point_id, embedding_blob), ...] for all *active* pain points."""
    with get_db(db_path) as conn:
        rows = conn.execute(
            "SELECT id, embedding FROM pain_points WHERE status = 'active' AND embedding IS NOT NULL"
        ).fetchall()
    return [(r["id"], bytes(r["embedding"])) for r in rows]


def get_pain_points(
    sort_by: str = "sighting_count",
    order: str = "desc",
    limit: int = 100,
    offset: int = 0,
    category: str | None = None,
    min_severity: float | None = None,
    max_solutions: int | None = None,
    db_path: str = DEFAULT_DB_PATH,
) -> list[dict]:
    """Return active pain points with computed-on-read aggregates.

    Each row dict has: id, canonical_text, category, first_seen, status,
    sighting_count, severity (avg or None), last_seen (max or None),
    subreddit_spread (count of distinct subs across sightings),
    solutions_count / workarounds_count / wtp_count (count of sightings
    where the corresponding signal field is non-null and non-empty).

    Filters:
      category: exact match on pain_points.category
      min_severity: HAVING AVG(sightings.severity) >= value
      max_solutions: HAVING solutions_count <= value (open-opportunity filter)
    """
    if sort_by not in _SORT_EXPRS:
        raise ValueError(f"sort_by must be one of {list(_SORT_EXPRS)}")
    if order.lower() not in ("asc", "desc"):
        raise ValueError("order must be 'asc' or 'desc'")
    sort_expr = _SORT_EXPRS[sort_by]
    direction = order.upper()

    where_clauses = ["pp.status = 'active'"]
    params: list = []
    if category is not None:
        where_clauses.append("pp.category = ?")
        params.append(category)
    where_sql = " AND ".join(where_clauses)

    having_clauses: list[str] = []
    if min_severity is not None:
        having_clauses.append("AVG(s.severity) >= ?")
        params.append(min_severity)
    if max_solutions is not None:
        having_clauses.append("solutions_count <= ?")
        params.append(max_solutions)
    having_sql = ("HAVING " + " AND ".join(having_clauses)) if having_clauses else ""

    sql = f"""
        SELECT
            pp.id,
            pp.canonical_text,
            pp.category,
            pp.first_seen,
            pp.status,
            COUNT(s.id) AS sighting_count,
            AVG(s.severity) AS severity,
            MAX(s.extracted_at) AS last_seen,
            COUNT(DISTINCT p.subreddit) AS subreddit_spread,
            {_SIGNAL_AGGS}
        FROM pain_points pp
        LEFT JOIN sightings s ON s.pain_point_id = pp.id
        LEFT JOIN posts p ON p.id = s.post_id
        WHERE {where_sql}
        GROUP BY pp.id
        {having_sql}
        ORDER BY {sort_expr} {direction}
        LIMIT ? OFFSET ?
    """
    params.extend([limit, offset])
    with get_db(db_path) as conn:
        rows = conn.execute(sql, params).fetchall()
    return [dict(r) for r in rows]


def get_pain_point_detail(pain_point_id: int, db_path: str = DEFAULT_DB_PATH) -> dict:
    """Return one pain point with its sightings (each joined to its post)."""
    with get_db(db_path) as conn:
        pp_row = conn.execute(
            f"""
            SELECT
                pp.id, pp.canonical_text, pp.category, pp.first_seen, pp.status,
                COUNT(s.id) AS sighting_count,
                AVG(s.severity) AS severity,
                MAX(s.extracted_at) AS last_seen,
                {_SIGNAL_AGGS}
            FROM pain_points pp
            LEFT JOIN sightings s ON s.pain_point_id = pp.id
            WHERE pp.id = ?
            GROUP BY pp.id
            """,
            (pain_point_id,),
        ).fetchone()
        if pp_row is None:
            raise KeyError(f"pain_point {pain_point_id} not found")

        sightings = conn.execute(
            """
            SELECT
                s.id, s.pain_point_id, s.post_id, s.quote, s.pain_text,
                s.severity, s.category, s.affected_software, s.product_idea,
                s.workaround, s.existing_solutions, s.wtp_signal, s.extracted_at,
                p.title AS post_title, p.subreddit, p.url, p.score, p.num_comments
            FROM sightings s
            JOIN posts p ON p.id = s.post_id
            WHERE s.pain_point_id = ?
            ORDER BY s.extracted_at DESC
            """,
            (pain_point_id,),
        ).fetchall()

    detail = dict(pp_row)
    detail["sightings"] = [dict(r) for r in sightings]
    return detail


# ---------- Sightings ----------

def add_sighting(
    pain_point_id: int,
    post_id: str,
    sighting_data: dict,
    extracted_at: str,
    scan_id: int | None = None,
    dedup_action: str | None = None,
    db_path: str = DEFAULT_DB_PATH,
) -> None:
    """Insert a sighting row. FK enforcement raises if pain_point or post is missing.
    UNIQUE(pain_point_id, post_id) raises IntegrityError on duplicate.

    `scan_id` and `dedup_action` are optional — old call sites that don't pass
    them get NULL, which is fine for backward compatibility."""
    with get_db(db_path) as conn:
        conn.execute(
            """
            INSERT INTO sightings
              (pain_point_id, post_id, quote, pain_text, severity, category,
               affected_software, product_idea, workaround, existing_solutions,
               wtp_signal, extracted_at, scan_id, dedup_action)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                pain_point_id,
                post_id,
                sighting_data.get("quote"),
                sighting_data["pain_text"],
                int(sighting_data["severity"]),
                sighting_data["category"],
                sighting_data.get("affected_software"),
                sighting_data.get("product_idea"),
                sighting_data.get("workaround"),
                sighting_data.get("existing_solutions"),
                sighting_data.get("wtp_signal"),
                extracted_at,
                scan_id,
                dedup_action,
            ),
        )
        conn.commit()


# ---------- Per-stage post tracking (drives clickable funnel modal) ----------

# Stages we record. Reflected in tests + UI; keep in sync with diagnostics.html.
SCAN_STAGES = (
    "fetched", "skipped",
    "vader_kept", "vader_dropped",
    "llm_zero", "llm_pain",
)


def record_scan_posts(
    scan_id: int,
    post_ids: list[str],
    stage: str,
    db_path: str = DEFAULT_DB_PATH,
) -> None:
    """Insert (scan_id, post_id, stage) rows, ignoring dupes (composite PK).

    Caller is responsible for upserting the posts to the `posts` table first
    so the FK on post_id holds.
    """
    if not post_ids:
        return
    from datetime import datetime, timezone
    now = datetime.now(timezone.utc).isoformat()
    rows = [(scan_id, pid, stage, now) for pid in post_ids]
    with get_db(db_path) as conn:
        conn.executemany(
            "INSERT OR IGNORE INTO scan_posts (scan_id, post_id, stage, created_at) "
            "VALUES (?, ?, ?, ?)",
            rows,
        )
        conn.commit()


def get_scan_posts(scan_id: int, stage: str, db_path: str = DEFAULT_DB_PATH) -> list[dict]:
    """Return posts at a given stage of a scan, joined to the posts table.

    Each row carries the post fields the modal needs: title, subreddit, url,
    score, num_comments, body, author, vader_compound, created_utc.
    """
    with get_db(db_path) as conn:
        rows = conn.execute(
            """
            SELECT
                sp.post_id, sp.stage, sp.created_at AS recorded_at,
                p.subreddit, p.title, p.body, p.score, p.num_comments,
                p.url, p.created_utc, p.author, p.vader_compound
            FROM scan_posts sp
            JOIN posts p ON p.id = sp.post_id
            WHERE sp.scan_id = ? AND sp.stage = ?
            ORDER BY p.score DESC, p.num_comments DESC
            """,
            (scan_id, stage),
        ).fetchall()
    return [dict(r) for r in rows]


def get_scan_pain_sightings(
    scan_id: int,
    dedup_action: str | None = None,
    db_path: str = DEFAULT_DB_PATH,
) -> list[dict]:
    """Return sightings produced during a scan, joined to pain_points + posts.

    Used by the funnel modal for "Total pains / new / matched / review" stages.
    Filter by dedup_action ('new' | 'matched' | 'review') to scope to one bucket.
    """
    sql = """
        SELECT
            s.id AS sighting_id, s.pain_point_id, s.post_id,
            s.quote, s.pain_text, s.severity, s.category,
            s.affected_software, s.product_idea, s.workaround,
            s.existing_solutions, s.wtp_signal, s.extracted_at,
            s.dedup_action,
            pp.canonical_text, pp.first_seen,
            p.title AS post_title, p.subreddit, p.url,
            p.score AS post_score, p.num_comments
        FROM sightings s
        JOIN pain_points pp ON pp.id = s.pain_point_id
        JOIN posts p ON p.id = s.post_id
        WHERE s.scan_id = ?
    """
    params: list = [scan_id]
    if dedup_action is not None:
        sql += " AND s.dedup_action = ?"
        params.append(dedup_action)
    sql += " ORDER BY s.extracted_at DESC"
    with get_db(db_path) as conn:
        rows = conn.execute(sql, params).fetchall()
    return [dict(r) for r in rows]


# ---------- Scans ----------

def create_scan(config: dict, db_path: str = DEFAULT_DB_PATH) -> int:
    """Insert a scan record from a config dict; return its row ID.
    `subreddits` and `keywords` are stored as JSON arrays."""
    with get_db(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO scans
              (started_at, subreddits, keywords, posts_per_sub, time_filter,
               vader_threshold, filter_mode)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                config["started_at"],
                json.dumps(config["subreddits"]),
                json.dumps(config["keywords"]),
                config.get("posts_per_sub"),
                config.get("time_filter"),
                config.get("vader_threshold"),
                config.get("filter_mode"),
            ),
        )
        conn.commit()
        return cur.lastrowid


_SCAN_UPDATABLE = {
    "completed_at", "posts_fetched", "posts_after_vader", "pain_points_found",
    "new_pain_points", "matched_sightings", "status",
    "posts_skipped_already_mined", "llm_posts_in", "llm_posts_with_pain",
    "review_sightings",
}


def update_scan(scan_id: int, updates: dict, db_path: str = DEFAULT_DB_PATH) -> None:
    """Patch a scan row. Only keys in _SCAN_UPDATABLE are accepted."""
    bad = set(updates) - _SCAN_UPDATABLE
    if bad:
        raise ValueError(f"unknown scan fields: {bad}")
    if not updates:
        return
    set_clause = ", ".join(f"{k} = ?" for k in updates)
    values = list(updates.values()) + [scan_id]
    with get_db(db_path) as conn:
        conn.execute(f"UPDATE scans SET {set_clause} WHERE id = ?", values)
        conn.commit()


def get_processed_post_ids(db_path: str = DEFAULT_DB_PATH) -> set[str]:
    """Return the set of post IDs that have at least one sighting linked to them.

    Used by the pipeline to skip extraction on posts we've already mined,
    avoiding wasted LLM calls when the same Reddit post appears in multiple
    overlapping scans.
    """
    with get_db(db_path) as conn:
        rows = conn.execute(
            "SELECT DISTINCT post_id FROM sightings"
        ).fetchall()
    return {r["post_id"] for r in rows}


def get_last_subreddits(db_path: str = DEFAULT_DB_PATH) -> list[str]:
    """Return the subreddits list from the most recent scan, or [] if none yet.

    Drives the "pre-fill the form with last-used subs" UX.
    """
    with get_db(db_path) as conn:
        row = conn.execute(
            "SELECT subreddits FROM scans ORDER BY started_at DESC, id DESC LIMIT 1"
        ).fetchone()
    if row is None:
        return []
    try:
        return json.loads(row["subreddits"])
    except (json.JSONDecodeError, TypeError):
        return []


# ---------- Saved subreddits (persistent library) ----------

def _normalize_subreddit(name: str) -> str:
    """Lowercase, strip whitespace, strip leading 'r/' or '/r/'. Raise on empty."""
    if not isinstance(name, str):
        raise ValueError("subreddit name must be a string")
    n = name.strip().lower()
    if n.startswith("/r/"):
        n = n[3:]
    elif n.startswith("r/"):
        n = n[2:]
    n = n.strip("/").strip()
    if not n:
        raise ValueError("subreddit name is empty after normalization")
    return n


def add_saved_subreddit(name: str, db_path: str = DEFAULT_DB_PATH) -> None:
    """Insert into the saved library. Idempotent (INSERT OR IGNORE on PK)."""
    from datetime import datetime, timezone
    n = _normalize_subreddit(name)
    added_at = datetime.now(timezone.utc).isoformat()
    with get_db(db_path) as conn:
        conn.execute(
            "INSERT OR IGNORE INTO saved_subreddits (name, added_at) VALUES (?, ?)",
            (n, added_at),
        )
        conn.commit()


def list_saved_subreddits(db_path: str = DEFAULT_DB_PATH) -> list[dict]:
    """Return the saved library as [{name, added_at}, ...] sorted by name."""
    with get_db(db_path) as conn:
        rows = conn.execute(
            "SELECT name, added_at FROM saved_subreddits ORDER BY name ASC"
        ).fetchall()
    return [dict(r) for r in rows]


def remove_saved_subreddit(name: str, db_path: str = DEFAULT_DB_PATH) -> None:
    """Remove a sub from the library. No-op if missing."""
    n = _normalize_subreddit(name)
    with get_db(db_path) as conn:
        conn.execute("DELETE FROM saved_subreddits WHERE name = ?", (n,))
        conn.commit()


def get_scan(scan_id: int, db_path: str = DEFAULT_DB_PATH) -> dict:
    """Return a single scan row by id. Raises KeyError if missing.

    Subreddits and keywords are JSON-decoded back to Python lists so callers
    can use them directly. Funnel columns surface as native ints.
    """
    with get_db(db_path) as conn:
        row = conn.execute(
            """
            SELECT id, started_at, completed_at, subreddits, keywords,
                   posts_per_sub, time_filter, vader_threshold, filter_mode,
                   posts_fetched, posts_after_vader, pain_points_found,
                   new_pain_points, matched_sightings, status,
                   posts_skipped_already_mined, llm_posts_in,
                   llm_posts_with_pain, review_sightings
            FROM scans WHERE id = ?
            """,
            (scan_id,),
        ).fetchone()
    if row is None:
        raise KeyError(f"scan {scan_id} not found")
    d = dict(row)
    try:
        d["subreddits"] = json.loads(d["subreddits"])
    except (json.JSONDecodeError, TypeError):
        pass
    try:
        d["keywords"] = json.loads(d["keywords"])
    except (json.JSONDecodeError, TypeError):
        pass
    return d


def get_scans(limit: int = 20, db_path: str = DEFAULT_DB_PATH) -> list[dict]:
    """Return recent scans, newest first by started_at."""
    with get_db(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, started_at, completed_at, subreddits, keywords,
                   posts_per_sub, time_filter, vader_threshold, filter_mode,
                   posts_fetched, posts_after_vader, pain_points_found,
                   new_pain_points, matched_sightings, status,
                   posts_skipped_already_mined, llm_posts_in,
                   llm_posts_with_pain, review_sightings
            FROM scans
            ORDER BY started_at DESC, id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        # Parse JSON-encoded lists back to Python lists for callers.
        try:
            d["subreddits"] = json.loads(d["subreddits"])
        except (json.JSONDecodeError, TypeError):
            pass
        try:
            d["keywords"] = json.loads(d["keywords"])
        except (json.JSONDecodeError, TypeError):
            pass
        out.append(d)
    return out

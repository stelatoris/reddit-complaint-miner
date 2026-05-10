"""
Tests for db.py — the SQLite layer for v2.

These tests encode our assumptions before db.py exists. They WILL fail until
db.py is implemented. The order matches the test list discussed before
implementation:
  1-3   schema / init / idempotency
  4-6   posts upsert
  7-10  pain_points + embedding round-trip
  11-15 sightings + compute-on-read aggregates
  16-19 listing / sorting / pagination
  20-22 scans
  23-24 foreign-key enforcement
  25-26 edge cases
"""

import sqlite3
import struct

import pytest


# ---------- Schema / init ----------

def test_init_db_creates_all_tables(fresh_db):
    import db
    with db.get_db(fresh_db) as conn:
        names = {row[0] for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        )}
    assert {"posts", "pain_points", "sightings", "scans"}.issubset(names)


def test_init_db_is_idempotent(db_path):
    import db
    db.init_db(db_path)
    db.init_db(db_path)  # must not raise
    with db.get_db(db_path) as conn:
        names = {row[0] for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        )}
    assert {"posts", "pain_points", "sightings", "scans"}.issubset(names)


def test_init_db_creates_indexes(fresh_db):
    import db
    with db.get_db(fresh_db) as conn:
        idx = {row[0] for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='index'"
        )}
    expected = {
        "idx_sightings_pain_point",
        "idx_sightings_post",
        "idx_pain_points_status",
        "idx_posts_url",
    }
    assert expected.issubset(idx)


# ---------- Posts ----------

def test_upsert_post_inserts_new_returns_true(fresh_db, sample_post):
    import db
    assert db.upsert_post(sample_post, db_path=fresh_db) is True


def test_upsert_post_duplicate_url_returns_false(fresh_db, sample_post):
    import db
    db.upsert_post(sample_post, db_path=fresh_db)
    assert db.upsert_post(sample_post, db_path=fresh_db) is False


def test_post_retrievable_by_id(fresh_db, sample_post):
    import db
    db.upsert_post(sample_post, db_path=fresh_db)
    with db.get_db(fresh_db) as conn:
        row = conn.execute(
            "SELECT title, subreddit FROM posts WHERE id = ?",
            (sample_post["id"],),
        ).fetchone()
    assert row is not None
    assert row["title"] == sample_post["title"]
    assert row["subreddit"] == sample_post["subreddit"]


# ---------- Pain points + embeddings ----------

def test_create_pain_point_returns_positive_id(fresh_db, sample_embedding,
                                                 embedding_to_bytes, now_iso):
    import db
    pid = db.create_pain_point(
        canonical_text="Apps crash on launch",
        category="reliability",
        embedding=embedding_to_bytes(sample_embedding),
        first_seen=now_iso,
        db_path=fresh_db,
    )
    assert isinstance(pid, int) and pid > 0


def test_embedding_blob_round_trips(sample_embedding, embedding_to_bytes):
    """The bytes packing has to round-trip cleanly to the same vector."""
    blob = embedding_to_bytes(sample_embedding)
    assert len(blob) == 384 * 4  # float32 = 4 bytes each
    unpacked = list(struct.unpack(f"{len(sample_embedding)}f", blob))
    assert len(unpacked) == 384
    for a, b in zip(sample_embedding, unpacked):
        assert abs(a - b) < 1e-6


def test_get_all_embeddings_empty(fresh_db):
    import db
    assert db.get_all_embeddings(db_path=fresh_db) == []


def test_get_all_embeddings_returns_active_only(fresh_db, sample_embedding,
                                                  embedding_to_bytes, now_iso):
    import db
    blob = embedding_to_bytes(sample_embedding)
    active_id = db.create_pain_point("Active pain", "UX", blob, now_iso, db_path=fresh_db)
    archived_id = db.create_pain_point("Archived pain", "UX", blob, now_iso, db_path=fresh_db)
    # Archive one
    with db.get_db(fresh_db) as conn:
        conn.execute("UPDATE pain_points SET status='archived' WHERE id=?", (archived_id,))
        conn.commit()

    rows = db.get_all_embeddings(db_path=fresh_db)
    ids = [r[0] for r in rows]
    assert active_id in ids
    assert archived_id not in ids
    # Each row is (id, blob_bytes)
    assert all(isinstance(r[1], (bytes, memoryview)) for r in rows)


# ---------- Sightings + compute-on-read aggregates ----------

def _seed_post_and_pain(db_module, db_path, sample_post, embedding_blob, now_iso):
    """Helper: insert one post and one pain point, return their IDs."""
    db_module.upsert_post(sample_post, db_path=db_path)
    pain_id = db_module.create_pain_point(
        canonical_text="OneDrive crashes Explorer",
        category="reliability",
        embedding=embedding_blob,
        first_seen=now_iso,
        db_path=db_path,
    )
    return sample_post["id"], pain_id


def _make_sighting(quote="audio cuts and the video freezes", severity=3):
    return {
        "quote": quote,
        "pain_text": "OneDrive crashes Explorer when opening Pictures",
        "severity": severity,
        "category": "reliability",
        "affected_software": "OneDrive",
        "product_idea": "Cloud sync that doesn't crash Explorer",
        "workaround": None,
        "existing_solutions": None,
        "wtp_signal": None,
    }


def test_add_sighting_inserts_row(fresh_db, sample_post, sample_embedding,
                                    embedding_to_bytes, now_iso):
    import db
    blob = embedding_to_bytes(sample_embedding)
    post_id, pain_id = _seed_post_and_pain(db, fresh_db, sample_post, blob, now_iso)

    db.add_sighting(pain_id, post_id, _make_sighting(), extracted_at=now_iso, db_path=fresh_db)

    with db.get_db(fresh_db) as conn:
        n = conn.execute("SELECT COUNT(*) FROM sightings").fetchone()[0]
    assert n == 1


def test_add_sighting_unique_per_pain_per_post(fresh_db, sample_post, sample_embedding,
                                                 embedding_to_bytes, now_iso):
    """Same (pain_point, post) pair can't be sighted twice."""
    import db
    blob = embedding_to_bytes(sample_embedding)
    post_id, pain_id = _seed_post_and_pain(db, fresh_db, sample_post, blob, now_iso)

    db.add_sighting(pain_id, post_id, _make_sighting(), extracted_at=now_iso, db_path=fresh_db)
    with pytest.raises(sqlite3.IntegrityError):
        db.add_sighting(pain_id, post_id, _make_sighting(), extracted_at=now_iso, db_path=fresh_db)


def test_pain_point_aggregates_computed_on_read(fresh_db, sample_post, sample_embedding,
                                                  embedding_to_bytes, now_iso):
    """severity = AVG(sightings.severity), sighting_count = COUNT(*), last_seen = MAX(extracted_at)."""
    import db
    blob = embedding_to_bytes(sample_embedding)
    post_id, pain_id = _seed_post_and_pain(db, fresh_db, sample_post, blob, now_iso)

    # Add a second post so we can have two sightings for one pain
    second_post = {**sample_post, "id": "def456",
                   "url": sample_post["url"].replace("abc123", "def456")}
    db.upsert_post(second_post, db_path=fresh_db)

    db.add_sighting(pain_id, post_id, _make_sighting(severity=2),
                    extracted_at="2026-05-01T10:00:00+00:00", db_path=fresh_db)
    db.add_sighting(pain_id, second_post["id"], _make_sighting(severity=4),
                    extracted_at="2026-05-04T10:00:00+00:00", db_path=fresh_db)

    rows = db.get_pain_points(db_path=fresh_db)
    assert len(rows) == 1
    pp = rows[0]
    assert pp["sighting_count"] == 2
    assert abs(pp["severity"] - 3.0) < 0.001  # avg of 2 and 4
    assert pp["last_seen"] == "2026-05-04T10:00:00+00:00"


def test_pain_point_with_no_sightings_has_zero_count(fresh_db, sample_embedding,
                                                       embedding_to_bytes, now_iso):
    """Pain point with no sightings yet should report sighting_count=0, severity=None."""
    import db
    db.create_pain_point(
        canonical_text="lonely pain",
        category="other",
        embedding=embedding_to_bytes(sample_embedding),
        first_seen=now_iso,
        db_path=fresh_db,
    )
    rows = db.get_pain_points(db_path=fresh_db)
    assert len(rows) == 1
    assert rows[0]["sighting_count"] == 0


# ---------- Listing / sorting / pagination ----------

def _seed_three_pains(db_module, db_path, embedding_to_bytes, sample_embedding):
    """Three pain points with 1, 3, and 2 sightings (severities 5, 3, 4)."""
    blob = embedding_to_bytes(sample_embedding)
    pain_ids = []
    for i, (canonical, sev_count) in enumerate([
        ("pain A", [(5,)]),
        ("pain B", [(3,), (3,), (3,)]),
        ("pain C", [(4,), (4,)]),
    ]):
        pid = db_module.create_pain_point(
            canonical_text=canonical,
            category="other",
            embedding=blob,
            first_seen=f"2026-05-0{i+1}T00:00:00+00:00",
            db_path=db_path,
        )
        pain_ids.append((pid, canonical, sev_count))

    # For each, seed a post + N sightings
    for i, (pid, canonical, sev_count) in enumerate(pain_ids):
        for j, (sev,) in enumerate(sev_count):
            post = {
                "id": f"p{i}{j}",
                "subreddit": "software",
                "title": f"post {i}{j}",
                "body": "",
                "score": 0,
                "num_comments": 0,
                "url": f"https://reddit.com/x{i}{j}",
                "created_utc": "2026-05-04T00:00:00+00:00",
                "author": "u",
                "vader_compound": 0.0,
            }
            db_module.upsert_post(post, db_path=db_path)
            sighting = _make_sighting(severity=sev)
            db_module.add_sighting(pid, post["id"], sighting,
                                    extracted_at=f"2026-05-04T0{j}:00:00+00:00",
                                    db_path=db_path)


def test_get_pain_points_sort_by_sighting_count_desc(fresh_db, sample_embedding,
                                                       embedding_to_bytes):
    import db
    _seed_three_pains(db, fresh_db, embedding_to_bytes, sample_embedding)
    rows = db.get_pain_points(sort_by="sighting_count", order="desc", db_path=fresh_db)
    counts = [r["sighting_count"] for r in rows]
    assert counts == sorted(counts, reverse=True)
    assert counts[0] == 3  # pain B


def test_get_pain_points_sort_by_severity_desc(fresh_db, sample_embedding,
                                                 embedding_to_bytes):
    import db
    _seed_three_pains(db, fresh_db, embedding_to_bytes, sample_embedding)
    rows = db.get_pain_points(sort_by="severity", order="desc", db_path=fresh_db)
    sevs = [r["severity"] for r in rows]
    # pain A=5, pain C=4, pain B=3
    assert sevs == [5, 4, 3]


def test_get_pain_points_pagination(fresh_db, sample_embedding, embedding_to_bytes):
    import db
    _seed_three_pains(db, fresh_db, embedding_to_bytes, sample_embedding)
    page1 = db.get_pain_points(limit=2, offset=0, db_path=fresh_db)
    page2 = db.get_pain_points(limit=2, offset=2, db_path=fresh_db)
    assert len(page1) == 2
    assert len(page2) == 1
    # No overlap
    page1_ids = {r["id"] for r in page1}
    page2_ids = {r["id"] for r in page2}
    assert page1_ids.isdisjoint(page2_ids)


def test_get_pain_points_empty_db(fresh_db):
    import db
    assert db.get_pain_points(db_path=fresh_db) == []


# ---------- Scans ----------

def test_create_scan_returns_int_id(fresh_db, now_iso):
    import db
    sid = db.create_scan({
        "started_at": now_iso,
        "subreddits": ["software"],
        "keywords": ["frustrated"],
        "posts_per_sub": 50,
        "time_filter": "week",
        "vader_threshold": -0.3,
        "filter_mode": "compound",
    }, db_path=fresh_db)
    assert isinstance(sid, int) and sid > 0


def test_update_scan_persists_changes(fresh_db, now_iso):
    import db
    sid = db.create_scan({
        "started_at": now_iso,
        "subreddits": ["software"],
        "keywords": ["frustrated"],
        "posts_per_sub": 50,
        "time_filter": "week",
        "vader_threshold": -0.3,
        "filter_mode": "compound",
    }, db_path=fresh_db)
    db.update_scan(sid, {
        "completed_at": now_iso,
        "posts_fetched": 100,
        "posts_after_vader": 30,
        "pain_points_found": 50,
        "new_pain_points": 40,
        "matched_sightings": 10,
        "status": "completed",
    }, db_path=fresh_db)

    scans = db.get_scans(limit=5, db_path=fresh_db)
    assert len(scans) == 1
    s = scans[0]
    assert s["posts_fetched"] == 100
    assert s["status"] == "completed"


def test_get_scans_orders_by_recent_first(fresh_db):
    import db
    earlier = "2026-05-01T00:00:00+00:00"
    later = "2026-05-04T00:00:00+00:00"
    sid_earlier = db.create_scan({
        "started_at": earlier, "subreddits": ["a"], "keywords": ["k"],
        "posts_per_sub": 10, "time_filter": "week",
        "vader_threshold": 0.0, "filter_mode": "none",
    }, db_path=fresh_db)
    sid_later = db.create_scan({
        "started_at": later, "subreddits": ["a"], "keywords": ["k"],
        "posts_per_sub": 10, "time_filter": "week",
        "vader_threshold": 0.0, "filter_mode": "none",
    }, db_path=fresh_db)

    scans = db.get_scans(limit=5, db_path=fresh_db)
    assert [s["id"] for s in scans] == [sid_later, sid_earlier]


# ---------- Foreign keys ----------

def test_add_sighting_with_missing_pain_point_raises(fresh_db, sample_post, now_iso):
    import db
    db.upsert_post(sample_post, db_path=fresh_db)
    with pytest.raises(sqlite3.IntegrityError):
        db.add_sighting(99999, sample_post["id"], _make_sighting(),
                        extracted_at=now_iso, db_path=fresh_db)


def test_add_sighting_with_missing_post_raises(fresh_db, sample_embedding,
                                                 embedding_to_bytes, now_iso):
    import db
    pid = db.create_pain_point(
        canonical_text="orphan", category="other",
        embedding=embedding_to_bytes(sample_embedding),
        first_seen=now_iso, db_path=fresh_db,
    )
    with pytest.raises(sqlite3.IntegrityError):
        db.add_sighting(pid, "nonexistent_post_id", _make_sighting(),
                        extracted_at=now_iso, db_path=fresh_db)


# ---------- Edge cases ----------

def test_long_post_body_round_trips(fresh_db, sample_post):
    """SQLite TEXT has no practical length limit; verify a 10k-char body survives."""
    import db
    big_body = "x" * 10_000
    post = {**sample_post, "body": big_body}
    db.upsert_post(post, db_path=fresh_db)
    with db.get_db(fresh_db) as conn:
        body = conn.execute("SELECT body FROM posts WHERE id=?",
                             (post["id"],)).fetchone()["body"]
    assert len(body) == 10_000
    assert body == big_body


def test_get_processed_post_ids_empty(fresh_db):
    """No sightings yet → empty set."""
    import db
    assert db.get_processed_post_ids(db_path=fresh_db) == set()


def test_get_processed_post_ids_returns_only_posts_with_sightings(
    fresh_db, sample_post, sample_embedding, embedding_to_bytes, now_iso
):
    """A post that's been upserted but has no sightings is NOT in the set —
    presence in the set means 'we extracted from this post already'."""
    import db
    # Post upserted but no sightings
    db.upsert_post(sample_post, db_path=fresh_db)
    assert db.get_processed_post_ids(db_path=fresh_db) == set()

    # Add a pain_point + sighting linking to this post
    blob = embedding_to_bytes(sample_embedding)
    pain_id = db.create_pain_point(
        canonical_text="test", category="other", embedding=blob,
        first_seen=now_iso, db_path=fresh_db,
    )
    sighting = {
        "quote": "q", "pain_text": "test", "severity": 3, "category": "other",
        "affected_software": "x", "product_idea": None,
        "workaround": None, "existing_solutions": None, "wtp_signal": None,
    }
    db.add_sighting(pain_id, sample_post["id"], sighting,
                     extracted_at=now_iso, db_path=fresh_db)

    assert db.get_processed_post_ids(db_path=fresh_db) == {sample_post["id"]}


def test_iso_timestamp_round_trips(fresh_db, sample_embedding, embedding_to_bytes):
    """Timestamps are stored as TEXT; verify they come back identical (no implicit conversion)."""
    import db
    ts = "2026-05-04T13:42:17.123456+00:00"
    pid = db.create_pain_point(
        canonical_text="ts test", category="other",
        embedding=embedding_to_bytes(sample_embedding),
        first_seen=ts, db_path=fresh_db,
    )
    detail = db.get_pain_point_detail(pid, db_path=fresh_db)
    assert detail["first_seen"] == ts


# ---------- Saved subreddits ----------

def test_init_db_creates_saved_subreddits_table(fresh_db):
    """The new persistent-library table exists after init."""
    import db
    with db.get_db(fresh_db) as conn:
        names = {row[0] for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        )}
    assert "saved_subreddits" in names


def test_list_saved_subreddits_empty(fresh_db):
    import db
    assert db.list_saved_subreddits(db_path=fresh_db) == []


def test_add_saved_subreddit_persists_and_lists(fresh_db):
    import db
    db.add_saved_subreddit("software", db_path=fresh_db)
    db.add_saved_subreddit("startups", db_path=fresh_db)
    rows = db.list_saved_subreddits(db_path=fresh_db)
    names = [r["name"] for r in rows]
    # Sorted alphabetically for predictable UI rendering.
    assert names == ["software", "startups"]
    # added_at populated.
    assert all(r["added_at"] for r in rows)


def test_add_saved_subreddit_normalizes_name(fresh_db):
    """Lowercase, strip whitespace, strip leading 'r/' or '/r/'."""
    import db
    db.add_saved_subreddit("  R/Software  ", db_path=fresh_db)
    db.add_saved_subreddit("/r/STARTUPS", db_path=fresh_db)
    names = [r["name"] for r in db.list_saved_subreddits(db_path=fresh_db)]
    assert names == ["software", "startups"]


def test_add_saved_subreddit_is_idempotent(fresh_db):
    """Adding the same sub twice keeps one row, doesn't raise."""
    import db
    db.add_saved_subreddit("software", db_path=fresh_db)
    db.add_saved_subreddit("software", db_path=fresh_db)
    db.add_saved_subreddit("SOFTWARE", db_path=fresh_db)  # also a dup post-normalization
    rows = db.list_saved_subreddits(db_path=fresh_db)
    assert [r["name"] for r in rows] == ["software"]


def test_add_saved_subreddit_rejects_empty(fresh_db):
    import db
    with pytest.raises(ValueError):
        db.add_saved_subreddit("", db_path=fresh_db)
    with pytest.raises(ValueError):
        db.add_saved_subreddit("   ", db_path=fresh_db)
    with pytest.raises(ValueError):
        db.add_saved_subreddit("r/", db_path=fresh_db)  # nothing after the prefix


def test_remove_saved_subreddit_removes_existing(fresh_db):
    import db
    db.add_saved_subreddit("software", db_path=fresh_db)
    db.add_saved_subreddit("startups", db_path=fresh_db)
    db.remove_saved_subreddit("software", db_path=fresh_db)
    names = [r["name"] for r in db.list_saved_subreddits(db_path=fresh_db)]
    assert names == ["startups"]


def test_remove_saved_subreddit_normalizes_and_no_op_on_missing(fresh_db):
    """Remove is normalised the same way add is, and silently no-ops on misses."""
    import db
    db.add_saved_subreddit("software", db_path=fresh_db)
    db.remove_saved_subreddit("R/SOFTWARE", db_path=fresh_db)  # normalised
    assert db.list_saved_subreddits(db_path=fresh_db) == []
    # Removing again must not raise.
    db.remove_saved_subreddit("software", db_path=fresh_db)


# ---------- Last-used subreddits (derived from scans) ----------

def test_get_last_subreddits_empty_when_no_scans(fresh_db):
    import db
    assert db.get_last_subreddits(db_path=fresh_db) == []


# ---------- Per-stage post records (drives clickable funnel) ----------

def test_init_db_creates_scan_posts_table(fresh_db):
    import db
    with db.get_db(fresh_db) as conn:
        names = {row[0] for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        )}
    assert "scan_posts" in names


def test_sightings_table_has_dedup_action_and_scan_id(fresh_db):
    """Additive migrations expose dedup_action + scan_id on sightings."""
    import db
    with db.get_db(fresh_db) as conn:
        cols = {row[1] for row in conn.execute("PRAGMA table_info(sightings)")}
    assert "dedup_action" in cols
    assert "scan_id" in cols


def _seed_scan_and_post(db_module, db_path, *, post_id="p1", subreddit="iot"):
    """Helper: create a scan and a post, return (scan_id, post_id)."""
    sid = db_module.create_scan({
        "started_at": "2026-05-10T10:00:00+00:00",
        "subreddits": [subreddit], "keywords": ["k"],
        "posts_per_sub": 10, "time_filter": "week",
        "vader_threshold": -0.3, "filter_mode": "compound",
    }, db_path=db_path)
    db_module.upsert_post({
        "id": post_id, "subreddit": subreddit, "title": f"t {post_id}", "body": "b",
        "score": 5, "num_comments": 1,
        "url": f"https://reddit.com/r/{subreddit}/comments/{post_id}/x/",
        "created_utc": "2026-05-10T09:00:00+00:00", "author": "u",
        "vader_compound": -0.4,
    }, db_path=db_path)
    return sid, post_id


def test_record_scan_posts_persists_one_row_per_post(fresh_db):
    import db
    sid, _ = _seed_scan_and_post(db, fresh_db, post_id="a")
    db.upsert_post({"id": "b", "subreddit": "iot", "title": "t b", "body": "",
                     "score": 0, "num_comments": 0,
                     "url": "https://reddit.com/r/iot/comments/b/x/",
                     "created_utc": None, "author": None, "vader_compound": None,
                    }, db_path=fresh_db)
    db.record_scan_posts(sid, ["a", "b"], "fetched", db_path=fresh_db)
    rows = db.get_scan_posts(sid, "fetched", db_path=fresh_db)
    ids = sorted(r["post_id"] for r in rows)
    assert ids == ["a", "b"]
    # Each row carries the joined post fields the modal needs.
    assert all("title" in r and "subreddit" in r and "url" in r for r in rows)


def test_record_scan_posts_is_idempotent(fresh_db):
    """Composite PK (scan_id, post_id, stage) → re-recording the same triple is a no-op."""
    import db
    sid, pid = _seed_scan_and_post(db, fresh_db)
    db.record_scan_posts(sid, [pid], "fetched", db_path=fresh_db)
    db.record_scan_posts(sid, [pid], "fetched", db_path=fresh_db)
    rows = db.get_scan_posts(sid, "fetched", db_path=fresh_db)
    assert len(rows) == 1


def test_record_scan_posts_same_post_multiple_stages(fresh_db):
    """A post recorded at 'fetched' AND 'vader_dropped' is two distinct rows."""
    import db
    sid, pid = _seed_scan_and_post(db, fresh_db)
    db.record_scan_posts(sid, [pid], "fetched", db_path=fresh_db)
    db.record_scan_posts(sid, [pid], "vader_dropped", db_path=fresh_db)
    assert len(db.get_scan_posts(sid, "fetched", db_path=fresh_db)) == 1
    assert len(db.get_scan_posts(sid, "vader_dropped", db_path=fresh_db)) == 1


def test_get_scan_posts_empty_for_unknown_stage(fresh_db):
    import db
    sid, pid = _seed_scan_and_post(db, fresh_db)
    db.record_scan_posts(sid, [pid], "fetched", db_path=fresh_db)
    assert db.get_scan_posts(sid, "vader_dropped", db_path=fresh_db) == []


def test_add_sighting_accepts_scan_id_and_dedup_action(fresh_db, sample_embedding, embedding_to_bytes, now_iso):
    """The two new optional kwargs surface as columns on the sighting row."""
    import db
    sid, pid = _seed_scan_and_post(db, fresh_db, post_id="x")
    blob = embedding_to_bytes(sample_embedding)
    pp_id = db.create_pain_point("p", "other", blob, now_iso, db_path=fresh_db)
    db.add_sighting(pp_id, "x", {
        "quote": None, "pain_text": "p", "severity": 3, "category": "other",
        "affected_software": None, "product_idea": None,
        "workaround": None, "existing_solutions": None, "wtp_signal": None,
    }, extracted_at=now_iso, scan_id=sid, dedup_action="new", db_path=fresh_db)
    with db.get_db(fresh_db) as conn:
        row = dict(conn.execute(
            "SELECT scan_id, dedup_action FROM sightings WHERE pain_point_id=?", (pp_id,)
        ).fetchone())
    assert row["scan_id"] == sid
    assert row["dedup_action"] == "new"


def test_get_scan_pain_sightings_filters_by_action(fresh_db, sample_embedding, embedding_to_bytes, now_iso):
    """Returns sightings tagged to a scan, optionally filtered by dedup_action."""
    import db
    sid, _ = _seed_scan_and_post(db, fresh_db, post_id="p1")
    db.upsert_post({"id": "p2", "subreddit": "iot", "title": "t2", "body": "",
                     "score": 0, "num_comments": 0,
                     "url": "https://reddit.com/r/iot/comments/p2/x/",
                     "created_utc": None, "author": None, "vader_compound": None,
                    }, db_path=fresh_db)
    blob = embedding_to_bytes(sample_embedding)
    pp_a = db.create_pain_point("a", "other", blob, now_iso, db_path=fresh_db)
    pp_b = db.create_pain_point("b", "other", blob, now_iso, db_path=fresh_db)
    sighting_skel = {"quote": None, "pain_text": "x", "severity": 3, "category": "other",
                     "affected_software": None, "product_idea": None,
                     "workaround": None, "existing_solutions": None, "wtp_signal": None}
    db.add_sighting(pp_a, "p1", sighting_skel, extracted_at=now_iso,
                    scan_id=sid, dedup_action="new", db_path=fresh_db)
    db.add_sighting(pp_b, "p2", sighting_skel, extracted_at=now_iso,
                    scan_id=sid, dedup_action="matched", db_path=fresh_db)

    all_rows = db.get_scan_pain_sightings(sid, db_path=fresh_db)
    assert len(all_rows) == 2
    new_only = db.get_scan_pain_sightings(sid, dedup_action="new", db_path=fresh_db)
    assert len(new_only) == 1
    assert new_only[0]["pain_point_id"] == pp_a
    matched_only = db.get_scan_pain_sightings(sid, dedup_action="matched", db_path=fresh_db)
    assert len(matched_only) == 1
    assert matched_only[0]["pain_point_id"] == pp_b


# ---------- Solution-awareness aggregates on pain_points ----------
#
# We extract `existing_solutions`, `workaround`, `wtp_signal` per sighting.
# Surface them as counts on each pain_point row so the UI can show "is this
# already solved?" badges and let the user filter to open opportunities.

def _seed_pain_with_sightings(db_module, db_path, *, canonical, sightings):
    """Helper: create a pain point and add the given sightings (list of dicts).
    Each dict can override quote/severity/category/workaround/existing_solutions/wtp_signal."""
    import struct
    from datetime import datetime, timezone
    blob = struct.pack("384f", *([0.1] * 384))
    now = datetime.now(timezone.utc).isoformat()
    pid = db_module.create_pain_point(
        canonical_text=canonical, category="other",
        embedding=blob, first_seen=now, db_path=db_path,
    )
    for i, s in enumerate(sightings):
        post_id = f"{canonical[:5]}_p{i}"
        db_module.upsert_post({
            "id": post_id, "subreddit": "iot",
            "title": f"t{i}", "body": "b",
            "score": 1, "num_comments": 0,
            "url": f"https://reddit.com/r/iot/comments/{post_id}/x/",
            "created_utc": now, "author": "u", "vader_compound": -0.5,
        }, db_path=db_path)
        db_module.add_sighting(pid, post_id, {
            "quote": "q", "pain_text": canonical,
            "severity": s.get("severity", 3), "category": "other",
            "affected_software": None, "product_idea": None,
            "workaround": s.get("workaround"),
            "existing_solutions": s.get("existing_solutions"),
            "wtp_signal": s.get("wtp_signal"),
        }, extracted_at=now, db_path=db_path)
    return pid


def test_get_pain_points_includes_signal_counts(fresh_db):
    """Each row exposes solutions_count, workarounds_count, wtp_count.
    Empty strings count as null — they're the LLM's way of saying 'no signal'."""
    import db
    pid = _seed_pain_with_sightings(db, fresh_db, canonical="thing breaks", sightings=[
        {"existing_solutions": "FooApp, BarTool", "workaround": "restart it",       "wtp_signal": "would pay $10/mo"},
        {"existing_solutions": "BazSuite",         "workaround": None,               "wtp_signal": None},
        {"existing_solutions": "",                 "workaround": "use a script",     "wtp_signal": ""},
        {"existing_solutions": None,               "workaround": None,               "wtp_signal": None},
    ])
    rows = db.get_pain_points(db_path=fresh_db)
    row = next(r for r in rows if r["id"] == pid)
    assert row["solutions_count"] == 2
    assert row["workarounds_count"] == 2
    assert row["wtp_count"] == 1


def test_get_pain_points_zero_signals_when_no_sightings(fresh_db):
    """A pain point with no sightings reports 0 for every signal count."""
    import db
    import struct
    blob = struct.pack("384f", *([0.1] * 384))
    pid = db.create_pain_point(
        canonical_text="lonely pain", category="other",
        embedding=blob, first_seen="2026-05-10T10:00:00+00:00",
        db_path=fresh_db,
    )
    rows = db.get_pain_points(db_path=fresh_db)
    row = next(r for r in rows if r["id"] == pid)
    assert row["solutions_count"] == 0
    assert row["workarounds_count"] == 0
    assert row["wtp_count"] == 0


def test_get_pain_points_sortable_by_solutions_count(fresh_db):
    """Sort ascending → 'open opportunities' (fewest existing solutions) first."""
    import db
    pid_solved = _seed_pain_with_sightings(db, fresh_db, canonical="solved problem", sightings=[
        {"existing_solutions": "A, B, C"}, {"existing_solutions": "D"},
    ])
    pid_open = _seed_pain_with_sightings(db, fresh_db, canonical="open problem", sightings=[
        {"existing_solutions": None}, {"existing_solutions": ""},
    ])
    rows = db.get_pain_points(sort_by="solutions_count", order="asc", db_path=fresh_db)
    ids = [r["id"] for r in rows]
    assert ids.index(pid_open) < ids.index(pid_solved)


def test_get_pain_points_filter_by_max_solutions(fresh_db):
    """max_solutions=0 returns only pains nobody has mentioned an existing tool for."""
    import db
    pid_solved = _seed_pain_with_sightings(db, fresh_db, canonical="has tools", sightings=[
        {"existing_solutions": "Foo"},
    ])
    pid_open = _seed_pain_with_sightings(db, fresh_db, canonical="no tools mentioned", sightings=[
        {"existing_solutions": None},
    ])
    rows = db.get_pain_points(max_solutions=0, db_path=fresh_db)
    ids = {r["id"] for r in rows}
    assert pid_open in ids
    assert pid_solved not in ids


def test_get_pain_point_detail_includes_signal_counts(fresh_db):
    """Detail endpoint exposes the same aggregates so the modal can display them."""
    import db
    pid = _seed_pain_with_sightings(db, fresh_db, canonical="detail pain", sightings=[
        {"existing_solutions": "X", "workaround": "Y", "wtp_signal": "Z"},
        {"existing_solutions": None, "workaround": "Y2", "wtp_signal": None},
    ])
    detail = db.get_pain_point_detail(pid, db_path=fresh_db)
    assert detail["solutions_count"] == 1
    assert detail["workarounds_count"] == 2
    assert detail["wtp_count"] == 1


# ---------- Funnel telemetry on scans ----------

def test_scans_table_has_funnel_columns(fresh_db):
    """Schema has the four new funnel columns added for diagnostics."""
    import db
    with db.get_db(fresh_db) as conn:
        cols = {row[1] for row in conn.execute("PRAGMA table_info(scans)")}
    expected = {
        "posts_skipped_already_mined",
        "llm_posts_in",
        "llm_posts_with_pain",
        "review_sightings",
    }
    assert expected.issubset(cols)


def test_update_scan_accepts_funnel_keys(fresh_db):
    """All four new funnel columns must be in the update_scan whitelist."""
    import db
    sid = db.create_scan({
        "started_at": "2026-05-10T10:00:00+00:00",
        "subreddits": ["s"], "keywords": ["k"],
        "posts_per_sub": 10, "time_filter": "week",
        "vader_threshold": -0.3, "filter_mode": "compound",
    }, db_path=fresh_db)
    db.update_scan(sid, {
        "posts_skipped_already_mined": 5,
        "llm_posts_in": 20,
        "llm_posts_with_pain": 12,
        "review_sightings": 3,
    }, db_path=fresh_db)
    row = db.get_scan(sid, db_path=fresh_db)
    assert row["posts_skipped_already_mined"] == 5
    assert row["llm_posts_in"] == 20
    assert row["llm_posts_with_pain"] == 12
    assert row["review_sightings"] == 3


def test_get_scan_returns_full_row_with_parsed_lists(fresh_db):
    """db.get_scan(id) returns the row, parsing JSON-encoded subreddits/keywords."""
    import db
    sid = db.create_scan({
        "started_at": "2026-05-10T10:00:00+00:00",
        "subreddits": ["software", "iot"], "keywords": ["broken", "fed up"],
        "posts_per_sub": 50, "time_filter": "week",
        "vader_threshold": -0.3, "filter_mode": "neg",
    }, db_path=fresh_db)
    row = db.get_scan(sid, db_path=fresh_db)
    assert row["id"] == sid
    assert row["subreddits"] == ["software", "iot"]
    assert row["keywords"] == ["broken", "fed up"]
    # Funnel cols default to 0 / None until update_scan is called.
    assert row["posts_fetched"] == 0
    assert row["posts_skipped_already_mined"] == 0


def test_get_scan_raises_on_missing_id(fresh_db):
    import db
    with pytest.raises(KeyError):
        db.get_scan(99999, db_path=fresh_db)


def test_get_last_subreddits_returns_most_recent_scan(fresh_db):
    """Reads the JSON-encoded subreddits column from the most recent scan row."""
    import db
    db.create_scan({
        "started_at": "2026-05-09T10:00:00+00:00",
        "subreddits": ["software"], "keywords": ["broken"],
        "posts_per_sub": 50, "time_filter": "week",
        "vader_threshold": -0.3, "filter_mode": "or",
    }, db_path=fresh_db)
    db.create_scan({
        "started_at": "2026-05-10T10:00:00+00:00",
        "subreddits": ["startups", "SaaS"], "keywords": ["broken"],
        "posts_per_sub": 50, "time_filter": "week",
        "vader_threshold": -0.3, "filter_mode": "or",
    }, db_path=fresh_db)
    assert db.get_last_subreddits(db_path=fresh_db) == ["startups", "SaaS"]

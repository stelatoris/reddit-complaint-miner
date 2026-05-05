"""
Tests for pipeline.py — persistence + dedup orchestration.

Two responsibilities under test:

1. filter_already_extracted(posts, db_path) → (fresh_posts, skipped_posts)
   skips posts we've already extracted pain from in earlier scans.

2. persist_and_dedup(results, emit, db_path, embed_fn) → counts dict
   walks LLM results, classifies each pain via dedup, writes posts/sightings/
   pain_points to the DB. Emits a 'dedup' event for EVERY classification
   (including ones whose sighting write fails due to UNIQUE constraint —
   this is the bug we're fixing in this patch).

Tests use fake embed_fn (synthetic vectors) so they're fast and the
similarity scores are precise.
"""

import math


def vec_at_sim(s: float, dim: int = 384) -> list[float]:
    """Unit vector with cosine similarity exactly `s` to REF below."""
    return [s, math.sqrt(max(0.0, 1.0 - s * s))] + [0.0] * (dim - 2)


REF = [1.0] + [0.0] * 383


def make_embed_fn(mapping: dict[str, list[float]]):
    """embed_fn that returns specified vectors for known texts."""
    counter = [10]
    def fake(text: str) -> list[float]:
        if text in mapping:
            return mapping[text]
        idx = counter[0]; counter[0] += 1
        v = [0.0] * 384
        if idx < 384:
            v[idx] = 1.0
        return v
    return fake


def make_post(post_id="p1", title="Title", url=None):
    return {
        "id": post_id,
        "subreddit": "software",
        "title": title,
        "body": "body",
        "score": 1,
        "num_comments": 0,
        "url": url or f"https://reddit.com/r/software/comments/{post_id}/x/",
        "created_utc": "2026-05-04T10:00:00+00:00",
        "author": "u",
        "vader_compound": -0.5,
    }


def make_pain(text="X is broken", category="reliability", severity=3):
    return {
        "pain": text,
        "category": category,
        "severity": severity,
        "quote": "q",
        "affected_software": "X",
        "product_idea": "Y",
        "workaround": None,
        "existing_solutions": None,
        "wtp_signal": None,
    }


# ---------- filter_already_extracted ----------

def test_filter_empty_db_returns_all_posts_as_fresh(fresh_db):
    import pipeline
    posts = [make_post("a"), make_post("b")]
    fresh, skipped = pipeline.filter_already_extracted(posts, db_path=fresh_db)
    assert {p["id"] for p in fresh} == {"a", "b"}
    assert skipped == []


def test_filter_skips_posts_with_existing_sightings(
    fresh_db, sample_embedding, embedding_to_bytes, now_iso
):
    """Once a sighting exists for a post, that post is filtered out."""
    import db, pipeline
    # Seed: post "a" has been upserted AND has a sighting
    post_a = make_post("a")
    db.upsert_post(post_a, db_path=fresh_db)
    pid = db.create_pain_point(
        canonical_text="x", category="other",
        embedding=embedding_to_bytes(sample_embedding),
        first_seen=now_iso, db_path=fresh_db,
    )
    db.add_sighting(pid, "a", {
        "quote": "q", "pain_text": "x", "severity": 3, "category": "other",
        "affected_software": "X", "product_idea": None,
        "workaround": None, "existing_solutions": None, "wtp_signal": None,
    }, extracted_at=now_iso, db_path=fresh_db)

    incoming = [make_post("a"), make_post("b")]
    fresh, skipped = pipeline.filter_already_extracted(incoming, db_path=fresh_db)
    assert {p["id"] for p in fresh} == {"b"}
    assert {p["id"] for p in skipped} == {"a"}


def test_filter_does_not_skip_posts_only_upserted_without_sightings(
    fresh_db
):
    """Upserted-but-not-yet-extracted post should still be processed.
    The skip key is sightings, not post existence."""
    import db, pipeline
    db.upsert_post(make_post("a"), db_path=fresh_db)
    fresh, skipped = pipeline.filter_already_extracted([make_post("a")], db_path=fresh_db)
    assert len(fresh) == 1
    assert skipped == []


# ---------- persist_and_dedup ----------

def _capture_emits():
    """Return (emit_fn, captured_list) for collecting emit() calls."""
    captured: list[dict] = []
    def emit(event):
        captured.append(event)
    return emit, captured


def test_persist_new_pain_creates_pain_point_and_sighting(fresh_db):
    """Empty DB + 1 result with 1 pain → creates pain_point, sighting, count.new=1."""
    import db, pipeline
    emit, events = _capture_emits()
    embed_fn = make_embed_fn({"X is broken": vec_at_sim(0.0)})
    results = [{**make_post("p1"), "pain_points": [make_pain("X is broken")]}]
    counts = pipeline.persist_and_dedup(results, emit, db_path=fresh_db, embed_fn=embed_fn)
    assert counts == {"new": 1, "matched": 0, "review": 0}

    with db.get_db(fresh_db) as conn:
        n_pp = conn.execute("SELECT COUNT(*) FROM pain_points").fetchone()[0]
        n_sg = conn.execute("SELECT COUNT(*) FROM sightings").fetchone()[0]
    assert n_pp == 1 and n_sg == 1

    dedup_events = [e for e in events if e["type"] == "dedup"]
    assert len(dedup_events) == 1
    assert dedup_events[0]["action"] == "new"


def test_persist_matched_pain_adds_sighting_to_existing(
    fresh_db, sample_embedding, embedding_to_bytes, now_iso,
):
    """Existing pain_point + matching new pain → adds sighting, count.matched=1."""
    import db, pipeline
    # Seed an existing pain_point with embedding REF
    db.create_pain_point(
        canonical_text="seed pain", category="reliability",
        embedding=embedding_to_bytes(REF),
        first_seen=now_iso, db_path=fresh_db,
    )
    emit, events = _capture_emits()
    # New pain has sim=0.85 with REF → matched
    embed_fn = make_embed_fn({"matching pain": vec_at_sim(0.85)})
    results = [{**make_post("p2"), "pain_points": [make_pain("matching pain")]}]
    counts = pipeline.persist_and_dedup(results, emit, db_path=fresh_db, embed_fn=embed_fn)
    assert counts == {"new": 0, "matched": 1, "review": 0}

    with db.get_db(fresh_db) as conn:
        n_pp = conn.execute("SELECT COUNT(*) FROM pain_points").fetchone()[0]
        n_sg = conn.execute("SELECT COUNT(*) FROM sightings").fetchone()[0]
    assert n_pp == 1 and n_sg == 1


def test_persist_review_pain(fresh_db, sample_embedding, embedding_to_bytes, now_iso):
    """Existing pain_point + 0.62-sim new pain → review tier (0.55-0.70)."""
    import db, pipeline
    db.create_pain_point(
        canonical_text="seed", category="other",
        embedding=embedding_to_bytes(REF),
        first_seen=now_iso, db_path=fresh_db,
    )
    emit, events = _capture_emits()
    embed_fn = make_embed_fn({"sortof similar": vec_at_sim(0.62)})
    results = [{**make_post("p3"), "pain_points": [make_pain("sortof similar")]}]
    counts = pipeline.persist_and_dedup(results, emit, db_path=fresh_db, embed_fn=embed_fn)
    assert counts == {"new": 0, "matched": 0, "review": 1}


def test_persist_matched_with_dup_sighting_emits_dedup_event_anyway(
    fresh_db, sample_embedding, embedding_to_bytes, now_iso,
):
    """The bug fix: when a pain matches an existing pain_point but the sighting
    write fails due to UNIQUE(pain_point, post), we MUST still emit the dedup
    event so the user can see what was decided. Previously the IntegrityError
    handler 'continue'd past the emit, losing the structured event."""
    import db, pipeline
    # Seed: pain_point pp=1 with embedding REF, AND a sighting from post "p1"
    pid = db.create_pain_point(
        canonical_text="seed pain", category="reliability",
        embedding=embedding_to_bytes(REF),
        first_seen=now_iso, db_path=fresh_db,
    )
    db.upsert_post(make_post("p1"), db_path=fresh_db)
    db.add_sighting(pid, "p1", {
        "quote": "q", "pain_text": "seed pain", "severity": 3, "category": "reliability",
        "affected_software": "X", "product_idea": None,
        "workaround": None, "existing_solutions": None, "wtp_signal": None,
    }, extracted_at=now_iso, db_path=fresh_db)

    # Now run persist_and_dedup with a pain that matches pp=1 from the same post p1.
    # The classify step returns matched, but add_sighting will hit the UNIQUE
    # constraint. We expect a dedup event AND a log line.
    emit, events = _capture_emits()
    embed_fn = make_embed_fn({"another phrasing": vec_at_sim(0.85)})
    results = [{**make_post("p1"), "pain_points": [make_pain("another phrasing")]}]
    counts = pipeline.persist_and_dedup(results, emit, db_path=fresh_db, embed_fn=embed_fn)

    # Sighting was NOT added (the seed sighting still stands as the only one)
    with db.get_db(fresh_db) as conn:
        n_sg = conn.execute("SELECT COUNT(*) FROM sightings").fetchone()[0]
    assert n_sg == 1

    # Counts reflect only successful writes — the dup attempt doesn't count.
    assert counts == {"new": 0, "matched": 0, "review": 0}

    # The user-facing dedup event MUST have been emitted (action=matched).
    dedup_events = [e for e in events if e["type"] == "dedup"]
    assert len(dedup_events) == 1
    assert dedup_events[0]["action"] == "matched"
    assert dedup_events[0]["pain_point_id"] == pid

    # AND a log line indicating the dup-skip was emitted.
    log_msgs = [e.get("msg", "") for e in events if e.get("type") == "log"]
    assert any("dup sighting skipped" in m for m in log_msgs)


def test_persist_handles_empty_results(fresh_db):
    """Edge: zero results → counts all zero, no events beyond stage banners."""
    import pipeline
    emit, events = _capture_emits()
    counts = pipeline.persist_and_dedup([], emit, db_path=fresh_db, embed_fn=lambda t: [0.0]*384)
    assert counts == {"new": 0, "matched": 0, "review": 0}

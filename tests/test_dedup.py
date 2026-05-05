"""
Tests for dedup.py — the function that decides whether a freshly-extracted
pain matches an existing pain_point in the DB.

Strategy: tests use FAKE embeddings (constructed unit vectors with known cosine
similarity to a reference) instead of running sentence-transformers. This keeps
tests fast (no model load) and makes threshold-boundary cases precise.

Public surface under test:
    classify_pain_match(pain_text, embed_fn, db_path) -> dict

The returned dict shape:
    {
        "action": "new" | "matched" | "review",
        "pain_point_id": int | None,   # existing id if matched/review, None if new
        "similarity": float,
        "embedding": list[float],       # 384-dim, what embed_fn returned
    }

The function is a pure decision: it does NOT write anything to the DB. Caller
handles create_pain_point (when action=="new") and add_sighting in all cases.
"""

import math

import pytest


# ---------- Fake embedding helpers ----------

def vec_at_sim(s: float, dim: int = 384) -> list[float]:
    """Unit vector whose cosine with REF (below) equals exactly `s`.

    Construction: [s, sqrt(1 - s²), 0, 0, ...].  Norm = 1.  Dot with REF = s.
    """
    if not -1.0 <= s <= 1.0:
        raise ValueError(f"similarity must be in [-1, 1], got {s}")
    return [s, math.sqrt(max(0.0, 1.0 - s * s))] + [0.0] * (dim - 2)


REF = [1.0] + [0.0] * 383  # reference vector — cos(REF, vec_at_sim(s)) == s


def make_embed_fn(mapping: dict[str, list[float]]):
    """Return an embed_fn that maps known texts to specified vectors.

    Texts not in `mapping` get a unique-per-text vector so unrelated pains
    don't accidentally match each other.
    """
    counter = [10]  # mutable so we can keep handing out new fallback dims
    def fake(text: str) -> list[float]:
        if text in mapping:
            return mapping[text]
        # Each unknown text gets its own basis dimension → all unrelated
        # texts are mutually orthogonal, similarity 0 with REF and each other.
        idx = counter[0]
        counter[0] += 1
        v = [0.0] * 384
        if idx < 384:
            v[idx] = 1.0
        return v
    return fake


# ---------- Helpers ----------

def _seed_pain_with_embedding(db_module, db_path, vec, canonical="seed pain",
                                category="other", first_seen="2026-05-04T10:00:00+00:00",
                                status="active"):
    """Insert a pain_point with a chosen embedding. Return its id.
    Mark archived if status != 'active' to test the 'inactive ignored' path."""
    from embeddings import embedding_to_bytes
    pid = db_module.create_pain_point(
        canonical_text=canonical,
        category=category,
        embedding=embedding_to_bytes(vec),
        first_seen=first_seen,
        db_path=db_path,
    )
    if status != "active":
        with db_module.get_db(db_path) as conn:
            conn.execute("UPDATE pain_points SET status=? WHERE id=?", (status, pid))
            conn.commit()
    return pid


# ---------- Empty DB ----------

def test_empty_db_returns_new(fresh_db):
    """No existing pains → action='new', no match id, similarity 0."""
    import dedup
    embed_fn = make_embed_fn({"my pain": vec_at_sim(0.5)})
    result = dedup.classify_pain_match("my pain", embed_fn, db_path=fresh_db)
    assert result["action"] == "new"
    assert result["pain_point_id"] is None
    assert result["similarity"] == 0.0


def test_returns_embedding_so_caller_can_store_it(fresh_db):
    """The function computed an embedding — caller needs it back to persist."""
    import dedup
    target_vec = vec_at_sim(0.5)
    embed_fn = make_embed_fn({"my pain": target_vec})
    result = dedup.classify_pain_match("my pain", embed_fn, db_path=fresh_db)
    assert isinstance(result["embedding"], list)
    assert len(result["embedding"]) == 384
    # Same vector we returned from the fake — sanity check that it's not transformed.
    for a, b in zip(result["embedding"], target_vec):
        assert abs(a - b) < 1e-9


# ---------- Single existing pain — three tiers ----------

def test_high_similarity_returns_matched(fresh_db):
    """Existing pain with sim=0.90 to new → action='matched'."""
    import db, dedup
    existing_id = _seed_pain_with_embedding(db, fresh_db, REF)
    embed_fn = make_embed_fn({"new pain": vec_at_sim(0.90)})
    result = dedup.classify_pain_match("new pain", embed_fn, db_path=fresh_db)
    assert result["action"] == "matched"
    assert result["pain_point_id"] == existing_id
    assert abs(result["similarity"] - 0.90) < 1e-3


def test_review_similarity_returns_review(fresh_db):
    """Existing pain with sim=0.62 → action='review' (between 0.55 and 0.70)."""
    import db, dedup
    existing_id = _seed_pain_with_embedding(db, fresh_db, REF)
    embed_fn = make_embed_fn({"new pain": vec_at_sim(0.62)})
    result = dedup.classify_pain_match("new pain", embed_fn, db_path=fresh_db)
    assert result["action"] == "review"
    assert result["pain_point_id"] == existing_id
    assert abs(result["similarity"] - 0.62) < 1e-3


def test_low_similarity_returns_new(fresh_db):
    """Existing pain with sim=0.40 → action='new' (well below 0.55 review threshold)."""
    import db, dedup
    _seed_pain_with_embedding(db, fresh_db, REF)
    embed_fn = make_embed_fn({"new pain": vec_at_sim(0.40)})
    result = dedup.classify_pain_match("new pain", embed_fn, db_path=fresh_db)
    assert result["action"] == "new"
    assert result["pain_point_id"] is None


# ---------- Threshold boundaries (≥ inclusive) ----------

def test_at_auto_merge_threshold_is_matched(fresh_db):
    """sim ≈ 0.70 (the AUTO_MERGE_THRESHOLD) → matched. >= is inclusive."""
    import db, dedup
    from embeddings import AUTO_MERGE_THRESHOLD
    assert AUTO_MERGE_THRESHOLD == 0.70  # tests assume current value
    existing_id = _seed_pain_with_embedding(db, fresh_db, REF)
    # Use 0.701 to safely clear float-precision wobble at exact 0.70.
    embed_fn = make_embed_fn({"new pain": vec_at_sim(0.701)})
    result = dedup.classify_pain_match("new pain", embed_fn, db_path=fresh_db)
    assert result["action"] == "matched"
    assert result["pain_point_id"] == existing_id


def test_at_review_threshold_is_review(fresh_db):
    """sim ≈ 0.55 (the REVIEW_THRESHOLD) → review. >= inclusive."""
    import db, dedup
    from embeddings import REVIEW_THRESHOLD
    assert REVIEW_THRESHOLD == 0.55
    existing_id = _seed_pain_with_embedding(db, fresh_db, REF)
    embed_fn = make_embed_fn({"new pain": vec_at_sim(0.551)})
    result = dedup.classify_pain_match("new pain", embed_fn, db_path=fresh_db)
    assert result["action"] == "review"
    assert result["pain_point_id"] == existing_id


def test_just_below_review_threshold_is_new(fresh_db):
    """sim ≈ 0.549 (just below REVIEW_THRESHOLD) → new."""
    import db, dedup
    _seed_pain_with_embedding(db, fresh_db, REF)
    embed_fn = make_embed_fn({"new pain": vec_at_sim(0.549)})
    result = dedup.classify_pain_match("new pain", embed_fn, db_path=fresh_db)
    assert result["action"] == "new"
    assert result["pain_point_id"] is None


# ---------- Multiple existing — pick best ----------

def test_picks_highest_similarity_when_multiple(fresh_db):
    """Two existing pains; new pain is closer to one than the other."""
    import db, dedup
    # Existing A is REF; existing B is at sim=0.0 with REF (orthogonal).
    far_vec = [0.0, 0.0, 1.0] + [0.0] * 381
    id_A = _seed_pain_with_embedding(db, fresh_db, REF, canonical="pain A")
    id_B = _seed_pain_with_embedding(db, fresh_db, far_vec, canonical="pain B")

    # New pain has sim=0.9 with A, and sim≈0 with B (since [0.9, 0.4359, 0, ...]
    # has ~0 in the 3rd dim where B lives).
    embed_fn = make_embed_fn({"new pain": vec_at_sim(0.9)})
    result = dedup.classify_pain_match("new pain", embed_fn, db_path=fresh_db)
    assert result["action"] == "matched"
    assert result["pain_point_id"] == id_A  # closer to A, not B


# ---------- Inactive pain_points ignored ----------

def test_archived_pain_points_are_ignored(fresh_db):
    """Existing archived pain_point should not be matched against."""
    import db, dedup
    _seed_pain_with_embedding(db, fresh_db, REF, status="archived")
    embed_fn = make_embed_fn({"new pain": vec_at_sim(0.99)})
    result = dedup.classify_pain_match("new pain", embed_fn, db_path=fresh_db)
    # No active pains exist → it's effectively an empty DB for matching purposes.
    assert result["action"] == "new"
    assert result["pain_point_id"] is None


# ---------- embed_fn invocation ----------

def test_embed_fn_called_with_the_pain_text(fresh_db):
    """The function must hand the raw pain text to embed_fn (no transformation)."""
    import dedup
    received = []
    def recording_fn(text):
        received.append(text)
        return vec_at_sim(0.5)
    dedup.classify_pain_match("the exact pain text", recording_fn, db_path=fresh_db)
    assert received == ["the exact pain text"]

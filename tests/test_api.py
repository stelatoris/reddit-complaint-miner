"""
Tests for the v2 API endpoints (Module 5):
  GET /api/pain-points         — list with sort/filter/pagination
  GET /api/pain-points/{id}    — detail with sightings joined to posts
  GET /api/scans               — recent scans
  GET /pain-points             — HTML page (smoke only — full UI is manual)

Tests use FastAPI's TestClient. A fixture monkeypatches `app.DB_PATH` to a
temp file per test so we never touch the production data/miner.db.
"""

from datetime import datetime, timezone

import pytest


# ---------- build_keyword_query ----------
#
# Reddit's search uses Lucene-style parsing: bare `wish there was OR ...`
# tokenizes into many one-word OR-terms (the multi-word intent is lost).
# build_keyword_query must quote any phrase containing whitespace so that
# `"wish there was"` is sent as a single phrase term.

def test_build_keyword_query_single_words_unquoted():
    from app import build_keyword_query
    assert build_keyword_query(["broken", "terrible", "sucks"]) == "broken OR terrible OR sucks"


def test_build_keyword_query_quotes_multiword_phrases():
    from app import build_keyword_query
    q = build_keyword_query(["broken", "wish there was", "sucks", "waste of time"])
    assert q == 'broken OR "wish there was" OR sucks OR "waste of time"'


def test_build_keyword_query_strips_whitespace_before_classifying():
    """A keyword like `  broken  ` is a single word once trimmed and stays unquoted."""
    from app import build_keyword_query
    assert build_keyword_query(["  broken  ", "  fed up  "]) == 'broken OR "fed up"'


def test_build_keyword_query_does_not_double_quote_already_quoted_terms():
    """If a user pre-quotes a phrase, we don't wrap it again."""
    from app import build_keyword_query
    q = build_keyword_query(['"already quoted"', "plain"])
    assert q == '"already quoted" OR plain'


def test_build_keyword_query_skips_empty_entries():
    from app import build_keyword_query
    assert build_keyword_query(["broken", "", "  ", "sucks"]) == "broken OR sucks"


def test_build_keyword_query_empty_list_returns_empty_string():
    from app import build_keyword_query
    assert build_keyword_query([]) == ""


@pytest.fixture
def api_client(tmp_path, monkeypatch):
    """TestClient backed by a fresh per-test SQLite DB.

    Returns (client, db_path) so individual tests can seed the DB.
    """
    test_db = str(tmp_path / "api_test.db")
    import db
    db.init_db(test_db)

    # Import lazily so app.py's startup init_db doesn't run before we monkeypatch.
    # In practice the import-time init_db at app.py:60 will use the production
    # path on first import; that's OK — it's idempotent and tests don't read it
    # because endpoints use app.DB_PATH (which we override).
    import app as app_mod
    monkeypatch.setattr(app_mod, "DB_PATH", test_db)

    from fastapi.testclient import TestClient
    return TestClient(app_mod.app), test_db


def _seed_pain(db_module, db_path, *, canonical, category="other", first_seen=None,
               vec_dim=384, status="active"):
    """Helper: insert a pain_point. Returns its id."""
    from embeddings import embedding_to_bytes
    if first_seen is None:
        first_seen = datetime.now(timezone.utc).isoformat()
    blob = embedding_to_bytes([0.1] * vec_dim)
    pid = db_module.create_pain_point(
        canonical_text=canonical, category=category,
        embedding=blob, first_seen=first_seen, db_path=db_path,
    )
    if status != "active":
        with db_module.get_db(db_path) as conn:
            conn.execute("UPDATE pain_points SET status=? WHERE id=?", (status, pid))
            conn.commit()
    return pid


def _seed_post(db_module, db_path, *, post_id, subreddit="software", score=10):
    db_module.upsert_post({
        "id": post_id, "subreddit": subreddit,
        "title": f"Title for {post_id}", "body": "body",
        "score": score, "num_comments": 3,
        "url": f"https://reddit.com/r/{subreddit}/comments/{post_id}/x/",
        "created_utc": "2026-05-04T10:00:00+00:00",
        "author": "u", "vader_compound": -0.5,
    }, db_path=db_path)


def _seed_sighting(db_module, db_path, *, pain_id, post_id, severity=3,
                    extracted_at=None, category="reliability"):
    if extracted_at is None:
        extracted_at = datetime.now(timezone.utc).isoformat()
    db_module.add_sighting(pain_id, post_id, {
        "quote": "q", "pain_text": "x", "severity": severity, "category": category,
        "affected_software": "X", "product_idea": "Y",
        "workaround": None, "existing_solutions": None, "wtp_signal": None,
    }, extracted_at=extracted_at, db_path=db_path)


# ---------- GET /api/pain-points ----------

def test_pain_points_list_empty(api_client):
    client, _ = api_client
    r = client.get("/api/pain-points")
    assert r.status_code == 200
    assert r.json() == []


def test_pain_points_list_returns_aggregates(api_client):
    """Each item has the computed-on-read fields (sighting_count, severity, last_seen)."""
    import db
    client, db_path = api_client

    pid = _seed_pain(db, db_path, canonical="OneDrive crashes")
    _seed_post(db, db_path, post_id="abc")
    _seed_post(db, db_path, post_id="def")
    _seed_sighting(db, db_path, pain_id=pid, post_id="abc", severity=3,
                    extracted_at="2026-05-01T10:00:00+00:00")
    _seed_sighting(db, db_path, pain_id=pid, post_id="def", severity=5,
                    extracted_at="2026-05-04T10:00:00+00:00")

    r = client.get("/api/pain-points")
    assert r.status_code == 200
    items = r.json()
    assert len(items) == 1
    pp = items[0]
    assert pp["id"] == pid
    assert pp["canonical_text"] == "OneDrive crashes"
    assert pp["sighting_count"] == 2
    assert abs(pp["severity"] - 4.0) < 0.01  # avg of 3 and 5
    assert pp["last_seen"] == "2026-05-04T10:00:00+00:00"


def test_pain_points_list_default_sort_is_sighting_count_desc(api_client):
    import db
    client, db_path = api_client
    # Seed 3 pains with different sighting counts: A=1, B=3, C=2
    a = _seed_pain(db, db_path, canonical="A pain")
    b = _seed_pain(db, db_path, canonical="B pain")
    c = _seed_pain(db, db_path, canonical="C pain")
    for i, pid in enumerate([a]): _seed_post(db, db_path, post_id=f"a{i}"); _seed_sighting(db, db_path, pain_id=pid, post_id=f"a{i}")
    for i in range(3):
        _seed_post(db, db_path, post_id=f"b{i}")
        _seed_sighting(db, db_path, pain_id=b, post_id=f"b{i}")
    for i in range(2):
        _seed_post(db, db_path, post_id=f"c{i}")
        _seed_sighting(db, db_path, pain_id=c, post_id=f"c{i}")

    r = client.get("/api/pain-points")
    items = r.json()
    counts = [it["sighting_count"] for it in items]
    assert counts == sorted(counts, reverse=True)
    assert items[0]["id"] == b  # 3 sightings


def test_pain_points_list_sort_by_severity(api_client):
    import db
    client, db_path = api_client
    a = _seed_pain(db, db_path, canonical="low sev")
    b = _seed_pain(db, db_path, canonical="high sev")
    _seed_post(db, db_path, post_id="pa"); _seed_post(db, db_path, post_id="pb")
    _seed_sighting(db, db_path, pain_id=a, post_id="pa", severity=2)
    _seed_sighting(db, db_path, pain_id=b, post_id="pb", severity=5)

    r = client.get("/api/pain-points?sort_by=severity&order=desc")
    items = r.json()
    assert items[0]["id"] == b
    assert items[1]["id"] == a


def test_pain_points_list_filter_by_category(api_client):
    import db
    client, db_path = api_client
    rel = _seed_pain(db, db_path, canonical="reliability one", category="reliability")
    ux = _seed_pain(db, db_path, canonical="ux one", category="UX")
    _seed_post(db, db_path, post_id="r1"); _seed_post(db, db_path, post_id="u1")
    _seed_sighting(db, db_path, pain_id=rel, post_id="r1", category="reliability")
    _seed_sighting(db, db_path, pain_id=ux, post_id="u1", category="UX")

    r = client.get("/api/pain-points?category=UX")
    items = r.json()
    assert len(items) == 1
    assert items[0]["id"] == ux


def test_pain_points_list_filter_by_min_severity(api_client):
    import db
    client, db_path = api_client
    a = _seed_pain(db, db_path, canonical="low")
    b = _seed_pain(db, db_path, canonical="high")
    _seed_post(db, db_path, post_id="p1"); _seed_post(db, db_path, post_id="p2")
    _seed_sighting(db, db_path, pain_id=a, post_id="p1", severity=2)
    _seed_sighting(db, db_path, pain_id=b, post_id="p2", severity=4)

    r = client.get("/api/pain-points?min_severity=3")
    items = r.json()
    assert len(items) == 1
    assert items[0]["id"] == b


def test_pain_points_list_pagination(api_client):
    import db
    client, db_path = api_client
    ids = [_seed_pain(db, db_path, canonical=f"pain {i}") for i in range(5)]
    for i, pid in enumerate(ids):
        _seed_post(db, db_path, post_id=f"p{i}")
        _seed_sighting(db, db_path, pain_id=pid, post_id=f"p{i}")

    r1 = client.get("/api/pain-points?limit=2&offset=0").json()
    r2 = client.get("/api/pain-points?limit=2&offset=2").json()
    assert len(r1) == 2 and len(r2) == 2
    assert {x["id"] for x in r1}.isdisjoint({x["id"] for x in r2})


def test_pain_points_list_invalid_sort_by_returns_400(api_client):
    client, _ = api_client
    r = client.get("/api/pain-points?sort_by=banana")
    assert r.status_code == 400


# ---------- GET /api/pain-points/{id} ----------

def test_pain_point_detail_unknown_id_returns_404(api_client):
    client, _ = api_client
    r = client.get("/api/pain-points/9999")
    assert r.status_code == 404


def test_pain_point_detail_returns_sightings_with_post_info(api_client):
    import db
    client, db_path = api_client
    pid = _seed_pain(db, db_path, canonical="X breaks", category="reliability")
    _seed_post(db, db_path, post_id="abc", subreddit="software", score=42)
    _seed_post(db, db_path, post_id="def", subreddit="apps", score=7)
    _seed_sighting(db, db_path, pain_id=pid, post_id="abc", severity=4,
                    extracted_at="2026-05-01T10:00:00+00:00")
    _seed_sighting(db, db_path, pain_id=pid, post_id="def", severity=3,
                    extracted_at="2026-05-04T10:00:00+00:00")

    r = client.get(f"/api/pain-points/{pid}")
    assert r.status_code == 200
    detail = r.json()
    assert detail["id"] == pid
    assert detail["canonical_text"] == "X breaks"
    assert detail["sighting_count"] == 2
    assert len(detail["sightings"]) == 2
    # Each sighting should carry post info from the join
    s0 = detail["sightings"][0]
    assert "post_title" in s0 and "subreddit" in s0 and "url" in s0


# ---------- GET /api/scans ----------

def test_scans_list_empty(api_client):
    client, _ = api_client
    r = client.get("/api/scans")
    assert r.status_code == 200
    assert r.json() == []


def test_scans_list_returns_recent_first(api_client):
    import db
    client, db_path = api_client
    earlier = "2026-05-01T00:00:00+00:00"
    later = "2026-05-04T00:00:00+00:00"
    s1 = db.create_scan({
        "started_at": earlier, "subreddits": ["a"], "keywords": ["k"],
        "posts_per_sub": 10, "time_filter": "week",
        "vader_threshold": 0.0, "filter_mode": "none",
    }, db_path=db_path)
    s2 = db.create_scan({
        "started_at": later, "subreddits": ["b"], "keywords": ["k"],
        "posts_per_sub": 10, "time_filter": "week",
        "vader_threshold": 0.0, "filter_mode": "none",
    }, db_path=db_path)

    r = client.get("/api/scans")
    items = r.json()
    assert len(items) == 2
    assert items[0]["id"] == s2  # newest first
    assert items[1]["id"] == s1


def test_scans_list_respects_limit(api_client):
    import db
    client, db_path = api_client
    for i in range(5):
        db.create_scan({
            "started_at": f"2026-05-0{i+1}T00:00:00+00:00",
            "subreddits": ["a"], "keywords": ["k"],
            "posts_per_sub": 10, "time_filter": "week",
            "vader_threshold": 0.0, "filter_mode": "none",
        }, db_path=db_path)
    r = client.get("/api/scans?limit=2")
    assert len(r.json()) == 2


# ---------- GET /pain-points (HTML) ----------

def test_pain_points_html_page_returns_200(api_client):
    """Smoke test: page renders. Full UI behavior is manual."""
    client, _ = api_client
    r = client.get("/pain-points")
    assert r.status_code == 200
    assert "Pain Points" in r.text or "pain-points" in r.text


# ---------- Diagnostics / funnel ----------

def test_get_scan_endpoint_returns_funnel(api_client):
    """GET /api/scans/{id} returns the row with all funnel fields."""
    import db
    client, db_path = api_client
    sid = db.create_scan({
        "started_at": "2026-05-10T10:00:00+00:00",
        "subreddits": ["iot"], "keywords": ["broken"],
        "posts_per_sub": 50, "time_filter": "week",
        "vader_threshold": -0.3, "filter_mode": "neg",
    }, db_path=db_path)
    db.update_scan(sid, {
        "posts_fetched": 100,
        "posts_skipped_already_mined": 10,
        "posts_after_vader": 60,
        "llm_posts_in": 60,
        "llm_posts_with_pain": 35,
        "pain_points_found": 50,
        "new_pain_points": 30,
        "matched_sightings": 15,
        "review_sightings": 5,
        "status": "completed",
    }, db_path=db_path)
    r = client.get(f"/api/scans/{sid}")
    assert r.status_code == 200
    body = r.json()
    assert body["id"] == sid
    assert body["posts_fetched"] == 100
    assert body["posts_skipped_already_mined"] == 10
    assert body["llm_posts_in"] == 60
    assert body["llm_posts_with_pain"] == 35
    assert body["new_pain_points"] == 30
    assert body["review_sightings"] == 5
    assert body["subreddits"] == ["iot"]


def test_get_scan_endpoint_404_on_missing(api_client):
    client, _ = api_client
    r = client.get("/api/scans/99999")
    assert r.status_code == 404


def test_diagnostics_html_renders(api_client):
    client, _ = api_client
    r = client.get("/diagnostics")
    assert r.status_code == 200
    # Page identifies itself either via title text or template id.
    assert "Diagnostics" in r.text or "diagnostics" in r.text


def test_get_scan_stage_returns_posts_at_that_stage(api_client):
    """GET /api/scans/{id}/stage/{stage} returns posts the modal should show."""
    import db
    client, db_path = api_client
    sid = db.create_scan({
        "started_at": "2026-05-10T10:00:00+00:00",
        "subreddits": ["iot"], "keywords": ["k"],
        "posts_per_sub": 10, "time_filter": "week",
        "vader_threshold": -0.3, "filter_mode": "compound",
    }, db_path=db_path)
    db.upsert_post({"id": "post_a", "subreddit": "iot", "title": "fetched A", "body": "x",
                     "score": 5, "num_comments": 1,
                     "url": "https://reddit.com/r/iot/comments/post_a/x/",
                     "created_utc": None, "author": "u", "vader_compound": -0.4,
                    }, db_path=db_path)
    db.record_scan_posts(sid, ["post_a"], "fetched", db_path=db_path)

    r = client.get(f"/api/scans/{sid}/stage/fetched")
    assert r.status_code == 200
    body = r.json()
    assert len(body) == 1
    assert body[0]["post_id"] == "post_a"
    assert body[0]["title"] == "fetched A"

    # Empty stage → empty list, not 404.
    r = client.get(f"/api/scans/{sid}/stage/llm_zero")
    assert r.status_code == 200
    assert r.json() == []


def test_get_scan_stage_rejects_unknown_stage(api_client):
    client, _ = api_client
    r = client.get("/api/scans/1/stage/nonsense")
    assert r.status_code == 400


def test_get_scan_pains_returns_sightings_filtered_by_action(api_client):
    """GET /api/scans/{id}/pains and /api/scans/{id}/pains/{action} both work."""
    import db
    client, db_path = api_client
    sid = db.create_scan({
        "started_at": "2026-05-10T10:00:00+00:00",
        "subreddits": ["iot"], "keywords": ["k"],
        "posts_per_sub": 10, "time_filter": "week",
        "vader_threshold": -0.3, "filter_mode": "compound",
    }, db_path=db_path)
    db.upsert_post({"id": "p1", "subreddit": "iot", "title": "t1", "body": "",
                     "score": 1, "num_comments": 0,
                     "url": "https://reddit.com/r/iot/comments/p1/x/",
                     "created_utc": None, "author": None, "vader_compound": None,
                    }, db_path=db_path)
    from embeddings import embedding_to_bytes
    blob = embedding_to_bytes([0.1] * 384)
    pp = db.create_pain_point("a pain", "other", blob, "2026-05-10T10:00:00+00:00", db_path=db_path)
    db.add_sighting(pp, "p1", {
        "quote": None, "pain_text": "x", "severity": 3, "category": "other",
        "affected_software": None, "product_idea": None,
        "workaround": None, "existing_solutions": None, "wtp_signal": None,
    }, extracted_at="2026-05-10T10:00:01+00:00",
       scan_id=sid, dedup_action="new", db_path=db_path)

    r = client.get(f"/api/scans/{sid}/pains")
    assert r.status_code == 200
    assert len(r.json()) == 1
    r = client.get(f"/api/scans/{sid}/pains/new")
    assert r.status_code == 200
    assert len(r.json()) == 1
    r = client.get(f"/api/scans/{sid}/pains/matched")
    assert r.json() == []


def test_get_scan_pains_rejects_unknown_action(api_client):
    client, _ = api_client
    r = client.get("/api/scans/1/pains/nonsense")
    assert r.status_code == 400


# ---------- Saved subreddits API ----------

def test_saved_subreddits_empty(api_client):
    client, _ = api_client
    r = client.get("/api/saved-subreddits")
    assert r.status_code == 200
    assert r.json() == []


def test_saved_subreddits_post_then_list(api_client):
    client, _ = api_client
    r = client.post("/api/saved-subreddits", json={"name": "software"})
    assert r.status_code == 200
    body = r.json()
    assert body.get("name") == "software"

    r = client.get("/api/saved-subreddits")
    items = r.json()
    assert [i["name"] for i in items] == ["software"]
    assert items[0]["added_at"]


def test_saved_subreddits_post_normalizes(api_client):
    client, _ = api_client
    client.post("/api/saved-subreddits", json={"name": "  R/Startups  "})
    items = client.get("/api/saved-subreddits").json()
    assert [i["name"] for i in items] == ["startups"]


def test_saved_subreddits_post_accepts_batch(api_client):
    """Batch POST so the UI can save the entire field in one call."""
    client, _ = api_client
    r = client.post("/api/saved-subreddits", json={"names": ["software", "r/SaaS", "startups"]})
    assert r.status_code == 200
    items = client.get("/api/saved-subreddits").json()
    assert [i["name"] for i in items] == ["saas", "software", "startups"]


def test_saved_subreddits_post_rejects_empty(api_client):
    client, _ = api_client
    r = client.post("/api/saved-subreddits", json={"name": ""})
    assert r.status_code == 400
    r = client.post("/api/saved-subreddits", json={})
    assert r.status_code == 400


def test_saved_subreddits_delete(api_client):
    client, _ = api_client
    client.post("/api/saved-subreddits", json={"name": "software"})
    client.post("/api/saved-subreddits", json={"name": "startups"})
    r = client.delete("/api/saved-subreddits/software")
    assert r.status_code == 200
    items = client.get("/api/saved-subreddits").json()
    assert [i["name"] for i in items] == ["startups"]


def test_saved_subreddits_delete_normalizes_and_no_op(api_client):
    """Delete normalises the URL slug too, and missing names are a no-op (200)."""
    client, _ = api_client
    client.post("/api/saved-subreddits", json={"name": "software"})
    r = client.delete("/api/saved-subreddits/R%2FSoftware")  # url-encoded "R/Software"
    assert r.status_code == 200
    assert client.get("/api/saved-subreddits").json() == []
    # No-op on missing.
    r = client.delete("/api/saved-subreddits/never-existed")
    assert r.status_code == 200


# ---------- Last-used subreddits API ----------

def test_last_subreddits_empty_when_no_scans(api_client):
    client, _ = api_client
    r = client.get("/api/last-subreddits")
    assert r.status_code == 200
    assert r.json() == {"subreddits": []}


def test_last_subreddits_returns_most_recent_scan(api_client):
    import db
    client, db_path = api_client
    db.create_scan({
        "started_at": "2026-05-09T10:00:00+00:00",
        "subreddits": ["software"], "keywords": ["k"],
        "posts_per_sub": 10, "time_filter": "week",
        "vader_threshold": 0.0, "filter_mode": "none",
    }, db_path=db_path)
    db.create_scan({
        "started_at": "2026-05-10T10:00:00+00:00",
        "subreddits": ["startups", "SaaS"], "keywords": ["k"],
        "posts_per_sub": 10, "time_filter": "week",
        "vader_threshold": 0.0, "filter_mode": "none",
    }, db_path=db_path)
    r = client.get("/api/last-subreddits")
    assert r.json() == {"subreddits": ["startups", "SaaS"]}

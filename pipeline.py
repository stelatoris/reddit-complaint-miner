"""
Persistence + dedup orchestration for the v2 pipeline.

Pulled out of app.py so:
- The post-skip filter and the dedup write loop are unit-testable in isolation
  (no FastAPI, no Anthropic client) using a fake embed_fn.
- The dedup-event-on-IntegrityError fix lives in a function with a contract.

Two public functions:
- filter_already_extracted(posts, db_path) → (fresh, skipped)
- persist_and_dedup(results, emit, db_path, embed_fn) → counts dict

The caller (app.py / run_pipeline) handles event order: emit a "post_skipped"
event for each item in `skipped`, then run the rest of the pipeline only on
`fresh`.
"""

import sqlite3
from datetime import datetime, timezone
from typing import Callable

import db
from dedup import classify_pain_match
from embeddings import embed_text as _default_embed_fn
from embeddings import embedding_to_bytes


def filter_already_extracted(
    posts: list[dict],
    db_path: str = db.DEFAULT_DB_PATH,
) -> tuple[list[dict], list[dict]]:
    """Split `posts` into (fresh, skipped) by checking which post IDs already
    have at least one sighting in the DB.

    A post is "skipped" iff it has any sighting linked to it — meaning we've
    already extracted pain from it in a prior scan. Posts merely upserted but
    not yet extracted from are still considered fresh.
    """
    seen = db.get_processed_post_ids(db_path=db_path)
    fresh: list[dict] = []
    skipped: list[dict] = []
    for p in posts:
        if p.get("id") in seen:
            skipped.append(p)
        else:
            fresh.append(p)
    return fresh, skipped


def _emit_log(emit: Callable, msg: str, level: str = "info") -> None:
    """Stdout + UI stream. Inlined here (mirror of app.py:_log) to avoid
    importing app.py and triggering its side effects."""
    print(msg)
    emit({"type": "log", "level": level, "msg": msg})


def persist_and_dedup(
    results: list[dict],
    emit: Callable,
    db_path: str = db.DEFAULT_DB_PATH,
    embed_fn: Callable[[str], list[float]] | None = None,
    scan_id: int | None = None,
) -> dict:
    """Walk extracted results, dedup each pain against existing pain_points,
    write posts/pain_points/sightings to the DB.

    Returns a counts dict {"new", "matched", "review"} reflecting *successful*
    DB writes (not just classifications). A pain that classifies as matched
    but whose sighting hits the UNIQUE(pain_point, post) constraint emits a
    dedup event but does NOT increment the count.

    `embed_fn` defaults to `embeddings.embed_text` in production; tests inject
    fakes for fast/precise behavior.

    Errors are logged via emit() and do not abort the scan — DB writes are
    best-effort so a transient failure can't kill the markdown output.
    """
    if embed_fn is None:
        embed_fn = _default_embed_fn

    emit({
        "type": "stage",
        "stage": "dedup",
        "msg": (f"Persisting {len(results)} posts and deduping "
                f"{sum(len(r.get('pain_points', [])) for r in results)} pains"),
    })
    counts = {"new": 0, "matched": 0, "review": 0}

    for post in results:
        try:
            db.upsert_post(post, db_path=db_path)
        except Exception as e:
            _emit_log(emit, f"[dedup] upsert_post failed for {post.get('id','?')}: {e}", "error")
            continue

        for pain in post.get("pain_points", []):
            try:
                decision = classify_pain_match(pain["pain"], embed_fn, db_path=db_path)
                now_iso = datetime.now(timezone.utc).isoformat()

                if decision["action"] == "new":
                    pid = db.create_pain_point(
                        canonical_text=pain["pain"],
                        category=pain["category"],
                        embedding=embedding_to_bytes(decision["embedding"]),
                        first_seen=now_iso,
                        db_path=db_path,
                    )
                else:
                    pid = decision["pain_point_id"]

                # Emit the structured dedup event BEFORE the write attempt so
                # the user sees the classification even if the write fails on
                # the UNIQUE(pain_point, post) constraint (same post, second
                # pain that collapsed to the same pain_point).
                emit({
                    "type": "dedup",
                    "action": decision["action"],
                    "pain_point_id": pid,
                    "similarity": decision["similarity"],
                    "pain": pain["pain"],
                    "post_id": post["id"],
                })

                sighting = {
                    "quote": pain.get("quote"),
                    "pain_text": pain["pain"],
                    "severity": pain["severity"],
                    "category": pain["category"],
                    "affected_software": pain.get("affected_software"),
                    "product_idea": pain.get("product_idea"),
                    "workaround": pain.get("workaround"),
                    "existing_solutions": pain.get("existing_solutions"),
                    "wtp_signal": pain.get("wtp_signal"),
                }
                try:
                    db.add_sighting(pid, post["id"], sighting,
                                     extracted_at=now_iso,
                                     scan_id=scan_id,
                                     dedup_action=decision["action"],
                                     db_path=db_path)
                    counts[decision["action"]] += 1
                except sqlite3.IntegrityError:
                    _emit_log(
                        emit,
                        f"[dedup] dup sighting skipped: pain_point {pid} "
                        f"already sighted for post {post['id']}",
                        "info",
                    )
            except Exception as e:
                _emit_log(
                    emit,
                    f"[dedup] failed for pain '{pain.get('pain','?')[:60]}': {e}",
                    "error",
                )

    emit({
        "type": "stage_done",
        "stage": "dedup",
        "count": counts["new"] + counts["matched"] + counts["review"],
        "new": counts["new"],
        "matched": counts["matched"],
        "review": counts["review"],
    })
    return counts

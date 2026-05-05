"""
Pain-point dedup decision logic.

The pipeline extracts pain points from new posts. Many will rephrase complaints
we've already captured. This module decides — given a freshly-extracted pain
text and the current DB of pain_points — whether the pain is:

- a NEW unique pain (no close existing match)
- a MATCH against an existing pain_point (auto-merge as another sighting)
- a REVIEW case (similarity sits in the gray zone between thresholds)

It is a PURE DECISION FUNCTION: it does not write anything to the DB. The
caller (app.py pipeline) handles `db.create_pain_point` (when action == "new")
and `db.add_sighting` (always).

Why this is its own module: keeps the threshold/similarity logic testable in
isolation with fake embeddings, and keeps app.py's pipeline glue thin.

See docs/decisions/local-embeddings-for-dedup.md for the architectural rationale.
"""

from typing import Callable

import db
from embeddings import (
    AUTO_MERGE_THRESHOLD,
    REVIEW_THRESHOLD,
    bytes_to_embedding,
    find_best_match,
)


def classify_pain_match(
    pain_text: str,
    embed_fn: Callable[[str], list[float]],
    db_path: str = db.DEFAULT_DB_PATH,
) -> dict:
    """Decide whether `pain_text` matches an existing pain_point.

    Args:
        pain_text: the extracted pain string (the "pain" field of the LLM output).
        embed_fn: callable that turns a string into a 384-dim embedding.
                  Pass `embeddings.embed_text` in production; tests inject fakes.
        db_path:  SQLite DB path. Defaults to the production DB.

    Returns dict:
        action:         "new" | "matched" | "review"
        pain_point_id:  existing pain_point id when matched/review; None when new.
        similarity:     cosine score against the best candidate (0.0 if DB empty).
        embedding:      the embedding embed_fn returned, so caller can persist it
                        when action == "new" without re-computing.

    The function does NOT mutate the database. Caller is responsible for:
      - When "new": db.create_pain_point(...) with the returned embedding.
      - Always: db.add_sighting(pid, post_id, sighting_data, ...).
    """
    new_embedding = embed_fn(pain_text)

    # Pull active pain_point embeddings only — archived pain_points stop
    # participating in dedup (caller can re-activate by flipping status).
    blobs = db.get_all_embeddings(db_path=db_path)
    existing = [(pid, bytes_to_embedding(blob)) for pid, blob in blobs]

    best_id, best_sim = find_best_match(new_embedding, existing)

    # Decision tiering. Both comparisons are >= (inclusive on the lower bound).
    if best_id is not None and best_sim >= AUTO_MERGE_THRESHOLD:
        action = "matched"
    elif best_id is not None and best_sim >= REVIEW_THRESHOLD:
        action = "review"
    else:
        action = "new"

    return {
        "action": action,
        "pain_point_id": best_id if action != "new" else None,
        "similarity": best_sim if best_id is not None else 0.0,
        "embedding": new_embedding,
    }

"""
Sentence-transformer wrapper for pain-point dedup.

Two responsibilities:
1. Convert pain-point text → 384-dim embedding via a small local model.
2. Compare embeddings (cosine similarity) so the pipeline can decide whether
   a freshly-extracted pain matches an existing pain_point in the DB.

Why local embeddings instead of LLM matching: see
docs/decisions/local-embeddings-for-dedup.md.

Threshold tuning is part of the calibration loop — the constants here are
starting points. After the first real run with dedup wired in, we'll see
how the matched/review/new mix looks and adjust.
"""

import struct
import sys

MODEL_NAME = "all-MiniLM-L6-v2"
EMBEDDING_DIM = 384

# Pair-similarity decision boundaries. ≥ AUTO_MERGE → same pain. ≥ REVIEW →
# soft match (record the sighting, flag confidence). Below REVIEW → new pain.
#
# Calibrated against r/software scan-2 data (2026-05-05): paraphrases of the
# same complaint with divergent vocabulary (e.g. "Claude Pro hits usage limits"
# vs "Claude Max plan hits rate limits") score 0.70-0.75 with this 22M-param
# model. The original 0.82/0.75 thresholds caused obvious duplicates to be
# created as new pain_points. See docs/decisions/dedup-thresholds-tuning.md.
AUTO_MERGE_THRESHOLD = 0.70
REVIEW_THRESHOLD = 0.55

_model = None


def get_model():
    """Lazy singleton load. First call downloads ~80MB on first machine use."""
    global _model
    if _model is None:
        # Local import keeps test collection cheap when the model isn't needed.
        from sentence_transformers import SentenceTransformer
        print(f"[embeddings] loading {MODEL_NAME} (first machine run downloads ~80MB)…",
              file=sys.stderr)
        _model = SentenceTransformer(MODEL_NAME)
    return _model


def embed_text(text: str) -> list[float]:
    """Return a 384-float embedding for `text`."""
    vec = get_model().encode(text, convert_to_numpy=True, show_progress_bar=False)
    return [float(x) for x in vec.tolist()]


def embed_batch(texts: list[str]) -> list[list[float]]:
    """Embed multiple texts in one call (more efficient than embed_text in a loop)."""
    if not texts:
        return []
    arr = get_model().encode(texts, convert_to_numpy=True, show_progress_bar=False)
    return [[float(x) for x in row.tolist()] for row in arr]


def cosine_similarity(a, b) -> float:
    """Cosine similarity between two equal-length numeric vectors. Returns 0.0
    when either vector is the zero vector (no NaN)."""
    # Use numpy if available — much faster than a Python loop for 384-dim.
    import numpy as np
    a_arr = np.asarray(a, dtype=np.float32)
    b_arr = np.asarray(b, dtype=np.float32)
    norm_a = float(np.linalg.norm(a_arr))
    norm_b = float(np.linalg.norm(b_arr))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return float(np.dot(a_arr, b_arr) / (norm_a * norm_b))


def find_best_match(new_embedding, existing) -> tuple[int | None, float]:
    """Compare `new_embedding` against every (id, vec) in `existing`.

    Returns (best_match_id, best_similarity) where best_similarity is the
    highest cosine score observed. Returns (None, 0.0) when `existing` is empty.

    Brute-force O(n) over `existing`. At <100k pain points this stays under a
    second; if that ceiling matters later, swap in FAISS/Annoy.
    """
    if not existing:
        return None, 0.0
    best_id: int | None = None
    best_score = -1.0
    for pid, vec in existing:
        score = cosine_similarity(new_embedding, vec)
        if score > best_score:
            best_score = score
            best_id = pid
    # Clamp negative best_score to 0 only for empty-existing semantics; here
    # we return whatever the best actual score was (can be negative if all
    # candidates are anti-correlated, which is rare for sentence embeddings).
    return best_id, best_score


def embedding_to_bytes(vec) -> bytes:
    """Pack a float vector to a compact byte blob for SQLite BLOB storage.

    Float32 → 4 bytes per element, so a 384-dim vector is 1536 bytes.
    """
    return struct.pack(f"{len(vec)}f", *vec)


def bytes_to_embedding(blob: bytes) -> list[float]:
    """Inverse of embedding_to_bytes. Length is inferred from blob size."""
    if isinstance(blob, memoryview):
        blob = bytes(blob)
    n = len(blob) // 4
    return list(struct.unpack(f"{n}f", blob))

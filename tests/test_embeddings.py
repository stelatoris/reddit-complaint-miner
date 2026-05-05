"""
Tests for embeddings.py — sentence-transformers wrapper for pain-point dedup.

Written before embeddings.py exists. Two flavors of tests here:
- Pure-math tests use synthetic 384-dim vectors and don't need the model.
- "Real model" tests use the session-scoped `embedding_model` fixture from
  conftest.py so the ~80MB load cost is paid once for the whole test run.

Public surface under test:
  MODEL_NAME, EMBEDDING_DIM, AUTO_MERGE_THRESHOLD, REVIEW_THRESHOLD
  get_model() -> SentenceTransformer (singleton)
  embed_text(text) -> list[float]
  embed_batch(texts) -> list[list[float]]
  cosine_similarity(a, b) -> float
  find_best_match(new_vec, existing) -> (int|None, float)
  embedding_to_bytes(vec) -> bytes
  bytes_to_embedding(blob) -> list[float]
"""

import math
import struct

import pytest


# ---------- Constants ----------

def test_constants_present():
    """The threshold + dimension constants live on the module so callers can import.

    Thresholds calibrated 2026-05-05 against r/software paraphrase data — see
    docs/decisions/dedup-thresholds-tuning.md.
    """
    import embeddings
    assert embeddings.EMBEDDING_DIM == 384
    assert embeddings.AUTO_MERGE_THRESHOLD == 0.70
    assert embeddings.REVIEW_THRESHOLD == 0.55
    # Review zone must sit below auto-merge — sanity check on the threshold ordering.
    assert embeddings.REVIEW_THRESHOLD < embeddings.AUTO_MERGE_THRESHOLD


# ---------- Embedding shape & determinism (real model) ----------

def test_embed_text_returns_384_floats(embedding_model):
    from embeddings import embed_text
    vec = embed_text("OneDrive crashes Explorer when I open Pictures")
    assert isinstance(vec, list)
    assert len(vec) == 384
    assert all(isinstance(x, float) for x in vec)


def test_embed_text_is_deterministic(embedding_model):
    """Same input → identical embedding (model in eval mode, no dropout)."""
    from embeddings import embed_text
    a = embed_text("hello world")
    b = embed_text("hello world")
    for x, y in zip(a, b):
        assert abs(x - y) < 1e-6


def test_embed_text_handles_empty_string(embedding_model):
    """sentence-transformers returns a valid vector for empty input — don't crash."""
    from embeddings import embed_text
    vec = embed_text("")
    assert len(vec) == 384


def test_embed_batch_returns_list_of_vectors(embedding_model):
    from embeddings import embed_batch
    out = embed_batch(["foo", "bar", "baz"])
    assert len(out) == 3
    for v in out:
        assert len(v) == 384


# ---------- Cosine similarity (pure math) ----------

def test_cosine_identical_vectors_is_one():
    from embeddings import cosine_similarity
    v = [1.0, 2.0, 3.0, 4.0] + [0.0] * 380
    assert abs(cosine_similarity(v, v) - 1.0) < 1e-6


def test_cosine_orthogonal_vectors_is_zero():
    from embeddings import cosine_similarity
    a = [1.0, 0.0] + [0.0] * 382
    b = [0.0, 1.0] + [0.0] * 382
    assert abs(cosine_similarity(a, b)) < 1e-6


def test_cosine_is_symmetric():
    from embeddings import cosine_similarity
    a = [1.0, 2.0, 3.0] + [0.0] * 381
    b = [4.0, 5.0, 6.0] + [0.0] * 381
    assert abs(cosine_similarity(a, b) - cosine_similarity(b, a)) < 1e-9


def test_cosine_in_range():
    """Similarity is always in [-1, 1] regardless of input magnitude."""
    from embeddings import cosine_similarity
    a = [10.0, -5.0, 3.0] + [0.0] * 381
    b = [0.5, 0.5, -1.0] + [0.0] * 381
    s = cosine_similarity(a, b)
    assert -1.0 - 1e-6 <= s <= 1.0 + 1e-6


def test_cosine_zero_vector_is_zero_not_nan():
    """Cosine of a zero vector with anything is 0, not NaN (no division by zero)."""
    from embeddings import cosine_similarity
    zero = [0.0] * 384
    other = [1.0] * 384
    s = cosine_similarity(zero, other)
    assert s == 0.0
    assert not math.isnan(s)


# ---------- Bytes round-trip (pure math) ----------

def test_embedding_to_bytes_size():
    from embeddings import embedding_to_bytes
    vec = [0.1] * 384
    blob = embedding_to_bytes(vec)
    assert len(blob) == 384 * 4  # float32 = 4 bytes


def test_bytes_round_trip():
    from embeddings import embedding_to_bytes, bytes_to_embedding
    vec = [float(i) / 384.0 for i in range(384)]
    restored = bytes_to_embedding(embedding_to_bytes(vec))
    assert len(restored) == 384
    for a, b in zip(vec, restored):
        assert abs(a - b) < 1e-6


def test_bytes_round_trip_preserves_negatives():
    """Embedding components are signed; round-trip must preserve sign."""
    from embeddings import embedding_to_bytes, bytes_to_embedding
    vec = [(-1.0) ** i * (i / 384.0) for i in range(384)]
    restored = bytes_to_embedding(embedding_to_bytes(vec))
    for a, b in zip(vec, restored):
        assert abs(a - b) < 1e-6


# ---------- find_best_match (pure math) ----------

def test_find_best_match_empty_existing():
    from embeddings import find_best_match
    new_vec = [1.0] * 384
    pid, score = find_best_match(new_vec, [])
    assert pid is None
    assert score == 0.0


def test_find_best_match_single_existing_returns_it():
    from embeddings import find_best_match
    v = [1.0, 0.0] + [0.0] * 382
    pid, score = find_best_match(v, [(42, v)])
    assert pid == 42
    assert abs(score - 1.0) < 1e-6


def test_find_best_match_picks_highest_similarity():
    from embeddings import find_best_match
    target = [1.0, 0.0] + [0.0] * 382
    near = [0.9, 0.1] + [0.0] * 382          # high similarity
    medium = [0.5, 0.5] + [0.0] * 382        # medium
    far = [0.0, 1.0] + [0.0] * 382           # orthogonal — zero
    existing = [(1, far), (2, near), (3, medium)]
    pid, score = find_best_match(target, existing)
    assert pid == 2  # `near` is the closest
    # And the score reflects it
    assert score > 0.9


# ---------- Semantic sanity (real model) ----------

def test_semantically_similar_strings_score_higher_than_unrelated(embedding_model):
    """The whole point of using embeddings is that they reflect meaning.

    OneDrive Explorer-crash phrasings should be more similar to each other
    than to an unrelated Linux question. If this test fails, the model load is
    broken or the model output isn't being normalized correctly.
    """
    from embeddings import embed_text, cosine_similarity
    a = embed_text("OneDrive crashes Explorer when I open Pictures")
    b = embed_text("OneDrive keeps crashing Explorer everytime I go into my Pictures folder")
    c = embed_text("How do I install Linux?")
    sim_related = cosine_similarity(a, b)
    sim_unrelated = cosine_similarity(a, c)
    assert sim_related > sim_unrelated, (
        f"related={sim_related:.3f} unrelated={sim_unrelated:.3f}"
    )
    # Stronger: the related pair should clear the auto-merge bar; the unrelated
    # pair should be well below it.
    from embeddings import AUTO_MERGE_THRESHOLD
    assert sim_related >= AUTO_MERGE_THRESHOLD, f"related sim {sim_related:.3f} below auto-merge"
    assert sim_unrelated < AUTO_MERGE_THRESHOLD, f"unrelated sim {sim_unrelated:.3f} above auto-merge"

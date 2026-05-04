"""Shared pytest fixtures for the reddit-complaint-miner test suite."""

import struct
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

# Make the project root importable so tests can `import db`, `import embeddings`, etc.
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


@pytest.fixture
def db_path(tmp_path):
    """Disposable SQLite file per test. tmp_path is auto-cleaned by pytest."""
    return str(tmp_path / "test_miner.db")


@pytest.fixture
def fresh_db(db_path):
    """Initialised, empty DB. Returns the path."""
    import db
    db.init_db(db_path)
    return db_path


@pytest.fixture
def now_iso():
    """Stable UTC ISO timestamp for tests that need one."""
    return datetime.now(timezone.utc).isoformat()


@pytest.fixture
def sample_post():
    """A representative Reddit post dict in the shape app.py produces."""
    return {
        "id": "abc123",
        "subreddit": "software",
        "title": "OneDrive crashes Explorer on Pictures folder",
        "body": "Every time I open Pictures, Explorer crashes. Tried reinstalling, no fix.",
        "score": 42,
        "num_comments": 7,
        "url": "https://reddit.com/r/software/comments/abc123/onedrive_crashes/",
        "created_utc": "2026-05-04T10:00:00+00:00",
        "author": "frustrated_user",
        "vader_compound": -0.6,
    }


@pytest.fixture
def sample_embedding():
    """A 384-float vector for embedding round-trip tests."""
    return [float(i) / 384.0 for i in range(384)]


@pytest.fixture
def embedding_to_bytes():
    """Helper: pack a float vector to bytes the same way db.py / embeddings.py will."""
    def _pack(vec: list[float]) -> bytes:
        return struct.pack(f"{len(vec)}f", *vec)
    return _pack


@pytest.fixture(scope="session")
def embedding_model():
    """Session-scoped sentence-transformers model.

    Loaded once per `pytest` invocation so we pay the ~80MB download (first run)
    or ~3s load (subsequent runs) only once. Tests that need the real model
    declare this fixture; pure-math tests don't need it.
    """
    from embeddings import get_model
    return get_model()

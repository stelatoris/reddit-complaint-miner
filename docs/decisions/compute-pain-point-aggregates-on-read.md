# Compute pain_point aggregates on read instead of caching them

**TL;DR:** `pain_points.severity` / `sighting_count` / `last_seen` are computed via SQL aggregates over `sightings` at query time, not cached on the row.
**Tags:** data, schema, sqlite, v2
**Date:** 2026-05-04
**Status:** active

---

## Context

SPEC-V2 originally specified `pain_points.severity` (rolling avg), `sighting_count`, and `last_seen` as cached columns updated on each `add_sighting()`. This is a denormalization for read performance — but every write needs to recompute and rewrite the cached fields, and any inconsistency between writes corrupts the values silently. At our scale (personal tool, expected <10k sightings ever), the read query is cheap enough that caching is a net negative: more code, more bugs, no benefit.

## Options Considered

### Option A — Cache (original spec)
- **Pros:** Reads are O(1) lookup. No JOIN.
- **Cons:** Every `add_sighting` must recompute and write the cached fields. Bug risk: a write that updates the sighting but fails to update the pain_point leaves the aggregate stale. Tests have to verify cache consistency.

### Option B — Compute on read (chosen)
- **Pros:** Single source of truth (the `sightings` table). No consistency surface. Fewer columns. Tests assert "the SQL is right" rather than "the cache stays in sync."
- **Cons:** Each list query JOINs `sightings`. At our volume (<10k sightings), this is sub-millisecond.

### Option C — Materialized view / trigger
- **Pros:** Best of both — auto-updated cache.
- **Cons:** SQLite triggers add complexity for a personal tool. Materialized views aren't a SQLite primitive.

## Decision

Option B. `pain_points` table keeps `id`, `canonical_text`, `category`, `embedding`, `first_seen`, `status`. Aggregates (`severity` as `AVG(sightings.severity)`, `sighting_count` as `COUNT(*)`, `last_seen` as `MAX(sightings.extracted_at)`) are computed in `get_pain_points()` and `get_pain_point_detail()` via subqueries or `JOIN ... GROUP BY`.

`first_seen` stays on the `pain_points` row because it's set once at creation and never changes — caching is correct there.

## Consequences

- `add_sighting()` is simpler — only inserts a sighting row, no follow-up update on the parent pain_point.
- Writes are atomic by default. No "partial update" failure mode.
- Sort-by-frequency / sort-by-severity uses `ORDER BY` over an aggregate subquery — slightly more SQL to write but tests verify it.
- Queries that need both pain_point fields and aggregates will use a single JOIN, returned as a flat dict.

## Triggers for Revisit

- If pain_points list view exceeds ~50ms p95 query time (would imply >100k sightings).
- If we add features that require sorting by these aggregates across hundreds of thousands of pain points.

## Related

- [Spec V2](../../SPEC-V2.md) — the spec this decision diverges from
- [Local embeddings for dedup](local-embeddings-for-dedup.md) — sister decision on the same data layer

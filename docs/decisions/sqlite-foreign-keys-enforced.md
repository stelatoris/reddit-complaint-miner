# Enable SQLite foreign-key enforcement on every connection

**TL;DR:** Every `get_db()` connection runs `PRAGMA foreign_keys = ON` so referential integrity is enforced — by default SQLite ignores `REFERENCES` clauses.
**Tags:** data, sqlite, integrity, gotcha
**Date:** 2026-05-04
**Status:** active

---

## Context

SQLite's default behavior is to *parse* but *not enforce* `FOREIGN KEY` constraints. The `REFERENCES` clauses in the schema look correct but are silently ignored unless `PRAGMA foreign_keys = ON` is issued on the connection. This is a per-connection setting — it does not persist in the DB file. Forgetting to set it lets `sightings.pain_point_id` point at non-existent pain points with no error, which is exactly the integration bug we want to surface during dedup work.

## Options Considered

### Option A — Default off (skip the PRAGMA)
- **Pros:** Slightly faster writes. One fewer thing to remember.
- **Cons:** Bugs in dedup wiring (e.g., creating a sighting before its pain_point exists, or after deleting a pain_point) go undetected. The schema becomes a lie.

### Option B — Enforce on every connection (chosen)
- **Pros:** `add_sighting(pain_point_id=999)` raises immediately if 999 doesn't exist. Integration bugs surface at the test boundary, not in production data corruption.
- **Cons:** Requires discipline — `get_db()` must always issue the PRAGMA.

## Decision

Option B. The `get_db()` helper in `db.py` always issues `PRAGMA foreign_keys = ON` before returning the connection. Every test fixture uses the same helper, so tests verify the constraint is active.

## Consequences

- Tests #23–24 (FK violation tests for `add_sighting`) become enforceable.
- A pre-condition check is added to the developer mental model: "you can't create a sighting without its pain_point already in the DB."
- Cascading deletes / updates would have to be declared explicitly if we ever need them — keep `ON DELETE NO ACTION` (default) for now since we don't delete.

## Triggers for Revisit

- If we add bulk-import paths that need to defer FK checks (use `PRAGMA defer_foreign_keys = ON` inside a transaction in that case rather than turning enforcement off globally).
- If multi-process access becomes a thing — `:memory:` databases each have their own pragma state.

## Related

- [SPEC-V2](../../SPEC-V2.md) — schema definition this enforces
- [Compute aggregates on read](compute-pain-point-aggregates-on-read.md) — sister decision on the same data layer

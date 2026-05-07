# TDD loop for v2 modules

**TL;DR:** Hasan wants every new v2 module built test-first; the project pattern is plan tests → write tests → RED → implement → GREEN → smoke-test → update MISSION → commit → regen INDEX.
**Tags:** workflow, tdd, pytest, project-process
**Date:** 2026-05-05
**Status:** active

---

## When to use

Every new module in v2 (the living-accumulator architecture). Established explicitly by the user on 2026-05-04 ("design by testing"). All Modules 1–5 followed this loop. Continue for Modules 6+.

## The loop

1. **Plan tests.** Before writing any module code, list the assumptions/contract you want to encode. Hand the list to Hasan, get sign-off (he'll often add or remove items). Two open questions worth flagging up-front:
   - "Should we cache or compute on read?" (default: compute on read — see [decisions/compute-pain-point-aggregates-on-read](../decisions/compute-pain-point-aggregates-on-read.md))
   - "Should foreign keys be enforced?" (default: yes — see [decisions/sqlite-foreign-keys-enforced](../decisions/sqlite-foreign-keys-enforced.md))

2. **Write `tests/test_<module>.py`.** Encode the agreed-upon list. Use `:memory:` SQLite or temp files via the `fresh_db` / `tmp_path` fixtures in `conftest.py`. For the embedding model, use the session-scoped `embedding_model` fixture so the ~80MB load happens once per pytest invocation.

3. **Run pytest, verify RED.** Module file doesn't exist yet, so all tests fail with `ModuleNotFoundError`. Confirm the tests are reachable (no syntax errors).
   ```
   ./venv/bin/pytest tests/test_<module>.py -v
   ```

4. **Implement `<module>.py`.** Smallest code that satisfies the contract. No speculative features.

5. **Run pytest, verify GREEN.** Iterate until all green. If a test feels wrong after seeing the implementation, that's signal — discuss with Hasan before changing the test.

6. **Smoke-test integration if applicable.** If the module touches `app.py` or affects the live pipeline, restart the server (`pkill -f "venv/bin/python app.py"; ./venv/bin/python app.py`) and verify HTTP 200 + a real scan run if relevant.

7. **Update `docs/MISSION.md`.** Bump `## Last Session Ended` ("completed" / "next"). Add a `## Change Log` entry for the module with test count and any decisions captured.

8. **Commit.** Use HEREDOC-style commit messages (see git history for examples). Always include the Co-Authored-By line.

9. **Regen INDEX if you wrote any `docs/{decisions,quirks,gotchas,recipes,research}/` entries.**
   ```
   python3 ~/Documents/claude-workspace/scripts/regen-project-index.py .
   ```

## Test infrastructure conventions

- **Pure-math tests** (cosine, struct.pack/unpack, sort/filter logic): use synthetic vectors (`vec_at_sim` helper in test_dedup.py / test_pipeline.py). Fast, precise.
- **Real-model tests:** Declare the `embedding_model` session fixture as a parameter — first test pays the load cost, the rest are fast.
- **API tests:** Use `fastapi.testclient.TestClient` with a fixture that monkeypatches `app.DB_PATH` to a per-test temp file. Production `data/miner.db` is never touched by tests.
- **Default db_path argument** on every db.py / pipeline.py / dedup.py function so tests can pass `db_path=fresh_db`.

## Things to skip in the test list

- Don't test third-party libraries (httpx behavior, Anthropic SDK, sentence-transformers internals).
- Don't test FastAPI's plumbing (routing, JSON serialization).
- Don't write integration tests that hit live Reddit or Anthropic — those are smoke-test territory.

## Anti-pattern: don't just refactor existing code into tests after the fact

When a bug surfaces in a real run (e.g., the emit-before-write bug from 2026-05-05), the discipline is still: write the failing test first, watch it fail against current code, then fix and watch it pass. This catches the case where a "fix" doesn't actually address the documented bug.

## Related

- [feedback memory: TDD design](../../../../.claude/projects/-Users-hasan-Documents-Apps-AI-Apps-reddit-complaint-miner/memory/feedback_tdd_design.md) — the user-feedback record that drives this

# CLAUDE.md — Reddit Complaint Miner

> Project-level operating protocol. This tells every Claude session how to orient, how to remember, and how to protect against context loss.

---

## Session Startup (REQUIRED, in this order)

1. **Read `docs/MISSION.md`** — the overall goal, current phase, active task, tangent stack, and where the last session left off. This is the thread.
2. **Scan `docs/INDEX.md`** — one-liner index of every knowledge entry in this project. Know what's been learned before proposing anything.
3. **Before proposing a solution to an error**, grep `docs/gotchas/` and `docs/quirks/` for keywords from the error message or symptom. Don't re-research what's already documented.
4. **Before making an architectural or technical choice**, check `docs/decisions/`. Don't re-litigate settled questions.
5. **For deep topical context**, consult the Research section of INDEX.md and open the relevant long-form doc in `docs/research/`.

---

## Writing Triggers — when to persist a learning

Write **immediately** to the relevant file — not at session end — when ANY of these fire:

1. **Verified success after testing.** A fix, workflow, or procedure actually worked when tested (not "I think it works" — actually ran and confirmed). → `docs/recipes/` for procedures, or close the related `docs/gotchas/` entry with its fix.
2. **Major decision made.** An architectural or technical choice with downstream consequences. → `docs/decisions/`.
3. **Non-obvious debugging resolution.** Error was hit, root cause found, fix applied. → `docs/gotchas/`.
4. **Library / API / tool quirk discovered.** Non-obvious external behavior. → `docs/quirks/`.
5. **User said "remember this"** or "this has happened before." → Promote existing entry (bump Seen count) or create new.
6. **Took >15 minutes to resolve.** If it bled that much time once, it'll bleed it again. → Relevant folder.

**Don't write:** typos, transient network glitches, things already documented, trivial syntax errors, one-off environment fluke.

**How to choose the folder:**
- Error → fix? **gotchas/**
- "We chose X over Y because..."? **decisions/**
- "This library behaves weirdly when..."? **quirks/**
- "Here's the reliable procedure for..."? **recipes/**
- "Here's the landscape / deep analysis of..."? **research/**

---

## Mission Maintenance

`docs/MISSION.md` is a living doc. Keep it accurate:

- **Active task changes** → update `## Active Task`.
- **Debug or side task begins** → push to `## Tangent Stack` with date and one-line description.
- **Tangent resolves** → pop from the stack. Ask the user: "We resolved the tangent. Return to the main task, or has priority shifted?"
- **Phase milestone reached** → update `## Current Phase`.
- **Scope changes meaningfully** → update `## Overall Goal` (and log the change in `## Change Log`).
- **End of session** → update `## Last Session Ended` with completed / next / blocked.

---

## Checkpoints — protect against context loss

Context compaction will drop conclusions that aren't on disk. To prevent loss:

1. **Periodic checkpoint.** After ~10 significant tool calls OR when context feels long OR before any complex multi-step operation, pause and run the check:
   - Any new learnings that meet the rubric? → Write them now.
   - Did MISSION.md drift from reality? → Update it.
2. **End-of-session checkpoint (MANDATORY).** Before signing off, ALWAYS run the check. This is the last line of defense against lost knowledge.

---

## Entry File Conventions

Every entry file in `docs/{gotchas,decisions,quirks,recipes,research}/` follows the same shape so the index generator can parse it and so grep is predictable.

- **Filename:** kebab-case, descriptive. `reddit-cloudflare-bot-detection.md`, not `bug1.md` or `fix.md`.
- **Line 1 must be the title as a level-1 heading:** `# Title of the entry`
- **Required metadata lines** (anywhere near the top):
  - `**TL;DR:** one-sentence summary` — this is what lands in INDEX.md
  - `**Tags:** comma, separated, keywords` — helps future grep
  - `**Seen:** 2026-05-04` or `**Date:** 2026-05-04` — when first encountered
  - `**Status:** active | resolved | deprecated | superseded`
- **Body structure** varies by category — see the `_TEMPLATE.md` file in each folder.

Cross-link related entries with markdown links: `[[gotchas/reddit-cloudflare-bot-detection]]` or `[Cloudflare bot detection](../gotchas/reddit-cloudflare-bot-detection.md)`.

---

## Index Regeneration

`docs/INDEX.md` is **auto-generated** — do not hand-edit. After creating, renaming, or significantly editing any entry file, regenerate:

```bash
python3 ~/Documents/claude-workspace/scripts/regen-project-index.py .
```

Run this from the project root. The script walks `docs/{category}/`, extracts titles and TL;DRs, and writes a fresh `docs/INDEX.md`.

---

## Cross-Project Graduation

If a gotcha or quirk also occurs in a second project, it has earned a PR into `~/Documents/claude-workspace/knowledge/{domain}/PATTERNS.md` as a reusable pattern. Cross-link the original project entries in the pattern's "Source" line, and note `**Graduated to:** knowledge/{domain}/PATTERNS.md#{pattern-name}` in the original entries.

---

## When Uncertain

- Grep before researching. Odds are it's already known.
- Write immediately when a trigger fires. Don't trust future-you to remember.
- Update MISSION.md when the thread shifts. Future sessions depend on it.
- Ask if unsure where an entry belongs, but err on the side of writing it somewhere rather than nowhere.

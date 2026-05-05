# Lowered dedup thresholds from 0.82/0.75 to 0.70/0.55 based on real-data calibration

**TL;DR:** The original 0.82/0.75 thresholds were calibrated on a single contrived sentence pair; real r/software paraphrases score 0.70-0.75, so the strict thresholds caused obvious duplicates to be re-created. Lowered to 0.70 / 0.55.
**Tags:** dedup, embeddings, calibration, v2
**Date:** 2026-05-05
**Status:** active

---

## Context

After Module 4 (dedup wiring) shipped, we ran two scans against r/software in succession to validate matched-event behavior. The second scan extracted three pains that were clearly paraphrases of pains created in the first scan, but all three were classified as `new` (creating duplicate pain_points instead of adding sightings). Direct cosine measurement on the pairs:

| pair | similarity |
|---|---|
| "Claude Max plan hits rate limits" vs "Claude Pro hits usage limits" | 0.701 |
| "AI-assisted coding creates new problem domains" vs "AI coding assistance creates new problem-solving overhead" | 0.726 |
| "LLM quality is inconsistent" vs "AI coding assistants often produce unreliable output" | 0.410 |

`all-MiniLM-L6-v2` (22M params) produces these numbers — they are the model's actual judgment, not a bug. The model loses paraphrases when surface lexicon diverges (synonyms, restated objects, etc.).

The original 0.82 threshold was calibrated against ONE contrived test pair (two phrasings of the same OneDrive-Explorer-crash complaint, written to be lexically similar). That pair scored ≥ 0.82, which felt safe. Real r/software paraphrases turn out to be substantially looser.

## Options Considered

### Option A — Keep 0.82 / 0.75, accept the misses
- **Pros:** Zero changes; no risk of false-positive merges.
- **Cons:** Demonstrably broken on real data — three obvious duplicates per overlap scan. The dedup feature isn't functionally working.

### Option B — Lower to 0.70 / 0.55 (chosen)
- **Pros:** Catches the 0.701 and 0.726 cases cleanly. The 0.55 review boundary is well above noise (unrelated pain pairs typically score 0.20-0.40). Easy to tune again if false positives appear.
- **Cons:** The 0.410 case (lexical-divergent paraphrase) still slips through. Some judgment-call cases (different aspect of same product) will land in the `review` zone, giving the user more to look at.

### Option C — Upgrade to a larger embedding model (e.g. all-mpnet-base-v2, 110M)
- **Pros:** Should catch the 0.410 case. Better paraphrase robustness across the board.
- **Cons:** ~5x slower per embedding, ~5x larger model file (~420MB). Adds dependency weight. Worth doing eventually but not blocking.

### Option D — Add LLM verification in the gray zone
- **Pros:** Highest accuracy. Use Haiku to judge "are these the same complaint?" for sims in 0.55-0.70.
- **Cons:** Round-trip per gray-zone case. More moving parts. Reasonable next step if Option B's review queue gets noisy.

## Decision

Option B. Lower `AUTO_MERGE_THRESHOLD = 0.70`, `REVIEW_THRESHOLD = 0.55`. Calibration data is empirical and reproducible (see scan-2 logs). The 0.410 case is a model limitation we accept for now — we'll either upgrade the model or add LLM verification (Option C or D) when the cost of missed paraphrases exceeds the cost of the upgrade.

## Consequences

- More pains will auto-merge in cross-scan overlap, which is the whole point of dedup.
- Some semantically-related but distinct pains (different aspects of the same product) will land in `review` instead of `new`. The Module 5 list view should expose a way to surface review items for inspection.
- If false-positive merges show up (two genuinely different complaints getting collapsed), we tighten back toward 0.75 or move to Option C.

## Triggers for Revisit

- Review queue grows faster than user can process it → bump AUTO_MERGE up to 0.75 to push more cases out of the gray zone (downside: more misses).
- Genuine duplicates still being missed at 0.70 → upgrade to all-mpnet-base-v2 (Option C).
- We start seeing wrong merges in production → lower nothing, escalate to LLM verification (Option D).

## Related

- [Local embeddings for dedup](local-embeddings-for-dedup.md) — the parent decision that brought us here
- Scan-2 logs in `output/scan-2026-05-05_*.log` — the calibration data

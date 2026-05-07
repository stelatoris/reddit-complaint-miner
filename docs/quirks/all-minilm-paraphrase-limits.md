# `all-MiniLM-L6-v2` loses paraphrases when surface lexicon diverges

**TL;DR:** The 22M-param all-MiniLM-L6-v2 model scores semantically-identical paraphrases as low as 0.41 cosine when the wording uses different vocabulary; it's not a code bug, it's the model's actual ceiling.
**Tags:** embeddings, sentence-transformers, dedup, calibration
**Date:** 2026-05-05
**Status:** active

---

## What we hit

Two consecutive r/software scans extracted these paraphrase pairs (same complaint, different words). Direct cosine measurement on `all-MiniLM-L6-v2`:

| pair | cosine |
|---|---|
| "Claude Pro hits usage limits frequently" / "Claude Max plan hits rate limits frequently" | 0.701 |
| "AI-assisted coding creates new problem domains" / "AI coding assistance creates new problem-solving overhead" | 0.726 |
| "LLM quality is inconsistent and often produces unreliable output" / "AI coding assistants often produce unreliable or incorrect output" | 0.410 |

The third pair is jarring — both sentences mean the same thing — but the model legitimately scores them at 0.41 because the noun phrases ("LLM" vs "AI coding assistants") and adjectives ("inconsistent/nonsensical" vs "unreliable/incorrect") share almost no surface tokens.

The model is a sentence-level bag-of-meanings approximator. When the meaning is encoded in different lexical choices, it splits the embedding into different regions of the 384-d space.

## How we worked around it

Lowered our dedup thresholds so 0.70-tier paraphrases match: `AUTO_MERGE_THRESHOLD = 0.70`, `REVIEW_THRESHOLD = 0.55`. See [decisions/dedup-thresholds-tuning](../decisions/dedup-thresholds-tuning.md). The 0.41 case still slips through — we accept that until upgrading.

## When this matters

- Anyone tuning a similarity threshold for dedup with this model should expect real paraphrases to land in 0.55-0.85, not 0.85+.
- A contrived test pair that happens to share lexicon (the OneDrive Explorer pair we used in `test_semantically_similar_strings_score_higher_than_unrelated`) will score 0.85+ and look like the model is fine. That's a false sense of security — pick test fixtures with diverging vocabulary if you're calibrating thresholds.

## Upgrade path if it bites harder

`all-mpnet-base-v2` (110M params, ~420MB on disk, ~5x slower per embedding) is the next step up — should catch most lexical-divergent paraphrases. Tradeoff: install size, latency, memory. We'll switch when the missed-merge cost exceeds the upgrade cost.

For pairs that would still slip even with mpnet, the next move is LLM verification in the gray zone — ask Haiku "are these the same complaint?" only when sim is in 0.55-0.70. One round-trip per gray-zone case, not the unbounded LLM-context-growth pattern we explicitly avoided in [decisions/local-embeddings-for-dedup](../decisions/local-embeddings-for-dedup.md).

## Related

- [Dedup thresholds tuning](../decisions/dedup-thresholds-tuning.md) — the calibration decision driven by this quirk
- [Local embeddings for dedup](../decisions/local-embeddings-for-dedup.md) — why we picked this model in the first place

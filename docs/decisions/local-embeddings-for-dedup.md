# Chose local sentence embeddings over LLM-based matching for pain point dedup

**TL;DR:** Sentence embeddings (all-MiniLM-L6-v2) give us cheap, fast semantic matching that doesn't require sending the growing pain point list to the LLM each scan.
**Tags:** architecture, dedup, embeddings, nlp
**Date:** 2026-05-04
**Status:** active

---

## Context

Each daily scan extracts pain points from Reddit posts. Many posts express the same underlying complaint in different words. We need to detect when a newly extracted pain point is a rephrasing of one we've already seen, so we can increment its frequency rather than creating a duplicate entry.

The pain point list grows over time. Any dedup approach that sends the full list to the LLM would have unbounded context growth and escalating costs.

## Options Considered

### Option A — LLM matching at extraction time
- **Pros:** High accuracy, LLM understands nuance, can handle edge cases
- **Cons:** Context grows with every scan (eventually hits token limits), cost scales linearly with pain point count, slower

### Option B — TF-IDF + cosine similarity
- **Pros:** No model needed, extremely fast, zero dependencies
- **Cons:** Keyword-based — misses semantic similarity ("calendar won't sync" vs "availability not updating"), high false negative rate for paraphrased complaints

### Option C — Local sentence embeddings (chosen)
- **Pros:** Semantic understanding (catches paraphrases), runs on CPU (~10ms/sentence), $0 cost, scales to 100K+ pain points, embeddings stored compactly in SQLite
- **Cons:** 80MB model download on first run, adds sentence-transformers + torch to dependencies, threshold tuning needed, won't catch very abstract similarities that require reasoning

## Decision

Local sentence embeddings with `all-MiniLM-L6-v2`. The model produces 384-dim vectors that capture semantic meaning well enough for complaint dedup. Cosine similarity between embeddings gives a 0-1 match score.

Three zones:
- **> 0.82** — auto-merge as same pain point (new sighting)
- **0.75–0.82** — flag for manual review (possible duplicate)
- **< 0.75** — new pain point

The LLM stays focused on what it's good at (extracting structured pain points from messy Reddit posts) and never sees the existing list. Matching is a separate, local, instant step.

## Consequences

- `sentence-transformers` added to dependencies (pulls in torch — significant install size but one-time)
- Each pain point stores a 384-float embedding BLOB (~1.5KB) in SQLite
- Threshold values (0.82 / 0.75) will need tuning based on observed quality — starting conservative
- For 10K+ pain points, may eventually need approximate nearest neighbor (FAISS/Annoy) — not needed at personal scale
- Data model splits into `pain_points` (unique complaints with embeddings) and `sightings` (individual post evidence)

## Triggers for Revisit

- If match quality is consistently poor (too many false merges or missed duplicates) despite threshold tuning
- If pain point count exceeds 100K and brute-force cosine becomes slow
- If a future LLM offers embedding + matching at negligible cost (e.g., built into extraction call)

## Related

- [Public JSON over PRAW decision](public-json-over-praw.md)
- [Reddit Cloudflare bot detection](../quirks/reddit-cloudflare-bot-detection.md)

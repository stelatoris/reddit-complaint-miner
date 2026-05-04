# Chose Reddit public JSON endpoints over PRAW API

**TL;DR:** Reddit killed self-service API keys in Nov 2025; public .json endpoints work without credentials and are sufficient for personal use at 10 req/min.
**Tags:** reddit, api, data-collection, architecture
**Date:** 2026-05-04
**Status:** active

---

## Context

The original build used PRAW (Python Reddit API Wrapper) which requires OAuth credentials from reddit.com/prefs/apps. During setup, discovered that Reddit introduced a "Responsible Builder Policy" in November 2025 — all new API apps now require manual pre-approval. Self-service key creation is dead.

## Options Considered

### Option A — Apply for Reddit API approval and wait
- **Pros:** Official, reliable, 100 req/min, full PRAW feature set
- **Cons:** Unknown approval timeline (days/weeks), may reject personal scraping use cases, bureaucratic dependency

### Option B — Use unofficial scraper (ScrapiReddit, Twikit-style)
- **Pros:** No credentials needed, bypasses API entirely
- **Cons:** ToS violation, breaks when Reddit changes HTML/anti-bot, maintenance burden

### Option C — Public .json endpoints (chosen)
- **Pros:** No credentials needed, legal (public data), stable (same endpoint Reddit's own frontend uses), simple implementation with httpx
- **Cons:** 10 req/min rate limit (vs 100 with OAuth), 1000 result cap per query, need browser UA to avoid Cloudflare blocks

## Decision

Public .json endpoints. The 10 req/min limit is plenty for a personal tool scanning <10 subreddits daily. No approval process, no credentials to manage, no ToS concerns.

## Consequences

- Rate-limited to ~10 req/min by IP (built-in 6.5s delay between requests)
- Must use browser User-Agent string (Cloudflare blocks bot patterns)
- Must create fresh httpx client per subreddit (Cloudflare flags connection reuse)
- No real-time streaming (PRAW's stream feature unavailable)
- If usage grows beyond personal, would need to apply for official API access or pay $12K/year commercial tier

## Triggers for Revisit

- If Reddit blocks public .json endpoints entirely
- If tool evolves into a product requiring commercial-grade access
- If Reddit reopens self-service API key creation

## Related

- [Reddit Cloudflare bot detection](../quirks/reddit-cloudflare-bot-detection.md)

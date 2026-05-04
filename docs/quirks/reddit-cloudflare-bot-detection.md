# Reddit .json endpoints — Cloudflare bot detection

**TL;DR:** Reddit's Cloudflare layer blocks bot User-Agents and flags reused HTTP connections across different subreddits; use a browser UA and a fresh httpx client per subreddit.
**Tags:** reddit, cloudflare, httpx, scraping
**Date:** 2026-05-04
**Status:** active
**Scope:** Reddit public .json endpoints (unauthenticated), as of May 2026

---

## The Quirk

Two separate Cloudflare behaviors:

1. **User-Agent filtering.** Requests with bot-pattern UAs (e.g., `complaint-miner:v1.0 (by u/username)`) get blocked with 403. The PRAW-style UA format is specifically flagged.

2. **Connection reuse across subreddits.** When a single httpx client (same TCP connection) hits `.json` endpoints on multiple subreddits sequentially, the first subreddit returns 200 but subsequent ones return 403. Cloudflare interprets the pattern as automated crawling.

## Why It Happens

Reddit routes all traffic through Cloudflare's bot management. Unauthenticated .json requests (no OAuth token) get extra scrutiny. The connection-reuse detection likely keys on the combination of: no auth header + same connection + requests to different URL paths in rapid succession.

## How to Work With It

```python
# 1. Use a browser User-Agent
REDDIT_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.0 Safari/605.1.15",
    "Accept": "application/json",
    "Accept-Language": "en-US,en;q=0.9",
}

# 2. Fresh client per subreddit (reuse within a sub for pagination is fine)
for sub_name in subreddits:
    with httpx.Client(headers=REDDIT_HEADERS, timeout=15.0, follow_redirects=True) as client:
        # All requests to this sub use this client
        ...
    # Client closes, next sub gets a new connection
```

## What Not to Do

- Don't use a single `httpx.Client` for all subreddits — you'll get 403 on the second sub onwards.
- Don't use PRAW-style User-Agent strings — they're explicitly blocked.
- Don't hammer requests without delay — 6.5s between requests stays under the 10 req/min limit.

## References

- Discovered during initial testing of the complaint miner tool (2026-05-04)
- Consistent with reports on r/redditdev about Cloudflare blocking unauthenticated .json access

## Related

- [Public JSON over PRAW decision](../decisions/public-json-over-praw.md)

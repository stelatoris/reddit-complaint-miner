# Reddit search — multi-word keywords are tokenized unless quoted

**TL;DR:** Reddit's `/r/{sub}/search.json` parses `wish there was OR waste of time` as `wish OR there OR was OR waste OR of OR time` — multi-word phrases lose their semantic intent and the result set drowns in stop-word matches. Wrap any phrase containing whitespace in double quotes.
**Tags:** reddit, search, query-builder, lucene
**Date:** 2026-05-10
**Status:** active
**Scope:** `https://www.reddit.com/r/{sub}/search.json` public JSON endpoint, observed Nov 2025–May 2026

---

## The Quirk

The OR-joined keyword query our pain-mining scan sends to Reddit looks intuitive:

```
?q=frustrated OR annoying OR wish there was OR waste of time OR ...
```

A reasonable reader assumes Reddit treats `wish there was` as one phrase term inside the OR-list. It doesn't. Reddit's search uses a Lucene-style parser where unquoted whitespace is a token separator that the OR-tree doesn't grouped-bracket around. The query above is parsed as:

```
frustrated OR annoying OR wish OR there OR was OR waste OR of OR time OR ...
```

Most of those become irrelevant common-word matches and the search ranker either filters them aggressively or returns a noisy/empty result. We hit this on r/iot — the same 19-keyword query returned **3 posts unquoted vs. 13 posts quoted**.

## Why It Happens

Reddit search is built on Lucene/Solr (or close enough behaviorally). In Lucene the `OR` operator binds tighter than the implicit AND between adjacent terms, but only over single tokens — `a OR b c` is `(a OR b) AND c`, not `a OR (b c)`. Our intent of "either of these phrases" requires phrase-quoting each multi-word term.

## How to Work With It

Quote any keyword that contains whitespace before joining with ` OR `:

```python
def build_keyword_query(keywords: list[str]) -> str:
    parts = []
    for kw in keywords:
        s = (kw or "").strip()
        if not s:
            continue
        if s.startswith('"') and s.endswith('"'):
            parts.append(s)            # already quoted, pass through
        elif " " in s:
            parts.append(f'"{s}"')     # quote multi-word phrases
        else:
            parts.append(s)            # bare for single words
    return " OR ".join(parts)
```

This is `app.build_keyword_query` and is unit-tested in `tests/test_api.py`.

## What Not to Do

- **Don't URL-encode the quotes manually** — `httpx` handles that. The raw value should be `"wish there was"`.
- **Don't wrap the whole query in parens** — `(a OR "b c")` parses fine, but Reddit's search has been observed to silently 0-result on overly nested expressions. Plain OR-join is more reliable.
- **Don't assume "0 results" means "no matches"** — it can also mean "Cloudflare blip" or "Reddit search hiccup". The fetch loop now logs a warning when the *first* page returns 0 children so silent zero-result scans leave a breadcrumb (`app.fetch_posts`).

## References

- Lucene query syntax: https://lucene.apache.org/core/2_9_4/queryparsersyntax.html (phrase quoting section)
- Behavior verified live against `https://www.reddit.com/r/iot/search.json` 2026-05-10

## Related

- [Reddit .json endpoints — Cloudflare bot detection](reddit-cloudflare-bot-detection.md) — the other Reddit-fetch quirk we've documented

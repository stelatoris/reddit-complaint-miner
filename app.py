"""
Reddit Complaint Miner — Local web tool for mining pain points from Reddit.

Pipeline: Reddit public JSON → keyword pre-filter → VADER sentiment → Claude Haiku extraction → Markdown output
No API keys needed for Reddit — uses public .json endpoints.
"""

import json
import re
import sys
import time
import queue
import threading
import asyncio
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable
from urllib.parse import quote_plus

import httpx
import anthropic
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# --- Config ---

APP_DIR = Path(__file__).parent
OUTPUT_DIR = APP_DIR / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

CONFIG_PATH = APP_DIR / "config.json"
if not CONFIG_PATH.exists():
    raise FileNotFoundError(
        "config.json not found. Copy config.example.json to config.json and fill in your Anthropic API key."
    )

with open(CONFIG_PATH) as f:
    CONFIG = json.load(f)

# --- Clients ---

claude = anthropic.Anthropic(api_key=CONFIG["anthropic"]["api_key"])
vader = SentimentIntensityAnalyzer()

# --- v2 persistence layer ---
# DB + dedup are best-effort. If init fails we keep working in v1 (markdown-only) mode.
import db
from pipeline import filter_already_extracted, persist_and_dedup

# Module-level DB path so tests can monkeypatch to a temp file. API endpoints
# read this rather than db.DEFAULT_DB_PATH directly.
DB_PATH = db.DEFAULT_DB_PATH

DB_ENABLED = True
try:
    db.init_db()
    print(f"[startup] DB initialised at {DB_PATH}", file=sys.stderr)
except Exception as _db_err:
    print(f"[startup] DB init failed: {_db_err} — running v1 markdown-only mode",
          file=sys.stderr)
    DB_ENABLED = False

# Reddit public JSON — no auth. Cloudflare blocks bot-pattern UAs (e.g. "foo:v1.0"),
# so we use a browser UA. ~10 req/min by IP, hence the delay below.
REDDIT_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.0 Safari/605.1.15",
    "Accept": "application/json",
    "Accept-Language": "en-US,en;q=0.9",
}
REDDIT_DELAY = 6.5  # seconds between requests to stay under 10 req/min

# --- FastAPI App ---

app = FastAPI(title="Reddit Complaint Miner")
app.mount("/static", StaticFiles(directory=APP_DIR / "static"), name="static")
templates = Jinja2Templates(directory=APP_DIR / "templates")


# --- Reddit Fetching (public JSON) ---

def _log(emit: Callable, msg: str, level: str = "info"):
    """Print to stdout AND emit to UI stream."""
    print(msg)
    emit({"type": "log", "level": level, "msg": msg})


def _format_event_for_log(ev: dict) -> str | None:
    """Render an event the same way the UI does, for the on-disk activity log."""
    t = ev.get("type")
    if t == "started":
        dr = " [DRY RUN]" if ev.get("dry_run") else ""
        mode = ev.get("filter_mode", "compound")
        if mode == "none":
            filt = "filter=none"
        elif mode == "neg":
            filt = f"VADER neg ≥ {ev['vader_threshold']}"
        else:
            filt = f"VADER compound ≤ {ev['vader_threshold']}"
        return (f"▶ Scan started{dr}: {len(ev['subreddits'])} subs · "
                f"{len(ev['keywords'])} keywords · {ev['posts_per_sub']}/sub · "
                f"{filt} · {ev['time_filter']}")
    if t == "stage":
        return f"▶ {ev['msg']}"
    if t == "stage_done":
        dropped = f", dropped {ev['dropped']}" if ev.get("dropped") is not None else ""
        return f"  └ {ev['stage']} done — kept {ev['count']}{dropped}"
    if t == "log":
        return ev.get("msg", "")
    if t == "fetched":
        p = ev["post"]
        return f"↓ r/{p['subreddit']} ↑{p['score']} · {p['num_comments']}c · {p['title']}"
    if t == "vader":
        sign = "✓" if ev["passed"] else "✗"
        return (f"  {sign} VADER {ev['compound']:+.3f} "
                f"(neg {ev['neg']:.2f} / neu {ev['neu']:.2f} / pos {ev['pos']:.2f}) · "
                f"{ev['title'][:100]}")
    if t == "llm_request":
        return f"  → LLM [{ev['index']}/{ev['total']}] {ev['title'][:100]}"
    if t == "llm_response":
        intent = ev.get("post_intent", "")
        suffix = f" intent={intent}" if intent else ""
        return f"  ← LLM ({ev['pain_count']} pain){suffix} {ev['title'][:100]}"
    if t == "llm_error":
        raw = f"  raw: {ev['raw'][:200]}" if ev.get("raw") else ""
        return f"  ✗ LLM error on \"{ev['title'][:80]}\": {ev['msg']}{raw}"
    if t == "dedup":
        sym = {"new": "✨", "matched": "🔁", "review": "❓"}.get(ev.get("action", ""), "·")
        return (f"  {sym} {ev['action']:<8} sim={ev['similarity']:.3f} "
                f"pp={ev['pain_point_id']} · {ev['pain'][:80]}")
    if t == "post_skipped":
        return f"  ⏩ skipped (already mined): {ev['title'][:90]}"
    if t == "error":
        return f"✗ {ev['msg']}"
    if t == "done":
        s = ev["stats"]
        return (f"✓ Done — fetched {s['total_fetched']} · "
                f"VADER kept {s['after_sentiment']} · "
                f"{s['with_pain_points']} posts had pain · "
                f"{s['total_pain_points']} total pain points")
    return None


def build_keyword_query(keywords: list[str]) -> str:
    """Build a Reddit search query from a keyword list, OR-joined.

    Multi-word phrases are quoted so Reddit's Lucene parser treats them as a
    single phrase term instead of splitting them into independent OR-tokens.
    See docs/quirks/reddit-search-multiword-keywords.md.
    """
    parts: list[str] = []
    for kw in keywords:
        if not isinstance(kw, str):
            continue
        s = kw.strip()
        if not s:
            continue
        # Already-quoted phrases are passed through as-is.
        if s.startswith('"') and s.endswith('"'):
            parts.append(s)
            continue
        if " " in s:
            parts.append(f'"{s}"')
        else:
            parts.append(s)
    return " OR ".join(parts)


def fetch_posts(subreddits: list[str], keywords: list[str], posts_per_sub: int, time_filter: str, emit: Callable) -> list[dict]:
    """Fetch posts from Reddit using public .json endpoints. No API key needed."""
    emit({"type": "stage", "stage": "fetch", "msg": f"Fetching from {len(subreddits)} subreddits (keywords: {len(keywords)}, time: {time_filter}, target: {posts_per_sub}/sub)"})
    posts = []
    seen_ids = set()
    keyword_query = build_keyword_query(keywords)

    # NOTE: Cloudflare flags reused connections to .json endpoints across multiple
    # subs as bot traffic (200 on the first, 403 on the rest). Use a fresh client
    # per subreddit. Within a sub, the client is reused for pagination — that's fine.
    for sub_name in subreddits:
        with httpx.Client(headers=REDDIT_HEADERS, timeout=15.0, follow_redirects=True) as client:
            try:
                url = f"https://www.reddit.com/r/{sub_name}/search.json"
                params = {
                    "q": keyword_query,
                    "restrict_sr": "on",
                    "sort": "relevance",
                    "t": time_filter,
                    "limit": min(posts_per_sub, 100),
                }
                _log(emit, f"  r/{sub_name}: searching...")

                fetched_this_sub = 0
                after = None

                while fetched_this_sub < posts_per_sub:
                    if after:
                        params["after"] = after

                    resp = client.get(url, params=params)

                    if resp.status_code == 429:
                        _log(emit, f"  r/{sub_name}: rate limited (429), waiting 10s...", "warn")
                        time.sleep(10)
                        continue

                    if resp.status_code != 200:
                        _log(emit, f"  r/{sub_name}: HTTP {resp.status_code}", "error")
                        break

                    data = resp.json()
                    children = data.get("data", {}).get("children", [])

                    if not children:
                        # Pagination exhaust is normal; an empty *first* page is suspicious
                        # (Reddit silently dropped the query, Cloudflare blip, or genuinely
                        # no matches). Leave a breadcrumb so 0-result scans aren't silent.
                        if after is None:
                            _log(emit,
                                 f"  r/{sub_name}: search returned 0 results — try fewer "
                                 f"keywords, a longer time range, or a different subreddit",
                                 "warn")
                        break

                    for child in children:
                        post_data = child.get("data", {})
                        post_id = post_data.get("id", "")

                        if post_id in seen_ids:
                            continue
                        seen_ids.add(post_id)

                        created = post_data.get("created_utc", 0)
                        post = {
                            "id": post_id,
                            "subreddit": post_data.get("subreddit", sub_name),
                            "title": post_data.get("title", ""),
                            "body": (post_data.get("selftext", "") or "")[:2000],
                            "score": post_data.get("score", 0),
                            "num_comments": post_data.get("num_comments", 0),
                            "url": f"https://reddit.com{post_data.get('permalink', '')}",
                            "created_utc": datetime.fromtimestamp(created, tz=timezone.utc).isoformat() if created else "",
                            "author": post_data.get("author", "[deleted]"),
                        }
                        posts.append(post)
                        fetched_this_sub += 1
                        emit({
                            "type": "fetched",
                            "post": {
                                "id": post["id"],
                                "subreddit": post["subreddit"],
                                "title": post["title"],
                                "url": post["url"],
                                "score": post["score"],
                                "num_comments": post["num_comments"],
                                "body_preview": post["body"][:400],
                                "body_len": len(post["body"]),
                            },
                        })

                    after = data.get("data", {}).get("after")
                    if not after:
                        break

                    time.sleep(REDDIT_DELAY)

                _log(emit, f"  r/{sub_name}: fetched {fetched_this_sub} posts")
                time.sleep(REDDIT_DELAY)

            except Exception as e:
                _log(emit, f"  r/{sub_name}: error — {e}", "error")

    emit({"type": "stage_done", "stage": "fetch", "count": len(posts)})
    return posts


# --- Sentiment Filtering ---

def filter_by_sentiment(posts: list[dict], threshold: float, mode: str, emit: Callable) -> list[dict]:
    """Filter posts by sentiment using one of three modes:
    - 'compound': keep posts with VADER compound <= threshold (catches strongly negative tone)
    - 'neg': keep posts with VADER neg score >= threshold (catches *any* negative content)
    - 'none': skip filter, send all posts to the LLM
    """
    if mode == "none":
        msg = f"Filter disabled — passing all {len(posts)} posts through"
    elif mode == "neg":
        msg = f"VADER scoring {len(posts)} posts (mode=neg, threshold ≥ {threshold})"
    else:
        msg = f"VADER scoring {len(posts)} posts (mode=compound, threshold ≤ {threshold})"
    emit({"type": "stage", "stage": "sentiment", "msg": msg})

    filtered = []
    for post in posts:
        text = f"{post['title']} {post['body']}"
        scores = vader.polarity_scores(text)
        post["vader_compound"] = scores["compound"]
        post["vader_neg"] = scores["neg"]

        if mode == "none":
            passed = True
        elif mode == "neg":
            passed = scores["neg"] >= threshold
        else:
            passed = scores["compound"] <= threshold

        emit({
            "type": "vader",
            "post_id": post["id"],
            "title": post["title"],
            "url": post["url"],
            "compound": scores["compound"],
            "neg": scores["neg"],
            "neu": scores["neu"],
            "pos": scores["pos"],
            "passed": passed,
            "threshold": threshold,
            "mode": mode,
        })
        if passed:
            filtered.append(post)
    emit({"type": "stage_done", "stage": "sentiment", "count": len(filtered), "dropped": len(posts) - len(filtered)})
    return filtered


# --- LLM Pain Point Extraction ---

# Prompt + JSON parse + normalize live in extraction.py so they can be unit-tested
# without spinning up FastAPI or the Anthropic client. See tests/test_extraction.py.
from extraction import (
    EXTRACTION_PROMPT,
    VALID_CATEGORIES,
    VALID_INTENTS,
    parse_llm_response,
    normalize_extraction,
)

LLM_CONCURRENCY = 6  # parallel Claude calls


def extract_pain_points(posts: list[dict], model: str, emit: Callable) -> list[dict]:
    """Extract structured pain points from posts using Claude. Concurrent."""
    emit({
        "type": "stage",
        "stage": "llm",
        "msg": f"Claude {model} extracting from {len(posts)} posts (concurrency={LLM_CONCURRENCY})",
    })

    completed_lock = threading.Lock()
    completed = {"n": 0}
    total = len(posts)

    def process_one(post: dict) -> dict | None:
        body_for_llm = post["body"][:1500]
        prompt = EXTRACTION_PROMPT.format(
            title=post["title"],
            body=body_for_llm,
            subreddit=post["subreddit"],
        )

        with completed_lock:
            completed["n"] += 1
            idx = completed["n"]

        emit({
            "type": "llm_request",
            "post_id": post["id"],
            "title": post["title"],
            "url": post["url"],
            "body_preview": body_for_llm,
            "index": idx,
            "total": total,
        })

        raw = ""
        try:
            response = claude.messages.create(
                model=model,
                max_tokens=2000,
                messages=[{"role": "user", "content": prompt}],
            )
            raw = response.content[0].text
            parsed = parse_llm_response(raw)
            pains, intent = normalize_extraction(parsed)

            emit({
                "type": "llm_response",
                "post_id": post["id"],
                "title": post["title"],
                "raw": raw,
                "pain_count": len(pains),
                "pain_points": pains,
                "post_intent": intent,
            })

            if pains:
                post["pain_points"] = pains
                post["post_intent"] = intent
                return post
        except Exception as e:
            emit({
                "type": "llm_error",
                "post_id": post["id"],
                "title": post["title"],
                "msg": f"{type(e).__name__}: {e}",
                "raw": raw,
            })
        return None

    results: list[dict] = []
    with ThreadPoolExecutor(max_workers=LLM_CONCURRENCY) as ex:
        futures = [ex.submit(process_one, p) for p in posts]
        for fut in as_completed(futures):
            r = fut.result()
            if r is not None:
                results.append(r)

    emit({"type": "stage_done", "stage": "llm", "count": len(results)})
    return results


# --- Markdown Output ---

def generate_markdown(results: list[dict], config_used: dict, date_slug: str) -> tuple[str, str]:
    """Generate a markdown report focused on PRODUCT OPPORTUNITIES."""
    now = datetime.strptime(date_slug, "%Y-%m-%d_%H%M").strftime("%Y-%m-%d %H:%M")

    # Flatten pain points; tag each with its source post
    flat: list[dict] = []
    for post in results:
        for pp in post.get("pain_points", []):
            flat.append({"post": post, "pain": pp})

    # Partition: pains with a product idea vs. pains without
    with_idea = [x for x in flat if x["pain"].get("product_idea")]
    without_idea = [x for x in flat if not x["pain"].get("product_idea")]

    # Cluster by affected_software (only ones with ≥2 mentions)
    sw_buckets: dict[str, list] = {}
    for x in flat:
        sw = x["pain"].get("affected_software") or "unspecified"
        sw_buckets.setdefault(sw, []).append(x)
    multi_sw = sorted(
        ((sw, items) for sw, items in sw_buckets.items() if len(items) >= 2),
        key=lambda x: -len(x[1]),
    )

    lines = [
        f"# Pain Mining Report — {now}",
        "",
        f"**Subreddits:** {', '.join(f'r/{s}' for s in config_used['subreddits'])}",
        f"**Time filter:** {config_used['time_filter']} · **VADER threshold:** {config_used['vader_threshold']} ({config_used.get('filter_mode','compound')})",
        f"**Posts scanned:** {config_used.get('total_fetched','?')} · **After filter:** {config_used.get('after_sentiment','?')} · **With pain:** {len(results)}",
        f"**Total pain points:** {len(flat)} · **With product idea:** {len(with_idea)} · **No clear product fix:** {len(without_idea)}",
        "",
        "---",
        "",
    ]

    if not flat:
        lines.append("*No pain points found in this scan.*")
        lines.append("")
        md_content = "\n".join(lines)
        filename = f"scan-{date_slug}.md"
        (OUTPUT_DIR / filename).write_text(md_content)
        return md_content, filename

    # --- 1. Product opportunities, sorted by severity desc ---
    lines.append("## 🎯 Product Opportunities")
    lines.append("")
    lines.append(f"*{len(with_idea)} pains where a software product could realistically be the fix. Sorted by severity.*")
    lines.append("")

    # Group within product opps by severity buckets
    by_sev: dict[int, list] = {}
    for x in with_idea:
        by_sev.setdefault(x["pain"]["severity"], []).append(x)

    for sev in sorted(by_sev, reverse=True):
        items = by_sev[sev]
        bar = "█" * sev + "░" * (5 - sev)
        lines.append(f"### Severity {sev}/5 {bar} — {len(items)} opportunit{'y' if len(items) == 1 else 'ies'}")
        lines.append("")
        for x in items:
            post, pp = x["post"], x["pain"]
            lines.append(f"#### 💡 {pp['product_idea']}")
            lines.append("")
            lines.append(f"- **Pain:** {pp['pain']}")
            lines.append(f"- **Affected:** *{pp.get('affected_software','?')}* · **Category:** `{pp['category']}`")
            lines.append(f"- **Quote:** \"{pp['quote']}\"")
            lines.append(f"- **Source:** [{post['title'][:80]}]({post['url']}) · r/{post['subreddit']} · ↑{post['score']} · {post['num_comments']}c")
            lines.append("")

    # --- 2. Cross-post patterns by software ---
    if multi_sw:
        lines.append("---")
        lines.append("")
        lines.append("## 🔁 Cross-post patterns")
        lines.append("")
        lines.append("*Software products mentioned in multiple distinct pain points — likely a real problem worth solving.*")
        lines.append("")
        for sw, items in multi_sw[:10]:
            lines.append(f"### {sw} ({len(items)} pains)")
            lines.append("")
            for x in items:
                pp = x["pain"]
                idea = f" → 💡 *{pp['product_idea']}*" if pp.get("product_idea") else ""
                lines.append(f"- [{pp['severity']}/5 · {pp['category']}] {pp['pain']}{idea}")
            lines.append("")

    # --- 3. Pain without a clear product fix (still useful for context) ---
    if without_idea:
        lines.append("---")
        lines.append("")
        lines.append("## ℹ️ Other pain (no clear software fix)")
        lines.append("")
        lines.append(f"*{len(without_idea)} pains where the LLM didn't see a product angle (user error, hardware, policy, vague rant). Skim only.*")
        lines.append("")
        for x in without_idea[:30]:
            post, pp = x["post"], x["pain"]
            lines.append(f"- [{pp['severity']}/5 · {pp['category']}] {pp['pain']} — *{pp.get('affected_software','?')}* — [post]({post['url']})")
        if len(without_idea) > 30:
            lines.append(f"- *... and {len(without_idea) - 30} more*")
        lines.append("")

    # --- 4. Summary ---
    by_cat = {}
    for x in flat:
        by_cat[x["pain"]["category"]] = by_cat.get(x["pain"]["category"], 0) + 1
    by_intent = {}
    for post in results:
        intent = post.get("post_intent", "?")
        by_intent[intent] = by_intent.get(intent, 0) + 1

    lines.append("---")
    lines.append("")
    lines.append("## Summary")
    lines.append("")
    sevs = [x["pain"]["severity"] for x in flat]
    lines.append(f"- **Total pain points:** {len(sevs)}")
    lines.append(f"- **With product idea:** {len(with_idea)} · **No clear fix:** {len(without_idea)}")
    lines.append(f"- **Avg severity:** {sum(sevs)/len(sevs):.1f}/5 · **High (4-5):** {sum(1 for s in sevs if s >= 4)}")
    lines.append(f"- **Categories:** {', '.join(f'{c} ({n})' for c, n in sorted(by_cat.items(), key=lambda x: -x[1]))}")
    if by_intent:
        lines.append(f"- **Post intents (with-pain only):** {', '.join(f'{i} ({n})' for i, n in sorted(by_intent.items(), key=lambda x: -x[1]))}")

    md_content = "\n".join(lines)
    filename = f"scan-{date_slug}.md"
    (OUTPUT_DIR / filename).write_text(md_content)
    return md_content, filename


# --- API Routes ---

@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    # List existing reports
    reports = sorted(OUTPUT_DIR.glob("scan-*.md"), reverse=True)
    report_list = [{"name": r.name, "size": r.stat().st_size} for r in reports[:20]]
    return templates.TemplateResponse("index.html", {
        "request": request,
        "page": "scan",
        "defaults": CONFIG["defaults"],
        "reports": report_list,
    })


@app.get("/pain-points", response_class=HTMLResponse)
async def pain_points_page(request: Request):
    """Server-rendered shell. JS fetches /api/pain-points to populate the list."""
    return templates.TemplateResponse("pain_points.html", {
        "request": request,
        "page": "pain-points",
    })


@app.get("/api/pain-points")
async def api_list_pain_points(
    sort_by: str = "sighting_count",
    order: str = "desc",
    limit: int = 100,
    offset: int = 0,
    category: str | None = None,
    min_severity: float | None = None,
    max_solutions: int | None = None,
):
    try:
        rows = db.get_pain_points(
            sort_by=sort_by, order=order, limit=limit, offset=offset,
            category=category, min_severity=min_severity,
            max_solutions=max_solutions, db_path=DB_PATH,
        )
    except ValueError as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    return JSONResponse(rows)


@app.get("/api/pain-points/{pain_point_id}")
async def api_pain_point_detail(pain_point_id: int):
    try:
        return JSONResponse(db.get_pain_point_detail(pain_point_id, db_path=DB_PATH))
    except KeyError:
        return JSONResponse({"error": "pain point not found"}, status_code=404)


@app.get("/api/scans")
async def api_list_scans(limit: int = 20):
    return JSONResponse(db.get_scans(limit=limit, db_path=DB_PATH))


@app.get("/api/scans/{scan_id}")
async def api_get_scan(scan_id: int):
    """Return one scan with all funnel fields. Used by /diagnostics."""
    try:
        return JSONResponse(db.get_scan(scan_id, db_path=DB_PATH))
    except KeyError:
        return JSONResponse({"error": "scan not found"}, status_code=404)


_DEDUP_ACTIONS = {"new", "matched", "review"}


@app.get("/api/scans/{scan_id}/stage/{stage}")
async def api_scan_stage_posts(scan_id: int, stage: str):
    """Posts at a given funnel stage of a scan. Backs the diagnostics modal."""
    if stage not in db.SCAN_STAGES:
        return JSONResponse(
            {"error": f"unknown stage; expected one of {sorted(db.SCAN_STAGES)}"},
            status_code=400,
        )
    return JSONResponse(db.get_scan_posts(scan_id, stage, db_path=DB_PATH))


@app.get("/api/scans/{scan_id}/pains")
async def api_scan_pains_all(scan_id: int):
    """All sightings produced during a scan (any dedup_action)."""
    return JSONResponse(db.get_scan_pain_sightings(scan_id, db_path=DB_PATH))


@app.get("/api/scans/{scan_id}/pains/{action}")
async def api_scan_pains_by_action(scan_id: int, action: str):
    """Sightings filtered to one dedup bucket: new | matched | review."""
    if action not in _DEDUP_ACTIONS:
        return JSONResponse(
            {"error": f"unknown action; expected one of {sorted(_DEDUP_ACTIONS)}"},
            status_code=400,
        )
    return JSONResponse(db.get_scan_pain_sightings(scan_id, dedup_action=action, db_path=DB_PATH))


@app.get("/diagnostics", response_class=HTMLResponse)
async def diagnostics_page(request: Request):
    """Server-rendered shell. JS fetches /api/scans + /api/scans/{id} to populate the funnel."""
    return templates.TemplateResponse("diagnostics.html", {
        "request": request,
        "page": "diagnostics",
    })


@app.get("/api/saved-subreddits")
async def api_list_saved_subreddits():
    return JSONResponse(db.list_saved_subreddits(db_path=DB_PATH))


@app.post("/api/saved-subreddits")
async def api_add_saved_subreddit(request: Request):
    """Accepts {name: str} or {names: [str]} so the UI can save the whole field at once."""
    body = await request.json()
    names = body.get("names")
    if names is None:
        single = body.get("name")
        if single is None:
            return JSONResponse({"error": "name or names required"}, status_code=400)
        names = [single]
    if not isinstance(names, list) or not names:
        return JSONResponse({"error": "names must be a non-empty list"}, status_code=400)

    added: list[str] = []
    for raw in names:
        try:
            db.add_saved_subreddit(raw, db_path=DB_PATH)
        except ValueError:
            # Skip blanks/junk in batch; only fail the whole call if everything was junk.
            continue
        added.append(db._normalize_subreddit(raw))
    if not added:
        return JSONResponse({"error": "no valid subreddit names"}, status_code=400)
    if len(added) == 1:
        return JSONResponse({"name": added[0]})
    return JSONResponse({"added": added})


@app.delete("/api/saved-subreddits/{name:path}")
async def api_remove_saved_subreddit(name: str):
    try:
        db.remove_saved_subreddit(name, db_path=DB_PATH)
    except ValueError as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    return JSONResponse({"ok": True})


@app.get("/api/last-subreddits")
async def api_last_subreddits():
    return JSONResponse({"subreddits": db.get_last_subreddits(db_path=DB_PATH)})


@app.post("/scan")
async def run_scan(request: Request):
    """Run a complaint mining scan, streaming NDJSON events as the pipeline progresses."""
    body = await request.json()

    subreddits = [s.strip() for s in body.get("subreddits", "").split(",") if s.strip()]
    keywords = [k.strip() for k in body.get("keywords", "").split(",") if k.strip()]
    posts_per_sub = int(body.get("posts_per_sub", 50))
    vader_threshold = float(body.get("vader_threshold", -0.3))
    filter_mode = body.get("filter_mode", "compound")
    if filter_mode not in {"compound", "neg", "none"}:
        filter_mode = "compound"
    time_filter = body.get("time_filter", "week")
    dry_run = bool(body.get("dry_run", False))
    model = CONFIG["anthropic"]["model"]

    if not subreddits:
        return JSONResponse({"error": "No subreddits specified"}, status_code=400)
    if not keywords:
        return JSONResponse({"error": "No keywords specified"}, status_code=400)

    q: queue.Queue = queue.Queue()
    SENTINEL = object()

    date_slug = datetime.now().strftime("%Y-%m-%d_%H%M")
    log_filename = f"scan-{date_slug}.log"
    log_path = OUTPUT_DIR / log_filename

    def run_pipeline():
        log_file = open(log_path, "w", encoding="utf-8", buffering=1)  # line-buffered
        log_lock = threading.Lock()

        def emit(event: dict):
            line = _format_event_for_log(event)
            if line is not None:
                with log_lock:
                    try:
                        log_file.write(line + "\n")
                    except Exception:
                        pass
            q.put(event)

        # Open a scan record up front so partial-run state is observable in the DB.
        scan_id = None
        if DB_ENABLED:
            try:
                scan_id = db.create_scan({
                    "started_at": datetime.now(timezone.utc).isoformat(),
                    "subreddits": subreddits,
                    "keywords": keywords,
                    "posts_per_sub": posts_per_sub,
                    "time_filter": time_filter,
                    "vader_threshold": vader_threshold,
                    "filter_mode": filter_mode,
                })
            except Exception as e:
                _log(emit, f"[scan] failed to create scan record: {e}", "warn")

        try:
            emit({
                "type": "started",
                "subreddits": subreddits,
                "keywords": keywords,
                "posts_per_sub": posts_per_sub,
                "vader_threshold": vader_threshold,
                "filter_mode": filter_mode,
                "time_filter": time_filter,
                "dry_run": dry_run,
                "model": model,
                "log_filename": log_filename,
                "scan_id": scan_id,
                "db_enabled": DB_ENABLED,
            })

            posts = fetch_posts(subreddits, keywords, posts_per_sub, time_filter, emit)
            total_fetched = len(posts)
            all_fetched_ids = [p["id"] for p in posts]

            # Persist *every* fetched post so the diagnostics modal can show
            # them later. Without this we'd lose VADER-dropped and LLM-zero
            # post bodies after the scan ends. Best-effort — DB hiccups don't
            # abort the scan.
            if DB_ENABLED and posts and scan_id is not None:
                try:
                    for p in posts:
                        db.upsert_post(p, db_path=DB_PATH)
                    db.record_scan_posts(scan_id, all_fetched_ids, "fetched", db_path=DB_PATH)
                except Exception as e:
                    _log(emit, f"[scan] failed to persist fetched posts: {e}", "warn")

            # Skip posts already mined in earlier scans (saves LLM calls,
            # avoids dup-sighting churn on the UNIQUE(pain_point, post) constraint).
            skipped_already_mined: list[dict] = []
            if DB_ENABLED and posts:
                posts, skipped_already_mined = filter_already_extracted(posts)
                if skipped_already_mined:
                    emit({
                        "type": "stage",
                        "stage": "skip",
                        "msg": (f"Skipping {len(skipped_already_mined)} posts already "
                                f"extracted in prior scans"),
                    })
                    for sp in skipped_already_mined:
                        emit({
                            "type": "post_skipped",
                            "post_id": sp["id"],
                            "title": sp["title"],
                            "url": sp["url"],
                            "reason": "already_extracted",
                        })
                    if scan_id is not None:
                        try:
                            db.record_scan_posts(scan_id, [sp["id"] for sp in skipped_already_mined], "skipped", db_path=DB_PATH)
                        except Exception as e:
                            _log(emit, f"[scan] failed to record skipped: {e}", "warn")

            filtered = filter_by_sentiment(posts, vader_threshold, filter_mode, emit)
            after_sentiment = len(filtered)

            # Record VADER outcome per post: kept goes to LLM, dropped does not.
            # Also persist the per-post VADER compound score so the modal can show it.
            if DB_ENABLED and posts and scan_id is not None:
                try:
                    kept_ids = {p["id"] for p in filtered}
                    dropped_ids = [p["id"] for p in posts if p["id"] not in kept_ids]
                    db.record_scan_posts(scan_id, list(kept_ids), "vader_kept", db_path=DB_PATH)
                    db.record_scan_posts(scan_id, dropped_ids, "vader_dropped", db_path=DB_PATH)
                    for p in posts:
                        if p.get("vader_compound") is not None:
                            db.set_post_vader(p["id"], p["vader_compound"], db_path=DB_PATH)
                except Exception as e:
                    _log(emit, f"[scan] failed to record vader stages: {e}", "warn")

            if dry_run:
                emit({"type": "stage", "stage": "llm", "msg": f"DRY RUN — skipping LLM extraction for {after_sentiment} posts"})
                results = []
            else:
                results = extract_pain_points(filtered, model, emit)

            # Record LLM outcome per post.
            if DB_ENABLED and not dry_run and filtered and scan_id is not None:
                try:
                    pain_post_ids = {r["id"] for r in results if r.get("pain_points")}
                    zero_ids = [p["id"] for p in filtered if p["id"] not in pain_post_ids]
                    db.record_scan_posts(scan_id, list(pain_post_ids), "llm_pain", db_path=DB_PATH)
                    db.record_scan_posts(scan_id, zero_ids, "llm_zero", db_path=DB_PATH)
                except Exception as e:
                    _log(emit, f"[scan] failed to record llm stages: {e}", "warn")

            # --- v2 persistence + dedup ---
            new_pp_count = 0
            matched_count = 0
            review_count = 0
            if DB_ENABLED and not dry_run and results:
                counts = persist_and_dedup(results, emit, scan_id=scan_id)
                new_pp_count = counts["new"]
                matched_count = counts["matched"]
                review_count = counts["review"]

            config_used = {
                "subreddits": subreddits,
                "time_filter": time_filter,
                "vader_threshold": vader_threshold,
                "filter_mode": filter_mode,
                "total_fetched": total_fetched,
                "after_sentiment": after_sentiment,
            }

            if dry_run:
                md_content = "*Dry run — no LLM extraction performed.*"
                filename = None
            else:
                md_content, filename = generate_markdown(results, config_used, date_slug)

            # Close out the scan record with final stats.
            if DB_ENABLED and scan_id is not None:
                try:
                    db.update_scan(scan_id, {
                        "completed_at": datetime.now(timezone.utc).isoformat(),
                        "posts_fetched": total_fetched,
                        "posts_skipped_already_mined": len(skipped_already_mined),
                        "posts_after_vader": after_sentiment,
                        "llm_posts_in": after_sentiment if not dry_run else 0,
                        "llm_posts_with_pain": len(results) if not dry_run else 0,
                        "pain_points_found": sum(len(p.get("pain_points", [])) for p in results),
                        "new_pain_points": new_pp_count,
                        "matched_sightings": matched_count,
                        "review_sightings": review_count,
                        "status": "completed",
                    })
                except Exception as e:
                    _log(emit, f"[scan] failed to update scan record: {e}", "warn")

            emit({
                "type": "done",
                "dry_run": dry_run,
                "stats": {
                    "total_fetched": total_fetched,
                    "after_sentiment": after_sentiment,
                    "with_pain_points": len(results),
                    "total_pain_points": sum(len(p.get("pain_points", [])) for p in results),
                    "new_pain_points": new_pp_count,
                    "matched_sightings": matched_count,
                    "review_sightings": review_count,
                },
                "filename": filename,
                "log_filename": log_filename,
                "scan_id": scan_id,
                "markdown": md_content,
            })
        except Exception as e:
            emit({"type": "error", "msg": f"Pipeline crashed: {e}"})
        finally:
            try:
                log_file.close()
            except Exception:
                pass
            q.put(SENTINEL)

    threading.Thread(target=run_pipeline, daemon=True).start()

    async def stream():
        loop = asyncio.get_event_loop()
        while True:
            event = await loop.run_in_executor(None, q.get)
            if event is SENTINEL:
                break
            yield json.dumps(event) + "\n"

    return StreamingResponse(stream(), media_type="application/x-ndjson")


@app.get("/report/{filename}")
async def get_report(filename: str):
    """Get a saved report."""
    filepath = OUTPUT_DIR / filename
    if not filepath.exists() or not filepath.name.startswith("scan-"):
        return JSONResponse({"error": "Report not found"}, status_code=404)
    return JSONResponse({"markdown": filepath.read_text(), "filename": filename})


@app.get("/raw/{filename}")
async def get_raw(filename: str):
    """Serve a scan artifact (log or markdown) as plain text — opens directly in the browser."""
    filepath = OUTPUT_DIR / filename
    if not filepath.exists() or not filepath.name.startswith("scan-"):
        return PlainTextResponse("Not found", status_code=404)
    if filepath.suffix not in {".log", ".md"}:
        return PlainTextResponse("Forbidden", status_code=403)
    return PlainTextResponse(filepath.read_text())


@app.delete("/report/{filename}")
async def delete_report(filename: str):
    """Delete a saved report."""
    filepath = OUTPUT_DIR / filename
    if filepath.exists() and filepath.name.startswith("scan-"):
        filepath.unlink()
        return JSONResponse({"status": "deleted"})
    return JSONResponse({"error": "Report not found"}, status_code=404)


if __name__ == "__main__":
    import uvicorn
    print("\n  Reddit Complaint Miner")
    print("  http://localhost:8899\n")
    uvicorn.run(app, host="127.0.0.1", port=8899)

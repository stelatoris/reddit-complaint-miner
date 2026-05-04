"""
Reddit Complaint Miner — Local web tool for mining pain points from Reddit.

Pipeline: Reddit public JSON → keyword pre-filter → VADER sentiment → Claude Haiku extraction → Markdown output
No API keys needed for Reddit — uses public .json endpoints.
"""

import json
import re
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
    if t == "error":
        return f"✗ {ev['msg']}"
    if t == "done":
        s = ev["stats"]
        return (f"✓ Done — fetched {s['total_fetched']} · "
                f"VADER kept {s['after_sentiment']} · "
                f"{s['with_pain_points']} posts had pain · "
                f"{s['total_pain_points']} total pain points")
    return None


def fetch_posts(subreddits: list[str], keywords: list[str], posts_per_sub: int, time_filter: str, emit: Callable) -> list[dict]:
    """Fetch posts from Reddit using public .json endpoints. No API key needed."""
    emit({"type": "stage", "stage": "fetch", "msg": f"Fetching from {len(subreddits)} subreddits (keywords: {len(keywords)}, time: {time_filter}, target: {posts_per_sub}/sub)"})
    posts = []
    seen_ids = set()
    keyword_query = " OR ".join(keywords)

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

EXTRACTION_PROMPT = """You analyze a Reddit post to surface PRODUCT OPPORTUNITIES — pains, frustrations, blockers, or unmet needs that a software product could realistically solve. The goal is to give a builder ideas for what to build.

CRITICAL: ALWAYS extract pain when it is described, regardless of post format.
- Recommendation requests OFTEN contain rich pain when the poster explains why they need an alternative. Extract that pain.
- "I built X" posts often describe the pain that motivated the build. Extract the pain, ignore the build.
- "Help me with X" posts often describe broken software, unmet needs, or workarounds. Extract them.
- Even venting posts contain pain — if behavior is named, extract it.

post_intent is descriptive METADATA, not a gate. Even a `seek-recommendation` or `how-to` post can yield 5 pains.

WHAT COUNTS AS A PAIN POINT (cast a wide net):
- A workaround the user is doing because something is bad/missing
- A bug, crash, or unreliable behavior
- A pricing model that hurts them
- A feature that's missing, hidden, or hard to find
- A workflow that wastes time, requires too much manual effort, or fragments across tools
- A trust/safety/security concern
- An integration gap between two tools they use
- A constraint that limits what they can do (no offline support, no batch, locked to one platform)
- A real-world need that isn't being served by current tooling

WHAT DOES NOT COUNT:
- Pure abstract rant with no specific product or behavior ("Windows sucks")
- Posts where you genuinely cannot identify what is broken or missing

EXAMPLE 1 — promote-build with motivational pain (extract motivation, not the build)
Title: I built a Markdown→PDF tool because Pandoc kept choking on emoji
Body: Pandoc kept failing on emoji and required a full LaTeX install. Online converters had file size limits.
Output: {{"pains":[{{"pain":"Pandoc fails when converting Markdown that contains emoji","category":"reliability","severity":3,"quote":"Pandoc kept failing on emoji","affected_software":"Pandoc","product_idea":"Robust Markdown→PDF converter that handles emoji without LaTeX"}},{{"pain":"Pandoc requires a full LaTeX install","category":"workflow","severity":2,"quote":"required a full LaTeX install","affected_software":"Pandoc","product_idea":"Self-contained Markdown→PDF tool with zero external deps"}}],"post_intent":"promote-build"}}

EXAMPLE 2 — seek-recommendation WITH PAIN (extract the pain — this is the common trap)
Title: Looking for a free curriculum for my kids — public school isn't working
Body: K12 wasn't working for my 10yo who has ADHD and ODD. My 5yo is hard of hearing and public school doesn't accommodate them. Electric bills are up $30-50/month so we cannot afford paid curricula.
Output: {{"pains":[{{"pain":"K12 doesn't accommodate kids with ADHD and ODD","category":"missing-feature","severity":4,"quote":"K12 ... really wasn't working","affected_software":"K12","product_idea":"Adaptive curriculum with built-in ADHD/ODD support"}},{{"pain":"Public school doesn't accommodate hard-of-hearing students","category":"missing-feature","severity":4,"quote":"public school isn't working at all","affected_software":"public school accommodations","product_idea":"Captioned, HOH-friendly remote learning platform"}},{{"pain":"Existing homeschool curricula are unaffordable for low-income families","category":"pricing","severity":4,"quote":"we cannot afford curriculums at all","affected_software":"homeschool curricula","product_idea":"Free, openly-licensed K-12 curriculum"}}],"post_intent":"seek-recommendation"}}

EXAMPLE 3 — share-pain
Title: Q-Dir flashes white every time I open a folder
Body: It gets frustrating. The dev never responded to my email.
Output: {{"pains":[{{"pain":"Q-Dir flashes a white screen briefly when opening folders","category":"reliability","severity":2,"quote":"flashes a white screen for a millisecond","affected_software":"Q-Dir","product_idea":"Dual-pane file explorer with no flash artifacts"}},{{"pain":"Q-Dir developer is unresponsive to bug reports","category":"support","severity":2,"quote":"didn't get anything back from him","affected_software":"Q-Dir","product_idea":null}}],"post_intent":"share-pain"}}

EXAMPLE 4 — pure how-to with no pain (correctly returns nothing)
Title: How do I set up MPRIS on Ubuntu?
Body: I want to use it for media controls. Quick pointer welcome.
Output: {{"pains":[],"post_intent":"how-to"}}

EXAMPLE 5 — help-me post with embedded pain
Title: 9th grader has 33 absences from anxiety. School won't record lectures.
Body: He has morning anxiety attacks and can't get out of bed. School discontinued virtual classes in 2022. Recording lectures is against teacher contracts. Lectures and physics labs are completely forfeit. He's failing core classes.
Output: {{"pains":[{{"pain":"School policy bans recording lectures, locking out students who miss class","category":"missing-feature","severity":4,"quote":"recording lectures is against teacher contracts","affected_software":"school lecture systems","product_idea":"Async lecture-capture platform that respects teacher IP/contracts"}},{{"pain":"Schools that discontinued virtual classes leave anxious/medical students with no path to attend","category":"missing-feature","severity":5,"quote":"They discontinued virtual classes in 2022","affected_software":"school virtual learning","product_idea":"Async/remote attendance system schools can adopt without contract changes"}},{{"pain":"Hands-on materials like physics labs are forfeit when student is absent — no remote alternative","category":"missing-feature","severity":4,"quote":"any in-class material (like a physics lab) are completely forfeit","affected_software":"school lab curriculum","product_idea":"Virtual physics lab software for absent/remote students"}}],"post_intent":"share-pain"}}

RULES:
1. Each pain references a specific product, behavior, or scenario (not just abstract feelings).
2. Phrase the pain in the user's voice, present-tense.
3. Multiple distinct pains in one post = multiple entries (don't merge into one).
4. Categories — use exactly these: UX, pricing, missing-feature, reliability, workflow, performance, documentation, support, integration, security, other.
5. Severity anchors: 1=minor annoyance, 2=inconvenient, 3=costs real time/money, 4=significant blocker, 5=data loss / financial harm / safety risk.
6. affected_software = product name when possible ("K12", "Pandoc"), otherwise category ("homeschool curricula", "school lecture systems").
7. product_idea = short description (≤15 words) of a software product that could solve this pain. Set to null ONLY when there is no realistic software fix (pure emotional support need, hardware issue, individual user error).

Respond ONLY with one JSON object. No prose. No markdown fences.

SCHEMA:
{{"pains":[{{"pain":"...","category":"...","severity":1-5,"quote":"...","affected_software":"...","product_idea":"... or null"}}],"post_intent":"share-pain | seek-recommendation | promote-build | opinion | how-to | other"}}

POST TO ANALYZE:
Title: {title}
Body: {body}
Subreddit: r/{subreddit}"""


VALID_CATEGORIES = {
    "UX", "pricing", "missing-feature", "reliability", "workflow",
    "performance", "documentation", "support", "integration", "security", "other",
}
VALID_INTENTS = {
    "share-pain", "seek-recommendation", "promote-build",
    "opinion", "how-to", "other",
}

LLM_CONCURRENCY = 6  # parallel Claude calls


def _normalize_extraction(parsed) -> tuple[list[dict], str]:
    """Accept old (array) or new (object) response shapes; coerce to (pains, intent)."""
    if isinstance(parsed, list):
        return parsed, "other"
    if not isinstance(parsed, dict):
        return [], "other"
    pains = parsed.get("pains")
    if not isinstance(pains, list):
        # Tolerate models that return a bare pain object.
        pains = [parsed] if "pain" in parsed else []
    intent = parsed.get("post_intent", "other")
    if intent not in VALID_INTENTS:
        intent = "other"
    cleaned = []
    for p in pains:
        if not isinstance(p, dict):
            continue
        cat = (p.get("category") or "other").strip()
        if cat == "ux":
            cat = "UX"
        if cat not in VALID_CATEGORIES:
            cat = "other"
        sev = p.get("severity", 3)
        try:
            sev = max(1, min(5, int(sev)))
        except (TypeError, ValueError):
            sev = 3
        cleaned.append({
            "pain": p.get("pain", "").strip(),
            "category": cat,
            "severity": sev,
            "quote": (p.get("quote") or "").strip(),
            "affected_software": (p.get("affected_software") or "").strip() or "unspecified",
            "product_idea": p.get("product_idea") if p.get("product_idea") not in ("", "null", None) else None,
        })
    return cleaned, intent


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
            raw = response.content[0].text.strip()
            raw_clean = re.sub(r"^```json?\s*", "", raw)
            raw_clean = re.sub(r"\s*```$", "", raw_clean)
            parsed = json.loads(raw_clean)
            pains, intent = _normalize_extraction(parsed)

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
        "defaults": CONFIG["defaults"],
        "reports": report_list,
    })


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
            })

            posts = fetch_posts(subreddits, keywords, posts_per_sub, time_filter, emit)
            total_fetched = len(posts)

            filtered = filter_by_sentiment(posts, vader_threshold, filter_mode, emit)
            after_sentiment = len(filtered)

            if dry_run:
                emit({"type": "stage", "stage": "llm", "msg": f"DRY RUN — skipping LLM extraction for {after_sentiment} posts"})
                results = []
            else:
                results = extract_pain_points(filtered, model, emit)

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

            emit({
                "type": "done",
                "dry_run": dry_run,
                "stats": {
                    "total_fetched": total_fetched,
                    "after_sentiment": after_sentiment,
                    "with_pain_points": len(results),
                    "total_pain_points": sum(len(p.get("pain_points", [])) for p in results),
                },
                "filename": filename,
                "log_filename": log_filename,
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

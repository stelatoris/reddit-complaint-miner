"""
LLM extraction prompt + response normalization.

Extracted from app.py so the prompt and the parse/normalize layer are testable
without standing up FastAPI or the Anthropic client.

Public surface:
- EXTRACTION_PROMPT      str template (use .format(title=..., body=..., subreddit=...))
- VALID_CATEGORIES       set of allowed category strings
- VALID_INTENTS          set of allowed post_intent strings
- parse_llm_response()   raw LLM text → parsed JSON (handles markdown fences)
- normalize_extraction() parsed JSON → (cleaned pains list, intent string)

The v2 schema adds three optional fields per pain (workaround, existing_solutions,
wtp_signal). They default to None when missing or when the LLM emits the string
"null" (a real failure mode we observed).
"""

import json
import re

VALID_CATEGORIES: set[str] = {
    "UX", "pricing", "missing-feature", "reliability", "workflow",
    "performance", "documentation", "support", "integration", "security", "other",
}

VALID_INTENTS: set[str] = {
    "share-pain", "seek-recommendation", "promote-build",
    "opinion", "how-to", "other",
}

# Fields that should coerce common "null-ish" values back to Python None.
_NULLABLE_STRING_FIELDS = ("product_idea", "workaround", "existing_solutions", "wtp_signal")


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
Body: Pandoc kept failing on emoji and required a full LaTeX install. Online converters had file size limits. I'd been hand-converting markdown to HTML then printing to PDF as a workaround.
Output: {{"pains":[{{"pain":"Pandoc fails when converting Markdown that contains emoji","category":"reliability","severity":3,"quote":"Pandoc kept failing on emoji","affected_software":"Pandoc","product_idea":"Robust Markdown→PDF converter that handles emoji without LaTeX","workaround":"hand-converting markdown to HTML then printing to PDF","existing_solutions":"Pandoc, online converters","wtp_signal":null}},{{"pain":"Pandoc requires a full LaTeX install","category":"workflow","severity":2,"quote":"required a full LaTeX install","affected_software":"Pandoc","product_idea":"Self-contained Markdown→PDF tool with zero external deps","workaround":null,"existing_solutions":"Pandoc","wtp_signal":null}}],"post_intent":"promote-build"}}

EXAMPLE 2 — seek-recommendation WITH PAIN (extract the pain — this is the common trap)
Title: Looking for a free curriculum for my kids — public school isn't working
Body: K12 wasn't working for my 10yo who has ADHD and ODD. My 5yo is hard of hearing and public school doesn't accommodate them. Electric bills are up $30-50/month so we cannot afford paid curricula. Right now I'm just printing worksheets I find online.
Output: {{"pains":[{{"pain":"K12 doesn't accommodate kids with ADHD and ODD","category":"missing-feature","severity":4,"quote":"K12 ... really wasn't working","affected_software":"K12","product_idea":"Adaptive curriculum with built-in ADHD/ODD support","workaround":"printing free worksheets","existing_solutions":"K12","wtp_signal":"we cannot afford curriculums at all"}},{{"pain":"Existing homeschool curricula are unaffordable for low-income families","category":"pricing","severity":4,"quote":"we cannot afford curriculums at all","affected_software":"homeschool curricula","product_idea":"Free, openly-licensed K-12 curriculum","workaround":"printing free worksheets","existing_solutions":"K12","wtp_signal":"electric bills are up $30-50/month so we cannot afford"}}],"post_intent":"seek-recommendation"}}

EXAMPLE 3 — share-pain
Title: Q-Dir flashes white every time I open a folder
Body: It gets frustrating. The dev never responded to my email.
Output: {{"pains":[{{"pain":"Q-Dir flashes a white screen briefly when opening folders","category":"reliability","severity":2,"quote":"flashes a white screen for a millisecond","affected_software":"Q-Dir","product_idea":"Dual-pane file explorer with no flash artifacts","workaround":null,"existing_solutions":"Q-Dir","wtp_signal":null}},{{"pain":"Q-Dir developer is unresponsive to bug reports","category":"support","severity":2,"quote":"didn't get anything back from him","affected_software":"Q-Dir","product_idea":null,"workaround":null,"existing_solutions":null,"wtp_signal":null}}],"post_intent":"share-pain"}}

EXAMPLE 4 — pure how-to with no pain (correctly returns nothing)
Title: How do I set up MPRIS on Ubuntu?
Body: I want to use it for media controls. Quick pointer welcome.
Output: {{"pains":[],"post_intent":"how-to"}}

EXAMPLE 5 — help-me post with embedded pain
Title: 9th grader has 33 absences from anxiety. School won't record lectures.
Body: He has morning anxiety attacks and can't get out of bed. School discontinued virtual classes in 2022. Recording lectures is against teacher contracts. The school gives him additional time to complete missed work, but lectures and physics labs are completely forfeit. He's failing core classes.
Output: {{"pains":[{{"pain":"School policy bans recording lectures, locking out students who miss class","category":"missing-feature","severity":4,"quote":"recording lectures is against teacher contracts","affected_software":"school lecture systems","product_idea":"Async lecture-capture platform that respects teacher IP/contracts","workaround":"school gives him additional time to complete missed work","existing_solutions":"virtual classes (discontinued in 2022)","wtp_signal":null}},{{"pain":"Schools that discontinued virtual classes leave anxious/medical students with no path to attend","category":"missing-feature","severity":5,"quote":"They discontinued virtual classes in 2022","affected_software":"school virtual learning","product_idea":"Async/remote attendance system schools can adopt without contract changes","workaround":null,"existing_solutions":"virtual classes (discontinued)","wtp_signal":null}}],"post_intent":"share-pain"}}

RULES:
1. Each pain references a specific product, behavior, or scenario (not just abstract feelings).
2. Phrase the pain in the user's voice, present-tense.
3. Multiple distinct pains in one post = multiple entries (don't merge into one).
4. Categories — use exactly these: UX, pricing, missing-feature, reliability, workflow, performance, documentation, support, integration, security, other.
5. Severity anchors: 1=minor annoyance, 2=inconvenient, 3=costs real time/money, 4=significant blocker, 5=data loss / financial harm / safety risk.
6. affected_software = product name when possible ("K12", "Pandoc"), otherwise category ("homeschool curricula", "school lecture systems").
7. product_idea = short description (≤15 words) of a software product that could solve this pain. Set to null ONLY when there is no realistic software fix (pure emotional support need, hardware issue, individual user error).
8. workaround = what the user is currently doing instead, in their own words. null if not mentioned.
9. existing_solutions = tools or products the user mentioned trying or being aware of. null if none.
10. wtp_signal = any willingness-to-pay indicator: paying for a bad tool, budget mentioned, time wasted quantified, "I'd pay for X". null if no signal.

Respond ONLY with one JSON object. No prose. No markdown fences.

SCHEMA:
{{"pains":[{{"pain":"...","category":"...","severity":1-5,"quote":"...","affected_software":"...","product_idea":"... or null","workaround":"... or null","existing_solutions":"... or null","wtp_signal":"... or null"}}],"post_intent":"share-pain | seek-recommendation | promote-build | opinion | how-to | other"}}

POST TO ANALYZE:
Title: {title}
Body: {body}
Subreddit: r/{subreddit}"""


def parse_llm_response(raw: str) -> dict | list:
    """Strip optional ```json/``` fences and surrounding whitespace, then parse.

    Raises json.JSONDecodeError on invalid JSON.
    """
    stripped = raw.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", stripped)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return json.loads(cleaned)


def _coerce_severity(value) -> int:
    """Severity is an int in [1, 5]. Coerces strings, clamps OOB, defaults to 3."""
    try:
        n = int(value)
    except (TypeError, ValueError):
        return 3
    return max(1, min(5, n))


def _coerce_nullable_string(value) -> str | None:
    """Treat empty string and the literal string 'null' as Python None."""
    if value is None:
        return None
    if not isinstance(value, str):
        return None
    s = value.strip()
    if s == "" or s.lower() == "null":
        return None
    return s


def _normalize_pain_dict(p: dict) -> dict:
    """Coerce a single pain entry to the canonical internal shape."""
    cat = (p.get("category") or "other").strip()
    if cat == "ux":
        cat = "UX"
    if cat not in VALID_CATEGORIES:
        cat = "other"

    affected = (p.get("affected_software") or "").strip()
    if not affected:
        affected = "unspecified"

    return {
        "pain": (p.get("pain") or "").strip(),
        "category": cat,
        "severity": _coerce_severity(p.get("severity", 3)),
        "quote": (p.get("quote") or "").strip(),
        "affected_software": affected,
        "product_idea": _coerce_nullable_string(p.get("product_idea")),
        "workaround": _coerce_nullable_string(p.get("workaround")),
        "existing_solutions": _coerce_nullable_string(p.get("existing_solutions")),
        "wtp_signal": _coerce_nullable_string(p.get("wtp_signal")),
    }


def normalize_extraction(parsed) -> tuple[list[dict], str]:
    """Coerce a parsed LLM response into (pains_list, intent_string).

    Tolerates three shapes the model has been observed to emit:
    - The canonical {"pains": [...], "post_intent": "..."} object
    - A bare array of pain dicts (legacy)
    - A bare single pain dict with a 'pain' key
    """
    if isinstance(parsed, list):
        return [_normalize_pain_dict(p) for p in parsed if isinstance(p, dict)], "other"

    if not isinstance(parsed, dict):
        return [], "other"

    # Bare single-pain dict (no 'pains' wrapper)
    if "pains" not in parsed and "pain" in parsed:
        return [_normalize_pain_dict(parsed)], parsed.get("post_intent", "other") if isinstance(parsed.get("post_intent"), str) else "other"

    raw_pains = parsed.get("pains")
    if not isinstance(raw_pains, list):
        raw_pains = []

    intent = parsed.get("post_intent", "other")
    if intent not in VALID_INTENTS:
        intent = "other"

    pains = [_normalize_pain_dict(p) for p in raw_pains if isinstance(p, dict)]
    return pains, intent

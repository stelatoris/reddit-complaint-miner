"""
Tests for extraction.py — the LLM prompt + response normalization layer.

Written before extraction.py exists. The module is being carved out of app.py
to make this contract testable in isolation (no FastAPI, no Anthropic client).

Public surface under test:
  - EXTRACTION_PROMPT             (str template)
  - VALID_CATEGORIES, VALID_INTENTS (sets)
  - parse_llm_response(raw)       -> dict | list
  - normalize_extraction(parsed)  -> (list[dict], str)

The split between parse and normalize is deliberate: parse handles the raw
text → JSON conversion (and fence stripping), normalize handles the JSON →
clean-internal-shape coercion. Both are tested independently.
"""

import json

import pytest


# ---------- Prompt safety ----------

def test_prompt_format_does_not_raise():
    """Regression: literal `{` in the JSON example used to break .format()."""
    from extraction import EXTRACTION_PROMPT
    out = EXTRACTION_PROMPT.format(title="t", body="b", subreddit="s")
    # After format(), there must not be any unescaped braces left.
    # (The escaped {{ }} in examples should collapse to single braces.)
    assert "{title}" not in out
    assert "{body}" not in out


def test_prompt_includes_new_fields():
    """The prompt must mention the three v2 fields so the LLM knows about them."""
    from extraction import EXTRACTION_PROMPT
    assert "workaround" in EXTRACTION_PROMPT
    assert "existing_solutions" in EXTRACTION_PROMPT
    assert "wtp_signal" in EXTRACTION_PROMPT


def test_prompt_has_example_with_nonnull_new_fields():
    """At least one few-shot example should show non-null values for the new
    fields, otherwise the LLM is biased to always emit null."""
    from extraction import EXTRACTION_PROMPT
    formatted = EXTRACTION_PROMPT.format(title="t", body="b", subreddit="s")
    # Heuristic: the prompt should contain at least one "wtp_signal" with a value
    # other than `null`. We check that "wtp_signal" appears in a context where
    # it's followed by a quoted string (not the bare word null).
    # Simple sufficient check: the literal `"wtp_signal":"` or `"wtp_signal": "`
    # appears somewhere with a non-empty string after.
    assert ('"wtp_signal":"' in formatted or '"wtp_signal": "' in formatted), \
        "Prompt should contain at least one example with a quoted wtp_signal value"


# ---------- parse_llm_response ----------

def test_parse_plain_object():
    from extraction import parse_llm_response
    raw = '{"pains": [], "post_intent": "how-to"}'
    assert parse_llm_response(raw) == {"pains": [], "post_intent": "how-to"}


def test_parse_plain_array():
    """Legacy responses sometimes are bare arrays. Should still parse."""
    from extraction import parse_llm_response
    raw = '[{"pain": "x", "category": "UX", "severity": 3}]'
    parsed = parse_llm_response(raw)
    assert isinstance(parsed, list)
    assert parsed[0]["pain"] == "x"


def test_parse_strips_json_fence():
    from extraction import parse_llm_response
    raw = '```json\n{"pains": [], "post_intent": "other"}\n```'
    assert parse_llm_response(raw) == {"pains": [], "post_intent": "other"}


def test_parse_strips_bare_fence():
    from extraction import parse_llm_response
    raw = '```\n{"pains": [], "post_intent": "other"}\n```'
    assert parse_llm_response(raw) == {"pains": [], "post_intent": "other"}


def test_parse_strips_surrounding_whitespace():
    from extraction import parse_llm_response
    raw = '   \n  {"pains": [], "post_intent": "other"}  \n  '
    assert parse_llm_response(raw) == {"pains": [], "post_intent": "other"}


def test_parse_invalid_json_raises():
    from extraction import parse_llm_response
    with pytest.raises(json.JSONDecodeError):
        parse_llm_response("not json at all")


# ---------- normalize_extraction — new schema (object form) ----------

def test_normalize_object_with_pains_and_intent():
    from extraction import normalize_extraction
    parsed = {
        "pains": [{
            "pain": "X breaks",
            "category": "reliability",
            "severity": 4,
            "quote": "X just dies",
            "affected_software": "X",
            "product_idea": "Y",
            "workaround": "I restart it",
            "existing_solutions": "tried Z, didn't help",
            "wtp_signal": "paying $100/mo for X",
        }],
        "post_intent": "share-pain",
    }
    pains, intent = normalize_extraction(parsed)
    assert intent == "share-pain"
    assert len(pains) == 1
    p = pains[0]
    assert p["workaround"] == "I restart it"
    assert p["existing_solutions"] == "tried Z, didn't help"
    assert p["wtp_signal"] == "paying $100/mo for X"


def test_normalize_defaults_missing_new_fields_to_none():
    from extraction import normalize_extraction
    parsed = {
        "pains": [{
            "pain": "X breaks",
            "category": "reliability",
            "severity": 3,
            "quote": "boom",
            "affected_software": "X",
            "product_idea": "Y",
            # workaround, existing_solutions, wtp_signal omitted
        }],
        "post_intent": "share-pain",
    }
    pains, _ = normalize_extraction(parsed)
    assert pains[0]["workaround"] is None
    assert pains[0]["existing_solutions"] is None
    assert pains[0]["wtp_signal"] is None


def test_normalize_preserves_existing_fields():
    """Regression: v1 fields survive unchanged after the v2 update."""
    from extraction import normalize_extraction
    parsed = {
        "pains": [{
            "pain": "specific pain",
            "category": "UX",
            "severity": 4,
            "quote": "the quote",
            "affected_software": "ProductX",
            "product_idea": "an idea",
        }],
        "post_intent": "share-pain",
    }
    pains, _ = normalize_extraction(parsed)
    p = pains[0]
    assert p["pain"] == "specific pain"
    assert p["category"] == "UX"
    assert p["severity"] == 4
    assert p["quote"] == "the quote"
    assert p["affected_software"] == "ProductX"
    assert p["product_idea"] == "an idea"


def test_normalize_empty_pains():
    from extraction import normalize_extraction
    pains, intent = normalize_extraction({"pains": [], "post_intent": "how-to"})
    assert pains == []
    assert intent == "how-to"


# ---------- normalize_extraction — legacy/edge ----------

def test_normalize_bare_array_legacy_response():
    """Some old responses returned a bare array. Treat as pains list, intent='other'."""
    from extraction import normalize_extraction
    parsed = [{"pain": "x", "category": "UX", "severity": 3, "quote": "q"}]
    pains, intent = normalize_extraction(parsed)
    assert intent == "other"
    assert len(pains) == 1


def test_normalize_bare_dict_with_pain_key():
    """Single-pain object (not wrapped in pains array) is wrapped."""
    from extraction import normalize_extraction
    parsed = {"pain": "x", "category": "UX", "severity": 3, "quote": "q"}
    pains, _ = normalize_extraction(parsed)
    assert len(pains) == 1
    assert pains[0]["pain"] == "x"


def test_normalize_garbage_input_returns_empty():
    from extraction import normalize_extraction
    assert normalize_extraction(None) == ([], "other")
    assert normalize_extraction(42) == ([], "other")
    assert normalize_extraction("not a dict or list") == ([], "other")


# ---------- normalize_extraction — coercion ----------

def test_normalize_lowercase_ux_becomes_uppercase():
    from extraction import normalize_extraction
    parsed = {"pains": [{"pain": "x", "category": "ux", "severity": 3, "quote": "q"}],
              "post_intent": "share-pain"}
    pains, _ = normalize_extraction(parsed)
    assert pains[0]["category"] == "UX"


def test_normalize_invalid_category_falls_back_to_other():
    from extraction import normalize_extraction
    parsed = {"pains": [{"pain": "x", "category": "made-up-category",
                          "severity": 3, "quote": "q"}],
              "post_intent": "share-pain"}
    pains, _ = normalize_extraction(parsed)
    assert pains[0]["category"] == "other"


def test_normalize_severity_string_coerced_to_int():
    from extraction import normalize_extraction
    parsed = {"pains": [{"pain": "x", "category": "UX", "severity": "4", "quote": "q"}],
              "post_intent": "share-pain"}
    pains, _ = normalize_extraction(parsed)
    assert pains[0]["severity"] == 4
    assert isinstance(pains[0]["severity"], int)


def test_normalize_severity_clamped():
    from extraction import normalize_extraction
    parsed_high = {"pains": [{"pain": "x", "category": "UX", "severity": 99, "quote": "q"}],
                    "post_intent": "share-pain"}
    parsed_low = {"pains": [{"pain": "x", "category": "UX", "severity": 0, "quote": "q"}],
                   "post_intent": "share-pain"}
    assert normalize_extraction(parsed_high)[0][0]["severity"] == 5
    assert normalize_extraction(parsed_low)[0][0]["severity"] == 1


def test_normalize_severity_garbage_defaults_to_three():
    from extraction import normalize_extraction
    parsed = {"pains": [{"pain": "x", "category": "UX", "severity": "high", "quote": "q"}],
              "post_intent": "share-pain"}
    assert normalize_extraction(parsed)[0][0]["severity"] == 3


def test_normalize_invalid_intent_falls_back_to_other():
    from extraction import normalize_extraction
    parsed = {"pains": [], "post_intent": "made-up"}
    _, intent = normalize_extraction(parsed)
    assert intent == "other"


def test_normalize_missing_intent_defaults_to_other():
    from extraction import normalize_extraction
    parsed = {"pains": []}
    _, intent = normalize_extraction(parsed)
    assert intent == "other"


def test_normalize_affected_software_empty_becomes_unspecified():
    from extraction import normalize_extraction
    parsed = {"pains": [{"pain": "x", "category": "UX", "severity": 3, "quote": "q",
                          "affected_software": ""}],
              "post_intent": "share-pain"}
    pains, _ = normalize_extraction(parsed)
    assert pains[0]["affected_software"] == "unspecified"


def test_normalize_product_idea_string_null_becomes_none():
    """LLMs sometimes emit the literal string 'null' instead of JSON null."""
    from extraction import normalize_extraction
    for bad_value in ["null", "", None]:
        parsed = {"pains": [{"pain": "x", "category": "UX", "severity": 3, "quote": "q",
                              "product_idea": bad_value}],
                  "post_intent": "share-pain"}
        pains, _ = normalize_extraction(parsed)
        assert pains[0]["product_idea"] is None, f"failed for value: {bad_value!r}"


def test_normalize_new_fields_string_null_becomes_none():
    """Same coercion applies to the v2 fields."""
    from extraction import normalize_extraction
    for field in ("workaround", "existing_solutions", "wtp_signal"):
        for bad_value in ["null", "", None]:
            parsed = {"pains": [{"pain": "x", "category": "UX", "severity": 3,
                                  "quote": "q", field: bad_value}],
                      "post_intent": "share-pain"}
            pains, _ = normalize_extraction(parsed)
            assert pains[0][field] is None, f"failed for {field}={bad_value!r}"

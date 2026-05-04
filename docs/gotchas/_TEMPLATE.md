# {{Short descriptive title — the error, not the fix}}

**TL;DR:** {{One sentence: what went wrong and the fix, terse. This is what lands in INDEX.md.}}
**Tags:** {{comma, separated, keywords, that, would, surface, this, via, grep}}
**Seen:** {{YYYY-MM-DD}} {{append ×2, ×3 on recurrence — recurrences are a signal the fix didn't persist}}
**Status:** {{active | resolved | deprecated}}

---

## Context

{{What were we trying to do when this error appeared? What was the environment (local, serverless, CI, etc.)? What were the preconditions?}}

## Symptom

{{Exact error message, stack trace excerpt, or observable misbehavior. Paste the literal text so future grep will find it.}}

```
{{error output / logs}}
```

## Root Cause

{{Why it actually happened. Not "a bug" — the underlying reason. If it took research to figure out, link the source(s).}}

## Fix

{{Exact commands, code, or configuration change. Copy-pasteable. Tested.}}

```bash
{{commands}}
```

## Prevention

{{How to not hit this again. Env setup, CI check, automation, convention, or doc update. If the same issue comes back despite this section existing, update the entry and increment Seen count.}}

## Related

- {{Links to related gotchas, decisions, recipes, or research docs. Use relative markdown links: `[label](../decisions/xyz.md)`.}}

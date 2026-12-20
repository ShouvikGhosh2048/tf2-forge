# TF2 Forge — Agent Guidelines

## Pre-Merge Review Rule (`sol-loop` with GPT-6.1 Sol)

- Before merging any code changes (or committing/pushing a feature branch when asked to finalize), run the **`sol-loop`** skill (`.agents/skills/sol-loop/SKILL.md` / `.claude/skills/sol-loop/SKILL.md`) so changes are reviewed by **GPT-6.1 Sol** (`codex` / `gpt-6.1-sol`) via `delegate_task` (`role: "review"`).
- Do not merge until `sol-loop` reaches `VERDICT: APPROVE` with no open `blocker` or `should` findings (or escalate to the user if stuck/out of rounds).
- Skip `sol-loop` only for trivial docs/comment/formatting-only edits or if the user explicitly opts out.

## Verification

Before sending changes to `sol-loop`, run the test suite:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

---
name: agent-commit-attribution
description: >-
  Use whenever creating or amending a git commit so the authoring AI agent/model
  is credited on GitHub via a `Co-authored-by:` trailer.
---

# Agent Commit Attribution

Every `git commit` authored by an AI agent in this repository must credit the authoring model/agent with a GitHub-recognized `Co-authored-by:` trailer at the end of the commit message.

## Required Format

Place the `Co-authored-by:` trailer at the very bottom of the commit message, preceded by a **blank line** so GitHub parses it into the commit's author/co-author badge:

```text
<type>: <concise summary>

<optional body explaining what changed and why>

Reviewed with sol-loop: <N> rounds with GPT-6.1 Sol. Verdict: approved.

Co-authored-by: <Human-Readable Model Name> <<email>>
```

## Choosing Your Name & Email

Always identify **yourself** accurately (never copy another model's name):

| Provider / Agent | Example Trailer |
|---|---|
| Google / Gemini | `Co-authored-by: Gemini 4 Neon <gemini-4-neon@google.com>` |
| Anthropic / Claude | `Co-authored-by: Claude <noreply@anthropic.com>` |
| OpenAI / Codex / GPT | `Co-authored-by: GPT-6.1 Sol <noreply@openai.com>` |
| Other agent / model | `Co-authored-by: <Model Name> <<model-slug>@<provider-domain>>` |

- Use your actual, human-readable model name (e.g., `Gemini 4 Neon`, `Claude Sonnet 4.6`, `GPT-6.1 Sol`).
- Keep the email valid (`<name@domain>`) — GitHub requires the `<...>` email part to parse a `Co-authored-by:` trailer.

## Rules

1. **Always include a blank line** before the trailer block. Without a blank line before `Co-authored-by:`, GitHub will not recognize the co-author.
2. **Place below `sol-loop` notes.** If the commit includes a `Reviewed with sol-loop: ...` line, leave a blank line after it and put `Co-authored-by:` last.
3. **Preserve on `--amend`, don't duplicate.** When amending a commit, keep existing `Co-authored-by:` trailers and avoid adding a duplicate line for yourself.
4. **Multiple contributing agents.** If another agent materially authored part of the committed changes, include one `Co-authored-by:` line per contributing agent (no blank lines between multiple trailers).
5. **Quick check.** After committing, verify the trailer rendered cleanly with `git log -1 --format=%B`.

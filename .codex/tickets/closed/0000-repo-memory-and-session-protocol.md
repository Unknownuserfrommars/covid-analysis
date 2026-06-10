# Ticket 0000: Repository Memory And Session Protocol

Status: closed
Priority: high

## Completed Work

- Added `AGENTS.md` with repository rules, research guardrails, git rules, and session workflow.
- Added `PROJECT_CONTEXT.md` as concise project memory distilled from `THEPROJECT.txt`.
- Added `.gitignore` entries for large source briefs, papers, datasets, generated outputs, caches, and model artifacts.
- Added `.codex` directories for session notes, open tickets, closed tickets, and progress tracking.
- Added `tools/open-session.ps1` to read context, previous notes, open tickets, git status, and suggested next steps.
- Added `tools/close-session.ps1` to write detailed session close notes and report git status.

## Completion Notes

This ticket documents the initial repository operating protocol. Future sessions should begin with `.\tools\open-session.ps1` and end with `.\tools\close-session.ps1`.


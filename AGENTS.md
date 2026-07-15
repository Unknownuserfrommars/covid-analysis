# AGENTS.md

This file is the operating contract for AI agents working in this repository.

## Addressing The User

- End every user-facing response with the word `Dude`.
- If a later user request conflicts with this file, follow the later user request and record the conflict in the session close note.

## Repository Boundary

- Work only inside this repository root: `G:\GenAI`.
- Do not read or write files outside this repository unless the user explicitly gives new permission for a specific path.
- Do not push to any remote unless the user explicitly asks.

## Project Identity

This is a research project, not a trading bot and not financial advice.

Research question:

> Do external shock-related variables improve stock return prediction beyond historical price-based models? Evidence from COVID-19 and pharmaceutical companies.

The project compares stock return prediction models across feature groups:

1. Price-only baseline.
2. Price plus market controls.
3. Price plus market controls plus COVID severity.
4. Price plus market controls plus COVID severity plus event and exposure variables.
5. Optional LSTM only after the baseline pipeline works.

Use `PROJECT_CONTEXT.md` as the concise working context. Use `THEPROJECT.txt` only when more detail is needed.

## Non-Negotiable Research Rules

- Target variable is future return, not raw future price:
  `target_next_5d_return = (Adjusted_Close[t+5] - Adjusted_Close[t]) / Adjusted_Close[t]`.
- Inputs at date `t` must use only information available on or before date `t`.
- Use time-based splits:
  - Train: `2018-01-01` through `2020-12-31`.
  - Validation: `2021-01-01` through `2021-12-31`.
  - Test: `2022-01-01` through `2023-12-31`.
- Do not use random train/test split for time-series modeling.
- Fit scalers, feature selection, and model tuning using training/validation data only.
- Evaluate final performance on the test set only.
- Do not choose event dates based on observed target returns.
- Do not claim the system reliably predicts stocks or gives financial advice.

## Priority Order

Build in this order:

1. Download stock and market data.
2. Download COVID data.
3. Create company exposure table.
4. Create event table.
5. Build price-only features.
6. Build `target_next_5d_return`.
7. Merge market and COVID features.
8. Add event-window and exposure features.
9. Train naive, Lasso, and Random Forest baselines.
10. Compare feature groups.
11. Generate plots and tables.
12. Add LSTM only after the baseline pipeline works.
13. Add optional China, Google Trends, or sentiment extensions only after the main project is complete.

## Context Management

- Before starting work, run `.\tools\open-session.ps1`.
- Read `PROJECT_CONTEXT.md`, current open tickets, latest session note, and git status before deciding what to do.
- Prefer concise project files over re-reading long raw data or large source briefs.
- Keep generated data, downloaded files, model artifacts, and figures out of git unless the user asks to version a specific output.
- When adding a new substantial idea, create a ticket in `.codex\tickets\open`.
- When completing a ticket, move it to `.codex\tickets\closed` and add completion notes.
- At session close, run `.\tools\close-session.ps1 -Summary "<summary>" -NextSteps "<next steps>"`.

## Git Rules

- Keep the local repository clean at the end of each session whenever possible.
- Use small commits with clear messages.
- **Always land changes via a pull request — never push directly to `master`.** Work on a topic branch (e.g. `docs/...`, `feature/...`), push the branch, and open a PR for the repo owner to review and merge. This holds for external collaborators working through deploy keys as well.
- Do not commit large raw data, downloaded datasets, papers, model files, cache folders, or `THEPROJECT.txt`.
- Do not rewrite history or remove user work unless explicitly instructed.
- If work remains unfinished, write it as open tickets before committing.

## Expected Session Workflow

Open session:

1. Run `.\tools\open-session.ps1`.
2. Review suggested next steps.
3. Pick the smallest useful task that follows the priority order.

During session:

1. Keep edits scoped.
2. Update or create tickets as work changes.
3. Record important lessons in notes if they affect future decisions.

Close session:

1. Move completed tickets to `.codex\tickets\closed`.
2. Create tickets for unfinished ideas.
3. Run `git status --short`.
4. Commit intentional tracked changes.
5. Run `.\tools\close-session.ps1` with a useful summary and next steps.
6. Ensure `git status --short` is clean or explain why it is not.


# AGENTS.md

You are working on a personal market analysis platform for Bitcoin, gold and silver. A Claude session plans the work, hands you one small task at a time as a brief, and reviews what you produce.

## Read first

- `PRD.md` says what to build. It wins over every other document.
- `ARCHITECTURE.md` says where code lives and sets the data schema and the signal, hypothesis and registry formats.
- The rules in `CLAUDE.md` apply to you too. Ignore its "Delegation" and "Working pattern" sections; they describe Claude's side of the work.

## Things this project needs that you can't work out from the code

- **Tests come first and count as part of the task.** Write or extend the test, see it fail, then write the code. If the brief gives you test cases or expected numbers, implement them as written and don't weaken them to make code pass.
- **No look-ahead.** Signal, detector and engine code uses only rows with `available_at` at or before the decision time. Every new signal or detector must pass the shared look-ahead test.
- **All data reads go through `DataAccess` with a mode.** Never read curated Parquet directly in package code. Nothing you write may let a dev-mode caller reach holdout outcomes, and no test, fixture or flag may get around the guard.
- **Series types are never mixed.** Spot, tradable, futures and monthly series stay separate; cross-checks only pair like with like after alignment.
- **Raw data is immutable.** Never modify or delete anything under `data/raw/`.
- **Every bar keeps its timestamps:** `bar_start`, `bar_end`, `label_date` and `available_at`; observations keep `period_date` and `available_at`. Don't drop or merge them.
- **Tests never touch the network.** Mock HTTP. Real-source checks are marked `live` and are opt-in.
- **Determinism.** Same inputs give byte-identical outputs. Seed every random process from config; never use the clock inside computations.
- **No new dependencies.** If you think one is needed, stop and say why in your report instead of adding it.
- **No secrets.** Keys come from `.env` via the config module. Never hard-code, log or commit them.
- **Stay inside the brief.** Don't refactor, rename or "tidy" code it doesn't mention. Reuse existing helpers rather than adding parallel ones.

## How to work

- Make reasonable, reversible assumptions rather than stopping, and list them in your report.
- Stop and report instead of guessing when a choice would change behaviour the PRD defines, change what counts as a validated signal, widen the scope, or be hard to undo.
- Run the checks the brief lists. If the sandbox stops you from running one (for example, the network is unavailable), say so. Don't claim it passed.
- Don't commit, push or open pull requests. Leave your changes in the working tree.
- Before you finish, stop any background processes you started and delete temporary files.

## Your final message

Your final message is the only part that is read, so it has to stand on its own. Use these headings:

1. **Done**: what changed, file by file, in a line or two each.
2. **Checks**: each command you ran and whether it passed. Say which ones you could not run, and why.
3. **Assumptions**: every assumption you made.
4. **Blocked or skipped**: anything in the brief you didn't finish, and what stopped you. Write "None" if there was nothing.
5. **Questions**: decisions you need from the reviewer, if any.

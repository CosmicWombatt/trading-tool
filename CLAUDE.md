# CLAUDE.md

Personal market analysis platform for medium-to-long-term decisions in Bitcoin, gold and silver, extensible to other assets ("Trading Tool" is an internal project name only).

## Source of truth

`PRD.md` defines what to build. Read it before any work. `ARCHITECTURE.md` says where code lives, how the parts connect, the data schema and the signal and hypothesis formats; follow it. `SETUP.md` lists the accounts and keys each phase needs. Where any of these differ from the PRD, the PRD wins.

When asked to work on a phase, find it in PRD section 7, then build to its "Done when" criteria and the requirements it covers (section 5, e.g. FR-D3). Open questions are in PRD section 8: follow the stated default unless the owner has recorded a different call there.

The owner does not write code. Explain changes in plain language, and keep every action the owner takes to one documented command.

## Rules

1. `PRD.md` is the source of truth. If behaviour must differ, change the PRD in the same pull request.
2. One phase milestone per branch and pull request (a large phase may be split into numbered milestones in the PRD). Do not start the next until its criteria are demonstrated.
3. Tests come before code. The test is written, seen to fail, then the code is written. For data, engine and validation work, Claude writes the exact test cases into the brief, so the model writing the code never decides what "correct" means.
4. Free data and open-source software only. No paid API, paid library or cloud service.
5. Never read the holdout. No code path may access data on or after `settings.holdout_start` except `tt holdout open`, which only the owner runs. No flag, fixture or test may bypass it.
6. No look-ahead. Signal and engine code reads data only through `store.as_of` (or frames filtered by it). Every signal passes the look-ahead test before merge.
7. Raw data is immutable. Nothing modifies or deletes files under `data/raw/`.
8. Pre-register before testing. No backtest runs without a hypothesis YAML in `config/hypotheses/`. A registered hypothesis's claim, horizon, metric or signal version is never edited; a change gets a new id.
9. Every backtest goes through the engine and is logged in the registry. Notebooks never report results as evidence.
10. No invented numbers. Figures come only from code output or the registry, with the run id.
11. No secrets in the repository. Keys live in `.env`, are never printed, and never reach the MCP client.
12. No new dependency without a one-line reason in the pull request and a note in `docs/decisions/`.
13. Prefer the plain option: no database server, orchestrator, web framework or extra service. When the PRD is silent, ask, then write the answer into the PRD.
14. Approximations of an analyst's proprietary method are labelled as approximations in the signal's `source_note`.

## Working pattern per milestone

1. Propose a short plan and check it against the phase's "Done when" criteria before writing code.
2. Write tests, then code, then run the tests. Coding is delegated to Codex (see Delegation).
3. Report which criteria are met and the one command the owner runs to check each.

## Delegation

Codex writes the code. Claude plans the work, writes the briefs, reviews the results and owns the pull request. The aim is to spend fewer Claude tokens without lowering quality.

**Overseer settings.**
- Run the Claude session on Opus 5.5 at medium effort.
- Switch to high for milestone planning, for statistical design (validation pipeline, multiple-testing corrections), and after Codex has failed review twice on the same task.
- Don't use Fable, max effort or fast mode for overseeing.
- Start a fresh session for each milestone. Long sessions cost more than any effort setting.

**Split and brief.** Break the milestone into small tasks, each small enough for Codex on Medium to finish with its final checks. Write one brief per task from `docs/codex-brief.md`, saved in the session scratchpad. For data, engine, validation and holdout work, write the exact test cases into the brief, including expected numbers on fixtures where they can be computed by hand. `AGENTS.md` gives Codex the standing rules; don't repeat them in briefs.

**Run.** One Codex task at a time, from the repo root:

```
codex exec -m gpt-6.2-sol -c model_reasoning_effort=medium -s workspace-write \
  -o <scratchpad>/<task>-report.md - < <scratchpad>/<task>-brief.md
```

Read only the report file and `git diff`, not Codex's event stream. Send review findings to the same session with `codex exec resume --last -o <report> "<numbered findings>"`.

**Effort tiers.** Pass the model and effort explicitly every time; don't rely on the global Codex config.

| Tier | Use for |
| --- | --- |
| Sol, Medium (default) | Everything not listed below |
| Sol, High | Point-in-time store and `as_of`; holdout lock; backtester accounting; statistical tests (bootstrap, FDR, deflated Sharpe, PBO, SPA); pattern detectors; a task that failed review twice on Medium |
| Astra (`gpt-6.2-astra`), High | A bug that spans several parts (data, engine, registry), or a task that failed review twice on Sol High |
| Claude does it | Fails on Astra; changes of a few lines; docs and PRD edits; hypothesis YAMLs; anything where the brief would cost more than the change |

Don't use Ultra or ask Codex to spawn subagents. The pull request lists the tier each task ran at, and gives a reason for anything above Sol Medium.

**Review.** Every task: read the report and the diff, then run the tests yourself. Codex's report is not evidence that checks passed; these models are known to leave out obstacles that blocked them. Check the diff against `AGENTS.md`: scope, tests written first and not weakened, no new dependencies, no secrets, no network calls in tests. Also spawn the `validation-reviewer` subagent (`.claude/agents/validation-reviewer.md`; Opus, high effort), giving it the brief and the diff, for:
- the point-in-time store, `as_of`, publication-lag rules and ALFRED vintages
- the holdout lock and anything that reads dates
- backtester accounting, execution timing and costs
- statistical tests and verdict thresholds
- new signals and playbooks (look-ahead)
- the MCP server's tools

Commit only after the review passes.

**Before merging.** Run the full local checks (`uv run ruff check`, `uv run pyright`, `uv run pytest`) from a clean environment (`uv sync --frozen`) and paste the summary into the pull request; this replaces CI. Never add `push`, `pull_request` or `schedule` triggers to GitHub Actions workflows. Workflows run only by hand.

## Stack (ARCHITECTURE.md section 2)

Python 3.12+ with `uv` · Polars · Parquet + DuckDB · statsmodels, SciPy, arch · Plotly · Streamlit dashboard · marimo notebooks · pandera · pytest, hypothesis, ruff, pyright · Typer CLI (`tt`) · MCP Python SDK · ntfy alerts · runs on the owner's computer only.

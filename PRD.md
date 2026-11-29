# Trading Tool — Product Requirements

Status: v0.2, approved 2026-11-29. Owner: Shane. Source proposal: "Market Analysis Platform: Assessment & Proposal" (Claude Doc).

## 1. Purpose

A personal, local research and monitoring platform for medium-to-long-term (weeks to years) decisions in Bitcoin, gold and silver, extensible to other assets. It reproduces the methods of analysts the owner follows, tests every method statistically against simple benchmarks, and shows only evidence-backed signals on a dashboard, with push alerts for strong signals.

The owner does not write code. Codex writes the code from briefs; a Claude session plans, writes the tests' specifications, reviews and owns each pull request (see CLAUDE.md). The owner runs single documented commands and reviews results.

## 2. Goals and non-goals

### Goals

- G1. Reliable, reproducible daily data for the core assets, macro and intermarket series, from free sources.
- G2. Encode analyst toolkits ("playbooks") as deterministic, versioned signals.
- G3. Decide, with honest statistics, which signals have predictive value at medium-to-long horizons.
- G4. Monitor current readings of validated signals on a local dashboard; push alerts only for strong signals.
- G5. AI-assisted exploration that cannot bypass validation or fabricate numbers.

### Non-goals

- Intraday data, order execution, broker integration, leverage or derivatives modelling.
- Tax modelling (base currency USD, no tax drag).
- Publishing or redistributing data (free licences are personal use only).
- Remote or cloud hosting (runs on the owner's computer only).

## 3. Constraints

| Constraint | Requirement |
| --- | --- |
| Cost | Zero ongoing cost is a fairly hard limit. Free data sources and open-source software only. |
| Hosting | Owner's computer only. No server, no cloud database. |
| Operation | Every routine action is one command (see ARCHITECTURE.md, CLI). |
| Reproducibility | Every result is regenerable from git commit + data snapshot id + config hash. |
| Base currency | USD. |

## 4. Scope of data

| Group | Series | History from |
| --- | --- | --- |
| Core assets | BTC/USD, gold (XAU/USD), silver (XAG/USD) | BTC 2013-01-01; metals as far back as free sources allow (target 1970s) |
| Added assets | ASX 200 index, AUD/USD | As far back as free sources allow |
| Macro (FRED/ALFRED) | 10y nominal and real yields, 2y yield, breakevens, CPI, Fed funds, Fed balance sheet, M2, trade-weighted dollar, VIX, unemployment | Series start |
| Intermarket | S&P 500, Nasdaq 100, copper, DXY proxy | As available free |
| Positioning | CFTC Commitments of Traders: gold, silver, BTC futures | Series start |
| On-chain (free only) | Market cap, realised cap/price, MVRV, active addresses (Coin Metrics Community or equivalent) | Series start |

Holder-cohort metrics (short/long-term holder cost basis, SOPR by cohort) are in scope only if a free source exists; otherwise they are approximated and flagged, or omitted.

## 5. Functional requirements

### Data (Phase 1)

- FR-D1. One adapter per source; adding a source touches one adapter file plus config.
- FR-D2. Raw downloads are stored unchanged, never overwritten, with fetch time and SHA-256 hash.
- FR-D3. Every curated observation carries `period_date` (what it describes) and `available_at` (when it was knowable). Revised macro series use ALFRED vintages.
- FR-D4. Each core price series has a primary and a cross-check source; disagreement above a configured tolerance is reported.
- FR-D5. Data quality checks: missing days, duplicates, non-positive prices, jumps above a threshold, stale series.
- FR-D6. Assets are defined in config (`instruments.yaml`); adding an asset needs no code change when an existing adapter covers it.
- FR-D7. A data snapshot id identifies the exact curated data used by any run.

### Signals and playbooks (Phases 2–3)

- FR-S1. Every signal implements one interface (ARCHITECTURE.md §5) and declares inputs, parameters, horizon and version.
- FR-S2. Signals must pass an automated look-ahead test (truncation test).
- FR-S3. Playbooks group signals by analyst: Cowen, Check, Severino, Brandt, NorthstarCharts, DonAlt/Camel Finance. Each signal documents the public source it is based on. Proprietary formulas are approximated and labelled as approximations.
- FR-S4. Pattern and level detectors (swing points, support/resistance zones, trendlines, classical patterns) have tolerances tuned once on a labelled sample, then frozen before testing.

### Validation (Phase 2)

- FR-V1. Hypotheses are pre-registered as YAML (signal, asset, horizon, direction, metric) before any test runs.
- FR-V2. A locked holdout (default: 2022-01-01 onward) cannot be read by development runs. Opening it requires an explicit owner command, is logged, and is final per hypothesis.
- FR-V3. Walk-forward evaluation with expanding windows and purged/embargoed splits for overlapping horizons.
- FR-V4. Statistics: stationary block bootstrap CIs, Newey-West errors, permutation tests, effective sample size.
- FR-V5. Multiple-testing control across all logged runs: Benjamini-Hochberg FDR, Deflated Sharpe Ratio, Probability of Backtest Overfitting (CSCV), White's Reality Check or Hansen SPA.
- FR-V6. Benchmarks (default, owner had no preference): buy-and-hold of each asset; equal one-third BTC/gold/silver rebalanced quarterly; 10-month moving-average trend rule; random entries with matched exposure; cash at T-bill rate.
- FR-V7. Simulation realism: signal at close, trade at next bar; costs per asset, stress-tested at 2–3x.
- FR-V8. Every run, pass or fail, is written to the results registry.
- FR-V9. Each playbook gets a scorecard: per-tool verdict, horizons, and full-playbook comparison with benchmarks.

### Monitoring, alerts and reporting (Phase 3)

- FR-M1. Local Streamlit dashboard: current state of validated signals per asset, evidence link for each, regime view, intermarket view, analyst-style charts (log scale, weekly/monthly candles, bands, levels, patterns).
- FR-M2. Signals that have not passed validation may be shown only in a separate, clearly labelled "unvalidated" view.
- FR-M3. Weekly report (HTML or Markdown) summarising changes.
- FR-M4. ntfy push alerts only for strong signals: a validated signal changes state and its historical evidence passed all gates. Max one alert per signal per day; quiet otherwise.

### AI assistant (Phase 4)

- FR-A1. MCP server exposing read and test tools to Claude; no tool can open the holdout or write curated data.
- FR-A2. Every number the assistant reports comes from a logged tool call.
- FR-A3. AI-initiated tests are logged and count toward multiple-testing corrections.
- FR-A4. Interpretive notes (chart reading in an analyst's style) are stored labelled as interpretation.

## 6. Non-functional requirements

- NFR-1. Full daily data refresh completes in under 5 minutes on a normal laptop.
- NFR-2. Tests are written before the code they test. Lint, type and test checks run locally before every commit and merge; GitHub Actions run only by hand.
- NFR-3. No secrets in git. API keys live in a local `.env`.
- NFR-4. Works offline for analysis once data is fetched.
- NFR-5. Plain open formats only (Parquet, DuckDB, YAML, Markdown).

## 7. Phases and acceptance criteria

Each phase is one milestone (one branch and pull request) unless split into numbered milestones here, e.g. 1a, 1b.

### Phase 1 — Data foundation

Starts with a one-day data spike that confirms each free source works as expected; findings update §4 before the full build.

Done when:

- [ ] `tt data update` fetches all Phase 1 series and `tt data check` reports no blocking issues.
- [ ] Running `tt data rebuild` twice from the same raw snapshot produces byte-identical curated data.
- [ ] BTC, gold, silver primary vs cross-check closes agree within tolerance on ≥ 99% of overlapping days, with the exceptions listed.
- [ ] A point-in-time query for a revised macro series returns the vintage value, verified by a test.
- [ ] A notebook shows log-scale price charts for all five assets and key macro series.

### Phase 2 — Validation engine

Done when:

- [ ] Engine reproduces buy-and-hold returns exactly for each asset.
- [ ] On synthetic random-walk data, random signals are judged significant at about the nominal rate (e.g. ~5% at α = 0.05) and the FDR procedure controls false discoveries.
- [ ] A planted signal with known edge on synthetic data is detected.
- [ ] Holdout access from a development run raises an error; unlocking is logged.
- [ ] Results registry records commit, data snapshot id and config hash for every run; any run can be re-executed to the same result.
- [ ] Results for the five benchmarks are reproduced and reported.

### Phase 3 — Playbooks, research round, monitoring

Done when:

- [ ] All playbook signals implemented, each with a look-ahead test and source note.
- [ ] 20–40 pre-registered hypotheses tested; each has a recorded verdict.
- [ ] Owner has reviewed the scorecards and chosen signals to monitor.
- [ ] Dashboard and weekly report run locally; ntfy alerts fire in a test.

### Phase 4 — AI assistant and alerts

Done when:

- [ ] MCP server works from Claude desktop or Claude Code on the owner's computer.
- [ ] A scripted test shows the holdout cannot be opened through MCP.
- [ ] Assistant answers in a sample session cite run ids for every figure.

### Phase 5 — Extensions

Each addition starts from a stated question and goes through the same validation. Candidates: more assets, cross-asset position sizing, regime models.

## 8. Open questions

- Which operating system the owner's computer runs (affects scheduler and setup script).
- Exact free source for ASX 200 and holder-cohort on-chain metrics (resolved in the Phase 1 spike).
- Tolerances for cross-source price checks (proposed default 0.5% on daily close).
- Where Codex runs: on the owner's computer, or in the cloud coding environment (needs the Codex CLI and an OpenAI sign-in there). See SETUP.md.

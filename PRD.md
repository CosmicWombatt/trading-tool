# Trading Tool — Product Requirements

Status: v0.3.14, 2026-12-31 (Phase 4 split into milestones, alert and forward-record rules in §8; Phase 3 complete; Phase 3.3 Methods page rules and owner review in §8; Phase 3.2 criteria met; Phase 3.2 chart and scenario rules in §8; Phase 3.1 evidence thresholds in §8; Phase 3 split into milestones, method definitions in §8; Phase 2.4 verdict rules in §8; Phase 2.3 comparator rules in §8; Phase 2.2 simulator rules in §8; Phase 2.1 holdout rules in §8; Phase 2 split into milestones; Phase 1b.2 timing rules in §8; Phase 1b split into milestones; v0.3 revised after external review of v0.2). Owner: Shane. Source proposal: "Market Analysis Platform: Assessment & Proposal" (Claude Doc).

## 1. Purpose

A personal, local research and monitoring platform for medium-to-long-term (weeks to years) decisions in Bitcoin, gold and silver, extensible to other assets. It lets the owner analyse charts the way the analysts he follows do, records each analysis as a dated, replayable scenario, tests every method against a baseline that fits the claim, and monitors only methods with evidence behind them, with push alerts for strong signals.

The owner does not write code. Codex writes the code from briefs; a Claude session plans, writes the tests' specifications, reviews and owns each pull request (see CLAUDE.md). The owner runs single documented commands and reviews results.

## 2. Goals and non-goals

### Goals

- G1. Reliable, reproducible daily data for the core assets, macro and intermarket series, from free sources whose access and storage rights are verified.
- G2. A chartbook to work in: analyst-style charts, drawn zones and levels, saved scenarios with invalidation, and replay with future bars hidden.
- G3. Encode analyst toolkits ("playbooks") as deterministic, versioned signals where they are mechanical, and as scenario workflows where they are discretionary.
- G4. Decide, with honest statistics and claim-specific baselines, which methods have predictive value, and say "insufficient evidence" when the data cannot tell.
- G5. Monitor current readings of supported methods locally; push alerts only for strong signals.
- G6. AI-assisted exploration that cannot bypass validation or fabricate numbers.

### Non-goals

- Intraday analysis, order execution, broker integration, leverage or derivatives modelling.
- Tax modelling (base currency USD, no tax drag).
- Publishing or redistributing data (free licences are personal use only).
- Remote or cloud hosting (runs on the owner's computer only).
- Automatic Elliott Wave counting. Wave counts are entered by the owner as scenarios and scored on their outcomes.

## 3. Constraints

| Constraint | Requirement |
| --- | --- |
| Cost | Zero ongoing cost is a fairly hard limit. Free data sources and open-source software only. |
| Hosting | Owner's computer only (Windows + WSL). No server, no cloud database. |
| Operation | Every routine action is one command (ARCHITECTURE.md §9). |
| Reproducibility | Every result is regenerable from its run record (ARCHITECTURE.md §7.5). |
| Base currency | USD. |

## 4. Scope of data

### 4.1 Series

| Group | Series | History from |
| --- | --- | --- |
| Core assets | BTC/USD; gold and silver as separately identified series types (§4.2) | BTC 2013-01-01; metals as far back as free sources allow |
| Added assets | ASX 200 index, AUD/USD | As far back as free sources allow |
| Macro (FRED/ALFRED) | 10y nominal and real yields, 2y yield, breakevens, CPI, Fed funds, Fed balance sheet, M2, trade-weighted dollar, VIX, unemployment | Series start |
| Intermarket | S&P 500, Nasdaq 100, copper | As available free |
| Positioning | CFTC Commitments of Traders: gold, silver, BTC futures | Series start |
| On-chain (free only) | Market cap, realised cap/price, MVRV, active addresses | Series start |

### 4.2 Series types are never mixed

Each asset may have several series types, each with its own id, and they are never compared or substituted without an explicit alignment rule:

| Type | Example | Use |
| --- | --- | --- |
| `spot` | XAU/USD daily spot close from a named vendor | Analysis and charts |
| `benchmark` | An auction or fixing price, where a free licensed source exists | Analysis, cross-check of spot |
| `tradable` | GLD, IAU, SLV ETF closes; BTC exchange closes | Simulated fills |
| `futures` | COMEX front-month continuous | Context only unless roll rules are defined |
| `monthly_context` | World Bank Pink Sheet monthly average | Long-run context; never a daily cross-check |

### 4.3 Source acceptance

A source is used for a core series only after the Phase 1 source investigation records, per series: coverage (first date, gaps), unattended download access (no browser verification or login wall), storage rights for local personal use, and a named fallback. A core series with no verified free source is reported to the owner before Phase 1 continues.

Holder-cohort metrics (short- and long-term holder cost basis, cohort SOPR) are used only if a free source passes §4.3. Otherwise any substitute is a separately named series and its hypotheses are separately named; it is never presented as the original metric.

## 5. Functional requirements

### Data (Phase 1)

- FR-D1. One adapter per source; adding a source touches one adapter file plus config.
- FR-D2. Raw downloads are stored unchanged, never overwritten, with fetch time, SHA-256 hash and the request URL with credentials redacted.
- FR-D3. Every observation carries `period_date`, bar start and end timestamps where it is a bar, and `available_at` (when it was knowable). Revised macro series use ALFRED vintages. Release-schedule exceptions (holiday shifts, delayed releases) are honoured.
- FR-D4. Cross-checks compare only like with like: same series type, price type, currency, units and close timestamp, after alignment. A tolerance is applied only where there are at least 250 comparable observations; otherwise the result is "insufficient overlap" and the series is flagged single-source.
- FR-D5. Data quality checks: missing bars vs calendar, duplicates, non-positive prices, jumps above a threshold, stale series.
- FR-D6. Assets and series are defined in config; adding an asset needs no code change when an existing adapter covers it.
- FR-D7. Curated data is published as an atomic snapshot. A failed refresh leaves the last good snapshot in use and shows it as stale with its age.
- FR-D8. The snapshot id covers raw inputs, curation settings (lag rules, calendars, alignment rules) and curation code version.

### Chartbook and scenarios (Phase 1 spike, Phase 3)

- FR-C1. Analyst-style charts: native candles (daily, weekly, monthly) per market convention, log scale, indicator overlays, detected levels and patterns.
- FR-C2. The owner can draw and edit zones, horizontal levels, trendlines, points and time windows on a chart, and save them.
- FR-C3. A scenario record stores: instrument, native timeframe, data snapshot id, chart anchors (type and time/price coordinates), thesis, one primary and any alternate scenarios, each with invalidation condition, target(s) and expiry, author (owner or AI), created time, chart as-of time, and status.
- FR-C4. Scenarios resolve automatically from data after their creation time (invalidated, target hit, expired), and the resolution is recorded with the snapshot used. A scenario drawn on a past chart date is practice: it can be replayed but is never resolved (§8).
- FR-C5. Replay: open any saved scenario at its original snapshot with bars after its as-of time hidden, then step forward bar by bar.
- FR-C6. A scenario can be promoted into a hypothesis family; a set of scenarios of one kind can be scored as a forward record.

### Signals and playbooks (Phases 3–4)

- FR-S1. Every mechanical signal implements one interface (ARCHITECTURE.md §6) and declares inputs, parameters, native timeframe and version. The horizon belongs to the question being tested, so the family file declares it.
- FR-S2. Signals pass an automated look-ahead test.
- FR-S3. Playbooks, each signal documenting its public source; proprietary formulas are approximated and labelled:

| Playbook | Mechanical signals | Discretionary workflow (scenarios) |
| --- | --- | --- |
| Cowen | log regression bands, bull market support band, risk metric (approximation), BTC share of BTC + ETH (a substitute for dominance, §8), cycle position | — |
| Check | realised price, MVRV; cohort cost bases only per §4.3 | — |
| Severino | Bollinger Bands, Ichimoku, log MACD, TD Sequential, monthly-candle states | Elliott Wave counts: primary and alternate counts, each with invalidation level and targets |
| Brandt | classical pattern detection, parabolic advance detection, rule-based exits | Pattern calls with invalidation |
| NorthstarCharts | gold/silver and metals/equities ratios, Fibonacci levels | Long-cycle pattern calls |
| DonAlt | swing points, support/resistance zones, market structure | Level reclaim/loss calls with invalidation |
| Camel Finance | cycle-length statistics from past confirmed lows | Prospective cycle-low windows with confirmation rules (e.g. swing low inside window plus a defined confirmation such as a close back above a moving average within N bars) |

- FR-S4. Detectors (swing points, zones, trendlines, patterns) are tuned once on a labelled sample, then frozen and versioned.

### Validation (Phase 2)

- FR-V1. Data access has three modes with distinct rules (ARCHITECTURE.md §7.1): `dev`, `confirm`, `live`.
- FR-V2. The holdout is a fixed, bounded window: 2022-01-01 to 2025-12-31. Data after it is the forward period.
- FR-V3. Hypotheses are registered as families: one research question, all its variants, the claim type, primary comparator, metric, minimum worthwhile effect, evidence required and minimum sample. A family is locked (hashed) before any holdout result is revealed; confirmation runs every variant once, together, and is final. A question already confirmed cannot use the holdout again; new variants of it can earn only forward evidence.
- FR-V4. Development runs cannot reach holdout outcomes through forward labels, replay, the registry, notebooks using the project API, or MCP. Tests prove each path.
- FR-V5. Gates depend on the claim type (ARCHITECTURE.md §7.3): event, timing window, state filter, or strategy. Strategy claims are judged on comparable net returns or drawdown; other claims against their own baseline.
- FR-V6. Every run is logged, including failures and repeats. Each distinct variant evaluated counts as a trial for multiple-testing corrections.
- FR-V7. Verdicts are `supported`, `not_supported` or `insufficient_evidence`, with the stage that produced them (`dev`, `confirm`, `forward`).
- FR-V8. Simulations record the simulated instrument, decision time, fill time and price type, and the first return earned. Costs are applied per trade and stress-tested at 2–3x.
- FR-V9. Each playbook gets a scorecard of verdicts by claim and stage.

### Monitoring, alerts and reporting (Phases 3–4)

- FR-M1. Local dashboard: chartbook, current state of supported methods per asset with evidence links, open scenarios, regime and intermarket views, data freshness.
- FR-M2. Methods without a `supported` verdict appear only in a clearly labelled "unvalidated" view.
- FR-M3. Weekly report summarising changes and scenario resolutions.
- FR-M4. ntfy push alerts only for strong signals: a locked rule, supported on the holdout or on forward data, changes state in live mode. Support in development alone never alerts. At most one alert per rule per day.
- FR-M5. Live mode logs the state of every variant of every locked family with a timestamp, from its lock onward, building a forward record. A recorded state is never changed.

### AI assistant (Phase 5)

- FR-A1. MCP server with read, dev-mode test and scenario tools; no tool can use confirm mode or write curated data.
- FR-A2. Every number the assistant reports comes from a logged tool call.
- FR-A3. AI-initiated runs are logged and counted as trials.
- FR-A4. AI chart readings are saved as scenarios with author `ai` and scored like any other.

## 6. Non-functional requirements

- NFR-1. Full daily data refresh completes in under 5 minutes on a normal laptop.
- NFR-2. Tests are written before the code they test. Lint, type and test checks run locally before every commit and merge; GitHub Actions run only by hand.
- NFR-3. No secrets in git, logs, manifests or MCP output. API keys live in a local `.env`.
- NFR-4. Works offline for analysis once data is fetched.
- NFR-5. Plain open formats only (Parquet, DuckDB, YAML, Markdown, JSON).

## 7. Phases and acceptance criteria

Each milestone below is one branch and pull request.

### Phase 1 — Data foundation and chartbook spike

**1a. Source investigation.** Done when:

- [ ] `docs/sources.md` records, for every core series (BTC, gold, silver, ASX 200, AUD/USD) and each macro group: candidate sources, coverage, unattended access result, storage rights, chosen primary, fallback, and series type.
- [ ] Each core series has a verified primary, or the gap is reported to the owner with options.

**1b. Data store.** Done when:

- [ ] `tt data update` fetches all Phase 1 series and publishes a snapshot atomically; a forced failure mid-refresh leaves the previous snapshot in use and marked stale.
- [ ] `tt data rebuild` twice from the same raw inputs and curation settings gives byte-identical output and the same snapshot id; changing a lag rule changes the snapshot id.
- [ ] For each core series with a like-for-like cross-check and at least 250 comparable observations, aligned closes agree within tolerance on at least 99% of them, with exceptions listed; others are reported as single-source.
- [ ] Hand-checked fixtures pass: BTC daily and weekly bars over a weekend; a holiday-shortened metals week; a delayed CPI release (ALFRED vintage and `available_at`); a CFTC report shifted by a federal holiday.
- [ ] No stored URL or log contains an API key (test).

1b is delivered as three milestones, each its own branch and pull request. 1b is done when 1b.3 merges and every criterion above holds over the full series set.

**1b.1. Store and BTC.** Project setup, config, raw store and manifest, bar curation, snapshots, quality checks and cross-check, Bitstamp and Coinbase adapters. Done when:

- [ ] `tt data update` fetches the BTC series and publishes a snapshot atomically; a forced failure mid-refresh leaves the previous snapshot in use and marked stale.
- [ ] `tt data rebuild` twice gives byte-identical output and the same snapshot id; changing a lag rule changes the snapshot id.
- [ ] The Bitstamp/Coinbase cross-check, from 2018-01-01, reports the share of aligned closes within tolerance (at least 99% required) with exceptions listed; BTC before 2018 is reported as single-source.
- [ ] Hand-checked fixture passes: BTC daily and weekly bars over a weekend.

**1b.2. Macro and positioning.** FRED/ALFRED adapter (macro, AUD/USD, intermarket series on FRED), CFTC adapter, US federal holiday calendar and release schedules. Done when:

- [ ] `tt data update` also fetches every FRED and CFTC series in §4.1 and publishes them as observations with `available_at`.
- [ ] Hand-checked fixtures pass: a delayed CPI release (ALFRED vintage and `available_at`); a CFTC report shifted by a federal holiday.
- [ ] Rows before a series' first ALFRED vintage carry an estimated `available_at` and are flagged as estimated.
- [ ] No stored URL or log contains an API key (test, through a mocked FRED endpoint).

**1b.3. Metals, ASX 200 and on-chain.** Dukascopy, Yahoo, Coin Metrics and World Bank adapters, exchange holiday calendars. Done when:

- [ ] `tt data update` fetches all Phase 1 series, and the 1b.1 snapshot and rebuild criteria hold over the full set.
- [ ] Hand-checked fixture passes: a holiday-shortened metals week.
- [ ] The cross-check report lists gold, silver and the ASX 200 as single-source.

**1c. Chartbook spike.** Done when:

- [ ] On one instrument, the owner can draw a zone and a level, save a scenario with invalidation, close the app, reopen it, and replay it with later bars hidden.
- [ ] A one-page note in `docs/decisions/` records the charting approach chosen and why.

### Phase 2 — Validation engine

Done when:

- [ ] Data access modes enforce §5 FR-V1 to FR-V4, with a test for each leak path: forward labels crossing into the holdout, replay, registry reads, project-API notebook access and MCP.
- [ ] Engine reproduces buy-and-hold returns exactly for each tradable series, including fill timestamps.
- [ ] On synthetic data, random signals are judged supported at about the nominal rate per claim type, and a planted effect is found.
- [ ] Each claim type's comparator is implemented with a hand-checked example.
- [ ] Every run, failed or repeated, is in the registry, and every successful dev run replays to the same result. Confirm runs are final and are not replayed (§8).

Phase 2 is delivered as four milestones, each its own branch and pull request. Phase 2 is done when 2.4 merges and every criterion above holds.

**2.1. Access modes, families and registry.** `DataAccess` `dev` and `confirm` modes and their guards (FR-V1, FR-V2, FR-V4), family YAMLs and locks, `tt families lock`, `tt confirm`, registry tables and run logging (FR-V3, FR-V6), `tt run replay`. Done when:

- [ ] Each mode enforces ARCHITECTURE.md §7.1, with a test for each leak path: forward labels crossing into the holdout, chartbook replay, registry replay, registry reads, project-API notebook access, and the access an MCP caller gets (the MCP server itself is tested again in Phase 5).
- [ ] A locked family cannot be edited or confirmed twice; `tt confirm` runs only on a locked family, after typed confirmation.
- [ ] Every attempt, failed or repeated, is a registry row; a run from a dirty working tree is recorded but cannot produce a verdict; `tt run replay` of a test run gives identical metrics.

**2.2. Simulator and fills.** Long/flat simulator, fill rule, costs and 2–3x cost stress, trade records (FR-V8, ARCHITECTURE.md §7.4). Done when:

- [ ] The engine reproduces buy-and-hold returns exactly for each tradable series, including fill timestamps, on frozen fixtures.
- [ ] Hand-checked fills: a decision on a Friday, before a holiday and at the boundary of a bar; costs at 1x, 2x and 3x; a spot or index fill flagged `synthetic_fill`.

**2.3. Claim-type comparators.** Event, timing window, state filter, strategy and scenario record comparators and their statistics (FR-V5, ARCHITECTURE.md §7.3). Done when:

- [ ] Each claim type's comparator is implemented with a hand-checked example.

**2.4. Verdicts and synthetic checks.** Multiple-testing correction across families, Deflated Sharpe, verdict rules and stages (FR-V6, FR-V7), walk-forward with purging and embargo, `tt dev run`. Done when:

- [ ] On synthetic data, random signals are judged supported at about the nominal rate per claim type, and a planted effect is found. Measured as in ARCHITECTURE.md §10: at a nominal 5%, no case passes more than 7% of the time in 1,000 simulations, and each planted effect is found in at least half of them. One command prints the rates.
- [ ] `tt dev run <family>` runs every variant through the engine, logs each run and writes verdicts; each successful run replays to the same result. Shown end to end on simulated data; the first real family comes in Phase 3.

### Phase 3 — Three end-to-end examples

Each example produces a saved chart setup, a reproducible replay, and a verdict against its own comparator, through dev and (owner's choice) confirm:

- [x] Weekly range reclaim (DonAlt style, BTC), an event claim.
- [x] Cycle-low window (Camel Finance style), a timing-window claim.
- [x] BTC cost-basis filter (Check style), a state-filter claim, using the actual metric if it passed §4.3, otherwise a separately named substitute.
- [x] Minimal dashboard shows the three, their scenarios and verdicts; the owner confirms the workflow fits how he wants to analyse before Phase 4.

Phase 3 is delivered as three milestones, each its own branch and pull request. All three examples use BTC. Phase 3 is done when 3.3 merges and every criterion above holds. The method definitions are in §8.

**3.1. Methods and first verdicts.** The range reclaim and cost-basis signals, the cycle-window signal and the low detector (FR-S1, FR-S2), and the three family files. Done when:

- [x] Each signal and the detector has hand-worked examples and passes the look-ahead test.
- [x] The synthetic suite, run with the real signals and detector on markets with no effect, stays within the 7% limit of ARCHITECTURE.md §10.
- [x] `tt dev run` gives a dev verdict for every variant of the three families, and `tt run replay` of each run matches.

**3.2. Charts and scenarios.** Signal overlays and time windows on the chart (FR-C1, FR-C2), scenarios started from a signal with its levels filled in, and `tt scenarios resolve` (FR-C4). Done when:

- [x] Each example has a saved chart setup that replays the same way every time.
- [x] `tt scenarios resolve` marks open scenarios as target hit, invalidated or expired, and records the resolving bar and snapshot; practice scenarios are left alone.
- [x] Signal markers dated 2022–2025 are hidden until the signal's family is confirmed, with a test.

**3.3. Minimal dashboard and owner review.** One page with the three methods, their verdicts, scenarios and data age (FR-M1, FR-M2). Done when:

- [x] The page shows all three, with anything not `supported` labelled "unvalidated".
- [x] The owner has worked through all three and confirms the workflow fits, and has chosen which families, if any, to confirm.

### Phase 4 — Remaining playbooks, monitoring and alerts

- [ ] Remaining playbook signals and scenario workflows implemented, each with tests.
- [ ] Hypothesis families registered for the owner's chosen questions; scorecards produced.
- [ ] Full dashboard, weekly report and ntfy alerts working in live mode; forward record logging.

Phase 4 is delivered as six milestones, each its own branch and pull request (owner, 2026-12-31). Phase 4 is done when 4.6 merges and every criterion above holds. Monitoring comes first because the forward record can only earn evidence from the day it starts.

**4.1. Monitoring.** `tt setup`, `tt alerts check`, `tt alerts test`, `tt report weekly`, `tt daily`, the forward record and the daily schedule (FR-M3, FR-M4, FR-M5). Rules in §8 and ARCHITECTURE.md §8.1. Done when:

- [ ] Every variant of a locked family has its state recorded once per signal time after the lock; a second check on the same data adds no states, and a state that later data would change is counted, not overwritten.
- [ ] On simulated data, a rule supported at `confirm` or `forward` sends one message per state change and at most one a day. Rules that are unlocked, unsupported or supported only in dev never send one.
- [ ] The ntfy topic appears in no URL, log, database row or message (test), and `tt alerts test` reaches the owner's phone.
- [ ] `tt report weekly` writes the report for the last complete week; every evaluation figure carries its run id, and unvalidated methods are labelled without their current state.
- [ ] `tt daily` runs the update, scenario resolution, alerts and report in order; a failed step does not stop the others and is shown in the log and the exit code.
- [ ] When Dukascopy refuses, one update makes at most one series wait for it, and later updates leave it alone for three days while still showing it as failing.
- [ ] `tt setup` reports what is missing and prints the Windows schedule command, and the scheduled task has run once on the owner's computer.

**4.2. Indicators.** One shared way to draw a method's lines, states and events, then the Cowen and Severino indicators and the MVRV line (FR-C1, FR-S1, FR-S2, FR-S3). Done when:

- [ ] Each indicator has hand-worked examples and passes the look-ahead test, and its values on 2022–2025 bars are hidden, with a test.
- [ ] The three Phase 3 methods draw, start scenarios and replay exactly as before.

**4.3. Levels and ratios.** DonAlt swing points, zones and market structure; Northstar ratios and Fibonacci levels. Done when:

- [ ] Each signal and detector has hand-worked examples, passes the look-ahead test, and draws on BTC, GLD and SLV where it applies.

**4.4. Patterns and discretionary calls.** Brandt pattern and parabolic detectors and rule-based exits; points and trendlines drawn on the page (FR-C2); Elliott Wave counts; promoting scenarios and scoring them as a forward record (FR-C6). Done when:

- [ ] The pattern detector is tuned once on a pre-2022 sample the owner has reviewed, then frozen (FR-S4).
- [ ] A wave count with a primary and an alternate, each with an invalidation and a target, saves, replays and resolves.
- [ ] Saved scenarios of one kind are scored together, and too few give `insufficient_evidence`.

**4.5. Questions and scorecards.** Family files for the owner's chosen questions, dev runs and a scorecard per playbook (FR-V9). Done when:

- [ ] The questions, thresholds and case counts are approved by the owner before any result is seen.
- [ ] The synthetic suite with the real signals stays within the 7% limit of ARCHITECTURE.md §10.
- [ ] Every variant has a dev verdict and every run replays to the same result.

**4.6. Full dashboard.** Overview, Evidence, Intermarket and Macro, and Unvalidated pages (FR-M1, FR-M2). Done when:

- [ ] Every item in FR-M1 and FR-M2 is shown, and the owner has worked through it and confirms it fits.

### Phase 5 — AI assistant

- [ ] MCP server works from Claude Code in WSL or the Claude desktop app.
- [ ] Tests show MCP cannot use confirm mode or reach holdout outcomes.
- [ ] Assistant answers in a sample session cite run ids; its chart readings are saved as scenarios.

### Phase 6 — Extensions

Each addition starts from a stated question and goes through the same validation.

## 8. Open questions and known limits

- Holdout trade-off: reserving 2022–2025 leaves BTC development data for 2013–2021, about two cycles. Long-horizon confirmations will often end `insufficient_evidence`; the forward record is the cleanest evidence over time.
- The owner has seen 2022–2025 markets. The holdout guards against automated tuning, not against hypotheses inspired by memory of that period; families note when an idea came from recent observation.
- Free daily metals spot sources are thin; Phase 1a may find only tradable ETF series qualify, in which case spot analysis may use ETF-derived series, labelled.
- Phase 1a (2026-11-30, `docs/sources.md`): no free daily source for gold, silver or the ASX 200 passes §4.3. Resolved by the owner 2026-11-30, knowingly accepting the terms risk for personal use: gold and silver spot from Dukascopy (scripted, throttled; manual export of the same Dukascopy data if scripted access is blocked); GLD, SLV and IAU tradable closes and COMEX futures context from Yahoo; ASX 200 from Yahoo `^AXJO`. History and daily updates for one series come from the same vendor. Joining two vendors into one series is a splice: it gets its own series id and a recorded alignment rule.
- The Severino workflow is specified from the review and public material; the owner to confirm it matches how he reads it. The Camel Finance cycle-low method matches (owner, 2026-12-31).
- Cross-check tolerance default 0.5% on aligned closes.
- Phase 1b split into milestones 1b.1–1b.3 (owner, 2026-11-30). Gold and silver daily bar boundaries and the Coin Metrics licence are decided in 1b.3.
- Metals, ASX 200 and on-chain (1b.3, owner 2026-12-07; rules in ARCHITECTURE.md §4.5 and §4.7):
  - Gold and silver spot daily bars are Dukascopy's own UTC days (00:00–24:00 UTC; checked against its hourly candles). Saturday and Sunday candles are folded into the following trading day's bar, so the Sunday-evening open belongs to Monday. Daily closes therefore fall 2–3 hours after the 17:00 New York close used by most charting sites; weekly and monthly bars are nearly identical. Chosen over New York 17:00 days because those need about 550 throttled hourly downloads for the history, against about 50.
  - Metals history starts 2003-01-01. Dukascopy's feed before 2003 behaves like a different source (volume about 100 times larger, closed on US holidays, gaps), so joining it would be a splice; it can be added later as its own series. COMEX futures on Yahoo go back to 2000 but share the instrument's start. (Claude, 2026-12-07; the owner may revisit.)
  - Yahoo bars use each exchange's session in its own time zone: NYSE Arca ETFs 09:30–16:00 New York, COMEX futures 18:00 (previous day)–17:00 New York, ASX 10:00–16:15 Sydney. Yahoo's closes are split-adjusted, not dividend-adjusted; when a download shows a split the adapter fetches the full history again. Dividends stay in the raw files; they are curated when the engine needs total returns (deferred: see the Phase 2.2 rules below).
  - Coin Metrics Community data is used under CC BY-NC 4.0 (stated in its `coinmetrics/data` repository). The API's own terms could not be read (the page now redirects to Talos); the owner accepts that for private, non-commercial use. A value for UTC day D counts as known at 00:00 UTC on D+2 and is flagged estimated; a value that changes in a later download is a correction from its fetch time, as for CFTC. A null value means the metric did not exist that day and is skipped (unlike FRED, where a null is a withdrawal).
  - World Bank Pink Sheet monthly values count as known at the end of the third US federal business day of the following month, flagged estimated (the file updated 2026-12-02 already held November). If a fetch made after the estimated release time, and before the first fetch that contains the month, lacks it, the month's first value is known only from the first fetch that contains it (Claude, 2026-12-07; the owner may revisit). Later changes are corrections from their fetch time.
  - Exchange holiday calendars (NYSE, ASX, spot metals) are explicit date lists. NYSE matches every GLD and SLV trading day 2004–2026; ASX matches `^AXJO` apart from listed special closures and Yahoo data gaps, which are reported as gaps. Spot metals list the weekdays on which Dukascopy had no trading (Good Friday every year since 2013, and some Christmas and New Year days), plus expected Good Fridays; an unlisted closure shows as a missing session. Bars count as known 15 minutes after the end of a Dukascopy day and 60 minutes after the end of a Yahoo session. 15 minutes keeps Friday's metals close inside the Saturday 00:15 UTC comparison cutoff; spot metals stop trading about two hours before the Friday bar ends, but whether a weekday file is final within 15 minutes is not yet verified, so a later file that changes a stored day is to be flagged by a quality check (follow-up). 60 minutes covers late official closes (ASX closing auction, NYSE closing prints, COMEX settlement). Daily jump warnings: gold 7% and silver 12% (exceeded on 4 and 11 days in Dukascopy closes 2003-2025), ASX 200 7% (exceeded on 6 days of `^AXJO` 1992-2026, snapshot 9e588fb5). (Claude, 2026-12-07; the owner may revisit.) Yahoo appends a live-quote row (stamped with the last trade time) that is not a daily bar and is dropped; the day's bar is taken from a later download, so the latest ASX day can arrive one update late. Yahoo's COMEX futures bars often have an open or close outside the day's high-low range (474 gold and 264 silver days in snapshot 9e588fb5), reported as `ohlc` warnings; the cause, possibly a settlement close against traded highs and lows, is not verified, and the futures are context only. COMEX futures on Yahoo sometimes have a thin bar on an NYSE holiday (e.g. 2025-07-04); it is kept as Yahoo publishes it, a known limit of the `settlement` label.
- Macro and positioning timing (1b.2, 2026-11-30; rules in ARCHITECTURE.md §4.5):
  - FRED `available_at` is the end of the ALFRED vintage date in New York. Release times of day can be configured per series, but none are: BLS release times before the 1990s are not verified, and a few hours matter little at these horizons. Daily market series (yields, VIX, indices) therefore lag their market close by about a day; that is the cost of using recorded vintages.
  - Rows dated before a series' first ALFRED vintage get the longest lag seen in the first year of vintages, capped at the date the row first appeared, and are flagged estimated. FRED requests are limited to 2,000 vintages each, so backfills run in windows; daily updates re-read the last 90 days (for monthly series, everything from 1 January six years back, which covers BLS's five-year seasonal revision) and miss revisions older than that.
  - CFTC reports are available at 15:30 ET on the third federal business day after the position date. This matches every documented holiday shift and the 2026 schedule, and is never early under the twice-weekly schedule CFTC plans from late 2026. The 2023 ION incident and the 2025 shutdown use CFTC's published dates; the 2013 and 2018–19 shutdowns use the dates CFTC said the backlog would clear, flagged estimated. Disaggregated history before 2010 counts as available from 2010-05-07, and financial-futures history before December 2010 from 2010-12-03, when each had been backfilled.
  - Only the disaggregated (gold, silver) and financial-futures (BTC) reports are fetched, from 2006 and 2018. The legacy report (gold from 1986) is not used: its pre-1992 schedule was irregular and undocumented.
  - The FRED S&P 500, Nasdaq 100 and AUD/USD series have no cross-check and are reported single-source.
  - ALFRED holds no vintages for the S&P 500 (SP500; FRED has about ten years of closes). Owner decision 2026-12-01: each close counts as known from 00:00 New York on the day after the close, flagged estimated; closes are not revised. The other 15 FRED series have ALFRED vintages.
- BTC cross-check window (owner, 2026-11-30): the first real run (snapshot `be08c789…`) found Bitstamp and Coinbase closes within 0.5% on 92.99% of 4,151 days. The misses are 2015–2017, when the exchanges genuinely traded apart (2017: 61% within). From 2018 the share is 99.69%. The cross-check therefore runs from 2018-01-01 (`curation.yaml` `cross_check.start`); earlier BTC days are single-source.
- Holdout use and results (Phase 2.1, owner 2026-12-09; rules in ARCHITECTURE.md §7.1, §7.2 and §7.5): once `tt confirm` opens the holdout for a family it is used, even if a variant's run fails with an error; the confirmation is final and the error is recorded. To make that unlikely, `tt confirm` starts only when every variant has a successful dev run from a clean working tree on the current family file. Confirm-stage results are never shown to dev-mode readers (development work, Codex, the AI assistant in dev mode); live-mode readers (dashboard, AI in live mode) see them only after the family's confirmation is complete. A bar counts as holdout if any part of it falls inside the holdout (UTC). Confirm runs are not replayed; their recorded metrics are final (Claude, 2026-12-09; kept in 2.4).
- Simulator and fills (Phase 2.2, owner 2026-12-30; rules in ARCHITECTURE.md §7.4):
  - BTC trades fill on Bitstamp closes, not Coinbase: Bitstamp's history starts 2013-01-01, Coinbase's 2015-07-20, and the development period is short.
  - Costs per side are starting assumptions, not measured fees: BTC 25 bps, GLD, IAU and SLV 5 bps, STW 10 bps, stressed at 2x and 3x. The owner may replace them with his actual costs in `settings.yaml`.
  - Cash earns no interest while a strategy is out of the market. This understates strategies that hold cash.
  - ASX 200 strategy tests are deferred. STW pays dividends and trades in AUD; price returns alone would understate buy-and-hold and flatter timing rules. The simulator handles STW price returns, but the strategy comparator (2.3) refuses ASX 200 families until dividends and currency are handled. Yahoo lists no dividends for GLD, IAU or SLV before 2022.
  - BTC exchange closes are typed `spot` in `instruments.yaml` but count as real, tradable fills (§4.2) because they are the exchange's own last trades; other spot and index fills are flagged `synthetic_fill`.
  - `tt confirm` needs dev runs made with the current settings, so costs, delay and fill series cannot change between dev and confirm (Claude, 2026-12-30). A rerun with different costs is not a new trial (owner, 2026-12-30; see the Phase 2.4 rules below).
  - Known limit, half-days: bars are stamped with the normal close (NYSE 16:00, ASX 16:15 local) even when the exchange closes early, so a decision between the early and the stamped close fills at a price already set. Some FRED release times fall in that gap for STW on 24 and 31 December; none was found for NYSE funds before 2022. To be fixed before ASX 200 strategies are allowed.
  - Known limit, missing sessions: a decision before a session missing from the data fills at the next one, unflagged, if that is within 7 days. Before 2022 this affects only STW (four sessions in 2011).
- Claim-type comparators (Phase 2.3, rules in ARCHITECTURE.md §7.3). The owner approved the plan on 2026-12-30, including these points:
  - Drawdown claims are compared with buy-and-hold held at the strategy's own average exposure, because holding cash part of the time always shrinks drawdowns. Example: the price falls 10% twice and a strategy holds only for the first fall. It loses 10% against 19% for buy-and-hold, but holding half the whole time loses 9.75%, so its timing added nothing. The difference from full buy-and-hold is reported as context.
  - Scenarios drawn on a past chart date can be saved and replayed but never enter the scored record, because the owner may remember what happened next. Scoring uses only prices after the scenario was saved. Every scenario is saved after the holdout, so scenario records can earn only `forward` evidence.
  - `tt confirm` also refuses, without using the holdout, when the data does not cover 2022–2025 or when any code was committed after the dev runs (rerun `tt dev run` first). Once open, the snapshot, code version and settings are fixed for all variants, so editing a file meanwhile cannot void a result (Claude, 2026-12-30, from the 2.4 review: missing or partial data could otherwise use up a family for good).
  - The equal one-third BTC/gold/silver benchmark is deferred: the simulator handles one instrument and no Phase 3 example needs it. Multi-asset strategy families are refused until it is built.
  - Outcomes start at the first daily close after the signal is known. If the target and the invalidation are reached on the same day, the case counts as invalidated. A case whose full time limit runs past the data cutoff is dropped, even if it has already resolved. A repeat signal while an earlier case is open is not a new case.
  - 2.3 builds the comparators; the engines are switched on in 2.4 with the verdict rules, so `tt confirm` cannot use the holdout before a verdict is possible.
- Comparator details set by Claude, 2026-12-30 (the owner may revisit): trend is the close against its 200-day average, and volatility is the 60-day figure ranked against its own past; confidence intervals are 95%; p-values are one-sided in the claimed direction; a state filter's independent sample is the smaller of its "on" and "off" counts of non-overlapping outcomes. 2.4 checks on synthetic data that these give about the nominal error rate, and may change them before any real family is locked.
- Known limit, few independent cases: BTC has 469 weekly bars before the holdout, so 26-week outcomes that run their full length fit at most 18 times without overlap, and about 8 times in the holdout. A family asking for 20 independent events can reach that only if many resolve early. Horizons and minimum samples are set with this in mind before a family is locked (Phase 3).
- Known limit, drawdown claims are judged strictly (2.3): moving in and out of the market is bumpier than holding the same average amount throughout, so a strategy that trades at random scores slightly worse than its constant-exposure comparator, not equal to it (about 1.8 points of drawdown on average in a test of 100 random strategies over 160 days of driftless 1% daily moves, seed 42 in `tests/validate/test_strategy.py`; about 13 points over 1,500 days of 3.5% daily moves in the 2.3 review). This can hide a real effect; it does not flatter a strategy. In the review, all-in/all-out strategies with perfect 20-day foresight passed at 5% in only 63% of runs, and moderately skilled ones in 23%. Measured in the 2.4 simulated-market suite (1,000 runs per case, nominal 5%): random strategies passed 0–0.7% of the time and perfect 20-day foresight 58–60%, against 99.9% for the Sharpe claim. So a pass is strong evidence and a failure is weak evidence against a strategy. The owner saw these rates and confirmed the strict test (2026-12-30, final).
- Timing-window baseline changed during 2.3 (Claude, 2026-12-30; the owner may revisit). The approved plan compared a window with every same-width window inside a fixed range. The review found that a window with no information, always placed early in the range, beat that baseline on random prices in up to 99.8% of runs. A window is now compared with the same window issued at every other date. The result is stricter, and a real cycle is still found.
- Known limit, state filters built from price (2.3): on random prices, "above its long average, so lower returns follow" passes 12–16% of the time at a nominal 5%. 2.4 corrects this (next entry); no state-filter family is locked until the correction is built and passes the synthetic checks.
- Verdicts and synthetic checks (Phase 2.4, plan approved by the owner 2026-12-30; rules in ARCHITECTURE.md §7.3, §7.5, §7.6 and §10):
  - A result is `supported` only when four things hold: the corrected p-value is within the family's limit, the interval lies above zero, the effect is at least the family's minimum, and there are enough independent cases.
  - The correction for testing many ideas counts every variant ever tried, dev and confirm separately. In confirm, a variant that failed or did not run counts as a miss. Confirm verdicts are frozen when issued, so an early family is corrected for fewer tests than a later one.
  - No family may set its corrected p-value limit looser than 0.10.
  - Rerunning with different costs, execution delay or seed is not a new trial (owner). These settings apply to every family at once, every run stays logged, and the latest clean run sets the verdict. Known limit: lowering costs can turn a fail into a pass without a penalty.
  - Changing anything else about what is tested in an unlocked family (parameters, signal version, outcome, horizon, comparator or start date) is a new trial. Known limit: a family without a declared start uses the first bar of the current data, so its window can move when earlier history is loaded or `history_start` changes, and that is not counted as a new trial. The run's start, snapshot and settings hash show it; declare `start` in any family that will be locked. Until 2.4 only a parameter change counted, so trying several horizons would have gone uncounted (Claude, 2026-12-30).
  - The Deflated Sharpe ratio is reported beside strategy verdicts and is not a requirement, because the correction already counts every variant. It asks whether a strategy's Sharpe ratio is above zero after so many tries, not whether it beats buy-and-hold. The SPA test is dropped for the same reason.
  - State filters: the p-value now comes from many price histories in which the signal cannot predict anything. For a signal built only from price, the direction of each day's move is flipped at random and the signal recomputed. A signal that mixes price with other data (e.g. price against an on-chain cost basis) cannot be recomputed that way, so its states are held fixed, the price history is shuffled in blocks and its p-value is doubled. In the planning prototype (2,000 simulated histories of BTC length, 4 to 26 week forward returns, nominal 5%) false positives for "lower returns follow" fell from 9–17% to 4–5% for states built from price and from 11–19% to 3–5% for states against a cost basis; states unrelated to price fell from 6–11% to 5%. The prototype shuffled blocks of 20 days for every signal; the simulated suite showed that this hid real effects in short signals and let drawdown claims pass too often, so the method above replaced it (ARCHITECTURE.md §7.3). Known limit: a supported drawdown claim for a state may reflect only that falling prices raise volatility; it is a statement about risk, not evidence that returns can be predicted. The synthetic suite's rates replace the prototype's figures. The cost, in the prototype, was less power: a planted effect at 26 weeks was found 41% of the time instead of 53%, and 26% with doubling.
- Known limits, price data for comparators (found in the 2.3 review): `ASX200.spot.yahoo` has no daily highs and lows from 1992 to 1999 and on 63 days in 2000 (high equals low), so target and invalidation tests there would see closes only; such ASX 200 families should start in 2001 or later. Spot gold and silver comparisons fail with a missing-data error until the Dukascopy history is fully downloaded; GLD, IAU and SLV work.
- Phase 3 methods (plan and definitions approved by the owner 2026-12-30, before any result was seen). Five variants in total, because each extra one makes passing harder. Changing a definition after a run is a new trial.
  - Weekly range reclaim (F0003, event): BTC closes a week below the lowest low of the previous 6 or 8 weeks (two variants), then closes a week back above that low within 8 weeks. The target is the highest high of those 6 or 8 weeks, the invalidation is the low of the reclaim week, and the limit is 13 weeks. If BTC breaks down again before reclaiming, the newest range replaces the old one and the 8 weeks start again. This replaces the illustrative settings in the ARCHITECTURE.md §7.2 example, which is updated in 3.1.
  - Cycle-low window (F0002, timing window): on daily BTC bars, a low is a day whose low is the lowest of the 15 days before and the 15 days after it, so it is known 15 days later. If two days share the same low, the earlier one counts. When a low is confirmed, the window for the next one is the middle half (25th to 75th percentile) or the middle 70% (15th to 85th) of past cycle lengths (two variants). The detector is fixed by this definition, not tuned on a labelled sample as FR-S4 describes for tuned detectors.
  - Cost-basis filter (F0001, state filter): a weekly BTC close above the realised price, against below it, with the claim that returns over the next 4 weeks are higher (one variant). The realised price is derived exactly from Coin Metrics data (`realised_price_derived`), so it is the actual metric under §4.3. Short-term-holder cost basis has no free history before late 2022 and is not used. A 155-day volume-weighted average price could stand in later, as a separately named approximation in its own family.
  - Evidence thresholds (owner, 2026-12-30, before the first run). F0001: an effect of at least 5 percentage points of 4-week return and 15 independent cases. F0002: 10 points of capture rate and 20 cases. F0003: 10 points of hit rate and 10 cases. All three: corrected p-value at most 0.10, interval above zero, 2,000 draws, start date 2013-01-01.
  - Cycle window settings (owner, 2026-12-30): windows start once 10 past cycle lengths are known. The next low is looked for 1 to 90 days after the last one is confirmed, and must itself be confirmed within 15 days. A window reaching past day 90 is cut there, so an unusual one cannot fail a run; the latest window end in dev is day 67.
- Known limit, few cases in Phase 3 (planning counts on snapshot `f83e1bac`, dev period only, without looking at outcomes; the final code may count slightly differently). Range reclaims: 14 (6 weeks) and 11 (8 weeks), of which at most 13 and 10 can be used, because the first falls before a volatility state exists; overlaps may remove more. So `insufficient_evidence` is the likely verdict. Cycle lows: 60, leaving about 50 windows. Cost basis: 64 of 469 weeks closed below it, nearly all in 2014–15 and 2018–19, giving about 19 separate 4-week periods. Phase 3 proves the workflow; it is not expected to settle these questions.
- Cycle-low fairness check (planning simulation, 400 random price histories, nominal 5%): windows from the middle half of past cycle lengths, issued at each confirmed low, passed 1.8–3.7% of the time for lows defined by 10, 15 or 20 days each side. The random prices also produced 15-day lows about as often as real BTC, so evenly spaced lows alone are not evidence of a cycle. The middle-70% variant was not simulated then; the next entry covers both with the real code.
- Phase 3 methods on simulated markets (3.1, real signals and detector, 1,000 runs per case, seed 20261230, nominal 5%, two kinds of market with no effect). Passes by luck: range reclaim 1.7–2.1%, cycle-low window 3.5–5.0%, cost basis 0.5–1.1%, all within the 7% limit. Large planted effects were found 86%, 100% and 87% of the time. Known limits: with no effect present the cycle-low test still shows about +2 points of capture rate on average, so a real effect of that size should be read as nothing; and the cost-basis test is strict, so a failure there is weak evidence against the method.
- Confirming Phase 3 families: only a family that dev supports is worth confirming, since each question can use the holdout once. By the dev rate, four years would hold only about 5 range reclaims, below F0003's minimum of 10, so it probably cannot be confirmed on the holdout; its evidence would have to come from the forward period. The minimum is not lowered to avoid this (owner, 2026-12-30).
- Charts and scenarios (Phase 3.2, plan approved by the owner 2026-12-30; rules in ARCHITECTURE.md §5):
  - Starting a scenario from a signal fills in its drawings, levels and expiry, and the owner can change them before saving. Range reclaim supplies both the target and the invalidation. The other two methods make no claim about a price target, so the owner types it (owner).
  - Cycle low: invalidated by a daily close below the last confirmed cycle low, and it expires 15 daily bars after the window ends, so a low on the window's last day can still be confirmed. Cost basis: invalidated by a weekly close back across the realised price, fixed at its value when the scenario is drawn, and it expires after 4 weeks (owner).
  - A scenario drawn on a past chart date is labelled "practice, replay only" and is never resolved, because the owner may already know what happened. It was already barred from the scored record (Phase 2.3 above) (owner).
  - Resolution uses only prices from after the save. The day of the save counts only by its close, because its high or low may have come earlier. If the target and the invalidation are reached on the same day, the scenario is invalidated. A recorded result is final, even if later data revises the bar (approved with the plan).
  - A scenario is refused when its target and invalidation are not on opposite sides of the price (approved with the plan).
  - If a day is missing from the data before the bar that would decide a scenario, it stays open and the command says so, because a final result must not rest on a gap (Claude; the owner may revisit).
  - The chosen expiry day now counts in full. Until 3.2 an expiry was stored one microsecond before midnight, so that day's own bar, which ends at midnight, was left out (Claude).
  - Anything a method shows on a bar in 2022–2025 is hidden until its family is confirmed: event markers, state shading, the realised price line and past cycle lows. Price bars stay visible. A window or level issued before 2022 may run into 2022, because it was known beforehand. A cycle low of December 2025 stays hidden even when it was confirmed in 2026, so for that window the owner types the invalidation (Claude).
  - Known limit: a cycle-low scenario is resolved on its prices, not on whether the next low fell inside the window. That claim is tested by F0002.
  - Known limit: signals issued from 2026 onward are computed from all earlier prices, so a cycle window uses cycle lengths from 2022–2025 and a January 2026 range reclaim uses late-2025 highs and lows. The 2022–2025 items themselves stay hidden.
  - Known limit, gold and silver: method overlays are built for BTC. Before a gold or silver family gets one, two things need handling: a spot daily bar that starts on a Monday also holds the weekend, so a window starting there would be drawn up to two days late, and a signal on the first weekly bar (2002-12-30) falls before the calendar starts and would stop the overlay.
  - Trendlines and points still cannot be drawn on the page (FR-C2); they come when a method needs them.
- Methods page (Phase 3.3, plan approved by the owner 2026-12-31; rules in ARCHITECTURE.md §8):
  - It is a third view beside Draw and Replay in the same app, which still opens on Draw. Switching views keeps an unsaved scenario form. Separate pages can come with the full dashboard in Phase 4.
  - A variant with a `supported` verdict is listed under "Supported"; every other variant, including one never run, is under "Unvalidated". One method can therefore appear in both. A verdict counts only for the variant's current definition, as on the chart.
  - The page does not show what an unvalidated method says today. Its signals stay on the chart, labelled. The current state of supported methods (FR-M1) comes in Phase 4, because none is supported yet.
  - Data age is shown twice: for the whole snapshot, by the existing stale rule, and for each method's own data. A failed gold or silver download makes the snapshot stale without affecting the BTC methods, and the page has to make that difference visible.
- Phase 3 owner review (owner, 2026-12-31): the workflow fits. No family is confirmed, because development supports none of the five variants. F0001, F0002 and F0003 stay unlocked and none has used the 2022–2025 holdout.
- Phase 4 decisions (owner, 2026-12-31; rules in ARCHITECTURE.md §8.1):
  - Only rules supported on the holdout or on forward data can alert. Dev support is weaker, because that is the data the methods were developed on. The latest verdict at the most advanced stage decides, so a rule that dev supported and the holdout did not is silent. No rule is supported yet, so there will be no alerts at first.
  - F0001, F0002 and F0003 are locked once 4.1 is merged. This freezes their definitions so forward evidence can count, and does not use the holdout.
  - New indicators are hidden on 2022–2025 bars until a family that uses them is confirmed, like the Phase 3 methods. The cost is a gap in lines such as Bollinger Bands over those years.
  - Total crypto market cap has no known free source, so Cowen's dominance is replaced by a separately named BTC share of BTC + ETH, from Coin Metrics market caps (ETH from 2015-08-08). MVRV above 1 is the same condition as price above realised price, which F0001 tests, so MVRV is a chart line and not a new question.
  - Gold and silver methods use GLD and SLV while the Dukascopy history is incomplete.
  - Log regression bands are drawn only. Testing them needs parameters fitted by walk-forward (ARCHITECTURE.md §7.6), which is connected only if the owner chooses that question.
  - Proposed questions for 4.5, one variant each, to be approved then: BTC above the bull market support band; TD Sequential weekly setups on BTC; log MACD on BTC; higher highs and higher lows on GLD; a falling gold/silver ratio for SLV; pattern breakouts on GLD; Brandt-style exits on GLD. With the 5 variants already tested, a lone real effect would need a p-value of about 0.008 to pass.
- Monitoring rules (Phase 4.1; Claude, 2026-12-31, the owner may revisit):
  - A state is recorded only when every input was downloaded at or after the signal time and holds the data due by then (daily bars of the last 7 days, or 35 for a monthly signal, and the newest on-chain day), because a recorded state is final and must not rest on data that had not arrived. A gap that is never filled leaves that one signal time out of the record. An older gap does not hold a state back; if filling it would change a recorded state, the check counts it. Until then the rule waits and the check says so.
  - Nothing is recorded or sent from uncommitted code. The next clean check catches up, and each state keeps both its signal time and the time it was recorded.
  - "One alert a day" counts UTC days. A change held back by that limit is sent the next day if it still holds.
  - The daily run is at 00:30 UTC (10:30 in Brisbane), after the BTC day and week close. If the computer is off, Windows runs it when it is next on.
  - `tt daily` is one command for the schedule, because chaining commands with `&&` would let one failure stop the rest. Failures are shown in its log and the report, never pushed to the phone (FR-M4).
  - If it is unclear whether a message arrived, nothing more is sent for that rule that day; it may be repeated the next day.
  - Open point: any change in a strategy's weight counts as a change of state, however small. A minimum change is set before the first strategy family is locked.
  - Forward verdicts are not computed in 4.1: there is nothing to score yet. Scoring scenarios comes in 4.4; scoring the other claim types waits until a locked rule has enough forward cases to meet its minimum.
  - Known limit: Dukascopy still refused on 2026-12-30 after a three-week gap, so pausing keeps the daily update fast but may not complete the metals history.
- Phase order and Phase 2 split (owner, 2026-12-09): Phase 1c is built before Phase 2. Phase 2 is split into milestones 2.1–2.4 (§7).
- Resolved 2026-11-29: development and running happen locally on Windows, in WSL (Ubuntu) via VS Code; Codex and Claude Code run there.
- Chartbook as-of time (Phase 1c, owner 2026-12-09): every scenario stores a chart as-of time, the moment the chart is cut off at. It defaults to the latest bar; the owner may choose a past date to study history. The chart and replay show only bars published by then (`available_at` at or before the as-of time), so an unfinished bar never shows its final close. As-of times inside the holdout (2022-01-01 to 2025-12-31) are refused, so no scenario is drawn on holdout data; replay of an earlier scenario may step into the holdout for viewing, and scoring rules for that come in Phases 2 and 3.

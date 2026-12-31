# Trading Tool — Architecture

Status: v0.3.8, 2026-12-31 (Phase 3.3 Methods page in §8; Phase 3.2 overlays, scenarios from signals and resolution in §5; Phase 3.1 range reclaim example in §7.2; Phase 2.4 signal interface in §6.1, state-filter p-value in §7.3, trials in §7.5, verdicts and walk-forward in §7.6, synthetic suite in §10; Phase 2.1 access boundaries, family checks and registry rules in §7; session bars, folding and source releases in §4.5 and §4.7; observations and release rules in §4.5; Phase 1b design calls in §4; v0.3 revised after external review of v0.2). Read with PRD.md. Phases 1–3 are specified in detail; later phases are outlined and will be refined when reached.

## 1. Overview

One Python package (`tt`) with a CLI, run on the owner's computer. Data flows one way:

```
free sources → adapters → raw files (immutable) → curated snapshots (atomic, point-in-time)
            → data access (dev | confirm | live)
            → chartbook + scenarios, signals / playbooks → validation engine → registry
            → dashboard, weekly report, ntfy alerts, MCP server (Claude)
```

Every read of curated data goes through a data-access object that carries a mode. The validation engine is the only path from a method to anything the owner sees as evidence.

## 2. Stack

| Concern | Choice |
| --- | --- |
| Language | Python 3.12+ |
| Environment | `uv` with committed `uv.lock` |
| Dataframes | Polars (pandas only where a library needs it) |
| Storage | Parquet snapshots + DuckDB (`data/tt.duckdb` for registry and scenarios) |
| Statistics | NumPy, SciPy, statsmodels, arch (`docs/decisions/0005`) |
| Charts | Plotly; drawing by box selection plus an edit form (§5.4, `docs/decisions/0004`) |
| Dashboard | Streamlit |
| Notebooks | marimo |
| Validation of data frames | pandera |
| Config files | PyYAML (`docs/decisions/0003`) |
| HTTP client | httpx; tests use its built-in mock transport (`docs/decisions/0003`) |
| Quality | pytest, hypothesis (property tests), ruff, pyright |
| CLI | Typer |
| AI access | MCP Python SDK |
| Alerts | ntfy over HTTPS |

No other runtime dependency is added without a note in `docs/decisions/`.

## 3. Repository layout

```
trading-tool/
├── PRD.md, ARCHITECTURE.md, SETUP.md
├── CLAUDE.md                 # rules + delegation process for Claude
├── AGENTS.md                 # standing rules for Codex
├── README.md                 # owner-facing: the commands
├── .claude/agents/           # validation-reviewer subagent
├── pyproject.toml, uv.lock
├── .env.example
├── config/
│   ├── instruments.yaml      # assets, series types, sources, calendars, fill instruments
│   ├── curation.yaml         # lag rules, release exceptions, alignment rules, quality and cross-check thresholds (part of snapshot id)
│   ├── calendars/            # explicit holiday date lists per calendar (part of snapshot id)
│   ├── settings.yaml         # holdout window, tolerances, costs, verdict thresholds
│   └── families/             # one YAML per hypothesis family
├── docs/
│   ├── codex-brief.md
│   ├── decisions/
│   └── sources.md            # Phase 1a output: per-series source investigation
├── src/tt/
│   ├── cli.py, config.py
│   ├── sources/              # one adapter per source
│   ├── store/                # raw files, manifest, curation, snapshots
│   ├── access/               # DataAccess modes and guards
│   ├── quality/              # checks, aligned cross-checks
│   ├── calendar.py           # native bars, comparison frame, release schedules
│   ├── chartbook/            # chart building, anchors, scenarios, replay
│   ├── signals/              # interface + generic indicators
│   ├── playbooks/            # cowen, check, severino, brandt, northstar, donalt, camel
│   ├── detect/               # swing points, zones, trendlines, patterns
│   ├── engine/               # simulator, fills, costs, benchmarks
│   ├── validate/             # claim types, comparators, inference, corrections
│   ├── registry/
│   ├── report/, dashboard/, alerts/, mcp/
├── notebooks/
├── tests/                    # mirrors src/tt; tests/fixtures/handchecked/, tests/synthetic/
└── data/                     # gitignored
    ├── raw/
    ├── curated/snapshots/<snapshot_id>/
    ├── curated/CURRENT       # name of the live snapshot
    └── tt.duckdb
```

## 4. Data layer (Phase 1)

### 4.1 Source investigation (Phase 1a)

Before any adapter is built for a core series, `docs/sources.md` records for each candidate: coverage (first date, gaps), unattended access (a scripted request from WSL returns data, not a browser check or login page), storage rights (licence allows local storage for personal use), price type and close time, and a fallback. Candidates to evaluate include Bitstamp, Coinbase, Binance (BTC); Stooq, Tiingo (spot/forex and ETFs), Yahoo Finance, futures continuations (metals); FRED `DEXUSAL` (AUD/USD); Stooq, Yahoo, ASX-listed ETFs (ASX 200); World Bank Pink Sheet (monthly context). Results, including rejected candidates and the open metals and ASX 200 gap, are in `docs/sources.md`; the `tiingo` source in the example below is illustrative only (Tiingo's free tier forbids storage).

### 4.2 Instruments and series types

```yaml
# config/instruments.yaml  (illustrative; filled from Phase 1a results)
instruments:
  BTC:
    calendar: 24x7
    native_bars: { daily: "00:00–24:00 UTC", weekly: "Mon 00:00 UTC – Mon 00:00 UTC" }
    history_start: 2013-01-01
    series:
      BTC.spot.bitstamp:   { type: spot, source: bitstamp, price: close, ccy: USD }
      BTC.spot.coinbase:   { type: spot, source: coinbase, price: close, ccy: USD }
    cross_check: [[BTC.spot.bitstamp, BTC.spot.coinbase]]
    fill_series: BTC.spot.bitstamp
  XAU:
    calendar: metals          # closed weekends and listed holidays
    native_bars: { daily: "vendor close, recorded as UTC timestamp", weekly: "Friday close" }
    series:
      XAU.spot.<vendor>:     { type: spot, units: troy_oz, ccy: USD }
      XAU.tradable.GLD:      { type: tradable, source: tiingo, close: "16:00 America/New_York" }
      XAU.monthly.worldbank: { type: monthly_context, price: monthly_average }
    cross_check: []           # only like-for-like pairs; filled after Phase 1a
    fill_series: XAU.tradable.GLD
    fill_fallback: { before: 2004-11-18, series: XAU.spot.<vendor>, flag: synthetic_fill }
```

Series of different types are never compared, substituted or forward-filled into each other.

### 4.3 Adapter interface

```python
class SourceAdapter(Protocol):
    name: str
    def fetch(self, series: Series | ObservationSeries, start: date | None, end: date) -> Iterable[RawPayload]: ...
    def parse(self, content: bytes, name: str = "") -> pl.DataFrame: ...
```

Each adapter lives in `src/tt/sources/<name>.py` and exposes `ADAPTER`; the source name in config selects the module, so adding a source touches one file plus config (FR-D1). Adapters yield or return one payload per successful data response. Parsers are pure and receive the raw filename. Rate limits, retries and credential redaction live in a shared HTTP helper. HTML responses are fetch failures for data requests. `expect="html"` is reserved for pages that link to downloadable data. Those pages are never stored.

### 4.4 Raw files and manifest

`data/raw/{source}/{series_id}/{fetched_at_utc}.{ext}`, stored as received and never modified. `raw_manifest` row: source, series_id, fetched_at, sha256, bytes, `request_url_redacted` (query parameters such as `api_key`, `token`, `key` replaced with `***`), status. Raw keys are never written anywhere; a test fetches through a mocked FRED endpoint and greps the manifest and logs for the key.

The manifest is the `raw_manifest` table in `data/tt.duckdb`. Only successful payloads are written under `data/raw/`; a failed fetch is a manifest row with status `error` and no file. Curation reads the raw files found on disk for the configured series, so a rebuild needs no network and no manifest.

### 4.5 Curated schema

`bars` (price series):

| Column | Meaning |
| --- | --- |
| series_id | e.g. `BTC.spot.coinbase` |
| timeframe | `1d`, `1w`, `1M` (native) |
| bar_start, bar_end | UTC timestamps of the bar's interval |
| label_date | the date a chart shows for the bar (market convention) |
| open, high, low, close, volume | |
| available_at | UTC time the completed bar is knowable (bar_end + source delay) |
| quality | `ok`, `low`, `single_source`, `cross_check_fail` |

Each bar series has a session (`timezone`, `open`, `close`; close `24:00` is midnight at the end of the day; open at or after close means the session opens the previous evening, as COMEX 18:00–17:00 New York) and a holiday calendar, both set on the instrument and overridable per series in `instruments.yaml`. A calendar lists its trading weekdays (default Monday–Friday) and holidays; an *expected session* is a listed weekday that is not a holiday. A parser's `bar_start` is the vendor's timestamp for the row. Its trading date (`label_date`) is its date in the session time zone, or the next date when the session opens the previous evening and the stamp is at or after the open. The stamp must lie between that session's open and one hour after its close (Yahoo stamps the newest ASX bar 16:25 against a 16:15 close); a stamp outside that window fails the build. For a 00:00–24:00 session the stamp must be exactly the session start. A daily bar's `bar_start` and `bar_end` are the session's open and close on its trading date, converted to UTC.

A series with `weekend: fold` (Dukascopy spot metals) merges each row whose trading date is not an expected session into the next row: earliest open, highest high, lowest low, the receiving row's close, date and `bar_end`, summed volume, and the earliest `bar_start`. Rows with no later row yet are held back.

Curated bars are completed bars only: a bar whose `available_at` (`bar_end` + the source's delay) is after the fetch time of the payload it came from is dropped, because a vendor may publish the official close late (Yahoo's delayed ASX feed after the closing auction); the delay must cover that lag. Weekly (ISO week of `label_date`) and monthly bars are built from the series' own daily bars. An aggregate's `bar_start` is the earlier of the period's first expected session's open and its earliest daily `bar_start`; its `bar_end` is the later of the last expected session's close and its latest daily `bar_end`. It exists only once a daily bar with `bar_end` at or after the aggregate's `bar_end` exists, and its `available_at` is the latest of that bar's `available_at` and every included daily bar's (normally the period's last session, but later when that session is missing). An aggregate missing a bar for any expected session has quality `low`. A later fetch that changes an existing bar is treated as a correction, not a new vintage: the bar keeps its original `available_at`. This is safe for the exchange sources used now, which are not known to revise past candles; a source that does must use the `observations` vintage model instead. Dukascopy finality within its 15-minute delay is not yet verified: a quality check that flags a later file changing a stored day is a follow-up (PRD §8). Weekly bars are labelled with their first day, monthly bars with the first of the month. When several raw files cover the same bar or observation, the one with the latest `fetched_at` wins.

`observations` (non-bar series, configured under `observations:` in `instruments.yaml`), one row per vintage:

| Column | Meaning |
| --- | --- |
| series_id | e.g. `US.macro.CPIAUCSL`, `XAU.positioning.cftc` |
| field | `value` for FRED and World Bank series; the curated field name for CFTC and Coin Metrics (e.g. `managed_money_long`, `mvrv`) |
| period_date | the date the source gives the observation (FRED `date`; CFTC position date) |
| period_end | last day the period covers: `period_date` for daily and weekly series, the month's last day for monthly |
| vintage | date this value became current: the ALFRED vintage date (FRED), the release date (first values from release rules: CFTC, Coin Metrics, World Bank) or the fetch date or the day after the first value's vintage, whichever is later (their corrections) |
| value | Float64; null means the source withdrew the value in this vintage (FRED `.`) |
| available_at | UTC time the vintage is knowable |
| estimated | true when `available_at` is an estimate or a conservative bound rather than a recorded release |
| quality | `ok`, or `single_source` for price-type series (`spot`, `tradable`, `benchmark`, `futures`) with no cross-check |

Vintages are built per (series_id, field, period_date) by ordering every row from every raw file by its vintage and dropping a row whose value equals the previous row's value (null equals null). A point-in-time reader takes the latest vintage with `available_at` at or before its decision time.

`available_at` comes from `config/curation.yaml` (`releases`), with times local to `America/New_York` converted to UTC:

- **Bars:** per-source delay (e.g. BTC daily: bar_end + 5 min).
- **FRED/ALFRED:** each row's ALFRED `realtime_start` is its vintage. FRED reports a realtime start no earlier than the requested window's start, so a row repeated from an earlier window collapses into its first vintage. `available_at` = vintage date at the series' configured release time, or 00:00 on the next day when no time is configured. An observation is *pre-vintage* when its `period_date` is before the series' first vintage date (the earliest `realtime_start` across all its rows). The first vintage row of a pre-vintage observation gets `available_at = min(first seen date, period_end + L days)` at the release time, `estimated = true`, where "first seen" is the observation's earliest `realtime_start` and L is the longest `first seen − period_end` (days) among observations that are not pre-vintage, whose earliest row has a value, and that were first seen within `early_window_days` of the first vintage date (if there are none, L is not used and `available_at` is the first seen date). Later vintages of the same observation use their own vintage date. L per series is written to `quality.json`. A series marked `alfred: false` (the S&P 500, which ALFRED does not hold) is fetched as current values only, with no `realtime_start`/`realtime_end`; every observation counts as pre-vintage with L = 0, so its first row is available at 00:00 New York on the day after `period_end` (or its first seen date, if earlier) and is estimated. `quality.json` notes `alfred: false` for it. Finally, no FRED row is available before 00:00 New York on the day after its `period_end`: a computed `available_at` earlier than that is raised to it and the row is marked estimated (ALFRED dates some rows before their period ends, e.g. VIXCLS values for Monday holidays carry the previous Friday's vintage).
- **CFTC:** the first value of a report is available at `time` on the `business_days_after`-th day after the position date that is a weekday and not in the configured holiday calendar. An `exact` override replaces that date; a `not_before` override or dataset backfill raises it to at least that date and sets `estimated`. A position date after the calendar's `through` date fails the build. A value that changes in a later fetch is a correction and a new vintage: `vintage` = the later of that payload's fetch date (UTC) and the day after the first value's vintage, so a correction never shares or precedes the first value's vintage; `available_at` = the later of the release time and the payload's `fetched_at`; `estimated` only when the release time was estimated and is not earlier than `fetched_at`. When several fetches give a correction the same vintage, the latest fetch wins and an intermediate value from that day is dropped (no look-ahead, but that value's brief window is lost). `missing_fields` lists a configured field only when no payload supplies it for that position date. Values differing only in a later fetch are corrections the source made; the first value seen keeps its release time even if the source had corrected it before our first fetch.
- **Coin Metrics** (on-chain, PRD §8): a value for UTC day D is available at 00:00 UTC on D+1 plus `releases.coinmetrics.delay_hours` (24, so 00:00 UTC on D+2), `estimated`; its vintage is that UTC date. A row for a day that had not ended (00:00 UTC on D+1) when its payload was fetched is ignored. Corrections, vintages and `missing_fields` follow the CFTC rule above, with UTC dates. `realised_cap_derived` (`CapMrktCurUSD / CapMVRVCur`) and `realised_price_derived` (that divided by `SplyCur`) are computed by the parser from the same API row, only when all inputs are present and the divisor is non-zero.
- **World Bank Pink Sheet** (`monthly_context`, PRD §8): a month's first value is available at 00:00 New York on the day after the `business_days_after`-th (3) US federal business day after the month's end, `estimated`; its vintage is that business day. If a fetch made after the estimated release time, and before the first fetch that contains the month, lacks it, the month's first value is known only from the first fetch that contains it (Claude, 2026-12-07; the owner may revisit). Corrections follow the CFTC rule.

### 4.6 Snapshots

A refresh fetches, builds into `data/curated/_staging/<id>/`, runs quality checks, then publishes by writing the new id to a temp file and renaming it over `data/curated/CURRENT` (atomic on one filesystem).

- **A source that fails to fetch does not stop the refresh.** The failure is logged, the snapshot is built from the raw files already on disk, and that series is reported stale.
- **A failure in build or a blocking check stops publication.** `CURRENT` is unchanged and the staging directory is removed.
- **Blocking checks:** schema violations, duplicate bars or observations, non-positive prices, bars with `bar_end` after the payload's fetch time. Everything else (gaps, jumps, stale series, cross-check exceptions) is a warning and sets the `quality` column.
- **Stale:** each refresh attempt is a row in `snapshot_log` in `data/tt.duckdb`, committed as `started` before the build and updated to `ok` or `error` at the end (interrupts included). `tt data status` and the dashboard show the live snapshot's id and data age (time since the newest raw `fetched_at` among its inputs), and mark it stale when the latest attempt is not `ok` (failed, interrupted or still running), when no `ok` row matches the live id, when any series' latest fetch failed, or when the data age exceeds `settings.stale_after_hours`.
- **Config:** a build reads config from disk itself, hashing the files before and after; if they changed during the build it fails.
- **Durability:** snapshot files and directories are fsynced before `CURRENT` is swapped.

`snapshot_id = sha256(canonical JSON of: the sorted list of raw files as (source, series_id, file name, sha256), so fetch times count, content hashes of instruments.yaml, curation.yaml and every file in config/calendars/, curation code version)`. A config content hash is the sha256 of the parsed YAML as canonical JSON (sorted keys, no whitespace), so comments and key order do not change it. The curation code version is the sha256 over sorted (path, content) pairs of every `.py` file in `src/tt/sources/`, `src/tt/store/`, `src/tt/quality/`, plus `src/tt/config.py` and `src/tt/calendar.py`, together with the installed Polars version (which affects curation and is written into Parquet files). Changing a lag rule, alignment rule or curation code therefore changes the id. A snapshot directory holds no build time or other clock value, so rebuilding from the same inputs gives byte-identical files; publish times live in `snapshot_log`. Snapshots referenced by any run or scenario are never deleted.

### 4.7 Calendars and time alignment

- **Native bars** follow each market's convention and drive analyst-style charts: BTC daily 00:00–24:00 UTC, BTC weekly Monday 00:00 UTC to Monday 00:00 UTC; Dukascopy spot metals on UTC days with weekend candles folded into the next session; NYSE Arca ETFs 09:30–16:00 New York; COMEX futures (Yahoo) 18:00–17:00 New York; ASX 10:00–16:15 Sydney (PRD §8).
- **Comparison frame** for cross-asset work uses one cutoff, Saturday 00:15 UTC. Each series contributes its last bar with `available_at` at or before the cutoff. This includes BTC's Friday daily bar (available 00:05 UTC Saturday) and Friday closes of metals and US ETFs.
- Missing bars (holidays) are not forward-filled in native data. In the comparison frame the last available value is carried and flagged `carried`.
- Hand-checked fixtures in `tests/fixtures/handchecked/`: BTC daily and weekly bars over a weekend; a holiday-shortened metals week (e.g. Good Friday); a delayed CPI release (vintage and `available_at`); a CFTC report moved by a federal holiday.

### 4.8 Quality checks and cross-checks

`tt data check`: gaps vs calendar, duplicates, non-positive prices, moves above a per-asset threshold, staleness, and aligned cross-checks. A cross-check pair must match series type, price type, currency and units; closes are joined on `bar_end` after converting to UTC. With fewer than `curation.cross_check.min_overlap` (default 250) joined observations the result is `insufficient_overlap` and the series is marked `single_source`. Otherwise the share of observations within `curation.cross_check.close_pct` (default 0.5%) is reported, with exceptions listed. Only days on or after `curation.cross_check.start` (if set) are compared; earlier days are `single_source`. Exit code is non-zero on blocking issues.

## 5. Chartbook and scenarios

### 5.1 Charts

Native candles (1d, 1w, 1M), log or linear scale, overlays from signals and detectors, drawn anchors, and the data snapshot shown in the corner.

**Signal overlays (Phase 3.2).** The chart offers one overlay per family variant whose outcome series and timeframe match the chart. An overlay is computed from the variant's registered signal, using only rows with `available_at` at or before the chart's cutoff. The cutoff is the as-of time or, in replay, the `available_at` of the last revealed bar if that is later. Overlay code reads levels the signal's output does not carry (the realised price, the cycle low's price) from the same inputs; it never changes a signal's output, because that would be a new version and a new trial.

| Signal | Shows |
| --- | --- |
| `donalt.range_reclaim` | a marker on the reclaim bar; its `range_high` and `reclaim_bar_low` as levels from that bar to the family's `max_bars` |
| `camel.cycle_low_window` | confirmed cycle lows; each window as a time band from the start of bar `window_from` to the end of bar `window_to`, counted from the issuing bar |
| `check.realised_price_filter` | the realised price each weekly bar was compared with, as a line; shading for above and below |

Future bar dates come from the series' calendar. Each overlay is labelled with its verdict and stage, or "unvalidated" when it has no `supported` verdict. The verdict used is the latest one of the most advanced stage (forward, confirm, dev), and it counts only if its run tested the variant's current definition (`trial_sha256`).

**Holdout.** An overlay item is hidden when the bar it is drawn on is a holdout bar (§7.1) or its `available_at` falls in the holdout. For a cycle low this applies to both the low's own bar and its confirmation. Items issued before the holdout may extend into it. Hidden items are absent from the figure, the signal list and any count. They appear only when the family's confirmation is complete and the signal and params shown are those of a variant in its locked file. The filter lives in `access/`, so every caller gets it; an unreadable registry means hidden.

### 5.2 Scenario record (DuckDB `scenarios`, `scenario_branches`, `anchors`)

| Field | Meaning |
| --- | --- |
| scenario_id, created_at, author (`owner`/`ai`) | |
| instrument, series_id, timeframe | what the chart showed |
| snapshot_id | data the author was looking at |
| as_of | UTC time the chart was cut off at: only bars with `available_at <= as_of` were shown. Defaults to the latest bar's `available_at`; may be a past time, but never inside the holdout window (refused on save) |
| method | e.g. `donalt.range_reclaim`, `severino.elliott`, `camel.cycle_low` |
| thesis | free text |
| anchors | list of {anchor_id, type (`zone`, `level`, `trendline`, `point`, `window`), coordinates as (UTC time, price) pairs or time ranges, label} |
| branches | primary plus alternates, each: label, invalidation (condition on close/high/low vs a price or anchor, timeframe), targets (price or anchor), expiry (UTC time) |
| status | per branch `open`, then `invalidated`, `target_hit` or `expired`; the scenario is `open` until every branch has resolved, then `resolved` |
| promoted_family | family id if promoted |

A target or invalidation may refer to a level, point or zone. A new scenario that uses a window or trendline as one is refused, because its price is not a fixed number and it could be neither resolved nor scored. All of a branch's targets must lie on the opposite side of the price from its invalidation, where the price is the last visible close and zones count by the edges in §7.3. An expiry chosen as a date is stored as the end of that UTC day (00:00 UTC on the next day), so a bar ending then counts.

**Started from a signal (Phase 3.2).** The page lists the visible signals up to the chart's as-of time. Choosing one fills in the form; the owner can edit everything before saving. If the signal's expiry has passed, the as-of date moves back to the day the signal was issued, which makes the scenario practice (§5.3).

| Signal | Drawings | Target | Invalidation | Expiry |
| --- | --- | --- | --- | --- |
| `donalt.range_reclaim` | both levels | `range_high` | daily low below `reclaim_bar_low` | end of weekly bar `max_bars` after the reclaim bar |
| `camel.cycle_low_window` | the window; the last confirmed low as a level | typed by the owner | daily close below that low (typed by the owner if the low is hidden) | `confirm_within_bars` daily bars after the window ends |
| `check.realised_price_filter` | the realised price the latest visible weekly bar was compared with, as a level | typed by the owner | weekly close back across it: below when the state is above, above when it is below | end of weekly bar `max_bars` after that bar |

`method` is the signal's `name@version`. Table `scenario_signals` (scenario_id, family_id, variant_id, signal, params, signal_at) keeps what was shown, so replay does not depend on a family file that may change later.

### 5.3 Resolution and replay

**Resolution (Phase 3.2).** `tt scenarios resolve` evaluates every open branch, primary and alternate, against bars ending after the scenario's `created_at` (PRD FR-C4) from the current snapshot, in `live` mode through `outcome_bars`. The level and touch rules are those of the scenario record (§7.3), from shared code, so the two cannot disagree on a scenario that the record can score:

- Practice scenarios are skipped: those whose own snapshot holds a bar of their series and timeframe with `available_at` after `as_of`, the same test the scenario record uses.
- The first daily bar ending after `created_at` counts by its close only: at or beyond the target is a hit, beyond a high or low invalidation level is invalidated. An invalidation on the close needs a close of its own timeframe. The scenario record drops such a case as not enterable; resolution records it.
- Later daily bars count by high and low. The nearest target decides and is touched when reached exactly; an invalidation needs a strict break. An invalidation on a high or low uses bars of its timeframe that start at or after that first close. One on a longer timeframe takes effect at that bar's `bar_end`.
- Both on the same day is `invalidated`. Neither by the last daily bar ending at or before the expiry is `expired`, recorded once the snapshot holds a daily bar ending at or after the expiry.
- A session missing from the calendar before the deciding bar, a level on a trendline, or a target on the wrong side of the invalidation (possible in scenarios saved before 3.2) leaves the branch open, with the reason printed.

Results go in `scenario_resolutions` (scenario_id, branch_position, outcome, timeframe, bar_start, bar_end, price, snapshot_id, resolved_at; one row per branch), written in the same transaction as the branch status. A resolved branch is never evaluated again, so a second run changes nothing. The scenario's own status becomes `resolved` when no branch is open.

**Replay.** Replay loads the scenario's own snapshot through `DataAccess` pinned to that snapshot id, shows only bars with `available_at <= as_of`, and reveals the next bar (in `bar_start` order) per step. Phase 1c replay runs in `live` mode; Phase 2.1 adds the dev-mode guard for replay. A scenario started from a signal also replays its overlay, recomputed on its own snapshot with the saved signal version and params, so newer data or an edited family file changes nothing. If the code no longer has that signal version, replay shows the bars and drawings and says the overlay is unavailable. Elliott Wave counts and other discretionary calls are scenarios: the platform scores their invalidation and target outcomes against a base rate (§7.3) but does not count waves.

### 5.4 Drawing persistence (Phase 1c spike)

Streamlit's Plotly chart returns selection events, not shapes drawn with Plotly's drawing tools, so drawing persistence is proven first. Options, in order of preference:

1. Streamlit + Plotly, creating anchors from click and box-selection events plus a small edit form.
2. A minimal Streamlit custom component wrapping Plotly that returns `relayout` shape events.
3. A custom component wrapping TradingView Lightweight Charts (Apache-2.0) with a simple drawing layer.

The spike's acceptance test is in PRD §7 Phase 1c. Phase 1c chose option 1 (`docs/decisions/0004-chartbook-drawing.md`): a box selection plus an edit form becomes a zone or a level (and, from Phase 3.2, a time window with editable dates); code in `src/tt/chartbook/` (`replay.py`, `scenarios.py`, `chart.py`) and the page in `src/tt/dashboard/`.

## 6. Signals and playbooks

### 6.1 Signal interface

```python
@dataclass(frozen=True)
class SignalSpec:
    name: str              # "cowen.bmsb"
    version: str           # bump on any logic change
    inputs: list[str]      # series ids
    timeframe: str         # native timeframe it runs on
    params: dict
    kind: Literal["score", "state", "event", "window"]
    price_link: Literal["recompute", "linked", "none"]   # default "linked"; see below
    source_note: str       # public source; "approximation" if so

class Signal(Protocol):
    spec: SignalSpec
    def compute(self, data: Mapping[str, pl.DataFrame]) -> pl.DataFrame: ...
    # data: one frame per input series id; result columns: available_at, value
```

Output at time t depends only on rows with `available_at <= t`. `event` signals add one column per price level a family may name as target or invalidation (e.g. `range_high`); `window` signals add `window_from` and `window_to`, in bars after the issue time (§7.3). For `event`, `state` and `window` signals `value` is boolean (an event or window row counts only when it is true; a null state is undefined); a strategy's `value` is its target weight.

A price input is that series' bars in the signal's timeframe; any other input is its observations. Signals and detectors are registered by `name@version`, the form a family file uses; an unknown name fails the run and stops `tt confirm` before the holdout opens. A detector returns the turns §7.3 needs (`bar_end`, `confirmed_at`).

`price_link` tells the state-filter test (§7.3) how the signal depends on the price it is judged on:

- `recompute`: its only input is the bars of the family's outcome series, so it can be recomputed on a resampled price history. Refused if it has any other input.
- `linked`: everything else, including on-chain metrics that contain price. This is the default because it is the strictest.
- `none`: no input contains or is derived from the price. The reason goes in `source_note`. Refused for price series and on-chain data of the same instrument.

### 6.2 Look-ahead test (mandatory per signal)

For random times t, compute on data truncated at t and compare to the full-history output at t. Any difference fails. The times include every input's publication times and the moment before each, because a signal with rare events leaks only then. One parametrised pytest runs over every registered signal and detector.

### 6.3 Playbooks

Per PRD FR-S3. Modules: `cowen.py`, `check.py`, `severino.py` (indicators; Elliott Wave via scenarios), `brandt.py`, `northstar.py`, `donalt.py` (swing points, zones, structure, range reclaim events), `camel.py` (cycle-length statistics, prospective window generator, confirmation rules). A substitute for an unavailable metric gets its own name (e.g. `check.sth_cost_basis_proxy`).

### 6.4 Detectors

Swing points (zigzag with ATR threshold), zones (clustered swing prices), trendlines (through swing points with touch tolerance), patterns (rule-based templates). Tuned once on a labelled sample in `tests/fixtures/patterns/`, then frozen with a version.

## 7. Validation engine (Phase 2)

### 7.1 Data access modes

```python
access = DataAccess(mode="dev" | "confirm" | "live", data_root, snapshot_id=None, grant=None, family_id=None)
```

| Mode | Signals and charts may read | Outcomes (forward labels, fills, returns, scenario resolution) may use | Who |
| --- | --- | --- | --- |
| `dev` | data with `available_at < holdout.start` | only bars with `bar_end <= holdout.start`; an observation at t with horizon h is usable only if t + h <= holdout.start | owner, Codex tests, MCP |
| `confirm` | data up to `holdout.end` | holdout window, for one locked family, once | owner only, via `tt confirm <family>` |
| `live` | all data | forward period only (after `holdout.end`, or after a rule's registration for the forward record); never holdout outcomes for unconfirmed families | dashboard, alerts, scenario resolution, MCP |

Phase 1b ships `DataAccess` with `live` mode only, used by `tt data check` (quality checks evaluate no outcomes); `dev` and `confirm` and their guards arrive in Phase 2.

`holdout.start = 2022-01-01`, `holdout.end = 2025-12-31` in `settings.yaml`; changing either is a decision note and invalidates nothing already confirmed. The guard lives in `access/`, below every caller; engine, registry replay, chartbook replay and MCP all construct a `DataAccess`. Notebooks that read Parquet files directly bypass the guard, which is why notebooks never produce evidence.

Boundaries (Phase 2.1). `holdout.start` is 2022-01-01 00:00 UTC and the holdout ends at 2026-01-01 00:00 UTC (the end of `holdout.end`). A bar is a holdout bar if any part of `[bar_start, bar_end)` falls inside the holdout, so a weekly bar from 2021-12-27 to 2022-01-03 is a holdout bar. Reads (`bars`, `observations`) are cut by `available_at`: dev `< holdout.start`, confirm `< holdout end`, live unrestricted. Outcomes are read only through `outcome_bars(series_id, timeframe, after, until)`, which returns bars with `after < bar_end <= until` and raises `HoldoutError` instead of truncating: dev needs `until <= holdout.start`; confirm needs `until <=` the holdout end; live refuses any window holding a holdout bar unless `family_id` names a family whose confirmation is complete. `quality()` is live only, because its issue list names holdout dates and jumps.

Confirm mode needs a `ConfirmGrant`, which only `tt confirm` issues through its private `_open_holdout` helper. `DataAccess` checks the grant against the registry: its holdout event exists, matches the grant id and the locked family's hash, and the family's confirmation is not yet complete; after `tt confirm` finishes, the grant no longer opens anything. The grant carries a random secret of which the registry stores only the hash, so it cannot be rebuilt from the database; a confirm run must cover the whole holdout and runs once per variant. Live mode's `family_id` is to be set by the engine from the family being evaluated, never chosen by a caller (Phase 4, when live evaluation arrives; from Phase 3.2 the overlay filter of §5.1 sets it from the family being shown). `access_for(initiator, mode, ...)` is the entry point for callers that are not the owner: initiators `codex` and `ai` (MCP) get dev or live only. The holdout dates come from the repository's `config/settings.yaml`; no argument, environment variable or fixture overrides them.

Leak-path tests (Phase 2.1, `tests/access/test_leak_paths.py`): forward labels near both boundaries; chartbook replay in dev and scenario-resolution outcome reads in live; `tt run replay` of a dev run; registry reads of confirm results; project-API access as a notebook would use it; the access an MCP caller gets. 2.4 adds walk-forward splits (§7.6), and Phase 5 adds MCP tool calls.

### 7.2 Hypothesis families

```yaml
# config/families/F0003-donalt-weekly-range-reclaim.yaml
id: F0003
question: "Does a weekly close back inside a broken range predict continuation to the range high?"
claim_type: event
instrument: BTC
timeframe: 1w
signal: donalt.range_reclaim@1
variants:                       # every variant to be evaluated, fixed up front
  - { id: v1, params: { range_weeks: 6, reclaim_within_weeks: 8 } }
  - { id: v2, params: { range_weeks: 8, reclaim_within_weeks: 8 } }
outcome: { kind: target_before_invalidation, series: BTC.spot.bitstamp, direction: up, target: range_high, invalidation: reclaim_bar_low, max_bars: 13 }
comparator: { kind: matched_random_events, match_on: [trend_state, vol_tercile], draws: 2000 }
minimum_worthwhile_effect: 0.10      # hit-rate difference
evidence_required: { q_value_max: 0.10, effect_ci_excludes: 0, min_independent_events: 10 }
inspiration: "DonAlt's published level-reclaim method, not a particular 2022-2025 market move (owner, 2026-12-30)"   # disclosed per PRD §8
registered_at: 2026-12-30
start: 2013-01-01
```

`tt families lock F0003` stores the file's SHA-256 (of its exact bytes) in the registry. Nothing can stop a file being edited on disk, so every command that uses a family (dev runs, replay, confirm) compares the file with its lock and refuses a locked family whose file changed: a change is a new family. Required fields: `id` (`F` and four digits, matching the file name prefix), `question`, `claim_type` (one of §7.3), `instrument`, `timeframe`, `signal`, `variants` (at least one, unique ids), `outcome`, `comparator` (with `kind`; both are detailed per claim type in §7.3), `minimum_worthwhile_effect`, `evidence_required` (with `q_value_max`, `effect_ci_excludes`, `min_independent_events`) and `registered_at`; `inspiration`, `supersedes` and `start` are optional. `start` is the first date of the dev window (default: the date of the outcome series' first daily bar). `effect_ci_excludes` must be 0 or more. `q_value_max` may not exceed the cap in `settings.yaml` (`verdicts.q_value_max`, 0.10); a family above it cannot be locked or run. Unknown keys are refused.

`tt confirm F0003` checks, before anything touches the holdout: the family is locked and its file unchanged; no family linked to it through `supersedes` (in either direction) has opened the holdout; the working tree is clean; an engine exists for its claim type and its signal (and detector) is registered; every variant has a successful dev run from a clean tree on the current file, the current commit and the current `config_hash`, so neither the signal's code nor costs, delay or fill series can change between dev and confirm (a replay does not count, because it keeps the original seed and snapshot); and the live snapshot covers the holdout. Coverage is checked for the outcome series at `1d` and at the family's timeframe, and for every signal input. Bars must reach both edges of the holdout with no gap longer than 10 days at `1d`, 14 at `1w` and 45 at `1M`. Every field of an observation series must have a value available before the holdout starts, and its last value inside it must be within 10 days of its end, or within three times the usual spacing of that field's release times if that is longer; gaps inside are allowed, since releases do get suspended. The check reports dates only, never values, and a refusal uses nothing. Code committed while the command waits for the typed id is also refused, because the running process still holds the older code. It then asks the owner to type the family id, records a holdout event (one per family, ever), runs every variant once in confirm mode on one snapshot, commit and configuration, all fixed when the holdout opens (snapshot updates wait, and a file edited meanwhile cannot void a run), then writes the verdicts (§7.6) and marks the family confirmed in one step. The holdout counts as used once the event is recorded: a variant that fails is recorded as an error and the confirmation is still final; if the command dies part way, running it again finishes the confirmation without running anything (owner, 2026-12-09), and writes verdicts for the variants whose runs had succeeded. It reports saved attempts and identifies any variants that did not run. A family that declares `supersedes: F0003` can only earn `forward` evidence.

### 7.3 Claim types and comparators

| Claim type | Example | Outcome | Comparator | Main statistic |
| --- | --- | --- | --- | --- |
| `event` | breakout, reversal, level reclaim | target before invalidation, or forward return over N bars, after each event | the same outcome after matched random dates (same instrument, trend state, volatility tercile) | difference in hit rate or mean outcome; permutation p-value |
| `timing_window` | cycle-low window | the confirmed low falls inside the window | the same window issued at every other date (same instrument, span and detector) | capture rate vs baseline; exact p-value |
| `state_filter` | price above cost basis, above band | forward return or drawdown over N bars while in state | the complement state (primary) and the unconditional distribution (reported) | difference in means with stationary-bootstrap CI; p-value from resampled price histories; Newey-West errors reported |
| `strategy` | trade rules with sizing | net returns and drawdown after costs | buy-and-hold of the same fill series; for drawdown, at the strategy's average exposure | Sharpe or drawdown difference with stationary-bootstrap CI and p-value; Deflated Sharpe over the family's trials reported (§7.6) |
| `scenario_record` | Elliott counts, discretionary calls | target hit vs invalidated for the primary branch | base rate of the same target/invalidation distances from matched random start points | hit-rate difference; reported only with at least `min_independent_events` |

Comparators live in `src/tt/validate/` and are pure functions of guarded data, the signal's output, the family and the seed. Phase 2.3 builds them; 2.4 registers the runners together with the verdict rules, so until then `tt confirm` refuses every family. A runner reads the signal's inputs through the run's `DataAccess`, computes the signal and calls the comparator.

**Common rules (Phase 2.3).**

- **Window.** A comparison covers `(start, until]` in UTC; in dev `until` is at most `holdout.start`. Outcome prices come only from `DataAccess.outcome_bars`.
- **Entry.** A case is decided at the signal's `available_at` and entered at the close the fill rule in §7.4 gives, including the execution delay and the 7-day limit. Costs apply to `strategy` claims only.
- **Horizon.** `max_bars` counts bars of the family's timeframe whose `bar_end` is after the entry close. The deadline is the `bar_end` of the last of them. The path in between is read on daily bars.
- **Unfinished cases.** A case is used only if its full horizon ends at or before `until`. Otherwise it is dropped even if it has already resolved, because keeping early finishers would bias the result.
- **Overlap.** Cases are taken in time order. A signal that fires before the previous case has ended is not a new case. A target/invalidation case ends when it resolves or at its deadline; a forward-return case ends at its deadline. `n_independent` is the number of cases kept, unless stated otherwise below.
- **Sign.** The effect is signed so that a positive value supports the claim.
- **Uncertainty.** Confidence intervals are two-sided 95% percentile intervals. P-values are one-sided in the claimed direction. A p-value from `draws` random draws or resamples is (1 + number at least as extreme as observed) / (1 + draws). Random numbers come only from the run's seed. A resample on which the statistic is undefined (e.g. no "on" days) counts as extreme for the p-value and is left out of the interval; when more than 5% are undefined there is no interval and the p-value is 1.
- **Counts.** Every run reports how many cases were used and how many were dropped, by reason (unfinished, overlapping, not enterable, no match). No case is dropped silently. With no usable case there is no effect or interval, `n_independent` is 0 and the p-value is 1; the run still succeeds.

**Target before invalidation.** For direction `up` the target is above the entry close and the invalidation below it; `down` is the mirror image. If the entry close is already at or beyond either level the case is not enterable and is dropped, which is known at entry. Checking starts with the first daily bar after the entry bar. An event's target and invalidation are touched by the daily high or low. Both on one daily bar counts as invalidated. Neither by the deadline counts as a miss.

**Matching.** Both states use daily closes of the outcome series with `available_at` at or before the decision time. `trend_state` is `up` when the latest close is above the mean of the last 200 closes, otherwise `down`. `vol_tercile` ranks the standard deviation of the last 60 daily log returns among all its own values so far, itself included: `low` when the share of values at or below it is at most 1/3, `high` when above 2/3, otherwise `mid`; it needs at least 250 values. The pool is every bar of the family's timeframe in the window, decided at its `available_at`, that has both states and a full horizon. Event dates stay in the pool. A case with no state, or with fewer than 20 pool dates in its cell, is dropped as `no match`.

**Event.** Each case is compared with all pool dates in its cell. For target before invalidation, the case's own target and invalidation distances, as ratios to its entry close, are applied at each pool date's entry close. Cases and pool dates are scored by the same comparison of price ratios, so an exact touch counts alike in both. The case's baseline is the mean outcome over those dates, and the effect is the mean of (outcome − baseline). The CI resamples those differences. For the p-value, each draw replaces every case with a random date from its cell, without repeats within a cell, and takes the mean outcome. Drawn dates may overlap in time, which widens the random distribution, so the test is expected to be stricter than nominal rather than more lenient; 2.4 measures this.

**Timing window.** Positions are bars of the family's timeframe counted from the issue time (the first bar ending after it is 1). The family fixes the plausible span (`from_bars` to `to_bars`) and each signal gives a window inside it; a window outside the span fails the run. The case is a hit when the first turn in the span, as confirmed by the family's named, frozen detector within `confirm_within_bars`, falls in the window. Its baseline is the share of pool dates at which the same window positions would have been a hit, by the same rules; the pool is every bar of the family's timeframe in the window, issued at its `available_at`, with a full horizon (fewer than 20: `no match`). The horizon is the bar at `to_bars + confirm_within_bars`, whose `available_at` must be at or before `until`; a case ends when its turn is confirmed, or at that horizon. The effect is capture rate minus mean baseline; the p-value is the exact chance of at least as many hits given the baselines (Poisson binomial). The CI resamples (hit − baseline). Random placements within the span were tried first and rejected: the first turn in a span tends to come early, so a fixed early window passed on random walks in up to 99.8% of runs at a nominal 5%. With this baseline fixed and random windows pass in 0–6.8% (the highest for short spans starting at bar 1), and a planted 60-bar cycle is still found.

**State filter.** Every bar of the family's timeframe is an observation: the state is the signal's latest value at the bar's `available_at`, and the outcome is the forward return, or the largest fall from a running peak of daily closes (starting at the entry close), over `max_bars`. Bars before the first signal value are not used. The effect is the mean outcome while on minus while off, reversed when the claim is `lower`. Observations overlap, so for the CI states and outcomes are resampled together with the stationary bootstrap, mean block length the larger of `max_bars` and arch's automatic length, capped at a fifth of the sample. Newey-West errors use `max_bars − 1` lags. `n_independent` is the smaller of the non-overlapping outcomes that fit while on and while off, counted greedily in time order; the number of separate on-periods is reported beside it. If only one state occurs there is no effect. The effect against all bars is reported as context.

The p-value (2.4) asks how often luck alone gives an effect at least as large. Each draw builds a price history in which the state cannot predict returns. Dates and `available_at` stay those of the real calendar, and history before the window is unchanged. The window's daily bars are held as open, high, low and close ratios to the close before, and chained from the last close before the window (or the first close in it).

- `recompute` signals: each day's move is mirrored around the average move with probability one half, in log terms (a mirrored high comes from the low). The size and date of every move stay, so volatile spells are kept, but direction becomes random. Weekly and monthly bars are rebuilt from the daily ones, volume is hidden from the signal, and the state is computed again.
- `linked` and `none` signals: the real states are kept and the days are drawn in blocks with the stationary bootstrap, mean block 5 days for `forward_return` and 120 for `max_drawdown`, capped at a fifth of the sample. Drawdowns need long blocks because volatility comes in long spells.
- Outcomes and the effect are then measured by the same rules as for the real data, giving a p-value by the common rule above. For `linked` signals it is doubled, to at most 1.

Blocks were tried first for `recompute` signals and rejected (2.4, simulated markets, nominal 5%). For "price above its 29-week mean" and 4-week drawdowns, 5-day blocks let 10.5% pass by luck and 20-day blocks 8.0%, because volatile spells are lost; at 45 days that fell to 4.0%, but a planted effect behind a 50-day signal was found 13% of the time instead of 59%, because long blocks keep the signal's own pattern. Mirroring gave 5.2–6.9% and 74%.

Known limits of drawdown claims on states:

- A supported one can reflect volatility alone and is not evidence about returns. Mirroring removes any link between the direction of past moves and later volatility. In simulated markets where falls raise volatility, "price above its mean, so smaller drawdowns" was found 40–80% of the time although returns could not be predicted. The claim is true there, but it is about risk. The return claims stayed at their nominal rate (2.4 review).
- A `recompute` signal built only from the size of moves (e.g. "volatility is low") is unchanged by mirroring, so its drawdown claims can hardly ever be supported. Its return claims are tested normally.

The bootstrap p-value used in 2.3, centred on the observed effect, is replaced: it ignored that a state built from price is tied to the returns around it, and passed too often (PRD §8).

**Strategy.** One instrument, simulated by §7.4. The window starts at the later of `start` and the strategy's first decision, for the strategy and buy-and-hold alike. The primary result uses 1x costs, and every `cost_stress` multiple is reported.

- `sharpe_difference`: the strategy's annualised Sharpe ratio minus that of buy-and-hold, from daily net returns with cash earning nothing (365 days a year for a `24x7` calendar, 252 otherwise). A Sharpe ratio with no return variation fails the run.
- `drawdown_difference`: the maximum drawdown of a constant exposure minus the strategy's. The constant exposure earns, each day, the strategy's average share of equity held times the price return, without costs. The difference from full buy-and-hold is reported as context (owner, 2026-12-30).

The exposure going into each day comes from the trades and price drift, and is averaged over the days with a price return; the average is recomputed in every resample. A strategy that never trades has no effect. Daily returns of the strategy and its comparator are resampled together with the stationary bootstrap (arch's automatic block length for the return difference, at least 20 days, capped at a fifth of the sample), with a centred p-value. For `drawdown_difference` the resampled effects are centred on their own mean instead of the observed effect: resampling shifts drawdowns, and centring on the observed effect passed random partial-weight strategies 10–16% of the time at a nominal 5%. `n_independent` is the number of trades divided by two, rounded down. ASX 200 families and multi-asset families are refused; the equal one-third BTC/gold/silver benchmark is deferred (PRD §8).

**Scenario record.** Scored in `live` mode only, for `forward` evidence; no dev or confirm runner exists for it. A scenario counts only if it was drawn on the latest bar: one whose own snapshot holds a bar of its series and timeframe with `available_at` after its `as_of` is excluded (owner, 2026-12-30). It is decided at `created_at`, not `as_of`. Only the primary branch is scored, with its first target (the lowest when the claim is up, the highest when down; if the entry close is already past it the scenario is not enterable), its own invalidation condition (field, timeframe) and its expiry as the deadline; the target is touched by the daily high or low. The invalidation direction gives the claim's direction (`below` means the target is above). A level or point anchor gives its price; a zone gives its near edge as a target and its far edge as an invalidation; a scenario using a trendline or window as a level is dropped as `unsupported`. An invalidation needs a strict break. One on the high or low uses only bars that start at or after the entry close. An invalidation on a longer timeframe takes effect at that bar's `bar_end`. The comparison is then the event comparison, with the case's distances, its invalidation rule and the same number of daily closes after entry applied at each matched date. That number is the count of daily closes after the entry close up to the expiry (none: not enterable). Counting family bars instead gave weekly and monthly cases more days than their matched dates and false positives of 15–19% at a nominal 10%. The pool is every daily bar, because scenarios are drawn on any day of the week. The pool covers the time before the holdout and the forward period; a pool date's window from decision to deadline must lie wholly inside one of them. Scenarios have different horizons, so those in one cell share the pool dates that have a full horizon for the longest of them; each is still scored over its own horizon. If those shared dates are fewer than the cell's cases, the run fails. A scenario whose own entry close falls before the forward segment can start is not enterable.

**Family settings by claim type.** `outcome.series` is the exact bar series used, and must belong to the family's instrument and not be `futures` or `monthly_context`. `comparator.draws` (at least 1,000) is always required.

| Claim type | `outcome` | `comparator.kind` |
| --- | --- | --- |
| `event` | `kind: target_before_invalidation` with `target`, `invalidation`, or `kind: forward_return`; both with `series`, `direction` (`up`/`down`), `max_bars` | `matched_random_events`, with `match_on: [trend_state, vol_tercile]` |
| `timing_window` | `kind: turn_in_window`, `series`, `direction` (`low`/`high`), `detector` (`name@version`), `span: {from_bars, to_bars}`, `confirm_within_bars` | `same_window_other_dates` |
| `state_filter` | `kind: forward_return` or `max_drawdown`, `series`, `direction` (`higher`/`lower`), `max_bars` | `complement_state` |
| `strategy` | `kind: sharpe_difference` or `drawdown_difference`, `series` | `buy_and_hold` |
| `scenario_record` | `kind: target_before_invalidation`, `series` | `matched_random_starts`, with `match_on: [trend_state, vol_tercile]` |

`target` and `invalidation` name price columns in the event signal's output (§6.1). Strategies and scenarios need no `direction`: better than the comparator is the only claim. Missing, unknown or unsupported settings are refused when the family is loaded, so an incomplete family cannot be locked. Whether `outcome.series` is configured in `instruments.yaml` is checked when the comparator runs, which `tt confirm` requires in dev first.

Verdicts, the correction across families and walk-forward are in §7.6.

### 7.4 Simulator and fills

One instrument, long/flat, target weights in [0, 1], daily fills. Code: `engine/fills.py` (fill rule) and `engine/simulator.py` (accounting). Prices are read only through `DataAccess.outcome_bars`, so the holdout guard applies.

- **Window.** A simulation covers `(start, until]` in UTC and begins in cash with equity 1. The latest decision at or before `start` is treated as a decision made at `start` (its trade records `start` as the decision time); earlier ones are superseded. Decisions at or after `until` are ignored.
- **Fill.** A decision happens at the signal's `available_at`. It fills at the first daily close of the fill series with `bar_end` strictly after the decision time plus `settings.execution_delay_minutes`. If the first such close is more than 7 days after that time the run fails (missing data). A decision with no close left at or before `until` is not traded, and the run reports one unfilled trade if the last such decision would have changed the target; the 7-day rule applies only when a later close exists in the window or the window extends more than 7 days past the eligible time.
- **Trades.** When several decisions share a fill, the last wins. A trade happens only when the target weight differs from the target in force; between trades the position drifts with price and is not rebalanced. Cash earns nothing. A close that is missing, not finite or not above 0 fails the run.
- **Costs.** With equity E, held value H, target w and cost rate c at a fill: cost = c × |w × E − H|; equity becomes E' = E − cost; the held value becomes w × E'. An open position is valued at the last close with no exit cost. Costs per side are `settings.costs_bps` per series; each simulation runs at every `settings.cost_stress` multiple, and at 0 for gross returns.
- **Trade record.** Decision time, fill series, fill `bar_end`, fill price, price type, weight before and after (targets), `traded` (the signed share of equity bought or sold, (w × E − H) / E, which can differ in sign from the change in target because the position drifts), `cost_bps` (the rate at 1x, not the amount), `synthetic_fill`, and the first return earned: weight after × (next close / fill close − 1), null when there is no next close in the window.
- **Price types.** A fill is real when the series type is `tradable`, or `spot` with price `last_trade` (an exchange's own trades, i.e. BTC). Other `spot` and `benchmark` fills are flagged `synthetic_fill`. `futures` and `monthly_context` are refused.

### 7.5 Registry (DuckDB)

| Table | Key columns |
| --- | --- |
| `families` | id, yaml, sha256, locked_at, confirmed_at, supersedes |
| `runs` | attempt_id (ULID), run_key, family_id, family_sha256, variant_id, trial_sha256, mode, start, end, git_commit, git_dirty, snapshot_id, config_hash, seed, initiator (`owner`/`codex`/`ai`), status (`running`/`ok`/`error`), error, replay_of, started_at, finished_at |
| `trials` | family_id, variant_id, trial_sha256, first_attempt_id (each distinct test counts once) |
| `metrics` | attempt_id, series, metric, value, ci_low, ci_high |
| `trades` | attempt_id, decision_at, fill_series, fill_bar_end, fill_price, price_type, weight_before, weight_after, traded, cost_bps, synthetic_fill, first_return |
| `verdicts` | family_id, variant_id, stage (`dev`/`confirm`/`forward`), verdict, p_value, q_value, n_tests (size of the correction pool), effect, ci_low, ci_high, n_independent, deflated_sharpe, attempt_id, decided_at |
| `forward_record` | family_id, variant_id, signal_at (primary key together), state (JSON), recorded_at, snapshot_id, git_commit (§8.1) |
| `forward_checks` | family_id, variant_id, checked_at, snapshot_id, status (`ok`/`waiting`/`error`), detail, complete_through (the time up to which every input had been downloaded), held_from and held_to (the earliest and latest signal times held back, null when none), n_recorded, n_changed |
| `alerts` | family_id, variant_id, day (primary key together), signal_at, state, status (`sending`/`sent`/`failed`), created_at, sent_at |
| `scenarios`, `scenario_branches`, `anchors`, `scenario_signals`, `scenario_resolutions` | §5.2, §5.3 |
| `holdout_events` | family_id (unique), grant_id, secret_sha256, opened_at, attempt_ids |

`run_key = sha256(canonical JSON of {family_id, family_sha256, variant_id, mode, start, end, git_commit, snapshot_id, config_hash, seed})`. `config_hash` is the SHA-256 of `config/settings.yaml` and `config/instruments.yaml`; `seed` comes from `settings.yaml`. Every attempt is a row, written as `running` before the work starts and updated to `ok` or `error`, so a crash leaves a visible row; failures and repeats with the same `run_key` are all kept. A trial is counted at the first `ok` attempt, in any mode, of each distinct (family, variant, `trial_sha256`). `trial_sha256` is the SHA-256 of the canonical JSON of what is tested: claim type, instrument, timeframe, signal, the variant's parameters, outcome, comparator and `start`. Changing any of these in an unlocked family and running it again is a new trial, so tuning before the lock is counted. Changing costs, execution delay or seed is not a new trial (owner, 2026-12-30), nor is changing the question or the evidence thresholds. A dev run always covers the whole dev window: from the family's `start` (or the first daily outcome bar of the run's snapshot) to the day before `holdout.start`, on the live snapshot and with the seed from `settings.yaml`. Any other window, seed or snapshot is refused, so no result can come from a hand-picked period; only a replay uses an older snapshot, and it must keep everything the original run used. A run whose metrics are unusable (not finite, a p-value outside 0 to 1, an effect with a one-sided or reversed interval, a case count that is not a whole number from 0 to 2^31 − 1, a repeated primary metric) is recorded as an error. Mapping keys in a family file must be text. Runs from a dirty working tree are recorded but cannot produce a verdict; a verdict also needs an `ok` attempt whose mode matches its stage.

`tt run replay <attempt_id>` re-executes a dev run in dev mode as a new attempt (`replay_of` set), refuses if the family file no longer matches the run's hash, and reports whether every metric and trade is identical (exit code 1 if not). Confirm runs are not replayed: their recorded metrics are the final record (Claude, 2026-12-09; kept in 2.4).

Registry reads take a mode. Dev reads return only dev runs (with their metrics, trades and trials) and dev-stage verdicts. Live reads add live runs, and confirm runs and confirm-stage verdicts only for families whose confirmation is complete (owner, 2026-12-09).

### 7.6 Verdicts and walk-forward

**`tt dev run F0003`** runs every variant in dev mode, from the family's `start` to the day before `holdout.start`. One variant failing does not stop the others. It then writes a dev verdict for each variant that succeeded and prints the results. From a dirty working tree the runs are logged and no verdict is written. The runs are recorded as the owner's unless `--initiator` says `codex` or `ai`.

**Correction for many tests.** Each variant has one primary p-value. The q-value is the Benjamini-Hochberg adjusted p-value over a pool. The two pools are separate, so a dev verdict reveals nothing about the holdout.

- Dev pool: every dev trial of every family. A trial's p-value is that of its latest `ok` dev run from a clean tree, replays excluded. A trial with no clean run counts with p = 1.
- Confirm pool: every variant of every family that has opened the holdout, this one included. A variant with no `ok` run from a clean tree counts with p = 1.

A dev verdict is written again at each `tt dev run`, and the latest is current; other families' verdicts are not rewritten, and `n_tests` shows how large the pool was. Confirm verdicts are written once and never change.

**Verdict.** Checked in this order, using the family's `minimum_worthwhile_effect` and `evidence_required`:

1. `insufficient_evidence` when `n_independent` is below `min_independent_events`, or there is no effect or no interval.
2. `supported` when q is at most `q_value_max`, the interval lies wholly above `effect_ci_excludes`, and the effect is at least the minimum worthwhile effect.
3. `insufficient_evidence` when the interval holds both `effect_ci_excludes` and the minimum worthwhile effect.
4. `not_supported` otherwise.

A variant whose run failed gets no verdict; it is reported as an error.

**Deflated Sharpe.** Reported for strategy variants; it does not affect the verdict. It is blank when the variant's Sharpe ratio is undefined, or when the family has several trials and fewer than two of them have a Sharpe ratio, since their spread is then unknown. It follows Bailey and López de Prado (2014): the probability that the true daily Sharpe ratio is above the highest one expected from N trials with no skill, given the number of days, skewness and kurtosis of the strategy's net returns. N is the family's trial count in the run's mode, and the spread is the sample variance of those trials' daily Sharpe ratios. With one trial the benchmark is zero. Check against the paper: annual Sharpe 2.5 over 1,250 days (250 a year), variance 1/2, skewness −3, kurtosis 10 gives 0.9004 for 100 trials and 0.9505 for 46.

**Walk-forward.** For any variant whose parameters are fitted to data. The first half of the window is for training only; the second half is cut into five consecutive test blocks. Before each block the parameters are fitted on the earlier cases whose outcome ended at least one embargo before the block starts. This purges every case whose outcome overlaps the block. The embargo is one full horizon (`max_bars`). Only the test blocks are scored, joined together. In confirm the parameters are fitted once, on dev data, with the same purge and embargo before `holdout.start`, and never refitted inside the holdout. No signal fits parameters yet: 2.4 builds the splits, and the first fitted signal connects them. Until then a signal must not fit parameters inside `compute`.

## 8. Outputs (Phases 3–5)

- **Dashboard** (`tt dashboard`): Chartbook (draw, save, replay), Overview (supported rules' current state, open scenarios, data freshness), Evidence (scorecards by claim and stage), Intermarket and Macro, Unvalidated (labelled).
- **Methods page (Phase 3.3)**, the first part of Overview, Evidence and Unvalidated in one view of the same app. `src/tt/report/methods.py` gathers what it shows, without Streamlit, so the weekly report can use the same code; `src/tt/dashboard/methods.py` draws it. It reads the registry and data in `live` mode.
  - *Data age*: `store.snapshot.status` for the whole snapshot (§4.6). For each input series of each method, the end date of its newest data (the bar's or observation period's last day; for a series with several fields, the field furthest behind) and whether its latest fetch failed.
  - *Methods*: every family file, split by variant into "Supported" and "Unvalidated". The verdict is chosen by the overlay rule of §5.1, from one shared function. Each variant shows verdict, stage, effect and interval beside the family's minimum effect, q-value and number of tests, independent cases beside the minimum, and run id. A family file that differs from the one its run used is flagged, because the thresholds beside the verdict may have changed.
  - *Scenarios*: grouped by the family of the signal they started from, the rest under "Other". Each branch shows its invalidation and targets as prices, expiry, and state: its recorded result (with bar, price and snapshot), else "practice, replay only" (§5.3), else open. An open branch past its expiry points to `tt scenarios resolve`. The page never resolves anything itself.
  - A family file that cannot be read, or a locked one that changed, shows its error in place of its verdicts and the other methods still appear. A database in use by another command shows a message.
- **Weekly report**, **alerts** and the **forward record**: §8.1.
- **MCP server** (`tt mcp`): `get_series`, `list_signals`, `describe_regime`, `run_dev`, `list_results`, `get_run`, `render_chart`, `save_scenario`, `list_scenarios`. No confirm-mode tool.

### 8.1 Monitoring (Phase 4.1)

Code: `src/tt/alerts/` (`record.py`, `rules.py`, `ntfy.py`), `src/tt/report/weekly.py`, `src/tt/daily.py`, `src/tt/setup.py`. A *rule* is one variant of a locked family. Phase 4.1 adds nothing to `settings.yaml` or `instruments.yaml`, because `config_hash` covers them and a change would make existing dev runs unusable for `tt confirm`.

**Forward record.** `tt alerts check` computes each rule's signal in `live` mode on one pinned snapshot and stores one row per signal time.

- A row is stored only when its `available_at` is after both the family's `locked_at` and the end of the holdout, and not after the time of the check.
- `state` is the canonical JSON of the list of output rows with that signal time, each without `available_at`. It is normally one row; two events can share a time. A row holds true, false or null for a state; the levels for an event; the window for a timing window; the weight for a strategy. False event rows are stored too, so a quiet week is on record.
- **Waiting.** A row is stored only when its inputs were complete at its `available_at`; otherwise it is left for a later check, whose status is `waiting` with the series and the reason named. Complete means all of: every input has a raw file in the snapshot fetched at or after that time (from the snapshot's `inputs.json`); every price input holds the daily bar of each session its calendar expects whose bar was due (by the lag rule of §4.5) in the 7 days up to that time, or 35 days for a monthly signal; and every Coin Metrics input holds a value, for each configured field, for the newest day due by then under its lag rule. Another observation source needs its own completeness rule first: until it has one, a rule that uses it is an `error`. A gap that is never filled leaves that signal time unrecorded for good, but not later ones.
- **Final.** A stored row is never updated. When a check computes a different state for a stored time, or no longer produces it, the row stays and is counted in `n_changed`.
- Every check writes one `forward_checks` row per rule, so a period with no signal can be told from one that was not checked. A changed family file, an unknown signal or a failed computation is an `error` for that rule only.
- From a dirty working tree nothing is recorded or sent, and the command says so. The next clean check records the missed rows.

**Alerts.** Only a rule whose current verdict (`current_verdict`, §5.1) is `supported` at stage `confirm` or `forward` can alert. Alerts read `forward_record` only, so they can never run ahead of it.

- *State and strategy rules*: the reference is the state of the last `sent` alert, else the last state recorded with a signal time at or before the verdict's `decided_at`, else the first one recorded after it (by `recorded_at`, then signal time). An alert is due when the newest defined state differs from the reference, or from the state of a later alert still marked `sending`, which may have reached the phone. A state that changed and changed back between two checks sends nothing.
- *Event and window rules*: an alert is due when there is a true row with a signal time after the verdict's `decided_at` that no `sent` alert covers. An alert covers the rows recorded up to its `created_at`, so an event recorded late, after a gap was filled, is still announced. Several at once give one message about the newest, with the count.
- *One a day*: before sending, a row for (rule, UTC day) is written as `sending`. It becomes `sent` on success, or `failed` only when the message certainly did not arrive: no connection was made, the topic is invalid, or ntfy answered with an error status other than 502 or 504. Any other failure, such as a lost reply, leaves it `sending`. A `sent` or `sending` row blocks that rule for the day, and a `sending` row under 10 minutes old also blocks it across midnight; a `failed` one is tried again at the next check. An uncertain delivery can therefore be repeated the next day but never the same day.
- *Message*, in plain words: family and variant, the family's question, what changed ("Now ON (was OFF)", "Weight now 50% (was 0%)", "New signal" with its levels, "New window" with its bars), the signal's date, and the verdict's stage and run id. No holdings, prices the owner typed, or personal details.

**ntfy.** Messages are posted as JSON to `https://ntfy.sh/`, with the topic in the body so it never appears in a URL. The topic is a `Secret` read from `.env`, 1 to 64 letters, digits, `_` or `-`; under 16 characters `tt setup` warns that it can be guessed. Errors show the status code or error type only. `tt alerts test` sends one fixed message and writes nothing.

**Weekly report.** `tt report weekly` writes `reports/weekly-<Monday>.md` (gitignored) for the last complete week, Monday to Sunday UTC, replacing an earlier copy of the same week. It has: data age and failing series; the week's close and change for BTC, GLD, SLV, ASX 200 and AUD/USD; new verdicts with run ids; supported rules with their state and changes; unvalidated rules, labelled, with only the number of states recorded and any waiting or failed checks (PRD §8, Phase 3.3); for every locked rule, the number of failed checks in the week, or "not checked this week" when there was none; alerts sent; scenarios saved and resolved in the week, and open ones expiring within 14 days. It reuses `report/methods.py`.

**Daily run.** `tt daily` runs the data update, `scenarios resolve`, `alerts check`, and the weekly report. The report is rewritten on every run, because some of a week's data arrives after Monday (AUD/USD on Tuesday) and a failed run must not leave a poor report in place. Each step runs even if an earlier one failed. Output goes to the screen and to `data/logs/daily-<UTC date>.log`, and the exit code is 1 if any step failed.

**Refused downloads.** A Dukascopy download is refused when it ends, after its retries, in HTTP 429, any 5xx or a transport failure. The other Dukascopy series are then skipped for the rest of that update, and later updates skip the source until 72 hours after the refusal, unless a Dukascopy download has succeeded since. A skip prints the time it will be tried again. It writes an error row (`Skipped: ...`) only when the series' latest manifest row is not already an error, so a skipped series always shows as failing; skip rows never extend the pause. This lives in `data_update.py`, outside the curation code version (§4.6).

## 9. Operation on the owner's computer

| Command | Does |
| --- | --- |
| `tt setup` | checks Python and `uv`, creates `.env` from the template if missing (never overwrites it) and the data folders, says which keys are missing without printing any, prints the Task Scheduler command |
| `tt daily` | everything the schedule runs: update, resolve, alerts, weekly report (§8.1) |
| `tt data update` | fetch, build, check, publish snapshot atomically; `--verbose` prints each step |
| `tt data status` | live snapshot id, age, stale flag, last failure |
| `tt data check` | quality and cross-check report |
| `tt dashboard` | open the dashboard |
| `tt scenarios resolve` | resolve open scenarios against new bars; practice scenarios are skipped |
| `tt dev run F0003` | run a family in dev mode |
| `tt run replay <attempt_id>` | re-run a logged dev run and check its metrics and trades match |
| `tt families lock F0003` | freeze a family before confirmation |
| `tt confirm F0003` | owner-only, one-time holdout confirmation |
| `tt alerts check` | record every locked rule's state, send ntfy if needed |
| `tt alerts test` | send one test message to the phone |
| `tt report weekly` | write the weekly report |

Windows with WSL (Ubuntu): repo, `uv`, Codex and Claude Code live inside WSL (e.g. `~/code/trading-tool`, not under `/mnt/c`). A Windows Task Scheduler task runs `wsl.exe -d Ubuntu -- bash -lc "cd <repo> && uv run tt daily"` every day at 00:30 UTC in local time. `tt setup` prints the PowerShell command that creates it, with the real folder and distribution, set to run at the next chance after a missed start and on battery. The dashboard opens in the Windows browser at `http://localhost:8501`.

## 10. Testing strategy

- Unit tests per module; property tests for simulator accounting.
- Hand-checked fixtures for bars, releases and fills (§4.7, §7.4).
- Synthetic suite per claim type (`tests/synthetic/`, marker `synthetic`; `uv run pytest -m synthetic` prints the rates): random signals supported at about the nominal rate; planted effects found.
  - Rates are the share of 1,000 simulations with p at most 0.05, from fixed seeds. A no-effect case fails above 7%; below 5% is allowed, because some tests are strict by design. A planted case must pass in at least half. The share judged `supported` is printed beside it.
  - Cases, planted sizes and seeds are written in the brief before any result is seen. A failing case is reported and the method corrected; the case is not changed to make it pass.
  - It calls the real comparators. Simulations may use fewer draws than a family must, since a p-value is valid at any number of draws.
  - State filters are run for all three `price_link` values and both outcome kinds, and for a market in which falls raise volatility.
  - The table names its seed. `SYNTHETIC_SEED` runs the suite on another one, to check that a method was not fitted to the fixed seed; only the fixed seed counts for the criterion. Large planted effects (the timing cycle above all) show that a test works, not how small an effect it can find.
  - Required null cases. The state-filter null must include long-lasting states with overlapping outcomes, where the bootstrap was found to reject too often (2.3 reviews, at a nominal 5%: 7–11% for states unrelated to price; 12–16% for "price above its 200-day average" with the claim `lower`, against 2% for `higher`). So it must include states derived from price, in both directions. The timing null must include windows at fixed positions (early, middle, late) and short spans starting at bar 1, not only random placements, and the strategy null must include partial weights as well as all-in/all-out. The scenario null must include monthly-close stops on scenarios drawn just after a month closes, which showed a small upward bias (about +0.012 in hit rate) in the 2.3 review.
- Look-ahead test over every signal and detector; leak-path tests over every data-access caller (§7.1).
- Golden tests: buy-and-hold per fill series on a frozen fixture.
- Network mocked in tests; opt-in `live` marker for real sources.

## 11. Security and secrets

`.env` holds `FRED_API_KEY`, `TIINGO_API_KEY`, `NTFY_TOPIC`. Gitignored. Keys are redacted from stored URLs and logs and never sent to the MCP client (tests in Phase 1b and Phase 5).

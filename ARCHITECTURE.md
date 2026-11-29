# Trading Tool — Architecture

Status: v0.2, 2026-11-29. Read with PRD.md. Phases 1–2 are specified in detail; later phases are outlined and will be refined when reached.

## 1. Overview

One Python package (`tt`) with a CLI, run on the owner's computer. Data flows one way:

```
free sources → adapters → raw snapshots (immutable) → curated point-in-time store
            → signals / playbooks → validation engine → results registry
            → dashboard, weekly report, ntfy alerts, MCP server (Claude)
```

The validation engine is the only path from a signal to anything the owner sees as evidence.

## 2. Stack

| Concern | Choice |
| --- | --- |
| Language | Python 3.12+ |
| Environment | `uv` with committed `uv.lock` |
| Dataframes | Polars (pandas only where a library needs it) |
| Storage | Parquet files + DuckDB (single file `data/tt.duckdb`) |
| Statistics | statsmodels, SciPy, arch |
| Charts | Plotly |
| Dashboard | Streamlit |
| Notebooks | marimo |
| Validation of data frames | pandera |
| Quality | pytest, hypothesis (property tests), ruff, pyright |
| CLI | Typer |
| AI access | MCP Python SDK |
| Alerts | ntfy over HTTPS (ntfy.sh free tier or self-hosted) |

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
├── .env.example              # FRED_API_KEY=, NTFY_TOPIC=  (real .env is gitignored)
├── config/
│   ├── instruments.yaml      # assets and series, source priority, calendars
│   ├── settings.yaml         # holdout start, tolerances, cost assumptions
│   └── hypotheses/           # one YAML per pre-registered hypothesis
├── docs/
│   ├── codex-brief.md        # brief template for Codex tasks
│   ├── decisions/            # short ADRs: 0001-storage.md, ...
│   └── sources.md            # each source: licence, limits, quirks
├── src/tt/
│   ├── cli.py
│   ├── config.py
│   ├── sources/              # one adapter per source
│   ├── store/                # raw snapshots, curated tables, point-in-time queries
│   ├── quality/              # data checks, cross-source comparison
│   ├── calendar.py           # trading calendars, alignment, weekly close
│   ├── signals/              # base interface + generic indicators
│   ├── playbooks/            # cowen.py, check.py, severino.py, brandt.py, northstar.py, levels.py
│   ├── detect/               # swing points, S/R zones, trendlines, patterns
│   ├── engine/               # backtester, costs, benchmarks
│   ├── validate/             # splits, bootstrap, permutation, FDR, DSR, PBO, SPA
│   ├── registry/             # run logging and lookup
│   ├── report/               # weekly report
│   ├── dashboard/            # Streamlit app
│   ├── alerts/               # ntfy
│   └── mcp/                  # MCP server
├── notebooks/
├── tests/                    # mirrors src/tt; plus tests/synthetic/
└── data/                     # gitignored
    ├── raw/
    ├── curated/
    └── tt.duckdb
```

## 4. Data layer (Phase 1)

### 4.1 Instruments config

```yaml
# config/instruments.yaml
instruments:
  BTCUSD:
    kind: crypto
    calendar: 24x7
    close_convention: "00:00 UTC"
    history_start: 2013-01-01
    sources: [bitstamp, coinbase]      # first = primary, rest = cross-check
  XAUUSD:
    kind: metal
    calendar: fx
    close_convention: "source daily close"
    sources: [stooq, worldbank_monthly]
  XAGUSD: { kind: metal, calendar: fx, sources: [stooq, worldbank_monthly] }
  AUDUSD: { kind: fx, calendar: fx, sources: [fred:DEXUSAL, stooq] }
  ASX200: { kind: index, calendar: asx, sources: [stooq, yahoo] }   # confirm in spike
series:
  DFII10: { source: fred, vintages: false }   # 10y real yield
  CPIAUCSL: { source: alfred, vintages: true }
  # ...
```

### 4.2 Adapter interface

```python
class SourceAdapter(Protocol):
    name: str
    def fetch(self, series_id: str, start: date, end: date) -> RawPayload: ...
    def parse(self, payload: RawPayload) -> pl.DataFrame: ...   # to the curated schema
```

Adapters do no cleaning beyond parsing. Rate limits and retries live in a shared HTTP helper.

### 4.3 Raw snapshots

`data/raw/{source}/{series_id}/{fetched_at_utc}.{ext}` stored exactly as received, plus a row in `raw_manifest` (source, series_id, fetched_at, sha256, bytes, url). Files are never modified or deleted by code.

### 4.4 Curated schema

Table `observations` (Parquet partitioned by series, mirrored as a DuckDB view):

| Column | Type | Meaning |
| --- | --- | --- |
| series_id | str | e.g. `BTCUSD.close`, `CPIAUCSL` |
| period_date | date | date the value describes |
| available_at | timestamp UTC | when it was knowable (publication time + lag rule) |
| value | float64 | |
| source | str | adapter name |
| vintage | date, nullable | ALFRED vintage date |
| quality | str | `ok`, `low`, `imputed`, `cross_check_fail` |

Table `bars` for OHLCV price series: instrument, period_date, open, high, low, close, volume, source, available_at.

Publication lags without an explicit timestamp are set by rule in config (e.g. CFTC COT: Tuesday data available Friday 15:30 ET).

### 4.5 Point-in-time access

```python
store.as_of(t: datetime, series: list[str]) -> pl.DataFrame
```

Returns, for each series and period, the latest value with `available_at <= t`. All signal and engine code reads data only through `as_of` or through a frame already filtered by it.

### 4.6 Snapshot id

`snapshot_id = sha256(sorted raw_manifest hashes used + curation code version)`, stored with every curated build and every run.

### 4.7 Calendars and alignment

Daily analysis keeps each instrument's own calendar. Cross-asset analysis uses a weekly frame on the Friday close (last available close at or before Friday 23:59 UTC). Forward-filling across closed markets is allowed only in the cross-asset frame and is flagged.

### 4.8 Quality checks

`tt data check` runs: gaps vs calendar, duplicates, non-positive prices, daily moves above a per-asset threshold, staleness, primary vs cross-check close difference above `settings.tolerances.close_pct` (default 0.5%). Output: a table plus exit code (non-zero on blocking issues).

## 5. Signals and playbooks

### 5.1 Signal interface

```python
@dataclass(frozen=True)
class SignalSpec:
    name: str              # "cowen.bmsb"
    version: str           # bump on any logic change
    inputs: list[str]      # series ids
    params: dict
    horizon_days: int      # prediction horizon it claims
    kind: Literal["score", "state"]   # score in [-1, 1] or discrete state
    source_note: str       # public source it is based on; "approximation" if so

class Signal(Protocol):
    spec: SignalSpec
    def compute(self, data: pl.DataFrame) -> pl.DataFrame: ...   # columns: date, value
```

Rule: `compute` output at date t may depend only on rows with `available_at <= t`.

### 5.2 Look-ahead test (mandatory per signal)

For random dates t, compute on data truncated at t and compare to the full-history output at t. Any difference fails the test. Implemented once as a parametrised pytest that runs over every registered signal.

### 5.3 Playbook modules (Phase 3)

| Module | Contents |
| --- | --- |
| `cowen.py` | log regression bands, bull market support band, risk metric (approximation), dominance, cycle position |
| `check.py` | realised price, MVRV, free approximations of holder cost bases (flagged) |
| `severino.py` | Bollinger Bands, Ichimoku, log MACD, TD Sequential, monthly-candle states |
| `brandt.py` | classical patterns via `detect/`, parabolic advance detection, rule-based risk exits |
| `northstar.py` | gold/silver ratio, metals vs equities ratios, long-cycle tools, Fibonacci levels (as hypothesis) |
| `levels.py` | DonAlt/Camel-style S/R zones, market structure, dominance rotation |

### 5.4 Detectors (Phase 3)

Swing points (zigzag with ATR threshold), S/R zones (clustered swing prices), trendlines (fitted through swing points with touch tolerance), patterns (rule-based geometric templates). Each detector has a labelled sample in `tests/fixtures/patterns/`; parameters are tuned on it once and frozen in config with a version.

## 6. Validation engine (Phase 2)

### 6.1 Hypothesis file

```yaml
# config/hypotheses/H0007-cowen-bmsb-btc.yaml
id: H0007
signal: cowen.bmsb@1
asset: BTCUSD
horizon_days: 182
claim: "Weekly close above band → higher 26-week forward return than unconditional"
metric: forward_return_diff
direction: positive
strategy: { rule: long_when_state_true, sizing: full }
benchmarks: [buy_hold, equal_mix_q, trend_10m, random_matched, cash]
registered_at: 2026-12-10
```

Editing a registered hypothesis's claim, horizon, metric or signal version creates a new id.

### 6.2 Backtester

Daily bars, long/flat with weights in [0, 1] per asset, signal computed at close t, position taken at close t+1 (configurable to next open). Costs per asset in `settings.yaml` (bps per side), with stress multipliers 2x and 3x. Output: daily positions, returns, trades. Target: under 1 s per run for 15 years of daily data.

### 6.3 Validation pipeline

1. Load hypothesis; refuse if any date ≥ `holdout_start` is requested in development mode.
2. Walk-forward: expanding train window, yearly test blocks; purge `horizon_days` and embargo 5% around boundaries.
3. Compute metrics (CAGR, vol, max drawdown, Sharpe, Sortino, turnover, time in market, hit rate) for strategy and benchmarks.
4. Inference: stationary bootstrap CIs (block length by Politis-White), Newey-West t-stats, permutation null (shift signal timing).
5. Effective sample size = span / horizon (reported).
6. Write run to registry.
7. Family-level corrections recomputed over all runs: BH-FDR q-values, Deflated Sharpe, PBO for parameter sweeps, SPA vs benchmarks.
8. Verdict: `pass` only if FDR q < 0.10, DSR > 0.95, beats every benchmark on the stated metric with CI excluding zero, and survives 2x costs. Thresholds live in `settings.yaml`.

### 6.4 Holdout

`settings.holdout_start` (default 2022-01-01). The store refuses `as_of` beyond it unless the process was started with `tt holdout open <hypothesis-id>`, which asks for typed confirmation, records the event, and runs that one hypothesis once. The MCP server has no access to this command.

### 6.5 Results registry (DuckDB)

| Table | Key columns |
| --- | --- |
| `hypotheses` | id, yaml text, registered_at, status |
| `runs` | run_id, hypothesis_id, git_commit, snapshot_id, config_hash, started_at, mode (`dev`/`holdout`), initiator (`owner`/`ai`) |
| `metrics` | run_id, series (strategy/benchmark), metric, value, ci_low, ci_high |
| `verdicts` | hypothesis_id, run_id, verdict, q_value, dsr, notes |
| `notes` | id, created_at, author, kind (`interpretation`/`observation`), text, linked hypothesis |

`run_id = sha256(git_commit + snapshot_id + config_hash)[:12]`. `tt run replay <run_id>` re-executes and asserts identical metrics.

## 7. Outputs (Phase 3–4)

- **Dashboard** (`tt dashboard`): pages for Overview (state of monitored signals per asset), Asset (analyst-style charts with overlays), Evidence (scorecards, run details), Intermarket and Macro, Unvalidated (clearly labelled).
- **Weekly report** (`tt report weekly`): Markdown/HTML in `reports/`.
- **Alerts** (`tt alerts check`): sends an ntfy message to `NTFY_TOPIC` when a monitored, passed signal changes state; dedupe per signal per day; message links to the dashboard page.
- **MCP server** (`tt mcp`): tools `get_series`, `describe_regime`, `list_signals`, `register_hypothesis`, `run_backtest` (dev mode only), `list_results`, `get_run`, `render_chart`, `add_note`.

## 8. Operation on the owner's computer

| Command | Does |
| --- | --- |
| `tt setup` | checks Python/uv, creates `.env` from template, creates folders |
| `tt data update` | fetch new data, rebuild curated store, run checks |
| `tt data check` | quality report |
| `tt test run H0007` | run one hypothesis in dev mode |
| `tt test all` | run all registered hypotheses |
| `tt dashboard` | open the dashboard in the browser |
| `tt alerts check` | evaluate monitored signals, send ntfy if needed |
| `tt report weekly` | write the weekly report |
| `tt holdout open H0007` | owner-only, final holdout test |

The owner's computer is Windows with WSL (Ubuntu); the repo, `uv`, Codex and Claude Code live inside WSL and are used through VS Code (Remote - WSL). Keep the repo on the WSL filesystem (e.g. `~/code/trading-tool`), not under `/mnt/c`, for speed and correct file permissions.

A daily schedule runs `tt data update && tt alerts check`. Because WSL only runs while started, the schedule is a Windows Task Scheduler task that calls `wsl.exe -d Ubuntu -- bash -lc "cd ~/code/trading-tool && uv run tt data update && uv run tt alerts check"`; `tt setup` prints the exact command to register it. The dashboard runs in WSL and opens in the Windows browser at `http://localhost:8501`.

## 9. Testing strategy

- Unit tests per module; property tests for engine accounting (positions × returns reconcile, costs never negative).
- Synthetic suite: random walks to check false-positive rates; planted signals to check power.
- Look-ahead test over every signal.
- Golden tests: buy-and-hold and benchmark results on a frozen data fixture.
- Network calls are mocked in tests; one opt-in smoke test hits real sources.

## 10. Security and secrets

`.env` holds `FRED_API_KEY`, `NTFY_TOPIC` (an unguessable topic name), optional others. It is gitignored. Keys are never printed in logs or sent to the MCP client.

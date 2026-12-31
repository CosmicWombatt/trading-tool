# Trading Tool

Personal research and monitoring platform for medium-to-long-term decisions in Bitcoin, gold and silver (plus ASX 200 and AUD/USD). Every signal is tested against simple benchmarks before it is trusted.

- What it does and the phase plan: [PRD.md](PRD.md)
- How it is built: [ARCHITECTURE.md](ARCHITECTURE.md)
- Accounts and keys: [SETUP.md](SETUP.md)
- How AI sessions work on it: [CLAUDE.md](CLAUDE.md), [AGENTS.md](AGENTS.md)

Status: Phase 4.1 (monitoring) built on the Phase 2 validation engine (milestones 2.1–2.4: data for BTC, gold, silver, ASX 200, macro, positioning and on-chain; a chartbook for drawing, saving and replaying scenarios; hypothesis families, locks, the run registry and the one-time holdout confirmation; the trade simulator with costs; the comparison against chance for each claim type; and verdicts corrected for the number of tests tried). Three BTC methods can be tested: a cost-basis filter (F0001), a cycle-low window (F0002) and a weekly range reclaim (F0003), e.g. `uv run tt dev run F0001`. `uv run pytest -m synthetic` checks the engine against simulated markets with known answers and prints the error rates (about 10 minutes). Simulated trading costs are starting assumptions: set your own in `config/settings.yaml` under `costs_bps` (25 means 0.25% per side). Run commands from the repo folder with `uv run` in front, e.g. `uv run tt data update`.

| Command | Does |
| --- | --- |
| `tt data update` | download new data and publish a fresh snapshot; add `--verbose` to see each series, file and wait as it happens |
| `tt data status` | show the live snapshot, its age and whether it is stale |
| `tt data check` | show the quality and cross-check report and coverage for each observation series |
| `tt data rebuild` | rebuild the snapshot from downloaded files, without the internet |
| `tt dashboard` | open the chartbook at http://localhost:8501: draw zones, levels and time windows, show a method's signals, save scenarios, replay them, and see every method's verdict |
| `tt setup` | check that everything needed is installed and set, and print the command that schedules the daily run in Windows |
| `tt daily` | do everything the schedule does: update the data, resolve scenarios, check alerts and, once a week, write the report; a log goes to `data/logs/` |
| `tt alerts check` | record what every locked method says today, and message your phone if a supported one has changed |
| `tt alerts test` | send one test message to your phone |
| `tt report weekly` | write a report on the last complete week (Monday to Sunday, UTC) to `reports/` |
| `tt scenarios resolve` | check each open scenario against prices published since you saved it, and record target hit, invalidated or expired; run it after `tt data update` |
| `tt families lock F0003` | freeze a hypothesis family (`config/families/F0003-*.yaml`); after this its file must not change, and a change means a new family |
| `tt dev run F0003` | test every variant of a hypothesis family on the data before 2022, log each run and print a verdict for each; commit your changes first, or no verdict is written |
| `tt confirm F0003` | test a locked family once on the kept-back 2022–2025 data; asks you to type the family id first, and can never be repeated for that family or any family that supersedes it |
| `tt run replay <attempt id>` | re-run a logged development run and check it gives exactly the same numbers and trades |

The first `tt data update` after installing downloads spot gold and silver history from Dukascopy slowly (one file every 20 seconds), which takes about 40 minutes if Dukascopy does not throttle it. If it stops part-way, run `tt data update` again later; it keeps what it already downloaded and carries on. After Dukascopy refuses a download, updates automatically pause Dukascopy downloads for three days. As of 2026-12-09 the stored Dukascopy history covers gold 2003–2010 and silver 2003–2009 only; GLD, SLV, the COMEX futures and the World Bank monthly prices cover the rest.

Using the chartbook: in **Draw** mode pick a series and timeframe in the sidebar, and set **As-of date** to cut the chart off at a past date if you want to study history (dates in 2022–2025 are refused, because that period is kept back for the final test of each method). Drag a box on the chart, choose zone, level or window in the form below it, adjust the prices or dates and press **Add drawing**. A window marks a stretch of time, so it cannot be a target or an invalidation. Fill in the scenario form (thesis, invalidation, at least one target — a price such as `20000` or a drawing id such as `L1` — and expiry) and press **Save scenario**. In **Replay** mode pick a saved scenario and press **Step forward** to reveal later bars one at a time. Scenarios are kept in `data/tt.duckdb`, so they survive closing the app.

Starting from a method's signal: the methods are for BTC (`BTC.spot.bitstamp`). Choose the timeframe the method uses, weekly (`1w`) for F0001 and F0003 or daily (`1d`) for F0002, then pick it under **Method** in the sidebar. The chart shows its signals and the method's verdict so far. Pick one under **Start from signal** and press **Start scenario** to fill in the drawings, levels and expiry, which you can change before saving. F0001 and F0002 say nothing about a price target, so type your own. Signals dated 2022–2025 stay hidden until the method has been confirmed.

What happens to a saved scenario: `tt scenarios resolve` only uses prices from after you saved it. If the target and the invalidation are reached on the same day, it counts as invalidated, and a recorded result never changes. If a day of data is missing, the scenario stays open and the command says which day. A scenario drawn on a past chart date is marked "practice, replay only" and is never resolved, because you may already know what happened next.

The **Methods** view (third choice under **Mode**) shows how old the data is, every method with its verdict, and every saved scenario with its result. A method is listed under **Unvalidated** until a test gives it a `supported` verdict. **Effect** is how much better the method did than its comparison, in percentage points, with the range it could plausibly be; **Cases** is how many separate examples there were, with the minimum needed. The snapshot counts as stale when any download fails, so each method also shows how far its own data goes. **Open in Replay** opens a scenario's chart. An unsaved scenario in Draw is still there when you go back.

Monitoring: once a family is locked (`tt families lock F0001`), each check records what its methods say, with the date, and never changes that record. This builds evidence on prices nobody had seen when the method was fixed. A state is recorded only when all the data it needs has arrived; until then the check says what it is waiting for. Nothing is recorded or sent while there are uncommitted code changes; the next check catches up.

Phone alerts: install the ntfy app, subscribe to a topic with a long name nobody could guess, put it in `.env` as `NTFY_TOPIC=...`, then run `tt alerts test`. Only a method supported on the 2022–2025 data or on newer data can alert, at most once a day. None is supported yet, so expect no alerts for now. Problems with the daily run are never sent to the phone: they are in the log and the weekly report.

Daily schedule: run `tt setup` and paste the command it prints into Windows PowerShell once. It runs every day at 00:30 UTC (10:30 in Brisbane), or when the computer is next on. To run it now, use `tt daily`.

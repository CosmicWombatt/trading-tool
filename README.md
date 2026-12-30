# Trading Tool

Personal research and monitoring platform for medium-to-long-term decisions in Bitcoin, gold and silver (plus ASX 200 and AUD/USD). Every signal is tested against simple benchmarks before it is trusted.

- What it does and the phase plan: [PRD.md](PRD.md)
- How it is built: [ARCHITECTURE.md](ARCHITECTURE.md)
- Accounts and keys: [SETUP.md](SETUP.md)
- How AI sessions work on it: [CLAUDE.md](CLAUDE.md), [AGENTS.md](AGENTS.md)

Status: Phase 3.1 built on the Phase 2 validation engine (milestones 2.1–2.4: data for BTC, gold, silver, ASX 200, macro, positioning and on-chain; a first chartbook for drawing and replaying scenarios; hypothesis families, locks, the run registry and the one-time holdout confirmation; the trade simulator with costs; the comparison against chance for each claim type; and verdicts corrected for the number of tests tried). Three BTC methods can be tested: a cost-basis filter (F0001), a cycle-low window (F0002) and a weekly range reclaim (F0003), e.g. `uv run tt dev run F0001`. `uv run pytest -m synthetic` checks the engine against simulated markets with known answers and prints the error rates (about 10 minutes). Simulated trading costs are starting assumptions: set your own in `config/settings.yaml` under `costs_bps` (25 means 0.25% per side). Run commands from the repo folder with `uv run` in front, e.g. `uv run tt data update`.

| Command | Does |
| --- | --- |
| `tt data update` | download new data and publish a fresh snapshot; add `--verbose` to see each series, file and wait as it happens |
| `tt data status` | show the live snapshot, its age and whether it is stale |
| `tt data check` | show the quality and cross-check report and coverage for each observation series |
| `tt data rebuild` | rebuild the snapshot from downloaded files, without the internet |
| `tt dashboard` | open the chartbook at http://localhost:8501: draw zones and levels, save scenarios, replay them |
| `tt families lock F0003` | freeze a hypothesis family (`config/families/F0003-*.yaml`); after this its file must not change, and a change means a new family |
| `tt dev run F0003` | test every variant of a hypothesis family on the data before 2022, log each run and print a verdict for each; commit your changes first, or no verdict is written |
| `tt confirm F0003` | test a locked family once on the kept-back 2022–2025 data; asks you to type the family id first, and can never be repeated for that family or any family that supersedes it |
| `tt run replay <attempt id>` | re-run a logged development run and check it gives exactly the same numbers and trades |

The first `tt data update` after installing downloads spot gold and silver history from Dukascopy slowly (one file every 20 seconds), which takes about 40 minutes if Dukascopy does not throttle it. If it stops part-way, run `tt data update` again later; it keeps what it already downloaded and carries on. Dukascopy throttles hard: after a day of heavy downloading it refused every request for more than a day, so leave a gap of a few days before retrying. As of 2026-12-09 the stored Dukascopy history covers gold 2003–2010 and silver 2003–2009 only; GLD, SLV, the COMEX futures and the World Bank monthly prices cover the rest.

Using the chartbook: in **Draw** mode pick a series and timeframe in the sidebar, and set **As-of date** to cut the chart off at a past date if you want to study history (dates in 2022–2025 are refused, because that period is kept back for the final test of each method). Drag a box on the chart, choose zone or level in the form below it, adjust the prices and press **Add drawing**. Fill in the scenario form (thesis, invalidation, at least one target — a price such as `20000` or a drawing id such as `L1` — and expiry) and press **Save scenario**. In **Replay** mode pick a saved scenario and press **Step forward** to reveal later bars one at a time. Scenarios are kept in `data/tt.duckdb`, so they survive closing the app.

Planned: `tt setup` (first-time setup check).

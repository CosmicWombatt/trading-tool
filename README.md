# Trading Tool

Personal research and monitoring platform for medium-to-long-term decisions in Bitcoin, gold and silver (plus ASX 200 and AUD/USD). Every signal is tested against simple benchmarks before it is trusted.

- What it does and the phase plan: [PRD.md](PRD.md)
- How it is built: [ARCHITECTURE.md](ARCHITECTURE.md)
- Accounts and keys: [SETUP.md](SETUP.md)
- How AI sessions work on it: [CLAUDE.md](CLAUDE.md), [AGENTS.md](AGENTS.md)

Status: Phase 1b.1 built (BTC data store). Run commands from the repo folder with `uv run` in front, e.g. `uv run tt data update`.

| Command | Does |
| --- | --- |
| `tt data update` | download new data and publish a fresh snapshot |
| `tt data status` | show the live snapshot, its age and whether it is stale |
| `tt data check` | show the quality and cross-check report and coverage for each observation series |
| `tt data rebuild` | rebuild the snapshot from downloaded files, without the internet |

Planned: `tt setup` (first-time setup check) and `tt dashboard` (open the dashboard).

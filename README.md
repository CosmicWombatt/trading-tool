# Trading Tool

Personal research and monitoring platform for medium-to-long-term decisions in Bitcoin, gold and silver (plus ASX 200 and AUD/USD). Every signal is tested against simple benchmarks before it is trusted.

- What it does and the phase plan: [PRD.md](PRD.md)
- How it is built: [ARCHITECTURE.md](ARCHITECTURE.md)
- Accounts and keys: [SETUP.md](SETUP.md)
- How AI sessions work on it: [CLAUDE.md](CLAUDE.md), [AGENTS.md](AGENTS.md)

Status: specification approved; Phase 1 (data foundation) not started. The commands below will work once Phase 1 is built.

| Command | Does |
| --- | --- |
| `tt setup` | first-time setup check |
| `tt data update` | fetch and rebuild data, then check it |
| `tt dashboard` | open the dashboard |

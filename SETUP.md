# SETUP

Accounts, keys and tools each phase needs. All are free. Keys go in `.env` on the owner's computer (copy `.env.example`); never paste them into chat or commit them.

| Needed for | Item | Where | Notes |
| --- | --- | --- | --- |
| All coding | WSL (Ubuntu) and VS Code with the WSL extension | Owner's Windows computer | Repo lives in the WSL home folder, e.g. `~/code/trading-tool` |
| All coding | Codex CLI, signed in to OpenAI | Inside WSL | Claude delegates code to Codex (CLAUDE.md, Delegation) |
| All coding | Claude Code | Inside WSL (VS Code extension or CLI) | Overseer session |
| All phases | `uv` (installs Python and dependencies) | Inside WSL | `tt setup` checks it |
| Phase 1 | Daily schedule | Windows Task Scheduler | `tt setup` prints the command; calls into WSL |
| Phase 1 | FRED API key | fred.stlouisfed.org, account settings | `FRED_API_KEY` |
| Phase 1 | Tiingo API key (optional cross-check for ETFs and indices) | tiingo.com | `TIINGO_API_KEY`; free tier is personal use only |
| Phase 4 | ntfy app on the phone, subscribed to a private topic | ntfy.sh | `NTFY_TOPIC`; use a long, unguessable name |
| Phase 5 | Claude desktop app or Claude Code | Owner's computer | Connects to `tt mcp` |

Other sources (Bitstamp, Coinbase, Stooq, CFTC, World Bank, Coin Metrics Community) need no key. Their licences and limits are recorded in `docs/sources.md` during Phase 1.

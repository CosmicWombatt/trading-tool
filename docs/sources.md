# Data sources (Phase 1a source investigation)

Probed 2026-11-30 from WSL (Ubuntu) with scripted `curl` and Python standard-library requests, no browser. Terms were read on the same day; quotes are from the sources' own pages. This is a record of what the pages say, not legal advice.

A source passes for a core series only when all four tests in PRD §4.3 pass:

| Test | Pass means |
| --- | --- |
| Coverage | First date and gaps measured from a real response |
| Unattended access | A scripted request returned data (JSON, CSV, XLSX or binary), not an HTML page, browser check or login |
| Storage rights | The terms allow scripted download and local storage for private, personal use |
| Fallback | A second source is named, even if it is weaker |

## Summary

| Core series | Verdict | Primary | Fallback / cross-check | Series type |
| --- | --- | --- | --- | --- |
| BTC/USD | **Verified** | Bitstamp `btcusd` daily | Coinbase Exchange `BTC-USD` daily (cross-check from 2015-07-20) | `spot` (both); both exchanges' closes usable as real fills, Bitstamp by default (PRD §8, Phase 2.2) |
| Gold (XAU) | **Gap, resolved by owner decision** (see Gaps) | Dukascopy `XAUUSD` daily, terms risk accepted | Manual Dukascopy export; Yahoo GLD/IAU for fills; Yahoo `GC=F` context; World Bank monthly | `spot`; `tradable`; `futures`; `monthly_context` |
| Silver (XAG) | **Gap, resolved by owner decision** | Dukascopy `XAGUSD` daily, terms risk accepted | Manual Dukascopy export; Yahoo SLV for fills; Yahoo `SI=F` context; World Bank monthly | `spot`; `tradable`; `futures`; `monthly_context` |
| ASX 200 | **Gap, resolved by owner decision** | Yahoo `^AXJO`, terms risk accepted | Yahoo `STW.AX` (tradable) | `spot` (index); `tradable` |
| AUD/USD | **Verified** | FRED `DEXUSAL` (Fed H.10, noon New York) | Yahoo `AUDUSD=X` fails the terms test; no compliant fallback | `spot` (daily reference rate) |

| Group | Verdict | Primary | Fallback |
| --- | --- | --- | --- |
| Macro (yields, breakevens, CPI, Fed funds, balance sheet, M2, dollar, VIX, unemployment) | **Verified** | FRED API, with ALFRED vintages through the same API | None free with vintages; FRED's own CSV download for current values |
| Intermarket: Nasdaq 100 | **Verified** | FRED `NASDAQ100` (from 1986-01-02) | — |
| Intermarket: S&P 500 | **Partial** | FRED `SP500` (only 2016-11-28 onward, by licence) | — |
| Intermarket: copper | **Partial (monthly)** | FRED `PCOPPUSDM` (IMF, monthly, from 1992) | World Bank Pink Sheet copper (monthly, from 1960) |
| Positioning (CFTC COT) | **Verified** | CFTC Public Reporting API | CFTC yearly history zip files |
| On-chain (market cap, MVRV, active addresses; realised cap/price derived) | **Verified access; licence text not readable** | Coin Metrics Community API | blockchain.com charts (market cap, addresses only; terms put charts in paid plans) |

## Core series

### BTC/USD

| Candidate | Coverage (measured) | Unattended access | Storage rights | Price type, close time | Result |
| --- | --- | --- | --- | --- | --- |
| Bitstamp `GET /api/v2/ohlc/btcusd/?step=86400&limit=1000&start=<unix>` | 2011-08-18 to 2026-11-30, 5,584 daily bars, no missing days | JSON, no key | API page: "Bitstamp allows the incorporation and redistribution of our exchange data for commercial purposes." Limit 400 req/s, 10,000 per 10 min. General terms page returned an empty body. | Exchange last trade; UTC day 00:00–24:00, timestamp is bar start | **Primary** |
| Coinbase Exchange `GET /products/BTC-USD/candles?granularity=86400` (300 bars per request) | 2015-07-20 to 2026-11-30, 4,152 daily bars, no missing days | JSON, no key | Market Data Terms: use is "exclusively for you or your entity's personal or research purposes"; no redistribution; no building indexes or benchmarks from it | Exchange last trade; UTC day, bar start; rows newest first; includes the unfinished current day | **Cross-check and fill series** |
| Binance `GET /api/v3/klines?symbol=BTCUSDT` | From 2017-08-17 | JSON, no key | Not checked | Quoted in USDT, not USD: a different currency, so it is not a like-for-like cross-check | Rejected |
| Kraken `GET /0/public/OHLC?pair=XBTUSD&interval=1440` | Returns only the latest 720 bars | JSON, no key | Not checked | | Rejected (no history) |
| Yahoo `BTC-USD` | From 2014-09-17 | JSON | Terms bar automated collection (see Yahoo below) | | Rejected |
| FRED `CBBTCUSD` | From 2014-12-01 | JSON | FRED notes: "Reproduction of Coinbase data in any form is prohibited except with the prior written permission of Coinbase." Close is 5 PM Pacific, not UTC | | Rejected (Coinbase direct is better) |

The Bitstamp/Coinbase pair is like for like: both are `spot`, BTC priced in USD, and close on the same UTC day boundary. Their overlap from 2015-07-20 is far above the 250-observation minimum (FR-D4).

The `history_start` of 2013-01-01 is met by Bitstamp alone. Before 2015-07-20, BTC is single-source.

### Gold and silver

| Candidate | Coverage (measured) | Unattended access | Storage rights | Price type, close time | Result |
| --- | --- | --- | --- | --- | --- |
| Stooq `q/d/l/?s=xauusd` and `?s=gld.us` | — | **Fails**: HTML page "This site requires JavaScript to verify your browser" | — | — | Rejected |
| Dukascopy datafeed `datafeed.dukascopy.com/datafeed/XAUUSD/<year>/BID_candles_day_1.bi5` (also `XAGUSD`) | Gold from at least 2003, silver at least 2024 (both measured); the current year is not in the yearly file (404) | LZMA binary, readable with the Python standard library. **Throttled**: HTTP 429 after about six requests, still 429 several minutes later | **Fails**: terms §3 forbid any "'scraper,' 'robot,' 'bot,' 'spider'" without "prior express written consent", and forbid using the site "to construct a database of any kind". §4 does allow "your own personal, non-commercial use". | Bid price; UTC day; includes weekend rows with near-zero volume; prices in thousandths | Rejected unless Dukascopy gives written consent |
| Yahoo chart API `query1.finance.yahoo.com/v8/finance/chart/<symbol>` | GLD 2004-11-18, IAU 2005-01-28, SLV 2006-04-28, `GC=F` and `SI=F` 2000-08-30; `XAUUSD=X` "delisted" | JSON, no key (an undocumented endpoint) | **Fails**: terms §2(d) forbid accessing "or collect[ing] data ... using any automated means ... for any purpose without our express, prior permission" | ETFs: 16:00 New York close, with adjusted close. Futures: COMEX front-month continuation, no stated roll rule | Rejected under §4.3 (see Gaps, option A) |
| Tiingo (free Starter tier) | Not measured (no key in `.env`) | Needs a free key | **Fails**: ToS §1.6(a), free tier: "you may not write, save, archive, back up, or otherwise retain Tiingo Data in any persistent or durable storage". Forex and metals coverage not stated. | | Rejected |
| Alpha Vantage (free key) | Free tier gets only the latest 100 daily points ("'full' outputsize is available to premium keys"); 25 requests a day | Needs a key | Terms (PDF) not readable | | Rejected (no history) |
| LBMA `prices.lbma.org.uk/json/gold_pm.json`, `silver.json` | — | **Fails**: HTTP 403 HTML | LBMA prices are licensed | Benchmark auction | Rejected |
| FRED LBMA series (`GOLDAMGBD228NLBM`) | — | Series no longer exists (HTTP 400) | | | Rejected |
| Deutsche Bundesbank `BBEX3.D.XAU...` | Only a Deutsche Mark Frankfurt fixing ending 1998 | JSON/CSV, no key | | | Rejected (no USD series) |
| SPDR Gold Shares `GLD_US_archive_EN.csv` | — | Returns a PDF, not CSV | | | Rejected |
| iShares SLV fund history download | — | Returns an HTML page | | | Rejected |
| World Bank Pink Sheet `CMO-Historical-Data-Monthly.xlsx` | Gold, silver and copper monthly from 1960. The file at the URL probed ends 2024-12; the current file is linked from worldbank.org/en/research/commodity-markets (next update 2026-12-02) | XLSX, no key | Data catalog: World Bank datasets are under "Creative Commons Attribution 4.0 International license (CC-BY 4.0)" by default; attribution required | Monthly average | **Passes, as `monthly_context` only** (never a daily cross-check, PRD §4.2) |

**Result:** no free source passes all four tests for daily gold or silver, whether spot, benchmark, ETF or futures. This is the "gap reported to the owner" case in PRD §7 1a; the options are under Gaps.

### ASX 200

| Candidate | Coverage (measured) | Unattended access | Storage rights | Result |
| --- | --- | --- | --- | --- |
| Yahoo `^AXJO` | From 1992-11-22, Sydney close | JSON | Fails (Yahoo terms) | Rejected under §4.3 |
| Yahoo ASX ETFs `STW.AX` (from 2008-01-01), `IOZ.AX` (from 2010-12-06) | As listed | JSON | Fails (Yahoo terms) | Rejected under §4.3 |
| Stooq | — | Fails (browser check) | — | Rejected |
| FRED | No ASX 200 series | — | — | — |

**Result:** gap. The index itself is S&P-licensed, and no free source passes the terms test.

### AUD/USD

| Candidate | Coverage | Access | Storage rights | Price type | Result |
| --- | --- | --- | --- | --- | --- |
| FRED `DEXUSAL` | 1971-01-04 to 2026-11-20 (FRED metadata), weekly update | JSON API, FRED key | FRED terms; Federal Reserve H.10 data, no third-party copyright note | Noon New York buying rate, USD per AUD, business days | **Primary** |
| Yahoo `AUDUSD=X` | From 2006-05-15 | JSON | Fails (Yahoo terms) | London-time daily | Rejected |

`DEXUSAL` lags by about a week (H.10 is published weekly). Its `available_at` must come from ALFRED vintage dates (663 vintages, first 2014-03-18), not the observation date.

## Macro (FRED / ALFRED)

All of these come through the FRED API with `FRED_API_KEY`; vintages come through `series/vintagedates` and `realtime_start`/`realtime_end`. FRED terms: third-party series may be used for "your own personal use"; using them for anything else needs the data owner's consent. Series with a copyright note are marked.

| Need | Series | Freq | Range (FRED metadata) | ALFRED vintages (count, first) | Note |
| --- | --- | --- | --- | --- | --- |
| 10y nominal yield | `DGS10` | D | 1962-01-02 – 2026-11-25 | 5,159, 2005-06-28 | |
| 10y real yield | `DFII10` | D | 2003-01-02 – 2026-11-25 | 5,141, 2005-10-12 | |
| 2y yield | `DGS2` | D | 1976-06-01 – 2026-11-25 | 5,160, 2005-06-28 | |
| Breakeven 10y | `T10YIE` | D | 2003-01-02 – 2026-11-27 | 3,175, 2014-01-27 | |
| 5y5y forward inflation | `T5YIFR` | D | 2003-01-02 – 2026-11-27 | 3,174, 2014-01-27 | optional |
| CPI | `CPIAUCSL` | M | 1947-01-01 – 2026-10-01 | 671, 1972-07-21 | revised; use vintages |
| Fed funds | `DFF` (daily), `FEDFUNDS` (monthly) | D / M | 1954-07-01 – | 5,174 / 366 | |
| Fed balance sheet | `WALCL` | W | 2002-12-18 – 2026-11-25 | 803, 2011-07-07 | |
| M2 | `M2SL` | M | 1959-01-01 – 2026-10-01 | 1,933, 1980-02-08 | revised; use vintages |
| Trade-weighted dollar | `DTWEXBGS` | D | 2006-01-02 – 2026-11-20 | 408, 2019-02-04 | weekly publication |
| VIX | `VIXCLS` | D | 1990-01-02 – 2026-11-26 | 3,982, 2010-11-22 | © Cboe, reprinted with permission |
| Unemployment | `UNRATE` | M | 1948-01-01 – 2026-10-01 | 801, 1960-03-15 | revised; use vintages |

Before the first vintage date, `available_at` cannot come from ALFRED. Phase 1b must define a release-lag rule for those years in `config/curation.yaml` and flag the rows as estimated.

Fallback: no other free source carries vintages. If the FRED API is down, the last good snapshot stays in use (FR-D7).

## Intermarket

| Need | Chosen | Coverage | Note |
| --- | --- | --- | --- |
| Nasdaq 100 | FRED `NASDAQ100` | 1986-01-02 – 2026-11-27 | © Nasdaq; personal use under FRED terms |
| S&P 500 | FRED `SP500` | 2016-11-28 – 2026-11-25 only | © S&P: "Reproduction of S&P 500 in any form is prohibited except with the prior written permission". Personal local use only; ten years of history. Yahoo `^GSPC` (from 1970) fails the terms test. |
| Copper | FRED `PCOPPUSDM` (IMF, monthly) | 1992-01-01 – 2026-09-01 | Daily copper is only available on Yahoo `HG=F`, which fails the terms test. Monthly is `monthly_context`. |

## Positioning (CFTC Commitments of Traders)

| Item | Detail |
| --- | --- |
| Primary | Public Reporting API (`publicreporting.cftc.gov`, no key): legacy futures-only `6dca-aqww`; disaggregated `72hh-3qpy` (gold, silver); traders in financial futures `gpe5-46if` (BTC) |
| Fallback | Yearly zip files at `cftc.gov/files/dea/history/` (e.g. `fut_disagg_txt_2024.zip`, `fut_fin_txt_2024.zip`), both returned zip data |
| Coverage | Gold `088691`: legacy from 1986-01-15, disaggregated 2006-06-13 – 2026-11-17 (1,067 reports). Silver `084691`: disaggregated 2006-06-13 – 2026-11-17 (1,067). CME Bitcoin `133741`: 2018-04-10 – 2026-11-17 (450) |
| Rights | US government publication. The CFTC says the API lets users "export the data for your use"; "As long as you are not overusing the API, you should be able to use the API without a token." |
| Timing | Report date is the Tuesday position date. The release day must come from the CFTC release schedule (normally Friday 15:30 ET), shifted for holidays. The 2026-11-24 report (Thanksgiving week) had not been published at probe time. |

## On-chain (BTC)

| Metric | Source | First non-null | Note |
| --- | --- | --- | --- |
| Price, market cap | Coin Metrics `PriceUSD`, `CapMrktCurUSD` | 2010-07-18 | |
| MVRV | Coin Metrics `CapMVRVCur` | 2010-07-18 | |
| Active addresses | Coin Metrics `AdrActCnt` | 2009-01-03 | |
| Supply | Coin Metrics `SplyCur` | 2009-01-03 | |
| Realised cap | Coin Metrics `CapRealUSD` | — | **Not free**: "not available with supplied credentials" (HTTP 403) |
| Realised cap (derived) | `CapMrktCurUSD / CapMVRVCur` | 2010-07-18 | Exact by definition of MVRV, but a derived series; it gets its own id (`BTC.onchain.realised_cap_derived`) |
| Realised price (derived) | derived realised cap / `SplyCur` | 2010-07-18 | Same |
| Cohort metrics (short- and long-term holder cost basis, SOPR) | bitcoin-data.com free API | 2022-11-30 only | **Fails coverage** (four years, inside the holdout). Per PRD §4.3, cohort metrics are not used. |

Access: `community-api.coinmetrics.io/v4`, no key. Rate limit from response headers: 6,000 requests per 20-second sliding window. **Licence:** the Community terms page now redirects to Talos (which acquired Coin Metrics) and the API documentation is behind a login, so the current licence text could not be read on 2026-11-30. Coin Metrics previously published Community data under CC BY-NC 4.0 (non-commercial use with attribution), which would allow this use. That earlier licence is not verified here; the owner should confirm, or the series stay flagged.

Fallback: blockchain.com charts API returned JSON for market cap and unique addresses, but its pricing page puts "Charts" in paid plans only, so it is not a compliant fallback. No free fallback for MVRV.

## Gaps for the owner (gold, silver, ASX 200)

Every free daily source for gold, silver and the ASX 200 that works from a script is either Yahoo, whose terms forbid automated collection, or Dukascopy, whose terms forbid bots without written consent. PRD §4.3 says not to continue with these series until the owner chooses. Options:

| Option | What it means | Gold/silver | ASX 200 | Cost / effort | Risk |
| --- | --- | --- | --- | --- | --- |
| A. Accept Yahoo knowingly | Use Yahoo's chart endpoint for GLD, SLV, IAU (tradable) and `GC=F`, `SI=F` (futures), and `^AXJO`, at low volume, personal use only, with the terms breach recorded in PRD §8 | Daily ETF and futures; no true spot | Index from 1992 | None | Breaches Yahoo's terms; undocumented endpoint can change or be blocked without notice |
| B. Ask Dukascopy for consent | Email Dukascopy asking for written permission to script-download XAU/XAG daily candles for private use, at a throttled rate | True spot (bid) from 2003, UTC days | Not covered | One email; wait for an answer | They may refuse or not reply; throttling is aggressive |
| C. Manual file drop | The owner downloads a CSV by hand from a site that allows personal downloads, saves it into an inbox folder, and `tt data update` ingests it | Whatever the owner can download | Same | A few minutes per week or month | Not unattended; data is only as fresh as the last download |
| D. Monthly only | Use the World Bank Pink Sheet for metals now; no daily metals, no ASX 200 | Monthly context only | None | None | Chartbook, Brandt/Severino-style work and fills on metals impossible |

Recommendation: start B now, since it is the only route to true daily spot with clean rights. Use C as the fallback for metals and the ASX 200 if consent doesn't come. Choose A only if the owner accepts the terms risk. Paid sources are excluded by the cost constraint.

### Owner decision (2026-11-30)

The owner accepts the terms risk of Dukascopy and Yahoo for private, personal use:

| Series | Source | Type | Use |
| --- | --- | --- | --- |
| `XAU.spot.dukascopy`, `XAG.spot.dukascopy` | Dukascopy datafeed, throttled (about one request a minute for backfill, then one a day), raw files cached so each year is fetched once | `spot` | Analysis and charts |
| `XAU.tradable.GLD`, `XAU.tradable.IAU`, `XAG.tradable.SLV` | Yahoo chart API | `tradable` | Simulated fills |
| `XAU.futures.GC`, `XAG.futures.SI` | Yahoo `GC=F`, `SI=F` | `futures` | Context only (no roll rule) |
| `ASX200.spot.yahoo`, `ASX200.tradable.STW` | Yahoo `^AXJO`, `STW.AX` | `spot` (index), `tradable` | Analysis; fills |

**Backfill by hand, then update from another provider?** Yes, the pipeline can do that. But the two parts must be the same series from the same vendor. If the Dukascopy history were followed by Yahoo updates, the series would change type (spot to ETF or futures), close time (UTC midnight to New York close) and level (futures basis, ETF fees) at the join. Charts and signals would see a false jump there. So:

- **Preferred:** Dukascopy for both history and updates. Its throttling hits bursts, and a daily update is one small request.
- **If scripted Dukascopy access is blocked:** the owner exports the same Dukascopy daily data by hand from its website into an inbox folder (manual drop). This works for the backlog and for catch-ups.
- **Joining two vendors** is a splice. It becomes its own series id (e.g. `XAU.spot.spliced`) with a recorded join date and alignment rule, and is never presented as the original.

Cross-checks: none of these pairs is like for like (spot vs ETF vs futures), so the metals and ASX 200 are flagged `single_source` (FR-D4).

## Notes for Phase 1b adapters

- Bitstamp and Coinbase timestamps are bar starts (UTC). Coinbase returns newest first and includes the unfinished current day; drop any bar whose `bar_end` is after fetch time.
- Coinbase serves at most 300 bars per request; Bitstamp serves 1,000.
- FRED: one request may span at most 2,000 vintage dates (HTTP 400 otherwise), so ALFRED backfills run in windows; FRED reports a row's realtime start no earlier than the window start. A `.` value means no value in that vintage (e.g. CPI before its 1994 rebasing).
- CFTC: the API has no release-date field; release times come from the rule and overrides in `curation.yaml` (ARCHITECTURE.md §4.5).
- Dukascopy (if used) returns prices in thousandths, field order open, close, low, high, volume; weekend rows have near-zero volume; the current year needs monthly files; 429 throttling needs a slow, cached fetch.
- Yahoo (if used) returns HTTP 200 JSON with `"result": null` and an error object for unknown symbols; treat that as a fetch failure.
- The World Bank file link changes each month; the adapter must read the current link from the commodity markets page or the owner must update config.
- FRED series with copyright notes (`VIXCLS`, `SP500`, `NASDAQ100`, `PCOPPUSDM`) are personal use only; nothing in this project redistributes them.
- No source tested needs a key except FRED. Tiingo's free tier forbids storage, so `TIINGO_API_KEY` is not needed.

## Phase 1b.3 checks (2026-12-07)

Probed from WSL with scripted requests; the decisions are in PRD §8.

| Source | Check | Result |
| --- | --- | --- |
| Dukascopy XAUUSD | Hourly candles for May 2025 aggregated into UTC days against the 2025 day file; minute candles for 2025-05-05 against the same | Identical open, high, low and close on every day once zero-volume flat placeholder candles are dropped (volumes agree to float32 precision). Day candles are UTC midnight to midnight. |
| Dukascopy XAUUSD | Weekday candles with zero volume, 1999–2010 | 1999–2002: closed on US holidays and on some other days, volume about 100 times later levels; looks like a different underlying feed. From 2003 to 2010: volume on every weekday except 1 January 2003, including 25 December and Good Friday. Spot history therefore starts 2003-01-01. |
| Dukascopy datafeed | Throttling after a long day of requests (2026-12-07) | After about 80 history downloads and a few probes in one afternoon, connections timed out for at least 15 minutes, then requests got HTTP 429. The adapter therefore waits 60, 120 and 240 seconds between retries; a run that still fails keeps the files it got, and the next `tt data update` carries on. |
| Dukascopy datafeed | Block lasting more than a day (2026-12-08 to 2026-12-09) | Every request from about 07:15 UTC on 2026-12-08 to 01:10 UTC on 2026-12-09 failed: connection errors, timeouts or HTTP 429. Before that, isolated files got through about every 8 minutes. Updates every 30–45 minutes did not help and may have prolonged the block. At 01:20 UTC on 2026-12-09, a plain request still got HTTP 429 while the same request with a Chrome User-Agent and a dukascopy.com Referer got 200. One update run with those headers (owner's call, a one-off; not kept in the code) fetched gold 2006–2010 in about three minutes, then got HTTP 503 even with the headers. Backfill stopped at gold 2003–2010 and silver 2003–2009; leave a few days before the next attempt. |
| Dukascopy XAUUSD, XAGUSD | Weekdays without a traded candle, 2003-2026 (day files 2003-2025, hour files Jan-Oct 2026) | Both metals agree on every date. None 2004-2012. Good Friday every year 2013-2026; Christmas 2013, 2015, 2020; 1 January 2003, 2016, 2021; 2021-12-24. All other weekdays traded. These dates, plus expected Good Fridays to 2031, form `config/calendars/metals_spot.yaml`. The first version of this row wrongly extended the 1999-2010 result to all years. |
| Dukascopy | Throttling | HTTP 503 or 429 after two to six quick requests, lasting about a minute; occasional dropped connections. 20 seconds between requests gets most files through. Year files are not published for the current year, month files not for the current month. |
| Yahoo `GC=F` | Daily bars against Yahoo 1-hour bars, 2026-12-01 to 2026-12-04 | Daily open, high and low equal the 18:00–17:00 New York (CME trade date) aggregate, not the calendar day (2026-12-01: daily low 3613.1 = trade-day low; calendar-day low 3594.8). The daily close is the settlement price. |
| Yahoo | Trading days against holiday rules | NYSE rules match every GLD and SLV trading day 2004-11-18 to 2026-12-04. `^AXJO` (from 1992-11-23) and `STW.AX` match the ASX rules apart from special closures (1999-12-31, 2010-04-26, 2011-04-26, 2022-09-22) and Yahoo data gaps (e.g. 2011-03-14, 2011-08-01, 2025-10-24 for STW). `GC=F` and `SI=F` have no bar on NYSE holidays (six exceptions since 2000). |
| Yahoo | Timestamps in full histories | GLD, IAU, SLV 09:30 New York; `GC=F`, `SI=F` 00:00, 07:20 or 09:30 New York; `^AXJO` 10:00, newest bar 16:25 Sydney; `STW.AX` 10:00, newest bar 15:59 Sydney. Closes are split-adjusted (IAU 2010 and 2021, SLV 2008 splits); dividends listed separately. |
| Yahoo | User-Agent | The default httpx User-Agent gets HTTP 429; `Mozilla/5.0` gets 200. The adapter sends `Mozilla/5.0`. |
| Coin Metrics | Licence | The Community terms page redirects to Talos; the API documentation has no terms. The `coinmetrics/data` repository README: "Data is made available under the CC BY-NC 4.0 license." The owner accepts this for private, non-commercial use. |
| Coin Metrics | Day convention | `time` = D is the UTC day ending 00:00 on D+1: PriceUSD for 2024-03-29 is 69917.04 against Coinbase and Bitstamp closes of 69903 for that UTC day. Realised cap and price are curated as fields `realised_cap_derived` and `realised_price_derived` of `BTC.onchain.coinmetrics`. |
| World Bank | Publication | The file updated 2026-12-02 already held November 2026. The xlsx link is read from the commodity markets page. |

import shutil
from datetime import date, time
from pathlib import Path

import pytest
import yaml

from tt.config import ConfigError, content_hash, load_config, load_secrets, load_settings

REPO_ROOT = Path(__file__).resolve().parents[1]
BITSTAMP = "BTC.spot.bitstamp"
COINBASE = "BTC.spot.coinbase"


@pytest.fixture
def config_root(tmp_path: Path) -> Path:
    shutil.copytree(REPO_ROOT / "config", tmp_path / "config")
    return tmp_path


def replace_config(root: Path, filename: str, old: str, new: str) -> None:
    path = root / "config" / filename
    original = path.read_text(encoding="utf-8")
    assert old in original
    path.write_text(original.replace(old, new, 1), encoding="utf-8")


def test_load_real_config() -> None:
    config = load_config(REPO_ROOT)
    btc = config.instruments["BTC"]
    for series_id in (BITSTAMP, COINBASE):
        series = btc.series[series_id]
        assert (series.type, series.ccy, series.units) == ("spot", "USD", "BTC")
        assert series.calendar == btc.calendar == "24x7"
        assert series.session == btc.session
        assert series.weekend == "keep"
    assert btc.session.timezone.key == "UTC"
    assert btc.session.open == time.min
    assert btc.session.close is None
    assert btc.cross_check == ((BITSTAMP, COINBASE),)
    assert btc.fill_series == BITSTAMP
    assert btc.history_start == date(2013, 1, 1)
    assert btc.timeframes == ("1d", "1w", "1M")
    assert config.curation.bar_delay_minutes == {
        "bitstamp": 5,
        "coinbase": 5,
        "dukascopy": 15,
        "yahoo": 60,
    }
    assert config.curation.cross_check_close_pct == 0.005
    assert config.curation.cross_check_min_overlap == 250
    assert config.curation.cross_check_min_share == 0.99
    assert config.curation.cross_check_start == date(2018, 1, 1)
    assert config.curation.jump_pct == {"BTC": 0.25, "XAU": 0.07, "XAG": 0.12, "ASX200": 0.07}
    assert config.settings.holdout_start == date(2022, 1, 1)
    assert config.settings.holdout_end == date(2025, 12, 31)
    assert config.settings.stale_after_hours == 36
    assert config.settings.execution_delay_minutes == 0
    assert config.settings.cost_stress == (1, 2, 3)
    assert config.settings.costs_bps[BITSTAMP] == 25
    assert config.settings.costs_bps["XAU.tradable.GLD"] == 5
    assert config.settings.q_value_cap == 0.10
    assert config.settings.costs_bps["ASX200.tradable.STW"] == 10
    assert config.calendars["24x7"] == frozenset()
    assert config.bar_calendar("24x7").weekdays == frozenset(range(7))


@pytest.mark.parametrize(
    ("field", "value"),
    [("open", '"9:30"'), ("open", '"24:00"'), ("close", '"16:15:00"'), ("timezone", "unknown")],
)
def test_invalid_session(config_root: Path, field: str, value: str) -> None:
    path = config_root / "config" / "instruments.yaml"
    content = yaml.safe_load(path.read_text(encoding="utf-8"))
    session = {"timezone": "UTC", "open": "00:00", "close": "24:00"}
    session[field] = yaml.safe_load(value)
    content["instruments"]["BTC"]["session"] = session
    path.write_text(yaml.safe_dump(content), encoding="utf-8")
    with pytest.raises(ConfigError, match=rf"instruments\.yaml.*session\.{field}"):
        load_config(config_root)


def test_unknown_calendar_weekday(config_root: Path) -> None:
    path = config_root / "config" / "calendars" / "24x7.yaml"
    path.write_text("holidays: []\nweekdays: [mon, thurs]\n", encoding="utf-8")
    with pytest.raises(ConfigError, match=r"24x7\.yaml.*weekdays.*thurs"):
        load_config(config_root)


def test_series_session_and_calendar_overrides(config_root: Path) -> None:
    path = config_root / "config" / "calendars" / "nyse.yaml"
    path.write_text(
        "holidays: [2024-03-29]\nweekdays: [mon, tue, wed, thu, fri]\n", encoding="utf-8"
    )
    replace_config(
        config_root,
        "instruments.yaml",
        f"{BITSTAMP}:",
        f"{BITSTAMP}:\n        calendar: nyse\n        weekend: fold\n"
        '        session: {timezone: America/New_York, open: "09:30", close: "16:00"}',
    )

    config = load_config(config_root)
    btc = config.instruments["BTC"]
    series = btc.series[BITSTAMP]
    assert (series.calendar, series.weekend) == ("nyse", "fold")
    assert series.session.timezone.key == "America/New_York"
    assert (series.session.open, series.session.close) == (time(9, 30), time(16))
    assert config.bar_calendar("nyse").weekdays == frozenset(range(5))
    assert btc.series[COINBASE].session == btc.session


@pytest.mark.parametrize("series_id", ["BTC.tradable.bitstamp", "XAU.spot.bitstamp"])
def test_series_id_must_match_type_and_instrument(config_root: Path, series_id: str) -> None:
    replace_config(config_root, "instruments.yaml", f"{BITSTAMP}:", f"{series_id}:")
    with pytest.raises(ConfigError) as error:
        load_config(config_root)
    assert "instruments.yaml" in str(error.value)
    assert series_id in str(error.value)


def test_unknown_series_type(config_root: Path) -> None:
    replace_config(
        config_root,
        "instruments.yaml",
        f"{BITSTAMP}:\n        type: spot",
        "BTC.cash.bitstamp:\n        type: cash",
    )
    with pytest.raises(ConfigError) as error:
        load_config(config_root)
    assert "instruments.yaml" in str(error.value)
    assert "BTC.cash.bitstamp" in str(error.value)


@pytest.mark.parametrize(
    ("old", "new", "bitstamp_id"),
    [
        (
            f"{BITSTAMP}:\n        type: spot",
            "BTC.tradable.bitstamp:\n        type: tradable",
            "BTC.tradable.bitstamp",
        ),
        ("ccy: USD", "ccy: AUD", BITSTAMP),
        ("units: BTC", "units: satoshi", BITSTAMP),
        ("price: last_trade", "price: midpoint", BITSTAMP),
    ],
    ids=["type", "ccy", "units", "price"],
)
def test_cross_check_requires_matching_series(
    config_root: Path, old: str, new: str, bitstamp_id: str
) -> None:
    replace_config(config_root, "instruments.yaml", old, new)
    if bitstamp_id != BITSTAMP:
        replace_config(config_root, "instruments.yaml", f"[{BITSTAMP},", f"[{bitstamp_id},")
    with pytest.raises(ConfigError) as error:
        load_config(config_root)
    assert "instruments.yaml" in str(error.value)
    assert bitstamp_id in str(error.value)
    assert COINBASE in str(error.value)


@pytest.mark.parametrize(
    ("old", "new", "key"),
    [
        (f"[{BITSTAMP},", "[BTC.spot.unknown,", "cross_check"),
        (f"fill_series: {BITSTAMP}", "fill_series: BTC.spot.unknown", "fill_series"),
    ],
)
def test_unknown_series_reference(config_root: Path, old: str, new: str, key: str) -> None:
    replace_config(config_root, "instruments.yaml", old, new)
    with pytest.raises(ConfigError) as error:
        load_config(config_root)
    assert "instruments.yaml" in str(error.value)
    assert key in str(error.value)
    assert "BTC.spot.unknown" in str(error.value)


def test_futures_fill_series_rejected(config_root: Path) -> None:
    replace_config(
        config_root,
        "instruments.yaml",
        "fill_series: XAU.tradable.GLD",
        "fill_series: XAU.futures.GC",
    )
    with pytest.raises(ConfigError, match=r"instruments\.yaml.*fill_series.*futures"):
        load_config(config_root)


def test_unknown_calendar(config_root: Path) -> None:
    replace_config(config_root, "instruments.yaml", "calendar: 24x7", "calendar: unknown")
    with pytest.raises(ConfigError, match=r"instruments\.yaml.*calendar"):
        load_config(config_root)


def test_holdout_start_after_end(config_root: Path) -> None:
    replace_config(config_root, "settings.yaml", "start: 2022-01-01", "start: 2026-01-01")
    with pytest.raises(ConfigError, match=r"settings\.yaml.*holdout"):
        load_config(config_root)


def test_invalid_yaml_date_names_the_key(config_root: Path) -> None:
    replace_config(config_root, "settings.yaml", "start: 2022-01-01", "start: 2022-02-30")
    with pytest.raises(ConfigError) as error:
        load_config(config_root)
    assert "settings.yaml" in str(error.value)
    assert "start" in str(error.value)


def test_load_settings_without_other_config(tmp_path: Path) -> None:
    directory = tmp_path / "config"
    directory.mkdir()
    (directory / "settings.yaml").write_text(
        "holdout: {start: 2022-01-01, end: 2025-12-31}\n"
        "stale_after_hours: 36\nseed: 1\nexecution_delay_minutes: 59\n"
        "cost_stress: [1, 4]\ncosts_bps: {BTC.spot.bitstamp: 0, XAU.tradable.GLD: 2499.5}\n"
        "verdicts: {q_value_max: 0.10}\n",
        encoding="utf-8",
    )
    settings = load_settings(tmp_path)
    assert settings.execution_delay_minutes == 59
    assert settings.cost_stress == (1, 4)
    assert settings.costs_bps == {BITSTAMP: 0.0, "XAU.tradable.GLD": 2499.5}
    assert settings.q_value_cap == 0.10
    assert isinstance(settings.q_value_cap, float)


@pytest.mark.parametrize(
    "verdicts",
    [
        None,
        {},
        [],
        {"q_value_max": None},
        {"q_value_max": True},
        {"q_value_max": "0.1"},
        {"q_value_max": 0},
        {"q_value_max": -0.1},
        {"q_value_max": 1.01},
        {"q_value_max": float("nan")},
        {"q_value_max": float("inf")},
    ],
)
def test_invalid_verdict_settings(config_root: Path, verdicts: object) -> None:
    path = config_root / "config/settings.yaml"
    content = yaml.safe_load(path.read_text(encoding="utf-8"))
    if verdicts is not None:
        content["verdicts"] = verdicts
    else:
        content.pop("verdicts", None)
    path.write_text(yaml.safe_dump(content), encoding="utf-8")
    with pytest.raises(ConfigError, match=r"settings\.yaml.*verdicts"):
        load_settings(config_root)


def test_q_value_cap_cannot_exceed_prd_limit(config_root: Path) -> None:
    replace_config(config_root, "settings.yaml", "q_value_max: 0.10", "q_value_max: 0.11")
    with pytest.raises(ConfigError, match=r"verdicts\.q_value_max.*PRD.*0\.10"):
        load_settings(config_root)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("execution_delay_minutes", None),
        ("execution_delay_minutes", "-1"),
        ("execution_delay_minutes", "true"),
        ("execution_delay_minutes", "1.5"),
        ("execution_delay_minutes", '"1"'),
        ("cost_stress", None),
        ("cost_stress", "1"),
        ("cost_stress", "[]"),
        ("cost_stress", "[1, 0]"),
        ("cost_stress", "[1, -2]"),
        ("cost_stress", "[true, 2]"),
        ("cost_stress", "[1, 2.0]"),
        ("cost_stress", '[1, "2"]'),
        ("cost_stress", "[1, 2, 2]"),
        ("cost_stress", "[1, 3, 2]"),
        ("cost_stress", "[2, 3]"),
        ("costs_bps", None),
        ("costs_bps", "[]"),
        ("costs_bps", "{true: 5}"),
    ],
)
def test_invalid_execution_settings(config_root: Path, key: str, value: str | None) -> None:
    path = config_root / "config/settings.yaml"
    content = yaml.safe_load(path.read_text(encoding="utf-8"))
    if value is None:
        del content[key]
    else:
        content[key] = yaml.safe_load(value)
    path.write_text(yaml.safe_dump(content), encoding="utf-8")
    with pytest.raises(ConfigError, match=rf"settings\.yaml.*{key}"):
        load_settings(config_root)


@pytest.mark.parametrize("cost", ["-0.01", "true", '"25"', ".nan", ".inf", "-.inf", "2500", "2501"])
def test_invalid_cost(config_root: Path, cost: str) -> None:
    replace_config(config_root, "settings.yaml", "[1, 2, 3]", "[1, 4]")
    replace_config(config_root, "settings.yaml", f"{BITSTAMP}: 25", f"{BITSTAMP}: {cost}")
    with pytest.raises(ConfigError, match=r"settings\.yaml.*costs_bps\.BTC\.spot\.bitstamp"):
        load_settings(config_root)


@pytest.mark.parametrize("series_id", ["BTC.spot.unknown", "AUDUSD.spot.fred"])
def test_cost_requires_configured_bar_series(config_root: Path, series_id: str) -> None:
    replace_config(config_root, "settings.yaml", "costs_bps:", f"costs_bps:\n  {series_id}: 1")
    with pytest.raises(ConfigError, match=r"settings\.yaml.*costs_bps") as error:
        load_config(config_root)
    assert series_id in str(error.value)


@pytest.mark.parametrize(("series_id", "cost"), [(BITSTAMP, 25), ("XAU.tradable.IAU", 5)])
def test_fill_and_tradable_series_require_cost(
    config_root: Path, series_id: str, cost: int
) -> None:
    replace_config(config_root, "settings.yaml", f"  {series_id}: {cost}\n", "")
    with pytest.raises(ConfigError, match=r"settings\.yaml.*costs_bps") as error:
        load_config(config_root)
    assert series_id in str(error.value)


def test_content_hash_golden_value(tmp_path: Path) -> None:
    path = tmp_path / "example.yaml"
    path.write_text("b: 2\na: 2013-01-01\n", encoding="utf-8")
    assert content_hash(path) == "d60a73b45e2b84f433bc251b4b272b376e56e2e53b4cf540e592967da2972e0a"


def test_curation_hash_ignores_comments_and_order(config_root: Path) -> None:
    path = config_root / "config" / "curation.yaml"
    original_hash = content_hash(path)
    parsed = yaml.safe_load(path.read_text(encoding="utf-8"))
    reordered = {key: parsed[key] for key in reversed(parsed)}
    path.write_text("# A comment\n" + yaml.safe_dump(reordered, sort_keys=False), encoding="utf-8")
    assert content_hash(path) == original_hash
    replace_config(config_root, "curation.yaml", "bitstamp: 5", "bitstamp: 6")
    assert content_hash(path) != original_hash


def test_dotenv_secret_is_redacted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    value = "abc123secret"
    (tmp_path / ".env").write_text(f'# comment\n\nFRED_API_KEY="{value}"\n', encoding="utf-8")
    secrets = load_secrets(tmp_path)
    secret = secrets.fred_api_key
    assert secret is not None
    assert secret.reveal() == value
    assert str(secret) == repr(secret) == "Secret('***')"
    assert value not in str(secrets)
    assert value not in repr(secrets)


@pytest.mark.parametrize(("env_value", "expected"), [("fromenv", "fromenv"), ("", None)])
def test_environment_overrides_dotenv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, env_value: str, expected: str | None
) -> None:
    (tmp_path / ".env").write_text("FRED_API_KEY='fromfile'\n", encoding="utf-8")
    monkeypatch.setenv("FRED_API_KEY", env_value)
    secret = load_secrets(tmp_path).fred_api_key
    assert (secret.reveal() if secret is not None else None) == expected


@pytest.mark.parametrize("dotenv", ["FRED_API_KEY=\n", None])
def test_secret_can_be_unset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dotenv: str | None
) -> None:
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    if dotenv is not None:
        (tmp_path / ".env").write_text(dotenv, encoding="utf-8")
    assert load_secrets(tmp_path).fred_api_key is None


def test_load_real_observations_and_releases() -> None:
    config = load_config(REPO_ROOT)
    assert len(config.observations) == 22
    gold = config.observations["XAU.positioning.cftc"]
    silver = config.observations["XAG.positioning.cftc"]
    assert gold.fields == silver.fields
    assert len(gold.fields) == 14
    assert (gold.id, gold.instrument, gold.type, gold.source) == (
        "XAU.positioning.cftc",
        "XAU",
        "positioning",
        "cftc",
    )
    assert (gold.symbol, gold.frequency, gold.units, gold.dataset) == (
        "088691",
        "weekly",
        "contracts",
        "72hh-3qpy",
    )
    cpi = config.observations["US.macro.CPIAUCSL"]
    assert cpi.symbol == "CPIAUCSL"
    assert cpi.fields == {}
    assert cpi.dataset is None
    assert config.calendar_from["us_federal"] == date(1960, 1, 1)
    assert config.calendar_from["24x7"] is None
    assert config.calendar_through["us_federal"] == date(2031, 12, 31)
    assert config.calendar_through["24x7"] is None
    assert date(2021, 6, 18) in config.calendars["us_federal"]
    assert config.curation.releases is not None
    assert config.curation.releases.fred_times == {}
    assert len(config.curation.releases.cftc.overrides) == 22


def test_load_coinmetrics_observation() -> None:
    config = load_config(REPO_ROOT)
    series = config.observations["BTC.onchain.coinmetrics"]
    assert (series.instrument, series.type, series.source) == ("BTC", "onchain", "coinmetrics")
    assert (series.symbol, series.frequency, series.units) == ("btc", "daily", "mixed")
    assert series.fields == {
        "price_usd": "PriceUSD",
        "market_cap_usd": "CapMrktCurUSD",
        "mvrv": "CapMVRVCur",
        "active_addresses": "AdrActCnt",
        "supply": "SplyCur",
        "realised_cap_derived": "CapRealUSD_derived",
        "realised_price_derived": "PriceRealUSD_derived",
    }


@pytest.mark.parametrize("delay", ["-1", "1.5", "true", '"24"'])
def test_coinmetrics_delay_must_be_a_nonnegative_integer(config_root: Path, delay: str) -> None:
    replace_config(config_root, "curation.yaml", "delay_hours: 24", f"delay_hours: {delay}")
    with pytest.raises(ConfigError, match=r"curation\.yaml.*releases\.coinmetrics\.delay_hours"):
        load_config(config_root)


def test_coinmetrics_release_required_only_when_configured(config_root: Path) -> None:
    replace_config(config_root, "curation.yaml", "  coinmetrics: { delay_hours: 24 }\n", "")
    with pytest.raises(ConfigError, match=r"curation\.yaml.*releases\.coinmetrics"):
        load_config(config_root)
    path = config_root / "config" / "instruments.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    del data["observations"]["BTC.onchain.coinmetrics"]
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    load_config(config_root)


def test_only_spx_has_alfred_disabled() -> None:
    observations = load_config(REPO_ROOT).observations

    assert observations["SPX.spot.fred"].alfred is False
    assert all(
        series.alfred is True for key, series in observations.items() if key != "SPX.spot.fred"
    )


def test_load_without_observations_or_releases(config_root: Path) -> None:
    for filename, section in (("instruments.yaml", "observations"), ("curation.yaml", "releases")):
        path = config_root / "config" / filename
        path.write_text(
            path.read_text(encoding="utf-8").split(f"\n{section}:")[0], encoding="utf-8"
        )
    config = load_config(config_root)
    assert config.observations == {}
    assert config.curation.releases is None


@pytest.mark.parametrize(
    ("old", "new", "key"),
    [
        ("AUDUSD.spot.fred:", "AUDUSD.cash.fred:", "observations.AUDUSD.cash.fred.type"),
        ("AUDUSD.spot.fred:", "AUDUSD.spot:", "observations.AUDUSD.spot"),
        ("    dataset: 72hh-3qpy", "    # dataset: 72hh-3qpy", "XAU.positioning.cftc.dataset"),
        (
            "source: fred, symbol: DEXUSAL",
            "source: fred, fields: {}, symbol: DEXUSAL",
            "AUDUSD.spot.fred.fields",
        ),
        ("AUDUSD.spot.fred:", f"{BITSTAMP}:", f"observations.{BITSTAMP}"),
        ("frequency: daily", "frequency: hourly", "AUDUSD.spot.fred.frequency"),
        (
            "source: fred, symbol: DEXUSAL",
            "source: fred, dataset: null, symbol: DEXUSAL",
            "AUDUSD.spot.fred.dataset",
        ),
        ("    fields: *disaggregated", "    fields: {}", "XAG.positioning.cftc.fields"),
        (
            "    source: cftc",
            "    source: cftc\n    alfred: false",
            "observations.XAU.positioning.cftc.alfred",
        ),
        (
            "source: fred, symbol: DEXUSAL",
            'source: fred, alfred: "no", symbol: DEXUSAL',
            "observations.AUDUSD.spot.fred.alfred",
        ),
    ],
    ids=[
        "unknown-type",
        "malformed-id",
        "cftc-without-dataset",
        "fred-with-fields",
        "duplicate-id",
        "unknown-frequency",
        "fred-with-dataset",
        "empty-cftc-fields",
        "alfred-on-cftc",
        "non-boolean-alfred",
    ],
)
def test_invalid_observation_config(config_root: Path, old: str, new: str, key: str) -> None:
    replace_config(config_root, "instruments.yaml", old, new)
    with pytest.raises(ConfigError) as error:
        load_config(config_root)
    assert "instruments.yaml" in str(error.value)
    assert key in str(error.value)


@pytest.mark.parametrize(
    ("old", "new", "key"),
    [
        ("timezone: America/New_York", "timezone: unknown", "releases.timezone"),
        ("times: {}", 'times: {US.macro.UNKNOWN: "08:30"}', "releases.fred.times.US.macro.UNKNOWN"),
        (
            "times: {}",
            'times: {XAU.positioning.cftc: "08:30"}',
            "releases.fred.times.XAU.positioning.cftc",
        ),
        (
            "exact: 2023-02-24",
            "exact: 2023-02-24, not_before: 2023-02-25",
            "releases.cftc.overrides[2]",
        ),
        ("exact: 2023-02-24", "exact: 2023-01-24", "releases.cftc.overrides[2].exact"),
        ("exact: 2023-02-24", "exact: 2023-01-31", "releases.cftc.overrides[2].exact"),
        (
            "[2023-01-31, 2023-01-31]",
            "[2023-02-01, 2023-01-31]",
            "releases.cftc.overrides[2].positions",
        ),
        ("[2023-01-31, 2023-01-31]", "[2023-01-31, 2023-02-07]", "releases.cftc.overrides"),
        ("calendar: us_federal", "calendar: unknown", "releases.cftc.calendar"),
        ("72hh-3qpy:", "72hh-3qp:", "releases.cftc.backfills.72hh-3qp"),
        ("early_window_days: 365", "early_window_days: 0", "releases.fred.early_window_days"),
        ("business_days_after: 3", "business_days_after: 0", "releases.cftc.business_days_after"),
        (
            "times: {}",
            'times: {US.macro.CPIAUCSL: "8:30"}',
            "releases.fred.times.US.macro.CPIAUCSL",
        ),
        ('"15:30"', '"24:00"', "releases.cftc.time"),
    ],
    ids=[
        "timezone",
        "unknown-fred-id",
        "non-fred-id",
        "both-override-dates",
        "early-exact-override",
        "same-day-exact-override",
        "reversed-range",
        "overlap",
        "calendar",
        "unknown-backfill-dataset",
        "early-window",
        "business-days",
        "fred-time",
        "cftc-time",
    ],
)
def test_invalid_release_config(config_root: Path, old: str, new: str, key: str) -> None:
    replace_config(config_root, "curation.yaml", old, new)
    with pytest.raises(ConfigError) as error:
        load_config(config_root)
    assert "curation.yaml" in str(error.value)
    assert key in str(error.value)


@pytest.mark.parametrize("bound", ["from", "through"])
def test_cftc_calendar_requires_both_bounds(config_root: Path, bound: str) -> None:
    replace_config(config_root, "calendars/us_federal.yaml", f"\n{bound}:", f"\n# {bound}:")
    with pytest.raises(ConfigError, match=rf"curation\.yaml.*releases\.cftc\.calendar.*{bound}"):
        load_config(config_root)


def test_calendar_coverage_cannot_be_reversed(config_root: Path) -> None:
    replace_config(config_root, "calendars/us_federal.yaml", "from: 1960-01-01", "from: 2032-01-01")
    with pytest.raises(ConfigError, match=r"us_federal\.yaml.*from.*through"):
        load_config(config_root)


def test_observations_require_releases(config_root: Path) -> None:
    path = config_root / "config" / "curation.yaml"
    path.write_text(path.read_text(encoding="utf-8").split("\nreleases:")[0], encoding="utf-8")
    with pytest.raises(ConfigError, match=r"curation\.yaml.*releases"):
        load_config(config_root)


@pytest.mark.parametrize("kind", ["undecodable", "directory"])
def test_unreadable_env_counts_as_no_key(
    tmp_path: Path, kind: str, caplog: pytest.LogCaptureFixture
) -> None:
    env = tmp_path / ".env"
    if kind == "undecodable":
        env.write_bytes(b"FRED_API_KEY=\xff\xfe0123\n")
    else:
        env.mkdir()
    assert load_secrets(tmp_path).fred_api_key is None
    assert "could not read .env" in caplog.text
    assert "0123" not in caplog.text

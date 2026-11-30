import shutil
from datetime import date
from pathlib import Path

import pytest
import yaml

from tt.config import ConfigError, content_hash, load_config, load_secrets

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
    assert btc.cross_check == ((BITSTAMP, COINBASE),)
    assert btc.fill_series == COINBASE
    assert btc.history_start == date(2013, 1, 1)
    assert btc.timeframes == ("1d", "1w", "1M")
    assert config.curation.bar_delay_minutes == {"bitstamp": 5, "coinbase": 5}
    assert config.curation.cross_check_close_pct == 0.005
    assert config.curation.cross_check_min_overlap == 250
    assert config.curation.cross_check_min_share == 0.99
    assert config.curation.cross_check_start == date(2018, 1, 1)
    assert config.curation.jump_pct == {"BTC": 0.25}
    assert config.settings.holdout_start == date(2022, 1, 1)
    assert config.settings.holdout_end == date(2025, 12, 31)
    assert config.settings.stale_after_hours == 36
    assert config.calendars == {"24x7": frozenset()}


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
        (f"fill_series: {COINBASE}", "fill_series: BTC.spot.unknown", "fill_series"),
    ],
)
def test_unknown_series_reference(config_root: Path, old: str, new: str, key: str) -> None:
    replace_config(config_root, "instruments.yaml", old, new)
    with pytest.raises(ConfigError) as error:
        load_config(config_root)
    assert "instruments.yaml" in str(error.value)
    assert key in str(error.value)
    assert "BTC.spot.unknown" in str(error.value)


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

from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from stratforge_research import (
    DailyMarketData,
    MarketDataMetadata,
    MarketDataValidationError,
    PriceAdjustment,
    validate_daily_ohlcv,
)
from stratforge_research.data import REQUIRED_OHLCV_COLUMNS


@pytest.fixture
def metadata() -> MarketDataMetadata:
    return MarketDataMetadata(
        symbol="TEST",
        currency="USD",
        exchange_timezone="America/New_York",
        exchange_calendar="XNYS",
        source="synthetic",
        retrieved_at=datetime(2026, 1, 8, 0, 0, tzinfo=timezone.utc),
        price_adjustment=PriceAdjustment.SPLIT_ADJUSTED,
    )


@pytest.fixture
def valid_frame() -> pd.DataFrame:
    index = pd.DatetimeIndex(
        [
            "2026-01-05 16:00:00-05:00",
            "2026-01-06 16:00:00-05:00",
            "2026-01-07 16:00:00-05:00",
        ],
        name="bar_end",
    )
    return pd.DataFrame(
        {
            "volume": [1_000, 0, 1_250.5],
            "close": [101, 102, 103],
            "open": [100, 101, 102],
            "low": [99, 100, 101],
            "high": [102, 103, 104],
        },
        index=index,
    )


def test_validates_normalizes_and_copies_data(
    valid_frame: pd.DataFrame,
    metadata: MarketDataMetadata,
) -> None:
    original = valid_frame.copy(deep=True)

    result = validate_daily_ohlcv(valid_frame, metadata)

    assert isinstance(result, DailyMarketData)
    assert tuple(result.frame.columns) == REQUIRED_OHLCV_COLUMNS
    assert str(result.frame.index.tz) == "UTC"
    assert result.frame.index.name == "bar_end"
    assert all(dtype == "float64" for dtype in result.frame.dtypes.astype(str))
    assert result.metadata == metadata
    assert result.frame is not valid_frame
    pd.testing.assert_frame_equal(valid_frame, original)

    valid_frame.iloc[0, 0] = 99_999
    assert result.frame.iloc[0]["volume"] == 1_000

    result.frame.iloc[0, 0] = -1
    assert valid_frame.iloc[0]["volume"] == 99_999


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"symbol": ""}, "symbol"),
        ({"symbol": " TEST"}, "symbol"),
        ({"currency": "usd"}, "currency"),
        ({"currency": "US"}, "currency"),
        ({"exchange_timezone": "Not/A_Timezone"}, "exchange_timezone"),
        ({"exchange_calendar": ""}, "exchange_calendar"),
        ({"exchange_calendar": "xnys"}, "exchange_calendar"),
        ({"source": ""}, "source"),
        ({"retrieved_at": datetime(2026, 1, 8)}, "timezone-aware"),
        (
            {"retrieved_at": datetime(2026, 1, 8, tzinfo=timezone(timedelta(hours=-5)))},
            "must use UTC",
        ),
        ({"price_adjustment": "split_adjusted"}, "price_adjustment"),
    ],
)
def test_rejects_invalid_metadata(
    valid_frame: pd.DataFrame,
    metadata: MarketDataMetadata,
    changes: dict[str, object],
    message: str,
) -> None:
    invalid_metadata = replace(metadata, **changes)

    with pytest.raises(MarketDataValidationError, match=message):
        validate_daily_ohlcv(valid_frame, invalid_metadata)


def test_rejects_empty_frame(metadata: MarketDataMetadata) -> None:
    empty = pd.DataFrame(columns=REQUIRED_OHLCV_COLUMNS)

    with pytest.raises(MarketDataValidationError, match="at least one observation"):
        validate_daily_ohlcv(empty, metadata)


def test_rejects_missing_and_extra_columns(
    valid_frame: pd.DataFrame,
    metadata: MarketDataMetadata,
) -> None:
    invalid = valid_frame.drop(columns="volume").assign(adjusted_close=100.0)

    with pytest.raises(MarketDataValidationError, match="missing columns.*volume.*extra columns"):
        validate_daily_ohlcv(invalid, metadata)


def test_rejects_duplicate_columns(
    valid_frame: pd.DataFrame,
    metadata: MarketDataMetadata,
) -> None:
    invalid = valid_frame.copy()
    invalid.columns = ["volume", "close", "open", "low", "close"]

    with pytest.raises(MarketDataValidationError, match="Duplicate columns"):
        validate_daily_ohlcv(invalid, metadata)


@pytest.mark.parametrize("problem", ["wrong_name", "naive", "duplicate", "unordered", "nat"])
def test_rejects_invalid_datetime_index(
    valid_frame: pd.DataFrame,
    metadata: MarketDataMetadata,
    problem: str,
) -> None:
    invalid = valid_frame.copy()

    if problem == "wrong_name":
        invalid.index = invalid.index.rename("date")
    elif problem == "naive":
        invalid.index = invalid.index.tz_localize(None)
    elif problem == "duplicate":
        invalid.index = pd.DatetimeIndex(
            [invalid.index[0], invalid.index[0], invalid.index[2]],
            name="bar_end",
        )
    elif problem == "unordered":
        invalid = invalid.iloc[[1, 0, 2]]
    else:
        invalid.index = pd.DatetimeIndex(
            [invalid.index[0], pd.NaT, invalid.index[2]],
            name="bar_end",
        )

    with pytest.raises(MarketDataValidationError):
        validate_daily_ohlcv(invalid, metadata)


def test_rejects_multiple_bars_on_one_exchange_date(
    valid_frame: pd.DataFrame,
    metadata: MarketDataMetadata,
) -> None:
    invalid = valid_frame.iloc[:2].copy()
    invalid.index = pd.DatetimeIndex(
        ["2026-01-05 15:00:00-05:00", "2026-01-05 16:00:00-05:00"],
        name="bar_end",
    )

    with pytest.raises(MarketDataValidationError, match="Multiple daily bars"):
        validate_daily_ohlcv(invalid, metadata)


@pytest.mark.parametrize("invalid_value", [float("nan"), float("inf"), float("-inf")])
def test_rejects_missing_or_non_finite_values(
    valid_frame: pd.DataFrame,
    metadata: MarketDataMetadata,
    invalid_value: float,
) -> None:
    invalid = valid_frame.copy()
    invalid["close"] = invalid["close"].astype("float64")
    invalid.loc[invalid.index[0], "close"] = invalid_value

    with pytest.raises(MarketDataValidationError):
        validate_daily_ohlcv(invalid, metadata)


@pytest.mark.parametrize("invalid_value", ["101", True, 1 + 2j])
def test_rejects_non_real_numeric_dtypes(
    valid_frame: pd.DataFrame,
    metadata: MarketDataMetadata,
    invalid_value: object,
) -> None:
    invalid = valid_frame.copy()
    invalid["close"] = invalid_value

    with pytest.raises(MarketDataValidationError, match="real numeric dtype"):
        validate_daily_ohlcv(invalid, metadata)


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("open", 0),
        ("low", -1),
        ("high", 98),
        ("close", 103),
    ],
)
def test_rejects_invalid_prices(
    valid_frame: pd.DataFrame,
    metadata: MarketDataMetadata,
    column: str,
    value: float,
) -> None:
    invalid = valid_frame.copy()
    invalid.loc[invalid.index[0], column] = value

    with pytest.raises(MarketDataValidationError):
        validate_daily_ohlcv(invalid, metadata)


def test_accepts_zero_and_fractional_volume(
    valid_frame: pd.DataFrame,
    metadata: MarketDataMetadata,
) -> None:
    result = validate_daily_ohlcv(valid_frame, metadata)

    assert result.frame["volume"].tolist() == [1_000.0, 0.0, 1_250.5]


def test_rejects_negative_volume(
    valid_frame: pd.DataFrame,
    metadata: MarketDataMetadata,
) -> None:
    invalid = valid_frame.copy()
    invalid.loc[invalid.index[0], "volume"] = -1

    with pytest.raises(MarketDataValidationError, match="Volume must be non-negative"):
        validate_daily_ohlcv(invalid, metadata)


def test_rejects_bar_after_retrieval_time(
    valid_frame: pd.DataFrame,
    metadata: MarketDataMetadata,
) -> None:
    too_early = replace(
        metadata,
        retrieved_at=datetime(2026, 1, 6, 20, 59, tzinfo=timezone.utc),
    )

    with pytest.raises(MarketDataValidationError, match="after metadata.retrieved_at"):
        validate_daily_ohlcv(valid_frame, too_early)


def test_accepts_calendar_gaps(
    valid_frame: pd.DataFrame,
    metadata: MarketDataMetadata,
) -> None:
    gapped = valid_frame.iloc[[0, 2]].copy()

    result = validate_daily_ohlcv(gapped, metadata)

    assert len(result.frame) == 2

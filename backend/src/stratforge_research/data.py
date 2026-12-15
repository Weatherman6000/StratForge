"""Validation for provider-neutral, single-asset daily OHLCV data.

The canonical price basis is split-adjusted: prices use normalized share units
and volume uses the corresponding inverse split adjustment. Dividend income is
not modeled. The validator cannot independently prove adjustment correctness or
identify missing exchange sessions without corporate-action and calendar data.

Each ``bar_end`` timestamp is the earliest theoretical time at which the full
bar could be known. It does not guarantee when a provider actually published
the bar. A zero-volume bar is valid data, but future execution logic must not
assume that an order could be filled on it.
"""

from dataclasses import replace
from datetime import datetime, timedelta, timezone
import math
from typing import Final
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import pandas as pd
from pandas.api.types import is_bool_dtype, is_complex_dtype, is_numeric_dtype

from .models import DailyMarketData, MarketDataMetadata, PriceAdjustment


REQUIRED_OHLCV_COLUMNS: Final[tuple[str, ...]] = (
    "open",
    "high",
    "low",
    "close",
    "volume",
)
PRICE_COLUMNS: Final[tuple[str, ...]] = ("open", "high", "low", "close")


class MarketDataValidationError(ValueError):
    """Raised when market data violates the canonical daily OHLCV contract."""


def _validate_text_field(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value:
        raise MarketDataValidationError(f"Metadata '{field_name}' must be a non-empty string")
    if value != value.strip():
        raise MarketDataValidationError(
            f"Metadata '{field_name}' must not contain surrounding whitespace"
        )
    return value


def _validate_metadata(metadata: MarketDataMetadata) -> MarketDataMetadata:
    if not isinstance(metadata, MarketDataMetadata):
        raise MarketDataValidationError("metadata must be a MarketDataMetadata instance")

    _validate_text_field(metadata.symbol, "symbol")
    currency = _validate_text_field(metadata.currency, "currency")
    timezone_name = _validate_text_field(metadata.exchange_timezone, "exchange_timezone")
    calendar_name = _validate_text_field(metadata.exchange_calendar, "exchange_calendar")
    _validate_text_field(metadata.source, "source")

    if not (
        len(currency) == 3
        and currency.isascii()
        and currency.isalpha()
        and currency.isupper()
    ):
        raise MarketDataValidationError(
            "Metadata 'currency' must be a three-letter uppercase ASCII code"
        )

    try:
        ZoneInfo(timezone_name)
    except (ZoneInfoNotFoundError, ValueError) as error:
        raise MarketDataValidationError(
            f"Metadata 'exchange_timezone' is not a valid IANA timezone: {timezone_name!r}"
        ) from error

    if not calendar_name.isascii() or calendar_name != calendar_name.upper():
        raise MarketDataValidationError(
            "Metadata 'exchange_calendar' must be an uppercase ASCII identifier"
        )

    retrieved_at = metadata.retrieved_at
    if not isinstance(retrieved_at, datetime) or pd.isna(retrieved_at):
        raise MarketDataValidationError("Metadata 'retrieved_at' must be a datetime")
    if retrieved_at.tzinfo is None or retrieved_at.utcoffset() is None:
        raise MarketDataValidationError("Metadata 'retrieved_at' must be timezone-aware")
    if retrieved_at.utcoffset() != timedelta(0):
        raise MarketDataValidationError("Metadata 'retrieved_at' must use UTC")

    if (
        not isinstance(metadata.price_adjustment, PriceAdjustment)
        or metadata.price_adjustment is not PriceAdjustment.SPLIT_ADJUSTED
    ):
        raise MarketDataValidationError(
            "Metadata 'price_adjustment' must be PriceAdjustment.SPLIT_ADJUSTED"
        )

    return replace(metadata, retrieved_at=retrieved_at.astimezone(timezone.utc))


def _first_timestamp(mask: pd.Series) -> pd.Timestamp:
    return mask.index[mask.to_numpy().nonzero()[0][0]]


def validate_daily_ohlcv(
    frame: pd.DataFrame,
    metadata: MarketDataMetadata,
) -> DailyMarketData:
    """Validate and normalize single-asset daily OHLCV data.

    Required columns may arrive in any order. The returned frame is an
    independent copy with canonical column order, UTC ``bar_end`` timestamps,
    and float64 values. The input is never sorted, filled, deduplicated, or
    otherwise repaired.

    ``bar_end`` represents the earliest theoretical availability of complete
    OHLCV information, not guaranteed provider publication time. Calendar gaps
    and the correctness of split adjustments cannot yet be verified.
    """

    validated_metadata = _validate_metadata(metadata)

    if not isinstance(frame, pd.DataFrame):
        raise MarketDataValidationError("frame must be a pandas DataFrame")
    if frame.empty:
        raise MarketDataValidationError("frame must contain at least one observation")

    if frame.columns.has_duplicates:
        duplicates = frame.columns[frame.columns.duplicated()].unique().tolist()
        raise MarketDataValidationError(f"Duplicate columns are not allowed: {duplicates}")

    missing_columns = [column for column in REQUIRED_OHLCV_COLUMNS if column not in frame]
    extra_columns = [column for column in frame.columns if column not in REQUIRED_OHLCV_COLUMNS]
    if missing_columns or extra_columns:
        problems: list[str] = []
        if missing_columns:
            problems.append(f"missing columns: {missing_columns}")
        if extra_columns:
            problems.append(f"extra columns: {extra_columns}")
        raise MarketDataValidationError("Invalid OHLCV columns; " + "; ".join(problems))

    index = frame.index
    if not isinstance(index, pd.DatetimeIndex):
        raise MarketDataValidationError("frame index must be a pandas DatetimeIndex")
    if index.name != "bar_end":
        raise MarketDataValidationError("DatetimeIndex must be named 'bar_end'")
    if index.hasnans:
        raise MarketDataValidationError("bar_end index must not contain NaT")
    if index.tz is None:
        raise MarketDataValidationError("bar_end timestamps must be timezone-aware")
    if not index.is_unique:
        duplicate = index[index.duplicated()][0]
        raise MarketDataValidationError(f"Duplicate bar_end timestamp: {duplicate}")
    if not index.is_monotonic_increasing:
        raise MarketDataValidationError("bar_end timestamps must be strictly increasing")

    local_dates = index.tz_convert(validated_metadata.exchange_timezone).normalize()
    if local_dates.has_duplicates:
        duplicate_date = local_dates[local_dates.duplicated()][0].date()
        raise MarketDataValidationError(
            f"Multiple daily bars map to exchange-local date: {duplicate_date}"
        )

    utc_index = index.tz_convert("UTC")
    retrieved_at = pd.Timestamp(validated_metadata.retrieved_at)
    bars_after_retrieval = utc_index > retrieved_at
    if bars_after_retrieval.any():
        first_invalid = utc_index[bars_after_retrieval][0]
        raise MarketDataValidationError(
            f"bar_end timestamp occurs after metadata.retrieved_at: {first_invalid}"
        )

    for column in REQUIRED_OHLCV_COLUMNS:
        dtype = frame[column].dtype
        if (
            not is_numeric_dtype(dtype)
            or is_bool_dtype(dtype)
            or is_complex_dtype(dtype)
        ):
            raise MarketDataValidationError(
                f"Column {column!r} must use a real numeric dtype, got {dtype}"
            )

        missing = frame[column].isna()
        if missing.any():
            timestamp = _first_timestamp(missing)
            raise MarketDataValidationError(
                f"Column {column!r} contains a missing value at {timestamp}"
            )

    normalized = frame.loc[:, list(REQUIRED_OHLCV_COLUMNS)].copy(deep=True)
    normalized.index = utc_index.copy()
    normalized.index.name = "bar_end"
    normalized = normalized.astype({column: "float64" for column in REQUIRED_OHLCV_COLUMNS})

    for column in REQUIRED_OHLCV_COLUMNS:
        finite = normalized[column].map(math.isfinite)
        if not finite.all():
            timestamp = _first_timestamp(~finite)
            raise MarketDataValidationError(
                f"Column {column!r} contains a non-finite value at {timestamp}"
            )

    for column in PRICE_COLUMNS:
        invalid_price = normalized[column] <= 0
        if invalid_price.any():
            timestamp = _first_timestamp(invalid_price)
            raise MarketDataValidationError(
                f"Column {column!r} must contain positive prices at {timestamp}"
            )

    negative_volume = normalized["volume"] < 0
    if negative_volume.any():
        timestamp = _first_timestamp(negative_volume)
        raise MarketDataValidationError(f"Volume must be non-negative at {timestamp}")

    invalid_high_low = normalized["low"] > normalized["high"]
    if invalid_high_low.any():
        timestamp = _first_timestamp(invalid_high_low)
        raise MarketDataValidationError(f"Low exceeds high at {timestamp}")

    for column in ("open", "close"):
        below_low = normalized[column] < normalized["low"]
        if below_low.any():
            timestamp = _first_timestamp(below_low)
            raise MarketDataValidationError(
                f"Column {column!r} is below low at {timestamp}"
            )

        above_high = normalized[column] > normalized["high"]
        if above_high.any():
            timestamp = _first_timestamp(above_high)
            raise MarketDataValidationError(
                f"Column {column!r} exceeds high at {timestamp}"
            )

    return DailyMarketData(frame=normalized, metadata=validated_metadata)

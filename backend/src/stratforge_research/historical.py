"""Historical daily market-data retrieval through yfinance.

Yahoo's ordinary OHLC fields are treated as split-adjusted prices expressed in
normalized share units. ``Adj Close`` is intentionally excluded because it also
incorporates dividends and other distributions, which StratForge does not yet
model.

This provider assumption cannot be independently proven from OHLCV values.
Yahoo may revise historical adjustments, and yfinance internally replaces
missing volume with zero before returning history. Consequently, a zero-volume
observation does not prove that Yahoo observed zero trading activity, and future
execution logic must not infer liquidity from it.
"""

from collections.abc import Mapping
from datetime import date, datetime, timezone
from typing import Final

import exchange_calendars as xcals
import pandas as pd
import yfinance as yf

from .data import validate_daily_ohlcv
from .models import DailyMarketData, MarketDataMetadata, PriceAdjustment


_YAHOO_OHLCV_COLUMNS: Final[tuple[str, ...]] = (
    "Open",
    "High",
    "Low",
    "Close",
    "Volume",
)
_SUPPORTED_ASSET_TYPES: Final[frozenset[str]] = frozenset({"EQUITY", "ETF"})
_SUPPORTED_EXCHANGES_BY_CALENDAR: Final[dict[str, frozenset[str]]] = {
    "XNYS": frozenset({"ASE", "BTS", "NCM", "NGM", "NMS", "NYQ", "PCX"}),
}
_REQUEST_TIMEOUT_SECONDS: Final[float] = 10.0


class MarketDataRetrievalError(RuntimeError):
    """Raised when provider data cannot be retrieved or normalized safely."""


def _utc_now() -> datetime:
    """Return the current UTC time through a testable clock boundary."""

    return datetime.now(timezone.utc)


def _validate_request(ticker: str, start: date, end: date, calendar_name: str) -> tuple[str, str]:
    if not isinstance(ticker, str) or not ticker or ticker != ticker.strip():
        raise ValueError("ticker must be a non-empty string without surrounding whitespace")
    if not isinstance(start, date) or isinstance(start, datetime):
        raise ValueError("start must be a datetime.date")
    if not isinstance(end, date) or isinstance(end, datetime):
        raise ValueError("end must be a datetime.date")
    if start >= end:
        raise ValueError("start must be earlier than end")
    if not isinstance(calendar_name, str) or not calendar_name.strip():
        raise ValueError("calendar_name must be a non-empty string")

    normalized_calendar = calendar_name.strip().upper()
    if normalized_calendar not in _SUPPORTED_EXCHANGES_BY_CALENDAR:
        raise ValueError(
            f"Unsupported exchange calendar {normalized_calendar!r}; "
            f"supported calendars: {sorted(_SUPPORTED_EXCHANGES_BY_CALENDAR)}"
        )

    return ticker.upper(), normalized_calendar


def _provider_metadata_value(metadata: Mapping[str, object], key: str) -> str:
    value = metadata.get(key)
    if not isinstance(value, str) or not value.strip():
        raise MarketDataRetrievalError(f"Yahoo metadata is missing {key!r}")
    return value.strip()


def _normalize_yfinance_history(
    raw: pd.DataFrame,
    provider_metadata: Mapping[str, object],
    *,
    ticker: str,
    start: date,
    end: date,
    calendar_name: str,
    availability_cutoff: datetime,
) -> DailyMarketData:
    """Normalize a yfinance response and delegate OHLCV checks to the validator."""

    if not isinstance(raw, pd.DataFrame):
        raise MarketDataRetrievalError("Yahoo returned a non-DataFrame history response")
    if raw.empty:
        raise MarketDataRetrievalError(
            f"Yahoo returned no daily history for {ticker!r} in [{start}, {end})"
        )
    if not isinstance(provider_metadata, Mapping):
        raise MarketDataRetrievalError("Yahoo returned invalid history metadata")

    asset_type = _provider_metadata_value(provider_metadata, "instrumentType").upper()
    exchange_name = _provider_metadata_value(provider_metadata, "exchangeName").upper()
    exchange_timezone = _provider_metadata_value(
        provider_metadata, "exchangeTimezoneName"
    )
    currency = _provider_metadata_value(provider_metadata, "currency").upper()

    if asset_type not in _SUPPORTED_ASSET_TYPES:
        raise MarketDataRetrievalError(
            f"Unsupported Yahoo instrument type {asset_type!r} for {ticker!r}; "
            "only stocks and ETFs are supported"
        )

    compatible_exchanges = _SUPPORTED_EXCHANGES_BY_CALENDAR[calendar_name]
    if exchange_name not in compatible_exchanges:
        raise MarketDataRetrievalError(
            f"Yahoo exchange {exchange_name!r} is incompatible with "
            f"calendar {calendar_name!r}"
        )

    calendar = xcals.get_calendar(calendar_name)
    calendar_timezone = str(calendar.tz)
    if exchange_timezone != calendar_timezone:
        raise MarketDataRetrievalError(
            f"Yahoo exchange timezone {exchange_timezone!r} does not match "
            f"calendar timezone {calendar_timezone!r}"
        )
    if currency != "USD":
        raise MarketDataRetrievalError(
            f"Yahoo currency {currency!r} is unsupported for calendar {calendar_name!r}"
        )

    if raw.columns.has_duplicates:
        raise MarketDataRetrievalError("Yahoo returned duplicate history columns")
    missing_provider_columns = [
        column for column in _YAHOO_OHLCV_COLUMNS if column not in raw.columns
    ]
    if missing_provider_columns:
        raise MarketDataRetrievalError(
            f"Yahoo history is missing required columns: {missing_provider_columns}"
        )
    if not isinstance(raw.index, pd.DatetimeIndex):
        raise MarketDataRetrievalError("Yahoo history index must be a DatetimeIndex")
    if raw.index.hasnans:
        raise MarketDataRetrievalError("Yahoo history index contains NaT")

    if raw.index.tz is None:
        provider_index = raw.index
    else:
        provider_index = raw.index.tz_convert(exchange_timezone)
    session_dates = pd.Index(provider_index.date)

    outside_interval = [session for session in session_dates if not start <= session < end]
    if outside_interval:
        raise MarketDataRetrievalError(
            f"Yahoo returned session date outside requested interval [{start}, {end}): "
            f"{outside_interval[0]}"
        )
    if session_dates.has_duplicates:
        duplicate = session_dates[session_dates.duplicated()][0]
        raise MarketDataRetrievalError(f"Yahoo returned duplicate session date: {duplicate}")

    session_labels = pd.DatetimeIndex(session_dates)
    closes = calendar.closes.reindex(session_labels)
    missing_sessions = closes[closes.isna()]
    if not missing_sessions.empty:
        invalid_session = missing_sessions.index[0].date()
        raise MarketDataRetrievalError(
            f"Yahoo returned a date that is not a {calendar_name} session: {invalid_session}"
        )

    bar_end = pd.DatetimeIndex(closes.tolist(), name="bar_end")
    cutoff_timestamp = pd.Timestamp(availability_cutoff)
    incomplete = bar_end > cutoff_timestamp
    if incomplete.any():
        first_incomplete = bar_end[incomplete][0]
        raise MarketDataRetrievalError(
            f"Yahoo returned a potentially incomplete session ending at {first_incomplete}; "
            f"availability cutoff was {cutoff_timestamp}"
        )

    normalized = raw.loc[:, list(_YAHOO_OHLCV_COLUMNS)].copy(deep=True)
    normalized.columns = [column.lower() for column in _YAHOO_OHLCV_COLUMNS]
    normalized.index = bar_end

    metadata = MarketDataMetadata(
        symbol=ticker,
        currency=currency,
        exchange_timezone=exchange_timezone,
        exchange_calendar=calendar_name,
        source="yfinance",
        retrieved_at=availability_cutoff,
        price_adjustment=PriceAdjustment.SPLIT_ADJUSTED,
    )
    return validate_daily_ohlcv(normalized, metadata)


def fetch_daily_history(
    ticker: str,
    start: date,
    end: date,
    *,
    calendar_name: str = "XNYS",
) -> DailyMarketData:
    """Retrieve validated daily history for one US-listed stock or ETF.

    ``start`` is inclusive and ``end`` is exclusive. The availability cutoff is
    captured before any provider interaction, conservatively rejecting a daily
    bar whose official session close occurs while the request is in flight.

    Missing calendar sessions are preserved as gaps: this function maps only
    the observations Yahoo returned and never fabricates rows.
    """

    symbol, normalized_calendar = _validate_request(ticker, start, end, calendar_name)
    availability_cutoff = _utc_now()

    try:
        instrument = yf.Ticker(symbol)
        raw = instrument.history(
            start=start,
            end=end,
            interval="1d",
            auto_adjust=False,
            back_adjust=False,
            actions=True,
            prepost=False,
            repair=False,
            keepna=True,
            rounding=False,
            timeout=_REQUEST_TIMEOUT_SECONDS,
            raise_errors=True,
        )
        provider_metadata = instrument.get_history_metadata(repair=False)
    except Exception as error:
        raise MarketDataRetrievalError(
            f"Failed to retrieve Yahoo daily history for {symbol!r}"
        ) from error

    return _normalize_yfinance_history(
        raw,
        provider_metadata,
        ticker=symbol,
        start=start,
        end=end,
        calendar_name=normalized_calendar,
        availability_cutoff=availability_cutoff,
    )

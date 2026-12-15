from datetime import date, datetime, timezone

import pandas as pd
import pytest

import stratforge_research.historical as historical
from stratforge_research import (
    DailyMarketData,
    MarketDataRetrievalError,
    MarketDataValidationError,
    fetch_daily_history,
)


@pytest.fixture
def provider_metadata() -> dict[str, object]:
    return {
        "instrumentType": "EQUITY",
        "exchangeName": "NMS",
        "exchangeTimezoneName": "America/New_York",
        "currency": "USD",
    }


@pytest.fixture
def provider_frame() -> pd.DataFrame:
    index = pd.DatetimeIndex(
        ["2026-03-06", "2026-03-09"],
        tz="America/New_York",
        name="Date",
    )
    return pd.DataFrame(
        {
            "Open": [100.0, 102.0],
            "High": [103.0, 105.0],
            "Low": [99.0, 101.0],
            "Close": [102.0, 104.0],
            "Adj Close": [50.0, 51.0],
            "Volume": [1_000, 1_250],
            "Dividends": [0.0, 0.25],
            "Stock Splits": [0.0, 0.0],
        },
        index=index,
    )


def _install_fake_ticker(
    monkeypatch: pytest.MonkeyPatch,
    *,
    frame: pd.DataFrame,
    metadata: dict[str, object],
    events: list[str] | None = None,
    error: Exception | None = None,
) -> dict[str, object]:
    calls: dict[str, object] = {}

    class FakeTicker:
        def __init__(self, ticker: str) -> None:
            calls["ticker"] = ticker
            if events is not None:
                events.append("ticker")

        def history(self, **kwargs: object) -> pd.DataFrame:
            calls["history"] = kwargs
            if events is not None:
                events.append("history")
            if error is not None:
                raise error
            return frame

        def get_history_metadata(self, *, repair: bool) -> dict[str, object]:
            calls["metadata_repair"] = repair
            if events is not None:
                events.append("metadata")
            return metadata

    monkeypatch.setattr(historical.yf, "Ticker", FakeTicker)
    return calls


def _set_clock(
    monkeypatch: pytest.MonkeyPatch,
    value: datetime,
    events: list[str] | None = None,
) -> None:
    def fake_clock() -> datetime:
        if events is not None:
            events.append("clock")
        return value

    monkeypatch.setattr(historical, "_utc_now", fake_clock)


def test_fetches_normalizes_and_validates_daily_history(
    monkeypatch: pytest.MonkeyPatch,
    provider_frame: pd.DataFrame,
    provider_metadata: dict[str, object],
) -> None:
    events: list[str] = []
    original = provider_frame.copy(deep=True)
    cutoff = datetime(2026, 3, 10, tzinfo=timezone.utc)
    _set_clock(monkeypatch, cutoff, events)
    calls = _install_fake_ticker(
        monkeypatch,
        frame=provider_frame,
        metadata=provider_metadata,
        events=events,
    )

    result = fetch_daily_history(
        "aapl",
        date(2026, 3, 6),
        date(2026, 3, 10),
    )

    assert isinstance(result, DailyMarketData)
    assert events == ["clock", "ticker", "history", "metadata"]
    assert calls["ticker"] == "AAPL"
    assert calls["metadata_repair"] is False
    assert calls["history"] == {
        "start": date(2026, 3, 6),
        "end": date(2026, 3, 10),
        "interval": "1d",
        "auto_adjust": False,
        "back_adjust": False,
        "actions": True,
        "prepost": False,
        "repair": False,
        "keepna": True,
        "rounding": False,
        "timeout": 10.0,
        "raise_errors": True,
    }
    assert result.frame.index.tolist() == [
        pd.Timestamp("2026-03-06 21:00:00+00:00"),
        pd.Timestamp("2026-03-09 20:00:00+00:00"),
    ]
    assert result.frame["close"].tolist() == [102.0, 104.0]
    assert tuple(result.frame.columns) == ("open", "high", "low", "close", "volume")
    assert result.metadata.symbol == "AAPL"
    assert result.metadata.exchange_calendar == "XNYS"
    assert result.metadata.exchange_timezone == "America/New_York"
    assert result.metadata.currency == "USD"
    assert result.metadata.source == "yfinance"
    assert result.metadata.retrieved_at == cutoff
    pd.testing.assert_frame_equal(provider_frame, original)


def test_maps_known_early_close(
    monkeypatch: pytest.MonkeyPatch,
    provider_frame: pd.DataFrame,
    provider_metadata: dict[str, object],
) -> None:
    early_close_frame = provider_frame.iloc[:1].copy()
    early_close_frame.index = pd.DatetimeIndex(
        ["2025-11-28"], tz="America/New_York", name="Date"
    )
    etf_metadata = {
        **provider_metadata,
        "instrumentType": "ETF",
        "exchangeName": "PCX",
    }
    _set_clock(monkeypatch, datetime(2025, 11, 29, tzinfo=timezone.utc))
    _install_fake_ticker(
        monkeypatch,
        frame=early_close_frame,
        metadata=etf_metadata,
    )

    result = fetch_daily_history("SPY", date(2025, 11, 28), date(2025, 11, 29))

    assert result.frame.index.tolist() == [pd.Timestamp("2025-11-28 18:00:00+00:00")]


def test_preserves_calendar_gaps_without_fabricating_rows(
    monkeypatch: pytest.MonkeyPatch,
    provider_frame: pd.DataFrame,
    provider_metadata: dict[str, object],
) -> None:
    gapped = provider_frame.copy()
    gapped.index = pd.DatetimeIndex(
        ["2026-03-06", "2026-03-10"], tz="America/New_York", name="Date"
    )
    _set_clock(monkeypatch, datetime(2026, 3, 11, tzinfo=timezone.utc))
    _install_fake_ticker(monkeypatch, frame=gapped, metadata=provider_metadata)

    result = fetch_daily_history("AAPL", date(2026, 3, 6), date(2026, 3, 11))

    assert len(result.frame) == 2
    assert result.frame.index.tolist() == [
        pd.Timestamp("2026-03-06 21:00:00+00:00"),
        pd.Timestamp("2026-03-10 20:00:00+00:00"),
    ]


@pytest.mark.parametrize(
    ("ticker", "start", "end", "calendar_name"),
    [
        ("", date(2026, 1, 1), date(2026, 1, 2), "XNYS"),
        (" AAPL", date(2026, 1, 1), date(2026, 1, 2), "XNYS"),
        ("AAPL", date(2026, 1, 2), date(2026, 1, 2), "XNYS"),
        ("AAPL", date(2026, 1, 2), date(2026, 1, 1), "XNYS"),
        ("AAPL", date(2026, 1, 1), date(2026, 1, 2), "XLON"),
    ],
)
def test_rejects_invalid_requests(
    ticker: str,
    start: date,
    end: date,
    calendar_name: str,
) -> None:
    with pytest.raises(ValueError):
        fetch_daily_history(ticker, start, end, calendar_name=calendar_name)


def test_wraps_provider_errors(
    monkeypatch: pytest.MonkeyPatch,
    provider_frame: pd.DataFrame,
    provider_metadata: dict[str, object],
) -> None:
    _set_clock(monkeypatch, datetime(2026, 3, 10, tzinfo=timezone.utc))
    provider_error = TimeoutError("provider timed out")
    _install_fake_ticker(
        monkeypatch,
        frame=provider_frame,
        metadata=provider_metadata,
        error=provider_error,
    )

    with pytest.raises(MarketDataRetrievalError) as captured:
        fetch_daily_history("AAPL", date(2026, 3, 6), date(2026, 3, 10))

    assert captured.value.__cause__ is provider_error


def test_rejects_empty_provider_response(
    monkeypatch: pytest.MonkeyPatch,
    provider_metadata: dict[str, object],
) -> None:
    _set_clock(monkeypatch, datetime(2026, 3, 10, tzinfo=timezone.utc))
    _install_fake_ticker(
        monkeypatch,
        frame=pd.DataFrame(),
        metadata=provider_metadata,
    )

    with pytest.raises(MarketDataRetrievalError, match="no daily history"):
        fetch_daily_history("INVALID", date(2026, 3, 6), date(2026, 3, 10))


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"instrumentType": "CRYPTOCURRENCY"}, "instrument type"),
        ({"exchangeName": "LSE"}, "incompatible"),
        ({"exchangeTimezoneName": "Europe/London"}, "does not match"),
        ({"currency": "CAD"}, "currency"),
        ({"currency": None}, "missing 'currency'"),
    ],
)
def test_rejects_incompatible_provider_metadata(
    monkeypatch: pytest.MonkeyPatch,
    provider_frame: pd.DataFrame,
    provider_metadata: dict[str, object],
    changes: dict[str, object],
    message: str,
) -> None:
    _set_clock(monkeypatch, datetime(2026, 3, 10, tzinfo=timezone.utc))
    _install_fake_ticker(
        monkeypatch,
        frame=provider_frame,
        metadata={**provider_metadata, **changes},
    )

    with pytest.raises(MarketDataRetrievalError, match=message):
        fetch_daily_history("AAPL", date(2026, 3, 6), date(2026, 3, 10))


def test_rejects_date_outside_requested_interval(
    monkeypatch: pytest.MonkeyPatch,
    provider_frame: pd.DataFrame,
    provider_metadata: dict[str, object],
) -> None:
    outside = provider_frame.iloc[:1].copy()
    outside.index = pd.DatetimeIndex(
        ["2026-03-05"], tz="America/New_York", name="Date"
    )
    _set_clock(monkeypatch, datetime(2026, 3, 10, tzinfo=timezone.utc))
    _install_fake_ticker(monkeypatch, frame=outside, metadata=provider_metadata)

    with pytest.raises(MarketDataRetrievalError, match="outside requested interval"):
        fetch_daily_history("AAPL", date(2026, 3, 6), date(2026, 3, 10))


def test_rejects_non_session_provider_date(
    monkeypatch: pytest.MonkeyPatch,
    provider_frame: pd.DataFrame,
    provider_metadata: dict[str, object],
) -> None:
    weekend = provider_frame.iloc[:1].copy()
    weekend.index = pd.DatetimeIndex(
        ["2026-03-08"], tz="America/New_York", name="Date"
    )
    _set_clock(monkeypatch, datetime(2026, 3, 10, tzinfo=timezone.utc))
    _install_fake_ticker(monkeypatch, frame=weekend, metadata=provider_metadata)

    with pytest.raises(MarketDataRetrievalError, match="not a XNYS session"):
        fetch_daily_history("AAPL", date(2026, 3, 6), date(2026, 3, 10))


def test_rejects_session_not_complete_at_pre_request_cutoff(
    monkeypatch: pytest.MonkeyPatch,
    provider_frame: pd.DataFrame,
    provider_metadata: dict[str, object],
) -> None:
    current_session = provider_frame.iloc[:1].copy()
    current_session.index = pd.DatetimeIndex(
        ["2026-03-09"], tz="America/New_York", name="Date"
    )
    _set_clock(monkeypatch, datetime(2026, 3, 9, 19, 59, tzinfo=timezone.utc))
    _install_fake_ticker(
        monkeypatch,
        frame=current_session,
        metadata=provider_metadata,
    )

    with pytest.raises(MarketDataRetrievalError, match="potentially incomplete"):
        fetch_daily_history("AAPL", date(2026, 3, 9), date(2026, 3, 10))


def test_provider_independent_validator_remains_final_authority(
    monkeypatch: pytest.MonkeyPatch,
    provider_frame: pd.DataFrame,
    provider_metadata: dict[str, object],
) -> None:
    invalid = provider_frame.copy()
    invalid.loc[invalid.index[0], "High"] = 98.0
    _set_clock(monkeypatch, datetime(2026, 3, 10, tzinfo=timezone.utc))
    _install_fake_ticker(monkeypatch, frame=invalid, metadata=provider_metadata)

    with pytest.raises(MarketDataValidationError):
        fetch_daily_history("AAPL", date(2026, 3, 6), date(2026, 3, 10))

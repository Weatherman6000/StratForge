"""Deterministic quantitative research tools for StratForge."""

from .data import MarketDataValidationError, validate_daily_ohlcv
from .historical import MarketDataRetrievalError, fetch_daily_history
from .indicators import (
    log_returns,
    relative_volume,
    rolling_volatility,
    simple_returns,
    wilders_rsi,
)
from .models import DailyMarketData, MarketDataMetadata, PriceAdjustment
from .primitives import (
    ema,
    lag,
    rolling_max,
    rolling_mean,
    rolling_min,
    rolling_std,
    rolling_zscore,
    safe_divide,
)

__all__ = [
    "DailyMarketData",
    "MarketDataMetadata",
    "MarketDataRetrievalError",
    "MarketDataValidationError",
    "PriceAdjustment",
    "ema",
    "fetch_daily_history",
    "lag",
    "log_returns",
    "relative_volume",
    "rolling_max",
    "rolling_mean",
    "rolling_min",
    "rolling_std",
    "rolling_volatility",
    "rolling_zscore",
    "safe_divide",
    "simple_returns",
    "validate_daily_ohlcv",
    "wilders_rsi",
]

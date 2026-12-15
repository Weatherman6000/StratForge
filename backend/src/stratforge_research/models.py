"""Data models shared by StratForge's deterministic research tools."""

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum

import pandas as pd


class PriceAdjustment(StrEnum):
    """Supported historical price adjustment policies."""

    SPLIT_ADJUSTED = "split_adjusted"


@dataclass(frozen=True, slots=True)
class MarketDataMetadata:
    """Provenance and interpretation metadata for one asset's market data."""

    symbol: str
    currency: str
    exchange_timezone: str
    exchange_calendar: str
    source: str
    retrieved_at: datetime
    price_adjustment: PriceAdjustment


@dataclass(frozen=True, slots=True)
class DailyMarketData:
    """Validated daily OHLCV data and the metadata required to interpret it."""

    frame: pd.DataFrame
    metadata: MarketDataMetadata

"""Authoritative event-driven reference backtester for daily long-only strategies.

The engine is deliberately small and deterministic.  Completed-bar conditions
schedule day orders for the next observed evaluation-session open.  Protective
stop and take-profit rules are checked against daily OHLC ranges without
inventing intraday timestamps or paths.  Transaction costs and execution
assumptions belong to the backtest configuration, outside the strategy search
space.

Prices in ``DailyMarketData`` are observed split-adjusted prices.  Execution
records preserve those observations separately from adverse-slippage simulated
prices.  Whole-share quantities are normalized adjusted-share units; dividends
are not modeled.
"""

from dataclasses import dataclass
from datetime import datetime, timezone
from enum import StrEnum
import hashlib
import json
import math
from numbers import Integral, Real
from typing import Final, TypeAlias

import exchange_calendars as xcals
import pandas as pd

from .data import MarketDataValidationError, validate_daily_ohlcv
from .features import DEFAULT_EVALUATION_LIMITS, EvaluationLimits
from .models import DailyMarketData, MarketDataMetadata
from .strategies import (
    DEFAULT_STRATEGY_LIMITS,
    AllOf,
    AnyOf,
    ComparisonOperator,
    Condition,
    CrossCondition,
    FeatureComparison,
    IntrabarConflictPolicy,
    LongOnlyStrategy,
    Not,
    PositionComparison,
    PositionMetric,
    StrategyLimits,
    condition_contains_position,
    strategy_fingerprint,
    strategy_to_json,
    validate_strategy,
)
from .strategy_signals import evaluate_market_conditions


BACKTEST_CONFIG_SCHEMA_VERSION: Final[int] = 1
BACKTEST_ENGINE_SEMANTICS_VERSION: Final[int] = 1
_ACCOUNTING_ABSOLUTE_TOLERANCE: Final[float] = 1e-9
_ACCOUNTING_RELATIVE_TOLERANCE: Final[float] = 1e-12


class BacktestValidationError(ValueError):
    """Raised when a backtest request or configuration is invalid."""


class BacktestLimitError(RuntimeError):
    """Raised before or during a backtest when a resource limit is exceeded."""


class BacktestAccountingError(ArithmeticError):
    """Raised if cash, position, or P&L accounting identities fail."""


class SignalExecutionPolicy(StrEnum):
    NEXT_OBSERVED_OPEN = "next_observed_open"


class ZeroVolumePolicy(StrEnum):
    NO_FILL = "no_fill"


class TerminalPositionPolicy(StrEnum):
    MARK_TO_MARKET = "mark_to_market"


class OrderRetryPolicy(StrEnum):
    EXPIRE_REQUIRE_NEW_SIGNAL = "expire_require_new_signal"


class OrderSide(StrEnum):
    BUY = "buy"
    SELL = "sell"


class ExecutionStatus(StrEnum):
    FILLED = "filled"
    REJECTED_ZERO_VOLUME = "rejected_zero_volume"
    REJECTED_INSUFFICIENT_CAPITAL = "rejected_insufficient_capital"
    EXPIRED_END_OF_EVALUATION = "expired_end_of_evaluation"


class ExecutionReason(StrEnum):
    ENTRY_SIGNAL = "entry_signal"
    STRATEGY_MARKET_EXIT = "strategy_market_exit"
    STRATEGY_STATEFUL_EXIT = "strategy_stateful_exit"
    MAXIMUM_HOLDING = "maximum_holding"
    STOP_LOSS = "stop_loss"
    TAKE_PROFIT = "take_profit"


class ReferencePriceKind(StrEnum):
    SESSION_OPEN = "session_open"
    GAP_OPEN = "gap_open"
    STOP_THRESHOLD = "stop_threshold"
    TAKE_PROFIT_THRESHOLD = "take_profit_threshold"


class TradeStatus(StrEnum):
    OPEN = "open"
    CLOSED = "closed"


@dataclass(frozen=True, slots=True)
class FixedShares:
    shares: int


@dataclass(frozen=True, slots=True)
class EquityFraction:
    fraction: float


PositionSizing: TypeAlias = FixedShares | EquityFraction


@dataclass(frozen=True, slots=True)
class TransactionFeeModel:
    fixed_per_order: float = 0.0
    proportional_rate: float = 0.0


@dataclass(frozen=True, slots=True)
class SlippageModel:
    basis_points: float = 0.0


@dataclass(frozen=True, slots=True)
class ExecutionAssumptions:
    signal_execution: SignalExecutionPolicy = SignalExecutionPolicy.NEXT_OBSERVED_OPEN
    intrabar_conflict: IntrabarConflictPolicy = IntrabarConflictPolicy.STOP_FIRST
    zero_volume: ZeroVolumePolicy = ZeroVolumePolicy.NO_FILL
    terminal_position: TerminalPositionPolicy = TerminalPositionPolicy.MARK_TO_MARKET
    retry_policy: OrderRetryPolicy = OrderRetryPolicy.EXPIRE_REQUIRE_NEW_SIGNAL


@dataclass(frozen=True, slots=True)
class BacktestConfig:
    evaluation_start: datetime
    evaluation_end: datetime
    initial_capital: float
    position_sizing: PositionSizing
    fees: TransactionFeeModel = TransactionFeeModel()
    slippage: SlippageModel = SlippageModel()
    execution: ExecutionAssumptions = ExecutionAssumptions()


@dataclass(frozen=True, slots=True)
class BacktestLimits:
    max_input_rows: int = 1_000_000
    max_evaluation_rows: int = 1_000_000
    max_execution_records: int = 2_000_000
    max_trades: int = 500_000
    max_data_gaps: int = 1_000_000
    max_json_bytes: int = 1_000_000
    max_fingerprint_bytes: int = 500_000_000
    max_whole_shares: int = 1_000_000_000_000
    max_monetary_value: float = 1e18


DEFAULT_BACKTEST_LIMITS: Final[BacktestLimits] = BacktestLimits()


@dataclass(frozen=True, slots=True)
class ConditionObservation:
    path: str
    kind: str
    value: bool | None


@dataclass(frozen=True, slots=True)
class DataGap:
    expected_session: str
    expected_close: pd.Timestamp
    preceding_observed_bar_end: pd.Timestamp | None
    following_observed_bar_end: pd.Timestamp | None
    within_evaluation: bool


@dataclass(frozen=True, slots=True)
class ExecutionRecord:
    execution_id: int
    trade_id: int | None
    side: OrderSide
    reason: ExecutionReason
    secondary_reasons: tuple[ExecutionReason, ...]
    decision_bar_end: pd.Timestamp
    attempted_bar_end: pd.Timestamp | None
    status: ExecutionStatus
    reference_kind: ReferencePriceKind | None
    reference_price: float | None
    simulated_execution_price: float | None
    requested_shares: int
    filled_shares: int
    gross_notional: float
    fee: float
    slippage_cost: float
    cash_before: float
    cash_after: float
    observed_open: float | None
    observed_high: float | None
    observed_low: float | None
    observed_close: float | None
    observed_volume: float | None
    missing_expected_sessions_before: int
    intrabar_conflict: bool
    condition_observations: tuple[ConditionObservation, ...]


@dataclass(frozen=True, slots=True)
class TradeRecord:
    trade_id: int
    status: TradeStatus
    symbol: str
    quantity: int
    entry_reason: ExecutionReason
    entry_signal_bar_end: pd.Timestamp
    entry_bar_end: pd.Timestamp
    entry_reference_price: float
    entry_execution_price: float
    entry_fee: float
    entry_slippage_cost: float
    entry_condition_observations: tuple[ConditionObservation, ...]
    exit_reason: ExecutionReason | None
    exit_secondary_reasons: tuple[ExecutionReason, ...]
    exit_decision_bar_end: pd.Timestamp | None
    exit_bar_end: pd.Timestamp | None
    exit_reference_price: float | None
    exit_execution_price: float | None
    exit_fee: float
    exit_slippage_cost: float
    exit_condition_observations: tuple[ConditionObservation, ...]
    holding_bars: int
    realized_pnl: float | None
    realized_return: float | None
    terminal_unrealized_pnl: float | None
    price_return_at_terminal_close: float | None
    fee_adjusted_return_at_terminal_close: float | None
    highest_observed_price: float
    highest_observed_bar_end: pd.Timestamp
    lowest_observed_price: float
    lowest_observed_bar_end: pd.Timestamp
    maximum_favorable_excursion: float
    maximum_adverse_excursion: float
    excursion_censored: bool
    incomplete_observation_reason: str | None


@dataclass(frozen=True, slots=True)
class PositionSnapshot:
    trade_id: int
    quantity: int
    entry_execution_price: float
    entry_fee: float
    holding_bars: int
    observed_close: float
    market_value: float
    unrealized_pnl: float
    price_return_at_close: float
    fee_adjusted_return_at_close: float


@dataclass(frozen=True, slots=True)
class BacktestDiagnostics:
    entry_signals_true: int
    entry_signals_missing: int
    exit_signals_true: int
    exit_signals_missing: int
    ignored_entry_signals_while_long: int
    rejected_zero_volume: int
    rejected_insufficient_capital: int
    expired_end_of_evaluation: int
    intrabar_conflicts: int
    missing_expected_sessions: int
    missing_expected_evaluation_sessions: int
    accounting_checks: int
    warnings: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class BacktestResult:
    config: BacktestConfig
    strategy: LongOnlyStrategy
    market_metadata: MarketDataMetadata
    engine_semantics_version: int
    strategy_fingerprint: str
    strategy_document_fingerprint: str
    config_fingerprint: str
    market_data_fingerprint: str
    experiment_fingerprint: str
    consumed_data_start: pd.Timestamp
    consumed_data_end: pd.Timestamp
    consumed_rows: int
    evaluation_rows: int
    executions: tuple[ExecutionRecord, ...]
    trades: tuple[TradeRecord, ...]
    equity_curve: pd.DataFrame
    terminal_position: PositionSnapshot | None
    data_gaps: tuple[DataGap, ...]
    diagnostics: BacktestDiagnostics


@dataclass(slots=True)
class _PendingOrder:
    side: OrderSide
    reason: ExecutionReason
    secondary_reasons: tuple[ExecutionReason, ...]
    decision_bar_end: pd.Timestamp
    condition_observations: tuple[ConditionObservation, ...]


@dataclass(slots=True)
class _Position:
    trade_id: int
    quantity: int
    entry_signal_bar_end: pd.Timestamp
    entry_bar_end: pd.Timestamp
    entry_reference_price: float
    entry_execution_price: float
    entry_fee: float
    entry_slippage_cost: float
    entry_condition_observations: tuple[ConditionObservation, ...]
    bars_held: int
    highest_observed_price: float
    highest_observed_bar_end: pd.Timestamp
    lowest_observed_price: float
    lowest_observed_bar_end: pd.Timestamp


def _positive_integer(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"BacktestLimits.{name} must be an integer")
    normalized = int(value)
    if normalized <= 0:
        raise ValueError(f"BacktestLimits.{name} must be greater than zero")
    return normalized


def _finite_real(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise BacktestValidationError(f"{name} must be a real number")
    try:
        normalized = float(value)
    except (OverflowError, ValueError) as error:
        raise BacktestValidationError(f"{name} must be finite") from error
    if not math.isfinite(normalized):
        raise BacktestValidationError(f"{name} must be finite")
    return 0.0 if normalized == 0.0 else normalized


def _validate_limits(limits: BacktestLimits) -> BacktestLimits:
    if not isinstance(limits, BacktestLimits):
        raise TypeError("limits must be a BacktestLimits instance")
    for name in (
        "max_input_rows",
        "max_evaluation_rows",
        "max_execution_records",
        "max_trades",
        "max_data_gaps",
        "max_json_bytes",
        "max_fingerprint_bytes",
        "max_whole_shares",
    ):
        _positive_integer(getattr(limits, name), name)
    monetary = limits.max_monetary_value
    if isinstance(monetary, bool) or not isinstance(monetary, Real):
        raise TypeError("BacktestLimits.max_monetary_value must be a real number")
    if not math.isfinite(float(monetary)) or float(monetary) <= 0.0:
        raise ValueError(
            "BacktestLimits.max_monetary_value must be finite and greater than zero"
        )
    return limits


def _utc_datetime(value: object, name: str) -> datetime:
    if not isinstance(value, datetime) or pd.isna(value):
        raise BacktestValidationError(f"{name} must be a datetime")
    if value.tzinfo is None or value.utcoffset() is None:
        raise BacktestValidationError(f"{name} must be timezone-aware")
    return value.astimezone(timezone.utc)


def validate_backtest_config(
    config: BacktestConfig,
    *,
    limits: BacktestLimits = DEFAULT_BACKTEST_LIMITS,
) -> BacktestConfig:
    """Validate a directly constructed configuration and return canonical values."""

    checked_limits = _validate_limits(limits)
    if not isinstance(config, BacktestConfig):
        raise BacktestValidationError("config must be a BacktestConfig instance")
    start = _utc_datetime(config.evaluation_start, "evaluation_start")
    end = _utc_datetime(config.evaluation_end, "evaluation_end")
    if start >= end:
        raise BacktestValidationError("evaluation_start must be earlier than evaluation_end")
    capital = _finite_real(config.initial_capital, "initial_capital")
    if capital <= 0.0:
        raise BacktestValidationError("initial_capital must be greater than zero")
    if capital > checked_limits.max_monetary_value:
        raise BacktestValidationError("initial_capital exceeds max_monetary_value")

    sizing = config.position_sizing
    if type(sizing) is FixedShares:
        shares = sizing.shares
        if isinstance(shares, bool) or not isinstance(shares, Integral):
            raise BacktestValidationError("FixedShares.shares must be an integer")
        shares = int(shares)
        if shares <= 0:
            raise BacktestValidationError("FixedShares.shares must be greater than zero")
        if shares > checked_limits.max_whole_shares:
            raise BacktestValidationError("FixedShares.shares exceeds max_whole_shares")
        normalized_sizing: PositionSizing = FixedShares(shares)
    elif type(sizing) is EquityFraction:
        fraction = _finite_real(sizing.fraction, "EquityFraction.fraction")
        if not 0.0 < fraction <= 1.0:
            raise BacktestValidationError(
                "EquityFraction.fraction must be greater than zero and at most one"
            )
        normalized_sizing = EquityFraction(fraction)
    else:
        raise BacktestValidationError(
            "position_sizing must be FixedShares or EquityFraction"
        )

    fees = config.fees
    if not isinstance(fees, TransactionFeeModel):
        raise BacktestValidationError("fees must be a TransactionFeeModel")
    fixed_fee = _finite_real(fees.fixed_per_order, "fixed_per_order")
    fee_rate = _finite_real(fees.proportional_rate, "proportional_rate")
    if fixed_fee < 0.0 or not 0.0 <= fee_rate < 1.0:
        raise BacktestValidationError(
            "fees must be non-negative and proportional_rate must be less than one"
        )
    if fixed_fee > checked_limits.max_monetary_value:
        raise BacktestValidationError("fixed_per_order exceeds max_monetary_value")

    slippage = config.slippage
    if not isinstance(slippage, SlippageModel):
        raise BacktestValidationError("slippage must be a SlippageModel")
    basis_points = _finite_real(slippage.basis_points, "basis_points")
    if not 0.0 <= basis_points < 10_000.0:
        raise BacktestValidationError(
            "basis_points must be non-negative and less than 10,000"
        )

    execution = config.execution
    expected = ExecutionAssumptions()
    if execution != expected:
        raise BacktestValidationError(
            "The initial reference engine supports only next-observed-open, "
            "stop-first, zero-volume-no-fill, mark-to-market terminal positions, "
            "and expire-require-new-signal retry assumptions"
        )
    return BacktestConfig(
        evaluation_start=start,
        evaluation_end=end,
        initial_capital=capital,
        position_sizing=normalized_sizing,
        fees=TransactionFeeModel(fixed_fee, fee_rate),
        slippage=SlippageModel(basis_points),
        execution=expected,
    )


def backtest_config_to_dict(
    config: BacktestConfig,
    *,
    limits: BacktestLimits = DEFAULT_BACKTEST_LIMITS,
) -> dict[str, object]:
    normalized = validate_backtest_config(config, limits=limits)
    sizing: dict[str, object]
    if type(normalized.position_sizing) is FixedShares:
        sizing = {"kind": "fixed_shares", "shares": normalized.position_sizing.shares}
    else:
        sizing = {
            "kind": "equity_fraction",
            "fraction": normalized.position_sizing.fraction,
        }
    return {
        "schema_version": BACKTEST_CONFIG_SCHEMA_VERSION,
        "evaluation_start": normalized.evaluation_start.isoformat(),
        "evaluation_end": normalized.evaluation_end.isoformat(),
        "initial_capital": normalized.initial_capital,
        "position_sizing": sizing,
        "fees": {
            "fixed_per_order": normalized.fees.fixed_per_order,
            "proportional_rate": normalized.fees.proportional_rate,
        },
        "slippage": {"basis_points": normalized.slippage.basis_points},
        "execution": {
            "signal_execution": normalized.execution.signal_execution.value,
            "intrabar_conflict": normalized.execution.intrabar_conflict.value,
            "zero_volume": normalized.execution.zero_volume.value,
            "terminal_position": normalized.execution.terminal_position.value,
            "retry_policy": normalized.execution.retry_policy.value,
        },
    }


def backtest_config_to_json(
    config: BacktestConfig,
    *,
    limits: BacktestLimits = DEFAULT_BACKTEST_LIMITS,
) -> str:
    payload = backtest_config_to_dict(config, limits=limits)
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    if len(encoded.encode("utf-8")) > limits.max_json_bytes:
        raise BacktestLimitError("Backtest configuration exceeds max_json_bytes")
    return encoded


def _require_config_fields(
    value: object,
    required: set[str],
    path: str,
) -> dict[str, object]:
    if type(value) is not dict:
        raise BacktestValidationError(f"{path} must be an object")
    if not all(isinstance(key, str) for key in value):
        raise BacktestValidationError(f"{path} keys must be strings")
    actual = set(value)
    if actual != required:
        raise BacktestValidationError(
            f"{path} fields do not match schema; "
            f"missing={sorted(required - actual)}, extra={sorted(actual - required)}"
        )
    return value  # type: ignore[return-value]


def backtest_config_from_dict(
    value: object,
    *,
    limits: BacktestLimits = DEFAULT_BACKTEST_LIMITS,
) -> BacktestConfig:
    """Deserialize a strict versioned configuration dictionary."""

    root = _require_config_fields(
        value,
        {
            "schema_version",
            "evaluation_start",
            "evaluation_end",
            "initial_capital",
            "position_sizing",
            "fees",
            "slippage",
            "execution",
        },
        "root",
    )
    if root["schema_version"] != BACKTEST_CONFIG_SCHEMA_VERSION:
        raise BacktestValidationError(
            f"Unsupported backtest schema_version: {root['schema_version']!r}"
        )
    sizing_value = root["position_sizing"]
    if type(sizing_value) is not dict:
        raise BacktestValidationError("position_sizing must be an object")
    kind = sizing_value.get("kind")
    if kind == "fixed_shares":
        sizing_object = _require_config_fields(
            sizing_value, {"kind", "shares"}, "position_sizing"
        )
        sizing: PositionSizing = FixedShares(sizing_object["shares"])  # type: ignore[arg-type]
    elif kind == "equity_fraction":
        sizing_object = _require_config_fields(
            sizing_value, {"kind", "fraction"}, "position_sizing"
        )
        sizing = EquityFraction(sizing_object["fraction"])  # type: ignore[arg-type]
    else:
        raise BacktestValidationError(f"Unsupported position_sizing kind: {kind!r}")

    fees = _require_config_fields(
        root["fees"], {"fixed_per_order", "proportional_rate"}, "fees"
    )
    slippage = _require_config_fields(root["slippage"], {"basis_points"}, "slippage")
    execution = _require_config_fields(
        root["execution"],
        {
            "signal_execution",
            "intrabar_conflict",
            "zero_volume",
            "terminal_position",
            "retry_policy",
        },
        "execution",
    )
    try:
        start = datetime.fromisoformat(root["evaluation_start"])  # type: ignore[arg-type]
        end = datetime.fromisoformat(root["evaluation_end"])  # type: ignore[arg-type]
        assumptions = ExecutionAssumptions(
            signal_execution=SignalExecutionPolicy(execution["signal_execution"]),
            intrabar_conflict=IntrabarConflictPolicy(execution["intrabar_conflict"]),
            zero_volume=ZeroVolumePolicy(execution["zero_volume"]),
            terminal_position=TerminalPositionPolicy(execution["terminal_position"]),
            retry_policy=OrderRetryPolicy(execution["retry_policy"]),
        )
    except (TypeError, ValueError) as error:
        raise BacktestValidationError(
            f"Serialized backtest configuration contains an invalid value: {error}"
        ) from error
    return validate_backtest_config(
        BacktestConfig(
            evaluation_start=start,
            evaluation_end=end,
            initial_capital=root["initial_capital"],  # type: ignore[arg-type]
            position_sizing=sizing,
            fees=TransactionFeeModel(
                fees["fixed_per_order"], fees["proportional_rate"]  # type: ignore[arg-type]
            ),
            slippage=SlippageModel(slippage["basis_points"]),  # type: ignore[arg-type]
            execution=assumptions,
        ),
        limits=limits,
    )


def _reject_config_duplicates(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, item in pairs:
        if key in result:
            raise BacktestValidationError(f"Duplicate JSON object key: {key!r}")
        result[key] = item
    return result


def _reject_config_nonstandard_number(value: str) -> None:
    raise BacktestValidationError(f"Non-standard JSON numeric constant: {value}")


def backtest_config_from_json(
    value: str,
    *,
    limits: BacktestLimits = DEFAULT_BACKTEST_LIMITS,
) -> BacktestConfig:
    """Deserialize strict JSON after applying a byte limit and duplicate-key check."""

    checked_limits = _validate_limits(limits)
    if not isinstance(value, str):
        raise BacktestValidationError("Serialized backtest configuration must be a string")
    if len(value.encode("utf-8")) > checked_limits.max_json_bytes:
        raise BacktestLimitError("Backtest configuration exceeds max_json_bytes")
    try:
        parsed = json.loads(
            value,
            object_pairs_hook=_reject_config_duplicates,
            parse_constant=_reject_config_nonstandard_number,
        )
    except BacktestValidationError:
        raise
    except (json.JSONDecodeError, RecursionError) as error:
        raise BacktestValidationError(f"Malformed backtest configuration JSON: {error}") from error
    return backtest_config_from_dict(parsed, limits=checked_limits)


def backtest_config_fingerprint(
    config: BacktestConfig,
    *,
    limits: BacktestLimits = DEFAULT_BACKTEST_LIMITS,
) -> str:
    return hashlib.sha256(backtest_config_to_json(config, limits=limits).encode()).hexdigest()


def _subset_consumed_data(
    market_data: DailyMarketData,
    config: BacktestConfig,
    limits: BacktestLimits,
) -> DailyMarketData:
    if not isinstance(market_data, DailyMarketData):
        raise TypeError("market_data must be a DailyMarketData instance")
    frame = market_data.frame
    if not isinstance(frame, pd.DataFrame):
        raise MarketDataValidationError("frame must be a pandas DataFrame")
    index = frame.index
    if not isinstance(index, pd.DatetimeIndex) or index.tz is None:
        raise MarketDataValidationError(
            "frame index must be a timezone-aware pandas DatetimeIndex"
        )
    cutoff = pd.Timestamp(config.evaluation_end)
    consumed_raw = frame.loc[index.tz_convert("UTC") < cutoff].copy(deep=True)
    if consumed_raw.empty:
        raise BacktestValidationError("No market observations exist before evaluation_end")
    if len(consumed_raw) > limits.max_input_rows:
        raise BacktestLimitError(
            f"Consumed data exceeds max_input_rows ({len(consumed_raw)} > "
            f"{limits.max_input_rows})"
        )
    return validate_daily_ohlcv(consumed_raw, market_data.metadata)


def market_data_fingerprint(
    market_data: DailyMarketData,
    *,
    limits: BacktestLimits = DEFAULT_BACKTEST_LIMITS,
) -> str:
    """Hash exact validated rows and interpretation metadata using stable text values."""

    checked_limits = _validate_limits(limits)
    validated = validate_daily_ohlcv(market_data.frame, market_data.metadata)
    if len(validated.frame) > checked_limits.max_input_rows:
        raise BacktestLimitError(
            f"Market data exceeds max_input_rows ({len(validated.frame)} > "
            f"{checked_limits.max_input_rows})"
        )
    metadata = validated.metadata
    header = {
        "symbol": metadata.symbol,
        "currency": metadata.currency,
        "exchange_timezone": metadata.exchange_timezone,
        "exchange_calendar": metadata.exchange_calendar,
        "source": metadata.source,
        "retrieved_at": metadata.retrieved_at.isoformat(),
        "price_adjustment": metadata.price_adjustment.value,
        "columns": list(validated.frame.columns),
    }
    digest = hashlib.sha256()
    encoded_header = json.dumps(header, sort_keys=True, separators=(",", ":")).encode()
    digest.update(encoded_header)
    consumed_bytes = len(encoded_header)
    for timestamp, row in validated.frame.iterrows():
        record = "|".join(
            (
                pd.Timestamp(timestamp).isoformat(),
                *(float(row[column]).hex() for column in validated.frame.columns),
            )
        ).encode()
        consumed_bytes += len(record) + 1
        if consumed_bytes > checked_limits.max_fingerprint_bytes:
            raise BacktestLimitError("Market-data fingerprint exceeds max_fingerprint_bytes")
        digest.update(b"\n")
        digest.update(record)
    return digest.hexdigest()


def _strategy_document_fingerprint(
    strategy: LongOnlyStrategy,
    strategy_limits: StrategyLimits,
    feature_limits: EvaluationLimits,
) -> str:
    encoded = strategy_to_json(
        strategy, limits=strategy_limits, feature_limits=feature_limits
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def _experiment_fingerprint(
    *,
    strategy_behavior: str,
    strategy_document: str,
    config: str,
    data: str,
) -> str:
    payload = {
        "engine_semantics_version": BACKTEST_ENGINE_SEMANTICS_VERSION,
        "strategy_behavior_fingerprint": strategy_behavior,
        "strategy_document_fingerprint": strategy_document,
        "config_fingerprint": config,
        "market_data_fingerprint": data,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _collect_market_atoms(condition: Condition | None) -> tuple[FeatureComparison | CrossCondition, ...]:
    if condition is None:
        return ()
    atoms: dict[FeatureComparison | CrossCondition, None] = {}
    stack: list[Condition] = [condition]
    while stack:
        node = stack.pop()
        if type(node) in (FeatureComparison, CrossCondition):
            atoms.setdefault(node, None)
        elif type(node) in (AllOf, AnyOf):
            stack.extend(reversed(node.conditions))
        elif type(node) is Not:
            stack.append(node.condition)
    return tuple(atoms)


def _optional_bool(value: object) -> bool | None:
    if value is pd.NA or pd.isna(value):
        return None
    return bool(value)


def _compare_scalar(left: float, operator: ComparisonOperator, right: float) -> bool:
    if operator is ComparisonOperator.GREATER_THAN:
        return left > right
    if operator is ComparisonOperator.GREATER_THAN_OR_EQUAL:
        return left >= right
    if operator is ComparisonOperator.LESS_THAN:
        return left < right
    if operator is ComparisonOperator.LESS_THAN_OR_EQUAL:
        return left <= right
    if operator is ComparisonOperator.EQUAL:
        return left == right
    return left != right


def _kleene_all(values: tuple[bool | None, ...]) -> bool | None:
    if any(value is False for value in values):
        return False
    if any(value is None for value in values):
        return None
    return True


def _kleene_any(values: tuple[bool | None, ...]) -> bool | None:
    if any(value is True for value in values):
        return True
    if any(value is None for value in values):
        return None
    return False


def _evaluate_stateful_condition(
    condition: Condition,
    timestamp: pd.Timestamp,
    market_signals: dict[FeatureComparison | CrossCondition, pd.Series],
    position: _Position | None,
    close: float,
    *,
    path: str = "root",
) -> tuple[bool | None, tuple[ConditionObservation, ...]]:
    if type(condition) in (FeatureComparison, CrossCondition):
        value = _optional_bool(market_signals[condition].loc[timestamp])
        return value, (ConditionObservation(path, type(condition).__name__, value),)
    if type(condition) is PositionComparison:
        if position is None:
            raise BacktestAccountingError(
                "Position-dependent condition requires an open position"
            )
        if condition.metric is PositionMetric.BARS_HELD:
            metric = float(position.bars_held)
        else:
            # Existing strategy behavior is the price return from the simulated
            # entry price. Fee-adjusted return is reported separately.
            metric = close / position.entry_execution_price - 1.0
        value = _compare_scalar(metric, condition.operator, condition.value)
        return value, (ConditionObservation(path, condition.metric.value, value),)
    if type(condition) in (AllOf, AnyOf):
        results: list[bool | None] = []
        observations: list[ConditionObservation] = []
        for index, child in enumerate(condition.conditions):
            result, child_observations = _evaluate_stateful_condition(
                child,
                timestamp,
                market_signals,
                position,
                close,
                path=f"{path}.conditions[{index}]",
            )
            results.append(result)
            observations.extend(child_observations)
        combined = _kleene_all(tuple(results)) if type(condition) is AllOf else _kleene_any(tuple(results))
        return combined, tuple(observations)
    if type(condition) is Not:
        value, observations = _evaluate_stateful_condition(
            condition.condition,
            timestamp,
            market_signals,
            position,
            close,
            path=f"{path}.condition",
        )
        return (None if value is None else not value), observations
    raise BacktestValidationError("Unsupported stateful condition node")


def _data_gaps(
    data: DailyMarketData,
    config: BacktestConfig,
    limits: BacktestLimits,
) -> tuple[tuple[DataGap, ...], dict[pd.Timestamp, int]]:
    frame = data.frame
    calendar = xcals.get_calendar(data.metadata.exchange_calendar)
    local_dates = frame.index.tz_convert(data.metadata.exchange_timezone).normalize().tz_localize(None)
    first_label = local_dates[0]
    end_local = pd.Timestamp(config.evaluation_end).tz_convert(
        data.metadata.exchange_timezone
    ).tz_localize(None).normalize()
    expected = calendar.sessions_in_range(first_label, end_local)
    if expected.tz is not None:
        expected = expected.tz_localize(None)
    observed = pd.DatetimeIndex(local_dates)
    unexpected = observed.difference(expected)
    if not unexpected.empty:
        raise BacktestValidationError(
            "Observed bar does not map to an expected exchange session: "
            f"{unexpected[0].date().isoformat()}"
        )
    missing = expected.difference(observed)
    gaps: list[DataGap] = []
    gap_count_by_following: dict[pd.Timestamp, int] = {}
    utc_observed = frame.index
    start = pd.Timestamp(config.evaluation_start)
    end = pd.Timestamp(config.evaluation_end)
    for label in missing:
        expected_close = pd.Timestamp(calendar.session_close(label)).tz_convert("UTC")
        if expected_close >= end:
            continue
        insertion = utc_observed.searchsorted(expected_close)
        preceding = None if insertion == 0 else pd.Timestamp(utc_observed[insertion - 1])
        following = (
            None if insertion >= len(utc_observed) else pd.Timestamp(utc_observed[insertion])
        )
        gap = DataGap(
            expected_session=pd.Timestamp(label).date().isoformat(),
            expected_close=expected_close,
            preceding_observed_bar_end=preceding,
            following_observed_bar_end=following,
            within_evaluation=start <= expected_close < end,
        )
        gaps.append(gap)
        if following is not None:
            gap_count_by_following[following] = gap_count_by_following.get(following, 0) + 1
        if len(gaps) > limits.max_data_gaps:
            raise BacktestLimitError("Missing expected sessions exceed max_data_gaps")
    return tuple(gaps), gap_count_by_following


def _fee(notional: float, model: TransactionFeeModel) -> float:
    return model.fixed_per_order + model.proportional_rate * notional


def _bounded_calculation(
    value: float,
    name: str,
    limits: BacktestLimits,
) -> float:
    if not math.isfinite(value):
        raise BacktestAccountingError(f"{name} is non-finite after numerical overflow")
    if abs(value) > limits.max_monetary_value:
        raise BacktestLimitError(
            f"{name} exceeds max_monetary_value "
            f"({abs(value)} > {limits.max_monetary_value})"
        )
    return value


def _execution_price(reference: float, side: OrderSide, model: SlippageModel) -> float:
    fraction = model.basis_points / 10_000.0
    return reference * (1.0 + fraction if side is OrderSide.BUY else 1.0 - fraction)


def _entry_quantity(
    cash: float,
    execution_price: float,
    config: BacktestConfig,
    limits: BacktestLimits,
) -> int:
    sizing = config.position_sizing
    if type(sizing) is FixedShares:
        return sizing.shares
    budget = cash * sizing.fraction
    numerator = budget - config.fees.fixed_per_order
    if numerator <= 0.0:
        return 0
    denominator = execution_price * (1.0 + config.fees.proportional_rate)
    quantity = math.floor(numerator / denominator)
    return min(quantity, limits.max_whole_shares)


def _append_execution(
    records: list[ExecutionRecord],
    record: ExecutionRecord,
    limits: BacktestLimits,
) -> None:
    if len(records) >= limits.max_execution_records:
        raise BacktestLimitError("Execution records exceed max_execution_records")
    records.append(record)


def _update_extrema(position: _Position, timestamp: pd.Timestamp, *prices: float) -> None:
    for price in prices:
        if price > position.highest_observed_price:
            position.highest_observed_price = price
            position.highest_observed_bar_end = timestamp
        if price < position.lowest_observed_price:
            position.lowest_observed_price = price
            position.lowest_observed_bar_end = timestamp


def _trade_record(
    position: _Position,
    metadata: MarketDataMetadata,
    *,
    status: TradeStatus,
    exit_reason: ExecutionReason | None = None,
    exit_secondary_reasons: tuple[ExecutionReason, ...] = (),
    exit_decision_bar_end: pd.Timestamp | None = None,
    exit_bar_end: pd.Timestamp | None = None,
    exit_reference_price: float | None = None,
    exit_execution_price: float | None = None,
    exit_fee: float = 0.0,
    exit_slippage_cost: float = 0.0,
    exit_condition_observations: tuple[ConditionObservation, ...] = (),
    terminal_close: float | None = None,
    excursion_censored: bool = False,
    incomplete_reason: str | None = None,
) -> TradeRecord:
    entry_cost = position.quantity * position.entry_execution_price + position.entry_fee
    realized_pnl: float | None = None
    realized_return: float | None = None
    terminal_unrealized: float | None = None
    price_return_terminal: float | None = None
    fee_adjusted_terminal: float | None = None
    if status is TradeStatus.CLOSED:
        if exit_execution_price is None:
            raise BacktestAccountingError("Closed trade requires an exit execution price")
        exit_credit = position.quantity * exit_execution_price - exit_fee
        realized_pnl = exit_credit - entry_cost
        realized_return = realized_pnl / entry_cost
    else:
        if terminal_close is None:
            raise BacktestAccountingError("Open trade requires a terminal close")
        market_value = position.quantity * terminal_close
        terminal_unrealized = market_value - entry_cost
        price_return_terminal = terminal_close / position.entry_execution_price - 1.0
        fee_adjusted_terminal = terminal_unrealized / entry_cost
    mfe = position.highest_observed_price / position.entry_execution_price - 1.0
    mae = position.lowest_observed_price / position.entry_execution_price - 1.0
    return TradeRecord(
        trade_id=position.trade_id,
        status=status,
        symbol=metadata.symbol,
        quantity=position.quantity,
        entry_reason=ExecutionReason.ENTRY_SIGNAL,
        entry_signal_bar_end=position.entry_signal_bar_end,
        entry_bar_end=position.entry_bar_end,
        entry_reference_price=position.entry_reference_price,
        entry_execution_price=position.entry_execution_price,
        entry_fee=position.entry_fee,
        entry_slippage_cost=position.entry_slippage_cost,
        entry_condition_observations=position.entry_condition_observations,
        exit_reason=exit_reason,
        exit_secondary_reasons=exit_secondary_reasons,
        exit_decision_bar_end=exit_decision_bar_end,
        exit_bar_end=exit_bar_end,
        exit_reference_price=exit_reference_price,
        exit_execution_price=exit_execution_price,
        exit_fee=exit_fee,
        exit_slippage_cost=exit_slippage_cost,
        exit_condition_observations=exit_condition_observations,
        holding_bars=position.bars_held,
        realized_pnl=realized_pnl,
        realized_return=realized_return,
        terminal_unrealized_pnl=terminal_unrealized,
        price_return_at_terminal_close=price_return_terminal,
        fee_adjusted_return_at_terminal_close=fee_adjusted_terminal,
        highest_observed_price=position.highest_observed_price,
        highest_observed_bar_end=position.highest_observed_bar_end,
        lowest_observed_price=position.lowest_observed_price,
        lowest_observed_bar_end=position.lowest_observed_bar_end,
        maximum_favorable_excursion=mfe,
        maximum_adverse_excursion=mae,
        excursion_censored=excursion_censored,
        incomplete_observation_reason=incomplete_reason,
    )


def _accounting_check(
    *,
    equity: float,
    initial_capital: float,
    realized_pnl: float,
    unrealized_pnl: float,
) -> None:
    expected = realized_pnl + unrealized_pnl
    actual = equity - initial_capital
    if not math.isclose(
        actual,
        expected,
        rel_tol=_ACCOUNTING_RELATIVE_TOLERANCE,
        abs_tol=_ACCOUNTING_ABSOLUTE_TOLERANCE,
    ):
        raise BacktestAccountingError(
            f"Accounting identity failed: equity-initial={actual}, "
            f"realized+unrealized={expected}"
        )


def run_backtest(
    strategy: LongOnlyStrategy,
    market_data: DailyMarketData,
    config: BacktestConfig,
    *,
    limits: BacktestLimits = DEFAULT_BACKTEST_LIMITS,
    strategy_limits: StrategyLimits = DEFAULT_STRATEGY_LIMITS,
    feature_limits: EvaluationLimits = DEFAULT_EVALUATION_LIMITS,
) -> BacktestResult:
    """Execute one validated strategy over a half-open daily evaluation interval."""

    checked_limits = _validate_limits(limits)
    normalized_config = validate_backtest_config(config, limits=checked_limits)
    normalized_strategy = validate_strategy(
        strategy, limits=strategy_limits, feature_limits=feature_limits
    )
    if normalized_strategy.risk_exits.intrabar_conflict_policy is not IntrabarConflictPolicy.STOP_FIRST:
        raise BacktestValidationError(
            "The reference backtester requires conservative stop-first intrabar conflicts"
        )
    configured_exit_reason = (
        ExecutionReason.STRATEGY_STATEFUL_EXIT
        if normalized_strategy.exit_condition is not None
        and condition_contains_position(normalized_strategy.exit_condition)
        else ExecutionReason.STRATEGY_MARKET_EXIT
    )

    consumed_data = _subset_consumed_data(market_data, normalized_config, checked_limits)
    consumed_frame = consumed_data.frame
    start = pd.Timestamp(normalized_config.evaluation_start)
    end = pd.Timestamp(normalized_config.evaluation_end)
    evaluation_frame = consumed_frame.loc[
        (consumed_frame.index >= start) & (consumed_frame.index < end)
    ]
    if evaluation_frame.empty:
        raise BacktestValidationError("Evaluation interval contains no observed bars")
    if len(evaluation_frame) > checked_limits.max_evaluation_rows:
        raise BacktestLimitError(
            f"Evaluation data exceeds max_evaluation_rows ({len(evaluation_frame)} > "
            f"{checked_limits.max_evaluation_rows})"
        )

    market_atoms = tuple(
        dict.fromkeys(
            (
                *_collect_market_atoms(normalized_strategy.entry_condition),
                *_collect_market_atoms(normalized_strategy.exit_condition),
            )
        )
    )
    evaluated = evaluate_market_conditions(
        market_atoms,
        consumed_data,
        limits=strategy_limits,
        feature_limits=feature_limits,
    )
    market_signal_map = {
        atom: signal for atom, signal in zip(market_atoms, evaluated.signals, strict=True)
    }

    gaps, gap_count_by_following = _data_gaps(
        consumed_data, normalized_config, checked_limits
    )
    data_fingerprint = market_data_fingerprint(consumed_data, limits=checked_limits)
    strategy_behavior = strategy_fingerprint(
        normalized_strategy, limits=strategy_limits, feature_limits=feature_limits
    )
    strategy_document = _strategy_document_fingerprint(
        normalized_strategy, strategy_limits, feature_limits
    )
    config_fp = backtest_config_fingerprint(normalized_config, limits=checked_limits)
    experiment_fp = _experiment_fingerprint(
        strategy_behavior=strategy_behavior,
        strategy_document=strategy_document,
        config=config_fp,
        data=data_fingerprint,
    )

    cash = normalized_config.initial_capital
    cumulative_realized = 0.0
    cumulative_fees = 0.0
    cumulative_slippage = 0.0
    position: _Position | None = None
    pending: _PendingOrder | None = None
    executions: list[ExecutionRecord] = []
    trades: list[TradeRecord] = []
    equity_rows: list[dict[str, float]] = []
    equity_index: list[pd.Timestamp] = []
    next_trade_id = 1
    entry_true = entry_missing = exit_true = exit_missing = 0
    ignored_entry_long = rejected_zero = rejected_capital = expired = conflicts = checks = 0

    for timestamp, row in evaluation_frame.iterrows():
        timestamp = pd.Timestamp(timestamp)
        observed_open = float(row["open"])
        observed_high = float(row["high"])
        observed_low = float(row["low"])
        observed_close = float(row["close"])
        observed_volume = float(row["volume"])
        missing_before = gap_count_by_following.get(timestamp, 0)
        entered_this_session = False

        # A scheduled order is a day order. Failure consumes it; a new close
        # signal is required to schedule another attempt.
        if pending is not None:
            side = pending.side
            reference = observed_open
            simulated = _bounded_calculation(
                _execution_price(reference, side, normalized_config.slippage),
                "simulated_execution_price",
                checked_limits,
            )
            requested = (
                _entry_quantity(cash, simulated, normalized_config, checked_limits)
                if side is OrderSide.BUY
                else (0 if position is None else position.quantity)
            )
            gross = _bounded_calculation(
                requested * simulated, "gross_notional", checked_limits
            )
            fee = _bounded_calculation(
                _fee(gross, normalized_config.fees) if requested > 0 else 0.0,
                "transaction_fee",
                checked_limits,
            )
            cash_before = cash
            status: ExecutionStatus
            filled = 0
            trade_id = None if side is OrderSide.BUY else (None if position is None else position.trade_id)
            if observed_volume == 0.0:
                status = ExecutionStatus.REJECTED_ZERO_VOLUME
                rejected_zero += 1
                simulated_record: float | None = None
                fee_record = slippage_record = gross_record = 0.0
            elif side is OrderSide.BUY and (requested <= 0 or gross + fee > cash):
                status = ExecutionStatus.REJECTED_INSUFFICIENT_CAPITAL
                rejected_capital += 1
                simulated_record = None
                fee_record = slippage_record = gross_record = 0.0
            elif side is OrderSide.SELL and position is None:
                # State validation should prevent this; treating it as an
                # expired attempt is safer than fabricating a sale.
                status = ExecutionStatus.EXPIRED_END_OF_EVALUATION
                expired += 1
                simulated_record = None
                fee_record = slippage_record = gross_record = 0.0
            else:
                status = ExecutionStatus.FILLED
                filled = requested
                simulated_record = simulated
                gross_record = gross
                fee_record = fee
                slippage_record = requested * abs(simulated - reference)
                cumulative_fees = _bounded_calculation(
                    cumulative_fees + fee_record, "cumulative_fees", checked_limits
                )
                cumulative_slippage = _bounded_calculation(
                    cumulative_slippage + slippage_record,
                    "cumulative_slippage_cost",
                    checked_limits,
                )
                if side is OrderSide.BUY:
                    cash = _bounded_calculation(
                        cash - gross_record - fee_record, "cash", checked_limits
                    )
                    trade_id = next_trade_id
                    next_trade_id += 1
                    if trade_id > checked_limits.max_trades:
                        raise BacktestLimitError("Trades exceed max_trades")
                    position = _Position(
                        trade_id=trade_id,
                        quantity=requested,
                        entry_signal_bar_end=pending.decision_bar_end,
                        entry_bar_end=timestamp,
                        entry_reference_price=reference,
                        entry_execution_price=simulated,
                        entry_fee=fee_record,
                        entry_slippage_cost=slippage_record,
                        entry_condition_observations=pending.condition_observations,
                        bars_held=0,
                        highest_observed_price=reference,
                        highest_observed_bar_end=timestamp,
                        lowest_observed_price=reference,
                        lowest_observed_bar_end=timestamp,
                    )
                    entered_this_session = True
                else:
                    if position is None:  # pragma: no cover - guarded above
                        raise BacktestAccountingError("Sell fill requires a position")
                    _update_extrema(position, timestamp, reference)
                    cash = _bounded_calculation(
                        cash + gross_record - fee_record, "cash", checked_limits
                    )
                    trade = _trade_record(
                        position,
                        consumed_data.metadata,
                        status=TradeStatus.CLOSED,
                        exit_reason=pending.reason,
                        exit_secondary_reasons=pending.secondary_reasons,
                        exit_decision_bar_end=pending.decision_bar_end,
                        exit_bar_end=timestamp,
                        exit_reference_price=reference,
                        exit_execution_price=simulated,
                        exit_fee=fee_record,
                        exit_slippage_cost=slippage_record,
                        exit_condition_observations=pending.condition_observations,
                    )
                    cumulative_realized = _bounded_calculation(
                        cumulative_realized + (trade.realized_pnl or 0.0),
                        "cumulative_realized_pnl",
                        checked_limits,
                    )
                    trades.append(trade)
                    position = None
            _append_execution(
                executions,
                ExecutionRecord(
                    execution_id=len(executions) + 1,
                    trade_id=trade_id,
                    side=side,
                    reason=pending.reason,
                    secondary_reasons=pending.secondary_reasons,
                    decision_bar_end=pending.decision_bar_end,
                    attempted_bar_end=timestamp,
                    status=status,
                    reference_kind=ReferencePriceKind.SESSION_OPEN,
                    reference_price=reference,
                    simulated_execution_price=simulated_record,
                    requested_shares=requested,
                    filled_shares=filled,
                    gross_notional=gross_record,
                    fee=fee_record,
                    slippage_cost=slippage_record,
                    cash_before=cash_before,
                    cash_after=cash,
                    observed_open=observed_open,
                    observed_high=observed_high,
                    observed_low=observed_low,
                    observed_close=observed_close,
                    observed_volume=observed_volume,
                    missing_expected_sessions_before=missing_before,
                    intrabar_conflict=False,
                    condition_observations=pending.condition_observations,
                ),
                checked_limits,
            )
            pending = None

        # Protective rules remain active until the position actually closes.
        if position is not None:
            stop_fraction = normalized_strategy.risk_exits.stop_loss_fraction
            target_fraction = normalized_strategy.risk_exits.take_profit_fraction
            stop_reference: tuple[float, ReferencePriceKind] | None = None
            target_reference: tuple[float, ReferencePriceKind] | None = None
            if stop_fraction is not None:
                stop = position.entry_execution_price * (1.0 - stop_fraction)
                if observed_open <= stop:
                    stop_reference = (observed_open, ReferencePriceKind.GAP_OPEN)
                elif observed_low <= stop:
                    stop_reference = (stop, ReferencePriceKind.STOP_THRESHOLD)
            if target_fraction is not None:
                target = position.entry_execution_price * (1.0 + target_fraction)
                if observed_open >= target:
                    target_reference = (observed_open, ReferencePriceKind.GAP_OPEN)
                elif observed_high >= target:
                    target_reference = (target, ReferencePriceKind.TAKE_PROFIT_THRESHOLD)

            selected: tuple[ExecutionReason, float, ReferencePriceKind] | None = None
            intrabar_conflict = stop_reference is not None and target_reference is not None
            secondary: tuple[ExecutionReason, ...] = ()
            if intrabar_conflict:
                conflicts += 1
                selected = (ExecutionReason.STOP_LOSS, *stop_reference)
                secondary = (ExecutionReason.TAKE_PROFIT,)
            elif stop_reference is not None:
                selected = (ExecutionReason.STOP_LOSS, *stop_reference)
            elif target_reference is not None:
                selected = (ExecutionReason.TAKE_PROFIT, *target_reference)

            # The entry session counts as one. A later position closed at a gap
            # open does not count that new session, but a rejected zero-volume
            # attempt leaves the position exposed through the bar and does.
            opening_protective_fill = (
                selected is not None
                and selected[2] is ReferencePriceKind.GAP_OPEN
                and observed_volume > 0.0
                and not entered_this_session
            )
            if not opening_protective_fill:
                position.bars_held += 1

            if selected is not None:
                reason, reference, reference_kind = selected
                simulated = _bounded_calculation(
                    _execution_price(
                        reference, OrderSide.SELL, normalized_config.slippage
                    ),
                    "simulated_execution_price",
                    checked_limits,
                )
                requested = position.quantity
                gross = _bounded_calculation(
                    requested * simulated, "gross_notional", checked_limits
                )
                fee = _bounded_calculation(
                    _fee(gross, normalized_config.fees),
                    "transaction_fee",
                    checked_limits,
                )
                cash_before = cash
                if observed_volume == 0.0:
                    status = ExecutionStatus.REJECTED_ZERO_VOLUME
                    rejected_zero += 1
                    simulated_record = None
                    fee_record = slippage_record = gross_record = 0.0
                else:
                    status = ExecutionStatus.FILLED
                    simulated_record = simulated
                    gross_record = gross
                    fee_record = fee
                    slippage_record = requested * abs(simulated - reference)
                    cumulative_fees = _bounded_calculation(
                        cumulative_fees + fee_record,
                        "cumulative_fees",
                        checked_limits,
                    )
                    cumulative_slippage = _bounded_calculation(
                        cumulative_slippage + slippage_record,
                        "cumulative_slippage_cost",
                        checked_limits,
                    )
                    # Only the opening price and reached trigger are known to
                    # precede the protective exit. Full exit-bar high/low may
                    # occur afterward and are intentionally excluded.
                    _update_extrema(position, timestamp, observed_open, reference)
                    cash = _bounded_calculation(
                        cash + gross_record - fee_record, "cash", checked_limits
                    )
                    trade = _trade_record(
                        position,
                        consumed_data.metadata,
                        status=TradeStatus.CLOSED,
                        exit_reason=reason,
                        exit_secondary_reasons=secondary,
                        exit_decision_bar_end=timestamp,
                        exit_bar_end=timestamp,
                        exit_reference_price=reference,
                        exit_execution_price=simulated,
                        exit_fee=fee_record,
                        exit_slippage_cost=slippage_record,
                        excursion_censored=(reference_kind is not ReferencePriceKind.GAP_OPEN),
                        incomplete_reason=(
                            None
                            if reference_kind is ReferencePriceKind.GAP_OPEN
                            else (
                                "Daily OHLCV does not reveal price ordering after the "
                                "protective exit; exit-bar excursions use only the open "
                                "and reached trigger."
                            )
                        ),
                    )
                    cumulative_realized = _bounded_calculation(
                        cumulative_realized + (trade.realized_pnl or 0.0),
                        "cumulative_realized_pnl",
                        checked_limits,
                    )
                    trades.append(trade)
                    trade_id = position.trade_id
                    position = None
                _append_execution(
                    executions,
                    ExecutionRecord(
                        execution_id=len(executions) + 1,
                        trade_id=(position.trade_id if position is not None else trade_id),
                        side=OrderSide.SELL,
                        reason=reason,
                        secondary_reasons=secondary,
                        decision_bar_end=timestamp,
                        attempted_bar_end=timestamp,
                        status=status,
                        reference_kind=reference_kind,
                        reference_price=reference,
                        simulated_execution_price=simulated_record,
                        requested_shares=requested,
                        filled_shares=requested if status is ExecutionStatus.FILLED else 0,
                        gross_notional=gross_record,
                        fee=fee_record,
                        slippage_cost=slippage_record,
                        cash_before=cash_before,
                        cash_after=cash,
                        observed_open=observed_open,
                        observed_high=observed_high,
                        observed_low=observed_low,
                        observed_close=observed_close,
                        observed_volume=observed_volume,
                        missing_expected_sessions_before=missing_before,
                        intrabar_conflict=intrabar_conflict,
                        condition_observations=(),
                    ),
                    checked_limits,
                )

        if position is not None:
            _update_extrema(position, timestamp, observed_high, observed_low, observed_close)

        quantity = 0 if position is None else position.quantity
        market_value = _bounded_calculation(
            quantity * observed_close, "market_value", checked_limits
        )
        if position is None:
            unrealized = 0.0
            price_return = math.nan
            fee_adjusted_return = math.nan
            cost_basis = 0.0
        else:
            cost_basis = _bounded_calculation(
                quantity * position.entry_execution_price + position.entry_fee,
                "position_cost_basis",
                checked_limits,
            )
            unrealized = _bounded_calculation(
                market_value - cost_basis, "unrealized_pnl", checked_limits
            )
            price_return = observed_close / position.entry_execution_price - 1.0
            fee_adjusted_return = unrealized / cost_basis
        equity = _bounded_calculation(cash + market_value, "equity", checked_limits)
        _accounting_check(
            equity=equity,
            initial_capital=normalized_config.initial_capital,
            realized_pnl=cumulative_realized,
            unrealized_pnl=unrealized,
        )
        checks += 1
        equity_index.append(timestamp)
        equity_rows.append(
            {
                "observed_close": observed_close,
                "cash": cash,
                "shares": float(quantity),
                "market_value": market_value,
                "position_cost_basis": cost_basis,
                "realized_pnl": cumulative_realized,
                "unrealized_pnl": unrealized,
                "price_return_at_close": price_return,
                "fee_adjusted_unrealized_return": fee_adjusted_return,
                "cumulative_fees": cumulative_fees,
                "cumulative_slippage_cost": cumulative_slippage,
                "equity": equity,
                "exposure": 1.0 if position is not None else 0.0,
            }
        )

        entry_value, entry_observations = _evaluate_stateful_condition(
            normalized_strategy.entry_condition,
            timestamp,
            market_signal_map,
            None,
            observed_close,
        )

        if position is not None:
            if entry_value is True:
                ignored_entry_long += 1
            exit_result: bool | None = False
            observations: tuple[ConditionObservation, ...] = ()
            if normalized_strategy.exit_condition is not None:
                exit_result, observations = _evaluate_stateful_condition(
                    normalized_strategy.exit_condition,
                    timestamp,
                    market_signal_map,
                    position,
                    observed_close,
                )
                if exit_result is True:
                    exit_true += 1
                elif exit_result is None:
                    exit_missing += 1
            max_holding = normalized_strategy.risk_exits.maximum_holding_bars
            holding_triggered = (
                max_holding is not None and position.bars_held >= max_holding
            )
            if holding_triggered or exit_result is True:
                if holding_triggered:
                    reason = ExecutionReason.MAXIMUM_HOLDING
                    secondary_reasons = (
                        (configured_exit_reason,)
                        if exit_result is True
                        else ()
                    )
                else:
                    reason = configured_exit_reason
                    secondary_reasons = ()
                pending = _PendingOrder(
                    OrderSide.SELL,
                    reason,
                    secondary_reasons,
                    timestamp,
                    observations,
                )
        else:
            if entry_value is True:
                entry_true += 1
                pending = _PendingOrder(
                    OrderSide.BUY,
                    ExecutionReason.ENTRY_SIGNAL,
                    (),
                    timestamp,
                    entry_observations,
                )
            elif entry_value is None:
                entry_missing += 1

    if pending is not None:
        requested = (
            _entry_quantity(cash, float(evaluation_frame.iloc[-1]["close"]), normalized_config, checked_limits)
            if pending.side is OrderSide.BUY
            else (0 if position is None else position.quantity)
        )
        _append_execution(
            executions,
            ExecutionRecord(
                execution_id=len(executions) + 1,
                trade_id=None if position is None else position.trade_id,
                side=pending.side,
                reason=pending.reason,
                secondary_reasons=pending.secondary_reasons,
                decision_bar_end=pending.decision_bar_end,
                attempted_bar_end=None,
                status=ExecutionStatus.EXPIRED_END_OF_EVALUATION,
                reference_kind=None,
                reference_price=None,
                simulated_execution_price=None,
                requested_shares=requested,
                filled_shares=0,
                gross_notional=0.0,
                fee=0.0,
                slippage_cost=0.0,
                cash_before=cash,
                cash_after=cash,
                observed_open=None,
                observed_high=None,
                observed_low=None,
                observed_close=None,
                observed_volume=None,
                missing_expected_sessions_before=0,
                intrabar_conflict=False,
                condition_observations=pending.condition_observations,
            ),
            checked_limits,
        )
        expired += 1

    terminal_snapshot: PositionSnapshot | None = None
    if position is not None:
        terminal_close = float(evaluation_frame.iloc[-1]["close"])
        cost_basis = _bounded_calculation(
            position.quantity * position.entry_execution_price + position.entry_fee,
            "terminal_cost_basis",
            checked_limits,
        )
        market_value = _bounded_calculation(
            position.quantity * terminal_close,
            "terminal_market_value",
            checked_limits,
        )
        terminal_unrealized = _bounded_calculation(
            market_value - cost_basis,
            "terminal_unrealized_pnl",
            checked_limits,
        )
        terminal_snapshot = PositionSnapshot(
            trade_id=position.trade_id,
            quantity=position.quantity,
            entry_execution_price=position.entry_execution_price,
            entry_fee=position.entry_fee,
            holding_bars=position.bars_held,
            observed_close=terminal_close,
            market_value=market_value,
            unrealized_pnl=terminal_unrealized,
            price_return_at_close=terminal_close / position.entry_execution_price - 1.0,
            fee_adjusted_return_at_close=terminal_unrealized / cost_basis,
        )
        trades.append(
            _trade_record(
                position,
                consumed_data.metadata,
                status=TradeStatus.OPEN,
                terminal_close=terminal_close,
            )
        )

    equity_curve = pd.DataFrame(
        equity_rows,
        index=pd.DatetimeIndex(equity_index, name="bar_end"),
        dtype="float64",
    )
    equity_curve["shares"] = equity_curve["shares"].astype("int64")
    evaluation_gap_count = sum(gap.within_evaluation for gap in gaps)
    warnings: list[str] = []
    if gaps:
        warnings.append(
            "Expected exchange sessions are missing from the consumed data; next-open "
            "execution uses the next observed bar and cannot reconstruct missing prices."
        )
    if rejected_zero:
        warnings.append(
            "Zero-volume no-fill is a coarse daily-data assumption, not a realistic "
            "liquidity or fill model; provider zero may also represent missing volume."
        )
    if normalized_config.fees.fixed_per_order or normalized_config.fees.proportional_rate:
        warnings.append(
            "Accounting uses binary floating point without per-transaction currency rounding."
        )
    diagnostics = BacktestDiagnostics(
        entry_signals_true=entry_true,
        entry_signals_missing=entry_missing,
        exit_signals_true=exit_true,
        exit_signals_missing=exit_missing,
        ignored_entry_signals_while_long=ignored_entry_long,
        rejected_zero_volume=rejected_zero,
        rejected_insufficient_capital=rejected_capital,
        expired_end_of_evaluation=expired,
        intrabar_conflicts=conflicts,
        missing_expected_sessions=len(gaps),
        missing_expected_evaluation_sessions=evaluation_gap_count,
        accounting_checks=checks,
        warnings=tuple(warnings),
    )
    return BacktestResult(
        config=normalized_config,
        strategy=normalized_strategy,
        market_metadata=consumed_data.metadata,
        engine_semantics_version=BACKTEST_ENGINE_SEMANTICS_VERSION,
        strategy_fingerprint=strategy_behavior,
        strategy_document_fingerprint=strategy_document,
        config_fingerprint=config_fp,
        market_data_fingerprint=data_fingerprint,
        experiment_fingerprint=experiment_fp,
        consumed_data_start=pd.Timestamp(consumed_frame.index[0]),
        consumed_data_end=pd.Timestamp(consumed_frame.index[-1]),
        consumed_rows=len(consumed_frame),
        evaluation_rows=len(evaluation_frame),
        executions=tuple(executions),
        trades=tuple(trades),
        equity_curve=equity_curve.copy(deep=True),
        terminal_position=terminal_snapshot,
        data_gaps=gaps,
        diagnostics=diagnostics,
    )

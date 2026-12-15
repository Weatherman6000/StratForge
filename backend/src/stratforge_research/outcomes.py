"""Explicitly forward-looking outcomes for exploratory financial research.

Forward outcomes are labels aligned to their starting timestamp, not causal
features. They must never be added to the feature-expression operation catalog.
Each label also retains the ending timestamp whose price completes the return,
allowing future validation code to detect outcomes crossing chronological data
boundaries.

``overlapping`` identifies the specific interval overlap introduced by horizons
greater than one observation. General time-series dependence may still exist
for one-period returns even though their intervals do not overlap.
"""

from dataclasses import dataclass
from enum import StrEnum
from numbers import Integral
from typing import Final

import numpy as np
import pandas as pd

from .primitives import _finite_result, _validate_series, safe_divide


class OutcomeValidationError(ValueError):
    """Raised when a forward-outcome definition or object is invalid."""


class OutcomeLimitError(RuntimeError):
    """Raised before calculation when an outcome computational limit is exceeded."""


class ForwardReturnKind(StrEnum):
    SIMPLE = "simple"
    LOG = "log"


@dataclass(frozen=True, slots=True)
class OutcomeLimits:
    """Limits checked before copying or transforming a price Series."""

    max_input_rows: int = 1_000_000
    max_forward_horizon: int = 100_000


DEFAULT_OUTCOME_LIMITS: Final[OutcomeLimits] = OutcomeLimits()


@dataclass(frozen=True, slots=True)
class ForwardReturns:
    """Start-aligned forward returns and the timestamp completing each label.

    The dataclass is frozen, but its pandas Series remain mutable. Every public
    consumer must call :func:`validate_forward_returns` and use the independent
    copies it returns.
    """

    values: pd.Series
    ending_timestamps: pd.Series
    kind: ForwardReturnKind
    horizon: int
    overlapping: bool


def _positive_integer(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise OutcomeValidationError(f"{name} must be an integer")
    normalized = int(value)
    if normalized <= 0:
        raise OutcomeValidationError(f"{name} must be greater than zero")
    return normalized


def _validate_limits(limits: OutcomeLimits) -> OutcomeLimits:
    if not isinstance(limits, OutcomeLimits):
        raise TypeError("limits must be an OutcomeLimits instance")
    _positive_integer(limits.max_input_rows, "OutcomeLimits.max_input_rows")
    _positive_integer(
        limits.max_forward_horizon,
        "OutcomeLimits.max_forward_horizon",
    )
    return limits


def _validate_horizon(horizon: object, limits: OutcomeLimits) -> int:
    normalized = _positive_integer(horizon, "horizon")
    if normalized > limits.max_forward_horizon:
        raise OutcomeLimitError(
            "horizon exceeds max_forward_horizon "
            f"({normalized} > {limits.max_forward_horizon})"
        )
    return normalized


def _validate_prices(
    prices: pd.Series,
    limits: OutcomeLimits,
) -> pd.Series:
    if isinstance(prices, pd.Series) and len(prices) > limits.max_input_rows:
        raise OutcomeLimitError(
            f"prices exceed max_input_rows ({len(prices)} > {limits.max_input_rows})"
        )
    try:
        normalized = _validate_series(prices, "prices")
    except (TypeError, ValueError) as error:
        raise OutcomeValidationError(str(error)) from error
    if len(normalized) > limits.max_input_rows:
        raise OutcomeLimitError(
            f"validated prices exceed max_input_rows ({len(normalized)} > "
            f"{limits.max_input_rows})"
        )
    invalid = normalized.notna() & (normalized <= 0.0)
    if invalid.any():
        raise OutcomeValidationError("prices must contain positive non-missing values")
    return normalized


def _ending_timestamps(index: pd.DatetimeIndex, horizon: int) -> pd.Series:
    result = pd.Series(index, index=index.copy(), name="outcome_end")
    return result.shift(-horizon).copy(deep=True)


def _forward_returns(
    prices: pd.Series,
    horizon: int,
    kind: ForwardReturnKind,
    limits: OutcomeLimits,
) -> ForwardReturns:
    validated_limits = _validate_limits(limits)
    validated_horizon = _validate_horizon(horizon, validated_limits)
    normalized = _validate_prices(prices, validated_limits)
    future_prices = normalized.shift(-validated_horizon)

    if kind is ForwardReturnKind.SIMPLE:
        ratio = safe_divide(future_prices, normalized)
        with np.errstate(over="ignore", invalid="ignore"):
            values = _finite_result(ratio - 1.0)
    else:
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            current_logs = np.log(normalized)
            future_logs = np.log(future_prices)
            values = _finite_result(future_logs - current_logs)

    values.name = f"forward_{kind.value}_return_{validated_horizon}"
    return ForwardReturns(
        values=values.copy(deep=True),
        ending_timestamps=_ending_timestamps(normalized.index, validated_horizon),
        kind=kind,
        horizon=validated_horizon,
        overlapping=validated_horizon > 1,
    )


def forward_simple_returns(
    prices: pd.Series,
    horizon: int = 1,
    *,
    limits: OutcomeLimits = DEFAULT_OUTCOME_LIMITS,
) -> ForwardReturns:
    """Calculate ``P_(t+h) / P_t - 1`` as a noncausal research outcome."""

    return _forward_returns(prices, horizon, ForwardReturnKind.SIMPLE, limits)


def forward_log_returns(
    prices: pd.Series,
    horizon: int = 1,
    *,
    limits: OutcomeLimits = DEFAULT_OUTCOME_LIMITS,
) -> ForwardReturns:
    """Calculate ``log(P_(t+h)) - log(P_t)`` as a noncausal outcome."""

    return _forward_returns(prices, horizon, ForwardReturnKind.LOG, limits)


def validate_forward_returns(
    outcomes: ForwardReturns,
    *,
    limits: OutcomeLimits = DEFAULT_OUTCOME_LIMITS,
) -> ForwardReturns:
    """Validate a possibly directly constructed or mutated outcome object.

    The returned object owns independent copies. Missing outcome values are
    valid, but infinities are rejected. Ending timestamps must exactly match
    the timestamp ``horizon`` observations after each start; terminal entries
    without a future observation must be ``NaT``.
    """

    if not isinstance(outcomes, ForwardReturns):
        raise TypeError("outcomes must be a ForwardReturns instance")
    validated_limits = _validate_limits(limits)
    if not isinstance(outcomes.kind, ForwardReturnKind):
        raise OutcomeValidationError("outcomes.kind must be a ForwardReturnKind")
    horizon = _validate_horizon(outcomes.horizon, validated_limits)
    if not isinstance(outcomes.overlapping, bool):
        raise OutcomeValidationError("outcomes.overlapping must be a bool")
    if outcomes.overlapping is not (horizon > 1):
        raise OutcomeValidationError("outcomes.overlapping is inconsistent with horizon")

    if isinstance(outcomes.values, pd.Series) and len(outcomes.values) > validated_limits.max_input_rows:
        raise OutcomeLimitError(
            "outcomes.values exceed max_input_rows "
            f"({len(outcomes.values)} > {validated_limits.max_input_rows})"
        )
    try:
        values = _validate_series(outcomes.values, "outcomes.values")
    except (TypeError, ValueError) as error:
        raise OutcomeValidationError(str(error)) from error
    if len(values) > validated_limits.max_input_rows:
        raise OutcomeLimitError(
            "validated outcomes exceed max_input_rows "
            f"({len(values)} > {validated_limits.max_input_rows})"
        )

    endings = outcomes.ending_timestamps
    if not isinstance(endings, pd.Series):
        raise OutcomeValidationError("outcomes.ending_timestamps must be a pandas Series")
    if not endings.index.equals(values.index):
        raise OutcomeValidationError(
            "outcomes.ending_timestamps index must match outcomes.values exactly"
        )
    if not isinstance(endings.dtype, pd.DatetimeTZDtype) and not pd.api.types.is_datetime64_dtype(
        endings.dtype
    ):
        raise OutcomeValidationError("outcomes.ending_timestamps must contain timestamps")

    expected_endings = _ending_timestamps(values.index, horizon)
    if not endings.equals(expected_endings):
        raise OutcomeValidationError(
            "outcomes.ending_timestamps do not match the configured horizon"
        )
    if (endings.isna() & values.notna()).any():
        raise OutcomeValidationError(
            "outcome values without an ending timestamp must be missing"
        )

    return ForwardReturns(
        values=values.copy(deep=True),
        ending_timestamps=endings.copy(deep=True),
        kind=outcomes.kind,
        horizon=horizon,
        overlapping=outcomes.overlapping,
    )

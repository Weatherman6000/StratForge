"""Composable, causal mathematical primitives for time-series research.

All public functions accept one or more numeric :class:`pandas.Series` objects
and return a new ``float64`` Series with the same timestamp index. Inputs must
use a unique, strictly increasing ``DatetimeIndex``. Missing values are kept as
``NaN``; functions never sort, fill, interpolate, or drop observations.

Rolling windows count rows, not elapsed calendar time. By default they require
a complete window. When ``min_periods`` is lowered, pandas excludes ``NaN``
values from the calculation and emits a result once that many non-missing
observations are present in the trailing window.

Finite inputs can still produce IEEE-754 overflow during arithmetic. Any
non-finite calculated result is normalized to ``NaN`` rather than exposing an
infinity as a usable feature value.
"""

from numbers import Integral

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_complex_dtype, is_numeric_dtype


def _validate_series(values: pd.Series, argument_name: str) -> pd.Series:
    """Return an independent float64 copy after validating the Series contract."""

    if not isinstance(values, pd.Series):
        raise TypeError(f"{argument_name} must be a pandas Series")

    index = values.index
    if not isinstance(index, pd.DatetimeIndex):
        raise TypeError(f"{argument_name} index must be a pandas DatetimeIndex")
    if index.hasnans:
        raise ValueError(f"{argument_name} index must not contain NaT")
    if not index.is_unique:
        raise ValueError(f"{argument_name} index must contain unique timestamps")
    if not index.is_monotonic_increasing:
        raise ValueError(f"{argument_name} index must be strictly increasing")

    dtype = values.dtype
    if not is_numeric_dtype(dtype) or is_bool_dtype(dtype) or is_complex_dtype(dtype):
        raise TypeError(f"{argument_name} must contain real numeric values, got {dtype}")

    normalized = values.astype("float64").copy(deep=True)
    non_missing = normalized.notna()
    if not np.isfinite(normalized[non_missing].to_numpy()).all():
        raise ValueError(f"{argument_name} must not contain infinite values")
    return normalized


def _validate_positive_integer(value: object, parameter_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{parameter_name} must be an integer")
    normalized = int(value)
    if normalized <= 0:
        raise ValueError(f"{parameter_name} must be greater than zero")
    return normalized


def _resolve_min_periods(min_periods: int | None, window: int) -> int:
    if min_periods is None:
        return window
    normalized = _validate_positive_integer(min_periods, "min_periods")
    if normalized > window:
        raise ValueError("min_periods must not exceed window")
    return normalized


def _validate_ddof(ddof: object, min_periods: int) -> int:
    if isinstance(ddof, bool) or not isinstance(ddof, Integral):
        raise TypeError("ddof must be an integer")
    normalized = int(ddof)
    if normalized < 0:
        raise ValueError("ddof must be non-negative")
    if normalized >= min_periods:
        raise ValueError("ddof must be less than min_periods")
    return normalized


def _finite_result(result: pd.Series) -> pd.Series:
    """Copy a calculation and replace infinities caused by arithmetic with NaN."""

    output = result.astype("float64").copy(deep=True)
    finite_or_missing = output.isna() | np.isfinite(output)
    output.loc[~finite_or_missing] = np.nan
    return output


def lag(values: pd.Series, periods: int = 1) -> pd.Series:
    """Shift observations backward by a positive number of rows.

    At timestamp ``t``, the result is the value observed ``periods`` rows
    earlier. Negative periods are rejected because they would expose future
    observations.
    """

    normalized = _validate_series(values, "values")
    validated_periods = _validate_positive_integer(periods, "periods")
    return _finite_result(normalized.shift(validated_periods))


def rolling_mean(
    values: pd.Series,
    window: int,
    *,
    min_periods: int | None = None,
) -> pd.Series:
    """Return the arithmetic mean over each trailing observation window."""

    normalized = _validate_series(values, "values")
    validated_window = _validate_positive_integer(window, "window")
    validated_min_periods = _resolve_min_periods(min_periods, validated_window)
    result = normalized.rolling(
        window=validated_window,
        min_periods=validated_min_periods,
        center=False,
    ).mean()
    return _finite_result(result)


def rolling_std(
    values: pd.Series,
    window: int,
    *,
    min_periods: int | None = None,
    ddof: int = 1,
) -> pd.Series:
    """Return trailing standard deviation using the requested delta degrees of freedom."""

    normalized = _validate_series(values, "values")
    validated_window = _validate_positive_integer(window, "window")
    validated_min_periods = _resolve_min_periods(min_periods, validated_window)
    validated_ddof = _validate_ddof(ddof, validated_min_periods)
    result = normalized.rolling(
        window=validated_window,
        min_periods=validated_min_periods,
        center=False,
    ).std(ddof=validated_ddof)
    return _finite_result(result)


def rolling_min(
    values: pd.Series,
    window: int,
    *,
    min_periods: int | None = None,
) -> pd.Series:
    """Return the minimum over each trailing observation window."""

    normalized = _validate_series(values, "values")
    validated_window = _validate_positive_integer(window, "window")
    validated_min_periods = _resolve_min_periods(min_periods, validated_window)
    result = normalized.rolling(
        window=validated_window,
        min_periods=validated_min_periods,
        center=False,
    ).min()
    return _finite_result(result)


def rolling_max(
    values: pd.Series,
    window: int,
    *,
    min_periods: int | None = None,
) -> pd.Series:
    """Return the maximum over each trailing observation window."""

    normalized = _validate_series(values, "values")
    validated_window = _validate_positive_integer(window, "window")
    validated_min_periods = _resolve_min_periods(min_periods, validated_window)
    result = normalized.rolling(
        window=validated_window,
        min_periods=validated_min_periods,
        center=False,
    ).max()
    return _finite_result(result)


def safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """Divide aligned Series, returning NaN for missing, zero, or overflowed ratios.

    No epsilon is applied: a very small non-zero denominator remains meaningful
    unless the resulting quotient overflows, in which case the result is NaN.
    """

    normalized_numerator = _validate_series(numerator, "numerator")
    normalized_denominator = _validate_series(denominator, "denominator")
    if not normalized_numerator.index.equals(normalized_denominator.index):
        raise ValueError("numerator and denominator indexes must match exactly")

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        quotient = normalized_numerator / normalized_denominator
    quotient.loc[normalized_denominator == 0.0] = np.nan
    return _finite_result(quotient)


def rolling_zscore(
    values: pd.Series,
    window: int,
    *,
    min_periods: int | None = None,
    ddof: int = 1,
) -> pd.Series:
    """Standardize the current value against its trailing-window mean and deviation.

    The z-score is ``(x_t - mean_t) / std_t``. A zero standard deviation
    produces NaN through :func:`safe_divide`.
    """

    normalized = _validate_series(values, "values")
    validated_window = _validate_positive_integer(window, "window")
    validated_min_periods = _resolve_min_periods(min_periods, validated_window)
    validated_ddof = _validate_ddof(ddof, validated_min_periods)
    mean = rolling_mean(
        normalized,
        validated_window,
        min_periods=validated_min_periods,
    )
    standard_deviation = rolling_std(
        normalized,
        validated_window,
        min_periods=validated_min_periods,
        ddof=validated_ddof,
    )
    with np.errstate(over="ignore", invalid="ignore"):
        distance = _finite_result(normalized - mean)
    return safe_divide(distance, standard_deviation)


def ema(
    values: pd.Series,
    span: int,
    *,
    min_periods: int | None = None,
) -> pd.Series:
    """Return a recursive exponential moving average with ``alpha = 2/(span+1)``.

    This uses pandas ``adjust=False`` and ``ignore_na=False``. Missing values
    count as positions in the weighting timeline but not toward ``min_periods``;
    pandas preserves the prior recursive state across a gap. The result at a
    timestamp whose current input is missing is explicitly masked back to NaN.
    By default, output begins after ``span`` non-missing observations.
    """

    normalized = _validate_series(values, "values")
    validated_span = _validate_positive_integer(span, "span")
    validated_min_periods = _resolve_min_periods(min_periods, validated_span)
    result = normalized.ewm(
        span=validated_span,
        adjust=False,
        ignore_na=False,
        min_periods=validated_min_periods,
    ).mean()
    result.loc[normalized.isna()] = np.nan
    return _finite_result(result)

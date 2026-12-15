"""Baseline financial calculations built from causal mathematical primitives.

These functions operate on one timestamp-aligned ``pandas.Series`` at a time.
They do not fill missing observations or infer trading calendars. Results are
``float64`` and retain the input index.

Annualized volatility assumes that ``annualization`` matches the frequency of
the supplied return series (252 is conventional for daily trading returns).
Overlapping or multi-period returns and irregular calendar gaps introduce
dependence and timing questions that a square-root annualization alone does not
resolve.
"""

from numbers import Real

import numpy as np
import pandas as pd

from .primitives import (
    _finite_result,
    _resolve_min_periods,
    _validate_ddof,
    _validate_positive_integer,
    _validate_series,
    lag,
    rolling_mean,
    rolling_std,
    safe_divide,
)


def _validate_positive_values(values: pd.Series, argument_name: str) -> pd.Series:
    normalized = _validate_series(values, argument_name)
    invalid = normalized.notna() & (normalized <= 0.0)
    if invalid.any():
        raise ValueError(f"{argument_name} must contain positive non-missing values")
    return normalized


def _validate_non_negative_values(values: pd.Series, argument_name: str) -> pd.Series:
    normalized = _validate_series(values, argument_name)
    invalid = normalized.notna() & (normalized < 0.0)
    if invalid.any():
        raise ValueError(f"{argument_name} must contain non-negative non-missing values")
    return normalized


def simple_returns(prices: pd.Series, periods: int = 1) -> pd.Series:
    """Return ``P_t / P_(t-periods) - 1`` for strictly positive prices.

    Arithmetic overflow in the price ratio is represented as NaN. Missing
    prices also produce NaN at every return that depends on them.
    """

    normalized = _validate_positive_values(prices, "prices")
    validated_periods = _validate_positive_integer(periods, "periods")
    ratio = safe_divide(normalized, lag(normalized, validated_periods))
    with np.errstate(over="ignore", invalid="ignore"):
        return _finite_result(ratio - 1.0)


def log_returns(prices: pd.Series, periods: int = 1) -> pd.Series:
    """Return ``log(P_t) - log(P_(t-periods))`` for positive prices.

    Taking a difference of logarithms avoids overflow that could occur if the
    corresponding price ratio were formed before taking its logarithm.
    """

    normalized = _validate_positive_values(prices, "prices")
    validated_periods = _validate_positive_integer(periods, "periods")
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        log_prices = pd.Series(
            np.log(normalized.to_numpy()),
            index=normalized.index.copy(),
            name=normalized.name,
            dtype="float64",
        )
        result = log_prices - lag(log_prices, validated_periods)
    return _finite_result(result)


def rolling_volatility(
    returns: pd.Series,
    window: int,
    *,
    annualization: float = 252.0,
    min_periods: int | None = None,
    ddof: int = 1,
) -> pd.Series:
    """Return trailing return standard deviation scaled by ``sqrt(annualization)``.

    ``annualization`` must match the return frequency. In particular, applying
    252 to multi-period, overlapping, or irregularly spaced returns requires
    additional justification.
    """

    normalized = _validate_series(returns, "returns")
    validated_window = _validate_positive_integer(window, "window")
    validated_min_periods = _resolve_min_periods(min_periods, validated_window)
    validated_ddof = _validate_ddof(ddof, validated_min_periods)

    if isinstance(annualization, bool) or not isinstance(annualization, Real):
        raise TypeError("annualization must be a real number")
    validated_annualization = float(annualization)
    if not np.isfinite(validated_annualization) or validated_annualization <= 0.0:
        raise ValueError("annualization must be finite and greater than zero")

    deviation = rolling_std(
        normalized,
        validated_window,
        min_periods=validated_min_periods,
        ddof=validated_ddof,
    )
    with np.errstate(over="ignore", invalid="ignore"):
        result = deviation * np.sqrt(validated_annualization)
    return _finite_result(result)


def relative_volume(
    volume: pd.Series,
    window: int = 20,
    *,
    min_periods: int | None = None,
) -> pd.Series:
    """Compare current volume with the trailing mean of prior volumes.

    The denominator is ``mean(V_(t-1), ..., V_(t-window))`` and deliberately
    excludes current volume. A zero baseline, missing current volume, or
    insufficient history produces NaN.
    """

    normalized = _validate_non_negative_values(volume, "volume")
    validated_window = _validate_positive_integer(window, "window")
    validated_min_periods = _resolve_min_periods(min_periods, validated_window)
    prior_baseline = rolling_mean(
        lag(normalized),
        validated_window,
        min_periods=validated_min_periods,
    )
    return safe_divide(normalized, prior_baseline)


def _rsi_value(average_gain: float, average_loss: float) -> float:
    if average_gain == 0.0 and average_loss == 0.0:
        return 50.0
    if average_loss == 0.0:
        return 100.0
    if average_gain == 0.0:
        return 0.0

    # Scaling avoids overflow in both gain/loss and gain + loss while remaining
    # algebraically equivalent to 100 - 100 / (1 + average_gain/average_loss).
    scale = max(average_gain, average_loss)
    scaled_gain = average_gain / scale
    scaled_loss = average_loss / scale
    return 100.0 * scaled_gain / (scaled_gain + scaled_loss)


def wilders_rsi(prices: pd.Series, window: int = 14) -> pd.Series:
    """Return Wilder's Relative Strength Index for strictly positive prices.

    For each contiguous non-missing price segment, the first average gain and
    loss are simple means of the first ``window`` price changes. Later values
    use Wilder's recursive smoothing. A missing price breaks the sequence; RSI
    remains NaN until a new segment again contains ``window`` changes.

    Flat windows map to 50, gain-only windows to 100, and loss-only windows to
    0. The first possible RSI therefore occurs after ``window + 1`` prices.
    """

    normalized = _validate_positive_values(prices, "prices")
    validated_window = _validate_positive_integer(window, "window")
    price_values = normalized.to_numpy(copy=True)
    output = np.full(len(normalized), np.nan, dtype="float64")

    segment_start = 0
    while segment_start < len(price_values):
        if np.isnan(price_values[segment_start]):
            segment_start += 1
            continue

        segment_end = segment_start
        while segment_end < len(price_values) and not np.isnan(price_values[segment_end]):
            segment_end += 1

        segment = price_values[segment_start:segment_end]
        if len(segment) > validated_window:
            changes = np.diff(segment)
            gains = np.maximum(changes, 0.0)
            losses = np.maximum(-changes, 0.0)
            average_gain = float(np.mean(gains[:validated_window]))
            average_loss = float(np.mean(losses[:validated_window]))
            first_output = segment_start + validated_window
            output[first_output] = _rsi_value(average_gain, average_loss)

            for change_offset in range(validated_window, len(changes)):
                gain = float(gains[change_offset])
                loss = float(losses[change_offset])
                # This recurrence is algebraically Wilder's update but avoids
                # multiplying a large previous average by (window - 1).
                average_gain += (gain - average_gain) / validated_window
                average_loss += (loss - average_loss) / validated_window
                output[segment_start + change_offset + 1] = _rsi_value(
                    average_gain,
                    average_loss,
                )

        segment_start = segment_end

    result = pd.Series(
        output,
        index=normalized.index.copy(),
        name=normalized.name,
        dtype="float64",
    )
    return _finite_result(result)

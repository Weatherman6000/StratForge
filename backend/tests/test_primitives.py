from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_series_equal

from stratforge_research import (
    ema,
    lag,
    rolling_max,
    rolling_mean,
    rolling_min,
    rolling_std,
    rolling_zscore,
    safe_divide,
)


def series(values: list[float], *, name: str = "value") -> pd.Series:
    return pd.Series(
        values,
        index=pd.date_range("2024-01-02", periods=len(values), tz="UTC", name="bar_end"),
        name=name,
    )


def expected(values: list[float], source: pd.Series) -> pd.Series:
    return pd.Series(values, index=source.index, name=source.name, dtype="float64")


def test_lag_uses_only_prior_observations() -> None:
    values = series([1.0, 2.0, 3.0, 4.0, 5.0])

    result = lag(values)

    assert_series_equal(result, expected([np.nan, 1.0, 2.0, 3.0, 4.0], values))


def test_rolling_location_operations_use_trailing_observation_windows() -> None:
    values = series([1.0, 2.0, 3.0, 4.0, 5.0])

    assert_series_equal(
        rolling_mean(values, 3),
        expected([np.nan, np.nan, 2.0, 3.0, 4.0], values),
    )
    assert_series_equal(
        rolling_min(values, 3),
        expected([np.nan, np.nan, 1.0, 2.0, 3.0], values),
    )
    assert_series_equal(
        rolling_max(values, 3),
        expected([np.nan, np.nan, 3.0, 4.0, 5.0], values),
    )


def test_rolling_std_and_zscore_use_requested_ddof() -> None:
    values = series([1.0, 2.0, 3.0, 4.0, 5.0])

    assert_series_equal(
        rolling_std(values, 3, ddof=1),
        expected([np.nan, np.nan, 1.0, 1.0, 1.0], values),
    )
    assert_series_equal(
        rolling_zscore(values, 3, ddof=1),
        expected([np.nan, np.nan, 1.0, 1.0, 1.0], values),
    )


def test_rolling_zscore_is_nan_when_standard_deviation_is_zero() -> None:
    values = series([2.0, 2.0, 2.0])

    assert_series_equal(
        rolling_zscore(values, 3),
        expected([np.nan, np.nan, np.nan], values),
    )


def test_ema_uses_recursive_span_weights() -> None:
    values = series([1.0, 2.0, 3.0, 4.0, 5.0])

    result = ema(values, span=3, min_periods=1)

    assert_series_equal(
        result,
        expected([1.0, 1.5, 2.25, 3.125, 4.0625], values),
    )


def test_rolling_missing_values_require_min_periods_non_missing_observations() -> None:
    values = series([1.0, np.nan, 3.0, 4.0])

    assert_series_equal(
        rolling_mean(values, 3),
        expected([np.nan, np.nan, np.nan, np.nan], values),
    )
    assert_series_equal(
        rolling_mean(values, 3, min_periods=2),
        expected([np.nan, np.nan, 2.0, 3.5], values),
    )


def test_ema_preserves_state_across_missing_value_but_masks_missing_timestamp() -> None:
    values = series([1.0, np.nan, 3.0, 4.0])

    result = ema(values, span=2, min_periods=1)

    assert_series_equal(
        result,
        expected([1.0, np.nan, 19.0 / 7.0, 25.0 / 7.0], values),
    )


def test_safe_divide_returns_nan_for_zero_missing_and_overflowed_denominators() -> None:
    numerator = series([1.0, 2.0, 3.0, np.finfo("float64").max])
    denominator = series([1.0, 0.0, np.nan, np.finfo("float64").tiny])

    result = safe_divide(numerator, denominator)

    assert_series_equal(
        result,
        expected([1.0, np.nan, np.nan, np.nan], numerator),
    )
    assert not np.isinf(result.to_numpy()).any()


def test_mathematical_primitives_compose_without_losing_alignment() -> None:
    values = series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])

    prior_values = lag(values)
    composed = safe_divide(
        rolling_mean(prior_values, 3),
        rolling_std(prior_values, 3),
    )

    assert_series_equal(
        composed,
        expected([np.nan, np.nan, np.nan, 2.0, 3.0, 4.0], values),
    )


@pytest.mark.parametrize(
    "operation",
    [
        pytest.param(lambda value: lag(value, 2), id="lag"),
        pytest.param(lambda value: rolling_mean(value, 3), id="rolling_mean"),
        pytest.param(lambda value: rolling_std(value, 3), id="rolling_std"),
        pytest.param(lambda value: rolling_min(value, 3), id="rolling_min"),
        pytest.param(lambda value: rolling_max(value, 3), id="rolling_max"),
        pytest.param(lambda value: rolling_zscore(value, 3), id="rolling_zscore"),
        pytest.param(lambda value: ema(value, 3), id="ema"),
        pytest.param(
            lambda value: safe_divide(value, lag(value)),
            id="safe_divide",
        ),
    ],
)
def test_every_primitive_is_prefix_stable(
    operation: Callable[[pd.Series], pd.Series],
) -> None:
    complete = series([10.0, 11.0, 9.0, 12.0, 13.0, 12.5, 14.0, 15.0, 1000.0, 0.5])
    prefix = complete.iloc[:8].copy()

    prefix_result = operation(prefix)
    complete_result_on_prefix = operation(complete).loc[prefix.index]

    assert_series_equal(
        prefix_result,
        complete_result_on_prefix,
        check_exact=False,
        rtol=1e-12,
        atol=1e-12,
    )


@pytest.mark.parametrize(
    "operation",
    [
        pytest.param(lambda value: lag(value), id="lag"),
        pytest.param(lambda value: rolling_mean(value, 3), id="rolling_mean"),
        pytest.param(lambda value: rolling_std(value, 3), id="rolling_std"),
        pytest.param(lambda value: rolling_min(value, 3), id="rolling_min"),
        pytest.param(lambda value: rolling_max(value, 3), id="rolling_max"),
        pytest.param(lambda value: rolling_zscore(value, 3), id="rolling_zscore"),
        pytest.param(lambda value: ema(value, 3), id="ema"),
        pytest.param(lambda value: safe_divide(value, lag(value)), id="safe_divide"),
    ],
)
def test_primitives_preserve_input_and_timestamp_alignment(
    operation: Callable[[pd.Series], pd.Series],
) -> None:
    values = series([1.0, 2.0, 3.0, 4.0])
    original = values.copy(deep=True)

    result = operation(values)

    assert_series_equal(values, original)
    assert result.index.equals(values.index)
    assert result.dtype == "float64"
    assert result is not values


@pytest.mark.parametrize("periods", [0, -1])
def test_lag_rejects_non_positive_periods(periods: int) -> None:
    with pytest.raises(ValueError, match="periods must be greater than zero"):
        lag(series([1.0]), periods)


@pytest.mark.parametrize("window", [0, -1])
def test_rolling_operations_reject_non_positive_windows(window: int) -> None:
    with pytest.raises(ValueError, match="window must be greater than zero"):
        rolling_mean(series([1.0]), window)


def test_rolling_operations_validate_min_periods_and_ddof() -> None:
    values = series([1.0, 2.0, 3.0])

    with pytest.raises(ValueError, match="min_periods must not exceed window"):
        rolling_mean(values, 2, min_periods=3)
    with pytest.raises(ValueError, match="ddof must be less than min_periods"):
        rolling_std(values, 2, min_periods=1, ddof=1)
    with pytest.raises(TypeError, match="window must be an integer"):
        rolling_mean(values, True)


@pytest.mark.parametrize(
    ("values", "error", "message"),
    [
        (pd.Series([1.0, 2.0]), TypeError, "DatetimeIndex"),
        (
            pd.Series(
                [1.0, 2.0],
                index=pd.DatetimeIndex(["2024-01-02", "2024-01-02"]),
            ),
            ValueError,
            "unique timestamps",
        ),
        (
            pd.Series(
                [1.0, 2.0],
                index=pd.DatetimeIndex(["2024-01-03", "2024-01-02"]),
            ),
            ValueError,
            "strictly increasing",
        ),
        (series([1.0, np.inf]), ValueError, "infinite values"),
        (series([True, False]), TypeError, "real numeric"),
    ],
)
def test_series_contract_rejects_invalid_inputs(
    values: pd.Series,
    error: type[Exception],
    message: str,
) -> None:
    with pytest.raises(error, match=message):
        rolling_mean(values, 2)


def test_safe_divide_requires_exact_timestamp_alignment() -> None:
    numerator = series([1.0, 2.0])
    denominator = numerator.copy()
    denominator.index = denominator.index + pd.Timedelta(days=1)

    with pytest.raises(ValueError, match="indexes must match exactly"):
        safe_divide(numerator, denominator)

from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_series_equal

from stratforge_research import (
    log_returns,
    relative_volume,
    rolling_volatility,
    simple_returns,
    wilders_rsi,
)


def series(values: list[float], *, name: str = "value") -> pd.Series:
    return pd.Series(
        values,
        index=pd.date_range("2024-01-02", periods=len(values), tz="UTC", name="bar_end"),
        name=name,
    )


def expected(values: list[float], source: pd.Series) -> pd.Series:
    return pd.Series(values, index=source.index, name=source.name, dtype="float64")


def test_simple_returns_match_price_ratios() -> None:
    prices = series([100.0, 110.0, 99.0], name="close")

    result = simple_returns(prices)

    assert_series_equal(
        result,
        expected([np.nan, 0.1, -0.1], prices),
        check_exact=False,
        rtol=1e-12,
        atol=1e-12,
    )


def test_log_returns_use_differences_of_log_prices() -> None:
    prices = series([100.0, 110.0, 99.0], name="close")

    result = log_returns(prices)

    assert_series_equal(
        result,
        expected([np.nan, np.log(1.1), np.log(0.9)], prices),
        check_exact=False,
        rtol=1e-12,
        atol=1e-12,
    )


def test_log_difference_avoids_overflow_from_extreme_price_ratio() -> None:
    smallest = np.finfo("float64").tiny
    largest = np.finfo("float64").max
    prices = series([smallest, largest], name="close")

    simple = simple_returns(prices)
    logarithmic = log_returns(prices)

    assert np.isnan(simple.iloc[1])
    assert logarithmic.iloc[1] == pytest.approx(np.log(largest) - np.log(smallest))
    assert np.isfinite(logarithmic.iloc[1])


def test_returns_propagate_missing_prices() -> None:
    prices = series([100.0, np.nan, 110.0, 121.0], name="close")

    assert_series_equal(
        simple_returns(prices),
        expected([np.nan, np.nan, np.nan, 0.1], prices),
        check_exact=False,
        rtol=1e-12,
        atol=1e-12,
    )
    assert_series_equal(
        log_returns(prices),
        expected([np.nan, np.nan, np.nan, np.log(1.1)], prices),
        check_exact=False,
        rtol=1e-12,
        atol=1e-12,
    )


def test_rolling_volatility_uses_sample_deviation_and_explicit_annualization() -> None:
    returns = series([0.01, 0.02, 0.03], name="returns")

    result = rolling_volatility(returns, 3, annualization=4.0)

    assert_series_equal(
        result,
        expected([np.nan, np.nan, 0.02], returns),
        check_exact=False,
        rtol=1e-12,
        atol=1e-12,
    )


def test_rolling_volatility_normalizes_scaling_overflow_to_nan() -> None:
    returns = series([0.0, 1.0e155], name="returns")

    result = rolling_volatility(
        returns,
        2,
        annualization=np.finfo("float64").max,
    )

    assert np.isnan(result.iloc[1])
    assert not np.isinf(result.to_numpy()).any()


def test_relative_volume_excludes_current_observation_from_baseline() -> None:
    volume = series([100.0, 200.0, 300.0, 400.0], name="volume")

    result = relative_volume(volume, window=2)

    assert_series_equal(
        result,
        expected([np.nan, np.nan, 2.0, 1.6], volume),
    )


def test_relative_volume_is_nan_when_prior_baseline_is_zero() -> None:
    volume = series([0.0, 0.0, 100.0], name="volume")

    result = relative_volume(volume, window=2)

    assert_series_equal(
        result,
        expected([np.nan, np.nan, np.nan], volume),
    )


def test_wilders_rsi_uses_sma_seed_then_recursive_smoothing() -> None:
    prices = series([100.0, 101.0, 102.0, 101.0, 103.0, 102.0], name="close")

    result = wilders_rsi(prices, window=3)

    assert_series_equal(
        result,
        expected(
            [np.nan, np.nan, np.nan, 200.0 / 3.0, 250.0 / 3.0, 2000.0 / 33.0],
            prices,
        ),
        check_exact=False,
        rtol=1e-12,
        atol=1e-12,
    )


@pytest.mark.parametrize(
    ("prices", "expected_rsi"),
    [
        ([100.0, 100.0, 100.0, 100.0], 50.0),
        ([100.0, 101.0, 102.0, 103.0], 100.0),
        ([103.0, 102.0, 101.0, 100.0], 0.0),
    ],
    ids=["flat", "gains_only", "losses_only"],
)
def test_wilders_rsi_defines_zero_gain_and_loss_cases(
    prices: list[float],
    expected_rsi: float,
) -> None:
    values = series(prices, name="close")

    result = wilders_rsi(values, window=3)

    assert result.iloc[-1] == expected_rsi


def test_wilders_rsi_restarts_after_missing_price() -> None:
    prices = series(
        [100.0, 101.0, 102.0, 103.0, np.nan, 200.0, 199.0, 198.0, 197.0],
        name="close",
    )

    result = wilders_rsi(prices, window=3)

    assert_series_equal(
        result,
        expected(
            [np.nan, np.nan, np.nan, 100.0, np.nan, np.nan, np.nan, np.nan, 0.0],
            prices,
        ),
    )


def test_wilders_rsi_remains_finite_for_extreme_price_changes() -> None:
    smallest = np.finfo("float64").tiny
    largest = np.finfo("float64").max
    prices = series([smallest, largest, smallest, largest], name="close")

    result = wilders_rsi(prices, window=2)

    assert result.iloc[2] == pytest.approx(50.0)
    assert result.iloc[3] == pytest.approx(75.0)
    assert np.isfinite(result.iloc[2:]).all()


@pytest.mark.parametrize(
    "operation",
    [
        pytest.param(lambda value: simple_returns(value), id="simple_returns"),
        pytest.param(lambda value: log_returns(value), id="log_returns"),
        pytest.param(
            lambda value: rolling_volatility(value, 3, annualization=252.0),
            id="rolling_volatility",
        ),
        pytest.param(lambda value: relative_volume(value, 3), id="relative_volume"),
        pytest.param(lambda value: wilders_rsi(value, 3), id="wilders_rsi"),
    ],
)
def test_every_indicator_is_prefix_stable(
    operation: Callable[[pd.Series], pd.Series],
) -> None:
    complete = series(
        [100.0, 101.0, 99.0, 103.0, 102.0, 105.0, 104.0, 108.0, 1000.0, 0.5]
    )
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
        pytest.param(lambda value: simple_returns(value), id="simple_returns"),
        pytest.param(lambda value: log_returns(value), id="log_returns"),
        pytest.param(lambda value: rolling_volatility(value, 3), id="rolling_volatility"),
        pytest.param(lambda value: relative_volume(value, 3), id="relative_volume"),
        pytest.param(lambda value: wilders_rsi(value, 3), id="wilders_rsi"),
    ],
)
def test_indicators_preserve_input_and_timestamp_alignment(
    operation: Callable[[pd.Series], pd.Series],
) -> None:
    values = series([100.0, 101.0, 102.0, 103.0])
    original = values.copy(deep=True)

    result = operation(values)

    assert_series_equal(values, original)
    assert result.index.equals(values.index)
    assert result.dtype == "float64"
    assert result is not values


@pytest.mark.parametrize("operation", [simple_returns, log_returns, wilders_rsi])
def test_price_operations_reject_non_positive_prices(
    operation: Callable[[pd.Series], pd.Series],
) -> None:
    with pytest.raises(ValueError, match="positive non-missing"):
        operation(series([100.0, 0.0, 101.0]))


def test_relative_volume_rejects_negative_volume() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        relative_volume(series([100.0, -1.0, 200.0]), window=2)


@pytest.mark.parametrize("annualization", [0.0, -1.0, np.inf])
def test_rolling_volatility_rejects_invalid_annualization(annualization: float) -> None:
    with pytest.raises(ValueError, match="finite and greater than zero"):
        rolling_volatility(series([0.01, 0.02]), 2, annualization=annualization)

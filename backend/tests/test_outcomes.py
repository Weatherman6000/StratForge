from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_series_equal

from stratforge_research import (
    FeatureExpressionValidationError,
    ForwardReturnKind,
    ForwardReturns,
    OutcomeLimitError,
    OutcomeLimits,
    OutcomeValidationError,
    call,
    column,
    forward_log_returns,
    forward_simple_returns,
    validate_forward_returns,
)


def series(values: list[float], *, name: str = "close") -> pd.Series:
    return pd.Series(
        values,
        index=pd.date_range(
            "2024-01-02 21:00:00",
            periods=len(values),
            freq="D",
            tz="UTC",
            name="bar_end",
        ),
        name=name,
        dtype="float64",
    )


def test_forward_simple_returns_preserve_start_and_ending_timestamps() -> None:
    prices = series([100.0, 110.0, 99.0, 108.0])

    result = forward_simple_returns(prices)

    assert_series_equal(
        result.values,
        pd.Series(
            [0.1, -0.1, 108.0 / 99.0 - 1.0, np.nan],
            index=prices.index,
            name="forward_simple_return_1",
        ),
        check_exact=False,
        rtol=1e-12,
        atol=1e-12,
    )
    assert_series_equal(
        result.ending_timestamps,
        pd.Series(
            [prices.index[1], prices.index[2], prices.index[3], pd.NaT],
            index=prices.index,
            name="outcome_end",
        ),
    )
    assert result.kind is ForwardReturnKind.SIMPLE
    assert result.horizon == 1
    assert result.overlapping is False


def test_forward_log_returns_use_log_differences() -> None:
    prices = series([100.0, 110.0, 99.0, 108.0])

    result = forward_log_returns(prices)

    assert_series_equal(
        result.values,
        pd.Series(
            [
                np.log(110.0) - np.log(100.0),
                np.log(99.0) - np.log(110.0),
                np.log(108.0) - np.log(99.0),
                np.nan,
            ],
            index=prices.index,
            name="forward_log_return_1",
        ),
    )


def test_multi_period_outcomes_record_overlap_and_exact_endpoints() -> None:
    prices = series([100.0, 110.0, 99.0, 108.0])

    result = forward_simple_returns(prices, horizon=2)

    assert_series_equal(
        result.values,
        pd.Series(
            [-0.01, 108.0 / 110.0 - 1.0, np.nan, np.nan],
            index=prices.index,
            name="forward_simple_return_2",
        ),
        check_exact=False,
        rtol=1e-12,
        atol=1e-12,
    )
    assert_series_equal(
        result.ending_timestamps,
        pd.Series(
            [prices.index[2], prices.index[3], pd.NaT, pd.NaT],
            index=prices.index,
            name="outcome_end",
        ),
    )
    assert result.overlapping is True


def test_one_period_non_overlap_does_not_claim_time_series_independence() -> None:
    result = forward_simple_returns(series([100.0, 101.0, 102.0]))

    # The flag describes interval overlap only; it is not an independence flag.
    assert result.overlapping is False


def test_missing_price_endpoints_produce_nan_but_keep_known_end_timestamp() -> None:
    prices = series([100.0, np.nan, 110.0])

    result = forward_simple_returns(prices)

    assert result.values.isna().all()
    assert result.ending_timestamps.iloc[0] == prices.index[1]
    assert result.ending_timestamps.iloc[1] == prices.index[2]


def test_log_difference_avoids_extreme_ratio_overflow() -> None:
    prices = series([np.finfo("float64").tiny, np.finfo("float64").max])

    simple = forward_simple_returns(prices)
    logarithmic = forward_log_returns(prices)

    assert np.isnan(simple.values.iloc[0])
    assert logarithmic.values.iloc[0] == pytest.approx(
        np.log(np.finfo("float64").max) - np.log(np.finfo("float64").tiny)
    )


def test_outcome_calculation_preserves_input() -> None:
    prices = series([100.0, 110.0, 105.0])
    original = prices.copy(deep=True)

    result = forward_simple_returns(prices)

    assert_series_equal(prices, original)
    assert result.values is not prices
    assert result.values.index.equals(prices.index)


@pytest.mark.parametrize("horizon", [0, -1, True, 1.5])
def test_invalid_horizons_are_rejected(horizon: object) -> None:
    with pytest.raises(OutcomeValidationError):
        forward_simple_returns(series([100.0, 101.0]), horizon=horizon)  # type: ignore[arg-type]


def test_non_positive_prices_are_rejected() -> None:
    with pytest.raises(OutcomeValidationError, match="positive"):
        forward_simple_returns(series([100.0, 0.0]))


def test_outcome_limits_are_checked_before_calculation() -> None:
    prices = series([100.0, 101.0, 102.0])

    with pytest.raises(OutcomeLimitError, match="max_input_rows"):
        forward_simple_returns(prices, limits=OutcomeLimits(max_input_rows=2))
    with pytest.raises(OutcomeLimitError, match="max_forward_horizon"):
        forward_simple_returns(
            prices,
            horizon=3,
            limits=OutcomeLimits(max_forward_horizon=2),
        )


def test_direct_outcome_objects_and_mutated_series_are_revalidated() -> None:
    valid = forward_simple_returns(series([100.0, 101.0, 102.0]))
    valid.values.iloc[0] = np.inf

    with pytest.raises(OutcomeValidationError, match="infinite"):
        validate_forward_returns(valid)

    original = forward_simple_returns(series([100.0, 101.0, 102.0]))
    wrong_endings = original.ending_timestamps.copy()
    wrong_endings.iloc[0] = original.values.index[-1]
    malformed = replace(original, ending_timestamps=wrong_endings)
    with pytest.raises(OutcomeValidationError, match="configured horizon"):
        validate_forward_returns(malformed)


def test_value_without_an_ending_timestamp_is_rejected() -> None:
    original = forward_simple_returns(series([100.0, 101.0, 102.0]))
    invalid_values = original.values.copy()
    invalid_values.iloc[-1] = 0.5

    with pytest.raises(OutcomeValidationError, match="without an ending timestamp"):
        validate_forward_returns(replace(original, values=invalid_values))


def test_forward_outcomes_are_not_available_in_causal_expression_catalog() -> None:
    with pytest.raises(FeatureExpressionValidationError, match="Unsupported operation"):
        call("forward_simple_returns", column("close"), horizon=1)


def test_direct_forward_outcome_requires_consistent_metadata() -> None:
    original = forward_simple_returns(series([100.0, 101.0, 102.0]), horizon=2)

    inconsistent = ForwardReturns(
        values=original.values,
        ending_timestamps=original.ending_timestamps,
        kind=original.kind,
        horizon=2,
        overlapping=False,
    )
    with pytest.raises(OutcomeValidationError, match="overlapping"):
        validate_forward_returns(inconsistent)


def test_direct_forward_outcome_revalidation_enforces_limits() -> None:
    original = forward_simple_returns(series([100.0, 101.0, 102.0]))

    with pytest.raises(OutcomeLimitError, match="max_input_rows"):
        validate_forward_returns(original, limits=OutcomeLimits(max_input_rows=2))

    huge_horizon = replace(original, horizon=101, overlapping=True)
    with pytest.raises(OutcomeLimitError, match="max_forward_horizon"):
        validate_forward_returns(
            huge_horizon,
            limits=OutcomeLimits(max_forward_horizon=100),
        )

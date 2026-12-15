from dataclasses import replace
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal, assert_series_equal

import stratforge_research.strategy_signals as signal_module
from stratforge_research import (
    AllOf,
    AnyOf,
    ComparisonOperator,
    EvaluationLimits,
    FeatureExpressionValidationError,
    MarketDataMetadata,
    Not,
    PositionMetric,
    PriceAdjustment,
    StrategyEvaluationLimitError,
    StrategyLimits,
    StrategyValidationError,
    all_of,
    any_of,
    call,
    column,
    compare,
    constant,
    crossover,
    crossunder,
    evaluate_market_condition,
    evaluate_market_conditions,
    not_,
    position_compare,
    validate_daily_ohlcv,
)


def market_data(closes: list[float], volumes: list[float] | None = None):
    volume_values = volumes or [1_000.0] * len(closes)
    index = pd.date_range(
        "2024-01-02 21:00:00",
        periods=len(closes),
        freq="D",
        tz="UTC",
        name="bar_end",
    )
    frame = pd.DataFrame(
        {
            "open": closes,
            "high": [value * 1.01 for value in closes],
            "low": [value * 0.99 for value in closes],
            "close": closes,
            "volume": volume_values,
        },
        index=index,
    )
    metadata = MarketDataMetadata(
        symbol="TEST",
        currency="USD",
        exchange_timezone="America/New_York",
        exchange_calendar="XNYS",
        source="synthetic-test",
        retrieved_at=datetime(2025, 1, 1, tzinfo=timezone.utc),
        price_adjustment=PriceAdjustment.SPLIT_ADJUSTED,
    )
    return validate_daily_ohlcv(frame, metadata)


def boolean(values: list[object], data) -> pd.Series:
    return pd.Series(
        pd.array(values, dtype="boolean"),
        index=data.frame.index,
        name=None,
    )


def test_feature_comparison_preserves_missing_values() -> None:
    data = market_data([9.0, 11.0, 12.0])
    condition = compare(
        call("lag", column("close")),
        ComparisonOperator.GREATER_THAN,
        constant(10),
    )

    result = evaluate_market_condition(condition, data)

    assert_series_equal(result, boolean([pd.NA, False, True], data))


def test_all_of_uses_three_valued_kleene_logic() -> None:
    data = market_data([9.0, 11.0, 12.0])
    missing_then = compare(
        call("lag", column("close")), "greater_than", constant(10)
    )
    false_then_true = compare(column("close"), "greater_than", constant(10))

    result = evaluate_market_condition(all_of(missing_then, false_then_true), data)

    # missing AND false -> false; false AND true -> false; true AND true -> true
    assert_series_equal(result, boolean([False, False, True], data))


def test_any_of_and_not_use_three_valued_kleene_logic() -> None:
    data = market_data([9.0, 11.0, 12.0])
    missing_then = compare(
        call("lag", column("close")), "greater_than", constant(10)
    )
    false_then_true = compare(column("close"), "greater_than", constant(10))

    either = evaluate_market_condition(any_of(missing_then, false_then_true), data)
    inverse = evaluate_market_condition(not_(missing_then), data)

    assert_series_equal(either, boolean([pd.NA, True, True], data))
    assert_series_equal(inverse, boolean([pd.NA, True, False], data))


def test_nested_boolean_tree_is_evaluated_recursively() -> None:
    data = market_data([9.0, 11.0, 8.0, 12.0], [100.0, 200.0, 300.0, 400.0])
    price_above = compare(column("close"), "greater_than", constant(10))
    high_volume = compare(column("volume"), "greater_than", constant(250))
    condition = AllOf((price_above, Not(AnyOf((high_volume, Not(price_above))))))

    result = evaluate_market_condition(condition, data)

    assert_series_equal(result, boolean([False, True, False, False], data))


def test_crossover_uses_current_and_immediately_previous_observations() -> None:
    data = market_data([1.0, 2.0, 2.0, 4.0, 5.0, 6.0])
    left = column("close")
    right = call("add", constant(2), call("lag", constant(0)))

    result = evaluate_market_condition(crossover(left, right), data)

    # right is missing on row 0, so row 1 also lacks a valid previous pair.
    assert_series_equal(
        result,
        boolean([pd.NA, pd.NA, False, True, False, False], data),
    )


def test_crossunder_is_independently_calculated() -> None:
    data = market_data([5.0, 4.0, 3.0, 1.0, 2.0])

    result = evaluate_market_condition(crossunder(column("close"), constant(2)), data)

    assert_series_equal(result, boolean([pd.NA, False, False, True, False], data))


def test_crossing_missing_pair_does_not_bridge_the_gap() -> None:
    data = market_data([1.0, 2.0, 3.0, 4.0])
    sparse = call("safe_divide", column("close"), call("lag", constant(0)))

    result = evaluate_market_condition(crossover(sparse, constant(2)), data)

    assert result.isna().all()


def test_batch_evaluation_deduplicates_identical_features(monkeypatch) -> None:
    data = market_data([9.0, 11.0, 12.0])
    shared = call("rolling_mean", column("close"), window=2)
    entry = compare(column("close"), "greater_than", shared)
    exit_condition = compare(column("close"), "less_than", shared)
    calls: list[object] = []
    original = signal_module._features.evaluate_feature

    def recording(expression, market_data, *, limits):
        calls.append(expression)
        return original(expression, market_data, limits=limits)

    monkeypatch.setattr(signal_module._features, "evaluate_feature", recording)

    evaluated = evaluate_market_conditions((entry, exit_condition), data)

    assert evaluated.unique_feature_count == 2  # close and rolling mean
    assert len(calls) == 2
    assert evaluated.signals[0].index.equals(data.frame.index)
    assert evaluated.signals[1].index.equals(data.frame.index)


def test_structurally_different_features_are_not_deduplicated() -> None:
    data = market_data([9.0, 11.0, 12.0])
    direct = compare(column("close"), "greater_than", constant(10))
    equivalent = compare(
        call("add", column("close"), constant(0)),
        "greater_than",
        constant(10),
    )

    evaluated = evaluate_market_conditions((direct, equivalent), data)

    # The structurally different left sides remain separate; constant(10) is shared.
    assert evaluated.unique_feature_count == 3
    assert_series_equal(evaluated.signals[0], evaluated.signals[1])


def test_position_condition_is_rejected_by_market_evaluator_even_when_nested() -> None:
    data = market_data([9.0, 11.0])
    condition = all_of(
        compare(column("close"), "greater_than", constant(10)),
        position_compare(PositionMetric.BARS_HELD, "greater_than", 2),
    )

    with pytest.raises(StrategyValidationError, match="Position-dependent"):
        evaluate_market_condition(condition, data)


def test_signal_evaluation_does_not_mutate_market_data() -> None:
    data = market_data([9.0, 11.0, 12.0])
    original = data.frame.copy(deep=True)

    result = evaluate_market_condition(
        compare(column("close"), "greater_than", constant(10)), data
    )

    assert_frame_equal(data.frame, original)
    assert result.index is not data.frame.index


def test_prefix_stability_for_comparison_boolean_and_crossing() -> None:
    full = market_data([8.0, 10.0, 9.0, 12.0, 11.0, 14.0])
    prefix = validate_daily_ohlcv(
        full.frame.iloc[:4].copy(deep=True), full.metadata
    )
    mean = call("rolling_mean", column("close"), window=2)
    conditions = (
        compare(column("close"), "greater_than", mean),
        crossover(column("close"), mean),
        all_of(
            compare(column("close"), "greater_than", constant(8)),
            not_(compare(column("volume"), "equal", constant(0))),
        ),
    )

    prefix_results = evaluate_market_conditions(conditions, prefix).signals
    full_results = evaluate_market_conditions(conditions, full).signals

    for prefix_result, full_result in zip(prefix_results, full_results, strict=True):
        assert_series_equal(prefix_result, full_result.iloc[:4])


def test_input_row_and_aggregate_series_budgets_are_enforced() -> None:
    data = market_data([9.0, 11.0, 12.0])
    condition = compare(column("close"), "greater_than", constant(10))

    with pytest.raises(StrategyEvaluationLimitError, match="max_input_rows"):
        evaluate_market_condition(
            condition, data, limits=replace(StrategyLimits(), max_input_rows=2)
        )

    with pytest.raises(StrategyEvaluationLimitError, match="max_series_elements"):
        evaluate_market_condition(
            condition, data, limits=replace(StrategyLimits(), max_series_elements=5)
        )


def test_feature_evaluation_limits_remain_authoritative() -> None:
    data = market_data([9.0, 11.0, 12.0])
    condition = compare(
        call("rolling_mean", column("close"), window=2),
        "greater_than",
        constant(10),
    )

    with pytest.raises(FeatureExpressionValidationError, match="max_nodes"):
        evaluate_market_condition(
            condition,
            data,
            feature_limits=replace(EvaluationLimits(), max_nodes=1),
        )


def test_empty_condition_batch_is_rejected() -> None:
    with pytest.raises(StrategyValidationError, match="at least one"):
        evaluate_market_conditions((), market_data([1.0]))


from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
from types import MappingProxyType

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal, assert_series_equal

import stratforge_research.features as features_module
from stratforge_research import (
    Call,
    ColumnRef,
    Constant,
    EvaluationLimits,
    FeatureEvaluationError,
    FeatureEvaluationLimitError,
    FeatureExpressionValidationError,
    InputColumn,
    MarketDataMetadata,
    MarketDataValidationError,
    PriceAdjustment,
    call,
    column,
    constant,
    evaluate_feature,
    expression_fingerprint,
    expression_from_dict,
    expression_from_json,
    expression_to_dict,
    expression_to_json,
    validate_daily_ohlcv,
    validate_expression,
)


def market_data(
    closes: list[float] | None = None,
    volumes: list[float] | None = None,
):
    close_values = closes or [100.0, 110.0, 99.0, 108.0, 112.0, 105.0]
    volume_values = volumes or [100.0, 200.0, 300.0, 400.0, 500.0, 600.0]
    if len(close_values) != len(volume_values):
        raise ValueError("closes and volumes must have equal lengths")
    index = pd.date_range(
        "2024-01-02 21:00:00",
        periods=len(close_values),
        freq="D",
        tz="UTC",
        name="bar_end",
    )
    frame = pd.DataFrame(
        {
            "open": close_values,
            "high": [value * 1.01 for value in close_values],
            "low": [value * 0.99 for value in close_values],
            "close": close_values,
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


def expected(values: list[float], data) -> pd.Series:
    return pd.Series(values, index=data.frame.index, dtype="float64")


def limits(**changes: object) -> EvaluationLimits:
    return replace(EvaluationLimits(), **changes)


def test_column_and_constant_helpers_construct_immutable_nodes() -> None:
    assert column("close") == ColumnRef(InputColumn.CLOSE)
    assert constant(2) == Constant(2.0)

    with pytest.raises(AttributeError):
        column("close").column = InputColumn.OPEN  # type: ignore[misc]


def test_constants_broadcast_and_arithmetic_composes_independently() -> None:
    data = market_data()
    expression = call(
        "add",
        call("multiply", column("close"), constant(2.0)),
        constant(1.0),
    )

    result = evaluate_feature(expression, data)

    assert_series_equal(
        result,
        expected([201.0, 221.0, 199.0, 217.0, 225.0, 211.0], data),
    )


def test_nested_returns_and_rolling_mean_match_independent_values() -> None:
    data = market_data()
    expression = call(
        "rolling_mean",
        call("simple_returns", column("close")),
        window=2,
    )

    result = evaluate_feature(expression, data)

    independently_calculated = [
        np.nan,
        np.nan,
        0.0,
        ((108.0 / 99.0 - 1.0) + (99.0 / 110.0 - 1.0)) / 2.0,
        ((112.0 / 108.0 - 1.0) + (108.0 / 99.0 - 1.0)) / 2.0,
        ((105.0 / 112.0 - 1.0) + (112.0 / 108.0 - 1.0)) / 2.0,
    ]
    assert_series_equal(
        result,
        expected(independently_calculated, data),
        check_exact=False,
        rtol=1e-12,
        atol=1e-12,
    )


def test_safe_divide_preserves_per_observation_undefined_results_as_nan() -> None:
    data = market_data()
    zero = call("subtract", column("close"), column("close"))

    result = evaluate_feature(call("safe_divide", column("close"), zero), data)

    assert result.isna().all()
    assert result.index.equals(data.frame.index)


def test_direct_nodes_are_validated_and_defaults_are_canonicalized() -> None:
    omitted = Call("lag", (ColumnRef("close"),))  # type: ignore[arg-type]
    explicit = Call(
        "lag",
        (ColumnRef(InputColumn.CLOSE),),
        (("periods", 1),),
        1,
    )

    normalized_omitted = validate_expression(omitted)
    normalized_explicit = validate_expression(explicit)

    assert normalized_omitted == normalized_explicit
    assert normalized_omitted == call("lag", column("close"), periods=1)
    assert expression_to_json(omitted) == expression_to_json(explicit)
    assert expression_fingerprint(omitted) == expression_fingerprint(explicit)


def test_parameter_order_does_not_change_canonical_representation() -> None:
    first = Call(
        "rolling_std",
        (column("close"),),
        (("window", 3), ("ddof", 1), ("min_periods", None)),
    )
    second = Call(
        "rolling_std",
        (column("close"),),
        (("min_periods", None), ("ddof", 1), ("window", 3)),
    )

    assert expression_to_json(first) == expression_to_json(second)
    assert expression_fingerprint(first) == expression_fingerprint(second)


def test_canonical_json_and_fingerprint_are_deterministic() -> None:
    expression = call("lag", column("close"))
    canonical = (
        '{"expression":{"arguments":[{"column":"close","kind":"column"}],'
        '"kind":"call","operation":"lag","operation_version":1,'
        '"parameters":{"periods":1}},"schema_version":1}'
    )

    assert expression_to_json(expression) == canonical
    assert expression_fingerprint(expression) == hashlib.sha256(
        canonical.encode("utf-8")
    ).hexdigest()


def test_fingerprint_identifies_structure_not_algebraic_equivalence() -> None:
    direct = column("close")
    algebraically_equivalent = call("add", column("close"), constant(0.0))

    assert expression_fingerprint(direct) != expression_fingerprint(
        algebraically_equivalent
    )


def test_dictionary_and_json_round_trips_preserve_canonical_expression() -> None:
    expression = call(
        "multiply",
        call("rolling_zscore", call("log_returns", column("close")), window=3),
        call("relative_volume", column("volume"), window=2),
    )

    assert expression_from_dict(expression_to_dict(expression)) == expression
    assert expression_from_json(expression_to_json(expression)) == expression


@pytest.mark.parametrize(
    "expression",
    [
        ColumnRef("adjusted_close"),  # type: ignore[arg-type]
        Constant(np.inf),
        Constant(True),  # type: ignore[arg-type]
        Call("unknown", (column("close"),)),
        Call("lag", (column("close"),), operation_version=2),
        Call("lag", [column("close")]),  # type: ignore[arg-type]
        Call("lag", (column("close"),), {"periods": 1}),  # type: ignore[arg-type]
        Call("add", (column("close"),)),
        Call("lag", (column("close"),), (("periods", 1), ("periods", 2))),
        Call("lag", (column("close"),), (("unexpected", 1),)),
    ],
)
def test_directly_constructed_invalid_dataclasses_are_rejected(expression) -> None:
    with pytest.raises(FeatureExpressionValidationError):
        validate_expression(expression)


def test_reference_cycle_is_rejected_without_recursive_hashing() -> None:
    expression = Call("lag", ())
    object.__setattr__(expression, "arguments", (expression,))

    with pytest.raises(FeatureExpressionValidationError, match="reference cycle"):
        validate_expression(expression)


def test_depth_and_node_limits_are_checked_before_serialization_or_hashing() -> None:
    deep = column("close")
    for _ in range(4):
        deep = Call("lag", (deep,))

    with pytest.raises(FeatureExpressionValidationError, match="max_depth"):
        expression_to_json(deep, limits=limits(max_depth=4))
    with pytest.raises(FeatureExpressionValidationError, match="max_depth"):
        expression_fingerprint(deep, limits=limits(max_depth=4))

    wide = Call("add", (Call("add", (column("close"), constant(1))), constant(2)))
    with pytest.raises(FeatureExpressionValidationError, match="max_nodes"):
        validate_expression(wide, limits=limits(max_nodes=4))


def test_excessive_operation_parameters_are_rejected() -> None:
    expression = Call(
        "rolling_mean",
        (column("close"),),
        (("window", 101),),
    )
    with pytest.raises(FeatureExpressionValidationError, match="max_lookback"):
        validate_expression(expression, limits=limits(max_lookback=100))

    volatility = Call(
        "rolling_volatility",
        (column("close"),),
        (("window", 2), ("annualization", 1001.0)),
    )
    with pytest.raises(
        FeatureExpressionValidationError,
        match="max_parameter_magnitude",
    ):
        validate_expression(
            volatility,
            limits=limits(max_parameter_magnitude=1000.0),
        )


def test_malformed_json_duplicate_keys_and_non_standard_numbers_are_rejected() -> None:
    duplicate = (
        '{"schema_version":1,"schema_version":1,'
        '"expression":{"kind":"column","column":"close"}}'
    )
    non_standard = (
        '{"schema_version":1,"expression":{"kind":"constant","value":NaN}}'
    )

    with pytest.raises(FeatureExpressionValidationError, match="Duplicate JSON key"):
        expression_from_json(duplicate)
    with pytest.raises(FeatureExpressionValidationError, match="Non-standard JSON"):
        expression_from_json(non_standard)


@pytest.mark.parametrize(
    "value",
    [
        {},
        {"schema_version": 2, "expression": {"kind": "column", "column": "close"}},
        {
            "schema_version": 1,
            "expression": {"kind": "column", "column": "close", "extra": True},
        },
        {
            "schema_version": 1,
            "expression": {
                "kind": "call",
                "operation": "__import__",
                "operation_version": 1,
                "arguments": [],
                "parameters": {},
            },
        },
    ],
)
def test_malformed_serialized_objects_are_rejected(value: object) -> None:
    with pytest.raises(FeatureExpressionValidationError):
        expression_from_dict(value)


def test_excessively_large_and_nested_json_is_rejected_safely() -> None:
    oversized = " " * 101
    with pytest.raises(FeatureExpressionValidationError, match="max_json_bytes"):
        expression_from_json(oversized, limits=limits(max_json_bytes=100))

    deeply_nested = (
        '{"schema_version":1,"expression":'
        + "[" * 2000
        + "0"
        + "]" * 2000
        + "}"
    )
    with pytest.raises(FeatureExpressionValidationError):
        expression_from_json(deeply_nested)


def test_cyclic_dictionary_is_rejected_safely() -> None:
    cyclic: dict[str, object] = {"schema_version": 1}
    cyclic["expression"] = cyclic

    with pytest.raises(FeatureExpressionValidationError, match="cycle"):
        expression_from_dict(cyclic)


def test_input_row_limit_is_checked_before_full_market_data_revalidation() -> None:
    data = market_data()
    data.frame.iloc[0, data.frame.columns.get_loc("close")] = -1.0

    with pytest.raises(FeatureEvaluationLimitError, match="max_input_rows"):
        evaluate_feature(
            column("close"),
            data,
            limits=limits(max_input_rows=5),
        )


def test_allocation_budget_counts_columns_constants_and_intermediate_series() -> None:
    data = market_data(closes=[100.0, 101.0, 102.0], volumes=[1.0, 2.0, 3.0])
    expression = call("add", column("close"), constant(1.0))
    # One column + one constant + two estimated add allocations = four Series.
    # Four Series times three rows requires twelve estimated elements.
    with pytest.raises(FeatureEvaluationLimitError, match="max_series_elements"):
        evaluate_feature(
            expression,
            data,
            limits=limits(max_series_elements=11),
        )


def test_market_data_is_revalidated_because_its_dataframe_is_mutable() -> None:
    data = market_data()
    data.frame.iloc[0, data.frame.columns.get_loc("close")] = -1.0

    with pytest.raises(MarketDataValidationError):
        evaluate_feature(column("close"), data)


def test_data_dependent_domain_error_is_distinct_from_per_row_nan() -> None:
    data = market_data()
    negative_prices = call("subtract", column("close"), constant(1000.0))

    with pytest.raises(FeatureEvaluationError, match="input domain"):
        evaluate_feature(call("log_returns", negative_prices), data)

    undefined = evaluate_feature(
        call("safe_divide", column("close"), constant(0.0)),
        data,
    )
    assert undefined.isna().all()


def test_evaluation_preserves_timestamps_and_does_not_mutate_market_data() -> None:
    data = market_data()
    original = data.frame.copy(deep=True)

    result = evaluate_feature(call("ema", column("close"), span=3), data)

    assert result.index.equals(data.frame.index)
    assert result.dtype == "float64"
    assert result.name is None
    assert_frame_equal(data.frame, original)


def test_repeated_subexpression_is_evaluated_once_with_memoization(monkeypatch) -> None:
    data = market_data()
    shared = call("rolling_mean", column("close"), window=2)
    expression = call("add", shared, shared)
    original_spec = features_module._OPERATION_CATALOG[("rolling_mean", 1)]
    calls = 0

    def counted(values: pd.Series, **parameters: object) -> pd.Series:
        nonlocal calls
        calls += 1
        return original_spec.evaluator(values, **parameters)

    catalog = dict(features_module._OPERATION_CATALOG)
    catalog[("rolling_mean", 1)] = replace(original_spec, evaluator=counted)
    monkeypatch.setattr(features_module, "_OPERATION_CATALOG", MappingProxyType(catalog))

    evaluate_feature(expression, data)

    assert calls == 1


@pytest.mark.parametrize(
    "expression",
    [
        pytest.param(call("add", column("close"), constant(2.0)), id="add"),
        pytest.param(call("subtract", column("close"), constant(2.0)), id="subtract"),
        pytest.param(call("multiply", column("close"), constant(2.0)), id="multiply"),
        pytest.param(call("safe_divide", column("close"), constant(2.0)), id="safe_divide"),
        pytest.param(call("lag", column("close"), periods=2), id="lag"),
        pytest.param(call("rolling_mean", column("close"), window=3), id="rolling_mean"),
        pytest.param(call("rolling_std", column("close"), window=3), id="rolling_std"),
        pytest.param(call("rolling_min", column("close"), window=3), id="rolling_min"),
        pytest.param(call("rolling_max", column("close"), window=3), id="rolling_max"),
        pytest.param(call("rolling_zscore", column("close"), window=3), id="rolling_zscore"),
        pytest.param(call("ema", column("close"), span=3), id="ema"),
        pytest.param(call("simple_returns", column("close")), id="simple_returns"),
        pytest.param(call("log_returns", column("close")), id="log_returns"),
        pytest.param(
            call(
                "rolling_volatility",
                call("log_returns", column("close")),
                window=3,
            ),
            id="rolling_volatility",
        ),
        pytest.param(call("relative_volume", column("volume"), window=3), id="relative_volume"),
        pytest.param(call("wilders_rsi", column("close"), window=3), id="wilders_rsi"),
    ],
)
def test_every_allowed_operation_is_prefix_stable(expression) -> None:
    complete = market_data(
        closes=[100.0, 101.0, 99.0, 103.0, 102.0, 105.0, 104.0, 108.0, 1000.0, 0.5],
        volumes=[100.0, 120.0, 110.0, 140.0, 130.0, 160.0, 150.0, 180.0, 10000.0, 1.0],
    )
    prefix_frame = complete.frame.iloc[:8].copy(deep=True)
    prefix = validate_daily_ohlcv(prefix_frame, complete.metadata)

    prefix_result = evaluate_feature(expression, prefix)
    complete_result = evaluate_feature(expression, complete).loc[prefix.frame.index]

    assert_series_equal(
        prefix_result,
        complete_result,
        check_exact=False,
        rtol=1e-12,
        atol=1e-12,
    )


def test_operation_catalog_contains_machine_readable_research_metadata() -> None:
    specification = features_module._OPERATION_CATALOG[("rolling_volatility", 1)]

    assert specification.definition
    assert specification.argument_names == ("returns",)
    assert specification.input_domains == (features_module.InputDomain.REAL,)
    assert {parameter.name for parameter in specification.parameters} == {
        "window",
        "annualization",
        "min_periods",
        "ddof",
    }
    assert specification.constraints
    assert specification.causal is True
    assert specification.estimated_series_allocations > 0

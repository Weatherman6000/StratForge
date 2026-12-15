"""Causal evaluation of close-known market conditions.

Signals are nullable pandas Boolean Series indexed by the market-data
``bar_end`` timestamps.  A true value is known only after that daily bar is
complete.  A future backtester must therefore schedule an order for the next
available session open; this module does not shift signals or execute orders.

Position-dependent conditions and protective intraday orders are intentionally
not evaluated here.  They require state and OHLC execution semantics supplied
by the future custom event-driven reference backtester.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

import pandas as pd

from . import features as _features
from .data import validate_daily_ohlcv
from .features import DEFAULT_EVALUATION_LIMITS, EvaluationLimits, FeatureExpression
from .models import DailyMarketData
from .strategies import (
    DEFAULT_STRATEGY_LIMITS,
    AllOf,
    AnyOf,
    ComparisonOperator,
    CrossCondition,
    CrossDirection,
    FeatureComparison,
    MarketCondition,
    Not,
    StrategyEvaluationLimitError,
    StrategyLimits,
    StrategyValidationError,
    _condition_features,
    _preflight_conditions,
    _validate_feature_budget,
    _validate_limits,
    validate_market_condition,
)


@dataclass(frozen=True, slots=True)
class EvaluatedMarketConditions:
    """Ordered results for a batch evaluated with one shared feature cache."""

    signals: tuple[pd.Series, ...]
    unique_feature_count: int


_COMPARISON_METHODS: Final = {
    ComparisonOperator.GREATER_THAN: pd.Series.gt,
    ComparisonOperator.GREATER_THAN_OR_EQUAL: pd.Series.ge,
    ComparisonOperator.LESS_THAN: pd.Series.lt,
    ComparisonOperator.LESS_THAN_OR_EQUAL: pd.Series.le,
    ComparisonOperator.EQUAL: pd.Series.eq,
    ComparisonOperator.NOT_EQUAL: pd.Series.ne,
}


def _nullable_comparison(
    left: pd.Series,
    right: pd.Series,
    operator: ComparisonOperator,
) -> pd.Series:
    valid = left.notna() & right.notna()
    compared = _COMPARISON_METHODS[operator](left, right)
    result = pd.Series(pd.NA, index=left.index.copy(), dtype="boolean")
    result.loc[valid] = compared.loc[valid].to_numpy(dtype=bool)
    return result


def _evaluate_condition_node(
    condition: MarketCondition,
    feature_values: dict[FeatureExpression, pd.Series],
) -> pd.Series:
    if type(condition) is FeatureComparison:
        return _nullable_comparison(
            feature_values[condition.left],
            feature_values[condition.right],
            condition.operator,
        )
    if type(condition) is CrossCondition:
        left = feature_values[condition.left]
        right = feature_values[condition.right]
        previous_left = left.shift(1)
        previous_right = right.shift(1)
        valid = (
            left.notna()
            & right.notna()
            & previous_left.notna()
            & previous_right.notna()
        )
        if condition.direction is CrossDirection.CROSSOVER:
            crossed = (left > right) & (previous_left <= previous_right)
        else:
            crossed = (left < right) & (previous_left >= previous_right)
        result = pd.Series(pd.NA, index=left.index.copy(), dtype="boolean")
        result.loc[valid] = crossed.loc[valid].to_numpy(dtype=bool)
        return result
    if type(condition) in (AllOf, AnyOf):
        children = [
            _evaluate_condition_node(child, feature_values)
            for child in condition.conditions
        ]
        result = children[0].copy(deep=True)
        for child in children[1:]:
            result = result & child if type(condition) is AllOf else result | child
        return result.astype("boolean")
    if type(condition) is Not:
        return (~_evaluate_condition_node(condition.condition, feature_values)).astype(
            "boolean"
        )
    raise StrategyValidationError(
        "Market-condition evaluation cannot evaluate position-dependent nodes"
    )


def evaluate_market_conditions(
    conditions: Sequence[MarketCondition],
    market_data: DailyMarketData,
    *,
    limits: StrategyLimits = DEFAULT_STRATEGY_LIMITS,
    feature_limits: EvaluationLimits = DEFAULT_EVALUATION_LIMITS,
) -> EvaluatedMarketConditions:
    """Evaluate market trees together, deduplicating identical feature trees.

    Deduplication uses canonical feature-expression equality.  It does not
    attempt algebraic equivalence, so structurally different formulas are
    evaluated separately even if they happen to produce the same values.
    """

    checked_limits = _validate_limits(limits)
    if isinstance(conditions, (str, bytes)) or not isinstance(conditions, Sequence):
        raise TypeError("conditions must be a non-empty sequence")
    raw_conditions = tuple(conditions)
    if not raw_conditions:
        raise StrategyValidationError("conditions must contain at least one tree")
    _preflight_conditions(raw_conditions, checked_limits)
    normalized = tuple(
        validate_market_condition(
            condition, limits=checked_limits, feature_limits=feature_limits
        )
        for condition in raw_conditions
    )
    _preflight_conditions(normalized, checked_limits)
    _validate_feature_budget(normalized, checked_limits, feature_limits)

    if not isinstance(market_data, DailyMarketData):
        raise TypeError("market_data must be a DailyMarketData instance")
    frame = market_data.frame
    if isinstance(frame, pd.DataFrame) and len(frame) > checked_limits.max_input_rows:
        raise StrategyEvaluationLimitError(
            f"Input exceeds max_input_rows ({len(frame)} > {checked_limits.max_input_rows})"
        )
    validated_data = validate_daily_ohlcv(frame, market_data.metadata)
    rows = len(validated_data.frame)

    unique_features: dict[FeatureExpression, None] = {}
    for condition in normalized:
        for expression in _condition_features(condition):
            unique_features.setdefault(expression, None)

    estimated_allocations = 0
    for expression in unique_features:
        _, summary = _features._validate_and_normalize(expression, feature_limits)
        estimated_allocations += summary.estimated_series_allocations
    condition_nodes = _preflight_conditions(normalized, checked_limits).node_count
    # Comparisons/Boolean nodes need an output and at least one temporary mask.
    estimated_allocations += 2 * condition_nodes
    estimated_elements = rows * estimated_allocations
    if estimated_elements > checked_limits.max_series_elements:
        raise StrategyEvaluationLimitError(
            "Condition evaluation exceeds max_series_elements "
            f"({estimated_elements} > {checked_limits.max_series_elements}); "
            "estimate includes feature operations, condition outputs, and masks"
        )

    feature_values = {
        expression: _features.evaluate_feature(
            expression, validated_data, limits=feature_limits
        )
        for expression in unique_features
    }
    signals = tuple(
        _evaluate_condition_node(condition, feature_values).copy(deep=True)
        for condition in normalized
    )
    for signal in signals:
        signal.name = None
    return EvaluatedMarketConditions(signals, len(unique_features))


def evaluate_market_condition(
    condition: MarketCondition,
    market_data: DailyMarketData,
    *,
    limits: StrategyLimits = DEFAULT_STRATEGY_LIMITS,
    feature_limits: EvaluationLimits = DEFAULT_EVALUATION_LIMITS,
) -> pd.Series:
    """Evaluate one recursive causal market tree with nullable Boolean output."""

    return evaluate_market_conditions(
        (condition,),
        market_data,
        limits=limits,
        feature_limits=feature_limits,
    ).signals[0]

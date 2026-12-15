"""Bounded, serializable specifications for single-asset long-only strategies.

Strategy specifications describe close-evaluated conditions and protective-risk
configuration.  They do not execute orders, choose a share quantity, allocate
capital, or establish that a strategy is statistically credible, economically
valuable, theoretically plausible, or suitable for a particular user.

Market conditions are causal trees over the existing feature-expression
language.  Position conditions are a separate node type because their values
depend on future backtester state rather than market data alone.  Entry trees
must be entirely market-derived; exit trees may compose both kinds of nodes.
"""

from dataclasses import dataclass
from enum import StrEnum
import hashlib
import json
import math
from numbers import Integral, Real
from typing import Final, TypeAlias

from . import features as _features
from .features import (
    DEFAULT_EVALUATION_LIMITS,
    EvaluationLimits,
    FeatureExpression,
    expression_from_dict,
    expression_to_dict,
)


STRATEGY_SCHEMA_VERSION: Final[int] = 1
STRATEGY_TYPE: Final[str] = "single_asset_long_only"


class StrategyValidationError(ValueError):
    """Raised when a strategy or condition tree is malformed."""


class StrategyEvaluationLimitError(RuntimeError):
    """Raised before evaluation when a strategy exceeds a resource budget."""


class ComparisonOperator(StrEnum):
    GREATER_THAN = "greater_than"
    GREATER_THAN_OR_EQUAL = "greater_than_or_equal"
    LESS_THAN = "less_than"
    LESS_THAN_OR_EQUAL = "less_than_or_equal"
    EQUAL = "equal"
    NOT_EQUAL = "not_equal"


class CrossDirection(StrEnum):
    CROSSOVER = "crossover"
    CROSSUNDER = "crossunder"


class PositionMetric(StrEnum):
    """Close-known state supplied by a future backtest event loop."""

    BARS_HELD = "bars_held"
    UNREALIZED_RETURN_AT_CLOSE = "unrealized_return_at_close"


class IntrabarConflictPolicy(StrEnum):
    """Assumption used when one daily bar touches both protective thresholds."""

    STOP_FIRST = "stop_first"
    TAKE_PROFIT_FIRST = "take_profit_first"
    ERROR = "error"


@dataclass(frozen=True, slots=True)
class FeatureComparison:
    left: FeatureExpression
    operator: ComparisonOperator
    right: FeatureExpression


@dataclass(frozen=True, slots=True)
class CrossCondition:
    left: FeatureExpression
    right: FeatureExpression
    direction: CrossDirection


@dataclass(frozen=True, slots=True)
class AllOf:
    conditions: tuple["Condition", ...]


@dataclass(frozen=True, slots=True)
class AnyOf:
    conditions: tuple["Condition", ...]


@dataclass(frozen=True, slots=True)
class Not:
    condition: "Condition"


@dataclass(frozen=True, slots=True)
class PositionComparison:
    metric: PositionMetric
    operator: ComparisonOperator
    value: float


MarketCondition: TypeAlias = FeatureComparison | CrossCondition | AllOf | AnyOf | Not
Condition: TypeAlias = MarketCondition | PositionComparison


@dataclass(frozen=True, slots=True)
class RiskExitRules:
    """Protective orders and holding limit interpreted by a future backtester.

    Fractions are relative to the eventual entry price.  Stop-loss and
    take-profit thresholds are intraday protective orders, unlike condition
    trees, which are evaluated only after a daily bar is complete.
    """

    stop_loss_fraction: float | None = None
    take_profit_fraction: float | None = None
    maximum_holding_bars: int | None = None
    intrabar_conflict_policy: IntrabarConflictPolicy = IntrabarConflictPolicy.STOP_FIRST


@dataclass(frozen=True, slots=True)
class LongOnlyStrategy:
    """A single-asset strategy allowing at most one open long position.

    "One position" describes state (flat or long), not share quantity.  Actual
    quantity and capital allocation belong to the future backtester.
    """

    strategy_id: str
    revision: int
    entry_condition: MarketCondition
    exit_condition: Condition | None = None
    risk_exits: RiskExitRules = RiskExitRules()
    description: str | None = None
    metadata: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True, slots=True)
class StrategyLimits:
    """Structural, serialization, and signal-evaluation resource budgets."""

    max_condition_nodes: int = 64
    max_condition_depth: int = 12
    max_unique_features: int = 32
    max_total_feature_nodes: int = 256
    max_json_bytes: int = 131_072
    max_input_rows: int = 1_000_000
    max_boolean_operands: int = 16
    max_holding_bars: int = 100_000
    max_risk_fraction: float = 100.0
    max_series_elements: int = 50_000_000


DEFAULT_STRATEGY_LIMITS: Final[StrategyLimits] = StrategyLimits()


@dataclass(frozen=True, slots=True)
class _ConditionSummary:
    node_count: int
    depth: int
    contains_position: bool


def _validate_positive_limit(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"StrategyLimits.{name} must be an integer")
    normalized = int(value)
    if normalized <= 0:
        raise ValueError(f"StrategyLimits.{name} must be greater than zero")
    return normalized


def _validate_limits(limits: StrategyLimits) -> StrategyLimits:
    if not isinstance(limits, StrategyLimits):
        raise TypeError("limits must be a StrategyLimits instance")
    for name in (
        "max_condition_nodes",
        "max_condition_depth",
        "max_unique_features",
        "max_total_feature_nodes",
        "max_json_bytes",
        "max_input_rows",
        "max_boolean_operands",
        "max_holding_bars",
        "max_series_elements",
    ):
        _validate_positive_limit(getattr(limits, name), name)
    value = limits.max_risk_fraction
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError("StrategyLimits.max_risk_fraction must be a real number")
    if not math.isfinite(float(value)) or float(value) <= 0.0:
        raise ValueError(
            "StrategyLimits.max_risk_fraction must be finite and greater than zero"
        )
    return limits


def _enum(value: object, enum_type: type[StrEnum], field: str) -> StrEnum:
    if isinstance(value, enum_type):
        return value
    if isinstance(value, str):
        try:
            return enum_type(value)
        except ValueError as error:
            raise StrategyValidationError(f"Unsupported {field}: {value!r}") from error
    raise StrategyValidationError(f"{field} must be a {enum_type.__name__} or string")


def _finite_real(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise StrategyValidationError(f"{field} must be a real number")
    try:
        normalized = float(value)
    except (OverflowError, ValueError) as error:
        raise StrategyValidationError(f"{field} must be finite") from error
    if not math.isfinite(normalized):
        raise StrategyValidationError(f"{field} must be finite")
    return 0.0 if normalized == 0.0 else normalized


def _condition_children(node: object, limits: StrategyLimits) -> tuple[object, ...]:
    if type(node) in (FeatureComparison, CrossCondition, PositionComparison):
        return ()
    if type(node) in (AllOf, AnyOf):
        conditions = node.conditions
        if type(conditions) is not tuple:
            raise StrategyValidationError(
                f"{type(node).__name__}.conditions must be a tuple"
            )
        if len(conditions) < 2:
            raise StrategyValidationError(
                f"{type(node).__name__} requires at least two conditions"
            )
        if len(conditions) > limits.max_boolean_operands:
            raise StrategyValidationError(
                f"{type(node).__name__} exceeds max_boolean_operands "
                f"({len(conditions)} > {limits.max_boolean_operands})"
            )
        return conditions
    if type(node) is Not:
        return (node.condition,)
    raise StrategyValidationError(
        "Condition nodes must be FeatureComparison, CrossCondition, AllOf, "
        "AnyOf, Not, or PositionComparison instances"
    )


def _preflight_conditions(
    roots: tuple[object, ...],
    limits: StrategyLimits,
) -> _ConditionSummary:
    """Bound direct trees without recursive calls or dataclass hashing."""

    stack: list[tuple[object, int, bool]] = [
        (root, 1, False) for root in reversed(roots)
    ]
    active_ids: set[int] = set()
    node_count = 0
    maximum_depth = 0
    contains_position = False
    while stack:
        node, depth, exiting = stack.pop()
        node_id = id(node)
        if exiting:
            active_ids.remove(node_id)
            continue
        node_count += 1
        if node_count > limits.max_condition_nodes:
            raise StrategyValidationError(
                "Condition trees exceed max_condition_nodes "
                f"({node_count} > {limits.max_condition_nodes})"
            )
        if depth > limits.max_condition_depth:
            raise StrategyValidationError(
                "Condition tree exceeds max_condition_depth "
                f"({depth} > {limits.max_condition_depth})"
            )
        maximum_depth = max(maximum_depth, depth)
        if node_id in active_ids:
            raise StrategyValidationError("Condition tree contains a reference cycle")
        active_ids.add(node_id)
        stack.append((node, depth, True))
        children = _condition_children(node, limits)
        if type(node) is PositionComparison:
            contains_position = True
        for child in reversed(children):
            stack.append((child, depth + 1, False))
    return _ConditionSummary(node_count, maximum_depth, contains_position)


def _normalize_position_comparison(node: PositionComparison) -> PositionComparison:
    metric = _enum(node.metric, PositionMetric, "PositionComparison.metric")
    operator = _enum(node.operator, ComparisonOperator, "PositionComparison.operator")
    value = _finite_real(node.value, "PositionComparison.value")
    if metric is PositionMetric.BARS_HELD:
        if not value.is_integer() or value < 0.0:
            raise StrategyValidationError(
                "BARS_HELD comparison value must be a non-negative integer"
            )
    return PositionComparison(metric, operator, value)  # type: ignore[arg-type]


def _normalize_condition_node(
    node: Condition,
    *,
    limits: StrategyLimits,
    feature_limits: EvaluationLimits,
) -> Condition:
    if type(node) is FeatureComparison:
        return FeatureComparison(
            _features.validate_expression(node.left, limits=feature_limits),
            _enum(node.operator, ComparisonOperator, "FeatureComparison.operator"),  # type: ignore[arg-type]
            _features.validate_expression(node.right, limits=feature_limits),
        )
    if type(node) is CrossCondition:
        return CrossCondition(
            _features.validate_expression(node.left, limits=feature_limits),
            _features.validate_expression(node.right, limits=feature_limits),
            _enum(node.direction, CrossDirection, "CrossCondition.direction"),  # type: ignore[arg-type]
        )
    if type(node) in (AllOf, AnyOf):
        normalized = tuple(
            _normalize_condition_node(
                child, limits=limits, feature_limits=feature_limits
            )
            for child in node.conditions
        )
        return AllOf(normalized) if type(node) is AllOf else AnyOf(normalized)
    if type(node) is Not:
        return Not(
            _normalize_condition_node(
                node.condition, limits=limits, feature_limits=feature_limits
            )
        )
    if type(node) is PositionComparison:
        return _normalize_position_comparison(node)
    raise StrategyValidationError("Unsupported condition node")


def _condition_features(condition: Condition) -> tuple[FeatureExpression, ...]:
    features: list[FeatureExpression] = []
    stack: list[Condition] = [condition]
    while stack:
        node = stack.pop()
        if type(node) in (FeatureComparison, CrossCondition):
            features.extend((node.left, node.right))
        elif type(node) in (AllOf, AnyOf):
            stack.extend(reversed(node.conditions))
        elif type(node) is Not:
            stack.append(node.condition)
    return tuple(features)


def _validate_feature_budget(
    conditions: tuple[Condition, ...],
    limits: StrategyLimits,
    feature_limits: EvaluationLimits,
) -> None:
    unique = set()
    total_nodes = 0
    for condition in conditions:
        for expression in _condition_features(condition):
            if expression in unique:
                continue
            unique.add(expression)
            _, summary = _features._validate_and_normalize(expression, feature_limits)
            total_nodes += summary.node_count
    if len(unique) > limits.max_unique_features:
        raise StrategyValidationError(
            "Condition trees exceed max_unique_features "
            f"({len(unique)} > {limits.max_unique_features})"
        )
    if total_nodes > limits.max_total_feature_nodes:
        raise StrategyValidationError(
            "Condition trees exceed max_total_feature_nodes "
            f"({total_nodes} > {limits.max_total_feature_nodes})"
        )


def validate_condition(
    condition: Condition,
    *,
    allow_position: bool = True,
    limits: StrategyLimits = DEFAULT_STRATEGY_LIMITS,
    feature_limits: EvaluationLimits = DEFAULT_EVALUATION_LIMITS,
) -> Condition:
    """Return a canonical condition after recursive structural validation."""

    checked_limits = _validate_limits(limits)
    summary = _preflight_conditions((condition,), checked_limits)
    if summary.contains_position and not allow_position:
        raise StrategyValidationError(
            "Position-dependent conditions are not allowed in market-only trees"
        )
    normalized = _normalize_condition_node(
        condition, limits=checked_limits, feature_limits=feature_limits
    )
    _validate_feature_budget((normalized,), checked_limits, feature_limits)
    return normalized


def validate_market_condition(
    condition: MarketCondition,
    *,
    limits: StrategyLimits = DEFAULT_STRATEGY_LIMITS,
    feature_limits: EvaluationLimits = DEFAULT_EVALUATION_LIMITS,
) -> MarketCondition:
    normalized = validate_condition(
        condition,
        allow_position=False,
        limits=limits,
        feature_limits=feature_limits,
    )
    return normalized  # type: ignore[return-value]


def _normalize_risk_exits(
    risk: object,
    limits: StrategyLimits,
) -> RiskExitRules:
    if not isinstance(risk, RiskExitRules):
        raise StrategyValidationError("risk_exits must be a RiskExitRules instance")

    def optional_fraction(value: object, field: str, *, stop: bool) -> float | None:
        if value is None:
            return None
        normalized = _finite_real(value, field)
        if normalized <= 0.0:
            raise StrategyValidationError(f"{field} must be greater than zero")
        if stop and normalized > 1.0:
            raise StrategyValidationError(f"{field} must not exceed 1.0")
        if normalized > limits.max_risk_fraction:
            raise StrategyValidationError(
                f"{field} exceeds max_risk_fraction "
                f"({normalized} > {limits.max_risk_fraction})"
            )
        return normalized

    stop_loss = optional_fraction(
        risk.stop_loss_fraction, "stop_loss_fraction", stop=True
    )
    take_profit = optional_fraction(
        risk.take_profit_fraction, "take_profit_fraction", stop=False
    )
    holding = risk.maximum_holding_bars
    if holding is not None:
        if isinstance(holding, bool) or not isinstance(holding, Integral):
            raise StrategyValidationError("maximum_holding_bars must be an integer")
        holding = int(holding)
        if holding <= 0:
            raise StrategyValidationError(
                "maximum_holding_bars must be greater than zero"
            )
        if holding > limits.max_holding_bars:
            raise StrategyValidationError(
                "maximum_holding_bars exceeds max_holding_bars "
                f"({holding} > {limits.max_holding_bars})"
            )
    policy = _enum(
        risk.intrabar_conflict_policy,
        IntrabarConflictPolicy,
        "intrabar_conflict_policy",
    )
    return RiskExitRules(stop_loss, take_profit, holding, policy)  # type: ignore[arg-type]


def _normalize_provenance(
    strategy: LongOnlyStrategy,
) -> tuple[str, int, str | None, tuple[tuple[str, str], ...]]:
    strategy_id = strategy.strategy_id
    if not isinstance(strategy_id, str) or not strategy_id or strategy_id != strategy_id.strip():
        raise StrategyValidationError(
            "strategy_id must be a non-empty string without surrounding whitespace"
        )
    revision = strategy.revision
    if isinstance(revision, bool) or not isinstance(revision, Integral):
        raise StrategyValidationError("revision must be an integer")
    revision = int(revision)
    if revision <= 0:
        raise StrategyValidationError("revision must be greater than zero")
    description = strategy.description
    if description is not None and not isinstance(description, str):
        raise StrategyValidationError("description must be a string or null")
    metadata = strategy.metadata
    if type(metadata) is not tuple:
        raise StrategyValidationError("metadata must be a tuple of string pairs")
    normalized_metadata: dict[str, str] = {}
    for item in metadata:
        if type(item) is not tuple or len(item) != 2:
            raise StrategyValidationError("metadata entries must be two-item tuples")
        key, value = item
        if not isinstance(key, str) or not key:
            raise StrategyValidationError("metadata keys must be non-empty strings")
        if not isinstance(value, str):
            raise StrategyValidationError("metadata values must be strings")
        if key in normalized_metadata:
            raise StrategyValidationError(f"Duplicate metadata key: {key!r}")
        normalized_metadata[key] = value
    return strategy_id, revision, description, tuple(sorted(normalized_metadata.items()))


def validate_strategy(
    strategy: LongOnlyStrategy,
    *,
    limits: StrategyLimits = DEFAULT_STRATEGY_LIMITS,
    feature_limits: EvaluationLimits = DEFAULT_EVALUATION_LIMITS,
) -> LongOnlyStrategy:
    """Validate direct dataclass construction and return a canonical strategy."""

    checked_limits = _validate_limits(limits)
    if not isinstance(strategy, LongOnlyStrategy):
        raise StrategyValidationError("strategy must be a LongOnlyStrategy instance")
    roots: tuple[Condition, ...] = (
        (strategy.entry_condition,)
        if strategy.exit_condition is None
        else (strategy.entry_condition, strategy.exit_condition)
    )
    _preflight_conditions(roots, checked_limits)
    entry = _normalize_condition_node(
        strategy.entry_condition,
        limits=checked_limits,
        feature_limits=feature_limits,
    )
    if _preflight_conditions((entry,), checked_limits).contains_position:
        raise StrategyValidationError(
            "entry_condition must not contain position-dependent conditions"
        )
    exit_condition = None
    if strategy.exit_condition is not None:
        exit_condition = _normalize_condition_node(
            strategy.exit_condition,
            limits=checked_limits,
            feature_limits=feature_limits,
        )
    normalized_conditions = (entry,) if exit_condition is None else (entry, exit_condition)
    _validate_feature_budget(normalized_conditions, checked_limits, feature_limits)
    risk = _normalize_risk_exits(strategy.risk_exits, checked_limits)
    if (
        exit_condition is None
        and risk.stop_loss_fraction is None
        and risk.take_profit_fraction is None
        and risk.maximum_holding_bars is None
    ):
        raise StrategyValidationError("A strategy must define at least one exit mechanism")
    strategy_id, revision, description, metadata = _normalize_provenance(strategy)
    return LongOnlyStrategy(
        strategy_id=strategy_id,
        revision=revision,
        entry_condition=entry,  # type: ignore[arg-type]
        exit_condition=exit_condition,
        risk_exits=risk,
        description=description,
        metadata=metadata,
    )


def compare(
    left: FeatureExpression,
    operator: ComparisonOperator | str,
    right: FeatureExpression,
) -> FeatureComparison:
    return validate_market_condition(FeatureComparison(left, operator, right))  # type: ignore[arg-type,return-value]


def crossover(left: FeatureExpression, right: FeatureExpression) -> CrossCondition:
    return validate_market_condition(  # type: ignore[return-value]
        CrossCondition(left, right, CrossDirection.CROSSOVER)
    )


def crossunder(left: FeatureExpression, right: FeatureExpression) -> CrossCondition:
    return validate_market_condition(  # type: ignore[return-value]
        CrossCondition(left, right, CrossDirection.CROSSUNDER)
    )


def all_of(*conditions: Condition) -> AllOf:
    return validate_condition(AllOf(tuple(conditions)))  # type: ignore[return-value]


def any_of(*conditions: Condition) -> AnyOf:
    return validate_condition(AnyOf(tuple(conditions)))  # type: ignore[return-value]


def not_(condition: Condition) -> Not:
    return validate_condition(Not(condition))  # type: ignore[return-value]


def position_compare(
    metric: PositionMetric | str,
    operator: ComparisonOperator | str,
    value: Real,
) -> PositionComparison:
    return validate_condition(  # type: ignore[return-value]
        PositionComparison(metric, operator, value)  # type: ignore[arg-type]
    )


def _condition_to_dict(condition: Condition) -> dict[str, object]:
    if type(condition) is FeatureComparison:
        return {
            "kind": "feature_comparison",
            "left": expression_to_dict(condition.left),
            "operator": condition.operator.value,
            "right": expression_to_dict(condition.right),
        }
    if type(condition) is CrossCondition:
        return {
            "kind": "cross",
            "left": expression_to_dict(condition.left),
            "right": expression_to_dict(condition.right),
            "direction": condition.direction.value,
        }
    if type(condition) in (AllOf, AnyOf):
        return {
            "kind": "all_of" if type(condition) is AllOf else "any_of",
            "conditions": [_condition_to_dict(child) for child in condition.conditions],
        }
    if type(condition) is Not:
        return {"kind": "not", "condition": _condition_to_dict(condition.condition)}
    return {
        "kind": "position_comparison",
        "metric": condition.metric.value,
        "operator": condition.operator.value,
        "value": condition.value,
    }


def _risk_to_dict(risk: RiskExitRules) -> dict[str, object]:
    return {
        "stop_loss_fraction": risk.stop_loss_fraction,
        "take_profit_fraction": risk.take_profit_fraction,
        "maximum_holding_bars": risk.maximum_holding_bars,
        "intrabar_conflict_policy": risk.intrabar_conflict_policy.value,
    }


def strategy_to_dict(
    strategy: LongOnlyStrategy,
    *,
    limits: StrategyLimits = DEFAULT_STRATEGY_LIMITS,
    feature_limits: EvaluationLimits = DEFAULT_EVALUATION_LIMITS,
) -> dict[str, object]:
    normalized = validate_strategy(
        strategy, limits=limits, feature_limits=feature_limits
    )
    return {
        "schema_version": STRATEGY_SCHEMA_VERSION,
        "strategy": {
            "strategy_type": STRATEGY_TYPE,
            "provenance": {
                "strategy_id": normalized.strategy_id,
                "revision": normalized.revision,
                "description": normalized.description,
                "metadata": dict(normalized.metadata),
            },
            "entry_condition": _condition_to_dict(normalized.entry_condition),
            "exit_condition": (
                None
                if normalized.exit_condition is None
                else _condition_to_dict(normalized.exit_condition)
            ),
            "risk_exits": _risk_to_dict(normalized.risk_exits),
        },
    }


def _preflight_serialized(value: object, limits: StrategyLimits) -> None:
    maximum_depth = 4 * limits.max_condition_depth + 16
    maximum_items = limits.max_condition_nodes * 80 + limits.max_total_feature_nodes * 30 + 128
    stack: list[tuple[object, int, bool]] = [(value, 1, False)]
    active: set[int] = set()
    items = 0
    while stack:
        current, depth, exiting = stack.pop()
        if type(current) not in (dict, list):
            if isinstance(current, str) and len(current.encode("utf-8")) > limits.max_json_bytes:
                raise StrategyValidationError("Serialized string exceeds max_json_bytes")
            continue
        current_id = id(current)
        if exiting:
            active.remove(current_id)
            continue
        if current_id in active:
            raise StrategyValidationError("Serialized strategy contains a cycle")
        if depth > maximum_depth:
            raise StrategyValidationError("Serialized strategy is excessively nested")
        items += len(current) + 1
        if items > maximum_items:
            raise StrategyValidationError("Serialized strategy contains too many items")
        active.add(current_id)
        stack.append((current, depth, True))
        children = list(current.values()) if type(current) is dict else current
        for child in reversed(children):
            stack.append((child, depth + 1, False))


def _require_fields(value: object, fields: set[str], path: str) -> dict[str, object]:
    if type(value) is not dict:
        raise StrategyValidationError(f"{path} must be an object")
    if not all(isinstance(key, str) for key in value):
        raise StrategyValidationError(f"{path} keys must be strings")
    actual = set(value)
    if actual != fields:
        missing = sorted(fields - actual)
        extra = sorted(actual - fields)
        raise StrategyValidationError(
            f"{path} fields do not match schema; missing={missing}, extra={extra}"
        )
    return value  # type: ignore[return-value]


def _condition_from_dict(
    value: object,
    *,
    limits: StrategyLimits,
    feature_limits: EvaluationLimits,
    path: str,
) -> Condition:
    if type(value) is not dict:
        raise StrategyValidationError(f"{path} must be an object")
    kind = value.get("kind")
    if kind == "feature_comparison":
        node = _require_fields(value, {"kind", "left", "operator", "right"}, path)
        return FeatureComparison(
            expression_from_dict(node["left"], limits=feature_limits),
            node["operator"],  # type: ignore[arg-type]
            expression_from_dict(node["right"], limits=feature_limits),
        )
    if kind == "cross":
        node = _require_fields(value, {"kind", "left", "right", "direction"}, path)
        return CrossCondition(
            expression_from_dict(node["left"], limits=feature_limits),
            expression_from_dict(node["right"], limits=feature_limits),
            node["direction"],  # type: ignore[arg-type]
        )
    if kind in ("all_of", "any_of"):
        node = _require_fields(value, {"kind", "conditions"}, path)
        raw_children = node["conditions"]
        if type(raw_children) is not list:
            raise StrategyValidationError(f"{path}.conditions must be an array")
        children = tuple(
            _condition_from_dict(
                child,
                limits=limits,
                feature_limits=feature_limits,
                path=f"{path}.conditions[{index}]",
            )
            for index, child in enumerate(raw_children)
        )
        return AllOf(children) if kind == "all_of" else AnyOf(children)
    if kind == "not":
        node = _require_fields(value, {"kind", "condition"}, path)
        return Not(
            _condition_from_dict(
                node["condition"],
                limits=limits,
                feature_limits=feature_limits,
                path=f"{path}.condition",
            )
        )
    if kind == "position_comparison":
        node = _require_fields(value, {"kind", "metric", "operator", "value"}, path)
        return PositionComparison(
            node["metric"], node["operator"], node["value"]  # type: ignore[arg-type]
        )
    raise StrategyValidationError(f"{path}.kind is unsupported: {kind!r}")


def strategy_from_dict(
    value: object,
    *,
    limits: StrategyLimits = DEFAULT_STRATEGY_LIMITS,
    feature_limits: EvaluationLimits = DEFAULT_EVALUATION_LIMITS,
) -> LongOnlyStrategy:
    checked_limits = _validate_limits(limits)
    _preflight_serialized(value, checked_limits)
    root = _require_fields(value, {"schema_version", "strategy"}, "root")
    if root["schema_version"] != STRATEGY_SCHEMA_VERSION:
        raise StrategyValidationError(
            f"Unsupported strategy schema_version: {root['schema_version']!r}"
        )
    body = _require_fields(
        root["strategy"],
        {"strategy_type", "provenance", "entry_condition", "exit_condition", "risk_exits"},
        "strategy",
    )
    if body["strategy_type"] != STRATEGY_TYPE:
        raise StrategyValidationError(
            f"Unsupported strategy_type: {body['strategy_type']!r}"
        )
    provenance = _require_fields(
        body["provenance"],
        {"strategy_id", "revision", "description", "metadata"},
        "strategy.provenance",
    )
    metadata_value = provenance["metadata"]
    if type(metadata_value) is not dict or not all(
        isinstance(key, str) and isinstance(item, str)
        for key, item in metadata_value.items()
    ):
        raise StrategyValidationError("strategy.provenance.metadata must map strings to strings")
    risk = _require_fields(
        body["risk_exits"],
        {
            "stop_loss_fraction",
            "take_profit_fraction",
            "maximum_holding_bars",
            "intrabar_conflict_policy",
        },
        "strategy.risk_exits",
    )
    exit_value = body["exit_condition"]
    strategy = LongOnlyStrategy(
        strategy_id=provenance["strategy_id"],  # type: ignore[arg-type]
        revision=provenance["revision"],  # type: ignore[arg-type]
        description=provenance["description"],  # type: ignore[arg-type]
        metadata=tuple(metadata_value.items()),
        entry_condition=_condition_from_dict(
            body["entry_condition"],
            limits=checked_limits,
            feature_limits=feature_limits,
            path="strategy.entry_condition",
        ),  # type: ignore[arg-type]
        exit_condition=(
            None
            if exit_value is None
            else _condition_from_dict(
                exit_value,
                limits=checked_limits,
                feature_limits=feature_limits,
                path="strategy.exit_condition",
            )
        ),
        risk_exits=RiskExitRules(
            stop_loss_fraction=risk["stop_loss_fraction"],  # type: ignore[arg-type]
            take_profit_fraction=risk["take_profit_fraction"],  # type: ignore[arg-type]
            maximum_holding_bars=risk["maximum_holding_bars"],  # type: ignore[arg-type]
            intrabar_conflict_policy=risk["intrabar_conflict_policy"],  # type: ignore[arg-type]
        ),
    )
    return validate_strategy(strategy, limits=checked_limits, feature_limits=feature_limits)


def strategy_to_json(
    strategy: LongOnlyStrategy,
    *,
    limits: StrategyLimits = DEFAULT_STRATEGY_LIMITS,
    feature_limits: EvaluationLimits = DEFAULT_EVALUATION_LIMITS,
) -> str:
    payload = strategy_to_dict(strategy, limits=limits, feature_limits=feature_limits)
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    if len(encoded.encode("utf-8")) > limits.max_json_bytes:
        raise StrategyValidationError("Serialized strategy exceeds max_json_bytes")
    return encoded


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise StrategyValidationError(f"Duplicate JSON object key: {key!r}")
        result[key] = value
    return result


def _reject_non_standard_number(value: str) -> None:
    raise StrategyValidationError(f"Non-standard JSON numeric constant: {value}")


def strategy_from_json(
    value: str,
    *,
    limits: StrategyLimits = DEFAULT_STRATEGY_LIMITS,
    feature_limits: EvaluationLimits = DEFAULT_EVALUATION_LIMITS,
) -> LongOnlyStrategy:
    checked_limits = _validate_limits(limits)
    if not isinstance(value, str):
        raise StrategyValidationError("Serialized strategy must be a string")
    if len(value.encode("utf-8")) > checked_limits.max_json_bytes:
        raise StrategyValidationError("Serialized strategy exceeds max_json_bytes")
    try:
        parsed = json.loads(
            value,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_non_standard_number,
        )
    except StrategyValidationError:
        raise
    except (json.JSONDecodeError, RecursionError) as error:
        raise StrategyValidationError(f"Malformed strategy JSON: {error}") from error
    return strategy_from_dict(parsed, limits=checked_limits, feature_limits=feature_limits)


def _behavior_dict(strategy: LongOnlyStrategy) -> dict[str, object]:
    """Return only fields that define configured strategy behavior."""

    return {
        "schema_version": STRATEGY_SCHEMA_VERSION,
        "strategy_type": STRATEGY_TYPE,
        "entry_condition": _condition_to_dict(strategy.entry_condition),
        "exit_condition": (
            None
            if strategy.exit_condition is None
            else _condition_to_dict(strategy.exit_condition)
        ),
        "risk_exits": _risk_to_dict(strategy.risk_exits),
    }


def strategy_fingerprint(
    strategy: LongOnlyStrategy,
    *,
    limits: StrategyLimits = DEFAULT_STRATEGY_LIMITS,
    feature_limits: EvaluationLimits = DEFAULT_EVALUATION_LIMITS,
) -> str:
    """Hash canonical behavior, excluding IDs, revisions, and descriptive metadata.

    Equality identifies canonical tree structure and configured assumptions.  It
    does not prove mathematical or realized-behavior equivalence and is not a
    complete experiment fingerprint.
    """

    normalized = validate_strategy(strategy, limits=limits, feature_limits=feature_limits)
    encoded = json.dumps(
        _behavior_dict(normalized), sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    if len(encoded.encode("utf-8")) > limits.max_json_bytes:
        raise StrategyValidationError("Behavioral representation exceeds max_json_bytes")
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def condition_contains_position(condition: Condition) -> bool:
    """Return whether any node requires future backtester position state."""

    limits = DEFAULT_STRATEGY_LIMITS
    return _preflight_conditions((condition,), limits).contains_position

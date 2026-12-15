"""Safe, serializable composition of deterministic mathematical features.

Feature expressions are immutable trees containing OHLCV column references,
finite constants, and calls to an explicit catalog of deterministic operations.
They are data, not Python source: evaluation never imports a name supplied by
an expression and never executes arbitrary code.

Every valid expression evaluates to an independent ``float64`` pandas Series
on the exact ``DailyMarketData`` index. Existing primitives and indicators
remain the authoritative implementations of their mathematical definitions.
"""

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
import hashlib
import json
import math
from numbers import Integral, Real
from types import MappingProxyType
from typing import Final, TypeAlias

import numpy as np
import pandas as pd

from .data import validate_daily_ohlcv
from .indicators import (
    log_returns,
    relative_volume,
    rolling_volatility,
    simple_returns,
    wilders_rsi,
)
from .models import DailyMarketData
from .primitives import (
    _finite_result,
    _validate_series,
    ema,
    lag,
    rolling_max,
    rolling_mean,
    rolling_min,
    rolling_std,
    rolling_zscore,
    safe_divide,
)


EXPRESSION_SCHEMA_VERSION: Final[int] = 1


class FeatureExpressionValidationError(ValueError):
    """Raised when an expression or serialized representation is malformed."""


class FeatureEvaluationLimitError(RuntimeError):
    """Raised before evaluation when configured computational limits are exceeded."""


class FeatureEvaluationError(ValueError):
    """Raised when valid data violates an operation's mathematical input domain."""


class InputColumn(StrEnum):
    """Canonical market-data columns available to feature expressions."""

    OPEN = "open"
    HIGH = "high"
    LOW = "low"
    CLOSE = "close"
    VOLUME = "volume"


JsonScalar: TypeAlias = str | int | float | bool | None


@dataclass(frozen=True, slots=True)
class ColumnRef:
    """Reference one canonical OHLCV input column."""

    column: InputColumn


@dataclass(frozen=True, slots=True)
class Constant:
    """A finite scalar broadcast across the market-data index during evaluation."""

    value: float


@dataclass(frozen=True, slots=True)
class Call:
    """Invoke one versioned operation from the approved operation catalog."""

    operation: str
    arguments: tuple["FeatureExpression", ...]
    parameters: tuple[tuple[str, JsonScalar], ...] = ()
    operation_version: int = 1


FeatureExpression: TypeAlias = ColumnRef | Constant | Call


@dataclass(frozen=True, slots=True)
class EvaluationLimits:
    """Deterministic structural, input, and approximate allocation limits."""

    max_nodes: int = 64
    max_depth: int = 12
    max_json_bytes: int = 65_536
    max_input_rows: int = 1_000_000
    max_series_elements: int = 25_000_000
    max_lookback: int = 100_000
    max_parameter_magnitude: float = 1_000_000_000.0


DEFAULT_EVALUATION_LIMITS: Final[EvaluationLimits] = EvaluationLimits()


class ParameterKind(StrEnum):
    POSITIVE_INTEGER = "positive_integer"
    NON_NEGATIVE_INTEGER = "non_negative_integer"
    OPTIONAL_POSITIVE_INTEGER = "optional_positive_integer"
    POSITIVE_REAL = "positive_real"


class ParameterResource(StrEnum):
    LOOKBACK = "lookback"
    MAGNITUDE = "magnitude"


class InputDomain(StrEnum):
    REAL = "real"
    POSITIVE = "positive"
    NON_NEGATIVE = "non_negative"


@dataclass(frozen=True, slots=True)
class ParameterSpec:
    """Machine-readable schema for one catalog operation parameter."""

    name: str
    kind: ParameterKind
    description: str
    required: bool = False
    default: JsonScalar = None
    resource: ParameterResource | None = None


ConstraintValidator: TypeAlias = Callable[[dict[str, JsonScalar]], None]
OperationEvaluator: TypeAlias = Callable[..., pd.Series]


@dataclass(frozen=True, slots=True)
class OperationSpec:
    """Validated catalog metadata and deterministic implementation binding."""

    name: str
    version: int
    definition: str
    argument_names: tuple[str, ...]
    input_domains: tuple[InputDomain, ...]
    parameters: tuple[ParameterSpec, ...]
    constraints: tuple[str, ...]
    causal: bool
    estimated_series_allocations: int
    evaluator: OperationEvaluator
    constraint_validator: ConstraintValidator | None = None


@dataclass(frozen=True, slots=True)
class _ExpressionSummary:
    node_count: int
    depth: int
    estimated_series_allocations: int


def _validate_limit_integer(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"EvaluationLimits.{name} must be an integer")
    normalized = int(value)
    if normalized <= 0:
        raise ValueError(f"EvaluationLimits.{name} must be greater than zero")
    return normalized


def _validate_limits(limits: EvaluationLimits) -> EvaluationLimits:
    if not isinstance(limits, EvaluationLimits):
        raise TypeError("limits must be an EvaluationLimits instance")
    for name in (
        "max_nodes",
        "max_depth",
        "max_json_bytes",
        "max_input_rows",
        "max_series_elements",
        "max_lookback",
    ):
        _validate_limit_integer(getattr(limits, name), name)
    magnitude = limits.max_parameter_magnitude
    if isinstance(magnitude, bool) or not isinstance(magnitude, Real):
        raise TypeError("EvaluationLimits.max_parameter_magnitude must be a real number")
    if not math.isfinite(float(magnitude)) or float(magnitude) <= 0.0:
        raise ValueError(
            "EvaluationLimits.max_parameter_magnitude must be finite and greater than zero"
        )
    return limits


def _add(left: pd.Series, right: pd.Series) -> pd.Series:
    with np.errstate(over="ignore", invalid="ignore"):
        return _finite_result(left + right)


def _subtract(left: pd.Series, right: pd.Series) -> pd.Series:
    with np.errstate(over="ignore", invalid="ignore"):
        return _finite_result(left - right)


def _multiply(left: pd.Series, right: pd.Series) -> pd.Series:
    with np.errstate(over="ignore", invalid="ignore"):
        return _finite_result(left * right)


def _window_constraints(size_name: str, *, include_ddof: bool = False) -> ConstraintValidator:
    def validate(parameters: dict[str, JsonScalar]) -> None:
        size = parameters[size_name]
        if not isinstance(size, int):
            raise FeatureExpressionValidationError(f"{size_name} must be an integer")
        min_periods = parameters.get("min_periods")
        effective_min_periods = size if min_periods is None else min_periods
        if not isinstance(effective_min_periods, int):
            raise FeatureExpressionValidationError("min_periods must be an integer or null")
        if effective_min_periods > size:
            raise FeatureExpressionValidationError(
                f"min_periods must not exceed {size_name}"
            )
        if include_ddof:
            ddof = parameters["ddof"]
            if not isinstance(ddof, int):
                raise FeatureExpressionValidationError("ddof must be an integer")
            if ddof >= effective_min_periods:
                raise FeatureExpressionValidationError("ddof must be less than min_periods")

    return validate


def _parameter(
    name: str,
    kind: ParameterKind,
    description: str,
    *,
    required: bool = False,
    default: JsonScalar = None,
    resource: ParameterResource | None = None,
) -> ParameterSpec:
    return ParameterSpec(
        name=name,
        kind=kind,
        description=description,
        required=required,
        default=default,
        resource=resource,
    )


_PERIODS = _parameter(
    "periods",
    ParameterKind.POSITIVE_INTEGER,
    "Number of prior observations.",
    default=1,
    resource=ParameterResource.LOOKBACK,
)
_WINDOW = _parameter(
    "window",
    ParameterKind.POSITIVE_INTEGER,
    "Trailing observation count.",
    required=True,
    resource=ParameterResource.LOOKBACK,
)
_MIN_PERIODS = _parameter(
    "min_periods",
    ParameterKind.OPTIONAL_POSITIVE_INTEGER,
    "Minimum non-missing observations; null means the full window.",
    default=None,
    resource=ParameterResource.LOOKBACK,
)
_DDOF = _parameter(
    "ddof",
    ParameterKind.NON_NEGATIVE_INTEGER,
    "Delta degrees of freedom for standard deviation.",
    default=1,
)
_SPAN = _parameter(
    "span",
    ParameterKind.POSITIVE_INTEGER,
    "EMA span used to derive alpha = 2 / (span + 1).",
    required=True,
    resource=ParameterResource.LOOKBACK,
)
_ANNUALIZATION = _parameter(
    "annualization",
    ParameterKind.POSITIVE_REAL,
    "Frequency-appropriate variance annualization factor.",
    default=252.0,
    resource=ParameterResource.MAGNITUDE,
)
_RELATIVE_VOLUME_WINDOW = _parameter(
    "window",
    ParameterKind.POSITIVE_INTEGER,
    "Prior-volume observation count.",
    default=20,
    resource=ParameterResource.LOOKBACK,
)
_RSI_WINDOW = _parameter(
    "window",
    ParameterKind.POSITIVE_INTEGER,
    "Number of price changes in the Wilder seed and smoothing period.",
    default=14,
    resource=ParameterResource.LOOKBACK,
)


def _operation_catalog() -> dict[tuple[str, int], OperationSpec]:
    specs = (
        OperationSpec(
            "add", 1, "x + y", ("left", "right"),
            (InputDomain.REAL, InputDomain.REAL), (), (), True, 2, _add,
        ),
        OperationSpec(
            "subtract", 1, "x - y", ("left", "right"),
            (InputDomain.REAL, InputDomain.REAL), (), (), True, 2, _subtract,
        ),
        OperationSpec(
            "multiply", 1, "x * y", ("left", "right"),
            (InputDomain.REAL, InputDomain.REAL), (), (), True, 2, _multiply,
        ),
        OperationSpec(
            "safe_divide", 1, "x / y; zero, missing, and overflowed results are NaN",
            ("numerator", "denominator"), (InputDomain.REAL, InputDomain.REAL),
            (), (), True, 5, safe_divide,
        ),
        OperationSpec(
            "lag", 1, "x at periods prior observations", ("values",),
            (InputDomain.REAL,), (_PERIODS,), ("periods > 0",), True, 4, lag,
        ),
        OperationSpec(
            "rolling_mean", 1, "Arithmetic mean over a trailing observation window",
            ("values",), (InputDomain.REAL,), (_WINDOW, _MIN_PERIODS),
            ("0 < min_periods <= window when supplied",), True, 4, rolling_mean,
            _window_constraints("window"),
        ),
        OperationSpec(
            "rolling_std", 1, "Standard deviation over a trailing observation window",
            ("values",), (InputDomain.REAL,), (_WINDOW, _MIN_PERIODS, _DDOF),
            ("0 < min_periods <= window", "0 <= ddof < effective min_periods"),
            True, 4, rolling_std, _window_constraints("window", include_ddof=True),
        ),
        OperationSpec(
            "rolling_min", 1, "Minimum over a trailing observation window",
            ("values",), (InputDomain.REAL,), (_WINDOW, _MIN_PERIODS),
            ("0 < min_periods <= window when supplied",), True, 4, rolling_min,
            _window_constraints("window"),
        ),
        OperationSpec(
            "rolling_max", 1, "Maximum over a trailing observation window",
            ("values",), (InputDomain.REAL,), (_WINDOW, _MIN_PERIODS),
            ("0 < min_periods <= window when supplied",), True, 4, rolling_max,
            _window_constraints("window"),
        ),
        OperationSpec(
            "rolling_zscore", 1, "(x - trailing mean) / trailing standard deviation",
            ("values",), (InputDomain.REAL,), (_WINDOW, _MIN_PERIODS, _DDOF),
            ("0 < min_periods <= window", "0 <= ddof < effective min_periods"),
            True, 12, rolling_zscore, _window_constraints("window", include_ddof=True),
        ),
        OperationSpec(
            "ema", 1, "Recursive EMA with alpha = 2 / (span + 1)", ("values",),
            (InputDomain.REAL,), (_SPAN, _MIN_PERIODS),
            ("0 < min_periods <= span when supplied",), True, 4, ema,
            _window_constraints("span"),
        ),
        OperationSpec(
            "simple_returns", 1, "P_t / P_(t-periods) - 1", ("prices",),
            (InputDomain.POSITIVE,), (_PERIODS,), ("prices > 0",),
            True, 12, simple_returns,
        ),
        OperationSpec(
            "log_returns", 1, "log(P_t) - log(P_(t-periods))", ("prices",),
            (InputDomain.POSITIVE,), (_PERIODS,), ("prices > 0",),
            True, 8, log_returns,
        ),
        OperationSpec(
            "rolling_volatility", 1,
            "Trailing return standard deviation multiplied by sqrt(annualization)",
            ("returns",), (InputDomain.REAL,),
            (_WINDOW, _ANNUALIZATION, _MIN_PERIODS, _DDOF),
            ("annualization > 0", "0 < min_periods <= window", "ddof < min_periods"),
            True, 8, rolling_volatility,
            _window_constraints("window", include_ddof=True),
        ),
        OperationSpec(
            "relative_volume", 1, "V_t divided by the mean of prior volume observations",
            ("volume",), (InputDomain.NON_NEGATIVE,),
            (_RELATIVE_VOLUME_WINDOW, _MIN_PERIODS),
            ("volume >= 0", "0 < min_periods <= window when supplied"),
            True, 12, relative_volume, _window_constraints("window"),
        ),
        OperationSpec(
            "wilders_rsi", 1, "Wilder RSI with an SMA seed and recursive smoothing",
            ("prices",), (InputDomain.POSITIVE,), (_RSI_WINDOW,),
            ("prices > 0",), True, 6, wilders_rsi,
        ),
    )
    return {(spec.name, spec.version): spec for spec in specs}


_OPERATION_CATALOG: Final = MappingProxyType(_operation_catalog())


def _operation_spec(operation: object, version: object) -> OperationSpec:
    if not isinstance(operation, str) or not operation:
        raise FeatureExpressionValidationError("Call.operation must be a non-empty string")
    if isinstance(version, bool) or not isinstance(version, Integral):
        raise FeatureExpressionValidationError("Call.operation_version must be an integer")
    normalized_version = int(version)
    spec = _OPERATION_CATALOG.get((operation, normalized_version))
    if spec is None:
        raise FeatureExpressionValidationError(
            f"Unsupported operation and version: {operation!r} version {normalized_version}"
        )
    if not spec.causal:
        raise FeatureExpressionValidationError(
            f"Operation {operation!r} version {normalized_version} is not causal"
        )
    return spec


def _normalize_parameter(
    value: object,
    specification: ParameterSpec,
    limits: EvaluationLimits,
) -> JsonScalar:
    kind = specification.kind
    if kind is ParameterKind.OPTIONAL_POSITIVE_INTEGER and value is None:
        return None

    if kind in (
        ParameterKind.POSITIVE_INTEGER,
        ParameterKind.NON_NEGATIVE_INTEGER,
        ParameterKind.OPTIONAL_POSITIVE_INTEGER,
    ):
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise FeatureExpressionValidationError(
                f"Parameter {specification.name!r} must be an integer"
            )
        normalized_integer = int(value)
        if kind is ParameterKind.NON_NEGATIVE_INTEGER:
            if normalized_integer < 0:
                raise FeatureExpressionValidationError(
                    f"Parameter {specification.name!r} must be non-negative"
                )
        elif normalized_integer <= 0:
            raise FeatureExpressionValidationError(
                f"Parameter {specification.name!r} must be greater than zero"
            )
        if (
            specification.resource is ParameterResource.LOOKBACK
            and normalized_integer > limits.max_lookback
        ):
            raise FeatureExpressionValidationError(
                f"Parameter {specification.name!r} exceeds max_lookback "
                f"({normalized_integer} > {limits.max_lookback})"
            )
        return normalized_integer

    if kind is ParameterKind.POSITIVE_REAL:
        if isinstance(value, bool) or not isinstance(value, Real):
            raise FeatureExpressionValidationError(
                f"Parameter {specification.name!r} must be a real number"
            )
        normalized_real = float(value)
        if not math.isfinite(normalized_real) or normalized_real <= 0.0:
            raise FeatureExpressionValidationError(
                f"Parameter {specification.name!r} must be finite and greater than zero"
            )
        if (
            specification.resource is ParameterResource.MAGNITUDE
            and normalized_real > limits.max_parameter_magnitude
        ):
            raise FeatureExpressionValidationError(
                f"Parameter {specification.name!r} exceeds max_parameter_magnitude "
                f"({normalized_real} > {limits.max_parameter_magnitude})"
            )
        return normalized_real

    raise FeatureExpressionValidationError(
        f"Unsupported parameter kind for {specification.name!r}: {kind!r}"
    )


def _normalize_call_parameters(
    call_node: Call,
    spec: OperationSpec,
    limits: EvaluationLimits,
) -> tuple[tuple[str, JsonScalar], ...]:
    if type(call_node.parameters) is not tuple:
        raise FeatureExpressionValidationError("Call.parameters must be a tuple")
    if len(call_node.parameters) > len(spec.parameters):
        raise FeatureExpressionValidationError(
            f"Operation {spec.name!r} received too many parameters"
        )

    provided: dict[str, object] = {}
    for parameter in call_node.parameters:
        if type(parameter) is not tuple or len(parameter) != 2:
            raise FeatureExpressionValidationError(
                "Each Call parameter must be a two-item tuple"
            )
        name, value = parameter
        if not isinstance(name, str) or not name:
            raise FeatureExpressionValidationError("Parameter names must be non-empty strings")
        if name in provided:
            raise FeatureExpressionValidationError(f"Duplicate parameter: {name!r}")
        if not (
            value is None
            or isinstance(value, (str, int, float, bool))
        ):
            raise FeatureExpressionValidationError(
                f"Parameter {name!r} must be a JSON scalar"
            )
        provided[name] = value

    expected = {parameter.name: parameter for parameter in spec.parameters}
    unknown = sorted(set(provided) - set(expected))
    if unknown:
        raise FeatureExpressionValidationError(
            f"Unknown parameters for {spec.name!r}: {unknown}"
        )

    normalized: dict[str, JsonScalar] = {}
    for parameter in spec.parameters:
        if parameter.name in provided:
            raw_value = provided[parameter.name]
        elif parameter.required:
            raise FeatureExpressionValidationError(
                f"Missing required parameter for {spec.name!r}: {parameter.name!r}"
            )
        else:
            raw_value = parameter.default
        normalized[parameter.name] = _normalize_parameter(raw_value, parameter, limits)

    if spec.constraint_validator is not None:
        spec.constraint_validator(normalized)
    return tuple(sorted(normalized.items()))


def _normalize_column_value(value: object) -> InputColumn:
    if isinstance(value, InputColumn):
        return value
    if isinstance(value, str):
        try:
            return InputColumn(value)
        except ValueError as error:
            raise FeatureExpressionValidationError(
                f"Unsupported input column: {value!r}"
            ) from error
    raise FeatureExpressionValidationError("ColumnRef.column must be an InputColumn or string")


def _normalize_constant_value(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise FeatureExpressionValidationError("Constant.value must be a real number")
    try:
        normalized = float(value)
    except (OverflowError, ValueError) as error:
        raise FeatureExpressionValidationError("Constant.value must be finite") from error
    if not math.isfinite(normalized):
        raise FeatureExpressionValidationError("Constant.value must be finite")
    if normalized == 0.0:
        return 0.0
    return normalized


def _preflight_expression(
    expression: object,
    limits: EvaluationLimits,
) -> _ExpressionSummary:
    """Bound and shallow-validate a direct tree without recursive calls or hashing."""

    stack: list[tuple[object, int, bool]] = [(expression, 1, False)]
    active_ids: set[int] = set()
    node_count = 0
    maximum_depth = 0
    allocations = 0

    while stack:
        node, depth, exiting = stack.pop()
        node_id = id(node)
        if exiting:
            active_ids.remove(node_id)
            continue

        node_count += 1
        if node_count > limits.max_nodes:
            raise FeatureExpressionValidationError(
                f"Expression exceeds max_nodes ({node_count} > {limits.max_nodes})"
            )
        if depth > limits.max_depth:
            raise FeatureExpressionValidationError(
                f"Expression exceeds max_depth ({depth} > {limits.max_depth})"
            )
        maximum_depth = max(maximum_depth, depth)
        if node_id in active_ids:
            raise FeatureExpressionValidationError("Expression contains a reference cycle")
        active_ids.add(node_id)
        stack.append((node, depth, True))

        if type(node) is ColumnRef:
            _normalize_column_value(node.column)
            allocations += 1
            continue
        if type(node) is Constant:
            _normalize_constant_value(node.value)
            allocations += 1
            continue
        if type(node) is not Call:
            raise FeatureExpressionValidationError(
                "Expression nodes must be ColumnRef, Constant, or Call instances"
            )

        spec = _operation_spec(node.operation, node.operation_version)
        if type(node.arguments) is not tuple:
            raise FeatureExpressionValidationError("Call.arguments must be a tuple")
        if len(node.arguments) != len(spec.argument_names):
            raise FeatureExpressionValidationError(
                f"Operation {spec.name!r} expects {len(spec.argument_names)} arguments, "
                f"received {len(node.arguments)}"
            )
        _normalize_call_parameters(node, spec, limits)
        allocations += spec.estimated_series_allocations
        for argument in reversed(node.arguments):
            stack.append((argument, depth + 1, False))

    return _ExpressionSummary(node_count, maximum_depth, allocations)


def _normalize_expression_node(
    expression: FeatureExpression,
    limits: EvaluationLimits,
) -> FeatureExpression:
    if type(expression) is ColumnRef:
        return ColumnRef(_normalize_column_value(expression.column))
    if type(expression) is Constant:
        return Constant(_normalize_constant_value(expression.value))

    spec = _operation_spec(expression.operation, expression.operation_version)
    return Call(
        operation=spec.name,
        operation_version=spec.version,
        arguments=tuple(
            _normalize_expression_node(argument, limits)
            for argument in expression.arguments
        ),
        parameters=_normalize_call_parameters(expression, spec, limits),
    )


def _validate_and_normalize(
    expression: object,
    limits: EvaluationLimits,
) -> tuple[FeatureExpression, _ExpressionSummary]:
    validated_limits = _validate_limits(limits)
    summary = _preflight_expression(expression, validated_limits)
    normalized = _normalize_expression_node(expression, validated_limits)
    return normalized, summary


def validate_expression(
    expression: FeatureExpression,
    *,
    limits: EvaluationLimits = DEFAULT_EVALUATION_LIMITS,
) -> FeatureExpression:
    """Validate a direct tree and return its immutable canonical form.

    Defaults are expanded and parameters are sorted, so omitted defaults and
    equivalent explicitly supplied defaults normalize to equal expressions.
    """

    normalized, _ = _validate_and_normalize(expression, limits)
    return normalized


def column(name: str | InputColumn) -> ColumnRef:
    """Construct and validate an OHLCV column reference."""

    return ColumnRef(_normalize_column_value(name))


def constant(value: Real) -> Constant:
    """Construct and validate a finite numeric constant."""

    return Constant(_normalize_constant_value(value))


def call(
    operation: str,
    *arguments: FeatureExpression,
    operation_version: int = 1,
    **parameters: JsonScalar,
) -> Call:
    """Construct, validate, and canonicalize an approved operation call."""

    raw = Call(
        operation=operation,
        operation_version=operation_version,
        arguments=tuple(arguments),
        parameters=tuple(parameters.items()),
    )
    normalized = validate_expression(raw)
    if type(normalized) is not Call:  # pragma: no cover - construction guarantees this
        raise AssertionError("Call normalization returned an unexpected node type")
    return normalized


def _node_to_dict(expression: FeatureExpression) -> dict[str, object]:
    if type(expression) is ColumnRef:
        return {"kind": "column", "column": expression.column.value}
    if type(expression) is Constant:
        return {"kind": "constant", "value": expression.value}
    return {
        "kind": "call",
        "operation": expression.operation,
        "operation_version": expression.operation_version,
        "arguments": [_node_to_dict(argument) for argument in expression.arguments],
        "parameters": dict(expression.parameters),
    }


def expression_to_dict(
    expression: FeatureExpression,
    *,
    limits: EvaluationLimits = DEFAULT_EVALUATION_LIMITS,
) -> dict[str, object]:
    """Return a versioned, canonical dictionary after validating the full tree."""

    normalized, _ = _validate_and_normalize(expression, limits)
    return {
        "schema_version": EXPRESSION_SCHEMA_VERSION,
        "expression": _node_to_dict(normalized),
    }


def _preflight_serialized_value(value: object, limits: EvaluationLimits) -> None:
    """Bound an untrusted dict/list structure before recursive interpretation."""

    maximum_container_depth = 2 * limits.max_depth + 6
    maximum_items = limits.max_nodes * 20 + 64
    stack: list[tuple[object, int, bool]] = [(value, 1, False)]
    active_ids: set[int] = set()
    item_count = 0

    while stack:
        item, depth, exiting = stack.pop()
        if type(item) not in (dict, list):
            if isinstance(item, str) and len(item.encode("utf-8")) > limits.max_json_bytes:
                raise FeatureExpressionValidationError("Serialized string exceeds max_json_bytes")
            continue

        item_id = id(item)
        if exiting:
            active_ids.remove(item_id)
            continue
        if item_id in active_ids:
            raise FeatureExpressionValidationError("Serialized expression contains a cycle")
        if depth > maximum_container_depth:
            raise FeatureExpressionValidationError("Serialized expression is excessively nested")
        item_count += len(item) + 1
        if item_count > maximum_items:
            raise FeatureExpressionValidationError("Serialized expression contains too many items")
        active_ids.add(item_id)
        stack.append((item, depth, True))
        children = list(item.values()) if type(item) is dict else item
        for child in reversed(children):
            stack.append((child, depth + 1, False))


def _require_fields(
    value: dict[object, object],
    required: set[str],
    path: str,
) -> None:
    if not all(isinstance(key, str) for key in value):
        raise FeatureExpressionValidationError(f"{path} keys must be strings")
    actual = set(value)
    if actual != required:
        missing = sorted(required - actual)
        extra = sorted(actual - required)
        details: list[str] = []
        if missing:
            details.append(f"missing={missing}")
        if extra:
            details.append(f"extra={extra}")
        raise FeatureExpressionValidationError(
            f"{path} has invalid fields: {', '.join(details)}"
        )


def _node_from_dict(
    value: object,
    *,
    depth: int,
    node_counter: list[int],
    limits: EvaluationLimits,
    path: str,
) -> FeatureExpression:
    if depth > limits.max_depth:
        raise FeatureExpressionValidationError(
            f"Expression exceeds max_depth at {path}"
        )
    node_counter[0] += 1
    if node_counter[0] > limits.max_nodes:
        raise FeatureExpressionValidationError("Expression exceeds max_nodes")
    if type(value) is not dict:
        raise FeatureExpressionValidationError(f"{path} must be an object")

    kind = value.get("kind")
    if kind == "column":
        _require_fields(value, {"kind", "column"}, path)
        return ColumnRef(value["column"])  # validated and normalized afterward
    if kind == "constant":
        _require_fields(value, {"kind", "value"}, path)
        return Constant(value["value"])  # validated and normalized afterward
    if kind == "call":
        _require_fields(
            value,
            {"kind", "operation", "operation_version", "arguments", "parameters"},
            path,
        )
        arguments = value["arguments"]
        parameters = value["parameters"]
        if type(arguments) is not list:
            raise FeatureExpressionValidationError(f"{path}.arguments must be an array")
        if type(parameters) is not dict:
            raise FeatureExpressionValidationError(f"{path}.parameters must be an object")
        if not all(isinstance(name, str) for name in parameters):
            raise FeatureExpressionValidationError(
                f"{path}.parameters keys must be strings"
            )
        parsed_arguments = tuple(
            _node_from_dict(
                argument,
                depth=depth + 1,
                node_counter=node_counter,
                limits=limits,
                path=f"{path}.arguments[{index}]",
            )
            for index, argument in enumerate(arguments)
        )
        return Call(
            operation=value["operation"],
            operation_version=value["operation_version"],
            arguments=parsed_arguments,
            parameters=tuple(parameters.items()),
        )
    raise FeatureExpressionValidationError(f"{path}.kind is unsupported: {kind!r}")


def expression_from_dict(
    value: object,
    *,
    limits: EvaluationLimits = DEFAULT_EVALUATION_LIMITS,
) -> FeatureExpression:
    """Parse and validate a strict versioned dictionary representation."""

    validated_limits = _validate_limits(limits)
    _preflight_serialized_value(value, validated_limits)
    if type(value) is not dict:
        raise FeatureExpressionValidationError("Serialized expression must be an object")
    _require_fields(value, {"schema_version", "expression"}, "root")
    schema_version = value["schema_version"]
    if (
        isinstance(schema_version, bool)
        or not isinstance(schema_version, Integral)
        or int(schema_version) != EXPRESSION_SCHEMA_VERSION
    ):
        raise FeatureExpressionValidationError(
            f"Unsupported expression schema version: {schema_version!r}"
        )
    try:
        expression = _node_from_dict(
            value["expression"],
            depth=1,
            node_counter=[0],
            limits=validated_limits,
            path="root.expression",
        )
    except RecursionError as error:
        raise FeatureExpressionValidationError(
            "Serialized expression is excessively nested"
        ) from error
    return validate_expression(expression, limits=validated_limits)


def expression_to_json(
    expression: FeatureExpression,
    *,
    limits: EvaluationLimits = DEFAULT_EVALUATION_LIMITS,
) -> str:
    """Serialize an expression to deterministic, whitespace-free JSON."""

    value = expression_to_dict(expression, limits=limits)
    serialized = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    if len(serialized.encode("utf-8")) > limits.max_json_bytes:
        raise FeatureExpressionValidationError("Serialized expression exceeds max_json_bytes")
    return serialized


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise FeatureExpressionValidationError(f"Duplicate JSON key: {key!r}")
        result[key] = value
    return result


def _reject_non_standard_number(value: str) -> None:
    raise FeatureExpressionValidationError(f"Non-standard JSON number is not allowed: {value}")


def expression_from_json(
    value: str,
    *,
    limits: EvaluationLimits = DEFAULT_EVALUATION_LIMITS,
) -> FeatureExpression:
    """Safely parse bounded JSON and return its canonical validated expression."""

    validated_limits = _validate_limits(limits)
    if not isinstance(value, str):
        raise TypeError("value must be a JSON string")
    if len(value.encode("utf-8")) > validated_limits.max_json_bytes:
        raise FeatureExpressionValidationError("JSON exceeds max_json_bytes")
    try:
        parsed = json.loads(
            value,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_non_standard_number,
        )
    except FeatureExpressionValidationError:
        raise
    except (json.JSONDecodeError, RecursionError, ValueError) as error:
        raise FeatureExpressionValidationError(f"Invalid expression JSON: {error}") from error
    return expression_from_dict(parsed, limits=validated_limits)


def expression_fingerprint(
    expression: FeatureExpression,
    *,
    limits: EvaluationLimits = DEFAULT_EVALUATION_LIMITS,
) -> str:
    """Hash canonical expression structure, not data, code, or algebraic equivalence."""

    canonical_json = expression_to_json(expression, limits=limits)
    return hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()


def _evaluate_node(
    expression: FeatureExpression,
    frame: pd.DataFrame,
    memo: dict[FeatureExpression, pd.Series],
    *,
    path: str,
) -> pd.Series:
    cached = memo.get(expression)
    if cached is not None:
        return cached

    if type(expression) is ColumnRef:
        result = frame[expression.column.value].astype("float64").copy(deep=True)
    elif type(expression) is Constant:
        result = pd.Series(
            expression.value,
            index=frame.index.copy(),
            dtype="float64",
        )
    else:
        spec = _OPERATION_CATALOG[(expression.operation, expression.operation_version)]
        arguments = tuple(
            _evaluate_node(
                argument,
                frame,
                memo,
                path=f"{path}.arguments[{index}]",
            )
            for index, argument in enumerate(expression.arguments)
        )
        try:
            calculated = spec.evaluator(*arguments, **dict(expression.parameters))
        except (ArithmeticError, OverflowError, TypeError, ValueError) as error:
            raise FeatureEvaluationError(
                f"{path}: operation {spec.name!r} could not evaluate its input domain: {error}"
            ) from error
        if not isinstance(calculated, pd.Series):
            raise FeatureEvaluationError(
                f"{path}: operation {spec.name!r} did not return a pandas Series"
            )
        try:
            result = _validate_series(calculated, f"{path} result")
        except (TypeError, ValueError) as error:
            raise FeatureEvaluationError(
                f"{path}: operation {spec.name!r} returned an invalid Series: {error}"
            ) from error
        if not result.index.equals(frame.index):
            raise FeatureEvaluationError(
                f"{path}: operation {spec.name!r} changed timestamp alignment"
            )

    memo[expression] = result
    return result


def evaluate_feature(
    expression: FeatureExpression,
    market_data: DailyMarketData,
    *,
    limits: EvaluationLimits = DEFAULT_EVALUATION_LIMITS,
) -> pd.Series:
    """Validate, bound, and evaluate an expression against daily OHLCV data.

    The contained DataFrame is revalidated on every call because freezing the
    ``DailyMarketData`` dataclass does not make its DataFrame immutable. Invalid
    market data raises the existing ``MarketDataValidationError``. A valid
    expression that violates an operation's mathematical input domain raises
    ``FeatureEvaluationError``. Per-observation undefined results remain NaN.
    """

    validated_limits = _validate_limits(limits)
    normalized, summary = _validate_and_normalize(expression, validated_limits)
    if not isinstance(market_data, DailyMarketData):
        raise TypeError("market_data must be a DailyMarketData instance")

    frame = market_data.frame
    if isinstance(frame, pd.DataFrame):
        input_rows = len(frame)
        if input_rows > validated_limits.max_input_rows:
            raise FeatureEvaluationLimitError(
                f"Input exceeds max_input_rows ({input_rows} > "
                f"{validated_limits.max_input_rows})"
            )
        estimated_elements = input_rows * summary.estimated_series_allocations
        if estimated_elements > validated_limits.max_series_elements:
            raise FeatureEvaluationLimitError(
                "Expression exceeds max_series_elements "
                f"({estimated_elements} > {validated_limits.max_series_elements}); "
                "estimate includes columns, constants, outputs, and operation temporaries"
            )

    # This returns a validated independent copy and detects mutation since the
    # original DailyMarketData instance was constructed.
    validated_market_data = validate_daily_ohlcv(frame, market_data.metadata)
    validated_frame = validated_market_data.frame
    input_rows = len(validated_frame)
    if input_rows > validated_limits.max_input_rows:
        raise FeatureEvaluationLimitError(
            f"Validated input exceeds max_input_rows ({input_rows} > "
            f"{validated_limits.max_input_rows})"
        )
    estimated_elements = input_rows * summary.estimated_series_allocations
    if estimated_elements > validated_limits.max_series_elements:
        raise FeatureEvaluationLimitError(
            "Validated expression exceeds max_series_elements "
            f"({estimated_elements} > {validated_limits.max_series_elements})"
        )

    result = _evaluate_node(normalized, validated_frame, {}, path="root")
    output = result.copy(deep=True)
    output.name = None
    return output

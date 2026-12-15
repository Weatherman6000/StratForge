"""Provider-independent descriptive and exploratory statistical research tools.

Results from this module are observations about the supplied sample. They are
explicitly marked ``EXPLORATORY`` and are not formal hypothesis tests,
confidence statements, causal findings, or evidence of a tradable strategy.

Full-sample quantile grouping is retrospective: its boundaries use information
from the complete supplied feature sample. Group assignments must not be fed
back into causal feature expressions or used directly as historical signals.
"""

from dataclasses import dataclass, field
from enum import StrEnum
import math
from numbers import Integral, Real
from typing import Final

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype
from scipy import stats

from .outcomes import ForwardReturnKind, ForwardReturns, validate_forward_returns
from .primitives import _validate_series


class ExploratoryAnalysisError(ValueError):
    """Raised when exploratory inputs or requested statistics are invalid."""


class StatisticalLimitError(RuntimeError):
    """Raised before work when a configured aggregate computation limit is exceeded."""


class ExploratoryStatus(StrEnum):
    EXPLORATORY = "exploratory"


class CorrelationMethod(StrEnum):
    PEARSON = "pearson"
    SPEARMAN = "spearman"


class DuplicateQuantileBoundaries(StrEnum):
    RAISE = "raise"
    DROP = "drop"


class QuantileBoundarySample(StrEnum):
    ALL_VALID_FEATURES = "all_valid_features"


@dataclass(frozen=True, slots=True)
class StatisticalLimits:
    max_input_rows: int = 1_000_000
    max_lags: int = 128
    max_lag: int = 100_000
    max_pair_evaluations: int = 25_000_000
    max_quantiles: int = 100
    max_quantile_groups: int = 100
    max_result_cells: int = 10_000


DEFAULT_STATISTICAL_LIMITS: Final[StatisticalLimits] = StatisticalLimits()


@dataclass(frozen=True, slots=True)
class SampleCounts:
    total: int
    valid: int
    missing: int


@dataclass(frozen=True, slots=True)
class PairedSampleCounts:
    aligned: int
    valid_pairs: int
    excluded_pairs: int


@dataclass(frozen=True, slots=True)
class QuantileValue:
    probability: float
    value: float | None


@dataclass(frozen=True, slots=True)
class DescriptiveStatistics:
    counts: SampleCounts
    mean: float | None
    median: float | None
    variance: float | None
    standard_deviation: float | None
    skewness: float | None
    excess_kurtosis: float | None
    quantiles: tuple[QuantileValue, ...]
    ddof: int
    status: ExploratoryStatus = field(
        default=ExploratoryStatus.EXPLORATORY,
        init=False,
    )


@dataclass(frozen=True, slots=True)
class CorrelationResult:
    method: CorrelationMethod
    coefficient: float | None
    counts: PairedSampleCounts
    status: ExploratoryStatus = field(
        default=ExploratoryStatus.EXPLORATORY,
        init=False,
    )


@dataclass(frozen=True, slots=True)
class AutocorrelationResult:
    lag: int
    coefficient: float | None
    counts: PairedSampleCounts
    status: ExploratoryStatus = field(
        default=ExploratoryStatus.EXPLORATORY,
        init=False,
    )


@dataclass(frozen=True, slots=True)
class ConditionalProbabilityResult:
    probability: float | None
    total_count: int
    condition_true_count: int
    valid_event_count: int
    event_true_count: int
    status: ExploratoryStatus = field(
        default=ExploratoryStatus.EXPLORATORY,
        init=False,
    )


@dataclass(frozen=True, slots=True)
class ConditionalExpectationResult:
    expectation: float | None
    total_count: int
    condition_true_count: int
    valid_value_count: int
    status: ExploratoryStatus = field(
        default=ExploratoryStatus.EXPLORATORY,
        init=False,
    )


@dataclass(frozen=True, slots=True)
class ConditionalDistributionResult:
    condition_true_count: int
    valid_value_count: int
    statistics: DescriptiveStatistics
    status: ExploratoryStatus = field(
        default=ExploratoryStatus.EXPLORATORY,
        init=False,
    )


@dataclass(frozen=True, slots=True)
class QuantileBin:
    group: int
    lower_bound: float
    upper_bound: float
    lower_inclusive: bool
    upper_inclusive: bool
    observation_count: int


@dataclass(frozen=True, slots=True)
class QuantileGrouping:
    assignments: pd.Series
    bins: tuple[QuantileBin, ...]
    requested_groups: int
    actual_groups: int
    valid_feature_count: int
    boundaries_from: QuantileBoundarySample
    retrospective: bool
    status: ExploratoryStatus = field(
        default=ExploratoryStatus.EXPLORATORY,
        init=False,
    )


@dataclass(frozen=True, slots=True)
class QuantileOutcomeGroup:
    bin: QuantileBin
    feature_count: int
    valid_outcome_count: int
    positive_outcome_probability: float | None
    outcome_statistics: DescriptiveStatistics


@dataclass(frozen=True, slots=True)
class QuantileOutcomeAnalysis:
    groups: tuple[QuantileOutcomeGroup, ...]
    unconditional_outcome_statistics: DescriptiveStatistics
    feature_valid_count: int
    valid_feature_outcome_pairs: int
    requested_groups: int
    actual_groups: int
    boundaries_from: QuantileBoundarySample
    retrospective: bool
    outcome_kind: ForwardReturnKind
    horizon: int
    overlapping: bool
    status: ExploratoryStatus = field(
        default=ExploratoryStatus.EXPLORATORY,
        init=False,
    )


def _positive_limit(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"StatisticalLimits.{name} must be an integer")
    normalized = int(value)
    if normalized <= 0:
        raise ValueError(f"StatisticalLimits.{name} must be greater than zero")
    return normalized


def _validate_limits(limits: StatisticalLimits) -> StatisticalLimits:
    if not isinstance(limits, StatisticalLimits):
        raise TypeError("limits must be a StatisticalLimits instance")
    for name in (
        "max_input_rows",
        "max_lags",
        "max_lag",
        "max_pair_evaluations",
        "max_quantiles",
        "max_quantile_groups",
        "max_result_cells",
    ):
        _positive_limit(getattr(limits, name), name)
    return limits


def _check_row_limit(values: object, name: str, limits: StatisticalLimits) -> None:
    if isinstance(values, pd.Series) and len(values) > limits.max_input_rows:
        raise StatisticalLimitError(
            f"{name} exceeds max_input_rows ({len(values)} > {limits.max_input_rows})"
        )


def _numeric_series(
    values: pd.Series,
    name: str,
    limits: StatisticalLimits,
) -> pd.Series:
    _check_row_limit(values, name, limits)
    try:
        normalized = _validate_series(values, name)
    except (TypeError, ValueError) as error:
        raise ExploratoryAnalysisError(str(error)) from error
    if len(normalized) > limits.max_input_rows:
        raise StatisticalLimitError(
            f"validated {name} exceeds max_input_rows "
            f"({len(normalized)} > {limits.max_input_rows})"
        )
    return normalized


def _validate_datetime_index(index: pd.Index, name: str) -> None:
    if not isinstance(index, pd.DatetimeIndex):
        raise ExploratoryAnalysisError(f"{name} index must be a pandas DatetimeIndex")
    if index.hasnans:
        raise ExploratoryAnalysisError(f"{name} index must not contain NaT")
    if not index.is_unique:
        raise ExploratoryAnalysisError(f"{name} index must contain unique timestamps")
    if not index.is_monotonic_increasing:
        raise ExploratoryAnalysisError(f"{name} index must be strictly increasing")


def _boolean_series(
    values: pd.Series,
    name: str,
    limits: StatisticalLimits,
) -> pd.Series:
    _check_row_limit(values, name, limits)
    if not isinstance(values, pd.Series):
        raise ExploratoryAnalysisError(f"{name} must be a pandas Series")
    _validate_datetime_index(values.index, name)
    if not is_bool_dtype(values.dtype):
        raise ExploratoryAnalysisError(f"{name} must contain boolean values")
    return values.astype("boolean").copy(deep=True)


def _same_index(left: pd.Series, right: pd.Series, names: str) -> None:
    if not left.index.equals(right.index):
        raise ExploratoryAnalysisError(f"{names} indexes must match exactly")


def _normalize_ddof(ddof: object) -> int:
    if isinstance(ddof, bool) or not isinstance(ddof, Integral):
        raise ExploratoryAnalysisError("ddof must be an integer")
    normalized = int(ddof)
    if normalized < 0:
        raise ExploratoryAnalysisError("ddof must be non-negative")
    return normalized


def _normalize_quantiles(
    quantiles: tuple[float, ...],
    limits: StatisticalLimits,
) -> tuple[float, ...]:
    if type(quantiles) is not tuple:
        raise ExploratoryAnalysisError("quantiles must be a tuple")
    if not quantiles:
        raise ExploratoryAnalysisError("quantiles must not be empty")
    if len(quantiles) > limits.max_quantiles:
        raise StatisticalLimitError(
            f"quantiles exceed max_quantiles ({len(quantiles)} > {limits.max_quantiles})"
        )
    normalized: list[float] = []
    for probability in quantiles:
        if isinstance(probability, bool) or not isinstance(probability, Real):
            raise ExploratoryAnalysisError("quantiles must contain real numbers")
        value = float(probability)
        if not math.isfinite(value) or value < 0.0 or value > 1.0:
            raise ExploratoryAnalysisError("quantiles must be finite values in [0, 1]")
        normalized.append(value)
    if any(right <= left for left, right in zip(normalized, normalized[1:])):
        raise ExploratoryAnalysisError("quantiles must be strictly increasing")
    return tuple(normalized)


def _optional_finite(value: object) -> float | None:
    try:
        normalized = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return normalized if math.isfinite(normalized) else None


def _describe_normalized(
    values: pd.Series,
    quantiles: tuple[float, ...],
    ddof: int,
) -> DescriptiveStatistics:
    valid_values = values.dropna().to_numpy(dtype="float64", copy=True)
    count = len(valid_values)
    counts = SampleCounts(
        total=len(values),
        valid=count,
        missing=len(values) - count,
    )

    if count == 0:
        return DescriptiveStatistics(
            counts=counts,
            mean=None,
            median=None,
            variance=None,
            standard_deviation=None,
            skewness=None,
            excess_kurtosis=None,
            quantiles=tuple(QuantileValue(probability, None) for probability in quantiles),
            ddof=ddof,
        )

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        mean = _optional_finite(np.mean(valid_values))
        median = _optional_finite(np.median(valid_values))
        quantile_values = np.quantile(valid_values, quantiles, method="linear")
        if count > ddof:
            variance = _optional_finite(np.var(valid_values, ddof=ddof))
            standard_deviation = (
                _optional_finite(math.sqrt(variance)) if variance is not None else None
            )
        else:
            variance = None
            standard_deviation = None

    has_variation = count > 1 and not np.all(valid_values == valid_values[0])
    skewness = None
    if count >= 3 and has_variation:
        skewness = _optional_finite(stats.skew(valid_values, bias=False))
    excess_kurtosis = None
    if count >= 4 and has_variation:
        excess_kurtosis = _optional_finite(
            stats.kurtosis(valid_values, fisher=True, bias=False)
        )

    return DescriptiveStatistics(
        counts=counts,
        mean=mean,
        median=median,
        variance=variance,
        standard_deviation=standard_deviation,
        skewness=skewness,
        excess_kurtosis=excess_kurtosis,
        quantiles=tuple(
            QuantileValue(probability, _optional_finite(value))
            for probability, value in zip(quantiles, quantile_values, strict=True)
        ),
        ddof=ddof,
    )


def descriptive_statistics(
    values: pd.Series,
    *,
    quantiles: tuple[float, ...] = (0.05, 0.25, 0.5, 0.75, 0.95),
    ddof: int = 1,
    limits: StatisticalLimits = DEFAULT_STATISTICAL_LIMITS,
) -> DescriptiveStatistics:
    """Summarize one numeric sample without making inferential claims."""

    validated_limits = _validate_limits(limits)
    normalized_quantiles = _normalize_quantiles(quantiles, validated_limits)
    if len(normalized_quantiles) + 7 > validated_limits.max_result_cells:
        raise StatisticalLimitError("descriptive result exceeds max_result_cells")
    normalized_ddof = _normalize_ddof(ddof)
    normalized = _numeric_series(values, "values", validated_limits)
    return _describe_normalized(normalized, normalized_quantiles, normalized_ddof)


def _normalize_method(method: CorrelationMethod | str) -> CorrelationMethod:
    if isinstance(method, CorrelationMethod):
        return method
    if isinstance(method, str):
        try:
            return CorrelationMethod(method)
        except ValueError as error:
            raise ExploratoryAnalysisError(f"Unsupported correlation method: {method!r}") from error
    raise ExploratoryAnalysisError("method must be a CorrelationMethod or string")


def _pearson_coefficient(left: np.ndarray, right: np.ndarray) -> float | None:
    if len(left) < 2 or np.all(left == left[0]) or np.all(right == right[0]):
        return None

    left_scale = float(np.max(np.abs(left)))
    right_scale = float(np.max(np.abs(right)))
    if left_scale == 0.0 or right_scale == 0.0:
        return None
    scaled_left = left / left_scale
    scaled_right = right / right_scale
    centered_left = scaled_left - np.mean(scaled_left)
    centered_right = scaled_right - np.mean(scaled_right)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        denominator = math.sqrt(
            float(np.dot(centered_left, centered_left))
            * float(np.dot(centered_right, centered_right))
        )
        if denominator == 0.0 or not math.isfinite(denominator):
            return None
        coefficient = float(np.dot(centered_left, centered_right)) / denominator
    if not math.isfinite(coefficient):
        return None
    return float(np.clip(coefficient, -1.0, 1.0))


def _correlation_from_normalized(
    left: pd.Series,
    right: pd.Series,
    method: CorrelationMethod,
) -> CorrelationResult:
    pairwise_valid = left.notna() & right.notna()
    left_values = left[pairwise_valid].to_numpy(dtype="float64", copy=True)
    right_values = right[pairwise_valid].to_numpy(dtype="float64", copy=True)
    if method is CorrelationMethod.SPEARMAN and len(left_values) > 0:
        left_values = stats.rankdata(left_values, method="average")
        right_values = stats.rankdata(right_values, method="average")
    coefficient = _pearson_coefficient(left_values, right_values)
    valid_pairs = int(pairwise_valid.sum())
    return CorrelationResult(
        method=method,
        coefficient=coefficient,
        counts=PairedSampleCounts(
            aligned=len(left),
            valid_pairs=valid_pairs,
            excluded_pairs=len(left) - valid_pairs,
        ),
    )


def correlation(
    left: pd.Series,
    right: pd.Series,
    *,
    method: CorrelationMethod | str = CorrelationMethod.PEARSON,
    limits: StatisticalLimits = DEFAULT_STATISTICAL_LIMITS,
) -> CorrelationResult:
    """Calculate pairwise-complete Pearson or average-rank Spearman correlation."""

    validated_limits = _validate_limits(limits)
    normalized_left = _numeric_series(left, "left", validated_limits)
    normalized_right = _numeric_series(right, "right", validated_limits)
    _same_index(normalized_left, normalized_right, "left and right")
    return _correlation_from_normalized(
        normalized_left,
        normalized_right,
        _normalize_method(method),
    )


def _normalize_lags(
    lags: tuple[int, ...],
    row_count: int,
    limits: StatisticalLimits,
) -> tuple[int, ...]:
    if type(lags) is not tuple or not lags:
        raise ExploratoryAnalysisError("lags must be a non-empty tuple")
    if len(lags) > limits.max_lags:
        raise StatisticalLimitError(
            f"lags exceed max_lags ({len(lags)} > {limits.max_lags})"
        )
    if row_count * len(lags) > limits.max_pair_evaluations:
        raise StatisticalLimitError(
            "autocorrelation request exceeds max_pair_evaluations "
            f"({row_count * len(lags)} > {limits.max_pair_evaluations})"
        )
    normalized: list[int] = []
    for lag in lags:
        if isinstance(lag, bool) or not isinstance(lag, Integral):
            raise ExploratoryAnalysisError("lags must contain integers")
        value = int(lag)
        if value <= 0:
            raise ExploratoryAnalysisError("lags must be greater than zero")
        if value > limits.max_lag:
            raise StatisticalLimitError(
                f"lag exceeds max_lag ({value} > {limits.max_lag})"
            )
        if value in normalized:
            raise ExploratoryAnalysisError("lags must be unique")
        normalized.append(value)
    return tuple(normalized)


def autocorrelations(
    values: pd.Series,
    *,
    lags: tuple[int, ...] = (1,),
    limits: StatisticalLimits = DEFAULT_STATISTICAL_LIMITS,
) -> tuple[AutocorrelationResult, ...]:
    """Calculate ``corr(X_t, X_(t-lag))`` for each observation-count lag.

    These coefficients can reflect general time-series dependence regardless
    of whether any forward-return outcomes overlap.
    """

    validated_limits = _validate_limits(limits)
    normalized = _numeric_series(values, "values", validated_limits)
    normalized_lags = _normalize_lags(lags, len(normalized), validated_limits)
    results: list[AutocorrelationResult] = []
    for lag in normalized_lags:
        aligned_count = max(len(normalized) - lag, 0)
        current = normalized.iloc[lag:]
        prior = normalized.iloc[:aligned_count].copy(deep=True)
        prior.index = current.index
        relationship = _correlation_from_normalized(
            current,
            prior,
            CorrelationMethod.PEARSON,
        )
        results.append(
            AutocorrelationResult(
                lag=lag,
                coefficient=relationship.coefficient,
                counts=relationship.counts,
            )
        )
    return tuple(results)


def conditional_probability(
    event: pd.Series,
    given: pd.Series,
    *,
    limits: StatisticalLimits = DEFAULT_STATISTICAL_LIMITS,
) -> ConditionalProbabilityResult:
    """Estimate the observed sample proportion ``P(event | given)``."""

    validated_limits = _validate_limits(limits)
    normalized_event = _boolean_series(event, "event", validated_limits)
    normalized_given = _boolean_series(given, "given", validated_limits)
    _same_index(normalized_event, normalized_given, "event and given")
    condition_true = normalized_given.fillna(False)
    eligible = condition_true & normalized_event.notna()
    denominator = int(eligible.sum())
    numerator = int((eligible & normalized_event.fillna(False)).sum())
    return ConditionalProbabilityResult(
        probability=(numerator / denominator) if denominator else None,
        total_count=len(normalized_event),
        condition_true_count=int(condition_true.sum()),
        valid_event_count=denominator,
        event_true_count=numerator,
    )


def conditional_expectation(
    values: pd.Series,
    given: pd.Series,
    *,
    limits: StatisticalLimits = DEFAULT_STATISTICAL_LIMITS,
) -> ConditionalExpectationResult:
    """Calculate the observed arithmetic mean of values where given is true."""

    validated_limits = _validate_limits(limits)
    normalized_values = _numeric_series(values, "values", validated_limits)
    normalized_given = _boolean_series(given, "given", validated_limits)
    _same_index(normalized_values, normalized_given, "values and given")
    condition_true = normalized_given.fillna(False)
    eligible = condition_true & normalized_values.notna()
    eligible_values = normalized_values[eligible].to_numpy(dtype="float64", copy=True)
    expectation = (
        _optional_finite(np.mean(eligible_values)) if len(eligible_values) else None
    )
    return ConditionalExpectationResult(
        expectation=expectation,
        total_count=len(normalized_values),
        condition_true_count=int(condition_true.sum()),
        valid_value_count=len(eligible_values),
    )


def _outcome_or_series(
    values: pd.Series | ForwardReturns,
    limits: StatisticalLimits,
) -> pd.Series:
    if isinstance(values, ForwardReturns):
        validated = validate_forward_returns(values)
        return _numeric_series(validated.values, "outcomes.values", limits)
    return _numeric_series(values, "values", limits)


def conditional_distribution(
    values: pd.Series | ForwardReturns,
    given: pd.Series,
    *,
    quantiles: tuple[float, ...] = (0.05, 0.25, 0.5, 0.75, 0.95),
    ddof: int = 1,
    limits: StatisticalLimits = DEFAULT_STATISTICAL_LIMITS,
) -> ConditionalDistributionResult:
    """Describe values observed where a nullable boolean condition is true."""

    validated_limits = _validate_limits(limits)
    normalized_values = _outcome_or_series(values, validated_limits)
    normalized_given = _boolean_series(given, "given", validated_limits)
    _same_index(normalized_values, normalized_given, "values and given")
    condition_true = normalized_given.fillna(False)
    selected = normalized_values[condition_true]
    statistics = descriptive_statistics(
        selected,
        quantiles=quantiles,
        ddof=ddof,
        limits=validated_limits,
    )
    return ConditionalDistributionResult(
        condition_true_count=len(selected),
        valid_value_count=statistics.counts.valid,
        statistics=statistics,
    )


def _normalize_groups(groups: object, limits: StatisticalLimits) -> int:
    if isinstance(groups, bool) or not isinstance(groups, Integral):
        raise ExploratoryAnalysisError("groups must be an integer")
    normalized = int(groups)
    if normalized < 2:
        raise ExploratoryAnalysisError("groups must be at least two")
    if normalized > limits.max_quantile_groups:
        raise StatisticalLimitError(
            f"groups exceed max_quantile_groups ({normalized} > "
            f"{limits.max_quantile_groups})"
        )
    return normalized


def _normalize_duplicates(
    value: DuplicateQuantileBoundaries | str,
) -> DuplicateQuantileBoundaries:
    if isinstance(value, DuplicateQuantileBoundaries):
        return value
    if isinstance(value, str):
        try:
            return DuplicateQuantileBoundaries(value)
        except ValueError as error:
            raise ExploratoryAnalysisError(
                f"Unsupported duplicate-boundary behavior: {value!r}"
            ) from error
    raise ExploratoryAnalysisError(
        "duplicate_edges must be a DuplicateQuantileBoundaries value or string"
    )


def quantile_groups(
    feature: pd.Series,
    *,
    groups: int = 5,
    duplicate_edges: DuplicateQuantileBoundaries | str = DuplicateQuantileBoundaries.RAISE,
    limits: StatisticalLimits = DEFAULT_STATISTICAL_LIMITS,
) -> QuantileGrouping:
    """Retrospectively group all valid feature values by full-sample quantiles.

    Boundaries use every valid feature observation, including timestamps whose
    future outcomes are missing. This full-sample transformation is noncausal
    and must not directly generate historical trading signals.
    """

    validated_limits = _validate_limits(limits)
    normalized = _numeric_series(feature, "feature", validated_limits)
    normalized_groups = _normalize_groups(groups, validated_limits)
    if normalized_groups * 6 > validated_limits.max_result_cells:
        raise StatisticalLimitError(
            "quantile grouping exceeds max_result_cells "
            f"({normalized_groups * 6} > {validated_limits.max_result_cells})"
        )
    duplicate_behavior = _normalize_duplicates(duplicate_edges)
    valid = normalized.dropna()
    if len(valid) == 0:
        raise ExploratoryAnalysisError("feature has no valid observations")
    if valid.nunique(dropna=True) < 2:
        raise ExploratoryAnalysisError("constant features cannot form quantile groups")

    try:
        raw_assignments, boundaries = pd.qcut(
            normalized,
            q=normalized_groups,
            labels=False,
            retbins=True,
            duplicates=duplicate_behavior.value,
        )
    except ValueError as error:
        raise ExploratoryAnalysisError(f"quantile grouping failed: {error}") from error

    actual_groups = len(boundaries) - 1
    if actual_groups < 1:
        raise ExploratoryAnalysisError("feature variation produced no quantile groups")
    assignments = (raw_assignments + 1).astype("Int64")
    assignments.name = "quantile_group"
    bins = tuple(
        QuantileBin(
            group=group + 1,
            lower_bound=float(boundaries[group]),
            upper_bound=float(boundaries[group + 1]),
            lower_inclusive=group == 0,
            upper_inclusive=True,
            observation_count=int((assignments == group + 1).sum()),
        )
        for group in range(actual_groups)
    )
    return QuantileGrouping(
        assignments=assignments.copy(deep=True),
        bins=bins,
        requested_groups=normalized_groups,
        actual_groups=actual_groups,
        valid_feature_count=len(valid),
        boundaries_from=QuantileBoundarySample.ALL_VALID_FEATURES,
        retrospective=True,
    )


def analyze_quantile_outcomes(
    feature: pd.Series,
    outcomes: ForwardReturns,
    *,
    groups: int = 5,
    quantiles: tuple[float, ...] = (0.05, 0.25, 0.5, 0.75, 0.95),
    ddof: int = 1,
    duplicate_edges: DuplicateQuantileBoundaries | str = DuplicateQuantileBoundaries.RAISE,
    limits: StatisticalLimits = DEFAULT_STATISTICAL_LIMITS,
) -> QuantileOutcomeAnalysis:
    """Compare forward-outcome distributions across retrospective feature bins.

    The unconditional comparison uses all valid outcomes for which the feature
    is valid, matching the union of quantile-group analysis samples.
    """

    validated_limits = _validate_limits(limits)
    normalized_feature = _numeric_series(feature, "feature", validated_limits)
    validated_outcomes = validate_forward_returns(outcomes)
    normalized_outcomes = _numeric_series(
        validated_outcomes.values,
        "outcomes.values",
        validated_limits,
    )
    _same_index(normalized_feature, normalized_outcomes, "feature and outcomes")
    normalized_quantiles = _normalize_quantiles(quantiles, validated_limits)
    normalized_ddof = _normalize_ddof(ddof)
    normalized_groups = _normalize_groups(groups, validated_limits)
    estimated_result_cells = normalized_groups * (len(normalized_quantiles) + 10) + (
        len(normalized_quantiles) + 10
    )
    if estimated_result_cells > validated_limits.max_result_cells:
        raise StatisticalLimitError(
            "quantile outcome analysis exceeds max_result_cells "
            f"({estimated_result_cells} > {validated_limits.max_result_cells})"
        )
    grouping = quantile_groups(
        normalized_feature,
        groups=normalized_groups,
        duplicate_edges=duplicate_edges,
        limits=validated_limits,
    )

    eligible_feature = grouping.assignments.notna()
    unconditional_values = normalized_outcomes[eligible_feature]
    unconditional = _describe_normalized(
        unconditional_values,
        normalized_quantiles,
        normalized_ddof,
    )

    result_groups: list[QuantileOutcomeGroup] = []
    for bin_definition in grouping.bins:
        membership = grouping.assignments == bin_definition.group
        group_values = normalized_outcomes[membership.fillna(False)]
        group_statistics = _describe_normalized(
            group_values,
            normalized_quantiles,
            normalized_ddof,
        )
        valid_group_values = group_values.dropna()
        positive_probability = (
            float((valid_group_values > 0.0).mean())
            if len(valid_group_values)
            else None
        )
        result_groups.append(
            QuantileOutcomeGroup(
                bin=bin_definition,
                feature_count=bin_definition.observation_count,
                valid_outcome_count=group_statistics.counts.valid,
                positive_outcome_probability=positive_probability,
                outcome_statistics=group_statistics,
            )
        )

    valid_pairs = int((eligible_feature & normalized_outcomes.notna()).sum())
    return QuantileOutcomeAnalysis(
        groups=tuple(result_groups),
        unconditional_outcome_statistics=unconditional,
        feature_valid_count=grouping.valid_feature_count,
        valid_feature_outcome_pairs=valid_pairs,
        requested_groups=grouping.requested_groups,
        actual_groups=grouping.actual_groups,
        boundaries_from=grouping.boundaries_from,
        retrospective=True,
        outcome_kind=validated_outcomes.kind,
        horizon=validated_outcomes.horizon,
        overlapping=validated_outcomes.overlapping,
    )

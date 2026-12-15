"""Chronological, reproducible validation of frozen mean-effect hypotheses.

The initial framework validates conditional mean forward returns using IID
Student t inference or a Newey-West/HAC standard error. It preserves the
original observation grid: conditionally excluded and missing observations are
represented as gaps and are never silently compressed for HAC calculations.

An individual result cannot claim statistical support. Every estimable result
is marked ``AWAITING_FAMILY_CORRECTION`` until a complete, predeclared
Bonferroni or Holm family is supplied to :func:`correct_hypothesis_family`.
"""

from dataclasses import dataclass, field, replace
from enum import StrEnum
import hashlib
import json
import math
from numbers import Integral, Real
from typing import Final

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype
from scipy import stats

from .features import expression_fingerprint, expression_from_json, expression_to_json
from .outcomes import ForwardReturnKind, ForwardReturns, validate_forward_returns
from .primitives import _validate_series


class HypothesisValidationError(ValueError):
    """Raised when a hypothesis, partition, sample, or family is inconsistent."""


class ValidationLimitError(RuntimeError):
    """Raised before inference when a configured computation limit is exceeded."""


class PartitionName(StrEnum):
    DISCOVERY = "discovery"
    VALIDATION = "validation"
    HOLDOUT = "holdout"


class SelectionOperator(StrEnum):
    ALL_VALID = "all_valid"
    GREATER_THAN = "greater_than"
    GREATER_THAN_OR_EQUAL = "greater_than_or_equal"
    LESS_THAN = "less_than"
    LESS_THAN_OR_EQUAL = "less_than_or_equal"


class Alternative(StrEnum):
    TWO_SIDED = "two_sided"
    GREATER = "greater"
    LESS = "less"


class InferenceMethod(StrEnum):
    IID_T = "iid_t"
    HAC = "hac"


class MultipleTestingMethod(StrEnum):
    BONFERRONI = "bonferroni"
    HOLM = "holm"


class EvidenceConclusion(StrEnum):
    INSUFFICIENT_EVIDENCE_QUALITY = "insufficient_evidence_quality"
    AWAITING_FAMILY_CORRECTION = "awaiting_family_correction"
    INCONCLUSIVE = "inconclusive"
    STATISTICALLY_SUPPORTED_UNDER_ASSUMPTIONS = (
        "statistically_supported_under_assumptions"
    )


class EvidenceQuality(StrEnum):
    INSUFFICIENT = "insufficient"
    CAUTION = "caution"
    ADEQUATE_UNDER_ASSUMPTIONS = "adequate_under_assumptions"


class EvidenceWarning(StrEnum):
    BELOW_MINIMUM_OBSERVATIONS = "below_minimum_observations"
    ZERO_VARIANCE = "zero_variance"
    NUMERICAL_OVERFLOW = "numerical_overflow"
    UNDEFINED_STANDARD_ERROR = "undefined_standard_error"
    MISSING_OBSERVATIONS = "missing_observations"
    SPARSE_CONDITIONAL_SAMPLE = "sparse_conditional_sample"
    IID_ASSUMES_INDEPENDENCE = "iid_assumes_independence"
    IID_WITH_OVERLAPPING_OUTCOMES = "iid_with_overlapping_outcomes"
    HAC_LAG_BELOW_OVERLAP = "hac_lag_below_overlap"
    HOLDOUT_ISOLATION_REQUIRES_EXTERNAL_ENFORCEMENT = (
        "holdout_isolation_requires_external_enforcement"
    )


class QualificationStatus(StrEnum):
    NOT_EVALUATED = "not_evaluated"


@dataclass(frozen=True, slots=True)
class ValidationLimits:
    max_input_rows: int = 1_000_000
    max_hac_lag: int = 10_000
    max_hac_pair_evaluations: int = 25_000_000
    max_hypotheses_per_family: int = 10_000


DEFAULT_VALIDATION_LIMITS: Final[ValidationLimits] = ValidationLimits()


@dataclass(frozen=True, slots=True)
class SampleSelectionRule:
    operator: SelectionOperator
    threshold: float | None = None


@dataclass(frozen=True, slots=True)
class InferencePlan:
    method: InferenceMethod
    hac_max_lag: int | None = None


@dataclass(frozen=True, slots=True)
class MeanHypothesis:
    hypothesis_id: str
    revision: int
    family_id: str
    description: str
    feature_expression_json: str
    feature_fingerprint: str
    selection_rule: SampleSelectionRule
    outcome_kind: ForwardReturnKind
    outcome_horizon: int
    null_mean: float
    alternative: Alternative
    alpha: float
    confidence_level: float
    minimum_observations: int
    inference_plan: InferencePlan
    theoretical_rationale: str
    source_ids: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class HypothesisKey:
    hypothesis_id: str
    revision: int


@dataclass(frozen=True, slots=True)
class ChronologicalPartitionPlan:
    discovery_start: pd.Timestamp
    validation_start: pd.Timestamp
    holdout_start: pd.Timestamp
    holdout_end: pd.Timestamp


@dataclass(frozen=True, slots=True)
class PartitionCounts:
    candidate_starts: int
    feature_valid: int
    selection_eligible: int
    missing_outcomes: int
    missing_end_timestamps: int
    purged_boundary_crossings: int
    valid_values: int


@dataclass(frozen=True, slots=True)
class PartitionSample:
    partition: PartitionName
    start: pd.Timestamp
    end: pd.Timestamp
    values: pd.Series
    ending_timestamps: pd.Series
    selected: pd.Series
    counts: PartitionCounts
    hypothesis_key: HypothesisKey
    family_id: str
    feature_fingerprint: str
    selection_rule_fingerprint: str
    outcome_kind: ForwardReturnKind
    outcome_horizon: int
    outcomes_overlapping: bool


@dataclass(frozen=True, slots=True)
class PartitionedValidationSamples:
    discovery: PartitionSample
    validation: PartitionSample
    holdout: PartitionSample


@dataclass(frozen=True, slots=True)
class EffectEstimate:
    sample_mean: float | None
    null_mean: float
    raw_effect: float | None
    sample_standard_deviation: float | None
    standardized_effect: float | None


@dataclass(frozen=True, slots=True)
class ConfidenceInterval:
    lower: float | None
    upper: float | None
    confidence_level: float
    method: InferenceMethod
    marginal: bool = field(default=True, init=False)


@dataclass(frozen=True, slots=True)
class ValidationResult:
    hypothesis: MeanHypothesis
    partition: PartitionName
    counts: PartitionCounts
    effect: EffectEstimate
    standard_error: float | None
    confidence_interval: ConfidenceInterval
    test_statistic: float | None
    degrees_of_freedom: int | None
    raw_p_value: float | None
    adjusted_p_value: float | None
    conclusion: EvidenceConclusion
    evidence_quality: EvidenceQuality
    warnings: tuple[EvidenceWarning, ...]
    family_correction_applied: bool
    economic_relevance: QualificationStatus = field(
        default=QualificationStatus.NOT_EVALUATED,
        init=False,
    )
    theoretical_plausibility: QualificationStatus = field(
        default=QualificationStatus.NOT_EVALUATED,
        init=False,
    )
    user_specific_suitability: QualificationStatus = field(
        default=QualificationStatus.NOT_EVALUATED,
        init=False,
    )


@dataclass(frozen=True, slots=True)
class HypothesisFamily:
    family_id: str
    planned_hypotheses: tuple[HypothesisKey, ...]
    method: MultipleTestingMethod
    alpha: float


@dataclass(frozen=True, slots=True)
class FamilyValidationResult:
    family: HypothesisFamily
    partition: PartitionName
    members: tuple[ValidationResult, ...]


def _positive_integer(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise HypothesisValidationError(f"{name} must be an integer")
    normalized = int(value)
    if normalized <= 0:
        raise HypothesisValidationError(f"{name} must be greater than zero")
    return normalized


def _non_negative_integer(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise HypothesisValidationError(f"{name} must be an integer")
    normalized = int(value)
    if normalized < 0:
        raise HypothesisValidationError(f"{name} must be non-negative")
    return normalized


def _finite_real(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise HypothesisValidationError(f"{name} must be a real number")
    normalized = float(value)
    if not math.isfinite(normalized):
        raise HypothesisValidationError(f"{name} must be finite")
    return normalized


def _nonempty_text(value: object, name: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise HypothesisValidationError(
            f"{name} must be a non-empty string without surrounding whitespace"
        )
    return value


def _validate_limits(limits: ValidationLimits) -> ValidationLimits:
    if not isinstance(limits, ValidationLimits):
        raise TypeError("limits must be a ValidationLimits instance")
    for name in (
        "max_input_rows",
        "max_hac_lag",
        "max_hac_pair_evaluations",
        "max_hypotheses_per_family",
    ):
        _positive_integer(getattr(limits, name), f"ValidationLimits.{name}")
    return limits


def _normalize_enum(value: object, enum_type: type[StrEnum], name: str):
    if isinstance(value, enum_type):
        return value
    if isinstance(value, str):
        try:
            return enum_type(value)
        except ValueError as error:
            raise HypothesisValidationError(f"Unsupported {name}: {value!r}") from error
    raise HypothesisValidationError(f"{name} must be a {enum_type.__name__}")


def _validate_selection_rule(rule: SampleSelectionRule) -> SampleSelectionRule:
    if not isinstance(rule, SampleSelectionRule):
        raise HypothesisValidationError(
            "selection_rule must be a SampleSelectionRule instance"
        )
    operator = _normalize_enum(rule.operator, SelectionOperator, "selection operator")
    if operator is SelectionOperator.ALL_VALID:
        if rule.threshold is not None:
            raise HypothesisValidationError("ALL_VALID selection must not define a threshold")
        return SampleSelectionRule(operator, None)
    if rule.threshold is None:
        raise HypothesisValidationError("threshold selection requires a threshold")
    return SampleSelectionRule(operator, _finite_real(rule.threshold, "selection threshold"))


def selection_rule_fingerprint(rule: SampleSelectionRule) -> str:
    """Return a stable hash binding the operator and threshold selection rule."""

    normalized = _validate_selection_rule(rule)
    payload = json.dumps(
        {"operator": normalized.operator.value, "threshold": normalized.threshold},
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _validate_inference_plan(
    plan: InferencePlan,
    limits: ValidationLimits,
) -> InferencePlan:
    if not isinstance(plan, InferencePlan):
        raise HypothesisValidationError("inference_plan must be an InferencePlan")
    method = _normalize_enum(plan.method, InferenceMethod, "inference method")
    if method is InferenceMethod.IID_T:
        if plan.hac_max_lag is not None:
            raise HypothesisValidationError("IID_T must not define hac_max_lag")
        return InferencePlan(method, None)
    if plan.hac_max_lag is None:
        raise HypothesisValidationError("HAC inference requires hac_max_lag")
    lag = _non_negative_integer(plan.hac_max_lag, "hac_max_lag")
    if lag > limits.max_hac_lag:
        raise ValidationLimitError(
            f"hac_max_lag exceeds limit ({lag} > {limits.max_hac_lag})"
        )
    return InferencePlan(method, lag)


def validate_mean_hypothesis_spec(
    hypothesis: MeanHypothesis,
    *,
    limits: ValidationLimits = DEFAULT_VALIDATION_LIMITS,
) -> MeanHypothesis:
    """Validate and canonicalize a directly constructed frozen hypothesis."""

    validated_limits = _validate_limits(limits)
    if not isinstance(hypothesis, MeanHypothesis):
        raise TypeError("hypothesis must be a MeanHypothesis instance")
    hypothesis_id = _nonempty_text(hypothesis.hypothesis_id, "hypothesis_id")
    revision = _positive_integer(hypothesis.revision, "revision")
    family_id = _nonempty_text(hypothesis.family_id, "family_id")
    description = _nonempty_text(hypothesis.description, "description")
    rationale = _nonempty_text(hypothesis.theoretical_rationale, "theoretical_rationale")

    if not isinstance(hypothesis.feature_expression_json, str):
        raise HypothesisValidationError("feature_expression_json must be a string")
    try:
        expression = expression_from_json(hypothesis.feature_expression_json)
    except (TypeError, ValueError) as error:
        raise HypothesisValidationError(f"Invalid feature expression: {error}") from error
    canonical_json = expression_to_json(expression)
    if canonical_json != hypothesis.feature_expression_json:
        raise HypothesisValidationError("feature_expression_json must be canonical")
    computed_fingerprint = expression_fingerprint(expression)
    if computed_fingerprint != hypothesis.feature_fingerprint:
        raise HypothesisValidationError(
            "feature_fingerprint does not match feature_expression_json"
        )

    selection_rule = _validate_selection_rule(hypothesis.selection_rule)
    outcome_kind = _normalize_enum(hypothesis.outcome_kind, ForwardReturnKind, "outcome kind")
    outcome_horizon = _positive_integer(hypothesis.outcome_horizon, "outcome_horizon")
    null_mean = _finite_real(hypothesis.null_mean, "null_mean")
    alternative = _normalize_enum(hypothesis.alternative, Alternative, "alternative")
    alpha = _finite_real(hypothesis.alpha, "alpha")
    confidence_level = _finite_real(hypothesis.confidence_level, "confidence_level")
    if not 0.0 < alpha < 1.0:
        raise HypothesisValidationError("alpha must be in (0, 1)")
    if not 0.0 < confidence_level < 1.0:
        raise HypothesisValidationError("confidence_level must be in (0, 1)")
    if not math.isclose(confidence_level, 1.0 - alpha, rel_tol=0.0, abs_tol=1e-12):
        raise HypothesisValidationError("confidence_level must equal 1 - alpha")
    minimum_observations = _positive_integer(
        hypothesis.minimum_observations,
        "minimum_observations",
    )
    if minimum_observations < 2:
        raise HypothesisValidationError("minimum_observations must be at least two")
    inference_plan = _validate_inference_plan(hypothesis.inference_plan, validated_limits)

    if type(hypothesis.source_ids) is not tuple:
        raise HypothesisValidationError("source_ids must be a tuple")
    source_ids = tuple(_nonempty_text(value, "source_id") for value in hypothesis.source_ids)
    if len(set(source_ids)) != len(source_ids):
        raise HypothesisValidationError("source_ids must be unique")

    return MeanHypothesis(
        hypothesis_id=hypothesis_id,
        revision=revision,
        family_id=family_id,
        description=description,
        feature_expression_json=canonical_json,
        feature_fingerprint=computed_fingerprint,
        selection_rule=selection_rule,
        outcome_kind=outcome_kind,
        outcome_horizon=outcome_horizon,
        null_mean=null_mean,
        alternative=alternative,
        alpha=alpha,
        confidence_level=confidence_level,
        minimum_observations=minimum_observations,
        inference_plan=inference_plan,
        theoretical_rationale=rationale,
        source_ids=source_ids,
    )


def _utc_timestamp(value: object, name: str) -> pd.Timestamp:
    try:
        timestamp = pd.Timestamp(value)
    except (TypeError, ValueError) as error:
        raise HypothesisValidationError(f"{name} must be a timestamp") from error
    if pd.isna(timestamp) or timestamp.tzinfo is None:
        raise HypothesisValidationError(f"{name} must be timezone-aware")
    return timestamp.tz_convert("UTC")


def _validate_partition_plan(plan: ChronologicalPartitionPlan) -> ChronologicalPartitionPlan:
    if not isinstance(plan, ChronologicalPartitionPlan):
        raise TypeError("plan must be a ChronologicalPartitionPlan instance")
    discovery_start = _utc_timestamp(plan.discovery_start, "discovery_start")
    validation_start = _utc_timestamp(plan.validation_start, "validation_start")
    holdout_start = _utc_timestamp(plan.holdout_start, "holdout_start")
    holdout_end = _utc_timestamp(plan.holdout_end, "holdout_end")
    if not discovery_start < validation_start < holdout_start < holdout_end:
        raise HypothesisValidationError(
            "partition boundaries must satisfy discovery_start < validation_start "
            "< holdout_start < holdout_end"
        )
    return ChronologicalPartitionPlan(
        discovery_start,
        validation_start,
        holdout_start,
        holdout_end,
    )


def _validate_feature_series(
    feature: pd.Series,
    limits: ValidationLimits,
) -> pd.Series:
    if isinstance(feature, pd.Series) and len(feature) > limits.max_input_rows:
        raise ValidationLimitError(
            f"feature exceeds max_input_rows ({len(feature)} > {limits.max_input_rows})"
        )
    try:
        normalized = _validate_series(feature, "feature")
    except (TypeError, ValueError) as error:
        raise HypothesisValidationError(str(error)) from error
    if normalized.index.tz is None:
        raise HypothesisValidationError("feature timestamps must be timezone-aware")
    if len(normalized) > limits.max_input_rows:
        raise ValidationLimitError("validated feature exceeds max_input_rows")
    return normalized


def _selection_mask(feature: pd.Series, rule: SampleSelectionRule) -> pd.Series:
    valid = feature.notna()
    if rule.operator is SelectionOperator.ALL_VALID:
        selected = valid
    elif rule.operator is SelectionOperator.GREATER_THAN:
        selected = valid & (feature > rule.threshold)
    elif rule.operator is SelectionOperator.GREATER_THAN_OR_EQUAL:
        selected = valid & (feature >= rule.threshold)
    elif rule.operator is SelectionOperator.LESS_THAN:
        selected = valid & (feature < rule.threshold)
    else:
        selected = valid & (feature <= rule.threshold)
    return selected.astype("boolean").copy(deep=True)


def _partition_sample(
    partition: PartitionName,
    start: pd.Timestamp,
    end: pd.Timestamp,
    feature: pd.Series,
    outcomes: ForwardReturns,
    selected: pd.Series,
    hypothesis: MeanHypothesis,
) -> PartitionSample:
    in_partition = (feature.index >= start) & (feature.index < end)
    partition_feature = feature.loc[in_partition].copy(deep=True)
    partition_values = outcomes.values.loc[in_partition].copy(deep=True)
    partition_endings = outcomes.ending_timestamps.loc[in_partition].copy(deep=True)
    partition_selected = selected.loc[in_partition].copy(deep=True)

    selected_bool = partition_selected.fillna(False).astype(bool)
    missing_end = selected_bool & partition_endings.isna()
    crossing = selected_bool & partition_endings.notna() & (partition_endings >= end)
    boundary_valid = selected_bool & partition_endings.notna() & (partition_endings < end)
    missing_outcome = boundary_valid & partition_values.isna()
    usable = boundary_valid & partition_values.notna()

    grid_values = partition_values.where(usable, np.nan).astype("float64")
    grid_values.name = "validation_effect"
    counts = PartitionCounts(
        candidate_starts=len(partition_values),
        feature_valid=int(partition_feature.notna().sum()),
        selection_eligible=int(selected_bool.sum()),
        missing_outcomes=int(missing_outcome.sum()),
        missing_end_timestamps=int(missing_end.sum()),
        purged_boundary_crossings=int(crossing.sum()),
        valid_values=int(usable.sum()),
    )
    return PartitionSample(
        partition=partition,
        start=start,
        end=end,
        values=grid_values.copy(deep=True),
        ending_timestamps=partition_endings,
        selected=partition_selected,
        counts=counts,
        hypothesis_key=HypothesisKey(hypothesis.hypothesis_id, hypothesis.revision),
        family_id=hypothesis.family_id,
        feature_fingerprint=hypothesis.feature_fingerprint,
        selection_rule_fingerprint=selection_rule_fingerprint(hypothesis.selection_rule),
        outcome_kind=outcomes.kind,
        outcome_horizon=outcomes.horizon,
        outcomes_overlapping=outcomes.overlapping,
    )


def prepare_validation_samples(
    hypothesis: MeanHypothesis,
    feature: pd.Series,
    outcomes: ForwardReturns,
    plan: ChronologicalPartitionPlan,
    *,
    evaluated_feature_fingerprint: str,
    limits: ValidationLimits = DEFAULT_VALIDATION_LIMITS,
) -> PartitionedValidationSamples:
    """Create chronological samples and purge labels crossing each boundary.

    Quantitative selection is recomputed from the frozen rule on the supplied
    feature values. The caller-provided fingerprint is checked against the
    frozen feature definition; it is provenance metadata and cannot by itself
    prove that arbitrary caller values were produced by that expression.
    """

    validated_limits = _validate_limits(limits)
    normalized_hypothesis = validate_mean_hypothesis_spec(
        hypothesis,
        limits=validated_limits,
    )
    normalized_plan = _validate_partition_plan(plan)
    if evaluated_feature_fingerprint != normalized_hypothesis.feature_fingerprint:
        raise HypothesisValidationError(
            "evaluated_feature_fingerprint does not match the frozen hypothesis"
        )
    normalized_feature = _validate_feature_series(feature, validated_limits)
    validated_outcomes = validate_forward_returns(outcomes)
    if not normalized_feature.index.equals(validated_outcomes.values.index):
        raise HypothesisValidationError("feature and outcomes indexes must match exactly")
    if validated_outcomes.kind is not normalized_hypothesis.outcome_kind:
        raise HypothesisValidationError("outcome kind does not match the hypothesis")
    if validated_outcomes.horizon != normalized_hypothesis.outcome_horizon:
        raise HypothesisValidationError("outcome horizon does not match the hypothesis")

    utc_index = normalized_feature.index.tz_convert("UTC")
    normalized_feature.index = utc_index
    validated_outcomes.values.index = utc_index
    validated_outcomes.ending_timestamps.index = utc_index
    selected = _selection_mask(normalized_feature, normalized_hypothesis.selection_rule)

    discovery = _partition_sample(
        PartitionName.DISCOVERY,
        normalized_plan.discovery_start,
        normalized_plan.validation_start,
        normalized_feature,
        validated_outcomes,
        selected,
        normalized_hypothesis,
    )
    validation = _partition_sample(
        PartitionName.VALIDATION,
        normalized_plan.validation_start,
        normalized_plan.holdout_start,
        normalized_feature,
        validated_outcomes,
        selected,
        normalized_hypothesis,
    )
    holdout = _partition_sample(
        PartitionName.HOLDOUT,
        normalized_plan.holdout_start,
        normalized_plan.holdout_end,
        normalized_feature,
        validated_outcomes,
        selected,
        normalized_hypothesis,
    )
    return PartitionedValidationSamples(discovery, validation, holdout)


def _validate_partition_sample(
    sample: PartitionSample,
    hypothesis: MeanHypothesis,
    limits: ValidationLimits,
) -> PartitionSample:
    if not isinstance(sample, PartitionSample):
        raise TypeError("sample must be a PartitionSample instance")
    partition = _normalize_enum(sample.partition, PartitionName, "partition")
    start = _utc_timestamp(sample.start, "sample.start")
    end = _utc_timestamp(sample.end, "sample.end")
    if start >= end:
        raise HypothesisValidationError("sample start must precede end")
    if not isinstance(sample.values, pd.Series):
        raise HypothesisValidationError("sample.values must be a pandas Series")
    if not isinstance(sample.counts, PartitionCounts):
        raise HypothesisValidationError("sample.counts must be a PartitionCounts instance")
    if len(sample.values) > limits.max_input_rows:
        raise ValidationLimitError("sample exceeds max_input_rows")
    try:
        values = _validate_series(sample.values, "sample.values")
    except (TypeError, ValueError) as error:
        raise HypothesisValidationError(str(error)) from error
    endings = sample.ending_timestamps
    selected = sample.selected
    if not isinstance(endings, pd.Series) or not endings.index.equals(values.index):
        raise HypothesisValidationError("sample ending timestamps must match values index")
    if not isinstance(endings.dtype, pd.DatetimeTZDtype) and not pd.api.types.is_datetime64_dtype(
        endings.dtype
    ):
        raise HypothesisValidationError("sample ending timestamps must contain timestamps")
    if not isinstance(selected, pd.Series) or not selected.index.equals(values.index):
        raise HypothesisValidationError("sample selection mask must match values index")
    if not is_bool_dtype(selected.dtype):
        raise HypothesisValidationError("sample selection mask must be boolean")
    selected_bool = selected.fillna(False).astype(bool)
    if len(values) != sample.counts.candidate_starts:
        raise HypothesisValidationError("sample counts do not match grid length")
    if int(selected_bool.sum()) != sample.counts.selection_eligible:
        raise HypothesisValidationError("sample selection count is inconsistent")
    if int(values.notna().sum()) != sample.counts.valid_values:
        raise HypothesisValidationError("sample valid-value count is inconsistent")
    if (values.index < start).any() or (values.index >= end).any():
        raise HypothesisValidationError("sample timestamps fall outside its partition")
    if (values.notna() & (endings.isna() | (endings >= end))).any():
        raise HypothesisValidationError("sample contains a forward outcome crossing its boundary")
    if (values.notna() & ~selected_bool).any():
        raise HypothesisValidationError("sample contains a value excluded by its selection mask")
    missing_end_count = int((selected_bool & endings.isna()).sum())
    crossing_count = int((selected_bool & endings.notna() & (endings >= end)).sum())
    if missing_end_count != sample.counts.missing_end_timestamps:
        raise HypothesisValidationError("sample missing-ending count is inconsistent")
    if crossing_count != sample.counts.purged_boundary_crossings:
        raise HypothesisValidationError("sample boundary-purge count is inconsistent")

    expected_key = HypothesisKey(hypothesis.hypothesis_id, hypothesis.revision)
    if sample.hypothesis_key != expected_key:
        raise HypothesisValidationError("sample hypothesis id or revision is inconsistent")
    if sample.family_id != hypothesis.family_id:
        raise HypothesisValidationError("sample family id is inconsistent")
    if sample.feature_fingerprint != hypothesis.feature_fingerprint:
        raise HypothesisValidationError("sample feature fingerprint is inconsistent")
    if sample.selection_rule_fingerprint != selection_rule_fingerprint(
        hypothesis.selection_rule
    ):
        raise HypothesisValidationError("sample selection rule is inconsistent")
    if sample.outcome_kind is not hypothesis.outcome_kind:
        raise HypothesisValidationError("sample outcome kind is inconsistent")
    if sample.outcome_horizon != hypothesis.outcome_horizon:
        raise HypothesisValidationError("sample outcome horizon is inconsistent")
    if not isinstance(sample.outcomes_overlapping, bool) or sample.outcomes_overlapping is not (
        sample.outcome_horizon > 1
    ):
        raise HypothesisValidationError("sample overlap metadata is inconsistent")

    return replace(
        sample,
        partition=partition,
        start=start,
        end=end,
        values=values.copy(deep=True),
        ending_timestamps=endings.copy(deep=True),
        selected=selected.astype("boolean").copy(deep=True),
    )


def _stable_mean(values: np.ndarray) -> float | None:
    if len(values) == 0:
        return None
    scale = float(np.max(np.abs(values)))
    if scale == 0.0:
        return 0.0
    with np.errstate(over="ignore", invalid="ignore"):
        result = scale * float(np.mean(values / scale))
    return result if math.isfinite(result) else None


def _stable_standard_deviation(values: np.ndarray, mean: float) -> float | None:
    if len(values) < 2:
        return None
    scale = max(float(np.max(np.abs(values))), abs(mean))
    if scale == 0.0:
        return 0.0
    centered_scaled = values / scale - mean / scale
    with np.errstate(over="ignore", invalid="ignore"):
        variance_scaled = float(np.dot(centered_scaled, centered_scaled)) / (len(values) - 1)
        standard_deviation = scale * math.sqrt(max(variance_scaled, 0.0))
    return standard_deviation if math.isfinite(standard_deviation) else None


def _effect_estimate(values: np.ndarray, null_mean: float) -> EffectEstimate:
    mean = _stable_mean(values)
    if mean is None:
        return EffectEstimate(None, null_mean, None, None, None)
    standard_deviation = _stable_standard_deviation(values, mean)
    with np.errstate(over="ignore", invalid="ignore"):
        raw_effect = float(mean - null_mean)
    if not math.isfinite(raw_effect):
        raw_effect = None
    standardized = None
    if raw_effect is not None and standard_deviation not in (None, 0.0):
        candidate = raw_effect / standard_deviation
        standardized = candidate if math.isfinite(candidate) else None
    return EffectEstimate(
        sample_mean=mean,
        null_mean=null_mean,
        raw_effect=raw_effect,
        sample_standard_deviation=standard_deviation,
        standardized_effect=standardized,
    )


def _p_value(statistic: float, alternative: Alternative, distribution, df=None) -> float:
    if alternative is Alternative.TWO_SIDED:
        value = 2.0 * distribution.sf(abs(statistic), *(() if df is None else (df,)))
    elif alternative is Alternative.GREATER:
        value = distribution.sf(statistic, *(() if df is None else (df,)))
    else:
        value = distribution.cdf(statistic, *(() if df is None else (df,)))
    return float(np.clip(value, 0.0, 1.0))


def _iid_inference(
    effect: EffectEstimate,
    count: int,
    hypothesis: MeanHypothesis,
) -> tuple[
    float | None,
    float | None,
    int | None,
    float | None,
    float | None,
    float | None,
]:
    standard_deviation = effect.sample_standard_deviation
    raw_effect = effect.raw_effect
    if standard_deviation in (None, 0.0) or raw_effect is None or effect.sample_mean is None:
        return None, None, None, None, None, None
    standard_error = standard_deviation / math.sqrt(count)
    if standard_error == 0.0 or not math.isfinite(standard_error):
        return None, None, None, None, None, None
    statistic = raw_effect / standard_error
    degrees_of_freedom = count - 1
    p_value = _p_value(statistic, hypothesis.alternative, stats.t, degrees_of_freedom)
    critical = float(
        stats.t.ppf((1.0 + hypothesis.confidence_level) / 2.0, degrees_of_freedom)
    )
    margin = critical * standard_error
    lower = effect.sample_mean - margin
    upper = effect.sample_mean + margin
    if not all(math.isfinite(value) for value in (statistic, lower, upper)):
        return standard_error, None, degrees_of_freedom, None, None
    return standard_error, statistic, degrees_of_freedom, p_value, lower, upper


def _hac_standard_error(
    grid_values: pd.Series,
    mean: float,
    max_lag: int,
    limits: ValidationLimits,
) -> float | None:
    grid_length = len(grid_values)
    if max_lag >= grid_length:
        return None
    pair_evaluations = grid_length * (max_lag + 1)
    if pair_evaluations > limits.max_hac_pair_evaluations:
        raise ValidationLimitError(
            "HAC request exceeds max_hac_pair_evaluations "
            f"({pair_evaluations} > {limits.max_hac_pair_evaluations})"
        )

    array = grid_values.to_numpy(dtype="float64", copy=True)
    valid = np.isfinite(array)
    valid_count = int(valid.sum())
    if valid_count < 2:
        return None
    scale = max(float(np.max(np.abs(array[valid]))), abs(mean))
    if scale == 0.0:
        return 0.0
    scores = np.zeros(grid_length, dtype="float64")
    scores[valid] = array[valid] / scale - mean / scale
    long_run_sum = float(np.dot(scores, scores))
    base_magnitude = abs(long_run_sum)
    for lag in range(1, max_lag + 1):
        weight = 1.0 - lag / (max_lag + 1.0)
        covariance_sum = float(np.dot(scores[lag:], scores[:-lag]))
        long_run_sum += 2.0 * weight * covariance_sum
        base_magnitude += 2.0 * weight * abs(covariance_sum)

    tolerance = np.finfo("float64").eps * max(base_magnitude, 1.0) * 100.0
    if long_run_sum < -tolerance:
        return None
    long_run_sum = max(long_run_sum, 0.0)
    standard_error = scale * math.sqrt(long_run_sum) / valid_count
    return standard_error if math.isfinite(standard_error) else None


def _hac_inference(
    sample: PartitionSample,
    effect: EffectEstimate,
    count: int,
    hypothesis: MeanHypothesis,
    limits: ValidationLimits,
) -> tuple[float | None, float | None, int | None, float | None, float | None, float | None]:
    if effect.sample_mean is None or effect.raw_effect is None:
        return None, None, None, None, None, None
    max_lag = hypothesis.inference_plan.hac_max_lag
    if max_lag is None:
        return None, None, None, None, None, None
    standard_error = _hac_standard_error(
        sample.values,
        effect.sample_mean,
        max_lag,
        limits,
    )
    if standard_error in (None, 0.0):
        return standard_error, None, None, None, None, None
    statistic = effect.raw_effect / standard_error
    p_value = _p_value(statistic, hypothesis.alternative, stats.norm)
    critical = float(stats.norm.ppf((1.0 + hypothesis.confidence_level) / 2.0))
    margin = critical * standard_error
    lower = effect.sample_mean - margin
    upper = effect.sample_mean + margin
    if not all(math.isfinite(value) for value in (statistic, lower, upper)):
        return standard_error, None, None, None, None, None
    return standard_error, statistic, None, p_value, lower, upper


_CRITICAL_WARNINGS: Final[frozenset[EvidenceWarning]] = frozenset(
    {
        EvidenceWarning.BELOW_MINIMUM_OBSERVATIONS,
        EvidenceWarning.ZERO_VARIANCE,
        EvidenceWarning.NUMERICAL_OVERFLOW,
        EvidenceWarning.UNDEFINED_STANDARD_ERROR,
        EvidenceWarning.IID_WITH_OVERLAPPING_OUTCOMES,
        EvidenceWarning.HAC_LAG_BELOW_OVERLAP,
    }
)


def _evidence_warnings(
    sample: PartitionSample,
    hypothesis: MeanHypothesis,
    effect: EffectEstimate,
    standard_error: float | None,
) -> tuple[EvidenceWarning, ...]:
    warnings: list[EvidenceWarning] = []
    valid_count = sample.counts.valid_values
    if valid_count < hypothesis.minimum_observations:
        warnings.append(EvidenceWarning.BELOW_MINIMUM_OBSERVATIONS)
    if valid_count < sample.counts.candidate_starts:
        warnings.append(EvidenceWarning.MISSING_OBSERVATIONS)
    if sample.counts.selection_eligible < sample.counts.feature_valid:
        warnings.append(EvidenceWarning.SPARSE_CONDITIONAL_SAMPLE)
    if effect.sample_mean is None or effect.raw_effect is None or (
        valid_count >= 2 and effect.sample_standard_deviation is None
    ):
        warnings.append(EvidenceWarning.NUMERICAL_OVERFLOW)
    if effect.sample_standard_deviation == 0.0:
        warnings.append(EvidenceWarning.ZERO_VARIANCE)
    if standard_error is None or standard_error == 0.0:
        warnings.append(EvidenceWarning.UNDEFINED_STANDARD_ERROR)

    if hypothesis.inference_plan.method is InferenceMethod.IID_T:
        warnings.append(EvidenceWarning.IID_ASSUMES_INDEPENDENCE)
        if sample.outcomes_overlapping:
            warnings.append(EvidenceWarning.IID_WITH_OVERLAPPING_OUTCOMES)
    else:
        lag = hypothesis.inference_plan.hac_max_lag
        if lag is not None and lag < max(sample.outcome_horizon - 1, 0):
            warnings.append(EvidenceWarning.HAC_LAG_BELOW_OVERLAP)
    warnings.append(EvidenceWarning.HOLDOUT_ISOLATION_REQUIRES_EXTERNAL_ENFORCEMENT)
    return tuple(dict.fromkeys(warnings))


def _quality(warnings: tuple[EvidenceWarning, ...]) -> EvidenceQuality:
    if any(warning in _CRITICAL_WARNINGS for warning in warnings):
        return EvidenceQuality.INSUFFICIENT
    if warnings:
        return EvidenceQuality.CAUTION
    return EvidenceQuality.ADEQUATE_UNDER_ASSUMPTIONS


def validate_mean_hypothesis(
    hypothesis: MeanHypothesis,
    sample: PartitionSample,
    *,
    limits: ValidationLimits = DEFAULT_VALIDATION_LIMITS,
) -> ValidationResult:
    """Calculate raw mean inference without granting statistical qualification."""

    validated_limits = _validate_limits(limits)
    normalized_hypothesis = validate_mean_hypothesis_spec(
        hypothesis,
        limits=validated_limits,
    )
    normalized_sample = _validate_partition_sample(
        sample,
        normalized_hypothesis,
        validated_limits,
    )
    if normalized_sample.partition is PartitionName.DISCOVERY:
        raise HypothesisValidationError(
            "discovery data cannot produce a confirmatory validation result"
        )

    valid_values = normalized_sample.values.dropna().to_numpy(dtype="float64", copy=True)
    effect = _effect_estimate(valid_values, normalized_hypothesis.null_mean)
    method = normalized_hypothesis.inference_plan.method
    if method is InferenceMethod.IID_T:
        standard_error, statistic, degrees, p_value, lower, upper = _iid_inference(
            effect,
            len(valid_values),
            normalized_hypothesis,
        )
    else:
        standard_error, statistic, degrees, p_value, lower, upper = _hac_inference(
            normalized_sample,
            effect,
            len(valid_values),
            normalized_hypothesis,
            validated_limits,
        )

    warnings = _evidence_warnings(
        normalized_sample,
        normalized_hypothesis,
        effect,
        standard_error,
    )
    quality = _quality(warnings)
    if quality is EvidenceQuality.INSUFFICIENT or p_value is None:
        conclusion = EvidenceConclusion.INSUFFICIENT_EVIDENCE_QUALITY
    else:
        conclusion = EvidenceConclusion.AWAITING_FAMILY_CORRECTION

    return ValidationResult(
        hypothesis=normalized_hypothesis,
        partition=normalized_sample.partition,
        counts=normalized_sample.counts,
        effect=effect,
        standard_error=standard_error,
        confidence_interval=ConfidenceInterval(
            lower=lower,
            upper=upper,
            confidence_level=normalized_hypothesis.confidence_level,
            method=method,
        ),
        test_statistic=statistic,
        degrees_of_freedom=degrees,
        raw_p_value=p_value,
        adjusted_p_value=None,
        conclusion=conclusion,
        evidence_quality=quality,
        warnings=warnings,
        family_correction_applied=False,
    )


def _validate_family(
    family: HypothesisFamily,
    limits: ValidationLimits,
) -> HypothesisFamily:
    if not isinstance(family, HypothesisFamily):
        raise TypeError("family must be a HypothesisFamily instance")
    family_id = _nonempty_text(family.family_id, "family_id")
    method = _normalize_enum(family.method, MultipleTestingMethod, "correction method")
    alpha = _finite_real(family.alpha, "family alpha")
    if not 0.0 < alpha < 1.0:
        raise HypothesisValidationError("family alpha must be in (0, 1)")
    if type(family.planned_hypotheses) is not tuple or not family.planned_hypotheses:
        raise HypothesisValidationError("planned_hypotheses must be a non-empty tuple")
    if len(family.planned_hypotheses) > limits.max_hypotheses_per_family:
        raise ValidationLimitError("hypothesis family exceeds max_hypotheses_per_family")
    normalized_keys: list[HypothesisKey] = []
    for key in family.planned_hypotheses:
        if not isinstance(key, HypothesisKey):
            raise HypothesisValidationError("family members must be HypothesisKey instances")
        normalized_keys.append(
            HypothesisKey(
                _nonempty_text(key.hypothesis_id, "hypothesis_id"),
                _positive_integer(key.revision, "revision"),
            )
        )
    if len(set(normalized_keys)) != len(normalized_keys):
        raise HypothesisValidationError("planned hypothesis keys must be unique")
    return HypothesisFamily(family_id, tuple(normalized_keys), method, alpha)


def _adjust_p_values(
    p_values: list[float],
    method: MultipleTestingMethod,
) -> list[float]:
    count = len(p_values)
    if method is MultipleTestingMethod.BONFERRONI:
        return [min(value * count, 1.0) for value in p_values]

    ordered = sorted(range(count), key=lambda index: p_values[index])
    adjusted = [1.0] * count
    running_maximum = 0.0
    for rank, index in enumerate(ordered):
        candidate = min((count - rank) * p_values[index], 1.0)
        running_maximum = max(running_maximum, candidate)
        adjusted[index] = running_maximum
    return adjusted


def correct_hypothesis_family(
    family: HypothesisFamily,
    results: tuple[ValidationResult, ...],
    *,
    limits: ValidationLimits = DEFAULT_VALIDATION_LIMITS,
) -> FamilyValidationResult:
    """Apply a complete Bonferroni or Holm correction and finalize conclusions."""

    validated_limits = _validate_limits(limits)
    normalized_family = _validate_family(family, validated_limits)
    if type(results) is not tuple:
        raise HypothesisValidationError("results must be a tuple")
    if len(results) != len(normalized_family.planned_hypotheses):
        raise HypothesisValidationError(
            "results must contain every planned hypothesis exactly once"
        )

    keyed_results: dict[HypothesisKey, ValidationResult] = {}
    partitions: set[PartitionName] = set()
    for result in results:
        if not isinstance(result, ValidationResult):
            raise HypothesisValidationError("family results must be ValidationResult instances")
        if result.family_correction_applied or result.adjusted_p_value is not None:
            raise HypothesisValidationError("family results have already been corrected")
        if result.conclusion not in (
            EvidenceConclusion.AWAITING_FAMILY_CORRECTION,
            EvidenceConclusion.INSUFFICIENT_EVIDENCE_QUALITY,
        ):
            raise HypothesisValidationError(
                "uncorrected results cannot contain a final statistical conclusion"
            )
        normalized_hypothesis = validate_mean_hypothesis_spec(
            result.hypothesis,
            limits=validated_limits,
        )
        if normalized_hypothesis != result.hypothesis:
            raise HypothesisValidationError("result hypothesis is not canonical")
        if result.raw_p_value is not None and (
            not math.isfinite(result.raw_p_value)
            or not 0.0 <= result.raw_p_value <= 1.0
        ):
            raise HypothesisValidationError("raw p-values must be finite values in [0, 1]")
        key = HypothesisKey(result.hypothesis.hypothesis_id, result.hypothesis.revision)
        if key in keyed_results:
            raise HypothesisValidationError("family results contain duplicate hypotheses")
        if result.hypothesis.family_id != normalized_family.family_id:
            raise HypothesisValidationError("result family id does not match family")
        if not math.isclose(
            result.hypothesis.alpha,
            normalized_family.alpha,
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise HypothesisValidationError("result alpha does not match family alpha")
        keyed_results[key] = result
        partitions.add(result.partition)

    planned_set = set(normalized_family.planned_hypotheses)
    if set(keyed_results) != planned_set:
        raise HypothesisValidationError(
            "results do not exactly match the predeclared hypothesis family"
        )
    if len(partitions) != 1:
        raise HypothesisValidationError("all family results must use the same partition")

    ordered_results = [keyed_results[key] for key in normalized_family.planned_hypotheses]
    correction_inputs = [
        result.raw_p_value
        if (
            result.raw_p_value is not None
            and result.conclusion is EvidenceConclusion.AWAITING_FAMILY_CORRECTION
        )
        else 1.0
        for result in ordered_results
    ]
    adjusted = _adjust_p_values(correction_inputs, normalized_family.method)

    corrected_results: list[ValidationResult] = []
    for result, adjusted_p_value in zip(ordered_results, adjusted, strict=True):
        if (
            result.conclusion is EvidenceConclusion.INSUFFICIENT_EVIDENCE_QUALITY
            or result.raw_p_value is None
        ):
            conclusion = EvidenceConclusion.INSUFFICIENT_EVIDENCE_QUALITY
        elif adjusted_p_value <= normalized_family.alpha:
            conclusion = EvidenceConclusion.STATISTICALLY_SUPPORTED_UNDER_ASSUMPTIONS
        else:
            conclusion = EvidenceConclusion.INCONCLUSIVE
        corrected_results.append(
            replace(
                result,
                adjusted_p_value=adjusted_p_value,
                conclusion=conclusion,
                family_correction_applied=True,
            )
        )

    partition = next(iter(partitions))
    return FamilyValidationResult(
        family=normalized_family,
        partition=partition,
        members=tuple(corrected_results),
    )

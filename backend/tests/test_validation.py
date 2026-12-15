from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from stratforge_research import (
    Alternative,
    ChronologicalPartitionPlan,
    EvidenceConclusion,
    EvidenceQuality,
    EvidenceWarning,
    HypothesisFamily,
    HypothesisKey,
    HypothesisValidationError,
    InferenceMethod,
    InferencePlan,
    MeanHypothesis,
    MultipleTestingMethod,
    PartitionName,
    QualificationStatus,
    SampleSelectionRule,
    SelectionOperator,
    ValidationLimitError,
    ValidationLimits,
    call,
    column,
    correct_hypothesis_family,
    expression_fingerprint,
    expression_to_json,
    forward_simple_returns,
    prepare_validation_samples,
    selection_rule_fingerprint,
    validate_mean_hypothesis,
    validate_mean_hypothesis_spec,
)


def series(values: list[float], *, name: str = "value") -> pd.Series:
    return pd.Series(
        values,
        index=pd.date_range(
            "2024-01-01 21:00:00",
            periods=len(values),
            freq="D",
            tz="UTC",
            name="bar_end",
        ),
        name=name,
        dtype="float64",
    )


def hypothesis(
    *,
    hypothesis_id: str = "mean-effect",
    revision: int = 1,
    family_id: str = "family-a",
    selection_rule: SampleSelectionRule | None = None,
    horizon: int = 1,
    method: InferenceMethod = InferenceMethod.IID_T,
    hac_lag: int | None = None,
    minimum_observations: int = 2,
    alternative: Alternative = Alternative.TWO_SIDED,
) -> MeanHypothesis:
    expression = column("close")
    return MeanHypothesis(
        hypothesis_id=hypothesis_id,
        revision=revision,
        family_id=family_id,
        description="Mean forward return differs from the frozen null.",
        feature_expression_json=expression_to_json(expression),
        feature_fingerprint=expression_fingerprint(expression),
        selection_rule=selection_rule
        or SampleSelectionRule(SelectionOperator.ALL_VALID),
        outcome_kind="simple",  # direct construction is normalized and validated
        outcome_horizon=horizon,
        null_mean=0.0,
        alternative=alternative,
        alpha=0.05,
        confidence_level=0.95,
        minimum_observations=minimum_observations,
        inference_plan=InferencePlan(method, hac_lag),
        theoretical_rationale="A frozen test rationale, not proof of a mechanism.",
        source_ids=("source-1",),
    )


def plan(index: pd.DatetimeIndex) -> ChronologicalPartitionPlan:
    return ChronologicalPartitionPlan(
        discovery_start=index[0],
        validation_start=index[2],
        holdout_start=index[7],
        holdout_end=index[-1] + pd.Timedelta(days=1),
    )


def custom_outcomes(values: list[float], *, horizon: int = 1):
    prices = series([100.0 + value for value in range(len(values))], name="close")
    base = forward_simple_returns(prices, horizon=horizon)
    custom_values = series(values, name=base.values.name)
    return replace(base, values=custom_values)


def prepared_sample(
    spec: MeanHypothesis,
    outcome_values: list[float],
    *,
    feature_values: list[float] | None = None,
):
    feature = series(
        feature_values or [1.0] * len(outcome_values),
        name="feature",
    )
    outcomes = custom_outcomes(outcome_values, horizon=spec.outcome_horizon)
    samples = prepare_validation_samples(
        spec,
        feature,
        outcomes,
        plan(feature.index),
        evaluated_feature_fingerprint=spec.feature_fingerprint,
    )
    return samples


def test_chronological_partitions_purge_outcomes_crossing_exclusive_boundaries() -> None:
    feature = series([1.0] * 10, name="feature")
    outcomes = forward_simple_returns(
        series([100.0 + value for value in range(10)], name="close"),
        horizon=2,
    )
    spec = hypothesis(horizon=2, method=InferenceMethod.HAC, hac_lag=1)
    partition_plan = ChronologicalPartitionPlan(
        discovery_start=feature.index[0],
        validation_start=feature.index[4],
        holdout_start=feature.index[7],
        holdout_end=feature.index[-1] + pd.Timedelta(days=1),
    )

    result = prepare_validation_samples(
        spec,
        feature,
        outcomes,
        partition_plan,
        evaluated_feature_fingerprint=spec.feature_fingerprint,
    )

    assert result.discovery.counts.candidate_starts == 4
    assert result.discovery.counts.valid_values == 2
    assert result.discovery.counts.purged_boundary_crossings == 2
    assert result.validation.counts.candidate_starts == 3
    assert result.validation.counts.valid_values == 1
    assert result.validation.counts.purged_boundary_crossings == 2
    assert result.holdout.counts.valid_values == 1
    assert result.holdout.counts.missing_end_timestamps == 2
    assert result.discovery.values.notna().tolist() == [True, True, False, False]


def test_partition_samples_preserve_every_original_position() -> None:
    spec = hypothesis(
        selection_rule=SampleSelectionRule(SelectionOperator.GREATER_THAN, 0.5),
        method=InferenceMethod.HAC,
        hac_lag=1,
    )
    samples = prepared_sample(
        spec,
        [np.nan, np.nan, 1.0, 2.0, 3.0, 4.0, 5.0, np.nan, np.nan, np.nan],
        feature_values=[1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0],
    )

    validation = samples.validation

    assert len(validation.values) == validation.counts.candidate_starts == 5
    assert validation.values.tolist()[:4:2] == [1.0, 3.0]
    assert np.isnan(validation.values.iloc[1])
    assert np.isnan(validation.values.iloc[3])
    assert np.isnan(validation.values.iloc[4])  # crossing boundary, not compressed away


def test_hypothesis_spec_binds_canonical_feature_rule_outcome_and_revision() -> None:
    spec = hypothesis(
        revision=3,
        selection_rule=SampleSelectionRule(
            SelectionOperator.GREATER_THAN_OR_EQUAL,
            1.5,
        ),
        horizon=2,
        method=InferenceMethod.HAC,
        hac_lag=1,
    )

    normalized = validate_mean_hypothesis_spec(spec)

    assert normalized.revision == 3
    assert normalized.feature_fingerprint == expression_fingerprint(column("close"))
    assert normalized.selection_rule.threshold == 1.5
    assert normalized.outcome_horizon == 2
    assert selection_rule_fingerprint(normalized.selection_rule) == selection_rule_fingerprint(
        spec.selection_rule
    )


def test_feature_expression_and_fingerprint_must_be_consistent() -> None:
    spec = hypothesis()
    other = call("lag", column("close"))

    with pytest.raises(HypothesisValidationError, match="feature_fingerprint"):
        validate_mean_hypothesis_spec(
            replace(spec, feature_fingerprint=expression_fingerprint(other))
        )
    with pytest.raises(HypothesisValidationError, match="canonical"):
        validate_mean_hypothesis_spec(
            replace(spec, feature_expression_json="  " + spec.feature_expression_json)
        )


def test_preparation_rejects_mismatched_feature_and_outcome_metadata() -> None:
    spec = hypothesis()
    feature = series([1.0] * 10, name="feature")
    outcomes = forward_simple_returns(series([100.0 + x for x in range(10)]))

    with pytest.raises(HypothesisValidationError, match="evaluated_feature_fingerprint"):
        prepare_validation_samples(
            spec,
            feature,
            outcomes,
            plan(feature.index),
            evaluated_feature_fingerprint="wrong",
        )
    with pytest.raises(HypothesisValidationError, match="outcome horizon"):
        prepare_validation_samples(
            replace(spec, outcome_horizon=2),
            feature,
            outcomes,
            plan(feature.index),
            evaluated_feature_fingerprint=spec.feature_fingerprint,
        )


def test_iid_mean_effect_matches_independent_calculation() -> None:
    spec = hypothesis(minimum_observations=4)
    samples = prepared_sample(
        spec,
        [np.nan, np.nan, 1.0, 2.0, 3.0, 4.0, 999.0, np.nan, np.nan, np.nan],
    )

    result = validate_mean_hypothesis(spec, samples.validation)

    assert result.effect.sample_mean == 2.5
    assert result.effect.raw_effect == 2.5
    assert result.effect.sample_standard_deviation == pytest.approx(np.sqrt(5.0 / 3.0))
    assert result.effect.standardized_effect == pytest.approx(2.5 / np.sqrt(5.0 / 3.0))
    assert result.standard_error == pytest.approx(np.sqrt(5.0 / 3.0) / 2.0)
    assert result.test_statistic == pytest.approx(3.872983346207417)
    assert result.degrees_of_freedom == 3
    assert result.raw_p_value == pytest.approx(0.030466291662170977)
    assert result.confidence_interval.lower == pytest.approx(0.445739743239121)
    assert result.confidence_interval.upper == pytest.approx(4.5542602567608785)
    assert result.confidence_interval.marginal is True
    assert result.adjusted_p_value is None
    assert result.conclusion is EvidenceConclusion.AWAITING_FAMILY_CORRECTION
    assert result.family_correction_applied is False


def test_hac_mean_standard_error_matches_newey_west_example() -> None:
    spec = hypothesis(
        method=InferenceMethod.HAC,
        hac_lag=1,
        minimum_observations=4,
    )
    samples = prepared_sample(
        spec,
        [np.nan, np.nan, 1.0, 2.0, 3.0, 4.0, 999.0, np.nan, np.nan, np.nan],
    )

    result = validate_mean_hypothesis(spec, samples.validation)

    assert result.effect.sample_mean == 2.5
    assert result.standard_error == pytest.approx(0.625)
    assert result.test_statistic == pytest.approx(4.0)
    assert result.degrees_of_freedom is None
    assert result.raw_p_value == pytest.approx(6.334248366623973e-05)
    assert result.confidence_interval.lower == pytest.approx(1.2750225096459454)
    assert result.confidence_interval.upper == pytest.approx(3.7249774903540546)
    assert result.conclusion is EvidenceConclusion.AWAITING_FAMILY_CORRECTION


def test_sparse_conditional_hac_uses_original_grid_instead_of_compressing() -> None:
    spec = hypothesis(
        selection_rule=SampleSelectionRule(SelectionOperator.GREATER_THAN, 0.5),
        method=InferenceMethod.HAC,
        hac_lag=1,
        minimum_observations=2,
    )
    samples = prepared_sample(
        spec,
        [np.nan, np.nan, 1.0, 2.0, 3.0, 4.0, 999.0, np.nan, np.nan, np.nan],
        feature_values=[1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0],
    )

    result = validate_mean_hypothesis(spec, samples.validation)

    assert result.effect.sample_mean == 2.0
    # Positions containing 1 and 3 are separated by a grid gap. Their lag-one
    # covariance is therefore zero; compressing them would incorrectly give 0.5.
    assert result.standard_error == pytest.approx(np.sqrt(2.0) / 2.0)
    assert EvidenceWarning.SPARSE_CONDITIONAL_SAMPLE in result.warnings


def test_discovery_partition_cannot_produce_confirmatory_result() -> None:
    spec = hypothesis()
    samples = prepared_sample(
        spec,
        [1.0, 2.0, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan],
    )

    with pytest.raises(HypothesisValidationError, match="discovery"):
        validate_mean_hypothesis(spec, samples.discovery)


def test_insufficient_observations_prevent_statistical_qualification() -> None:
    spec = hypothesis(minimum_observations=5)
    samples = prepared_sample(
        spec,
        [np.nan, np.nan, 1.0, 2.0, 3.0, 4.0, 999.0, np.nan, np.nan, np.nan],
    )

    result = validate_mean_hypothesis(spec, samples.validation)

    assert result.raw_p_value is not None
    assert result.evidence_quality is EvidenceQuality.INSUFFICIENT
    assert result.conclusion is EvidenceConclusion.INSUFFICIENT_EVIDENCE_QUALITY
    assert EvidenceWarning.BELOW_MINIMUM_OBSERVATIONS in result.warnings


def test_zero_variance_has_effect_but_undefined_inference() -> None:
    spec = hypothesis(minimum_observations=4)
    samples = prepared_sample(
        spec,
        [np.nan, np.nan, 2.0, 2.0, 2.0, 2.0, 999.0, np.nan, np.nan, np.nan],
    )

    result = validate_mean_hypothesis(spec, samples.validation)

    assert result.effect.sample_mean == 2.0
    assert result.effect.raw_effect == 2.0
    assert result.effect.sample_standard_deviation == 0.0
    assert result.effect.standardized_effect is None
    assert result.standard_error is None
    assert result.raw_p_value is None
    assert EvidenceWarning.ZERO_VARIANCE in result.warnings
    assert result.conclusion is EvidenceConclusion.INSUFFICIENT_EVIDENCE_QUALITY


def test_numerical_overflow_is_reported_as_undefined_inference() -> None:
    maximum = np.finfo("float64").max
    spec = hypothesis(minimum_observations=4)
    samples = prepared_sample(
        spec,
        [np.nan, np.nan, maximum, -maximum, maximum, -maximum, 1.0, np.nan, np.nan, np.nan],
    )

    result = validate_mean_hypothesis(spec, samples.validation)

    assert result.effect.sample_mean == pytest.approx(0.0)
    assert result.effect.sample_standard_deviation is None
    assert result.standard_error is None
    assert EvidenceWarning.NUMERICAL_OVERFLOW in result.warnings
    assert result.conclusion is EvidenceConclusion.INSUFFICIENT_EVIDENCE_QUALITY


def test_iid_inference_on_overlapping_outcomes_is_quality_insufficient() -> None:
    spec = hypothesis(horizon=2, method=InferenceMethod.IID_T, minimum_observations=2)
    feature = series([1.0] * 10, name="feature")
    outcomes = forward_simple_returns(series([100.0 + x for x in range(10)]), horizon=2)
    samples = prepare_validation_samples(
        spec,
        feature,
        outcomes,
        plan(feature.index),
        evaluated_feature_fingerprint=spec.feature_fingerprint,
    )

    result = validate_mean_hypothesis(spec, samples.validation)

    assert EvidenceWarning.IID_WITH_OVERLAPPING_OUTCOMES in result.warnings
    assert result.evidence_quality is EvidenceQuality.INSUFFICIENT
    assert result.conclusion is EvidenceConclusion.INSUFFICIENT_EVIDENCE_QUALITY


def test_hac_lag_below_mechanical_overlap_is_quality_insufficient() -> None:
    spec = hypothesis(horizon=3, method=InferenceMethod.HAC, hac_lag=1)
    feature = series([1.0] * 10, name="feature")
    outcomes = forward_simple_returns(series([100.0 + x for x in range(10)]), horizon=3)
    samples = prepare_validation_samples(
        spec,
        feature,
        outcomes,
        plan(feature.index),
        evaluated_feature_fingerprint=spec.feature_fingerprint,
    )

    result = validate_mean_hypothesis(spec, samples.validation)

    assert EvidenceWarning.HAC_LAG_BELOW_OVERLAP in result.warnings
    assert result.evidence_quality is EvidenceQuality.INSUFFICIENT


def test_hac_enforces_aggregate_pair_evaluation_limit() -> None:
    spec = hypothesis(method=InferenceMethod.HAC, hac_lag=1)
    samples = prepared_sample(
        spec,
        [np.nan, np.nan, 1.0, 2.0, 3.0, 4.0, 999.0, np.nan, np.nan, np.nan],
    )

    with pytest.raises(ValidationLimitError, match="max_hac_pair_evaluations"):
        validate_mean_hypothesis(
            spec,
            samples.validation,
            limits=ValidationLimits(max_hac_pair_evaluations=9),
        )


def test_sample_metadata_is_revalidated_against_hypothesis() -> None:
    spec = hypothesis()
    samples = prepared_sample(
        spec,
        [np.nan, np.nan, 1.0, 2.0, 3.0, 4.0, 999.0, np.nan, np.nan, np.nan],
    )

    with pytest.raises(HypothesisValidationError, match="revision"):
        validate_mean_hypothesis(
            replace(spec, revision=2),
            samples.validation,
        )
    with pytest.raises(HypothesisValidationError, match="selection rule"):
        validate_mean_hypothesis(
            spec,
            replace(samples.validation, selection_rule_fingerprint="wrong"),
        )
    mutated_selection = samples.validation.selected.copy()
    mutated_selection.iloc[0] = False
    with pytest.raises(HypothesisValidationError, match="selection count"):
        validate_mean_hypothesis(
            spec,
            replace(samples.validation, selected=mutated_selection),
        )


def test_raw_result_cannot_claim_support_before_family_correction() -> None:
    spec = hypothesis(minimum_observations=4)
    result = validate_mean_hypothesis(
        spec,
        prepared_sample(
            spec,
            [np.nan, np.nan, 1.0, 2.0, 3.0, 4.0, 999.0, np.nan, np.nan, np.nan],
        ).validation,
    )

    assert result.raw_p_value < 0.05
    assert result.conclusion is EvidenceConclusion.AWAITING_FAMILY_CORRECTION
    assert result.adjusted_p_value is None


def test_singleton_family_correction_can_finalize_statistical_support() -> None:
    spec = hypothesis(minimum_observations=4)
    raw = validate_mean_hypothesis(
        spec,
        prepared_sample(
            spec,
            [np.nan, np.nan, 1.0, 2.0, 3.0, 4.0, 999.0, np.nan, np.nan, np.nan],
        ).validation,
    )
    family = HypothesisFamily(
        family_id=spec.family_id,
        planned_hypotheses=(HypothesisKey(spec.hypothesis_id, spec.revision),),
        method=MultipleTestingMethod.HOLM,
        alpha=0.05,
    )

    corrected = correct_hypothesis_family(family, (raw,)).members[0]

    assert corrected.adjusted_p_value == raw.raw_p_value
    assert corrected.family_correction_applied is True
    assert (
        corrected.conclusion
        is EvidenceConclusion.STATISTICALLY_SUPPORTED_UNDER_ASSUMPTIONS
    )
    assert corrected.economic_relevance is QualificationStatus.NOT_EVALUATED
    assert corrected.theoretical_plausibility is QualificationStatus.NOT_EVALUATED
    assert corrected.user_specific_suitability is QualificationStatus.NOT_EVALUATED


@pytest.mark.parametrize(
    ("method", "expected"),
    [
        (MultipleTestingMethod.BONFERRONI, [0.03, 0.12, 0.09]),
        (MultipleTestingMethod.HOLM, [0.03, 0.06, 0.06]),
    ],
)
def test_family_corrections_match_independent_expected_values(
    method: MultipleTestingMethod,
    expected: list[float],
) -> None:
    base_spec = hypothesis(minimum_observations=4)
    base = validate_mean_hypothesis(
        base_spec,
        prepared_sample(
            base_spec,
            [np.nan, np.nan, 1.0, 2.0, 3.0, 4.0, 999.0, np.nan, np.nan, np.nan],
        ).validation,
    )
    specs = tuple(
        replace(base_spec, hypothesis_id=f"h{index}") for index in range(1, 4)
    )
    results = tuple(
        replace(base, hypothesis=spec, raw_p_value=p_value)
        for spec, p_value in zip(specs, (0.01, 0.04, 0.03), strict=True)
    )
    family = HypothesisFamily(
        family_id="family-a",
        planned_hypotheses=tuple(
            HypothesisKey(spec.hypothesis_id, spec.revision) for spec in specs
        ),
        method=method,
        alpha=0.05,
    )

    corrected = correct_hypothesis_family(family, results)

    assert [member.adjusted_p_value for member in corrected.members] == pytest.approx(
        expected
    )


def test_insufficient_family_member_is_retained_conservatively() -> None:
    sufficient_spec = hypothesis(hypothesis_id="sufficient", minimum_observations=4)
    insufficient_spec = hypothesis(hypothesis_id="insufficient", minimum_observations=5)
    samples = prepared_sample(
        sufficient_spec,
        [np.nan, np.nan, 1.0, 2.0, 3.0, 4.0, 999.0, np.nan, np.nan, np.nan],
    )
    sufficient = replace(
        validate_mean_hypothesis(sufficient_spec, samples.validation),
        raw_p_value=0.01,
    )
    insufficient_sample = replace(
        samples.validation,
        hypothesis_key=HypothesisKey("insufficient", 1),
    )
    insufficient = validate_mean_hypothesis(insufficient_spec, insufficient_sample)
    family = HypothesisFamily(
        "family-a",
        (HypothesisKey("sufficient", 1), HypothesisKey("insufficient", 1)),
        MultipleTestingMethod.BONFERRONI,
        0.05,
    )

    corrected = correct_hypothesis_family(family, (sufficient, insufficient))

    assert corrected.members[0].adjusted_p_value == pytest.approx(0.02)
    assert corrected.members[1].adjusted_p_value == 1.0
    assert (
        corrected.members[1].conclusion
        is EvidenceConclusion.INSUFFICIENT_EVIDENCE_QUALITY
    )


def test_family_correction_requires_every_predeclared_member_exactly_once() -> None:
    spec = hypothesis()
    raw = validate_mean_hypothesis(
        spec,
        prepared_sample(
            spec,
            [np.nan, np.nan, 1.0, 2.0, 3.0, 4.0, 999.0, np.nan, np.nan, np.nan],
        ).validation,
    )
    family = HypothesisFamily(
        "family-a",
        (HypothesisKey("mean-effect", 1), HypothesisKey("missing", 1)),
        MultipleTestingMethod.HOLM,
        0.05,
    )

    with pytest.raises(HypothesisValidationError, match="every planned"):
        correct_hypothesis_family(family, (raw,))


def test_family_correction_rejects_premature_or_already_corrected_results() -> None:
    spec = hypothesis()
    raw = validate_mean_hypothesis(
        spec,
        prepared_sample(
            spec,
            [np.nan, np.nan, 1.0, 2.0, 3.0, 4.0, 999.0, np.nan, np.nan, np.nan],
        ).validation,
    )
    family = HypothesisFamily(
        "family-a",
        (HypothesisKey("mean-effect", 1),),
        MultipleTestingMethod.HOLM,
        0.05,
    )

    with pytest.raises(HypothesisValidationError, match="final statistical conclusion"):
        correct_hypothesis_family(
            family,
            (
                replace(
                    raw,
                    conclusion=EvidenceConclusion.STATISTICALLY_SUPPORTED_UNDER_ASSUMPTIONS,
                ),
            ),
        )


def test_holdout_warning_documents_external_isolation_requirement() -> None:
    spec = hypothesis(method=InferenceMethod.HAC, hac_lag=0, minimum_observations=2)
    samples = prepared_sample(
        spec,
        [np.nan, np.nan, 1.0, 2.0, 3.0, 4.0, np.nan, 5.0, 6.0, np.nan],
    )

    result = validate_mean_hypothesis(spec, samples.holdout)

    assert (
        EvidenceWarning.HOLDOUT_ISOLATION_REQUIRES_EXTERNAL_ENFORCEMENT
        in result.warnings
    )

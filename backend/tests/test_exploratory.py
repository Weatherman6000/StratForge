from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_series_equal

from stratforge_research import (
    CorrelationMethod,
    DuplicateQuantileBoundaries,
    ExploratoryAnalysisError,
    ExploratoryStatus,
    OutcomeValidationError,
    QuantileBoundarySample,
    StatisticalLimitError,
    StatisticalLimits,
    analyze_quantile_outcomes,
    autocorrelations,
    conditional_distribution,
    conditional_expectation,
    conditional_probability,
    correlation,
    descriptive_statistics,
    forward_simple_returns,
    quantile_groups,
)


def series(values: list[object], *, name: str = "value", dtype: str = "float64") -> pd.Series:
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
        dtype=dtype,
    )


def test_descriptive_statistics_match_independent_sample_calculations() -> None:
    values = series([1.0, 2.0, 3.0, 4.0])

    result = descriptive_statistics(values, quantiles=(0.25, 0.5, 0.75))

    assert result.counts.total == 4
    assert result.counts.valid == 4
    assert result.counts.missing == 0
    assert result.mean == 2.5
    assert result.median == 2.5
    assert result.variance == pytest.approx(5.0 / 3.0)
    assert result.standard_deviation == pytest.approx(np.sqrt(5.0 / 3.0))
    assert result.skewness == pytest.approx(0.0, abs=1e-15)
    assert result.excess_kurtosis == pytest.approx(-1.2)
    assert [(item.probability, item.value) for item in result.quantiles] == [
        (0.25, 1.75),
        (0.5, 2.5),
        (0.75, 3.25),
    ]
    assert result.status is ExploratoryStatus.EXPLORATORY


def test_descriptive_statistics_report_missing_and_insufficient_samples() -> None:
    result = descriptive_statistics(series([1.0, np.nan]))

    assert result.counts.total == 2
    assert result.counts.valid == 1
    assert result.counts.missing == 1
    assert result.mean == 1.0
    assert result.median == 1.0
    assert result.variance is None
    assert result.standard_deviation is None
    assert result.skewness is None
    assert result.excess_kurtosis is None


def test_empty_and_constant_samples_have_explicit_undefined_statistics() -> None:
    empty = descriptive_statistics(series([]))
    constant = descriptive_statistics(series([2.0, 2.0, 2.0, 2.0]))

    assert empty.mean is None
    assert all(item.value is None for item in empty.quantiles)
    assert constant.variance == 0.0
    assert constant.standard_deviation == 0.0
    assert constant.skewness is None
    assert constant.excess_kurtosis is None


def test_pearson_and_spearman_match_independent_values() -> None:
    pearson = correlation(series([1.0, 2.0, 3.0]), series([2.0, 4.0, 6.0]))
    spearman = correlation(
        series([1.0, 2.0, 3.0, 4.0]),
        series([10.0, 30.0, 20.0, 40.0]),
        method=CorrelationMethod.SPEARMAN,
    )

    assert pearson.coefficient == pytest.approx(1.0)
    assert pearson.counts.valid_pairs == 3
    assert spearman.coefficient == pytest.approx(0.8)
    assert spearman.method is CorrelationMethod.SPEARMAN


def test_correlation_uses_pairwise_complete_observations() -> None:
    left = series([1.0, np.nan, 3.0, 4.0])
    right = series([2.0, 5.0, 6.0, np.nan])

    result = correlation(left, right)

    assert result.coefficient == pytest.approx(1.0)
    assert result.counts.aligned == 4
    assert result.counts.valid_pairs == 2
    assert result.counts.excluded_pairs == 2


def test_constant_or_insufficient_correlation_is_undefined() -> None:
    constant = correlation(series([1.0, 1.0]), series([2.0, 3.0]))
    insufficient = correlation(series([1.0, np.nan]), series([2.0, 3.0]))

    assert constant.coefficient is None
    assert insufficient.coefficient is None
    assert insufficient.counts.valid_pairs == 1


def test_correlation_requires_exact_timestamp_alignment() -> None:
    left = series([1.0, 2.0])
    right = series([2.0, 3.0])
    right.index = right.index + pd.Timedelta(days=1)

    with pytest.raises(ExploratoryAnalysisError, match="indexes must match exactly"):
        correlation(left, right)


def test_autocorrelations_use_observation_lags_and_report_counts() -> None:
    results = autocorrelations(series([1.0, 2.0, 3.0, 4.0]), lags=(1, 4))

    assert results[0].lag == 1
    assert results[0].coefficient == pytest.approx(1.0)
    assert results[0].counts.aligned == 3
    assert results[0].counts.valid_pairs == 3
    assert results[1].lag == 4
    assert results[1].coefficient is None
    assert results[1].counts.aligned == 0


def test_autocorrelation_enforces_aggregate_pair_budget() -> None:
    values = series([float(value) for value in range(10)])

    with pytest.raises(StatisticalLimitError, match="max_pair_evaluations"):
        autocorrelations(
            values,
            lags=(1, 2, 3),
            limits=StatisticalLimits(max_pair_evaluations=29),
        )


def test_conditional_probability_excludes_missing_conditions_and_events() -> None:
    event = series([True, pd.NA, False, True], dtype="boolean")
    given = series([True, True, True, pd.NA], dtype="boolean")

    result = conditional_probability(event, given)

    assert result.probability == 0.5
    assert result.total_count == 4
    assert result.condition_true_count == 3
    assert result.valid_event_count == 2
    assert result.event_true_count == 1


def test_conditional_probability_with_no_eligible_events_is_undefined() -> None:
    event = series([pd.NA, False], dtype="boolean")
    given = series([True, False], dtype="boolean")

    result = conditional_probability(event, given)

    assert result.probability is None
    assert result.condition_true_count == 1
    assert result.valid_event_count == 0


def test_conditional_expectation_and_distribution_match_independent_values() -> None:
    values = series([0.1, -0.2, 0.3])
    given = series([False, True, True], dtype="boolean")

    expectation = conditional_expectation(values, given)
    distribution = conditional_distribution(
        values,
        given,
        quantiles=(0.5,),
    )

    assert expectation.expectation == pytest.approx(0.05)
    assert expectation.condition_true_count == 2
    assert expectation.valid_value_count == 2
    assert distribution.condition_true_count == 2
    assert distribution.statistics.mean == pytest.approx(0.05)
    assert distribution.statistics.quantiles[0].value == pytest.approx(0.05)


def test_quantile_groups_use_all_valid_features_and_are_retrospective() -> None:
    feature = series([1.0, 2.0, 3.0, 4.0, 5.0])

    result = quantile_groups(feature, groups=2)

    assert result.actual_groups == 2
    assert result.valid_feature_count == 5
    assert result.bins[0].upper_bound == 3.0
    assert result.boundaries_from is QuantileBoundarySample.ALL_VALID_FEATURES
    assert result.retrospective is True
    assert result.status is ExploratoryStatus.EXPLORATORY
    assert_series_equal(
        result.assignments,
        pd.Series(
            [1, 1, 1, 2, 2],
            index=feature.index,
            dtype="Int64",
            name="quantile_group",
        ),
    )


def test_quantile_outcomes_include_eligible_unconditional_comparison() -> None:
    feature = series([1.0, 2.0, 3.0, 4.0, np.nan])
    prices = series([100.0, 110.0, 99.0, 108.0, 151.2])
    outcomes = forward_simple_returns(prices)

    result = analyze_quantile_outcomes(
        feature,
        outcomes,
        groups=2,
        quantiles=(0.5,),
    )

    expected_outcomes = [0.1, -0.1, 108.0 / 99.0 - 1.0, 0.4]
    assert result.unconditional_outcome_statistics.counts.total == 4
    assert result.unconditional_outcome_statistics.counts.valid == 4
    assert result.unconditional_outcome_statistics.mean == pytest.approx(
        sum(expected_outcomes) / 4.0
    )
    assert result.groups[0].feature_count == 2
    assert result.groups[0].valid_outcome_count == 2
    assert result.groups[0].outcome_statistics.mean == pytest.approx(0.0)
    assert result.groups[0].positive_outcome_probability == 0.5
    assert result.groups[1].outcome_statistics.mean == pytest.approx(
        (expected_outcomes[2] + expected_outcomes[3]) / 2.0
    )
    assert result.groups[1].positive_outcome_probability == 1.0
    assert result.status is ExploratoryStatus.EXPLORATORY


def test_quantile_boundaries_include_features_without_valid_outcomes() -> None:
    feature = series([1.0, 2.0, 3.0, 4.0, 5.0])
    outcomes = forward_simple_returns(series([100.0, 101.0, 102.0, 103.0, 104.0]))

    result = analyze_quantile_outcomes(feature, outcomes, groups=2, quantiles=(0.5,))

    assert result.groups[0].bin.upper_bound == 3.0
    assert result.feature_valid_count == 5
    assert result.valid_feature_outcome_pairs == 4
    assert result.unconditional_outcome_statistics.counts.total == 5
    assert result.unconditional_outcome_statistics.counts.valid == 4


def test_quantile_analysis_represents_group_with_no_valid_outcomes() -> None:
    feature = series([1.0, 2.0, 3.0, 4.0])
    outcomes = forward_simple_returns(
        series([100.0, 110.0, 120.0, 130.0]),
        horizon=2,
    )

    result = analyze_quantile_outcomes(feature, outcomes, groups=2, quantiles=(0.5,))

    upper_group = result.groups[1]
    assert upper_group.feature_count == 2
    assert upper_group.valid_outcome_count == 0
    assert upper_group.positive_outcome_probability is None
    assert upper_group.outcome_statistics.mean is None


def test_constant_features_are_rejected_for_both_duplicate_policies() -> None:
    feature = series([2.0, 2.0, 2.0, 2.0])

    for policy in (
        DuplicateQuantileBoundaries.RAISE,
        DuplicateQuantileBoundaries.DROP,
    ):
        with pytest.raises(ExploratoryAnalysisError, match="constant"):
            quantile_groups(feature, duplicate_edges=policy)


def test_duplicate_quantile_boundaries_require_explicit_drop_policy() -> None:
    feature = series([1.0, 1.0, 1.0, 2.0, 3.0, 4.0])

    with pytest.raises(ExploratoryAnalysisError, match="quantile grouping failed"):
        quantile_groups(feature, groups=4)

    dropped = quantile_groups(feature, groups=4, duplicate_edges="drop")
    assert dropped.actual_groups < dropped.requested_groups
    assert sum(bin.observation_count for bin in dropped.bins) == 6


def test_quantile_grouping_retains_empty_bins_when_boundaries_are_distinct() -> None:
    result = quantile_groups(series([1.0, 2.0]), groups=5)

    assert result.actual_groups == 5
    assert any(bin.observation_count == 0 for bin in result.bins)


def test_quantile_analysis_enforces_result_budget() -> None:
    feature = series([1.0, 2.0, 3.0, 4.0])
    outcomes = forward_simple_returns(series([100.0, 101.0, 102.0, 103.0]))

    with pytest.raises(StatisticalLimitError, match="max_result_cells"):
        analyze_quantile_outcomes(
            feature,
            outcomes,
            groups=2,
            quantiles=(0.25, 0.5, 0.75),
            limits=StatisticalLimits(max_result_cells=20),
        )


def test_quantile_grouping_enforces_result_budget_before_grouping() -> None:
    with pytest.raises(StatisticalLimitError, match="max_result_cells"):
        quantile_groups(
            series([1.0, 2.0, 3.0, 4.0]),
            groups=4,
            limits=StatisticalLimits(max_result_cells=23),
        )


def test_mutated_forward_outcomes_are_revalidated_by_exploratory_consumers() -> None:
    outcomes = forward_simple_returns(series([100.0, 101.0, 102.0]))
    outcomes.values.iloc[0] = np.inf

    with pytest.raises(OutcomeValidationError):
        conditional_distribution(
            outcomes,
            series([True, True, True], dtype="boolean"),
        )


def test_exploratory_functions_preserve_inputs() -> None:
    values = series([1.0, 2.0, 3.0, 4.0])
    original = values.copy(deep=True)

    descriptive_statistics(values)
    autocorrelations(values, lags=(1, 2))
    quantile_groups(values, groups=2)

    assert_series_equal(values, original)


def test_results_do_not_claim_statistical_validation() -> None:
    result = correlation(series([1.0, 2.0]), series([2.0, 4.0]))

    assert result.status is ExploratoryStatus.EXPLORATORY
    assert not hasattr(result, "p_value")
    assert not hasattr(result, "significant")

from dataclasses import replace
import hashlib
import json

import numpy as np
import pytest

from stratforge_research import (
    AllOf,
    AnyOf,
    ComparisonOperator,
    CrossCondition,
    CrossDirection,
    FeatureComparison,
    IntrabarConflictPolicy,
    LongOnlyStrategy,
    Not,
    PositionComparison,
    PositionMetric,
    RiskExitRules,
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
    not_,
    position_compare,
    strategy_fingerprint,
    strategy_from_dict,
    strategy_from_json,
    strategy_to_dict,
    strategy_to_json,
    validate_condition,
    validate_market_condition,
    validate_strategy,
)


def entry_rule():
    return compare(column("close"), ComparisonOperator.GREATER_THAN, constant(100))


def exit_rule():
    return compare(column("close"), ComparisonOperator.LESS_THAN, constant(90))


def strategy(**changes: object) -> LongOnlyStrategy:
    base = LongOnlyStrategy(
        strategy_id="trend-001",
        revision=1,
        entry_condition=entry_rule(),
        exit_condition=exit_rule(),
        risk_exits=RiskExitRules(stop_loss_fraction=0.05),
        description="Close-based example",
        metadata=(("hypothesis", "H-7"),),
    )
    return replace(base, **changes)


def limits(**changes: object) -> StrategyLimits:
    return replace(StrategyLimits(), **changes)


def test_helpers_build_recursive_market_condition_trees() -> None:
    above = compare(column("close"), "greater_than", constant(100))
    volume = compare(column("volume"), "greater_than_or_equal", constant(1_000))
    crossed = crossover(column("close"), call("rolling_mean", column("close"), window=2))

    condition = all_of(above, any_of(volume, not_(crossed)))

    assert isinstance(condition, AllOf)
    assert isinstance(condition.conditions[1], AnyOf)
    assert isinstance(condition.conditions[1].conditions[1], Not)
    assert crossunder(column("close"), constant(100)).direction is CrossDirection.CROSSUNDER


def test_direct_dataclasses_are_canonicalized() -> None:
    direct = FeatureComparison(
        call("lag", column("close")),
        "greater_than",  # type: ignore[arg-type]
        constant(0),
    )
    normalized = validate_market_condition(direct)

    assert normalized.operator is ComparisonOperator.GREATER_THAN
    assert normalized.left.parameters == (("periods", 1),)


def test_position_conditions_are_allowed_in_exit_tree() -> None:
    held = position_compare("bars_held", "greater_than_or_equal", 5)
    combined = all_of(exit_rule(), held)
    result = validate_strategy(strategy(exit_condition=combined))

    assert isinstance(result.exit_condition, AllOf)
    assert isinstance(result.exit_condition.conditions[1], PositionComparison)
    assert result.exit_condition.conditions[1].value == 5.0


@pytest.mark.parametrize(
    "entry",
    [
        PositionComparison(PositionMetric.BARS_HELD, ComparisonOperator.GREATER_THAN, 2),
        Not(PositionComparison(PositionMetric.BARS_HELD, ComparisonOperator.GREATER_THAN, 2)),
        AllOf(
            (
                entry_rule(),
                AnyOf(
                    (
                        exit_rule(),
                        PositionComparison(
                            PositionMetric.UNREALIZED_RETURN_AT_CLOSE,
                            ComparisonOperator.LESS_THAN,
                            -0.1,
                        ),
                    )
                ),
            )
        ),
    ],
)
def test_position_conditions_are_recursively_rejected_from_entries(entry) -> None:
    with pytest.raises(StrategyValidationError, match="entry_condition"):
        validate_strategy(strategy(entry_condition=entry))

    with pytest.raises(StrategyValidationError, match="Position-dependent"):
        validate_market_condition(entry)


def test_position_bars_held_requires_non_negative_integer_threshold() -> None:
    with pytest.raises(StrategyValidationError, match="non-negative integer"):
        validate_condition(
            PositionComparison(
                PositionMetric.BARS_HELD,
                ComparisonOperator.GREATER_THAN,
                1.5,
            )
        )


def test_risk_exits_are_normalized_and_stop_first_is_default() -> None:
    result = validate_strategy(
        strategy(
            exit_condition=None,
            risk_exits=RiskExitRules(
                stop_loss_fraction=0.1,
                take_profit_fraction=0.25,
                maximum_holding_bars=10,
            ),
        )
    )

    assert result.risk_exits == RiskExitRules(
        stop_loss_fraction=0.1,
        take_profit_fraction=0.25,
        maximum_holding_bars=10,
        intrabar_conflict_policy=IntrabarConflictPolicy.STOP_FIRST,
    )


def test_alternative_intrabar_policy_is_explicit_and_serialized() -> None:
    candidate = strategy(
        risk_exits=RiskExitRules(
            stop_loss_fraction=0.05,
            take_profit_fraction=0.10,
            intrabar_conflict_policy=IntrabarConflictPolicy.ERROR,
        )
    )

    payload = strategy_to_dict(candidate)

    assert payload["strategy"]["risk_exits"]["intrabar_conflict_policy"] == "error"


@pytest.mark.parametrize(
    ("risk", "message"),
    [
        (RiskExitRules(stop_loss_fraction=0), "greater than zero"),
        (RiskExitRules(stop_loss_fraction=1.01), "must not exceed 1.0"),
        (RiskExitRules(take_profit_fraction=np.inf), "finite"),
        (RiskExitRules(maximum_holding_bars=0), "greater than zero"),
    ],
)
def test_invalid_risk_rules_are_rejected(risk, message: str) -> None:
    with pytest.raises(StrategyValidationError, match=message):
        validate_strategy(strategy(risk_exits=risk))


def test_strategy_requires_an_exit_mechanism() -> None:
    with pytest.raises(StrategyValidationError, match="exit mechanism"):
        validate_strategy(
            strategy(exit_condition=None, risk_exits=RiskExitRules())
        )


def test_strategy_serialization_round_trip_is_canonical() -> None:
    original = strategy(
        entry_condition=all_of(
            entry_rule(),
            crossover(column("close"), call("ema", column("close"), span=3)),
        ),
        exit_condition=any_of(
            exit_rule(),
            position_compare("bars_held", "greater_than_or_equal", 12),
        ),
        metadata=(("source", "synthetic"), ("hypothesis", "H-7")),
    )

    restored = strategy_from_json(strategy_to_json(original))

    assert restored == validate_strategy(original)
    assert strategy_to_json(restored) == strategy_to_json(original)


def test_serialized_defaults_are_explicit() -> None:
    payload = strategy_to_dict(strategy())
    risk = payload["strategy"]["risk_exits"]

    assert risk == {
        "stop_loss_fraction": 0.05,
        "take_profit_fraction": None,
        "maximum_holding_bars": None,
        "intrabar_conflict_policy": "stop_first",
    }
    assert payload["schema_version"] == 1
    assert payload["strategy"]["strategy_type"] == "single_asset_long_only"


def test_behavioral_fingerprint_excludes_provenance() -> None:
    original = strategy()
    changed_provenance = replace(
        original,
        strategy_id="another-id",
        revision=99,
        description="Different explanation",
        metadata=(("owner", "different"),),
    )

    assert strategy_fingerprint(original) == strategy_fingerprint(changed_provenance)
    assert strategy_to_json(original) != strategy_to_json(changed_provenance)


def test_fingerprint_matches_canonical_behavior_hash() -> None:
    candidate = validate_strategy(strategy())
    payload = strategy_to_dict(candidate)["strategy"]
    behavior = {
        "schema_version": 1,
        "strategy_type": payload["strategy_type"],
        "entry_condition": payload["entry_condition"],
        "exit_condition": payload["exit_condition"],
        "risk_exits": payload["risk_exits"],
    }
    canonical = json.dumps(behavior, sort_keys=True, separators=(",", ":"))

    assert strategy_fingerprint(candidate) == hashlib.sha256(
        canonical.encode("utf-8")
    ).hexdigest()


def test_fingerprint_identifies_structure_not_mathematical_equivalence() -> None:
    direct = strategy(entry_condition=entry_rule())
    redundant = strategy(entry_condition=all_of(entry_rule(), entry_rule()))

    assert strategy_fingerprint(direct) != strategy_fingerprint(redundant)


def test_behavior_changes_change_fingerprint() -> None:
    original = strategy()
    changed_stop = replace(
        original, risk_exits=RiskExitRules(stop_loss_fraction=0.06)
    )
    changed_policy = replace(
        original,
        risk_exits=RiskExitRules(
            stop_loss_fraction=0.05,
            intrabar_conflict_policy=IntrabarConflictPolicy.TAKE_PROFIT_FIRST,
        ),
    )

    assert strategy_fingerprint(original) != strategy_fingerprint(changed_stop)
    assert strategy_fingerprint(original) != strategy_fingerprint(changed_policy)


@pytest.mark.parametrize(
    "invalid",
    [
        FeatureComparison(column("close"), "bad", constant(1)),  # type: ignore[arg-type]
        CrossCondition(column("close"), constant(1), "bad"),  # type: ignore[arg-type]
        AllOf((entry_rule(),)),
        AnyOf([entry_rule(), exit_rule()]),  # type: ignore[arg-type]
        PositionComparison(PositionMetric.BARS_HELD, ComparisonOperator.EQUAL, np.nan),
    ],
)
def test_invalid_direct_condition_dataclasses_are_rejected(invalid) -> None:
    with pytest.raises(StrategyValidationError):
        validate_condition(invalid)


def test_condition_cycle_is_rejected_before_recursive_normalization() -> None:
    cyclic = Not(entry_rule())
    object.__setattr__(cyclic, "condition", cyclic)

    with pytest.raises(StrategyValidationError, match="reference cycle"):
        validate_condition(cyclic)


def test_condition_depth_node_operand_and_feature_limits_are_enforced() -> None:
    deep = entry_rule()
    for _ in range(4):
        deep = Not(deep)
    with pytest.raises(StrategyValidationError, match="max_condition_depth"):
        validate_condition(deep, limits=limits(max_condition_depth=4))

    wide = AllOf((entry_rule(), exit_rule(), entry_rule()))
    with pytest.raises(StrategyValidationError, match="max_boolean_operands"):
        validate_condition(wide, limits=limits(max_boolean_operands=2))

    two_features = compare(column("close"), "greater_than", column("open"))
    with pytest.raises(StrategyValidationError, match="max_unique_features"):
        validate_condition(two_features, limits=limits(max_unique_features=1))


def test_maximum_holding_period_limit_is_enforced() -> None:
    with pytest.raises(StrategyValidationError, match="max_holding_bars"):
        validate_strategy(
            strategy(risk_exits=RiskExitRules(maximum_holding_bars=11)),
            limits=limits(max_holding_bars=10),
        )


def test_unknown_missing_and_duplicate_serialized_fields_are_rejected() -> None:
    payload = strategy_to_dict(strategy())
    payload["unexpected"] = True
    with pytest.raises(StrategyValidationError, match="fields do not match"):
        strategy_from_dict(payload)

    missing = strategy_to_dict(strategy())
    del missing["strategy"]["risk_exits"]
    with pytest.raises(StrategyValidationError, match="fields do not match"):
        strategy_from_dict(missing)

    duplicate = strategy_to_json(strategy()).replace(
        '"schema_version":1', '"schema_version":1,"schema_version":1', 1
    )
    with pytest.raises(StrategyValidationError, match="Duplicate JSON"):
        strategy_from_json(duplicate)


@pytest.mark.parametrize(
    "serialized",
    [
        "{",
        '{"schema_version":NaN,"strategy":{}}',
        '[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[0',
    ],
)
def test_malformed_json_is_reported_as_validation_error(serialized: str) -> None:
    with pytest.raises(StrategyValidationError):
        strategy_from_json(serialized)


def test_json_size_limit_is_checked_before_parsing() -> None:
    with pytest.raises(StrategyValidationError, match="max_json_bytes"):
        strategy_from_json(" " * 101, limits=limits(max_json_bytes=100))


def test_provenance_is_validated_and_metadata_is_sorted() -> None:
    normalized = validate_strategy(
        strategy(metadata=(("z", "last"), ("a", "first")))
    )
    assert normalized.metadata == (("a", "first"), ("z", "last"))

    with pytest.raises(StrategyValidationError, match="Duplicate metadata"):
        validate_strategy(strategy(metadata=(("a", "1"), ("a", "2"))))


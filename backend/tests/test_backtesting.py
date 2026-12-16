from dataclasses import replace
from datetime import datetime, timedelta, timezone

import exchange_calendars as xcals
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from stratforge_research import (
    IntrabarConflictPolicy,
    LongOnlyStrategy,
    MarketDataMetadata,
    PriceAdjustment,
    RiskExitRules,
    all_of,
    call,
    column,
    compare,
    constant,
    position_compare,
    validate_daily_ohlcv,
)
from stratforge_research.backtesting import (
    BacktestConfig,
    BacktestLimitError,
    BacktestLimits,
    BacktestValidationError,
    EquityFraction,
    ExecutionAssumptions,
    ExecutionReason,
    ExecutionStatus,
    FixedShares,
    ReferencePriceKind,
    SlippageModel,
    TradeStatus,
    TransactionFeeModel,
    backtest_config_fingerprint,
    backtest_config_from_json,
    backtest_config_to_json,
    market_data_fingerprint,
    run_backtest,
)


def market_data(
    session_dates: list[str],
    *,
    opens: list[float],
    highs: list[float] | None = None,
    lows: list[float] | None = None,
    closes: list[float],
    volumes: list[float] | None = None,
):
    count = len(session_dates)
    if not len(opens) == len(closes) == count:
        raise ValueError("dates, opens, and closes must have equal lengths")
    high_values = highs or [max(open_, close) * 1.01 for open_, close in zip(opens, closes)]
    low_values = lows or [min(open_, close) * 0.99 for open_, close in zip(opens, closes)]
    volume_values = volumes or [1_000.0] * count
    calendar = xcals.get_calendar("XNYS")
    labels = pd.DatetimeIndex(session_dates)
    bar_end = pd.DatetimeIndex(calendar.closes.reindex(labels).tolist(), name="bar_end")
    frame = pd.DataFrame(
        {
            "open": opens,
            "high": high_values,
            "low": low_values,
            "close": closes,
            "volume": volume_values,
        },
        index=bar_end,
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


def config_for(
    data,
    *,
    initial_capital: float = 1_000.0,
    sizing=FixedShares(1),
    fees: TransactionFeeModel = TransactionFeeModel(),
    slippage: SlippageModel = SlippageModel(),
    start_index: int = 0,
    end_after_index: int | None = None,
) -> BacktestConfig:
    end_index = len(data.frame) - 1 if end_after_index is None else end_after_index
    return BacktestConfig(
        evaluation_start=data.frame.index[start_index].to_pydatetime(),
        evaluation_end=(data.frame.index[end_index] + pd.Timedelta(seconds=1)).to_pydatetime(),
        initial_capital=initial_capital,
        position_sizing=sizing,
        fees=fees,
        slippage=slippage,
    )


def strategy(
    *,
    entry_threshold: float = 10.0,
    exit_threshold: float | None = None,
    risk: RiskExitRules | None = None,
    exit_condition=None,
) -> LongOnlyStrategy:
    if exit_condition is None and exit_threshold is not None:
        exit_condition = compare(column("close"), "greater_than", constant(exit_threshold))
    if risk is None:
        risk = RiskExitRules(maximum_holding_bars=100)
    return LongOnlyStrategy(
        strategy_id="test-strategy",
        revision=1,
        entry_condition=compare(column("close"), "greater_than", constant(entry_threshold)),
        exit_condition=exit_condition,
        risk_exits=risk,
    )


def test_completed_bar_signal_executes_only_at_next_observed_open() -> None:
    data = market_data(
        ["2024-01-02", "2024-01-03", "2024-01-04"],
        opens=[10.0, 12.0, 13.0],
        closes=[11.0, 12.5, 13.0],
    )

    result = run_backtest(strategy(), data, config_for(data, initial_capital=100.0))

    fill = result.executions[0]
    assert fill.status is ExecutionStatus.FILLED
    assert fill.decision_bar_end == data.frame.index[0]
    assert fill.attempted_bar_end == data.frame.index[1]
    assert fill.reference_price == 12.0
    assert fill.simulated_execution_price == 12.0
    assert fill.condition_observations[0].kind == "FeatureComparison"
    assert fill.condition_observations[0].value is True
    assert result.equity_curve.iloc[0]["shares"] == 0.0
    assert result.equity_curve.iloc[1]["shares"] == 1.0
    assert result.equity_curve.iloc[1]["equity"] == pytest.approx(100.5)


def test_independent_fee_accounting_example_and_identity() -> None:
    data = market_data(
        ["2024-01-02", "2024-01-03", "2024-01-04"],
        opens=[9.0, 10.0, 12.0],
        highs=[10.5, 12.5, 12.5],
        lows=[8.5, 9.5, 11.5],
        closes=[10.0, 12.0, 12.0],
    )
    candidate = strategy(entry_threshold=9.0, exit_threshold=11.0)
    config = config_for(
        data,
        sizing=FixedShares(10),
        fees=TransactionFeeModel(fixed_per_order=1.0),
    )

    result = run_backtest(candidate, data, config)

    assert result.equity_curve.iloc[-1]["cash"] == pytest.approx(1_018.0)
    assert result.equity_curve.iloc[-1]["equity"] == pytest.approx(1_018.0)
    assert result.equity_curve.iloc[-1]["realized_pnl"] == pytest.approx(18.0)
    assert result.trades[0].realized_pnl == pytest.approx(18.0)
    assert result.trades[0].realized_return == pytest.approx(18.0 / 101.0)
    for row in result.equity_curve.itertuples():
        assert row.equity - 1_000.0 == pytest.approx(
            row.realized_pnl + row.unrealized_pnl
        )
    assert result.diagnostics.accounting_checks == 3


def test_equity_fraction_sizing_reserves_fixed_and_proportional_fees() -> None:
    data = market_data(
        ["2024-01-02", "2024-01-03"],
        opens=[9.0, 100.0],
        closes=[10.0, 100.0],
    )
    config = config_for(
        data,
        sizing=EquityFraction(1.0),
        fees=TransactionFeeModel(fixed_per_order=1.0, proportional_rate=0.01),
    )

    result = run_backtest(strategy(entry_threshold=9.0), data, config)

    fill = result.executions[0]
    assert fill.requested_shares == 9
    assert fill.gross_notional == pytest.approx(900.0)
    assert fill.fee == pytest.approx(10.0)
    assert fill.cash_after == pytest.approx(90.0)


def test_adverse_slippage_preserves_observed_reference_price() -> None:
    data = market_data(
        ["2024-01-02", "2024-01-03"],
        opens=[9.0, 100.0],
        closes=[10.0, 100.0],
    )

    result = run_backtest(
        strategy(entry_threshold=9.0),
        data,
        config_for(data, slippage=SlippageModel(100.0)),
    )

    fill = result.executions[0]
    assert fill.reference_price == 100.0
    assert fill.simulated_execution_price == pytest.approx(101.0)
    assert fill.slippage_cost == pytest.approx(1.0)
    assert data.frame.iloc[1]["open"] == 100.0


def test_gap_stop_uses_gap_open_and_does_not_count_exit_session() -> None:
    data = market_data(
        ["2024-01-02", "2024-01-03", "2024-01-04"],
        opens=[90.0, 100.0, 90.0],
        highs=[101.0, 102.0, 92.0],
        lows=[89.0, 99.0, 88.0],
        closes=[101.0, 100.0, 90.0],
    )
    candidate = strategy(
        entry_threshold=100.0,
        risk=RiskExitRules(stop_loss_fraction=0.05),
    )

    result = run_backtest(candidate, data, config_for(data))

    exit_fill = result.executions[1]
    assert exit_fill.reason is ExecutionReason.STOP_LOSS
    assert exit_fill.reference_kind is ReferencePriceKind.GAP_OPEN
    assert exit_fill.reference_price == 90.0
    assert result.trades[0].holding_bars == 1


def test_both_protective_thresholds_use_conservative_stop_first() -> None:
    data = market_data(
        ["2024-01-02", "2024-01-03"],
        opens=[90.0, 100.0],
        highs=[101.0, 107.0],
        lows=[89.0, 94.0],
        closes=[101.0, 100.0],
    )
    candidate = strategy(
        entry_threshold=100.0,
        risk=RiskExitRules(stop_loss_fraction=0.05, take_profit_fraction=0.05),
    )

    result = run_backtest(candidate, data, config_for(data))

    exit_fill = result.executions[1]
    assert exit_fill.reason is ExecutionReason.STOP_LOSS
    assert exit_fill.secondary_reasons == (ExecutionReason.TAKE_PROFIT,)
    assert exit_fill.reference_price == pytest.approx(95.0)
    assert exit_fill.intrabar_conflict
    assert result.diagnostics.intrabar_conflicts == 1


def test_take_profit_threshold_is_reference_not_guaranteed_execution_price() -> None:
    data = market_data(
        ["2024-01-02", "2024-01-03"],
        opens=[90.0, 100.0],
        highs=[101.0, 107.0],
        lows=[89.0, 99.0],
        closes=[101.0, 104.0],
    )
    candidate = strategy(
        entry_threshold=100.0,
        risk=RiskExitRules(take_profit_fraction=0.05),
    )

    result = run_backtest(
        candidate,
        data,
        config_for(data, slippage=SlippageModel(100.0)),
    )

    exit_fill = result.executions[1]
    assert exit_fill.reference_kind is ReferencePriceKind.TAKE_PROFIT_THRESHOLD
    assert exit_fill.reference_price == pytest.approx(101.0 * 1.05)
    assert exit_fill.simulated_execution_price == pytest.approx(101.0 * 1.05 * 0.99)


def test_protective_exit_censors_unknowable_post_exit_extremes() -> None:
    data = market_data(
        ["2024-01-02", "2024-01-03", "2024-01-04"],
        opens=[90.0, 100.0, 100.0],
        highs=[101.0, 102.0, 200.0],
        lows=[89.0, 99.0, 94.0],
        closes=[101.0, 100.0, 150.0],
    )
    candidate = strategy(
        entry_threshold=100.0,
        risk=RiskExitRules(stop_loss_fraction=0.05),
    )

    result = run_backtest(candidate, data, config_for(data))

    trade = result.trades[0]
    assert trade.highest_observed_price == 102.0
    assert trade.lowest_observed_price == pytest.approx(95.0)
    assert trade.excursion_censored
    assert trade.incomplete_observation_reason is not None


def test_maximum_holding_counts_entry_session_and_exits_next_open() -> None:
    data = market_data(
        ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05", "2024-01-08"],
        opens=[9.0, 10.0, 11.0, 12.0, 13.0],
        closes=[10.0, 10.0, 11.0, 12.0, 13.0],
    )
    candidate = strategy(
        entry_threshold=9.0,
        risk=RiskExitRules(maximum_holding_bars=3),
    )

    result = run_backtest(candidate, data, config_for(data))

    exit_fill = [record for record in result.executions if record.side.value == "sell"][0]
    assert exit_fill.reason is ExecutionReason.MAXIMUM_HOLDING
    assert exit_fill.decision_bar_end == data.frame.index[3]
    assert exit_fill.attempted_bar_end == data.frame.index[4]
    assert result.trades[0].holding_bars == 3


def test_position_metric_uses_price_return_and_reports_fee_adjusted_return_separately() -> None:
    data = market_data(
        ["2024-01-02", "2024-01-03", "2024-01-04"],
        opens=[90.0, 100.0, 95.0],
        closes=[101.0, 94.0, 95.0],
    )
    exit_condition = position_compare(
        "unrealized_return_at_close", "less_than_or_equal", -0.05
    )
    candidate = strategy(
        entry_threshold=100.0,
        exit_condition=exit_condition,
        risk=RiskExitRules(maximum_holding_bars=100),
    )
    config = config_for(data, fees=TransactionFeeModel(fixed_per_order=2.0))

    result = run_backtest(candidate, data, config)

    exit_fill = result.executions[1]
    assert exit_fill.reason is ExecutionReason.STRATEGY_STATEFUL_EXIT
    entry_row = result.equity_curve.iloc[1]
    assert entry_row["price_return_at_close"] == pytest.approx(-0.06)
    assert entry_row["fee_adjusted_unrealized_return"] == pytest.approx(
        (94.0 - 102.0) / 102.0
    )


def test_unsuccessful_scheduled_order_expires_and_requires_new_signal() -> None:
    data = market_data(
        ["2024-01-02", "2024-01-03", "2024-01-04"],
        opens=[9.0, 10.0, 11.0],
        closes=[10.0, 10.0, 11.0],
        volumes=[1_000.0, 0.0, 1_000.0],
    )

    result = run_backtest(strategy(entry_threshold=9.0), data, config_for(data))

    assert result.executions[0].status is ExecutionStatus.REJECTED_ZERO_VOLUME
    assert result.executions[1].status is ExecutionStatus.FILLED
    assert result.executions[1].decision_bar_end == data.frame.index[1]
    assert result.diagnostics.rejected_zero_volume == 1
    assert any("coarse daily-data assumption" in warning for warning in result.diagnostics.warnings)


def test_protective_rule_remains_active_after_zero_volume_rejection() -> None:
    data = market_data(
        ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"],
        opens=[90.0, 100.0, 100.0, 100.0],
        highs=[101.0, 101.0, 101.0, 101.0],
        lows=[89.0, 99.0, 94.0, 94.0],
        closes=[101.0, 100.0, 96.0, 96.0],
        volumes=[1_000.0, 1_000.0, 0.0, 1_000.0],
    )
    candidate = strategy(
        entry_threshold=100.0,
        risk=RiskExitRules(stop_loss_fraction=0.05),
    )

    result = run_backtest(candidate, data, config_for(data))

    protective = [record for record in result.executions if record.reason is ExecutionReason.STOP_LOSS]
    assert [record.status for record in protective] == [
        ExecutionStatus.REJECTED_ZERO_VOLUME,
        ExecutionStatus.FILLED,
    ]


def test_fixed_share_insufficient_capital_rejects_without_partial_fill() -> None:
    data = market_data(
        ["2024-01-02", "2024-01-03"],
        opens=[9.0, 100.0],
        closes=[10.0, 100.0],
    )

    result = run_backtest(
        strategy(entry_threshold=9.0),
        data,
        config_for(data, initial_capital=500.0, sizing=FixedShares(10)),
    )

    rejection = result.executions[0]
    assert rejection.status is ExecutionStatus.REJECTED_INSUFFICIENT_CAPITAL
    assert rejection.requested_shares == 10
    assert rejection.filled_shares == 0
    assert rejection.cash_after == 500.0


def test_extreme_exit_fee_can_make_cash_negative_but_does_not_block_exit() -> None:
    data = market_data(
        ["2024-01-02", "2024-01-03", "2024-01-04"],
        opens=[9.0, 10.0, 10.0],
        closes=[10.0, 12.0, 10.0],
    )
    candidate = strategy(entry_threshold=9.0, exit_threshold=11.0)

    result = run_backtest(
        candidate,
        data,
        config_for(
            data,
            initial_capital=500.0,
            fees=TransactionFeeModel(fixed_per_order=100.0),
        ),
    )

    assert result.executions[1].status is ExecutionStatus.FILLED
    assert result.trades[0].realized_pnl == pytest.approx(-200.0)


def test_terminal_position_is_marked_without_fabricated_liquidation() -> None:
    data = market_data(
        ["2024-01-02", "2024-01-03"],
        opens=[9.0, 10.0],
        closes=[10.0, 12.0],
    )

    result = run_backtest(strategy(entry_threshold=9.0), data, config_for(data))

    assert len(result.executions) == 1
    assert result.terminal_position is not None
    assert result.trades[0].status is TradeStatus.OPEN
    assert result.trades[0].exit_execution_price is None
    assert result.terminal_position.observed_close == 12.0
    assert result.equity_curve.iloc[-1]["unrealized_pnl"] == pytest.approx(2.0)


def test_terminal_signal_is_recorded_as_expired_not_filled() -> None:
    data = market_data(
        ["2024-01-02"],
        opens=[9.0],
        closes=[10.0],
    )

    result = run_backtest(strategy(entry_threshold=9.0), data, config_for(data))

    assert result.executions[0].status is ExecutionStatus.EXPIRED_END_OF_EVALUATION
    assert result.executions[0].attempted_bar_end is None
    assert result.terminal_position is None


def test_warmup_data_calculates_feature_but_has_no_trades_or_equity_rows() -> None:
    data = market_data(
        ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"],
        opens=[8.0, 9.0, 10.0, 12.0],
        closes=[8.0, 9.0, 11.0, 12.0],
    )
    rolling = call("rolling_mean", column("close"), window=3)
    candidate = LongOnlyStrategy(
        strategy_id="warmup",
        revision=1,
        entry_condition=compare(column("close"), "greater_than", rolling),
        risk_exits=RiskExitRules(maximum_holding_bars=100),
    )

    result = run_backtest(
        candidate,
        data,
        config_for(data, start_index=2),
    )

    assert result.consumed_rows == 4
    assert result.evaluation_rows == 2
    assert result.equity_curve.index.tolist() == data.frame.index[2:].tolist()
    assert result.executions[0].decision_bar_end == data.frame.index[2]
    assert result.executions[0].attempted_bar_end == data.frame.index[3]


def test_ordinary_closure_is_not_gap_but_missing_expected_session_is_reported() -> None:
    weekend_data = market_data(
        ["2024-01-05", "2024-01-08"],
        opens=[9.0, 10.0],
        closes=[10.0, 10.0],
    )
    weekend_result = run_backtest(
        strategy(entry_threshold=9.0), weekend_data, config_for(weekend_data)
    )
    assert weekend_result.data_gaps == ()

    missing_session_data = market_data(
        ["2024-01-05", "2024-01-09"],
        opens=[9.0, 10.0],
        closes=[10.0, 10.0],
    )
    missing_result = run_backtest(
        strategy(entry_threshold=9.0),
        missing_session_data,
        config_for(missing_session_data),
    )
    assert len(missing_result.data_gaps) == 1
    assert missing_result.data_gaps[0].expected_session == "2024-01-08"
    assert missing_result.executions[0].missing_expected_sessions_before == 1
    assert missing_result.diagnostics.missing_expected_evaluation_sessions == 1


def test_repeated_entry_signals_do_not_pyramid() -> None:
    data = market_data(
        ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"],
        opens=[9.0, 10.0, 11.0, 12.0],
        closes=[10.0, 11.0, 12.0, 13.0],
    )

    result = run_backtest(strategy(entry_threshold=9.0), data, config_for(data))

    buys = [record for record in result.executions if record.side.value == "buy"]
    assert len(buys) == 1
    assert result.terminal_position is not None
    assert result.terminal_position.quantity == 1
    assert result.diagnostics.ignored_entry_signals_while_long == 3


def test_max_holding_has_precedence_over_simultaneous_strategy_exit() -> None:
    data = market_data(
        ["2024-01-02", "2024-01-03", "2024-01-04"],
        opens=[9.0, 10.0, 11.0],
        closes=[10.0, 12.0, 11.0],
    )
    candidate = strategy(
        entry_threshold=9.0,
        exit_threshold=11.0,
        risk=RiskExitRules(maximum_holding_bars=1),
    )

    result = run_backtest(candidate, data, config_for(data))

    exit_fill = result.executions[1]
    assert exit_fill.reason is ExecutionReason.MAXIMUM_HOLDING
    assert exit_fill.secondary_reasons == (ExecutionReason.STRATEGY_MARKET_EXIT,)


def test_future_rows_after_evaluation_end_cannot_change_result_or_fingerprint() -> None:
    prefix = market_data(
        ["2024-01-02", "2024-01-03", "2024-01-04"],
        opens=[9.0, 10.0, 11.0],
        closes=[10.0, 11.0, 12.0],
    )
    full = market_data(
        ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05", "2024-01-08"],
        opens=[9.0, 10.0, 11.0, 1_000.0, 0.5],
        highs=[10.0 * 1.01, 11.0 * 1.01, 12.0 * 1.01, 1_100.0, 0.6],
        lows=[9.0 * 0.99, 10.0 * 0.99, 11.0 * 0.99, 900.0, 0.4],
        closes=[10.0, 11.0, 12.0, 1_050.0, 0.55],
    )
    config = config_for(prefix)

    prefix_result = run_backtest(strategy(entry_threshold=9.0), prefix, config)
    full_result = run_backtest(strategy(entry_threshold=9.0), full, config)

    assert_frame_equal(prefix_result.equity_curve, full_result.equity_curve)
    assert prefix_result.executions == full_result.executions
    assert prefix_result.trades == full_result.trades
    assert prefix_result.market_data_fingerprint == full_result.market_data_fingerprint
    assert prefix_result.experiment_fingerprint == full_result.experiment_fingerprint


def test_consumed_warmup_changes_data_and_experiment_fingerprints() -> None:
    first = market_data(
        ["2024-01-02", "2024-01-03", "2024-01-04"],
        opens=[8.0, 9.0, 10.0],
        closes=[8.0, 9.0, 10.0],
    )
    changed = market_data(
        ["2024-01-02", "2024-01-03", "2024-01-04"],
        opens=[7.0, 9.0, 10.0],
        closes=[7.0, 9.0, 10.0],
    )
    config = config_for(first, start_index=2)

    result1 = run_backtest(strategy(entry_threshold=100.0), first, config)
    result2 = run_backtest(strategy(entry_threshold=100.0), changed, config)

    assert result1.market_data_fingerprint != result2.market_data_fingerprint
    assert result1.experiment_fingerprint != result2.experiment_fingerprint


def test_configuration_and_market_data_fingerprints_are_deterministic() -> None:
    data = market_data(
        ["2024-01-02", "2024-01-03"],
        opens=[9.0, 10.0],
        closes=[10.0, 10.0],
    )
    config = config_for(data)

    assert backtest_config_fingerprint(config) == backtest_config_fingerprint(config)
    assert market_data_fingerprint(data) == market_data_fingerprint(data)
    assert backtest_config_fingerprint(config) != backtest_config_fingerprint(
        replace(config, slippage=SlippageModel(1.0))
    )


def test_configuration_json_round_trip_is_canonical_and_strict() -> None:
    data = market_data(
        ["2024-01-02", "2024-01-03"],
        opens=[9.0, 10.0],
        closes=[10.0, 10.0],
    )
    config = config_for(
        data,
        sizing=EquityFraction(0.75),
        fees=TransactionFeeModel(1.0, 0.001),
        slippage=SlippageModel(5.0),
    )
    encoded = backtest_config_to_json(config)

    restored = backtest_config_from_json(encoded)

    assert restored == config
    assert backtest_config_to_json(restored) == encoded
    duplicate = encoded.replace(
        '"schema_version":1', '"schema_version":1,"schema_version":1', 1
    )
    with pytest.raises(BacktestValidationError, match="Duplicate JSON"):
        backtest_config_from_json(duplicate)


def test_strategy_cannot_select_optimistic_intrabar_policy() -> None:
    data = market_data(
        ["2024-01-02", "2024-01-03"],
        opens=[9.0, 10.0],
        closes=[10.0, 10.0],
    )
    candidate = strategy(
        entry_threshold=9.0,
        risk=RiskExitRules(
            stop_loss_fraction=0.05,
            take_profit_fraction=0.05,
            intrabar_conflict_policy=IntrabarConflictPolicy.TAKE_PROFIT_FIRST,
        ),
    )

    with pytest.raises(BacktestValidationError, match="stop-first"):
        run_backtest(candidate, data, config_for(data))


@pytest.mark.parametrize(
    "config_change",
    [
        {"initial_capital": 0.0},
        {"position_sizing": FixedShares(0)},
        {"position_sizing": EquityFraction(1.1)},
        {"fees": TransactionFeeModel(-1.0, 0.0)},
        {"fees": TransactionFeeModel(0.0, 1.0)},
        {"slippage": SlippageModel(10_000.0)},
        {"execution": replace(ExecutionAssumptions(), signal_execution="bad")},
    ],
)
def test_invalid_backtest_configuration_is_rejected(config_change) -> None:
    data = market_data(
        ["2024-01-02"], opens=[9.0], closes=[10.0]
    )
    invalid = replace(config_for(data), **config_change)
    with pytest.raises(BacktestValidationError):
        run_backtest(strategy(entry_threshold=100.0), data, invalid)


def test_computational_limits_are_enforced() -> None:
    data = market_data(
        ["2024-01-02", "2024-01-03"],
        opens=[9.0, 10.0],
        closes=[10.0, 10.0],
    )

    with pytest.raises(BacktestLimitError, match="max_input_rows"):
        run_backtest(
            strategy(entry_threshold=100.0),
            data,
            config_for(data),
            limits=replace(BacktestLimits(), max_input_rows=1),
        )

    with pytest.raises(BacktestLimitError, match="max_monetary_value"):
        run_backtest(
            strategy(entry_threshold=9.0),
            data,
            config_for(data, initial_capital=150.0, sizing=FixedShares(20)),
            limits=replace(BacktestLimits(), max_monetary_value=150.0),
        )


def test_backtest_does_not_mutate_caller_market_data() -> None:
    data = market_data(
        ["2024-01-02", "2024-01-03"],
        opens=[9.0, 10.0],
        closes=[10.0, 10.0],
    )
    original = data.frame.copy(deep=True)

    run_backtest(strategy(entry_threshold=9.0), data, config_for(data))

    assert_frame_equal(data.frame, original)

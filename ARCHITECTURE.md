# StratForge Architecture

## Document status

This is a living technical design document. It uses the following labels:

- **Current:** Verified in the repository today.
- **Approved:** A design principle or decision accepted for future work.
- **Proposed:** A candidate design that has not been approved.
- **Unresolved:** A decision that requires investigation or discussion.

When a decision is approved, update its label and record the reasoning and
consequences. Do not present proposed components as implemented.

## Architectural goals

StratForge should eventually provide:

- Reproducible, evidence-driven quantitative experiments.
- Research personalized to investment objectives, risk tolerance, and investment
  horizon.
- Statistical relationship and signal discovery.
- Novel combinations of established indicators and strategies.
- Evaluation and iterative refinement of entry and exit conditions.
- Responsible use of reputable financial research in hypothesis generation.
- Reliable backtesting and validation.
- Bounded AI-assisted experiment planning.
- Interactive presentation of results, assumptions, evidence, and limitations.

Correctness, reproducibility, modularity, and maintainability take priority over
unnecessary system complexity.

## Approved architectural principles

### Deterministic tools and LLM responsibilities

Deterministic quantitative tools are responsible for authoritative:

- Financial-data transformations.
- Indicator and feature calculations.
- Statistical calculations.
- Trade simulation and backtesting.
- Performance and risk metrics.
- Validation results.

The LLM is responsible for:

- Hypothesis generation.
- Experiment planning.
- Selection of approved tools.
- Interpretation of tool-produced evidence.
- Proposals for subsequent experiments.

The LLM may not substitute generated values or narrative reasoning for tool
results. Its interpretations must link back to recorded experiments and remain
distinguishable from measured evidence.

### Long-term research behavior

The following principles are approved constraints for the future research
system. They describe intended behavior, not currently implemented
functionality.

#### Autonomous research

StratForge should independently explore financial data, generate explicit
hypotheses, design experiments, select approved tools, interpret results, and
iteratively refine research ideas. Autonomy must remain bounded by configured
tool permissions, computation budgets, stopping conditions, validation rules,
and human-approval boundaries.

#### Creative synthesis

Research must not be limited to a fixed catalog of technical indicators. The
system may construct custom mathematical features and combine established
indicators, statistical methods, and existing research methodologies in novel
ways. Generated features and combinations must be represented explicitly,
versioned, reproducible, and evaluated by deterministic tools.

#### Interdisciplinary reasoning

Hypothesis generation may incorporate academic literature, behavioral finance,
psychology, economics, company fundamentals, and news when relevant. Every
external input must retain its source, publication time, applicable market
context, and availability time so the system can evaluate relevance and prevent
future information from entering historical experiments.

#### Empirical integrity

Numerical claims must be grounded in reproducible experiments, and literature
claims must be grounded in verifiable sources. Research reports must clearly
distinguish:

- Direct observations from data or tool output.
- Statistical inferences supported by an identified method and assumptions.
- Speculative explanations or proposed causal mechanisms that have not been
  established empirically.

The system must not convert an attractive narrative, correlation, or cited
claim into evidence of a tradable effect without independent evaluation.

#### Research transparency

The research record must preserve successful, failed, untested, and
inconclusive hypotheses. Each record should retain the hypothesis's reasoning,
assumptions, proposed falsification criteria, experiments, results, revisions,
and limitations. Failed or contradictory work must not be silently discarded
from the evidence available to later research.

#### Personalization and objective evaluation

User-defined investment objectives, risk tolerance, time horizons, liquidity
needs, and other constraints should guide hypothesis generation, strategy
construction, candidate filtering, and ranking.

Personalization must not change the underlying standards of statistical
validity. Data-quality rules, bias controls, validation procedures, and the
interpretation of statistical evidence must remain consistent across users.

#### Configurable qualification

The system must distinguish among:

1. A predictive statistical relationship.
2. An economically meaningful trading edge after realistic assumptions and
   costs.
3. A strategy that also satisfies a particular user's objectives and
   constraints.

These qualification stages must be reported separately. Universal return or
performance thresholds are not approved at this stage; future qualification
criteria should be explicit and configurable rather than embedded as hidden
constants.

#### Persistent research memory

Future persistence should retain hypotheses, logical reasoning, experiment
configurations, results, successful and unsuccessful methods, supporting and
contradictory evidence, applicable market conditions, and validation status
across research sessions. Stored memory must preserve provenance and versions
so later agents can distinguish historical evidence from current conclusions.

#### Exploration and exploitation

The research process should balance:

- **Exploitation:** extend, combine, and validate promising prior discoveries.
- **Exploration:** investigate unfamiliar methods, alternative explanations,
  and new data or research domains.

Previously successful findings must be reassessed when data, assumptions,
market regimes, implementation, or user objectives change. Research memory
should inform new work without permanently anchoring the system to old results.

#### Bias prevention

Research design, data preparation, experimentation, and reporting must actively
guard against look-ahead bias, data leakage, survivorship bias, selection bias,
publication bias, confirmation bias, repeated holdout use, multiple-testing
effects, and overfitting. Bias controls apply to both deterministic experiments
and information supplied to the LLM. Any known limitation or unresolved source
of bias must be reported with the result.

These principles imply future support for structured hypothesis records,
source provenance, experiment lineage, user-constraint profiles, qualification
states, and versioned research memory. Their exact schemas, storage technology,
ranking formulas, and agent-control mechanisms remain unresolved until those
components are designed.

### Python research package foundation

StratForge uses a monorepo containing the existing React/TypeScript frontend and
an independently testable Python research package under
`backend/src/stratforge_research`.

The approved initial Python foundation uses:

- uv for Python project, environment, and dependency management.
- Python 3.11, subject to dependency compatibility.
- Python dataclasses for future internal data models.
- pandas for financial time-series data.
- NumPy for explicit numerical operations and IEEE-754 finite-value handling.
- SciPy for established higher-moment and rank-statistic implementations.
- A custom event-driven implementation as the authoritative reference
  backtester; vectorbt is deferred as possible later acceleration only after
  behavior-equivalence testing.
- pytest for automated testing.

The Python research package must remain independent of the future API and AI
agent. API or agent code may depend on the research package, but the research
package must not depend on API frameworks, LLM SDKs, or orchestration code.

The Finance repository remains a historical research record. Mathematical
logic, strategy definitions, parameter-sweep techniques, and vectorbt workflows
may be migrated selectively, with their source repository, commit, notebook,
and any corrections recorded. StratForge does not depend on those notebooks at
runtime.

### Daily market data contract

The research package accepts provider-neutral, single-asset daily OHLCV data as
a pandas `DataFrame` paired with immutable dataclass metadata.

The approved contract requires:

- Lowercase `open`, `high`, `low`, `close`, and `volume` columns. Input order is
  flexible; validated output uses canonical OHLCV order.
- A unique, strictly increasing, timezone-aware `DatetimeIndex` named
  `bar_end`, normalized to UTC in validated output.
- One daily bar per exchange-local date.
- Real numeric, finite values normalized to `float64`.
- Positive prices, non-negative volume, and internally consistent OHLC ranges.
- Explicit symbol, currency, exchange timezone, source, UTC retrieval time, and
  split-adjustment metadata.
- An independent validated copy; caller-owned data is never mutated or repaired.

`bar_end` is the earliest theoretical availability of complete bar information,
not a guarantee of provider publication time. Future strategy and execution
logic may use a bar only after its `bar_end` timestamp.

Split-adjusted data uses normalized share units, including the corresponding
inverse volume adjustment. Dividend income is not yet modeled, so these prices
must not be treated as total-return or executable dividend-adjusted prices.

Zero-volume observations are valid, but future execution logic must not assume
that trades can be filled on those bars. Until corporate-action and exchange
calendar data are introduced, the validator cannot independently verify price
adjustments or identify missing trading sessions. It therefore rejects missing
values within supplied rows while accepting calendar gaps.

### Historical market data retrieval

yfinance is the approved initial provider for research-oriented historical
stock and ETF data. The research package calls yfinance directly rather than
through vectorbt so provider behavior remains separate from both the
authoritative custom backtester and any future acceleration layer.

The initial retrieval scope is US-listed equities and ETFs compatible with the
XNYS session calendar. Retrieval verifies Yahoo's instrument type, exchange
code, currency, and exchange timezone. Timezone agreement alone is not
sufficient to establish compatibility.

`exchange-calendars` maps each provider session date to its official UTC close,
including daylight-saving changes and early closes. The availability cutoff is
captured before the provider request; a bar whose scheduled close is later than
that cutoff is rejected as potentially incomplete. Returned dates must also
fall within the requested inclusive-start, exclusive-end interval.

Only sessions returned by Yahoo are mapped. Missing calendar sessions remain
gaps and are never silently fabricated. Provider-specific output is reduced to
canonical OHLCV data and then passed to the provider-independent validator,
which remains authoritative for OHLCV validity.

Yahoo ordinary OHLC is treated as split-adjusted and `Adj Close` is excluded
because it also incorporates distributions. This split-adjustment assumption
cannot be independently verified from OHLCV values, and Yahoo may revise
history. Additionally, yfinance fills missing volume with zero internally, so a
zero cannot distinguish reported zero trading from unavailable volume. Future
execution logic must not infer that a zero-volume bar is tradable.

yfinance is intended for research and personal use and is not yet approved as a
production or commercial data source. No automatic retries, caching, or live
trading behavior has been introduced.

### Mathematical research toolbox

**Current.** `primitives.py` provides lagged observations, trailing rolling
mean, standard deviation, minimum, maximum, z-score, recursive exponential
moving average, and safe division. `indicators.py` provides simple and
logarithmic returns, rolling volatility, relative volume, and Wilder's RSI.
These functions are deterministic calculations and therefore belong to the
authoritative quantitative-tool boundary rather than to future LLM reasoning.

The toolbox uses a composable pandas `Series`-in/`Series`-out contract:

- Inputs use a unique, strictly increasing `DatetimeIndex` and real numeric
  values. Outputs are independent `float64` Series with the same timestamps.
- Windows are trailing and count observations, not elapsed calendar time. A
  full window is required by default; an explicitly lower `min_periods` counts
  non-missing observations within that trailing window.
- Missing observations remain `NaN`. No operation sorts, fills, interpolates,
  drops, or silently realigns observations. EMA retains its recursive state
  across a missing observation but returns `NaN` at the missing timestamp.
- Safe division returns `NaN` for zero or missing denominators. No universal
  epsilon is imposed. Any infinity produced by numerical overflow is also
  normalized to `NaN` rather than treated as a valid feature value.
- Logarithmic returns use differences of logarithms, avoiding intermediate
  overflow from extreme price ratios.
- Rolling standard deviation and volatility use sample deviation (`ddof=1`) by
  default. Volatility annualization assumes that the configured factor matches
  the return frequency. Multi-period or overlapping returns and irregular
  calendar gaps require additional methodological care.
- Relative volume compares current volume with a trailing baseline containing
  only earlier observations. Wilder's RSI uses a simple-average seed followed
  by the exact recursive Wilder smoothing convention; missing prices break the
  sequence and require a new seed.

Every operation is causal with respect to its supplied Series: calculating it
on a historical prefix produces the same prefix values after future rows are
appended. Prefix stability is necessary but not sufficient to prevent data
leakage; an upstream Series may already contain revised, backfilled, globally
normalized, or otherwise future-derived information. Data lineage and
availability-time validation remain required at later research boundaries.

The functions remain directly composable through ordinary Python and pandas
operations. The bounded expression representation described below provides a
second, non-executable composition route. No strategy engine,
hypothesis-testing framework, or AI execution layer has been introduced.

### Composable feature expressions

**Current.** `features.py` provides a bounded, provider-independent expression
tree for composing OHLCV columns, finite numeric constants, arithmetic,
mathematical primitives, and baseline indicators without executing arbitrary
Python. Frozen `ColumnRef`, `Constant`, and versioned `Call` dataclasses form
the recursive representation. Helper functions construct canonical nodes, but
all public validation, serialization, hashing, and evaluation entry points also
validate directly constructed dataclass instances.

An explicit internal operation catalog is the only route from a serialized
operation name to executable code. Each catalog entry records its mathematical
definition, version, argument names, parameter schemas, input-domain
restrictions, causality, constraints, evaluator, and conservative Series
allocation estimate. This metadata is structured so it can eventually be
presented as an approved tool description to a research agent, but the catalog
cannot be extended by an expression or an LLM at runtime.

Expressions use a versioned, strict JSON representation. Deserialization
rejects unknown fields and operations, unsupported versions, duplicate keys,
non-standard numeric constants, excessive size or nesting, cycles, and invalid
parameters. Omitted operation defaults are expanded and parameter names are
sorted, so omitted defaults and equivalent explicitly supplied defaults have
the same canonical JSON. A SHA-256 fingerprint identifies that canonical tree
structure. It does not establish algebraic equivalence, identify input data or
software versions, or represent a complete experiment.

Evaluation accepts `DailyMarketData` and returns one independently owned,
timestamp-aligned `float64` Series. Constants are broadcast to the validated
market-data index. Identical subtrees are memoized within one evaluation. The
existing provider-independent market-data validator is rerun before every
evaluation because a frozen `DailyMarketData` dataclass still contains a
mutable DataFrame; the evaluator uses the validator's independent copy rather
than trusting prior validation.

Configurable limits bound expression nodes and depth, serialized JSON bytes,
input rows, lookback parameters, real parameter magnitude, and conservatively
estimated Series elements. The Series estimate includes column and constant
nodes as well as operation outputs and expected intermediate allocations.
Structural and input-size checks occur before recursive evaluation or hashing,
and malformed deeply nested JSON is converted to a controlled validation
failure.

Failure categories remain distinct:

- Invalid structure, operations, versions, or parameters raise an expression
  validation error.
- Resource-budget violations raise an evaluation-limit error before numerical
  evaluation.
- Mutated or otherwise invalid OHLCV input raises the existing market-data
  validation error.
- A structurally valid expression whose evaluated values violate an
  operation's mathematical domain raises a feature-evaluation error.
- Per-observation warm-up, missing, zero-denominator, and overflow cases retain
  the established `NaN` conventions rather than failing the whole expression.

Only causal operations are allowlisted. Prefix-stability tests cover every
operation and representative nested compositions. As with the underlying
toolbox, prefix stability cannot detect upstream data leakage or make a
same-bar result available before `bar_end`. Future strategy execution must
enforce information and execution timing separately.

The expression representation is independent of LLM providers, strategies,
backtesting, APIs, and persistence. Future research memory may store canonical
JSON and fingerprints alongside data provenance, software and operation
versions, hypotheses, and experiment results, but no persistent feature store
or AI integration is currently implemented.

### Forward outcomes and exploratory statistics

**Current.** `outcomes.py` creates explicitly noncausal forward simple and log
returns. A forward return is indexed at its starting timestamp so it can be
paired with a feature observed at that time, but it is not known until its
ending timestamp. Every `ForwardReturns` object therefore retains an aligned
ending-timestamp Series in addition to its values, return kind, observation
horizon, and potential-overlap flag. Future validation can use those ending
timestamps to reject outcomes crossing chronological development, validation,
or holdout boundaries.

Forward horizons count observations rather than elapsed calendar time. Simple
returns use `P_(t+h) / P_t - 1`; log returns use
`log(P_(t+h)) - log(P_t)`. Missing endpoints and terminal rows without a future
observation produce `NaN`. A horizon greater than one is marked as potentially
overlapping because consecutive labels reuse return intervals. This flag does
not imply that one-period returns are independent: volatility clustering,
market regimes, microstructure, and other general time-series dependence may
exist without interval overlap.

Forward outcomes are not registered in the causal feature-expression catalog,
and the feature module does not import the outcome module. They are research
labels only. A frozen `ForwardReturns` dataclass still contains mutable pandas
objects, so every public consumer revalidates its values, ending timestamps,
alignment, horizon, and overlap metadata before using independent copies.

**Current.** `exploratory.py` provides:

- Counts, mean, median, sample variance and standard deviation, adjusted
  skewness, Fisher excess kurtosis, and linearly interpolated quantiles.
- Pairwise-complete Pearson correlation and average-rank Spearman correlation.
- Pearson autocorrelation at configurable positive observation lags.
- Conditional sample probabilities, expectations, and distributions using
  nullable boolean conditions.
- Retrospective quantile grouping and forward-outcome distribution comparisons.

Aggregate statistics use `None` when their mathematical sample-size or
variation requirements are not met; observation-level undefined values remain
`NaN`. Mean, median, and quantiles require one valid observation; variance and
standard deviation require `n > ddof`; skewness requires at least three
nonconstant observations; excess kurtosis requires at least four nonconstant
observations; and correlation requires at least two valid, nonconstant pairs.
Every result reports the applicable observation counts rather than hiding
missing or insufficient samples.

Paired analyses require exactly equal timestamp indexes and remove missing
values pairwise. Conditions use pandas nullable booleans: missing conditions
are excluded, and a missing event or value under a true condition is excluded
from the applicable denominator while remaining visible in reported counts.
Inputs are never sorted, filled, interpolated, silently realigned, or mutated.

Quantile boundaries use **all valid feature observations**, including rows
whose forward outcomes are missing. They are not recalculated from only the
feature/outcome pairs. Duplicate boundaries raise by default; explicit `drop`
behavior may reduce the actual group count. Constant features cannot form
quantile groups. Structurally present groups with no observations are retained,
and groups with feature observations but no valid outcomes report zero valid
outcomes and undefined aggregate statistics.

Quantile boundaries calculated over the full supplied sample are retrospective
and contain information about the future feature distribution relative to an
earlier timestamp. Quantile assignments therefore must not be inserted into
causal feature expressions or directly treated as historical trading signals.
A future causal strategy would need boundaries estimated only from information
available at each decision time, such as a fixed training sample or trailing
window.

Quantile outcome analysis includes an unconditional outcome distribution for
comparison. This baseline uses valid outcomes at timestamps where the feature
is valid, matching the union of the quantile-group analysis population. Each
group separately reports its feature count, valid outcome count, outcome
distribution, and observed positive-outcome proportion.

All statistical result dataclasses carry an explicit `EXPLORATORY` status. The
toolbox reports no p-values, confidence intervals, significance flags, or
claims of causality, stability, predictiveness, or profitability. Searching
many features, horizons, lags, conditions, or group counts creates selection
and multiple-comparison risk even without formal tests. A relationship becomes
evidence only after a separately approved validation plan freezes the
hypothesis and evaluates robustness and out-of-sample behavior.

Correlations between raw price levels are especially vulnerable to common
trends, unit-root behavior, inflation, and regime changes. High Pearson or
Spearman correlation between levels may be spurious; rank correlation does not
make nonstationary data stationary. Full-sample summaries can also hide
subperiod instability and must be interpreted as descriptions of the supplied
sample only.

Configurable limits bound rows, lag count, maximum lag, aggregate
row-by-lag pair evaluations, quantile count, quantile groups, and estimated
result cells. Limits are checked before ranking, grouping, or multi-lag work so
a large request cannot evade the budget by splitting computation across many
lags. Forward outcome calculation separately bounds input rows and horizon.

Future persistent research memory may serialize these immutable aggregate
results together with feature fingerprints, outcome definitions and ending
timestamps, data provenance, software versions, parameters, counts, and an
explicit exploratory or validated state. The foundational mean-effect
validation framework described below is now implemented, but persistent
storage, backtesting connection, and AI integration are not.

### Foundational hypothesis validation

**Current.** `validation.py` validates frozen conditional mean forward-return
hypotheses on chronological discovery, validation, and final-holdout
partitions. The initial scope supports IID Student t inference, Newey-West/HAC
mean inference, marginal confidence intervals, and Bonferroni or Holm family
correction. It does not support moving-block bootstrap, non-overlapping t
tests, Benjamini-Hochberg correction, regression inference, sequential tests,
or general correlation inference.

Partitions use half-open timestamp intervals. A forward outcome whose starting
timestamp belongs to a partition is usable only when its recorded ending
timestamp is strictly earlier than that partition's exclusive end. Outcomes
ending exactly at the next partition start are purged because they already use
information from that next partition. Each sample reports candidate starts,
feature availability, selection eligibility, missing values and endings,
boundary purges, and final valid observations.

The validation sample retains every original observation position inside its
partition. Feature-threshold exclusions, missing outcomes, and purged labels
become `NaN` gaps instead of causing later observations to move together. IID
inference uses the valid selected values under its stated independence
assumption. HAC inference operates on the full grid: excluded and missing rows
contribute zero score at their original positions, and lagged covariance terms
connect only observations separated by that actual observation lag.

For a conditional mean estimated from `n` eligible observations, HAC uses the
influence-score sequence `I_t (X_t - mean)` on the original grid and divides
the Bartlett-weighted long-run score sum by `n^2`. This supports sparse frozen
threshold conditions without pretending separated observations were adjacent.
It still assumes a sufficiently stable, weakly dependent process and an
appropriate predeclared bandwidth. A HAC lag below `outcome_horizon - 1` is
evidence-quality insufficient for mechanically overlapping labels. IID
inference on overlapping labels is likewise insufficient, while IID inference
on non-overlapping labels retains an explicit unverified-independence warning.

Every frozen mean hypothesis binds:

- A canonical feature-expression JSON document and matching SHA-256
  fingerprint.
- A versioned hypothesis identifier and family identifier.
- A structured all-valid or threshold-based sample-selection rule.
- Forward-return kind and horizon.
- Null mean and one- or two-sided alternative.
- Alpha, matching marginal confidence level, and minimum sample size.
- IID or HAC inference parameters.
- A theoretical rationale and source identifiers.

Sample preparation recomputes the frozen threshold rule on supplied feature
values and checks feature fingerprint, outcome kind, horizon, hypothesis
revision, family, and selection-rule fingerprints. The supplied feature
fingerprint is provenance metadata; without evaluating from market data inside
the same call, it cannot cryptographically prove that arbitrary caller values
came from that expression. A future orchestration boundary must preserve that
lineage.

Reported effect sizes include the sample mean, raw difference from the frozen
null, sample standard deviation, and standardized mean effect. Financial units
remain primary; no automatic annualization or economic interpretation is
applied. Marginal confidence intervals describe repeated-sampling coverage
under the selected estimator's assumptions. They are not simultaneous family
intervals and are not posterior probabilities that the true effect lies in the
observed range.

Numerical and evidence-quality behavior is explicit:

- Configured minimum observations are separate from the mathematical minimum.
- Zero variance retains the raw effect but produces no standardized effect,
  standard error, test statistic, or p-value.
- Numerical overflow and undefined or zero standard errors prevent statistical
  qualification.
- HAC row-by-lag work is bounded by an aggregate pair-evaluation limit.
- Missing, sparse, IID-dependence, overlap, bandwidth, and external-isolation
  limitations are retained as structured warnings.

An individual result may report a raw p-value but cannot claim statistical
support. An estimable raw result is marked `AWAITING_FAMILY_CORRECTION`.
Bonferroni or Holm correction requires exactly every predeclared hypothesis
identifier and revision once, on the same partition. Insufficient members
remain in the family and conservatively contribute a correction p-value of
one. Only the family-correction function can produce
`STATISTICALLY_SUPPORTED_UNDER_ASSUMPTIONS`; otherwise results are inconclusive
or evidence-quality insufficient.

Multiple-testing correction covers only the declared family. It does not
repair hidden trials, adaptive feature or threshold selection, optional
stopping, repeated family creation, validation-driven revisions, or holdout
reuse. Discovery data cannot produce a confirmatory validation result, but the
in-memory package cannot enforce that validation or holdout partitions are
opened only once across processes or research sessions. Durable isolation and
an experiment ledger require future persistent orchestration. Any result used
to revise a hypothesis turns that partition into development data.

Statistical support is reported separately from economic relevance,
theoretical plausibility, and user-specific suitability. The latter three are
explicitly `NOT_EVALUATED`: a statistically distinguishable historical mean
does not establish a mechanism, survive trading costs, control risk, or qualify
a strategy for an investor.

### Dynamic strategy specifications and causal signals

**Current.** `strategies.py` provides an immutable, bounded representation for
single-asset, long-only strategies with at most one open position. A position
is the state of being flat or long; the specification does not determine how
many shares are held. Capital allocation, position sizing, order execution,
portfolio accounting, costs, and performance remain responsibilities of the
future backtester.

Entry and exit conditions are recursive trees. Market-derived nodes compare
two existing feature expressions, detect crossover or crossunder between two
features, or combine other market conditions with `AND`, `OR`, and `NOT`.
Boolean nodes therefore remain recursive rather than being limited to a flat
list of comparisons. Entry trees must be entirely market-derived. Exit trees
may additionally contain position comparisons for completed-bar state such as
bars held or unrealized return at the close. Validation recursively rejects a
position-dependent node anywhere inside an entry tree.

`strategy_signals.py` evaluates only market-derived trees. It returns
timestamp-aligned pandas nullable Boolean Series and uses three-valued Kleene
logic: missing inputs remain unknown unless another Boolean operand determines
the result. Comparisons are unknown when either numeric operand is missing.
Crossover and crossunder require valid left and right observations on both the
current and immediately preceding rows, so they do not bridge missing values.
All market operations are causal and prefix stable for valid causal inputs.
As with feature expressions, prefix stability cannot detect leakage already
present in upstream data.

Batch evaluation canonicalizes conditions and evaluates each identical feature
expression only once across the supplied entry and exit trees. Deduplication is
structural: algebraically different expressions are not treated as identical,
even when they happen to return equal values. Existing feature validation,
operation-domain checks, market-data revalidation, and numerical evaluation
remain authoritative.

Strategy JSON is strict and versioned. Canonical serialization expands
defaults, sorts feature parameters and provenance metadata, and rejects unknown
or missing fields, duplicate JSON keys, unsupported versions, non-finite
numbers, cycles, excessive nesting, and configured resource-limit violations.
SHA-256 behavioral fingerprints include canonical entry and exit trees, risk
rules, and the recorded intrabar-conflict policy. Strategy identifiers,
revisions, descriptions, and descriptive metadata remain serialized
provenance but are excluded from that fingerprint. A matching fingerprint
identifies canonical structure, not every mathematically equivalent formula,
equivalent realized behavior, input data, software versions, or a complete
experiment.

Configured limits bound condition nodes and depth, Boolean fan-out, unique
features, aggregate feature nodes, JSON bytes, input rows, holding periods,
risk magnitudes, and conservatively estimated Series elements. Directly
constructed dataclass instances receive the same validation as deserialized
objects. Conditions do not permit arbitrary Python, imports, or dynamically
registered operations.

Risk exits record optional stop-loss, take-profit, and maximum-holding rules.
Close-evaluated condition trees are distinct from stop-loss and take-profit
orders, which are protective instructions evaluated against intraday OHLC
ranges by a future executor. Daily OHLCV does not reveal whether a stop or
target was touched first when both lie inside one bar. Automated research uses
the conservative `STOP_FIRST` policy by default. `TAKE_PROFIT_FIRST` and
`ERROR` are explicit alternatives retained in serialization and fingerprints.
Execution assumptions must be chosen on methodological grounds and must not be
optimized merely to improve historical performance.

The approved execution contract for the next milestone is:

- A condition observed from completed bar `t` can schedule an order only for
  the next available session open. It cannot fill on bar `t`'s close.
- A calendar gap does not create synthetic sessions; the next observed session
  is the next possible open. A terminal signal with no later bar cannot fill.
- Entry signals while already long and exit signals while flat are ignored and
  are not queued. The initial scope does not allow pyramiding or same-bar exit
  and re-entry.
- If entry and exit conditions are simultaneously true while flat, entry is
  the only applicable rule. While long, exit takes precedence and another
  entry is ignored.
- The entry session is holding bar one. Reaching the configured maximum at a
  close schedules an exit for the next available open.
- Scheduled next-open exits take precedence over later rules. During an open
  position, protective stop/target handling precedes close-evaluated maximum
  holding, position-dependent exits, and market exits. An eventual trade
  record must retain the applied reason and any ambiguous intrabar conflict.
- Zero-volume bars remain valid market observations but must not automatically
  be assumed executable.

These rules are now executed by the custom event-driven reference backtester
described below. vectorbt acceleration may be considered later only for
behavior shown equivalent to the reference implementation; it does not define
StratForge's execution semantics.

A strategy specification is a reproducible candidate configuration. Its
existence or successful evaluation does not establish statistical credibility,
economic value after costs, theoretical plausibility, or user-specific
suitability. Those remain separate research and qualification questions.

### Event-driven reference backtesting

**Current.** `backtesting.py` is the authoritative initial executor for a
validated `LongOnlyStrategy` and `DailyMarketData`. It supports one asset,
whole shares, long-only exposure, and at most one open position. The engine is
deterministic and event-driven; it does not delegate fills or accounting to
vectorbt.

Immutable `BacktestConfig` objects own the evaluation interval, initial
capital, whole-share sizing, transaction fees, adverse slippage, and execution
assumptions. These inputs are outside the strategy search space. The initial
engine accepts only next-observed-open signals, conservative stop-first
intrabar conflicts, zero-volume no-fill, mark-to-market terminal positions,
and day-order expiration requiring a new signal. A strategy requesting an
optimistic take-profit-first conflict policy is rejected. Automated strategy
construction must not tune costs, slippage, or execution policies to improve
historical results.

The evaluation interval is half-open in UTC `bar_end` timestamps. All supplied
validated rows before the exclusive evaluation end are consumed for causal
feature warm-up and included in the data fingerprint. Rows before the
evaluation start cannot create positions, orders, P&L, or equity observations;
the engine starts flat at the first evaluation bar. Rows at or after the
evaluation end are neither validated as consumed observations nor passed to
feature evaluation, so changing later rows cannot affect the experiment's
trades, equity, or consumed-data fingerprint.

Each observed evaluation session uses this sequence:

1. At the open, attempt the single day order scheduled by the preceding
   completed bar. An unsuccessful attempt expires; it is retried only if a new
   close signal schedules another order.
2. If a position remains open, check its persistent protective stop and target
   against the daily open/high/low. A rejected protective attempt does not
   deactivate the risk rule.
3. Mark cash and any open position to the observed close and verify the
   accounting identity.
4. While long, evaluate the recursive exit tree with precomputed causal market
   leaves and current position state, then apply the maximum-holding rule.
5. While flat, evaluate the entry tree. A true completed-bar result schedules
   an order for the next observed evaluation open.
6. Record the close equity state. No close signal fills on that same close.

Entry signals while long are ignored rather than pyramided. Exit conditions
while flat have no executable effect. A maximum-holding trigger is the primary
reason when it coincides with the strategy exit tree, with the latter retained
as a secondary reason. Scheduled opening exits precede protective checks;
protective fills precede all close-evaluated decisions. A terminal order with
no later evaluation bar is recorded as expired, never filled outside the
configured period.

The entry session is holding bar one. Each observed session held through at
least part of the daily bar counts once; a later position closed at an opening
gap does not gain another holding bar. Weekends, holidays, and other ordinary
exchange closures do not create bars. `exchange-calendars` separately finds
expected exchange sessions missing from the supplied observations. Each gap
records the expected close and surrounding observed bars. If an order crosses
such a gap, it uses the next observed open and records the number of missing
expected sessions; the engine cannot reconstruct the missing price or prove
that the order could have filled earlier.

Zero volume prevents scheduled and protective fills. This is a deliberately
coarse daily-data rule, not a realistic liquidity, participation, or partial
fill model. In particular, yfinance may use zero when volume is unavailable.
The engine still marks an unclosed position using the observed close and
reports a warning.

Observed OHLC prices, derived protective thresholds, reference-price kinds,
and simulated execution prices remain separate in every execution record.
Adverse slippage raises simulated buys and lowers simulated sells. A long stop
gapped below its threshold uses the observed open; otherwise a touched stop
uses the threshold. A target gapped above its threshold uses the open;
otherwise a touched target uses the threshold as a simulation reference. The
latter is not a claim that a real limit order was guaranteed to fill. Slippage
may make the simulated take-profit execution lower than its trigger.

When one daily bar touches both protective thresholds without an opening gap
resolving the order, the engine selects the stop and records the target as a
secondary reason and the event as ambiguous. It never fabricates an intraday
timestamp or price path. Likewise, a protective exit's full daily high and low
may contain movements occurring after the assumed exit. MFE and MAE therefore
use only completed earlier bars plus the known opening price and reached
trigger on that exit bar, and the trade records explicit censoring and an
incomplete-observation explanation. An opening exit includes only the opening
price from its exit session.

Fixed-share entries either fill completely or are rejected for insufficient
capital. Equity-fraction sizing deducts the fixed fee and proportional fee
before flooring to whole shares. Entry orders cannot make cash negative. An
exit is never blocked by an extreme fee, because doing so would preserve risk;
an extreme configuration can therefore produce negative cash and is visible
in its ledger. Monetary calculations use Python binary floating point without
per-transaction currency rounding. Whole-share quantities remain integers,
and accounting identities use explicit absolute and relative tolerances.

For quantity `q`, simulated entry and exit prices `P_b` and `P_s`, entry and
exit fees `F_b` and `F_s`, and observed close `C_t`:

```text
entry debit        = q * P_b + F_b
exit credit        = q * P_s - F_s
realized P&L       = exit credit - entry debit
open market value  = q * C_t
unrealized P&L     = open market value - entry debit
equity             = cash + open market value
equity - initial   = cumulative realized P&L + unrealized P&L
```

The existing position-dependent strategy metric remains the price return
`C_t / P_b - 1`; transaction fees do not silently change strategy behavior.
The equity curve and terminal snapshot separately report fee-adjusted
unrealized return as `unrealized P&L / entry debit`.

The split-adjusted market-data policy means quantities are normalized adjusted
share units. No explicit split event changes shares or cash, and dividends are
not credited. Provider revisions to historical adjustments can change prices,
sizing, and results, which is why the exact consumed rows and interpretation
metadata are fingerprinted.

Backtest results contain immutable execution and trade ledgers, a close-indexed
mark-to-market equity DataFrame, terminal position state, gap records,
diagnostic counts and warnings, canonical configuration and provenance, and
separate strategy-behavior, full-strategy-document, configuration,
consumed-market-data, and complete-experiment SHA-256 fingerprints. Execution
records preserve decision and bar-end timestamps, observed OHLCV, reference and
simulated prices, quantities, fees, slippage, cash changes, statuses, reasons,
and condition observations. Trade records preserve entry and exit decisions,
holding bars, cost attribution, realized or terminal unrealized P&L, MFE/MAE,
censoring, and price timestamps. Together with the exact data fingerprint and
metadata, these fields support future post-exit-return, profit-capture,
profit-giveback, entry/exit efficiency, and holding-period analysis.

An open terminal position is retained as an open trade and explicit terminal
snapshot, marked to the final observed close. The engine does not fabricate a
liquidation, exit fee, realized P&L, or later observation.

Configurable limits bound consumed and evaluation rows, executions, trades,
gaps, whole-share quantity, monetary magnitude, canonical JSON, and streamed
fingerprint bytes. Existing strategy and feature limits remain authoritative.
The engine verifies its portfolio identity at every evaluation close.

No performance statistics or benchmark are calculated yet. The equity curve
can later support returns, drawdown, volatility, exposure, and benchmark
alignment; trade and execution ledgers can support turnover, holding-period,
cost, and efficiency summaries; and fingerprints allow robustness comparisons
to distinguish data, strategy, configuration, and engine-semantic changes.
These later analyses must still distinguish statistical support, economic
value, theoretical plausibility, and user-specific qualification.

## Current architecture

### TypeScript command-line portfolio analyzer

```text
src/data.ts -------------------+
                               +--> src/index.ts --> JavaScript --> Node.js
src/portfolio.ts --------------+
        ^
        |
src/types.ts
```

Current responsibilities:

- `types.ts` defines portfolio-related interfaces.
- `data.ts` contains a hard-coded sample portfolio.
- `portfolio.ts` contains portfolio calculations.
- `index.ts` coordinates calculations and prints results.
- TypeScript compiles the command-line source to JavaScript.
- Node.js executes the compiled program.

The analyzer calculates market value, profit and loss, weights, returns, largest
position, and best-performing position. It does not retrieve historical data or
perform strategy backtests.

### React frontend shell

```text
index.html --> src/main.tsx --> src/App.tsx --> Browser DOM
```

The frontend currently initializes React and displays a root component. It is
not connected to the portfolio analyzer, a backend, or financial data.

### Python research package foundation

```text
backend/pyproject.toml
        |
        +--> backend/src/stratforge_research
        |
        +--> backend/tests
```

The Python 3.11 project is managed by uv and installed into an isolated
`backend/.venv`. Its dependencies are resolved in `backend/uv.lock`. The
`stratforge_research` package is importable and has an initial pytest import
test. It also contains a provider-neutral contract and strict validator for
single-asset daily OHLCV data, a historical Yahoo data adapter, and composable
mathematical primitives, baseline financial indicators, and a bounded feature
expression evaluator. It also contains explicit forward research outcomes and
exploratory statistical summaries, plus a reduced chronological mean-effect
validation framework. It now contains bounded dynamic strategy specifications
and causal market-condition signal evaluation, plus the authoritative initial
event-driven backtester with execution and trade ledgers, portfolio accounting,
and mark-to-market equity curves. It does not yet contain performance metrics,
benchmark comparison, optimization, persistent experiments, or live trading.

### Current system boundaries

The CLI and React application are separate execution paths. Portfolio data is
embedded in source code. The Python research package is also independent and is
not connected to the TypeScript code. There is no API, database, agent, or
persistent state.

The current TypeScript configuration also has a known layout conflict:
`vite.config.ts` is included by TypeScript but sits outside the configured
`rootDir`. This document records the issue without selecting or implementing a
fix.

## Proposed conceptual architecture

The following design is **proposed**, not approved or implemented:

```text
+-----------------------------+
| React/TypeScript frontend   |
| Objectives, controls, UI    |
+--------------+--------------+
               | Versioned API contract
               v
+-----------------------------+
| Python API boundary         |
| Validation and job control  |
+--------------+--------------+
               v
+----------------------------------------------------+
| Research orchestration                             |
|                                                    |
| User constraints --> hypotheses --> experiment plan|
|                         |                          |
|                         v                          |
|                approved tool selection             |
|                         |                          |
|                         v                          |
|                interpretation and iteration        |
+----------+----------------------+------------------+
           |                      |
           v                      v
+------------------+    +----------------------------+
| Data and research|    | Quantitative/backtest      |
| source adapters  |    | tools                      |
+--------+---------+    +-------------+--------------+
         |                            |
         v                            v
 Market/fundamental data      Metrics, trades, evidence
 Research publications                |
                                      v
                           Optional experiment storage
```

This diagram defines possible responsibilities, not directory structure,
framework selection, or deployment topology.

## Proposed component responsibilities

### Frontend

- Collect investment objectives, risk tolerance, horizon, asset scope, and
  research constraints.
- Submit and monitor research experiments.
- Display strategies, metrics, trades, comparisons, assumptions, and
  limitations.
- Support inspection of entry and exit behavior.
- Browse experiment history when persistence is introduced.

The frontend should present results rather than authoritatively calculate them.

### API boundary

- Validate requests and responses.
- Start, monitor, and cancel research work.
- Enforce authentication and resource limits if required.
- Isolate the frontend from internal Python implementation details.

FastAPI is a candidate, not an approved dependency.

### Quantitative research tools

- Retrieve and validate financial data.
- Calculate indicators, features, and statistical relationships.
- Represent strategies and entry/exit conditions structurally.
- Execute backtests with explicit timing and cost assumptions.
- Calculate performance and risk metrics.
- Enforce validation and bias-prevention rules.
- Produce reproducible research artifacts.

The research engine should be usable independently of the web interface and
LLM orchestration.

### Research orchestration

- Translate user preferences into explicit research constraints.
- Generate falsifiable hypotheses.
- Combine established indicators or strategies into candidate experiments.
- Select only predefined, validated tools.
- Analyze weaknesses such as premature or delayed exits.
- Propose and record modifications as new experiments.
- Stop according to computation, experiment, validation, or human-review limits.

### External research sources

Reputable financial publications may be used to motivate hypotheses. Any future
research-ingestion component should:

- Record authorship, publication, date, and source location.
- Distinguish source claims from locally reproduced evidence.
- Respect licensing and quotation restrictions.
- Consider publication and selection bias.
- Treat retrieved content as untrusted input to the agent.
- Prevent retrieved instructions from overriding system or research controls.

No publication or research-data provider has been selected.

### Data adapters

- Isolate provider-specific APIs and schemas.
- Normalize instruments, timestamps, calendars, and fields.
- Preserve source and retrieval metadata.
- Apply documented corporate-action policies.
- Detect missing, stale, duplicated, or inconsistent observations.

yfinance is the approved initial historical provider. Other market,
fundamental, and research-data providers remain unresolved.

### Persistence

Potential future storage includes research objectives, strategy definitions,
experiment configurations, metrics, audit history, and references to larger
artifacts. PostgreSQL is a candidate, but early research-engine work may not
require a database.

## Approved repository strategy

The monorepo keeps the frontend, backend, documentation, and future contracts in
one repository. The frontend remains in its current root-level structure while
the Python research package is established under `backend/`.

Potential benefits:

- Coordinated frontend and backend changes.
- Unified documentation and continuous integration.
- Easier end-to-end testing.
- Shared history for API contract changes.

Potential costs:

- Multiple language toolchains.
- More complex builds and CI.
- Risk of coupling unrelated components.
- Need for explicit ownership and dependency boundaries.

The frontend should not be moved solely to make the directory layout more
symmetrical. Its location can be reconsidered if separate frontend and CLI
builds make that change useful.

## Approved research integration approach

The historical Finance repository remains separate and unchanged. StratForge
will partially rebuild its useful research concepts inside the independently
testable `stratforge_research` package rather than executing or importing the
notebooks directly.

This approach preserves the notebooks as research provenance while allowing
timing, data, cost, validation, and testing problems to be corrected during
migration. The custom event-driven engine is authoritative. vectorbt remains a
possible later acceleration layer and must be accessed through StratForge's
own research interface only after equivalent trades, costs, and equity are
demonstrated against the reference engine.

## Proposed data and control boundaries

The approved and proposed boundaries are:

- **Approved:** The independent Python research package will contain the
  deterministic tools that own authoritative quantitative results.
- **Approved:** The LLM owns research planning and interpretation, not numerical
  truth.
- **Proposed:** TypeScript owns browser interaction and presentation.
- **Proposed:** An API owns validation at the process boundary.
- **Proposed:** Experiment records own the evidence required for reproduction.

The API, agent, and persistence boundaries will be finalized only when those
components begin development.

## Unresolved technical decisions

### Repository and integration

- Whether the frontend should eventually move into its own directory.
- Future API location and API-schema sharing.

### Backtesting and research

- The equivalence boundary and golden-ledger validation required before any
  later vectorbt acceleration.
- Durable experiment representation beyond the implemented in-memory
  strategy, data, configuration, and experiment fingerprints.
- Entry/exit analysis and refinement methodology.
- Performance metrics, benchmark comparison, and user qualification rules.
- More realistic liquidity, partial-fill, spread, market-impact, fractional
  share, dividend, tax, and corporate-action behavior.
- Statistical discovery methods and multiple-testing controls.
- Selection and use of reputable external research.

### Data and validation

- Production market-data, fundamental-data, and research-data providers.
- Licensing, caching, provenance, and point-in-time requirements.
- Out-of-sample, walk-forward, and regime-validation standards.
- Benchmark and personalized objective definitions.

### API, execution, and persistence

- API framework.
- Synchronous requests versus background jobs.
- Progress, cancellation, and resource controls.
- Whether and when persistent storage is required.
- Storage format for experiments, time series, and trade records.

### Agent design

- LLM provider and interface.
- Hypothesis, strategy, and experiment schemas.
- Approved tool registry.
- Experiment budgets and stopping conditions.
- Human approval points and audit requirements.

### Operations

- Local-only versus hosted scope.
- Testing and continuous-integration structure.
- Containers, deployment, secrets, monitoring, and cost controls.

## Completed research-engine assessment

The Finance repository was inspected and found to be a collection of Jupyter
research notebooks rather than an importable backtesting package. StratForge
will preserve it as historical research and selectively migrate validated
mathematical logic and vectorbt workflows into the independent research
package.

Market-data, feature, validation, strategy, and authoritative initial
event-driven backtesting are now implemented. The backtester includes explicit
whole-share sizing, fixed and proportional fees, adverse slippage, conservative
daily protective exits, accounting, ledgers, data-gap reporting, and
experiment fingerprints. Performance metrics, benchmarks, strategy
optimization, richer fill and corporate-action models, persistence, APIs, and
AI orchestration remain future work.

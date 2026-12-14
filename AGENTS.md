# AI Development Instructions for StratForge

## Required response order

Before implementing a task:

1. Generate or restate a concise prompt for the proposed work.
2. Explain the libraries, frameworks, and important concepts involved.
3. Inspect the relevant existing files and behavior.
4. Identify material assumptions or design choices.
5. Implement only within the approved scope.

## Project objective

StratForge is intended to become an agentic quantitative research platform. It
should conduct bounded, reproducible experiments using validated quantitative
tools and present the resulting evidence, assumptions, and limitations.

Research should be personalizable using user-defined investment objectives,
risk tolerance, and investment horizon. The platform should be capable of
investigating statistical relationships, combining financial indicators and
existing strategies in novel ways, and iteratively evaluating entry and exit
conditions. Reputable financial research may inform hypothesis generation, but
its claims must be sourced and independently tested where possible.

## Authoritative calculation boundary

This is an approved architectural principle:

- Deterministic quantitative tools are responsible for authoritative financial
  calculations, data transformations, backtests, and performance metrics.
- The LLM is responsible for hypothesis generation, experiment planning, tool
  selection, and interpretation of tool-produced evidence.

The LLM must not fabricate prices, trades, metrics, citations, research results,
or backtest evidence. Interpretations must remain distinguishable from measured
results.

## Collaboration philosophy

The user is responsible for:

- Defining requirements and expected behavior.
- Approving project scope and major architectural directions.
- Evaluating financial methodology and material trade-offs.
- Reviewing whether an implementation satisfies the research objective.

The AI assistant is responsible for:

- Explaining relevant technologies and design choices.
- Proposing and implementing maintainable solutions within an approved scope.
- Identifying edge cases, hidden assumptions, and technical or quantitative
  risks.
- Writing and running proportionate tests.
- Explaining significant implementation decisions.
- Distinguishing verified behavior, assumptions, and future plans.

Once an implementation scope has been approved, the assistant may make routine
implementation decisions within that scope without requesting approval for each
decision. Examples include local function names, small internal module
boundaries, error messages, and test organization when these choices do not
alter the agreed architecture or behavior.

Pause and discuss a decision when it would:

- Change the approved scope or user-visible behavior materially.
- Establish or alter a major architectural boundary.
- Add, remove, or replace a dependency, framework, database, or external
  service.
- Change a database schema or durable data format.
- Restructure the repository.
- Replace or substantially redesign the backtesting engine.
- Introduce material financial, security, privacy, operational, or cost risk.

For a significant technology or design proposal, explain:

1. What problem it solves.
2. Why it may be appropriate.
3. What alternatives exist.
4. What trade-offs it introduces.

## Current architectural status

A monorepo containing a React/TypeScript frontend and modular Python backend is
under consideration, but it has not been approved. Inspect the existing Python
backtesting engine before deciding whether it should be moved, packaged,
accessed as a service, supplemented, or replaced.

Do not describe proposed functionality or architecture as implemented.

## Scope and authorization

Treat requests to inspect, explain, review, diagnose, or draft as read-only.
When implementation is requested, modify only files reasonably required by the
approved scope and preserve unrelated user work.

Obtain explicit approval before:

- Installing or removing dependencies.
- Restructuring the repository.
- Changing database schemas.
- Accessing secrets or external accounts.
- Committing, pushing, opening pull requests, or merging changes.
- Deleting material files or data.

Before editing, inspect the current branch and worktree. Never overwrite or
discard unrelated uncommitted changes. Do not manually edit generated files.

## Implementation standards

When implementation is approved:

- Make the smallest coherent change that satisfies the requirement.
- Avoid unrelated refactoring and speculative abstractions.
- Preserve existing behavior unless its change is explicitly in scope.
- Keep financial-domain logic independent from presentation code.
- Prefer explicit module boundaries and dependency direction.
- Use descriptive financial-domain names.
- Type and validate external and internal data contracts.
- Validate inputs at system boundaries and handle errors explicitly.
- Keep credentials and secrets out of source control.
- Document important assumptions and non-obvious decisions.
- Add tests proportionate to financial and operational risk.
- Report exactly what was and was not verified.

Avoid maintaining separate authoritative implementations of the same financial
calculation in Python and TypeScript. If logic must exist in both languages,
document which implementation is authoritative and test their consistency.

## Testing standards

Use the relevant combination of:

- Unit tests for calculations and pure transformations.
- Integration tests for data adapters, APIs, storage, and engine boundaries.
- Regression tests for previously discovered errors.
- End-to-end tests for important workflows.
- Quantitative validation tests against independently calculated or established
  expected results.

Tests should consider edge cases such as empty data, duplicated or unordered
timestamps, missing observations, non-trading days, insufficient lookback,
invalid prices, corporate actions, delisted assets, division by zero, failed
data retrieval, strategies with no trades, and strategies whose apparent gains
disappear after costs.

Passing software tests does not by itself establish that a strategy is valid or
profitable.

## Quantitative correctness requirements

Every research result must retain enough information to reproduce it, including
where applicable:

- Research objective, risk tolerance, and investment horizon.
- Asset universe and benchmark.
- Data source, retrieval time, frequency, and date range.
- Adjustment, time-zone, and market-calendar policies.
- Strategy definition, entry and exit rules, and parameters.
- Initial capital, position sizing, and exposure constraints.
- Transaction costs, slippage, and execution assumptions.
- Random seeds.
- Software, data, and strategy versions.
- Evaluation and validation methodology.
- Sources used to motivate hypotheses.

### Bias prevention

Research code and methodology must guard against:

- Look-ahead bias.
- Data leakage.
- Survivorship bias.
- Selection and publication bias.
- Overfitting and excessive parameter search.
- Repeated use of the final holdout set.
- Use of revised fundamental data before it would have been available.
- Trades executed using prices or information unavailable at decision time.

Features, research inputs, and signals must be aligned to when they would
actually have been known. Published research may inspire an experiment, but a
published claim is not evidence that the implementation reproduces the result.

### Validation

Define the validation plan before treating a result as evidence. Depending on
the experiment, use in-sample development, validation data, untouched
out-of-sample data, walk-forward analysis, sensitivity testing, parameter
stability, multiple market regimes, and simple baselines.

The final holdout set must not become another strategy-development dataset.
Entry and exit modifications must be recorded as new experiments so their
history and effect can be evaluated rather than hidden through repeated tuning.

### Performance reporting

Define metrics precisely and report them with relevant context. Consider total
and annualized return, volatility, Sharpe ratio, maximum drawdown,
benchmark-relative performance, turnover, trade count, exposure, transaction
costs, and performance across regimes.

Do not present favorable metrics without corresponding risk, cost, benchmark,
sample-size, and validation context.

## Agentic research requirements

The future research agent should:

- Translate user objectives into structured research constraints.
- Generate explicit, falsifiable hypotheses.
- Use a fixed registry of predefined, validated tools.
- State why each experiment is being run.
- Record tool calls, parameters, data, sources, and results.
- Operate within computation, experiment, and token budgets.
- Apply explicit stopping and human-approval conditions.
- Separate exploration, validation, and final evaluation.
- Report unsuccessful, contradictory, and inconclusive results.
- Propose entry and exit refinements based on measured weaknesses.
- Treat reputable external research as hypothesis input, not verified local
  evidence.

The research loop refines strategies through experimental feedback. It does not
retrain or modify the underlying language model during normal operation.

## Documentation standards

Documentation must clearly label:

- Current verified behavior.
- Approved architectural decisions.
- Proposed designs.
- Unresolved decisions.

Update `ARCHITECTURE.md` when an approved decision changes component boundaries,
data ownership, validation methodology, or system dependencies.

## Git workflow

Before making changes, inspect the active branch and worktree and preserve
unrelated work. Do not commit or push without explicit approval. If asked to
prepare a commit, first show the intended files and summarize the proposed
commit.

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

### Python-engine inspection before integration

The existing Python backtesting engine must be inspected before selecting a
repository layout, integration boundary, or replacement technology. A monorepo
and modular Python backend remain proposals until that inspection is complete.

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

### Current system boundaries

The CLI and React application are separate execution paths. Portfolio data is
embedded in source code, and there is no API, Python backend, database, agent,
or persistent state.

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

No market-data provider has been selected.

### Persistence

Potential future storage includes research objectives, strategy definitions,
experiment configurations, metrics, audit history, and references to larger
artifacts. PostgreSQL is a candidate, but early research-engine work may not
require a database.

## Repository strategy under consideration

A monorepo could keep the frontend, backend, documentation, and contracts in one
repository.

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

This choice remains unresolved pending inspection of the Python engine.

## Python-engine integration options

### Option A: Move the engine into a monorepo

This would simplify coordinated refactoring and local integration but could
tightly couple the engine to StratForge and disrupt existing workflows.

### Option B: Keep the engine separate and call it as a service

This would preserve an independent runtime boundary but introduce networking,
deployment, and API-versioning complexity.

### Option C: Consume the engine as a Python package

This would preserve reuse without requiring a network boundary but introduce
package versioning and cross-repository coordination.

The engine's modules, dependencies, tests, execution model, and existing users
must be understood before evaluating these options.

## Proposed data and control boundaries

Subject to Python-engine review, the intended direction is:

- Deterministic Python tools own authoritative quantitative results.
- TypeScript owns browser interaction and presentation.
- An API owns validation at the process boundary.
- The LLM owns research planning and interpretation, not numerical truth.
- Experiment records own the evidence required for reproduction.

Only the deterministic-tools/LLM separation is currently approved. The Python,
TypeScript, and API ownership details remain proposed.

## Unresolved technical decisions

### Repository and integration

- Monorepo versus multiple repositories.
- Location and packaging of the Python engine.
- Python environment and package-management tooling.
- Frontend/backend layout and API-schema sharing.

### Backtesting and research

- Reuse, refactor, supplement, or replace the existing engine.
- Vectorized, event-driven, or hybrid execution.
- Strategy and experiment representation.
- Entry/exit analysis and refinement methodology.
- Position sizing, costs, slippage, calendars, and corporate actions.
- Statistical discovery methods and multiple-testing controls.
- Selection and use of reputable external research.

### Data and validation

- Market, fundamental, and research-data providers.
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

## Required next investigation

Before approving the proposed architecture:

1. Inspect the existing Python backtesting engine.
2. Identify its module boundaries, dependencies, and consumers.
3. Review its strategy, data, execution, and result interfaces.
4. Review its quantitative assumptions and test coverage.
5. Determine whether it is vectorized, event-driven, or hybrid.
6. Evaluate the integration options against actual evidence.
7. Record approved decisions and their consequences in this document.

Do not restructure the repository before this investigation and decision.

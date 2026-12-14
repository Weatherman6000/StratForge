# StratForge

StratForge is an experimental agentic quantitative research platform for
developing, backtesting, evaluating, and refining systematic trading strategies.
Its goal is to help users investigate financial assets through reproducible
experiments rather than produce unsupported stock recommendations.

The platform is intended to combine deterministic quantitative tools with an
LLM-assisted research workflow. Quantitative tools are responsible for
authoritative calculations and backtest results. The LLM is responsible for
hypothesis generation, experiment planning, tool selection, and interpretation.

## Project status

StratForge is in early development. The repository currently contains:

- A TypeScript command-line portfolio analyzer.
- Typed models for portfolio positions and analysis results.
- Calculations for market value, profit and loss, portfolio weight, position
  return, total return, largest position, and best-performing position.
- A hard-coded sample portfolio.
- A minimal React and TypeScript frontend shell configured with Vite.

The current frontend is not connected to a backend or the portfolio analyzer.
Historical backtesting, financial-data retrieval, agentic research, and
persistent experiment history are proposed capabilities, not implemented
features.

## Intended capabilities

StratForge is intended to support a bounded quantitative research process that
can:

- Personalize research around a user's investment objectives, risk tolerance,
  and investment horizon.
- Retrieve and validate historical market, fundamental, and other relevant
  financial data.
- Analyze price, volume, volatility, momentum, and fundamental characteristics.
- Discover statistical relationships, financial signals, and novel
  combinations of established indicators and strategies.
- Incorporate reputable financial research into testable hypotheses while
  preserving source provenance and distinguishing published claims from
  independently reproduced results.
- Construct and backtest strategies with configurable entry and exit rules.
- Evaluate and iteratively refine entry and exit conditions based on empirical
  results.
- Compare strategies using return, risk, drawdown, benchmark, trade, and cost
  metrics.
- Validate findings using realistic costs, out-of-sample testing, and safeguards
  against overfitting, data leakage, and look-ahead bias.
- Present evidence, visualizations, assumptions, and limitations through an
  interactive dashboard.

## Technology direction

Current technologies:

- TypeScript
- React and ReactDOM
- Vite
- Node.js and npm

Technologies under consideration:

- Python for quantitative research and agent orchestration
- NumPy, pandas, and SciPy for numerical and statistical work
- The existing Python backtesting engine and/or a library such as vectorbt
- FastAPI or an alternative API framework
- PostgreSQL or another experiment-storage approach
- An LLM API for research planning and interpretation

A monorepo containing a React/TypeScript frontend and modular Python backend is
under consideration, but it is not an approved architectural decision. The
existing Python backtesting engine will be inspected before its integration
approach or supporting technologies are selected.

## Development roadmap

### 1. Documentation and architecture review

- Document the current system and intended research methodology.
- Inspect the existing Python backtesting engine.
- Decide repository, integration, and authoritative data boundaries.

### 2. Quantitative research foundation

- Adapt or integrate a modular backtesting engine.
- Establish financial-data, strategy, metric, and validation contracts.
- Add reproducible research tools and quantitative correctness tests.

### 3. Bounded research agent

- Add structured hypothesis generation and experiment planning.
- Give the agent access only to predefined, validated tools.
- Add experiment budgets, stopping conditions, audit history, and iterative
  refinement.

### 4. Full-stack research platform

- Connect the React frontend to the quantitative backend.
- Add research controls, visualizations, comparisons, and result inspection.
- Introduce persistent experiment history when justified by the workflow.

## Development principles

StratForge prioritizes correctness, reproducibility, modularity, maintainability,
explicit assumptions, and honest reporting of limitations. See
`ARCHITECTURE.md` for technical decisions and `AGENTS.md` for AI-assisted
development and quantitative correctness requirements.

## Disclaimer

StratForge is a research and educational project. Backtested performance does
not guarantee future results, and its output should not be treated as
personalized financial advice.

# BenchmarkCAT

<div align="center">

**Computerized Adaptive Testing for LLM Benchmarks**

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

*A comprehensive framework for evaluating Large Language Models using Item Response Theory (IRT) and Computerized Adaptive Testing (CAT)*

</div>

---

## Features

- **Full catsim Integration**: All 14 selectors, 7 estimators, and 4 stopping criteria
- **Multi-LLM Support**: OpenAI, Claude, Gemini, LMStudio, Ollama
- **Pydantic Configuration**: Type-safe, validated configuration with YAML/JSON support
- **Async API**: Efficient concurrent testing
- **Visualization**: Built-in plotting for test results
- **Extensible**: Easy to add custom selectors, estimators, and providers

## Installation

```bash
pip install benchmarkcat
```

Or from source:

```bash
git clone https://github.com/yourusername/benchmarkcat.git
cd benchmarkcat
pip install -e .
```

## Quick Start

### Basic Usage

```python
import asyncio
from benchmarkcat import CATEngine, ItemBank, CATConfig, LLMConfig

async def main():
    # Load item bank
    item_bank = ItemBank.from_csv("item_bank.csv", encoding="utf-8")
    
    # Configure CAT
    cat_config = CATConfig(
        selector={"type": "MaxInfoSelector"},
        estimator={"method": "bounded"},
        stopper={"type": "MaxItemStopper", "max_items": 20}
    )
    
    # Configure LLM
    llm_config = LLMConfig(
        provider="openai",
        model="gpt-4o-mini",
        api_key="your-api-key"  # or use OPENAI_API_KEY env var
    )
    
    # Run test
    engine = CATEngine(cat_config, llm_config, item_bank)
    result = await engine.run_test()
    
    print(result.summary())

asyncio.run(main())
```

### Using Different LLM Providers

```python
# OpenAI
llm_config = LLMConfig(
    provider="openai",
    model="gpt-4o",
    api_key="sk-..."
)

# Claude
llm_config = LLMConfig(
    provider="claude",
    model="claude-3-5-sonnet-20241022",
    api_key="sk-ant-..."
)

# Gemini
llm_config = LLMConfig(
    provider="gemini",
    model="gemini-pro",
    api_key="..."
)

# Local - LMStudio
llm_config = LLMConfig(
    provider="lmstudio",
    base_url="http://localhost:1234/v1"
)

# Local - Ollama
llm_config = LLMConfig(
    provider="ollama",
    model="llama2",
    base_url="http://localhost:11434"
)
```

### Configuration Options

#### Selectors (12 types)

| Selector | Description | Key Parameters |
|----------|-------------|----------------|
| `MaxInfoSelector` | Maximum information at current θ | `r_max` |
| `RandomSelector` | Random selection | - |
| `LinearSelector` | Predefined order | `indexes` |
| `RandomesqueSelector` | Random from top-n | `bin_size` |
| `IntervalInfoSelector` | Maximize interval info | `interval` |
| `UrrySelector` | Urry's method | - |
| `The54321Selector` | 5-4-3-2-1 method | - |
| `ClusterSelector` | Cluster-based | `clusters`, `method` |
| `AStratSelector` | α-stratified | `test_size` |
| `AStratBBlockSelector` | α-strat + b-blocking | `test_size` |
| `MaxInfoStratSelector` | Max info stratification | `test_size` |
| `MaxInfoBBlockSelector` | MIS + b-blocking | `test_size` |

#### Estimators (7 methods)

| Method | Description | Speed | Accuracy |
|--------|-------------|-------|----------|
| `bounded` | scipy bounded optimization | ★★★★★ | ★★★★★ |
| `brent` | Brent's method | ★★★★★ | ★★★★★ |
| `golden` | Golden-section search | ★★★★☆ | ★★★★☆ |
| `golden2` | Improved golden | ★★★★☆ | ★★★★☆ |
| `ternary` | Ternary search | ★★★☆☆ | ★★★★☆ |
| `dichotomous` | Binary search | ★★★☆☆ | ★★★★☆ |
| `fibonacci` | Fibonacci search | ★★★★☆ | ★★★★☆ |

#### Stopping Criteria (4 types)

| Stopper | Description | Key Parameters |
|---------|-------------|----------------|
| `MaxItemStopper` | Fixed test length | `max_items` |
| `MinErrorStopper` | Target precision | `min_error` |
| `TestLengthStopper` | Min/max bounds | `min_items`, `max_items` |
| `ConfidenceIntervalStopper` | CI-based stopping | `confidence`, `interval_bounds` |

### Visualization

```python
from benchmarkcat import visualize_result

# Generate combined visualization
fig = visualize_result(result, plot_type="combined", save_path="results.png")

# Or individual plots
fig = visualize_result(result, plot_type="theta")
fig = visualize_result(result, plot_type="sem")
fig = visualize_result(result, plot_type="responses")
```

### YAML Configuration

```yaml
# config.yaml
initialization:
  method: fixed
  initial_theta: 0.0

selector:
  type: MaxInfoSelector
  r_max: 1.0

estimator:
  method: bounded
  precision: 4
  use_dodd: true

stopper:
  type: MinErrorStopper
  min_error: 0.3
  max_items: 30
```

```python
cat_config = CATConfig.from_yaml("config.yaml")
```

## Item Bank Format

### CSV Format

```csv
Question,Key,a,b,c,d
"What is 2+2?",A,1.0,-1.0,0.0,1.0
"Capital of France?",B,1.2,0.0,0.0,1.0
...
```

### JSON Format

```json
{
  "items": [
    {
      "question": "What is 2+2?",
      "answer": "A",
      "a": 1.0,
      "b": -1.0,
      "c": 0.0,
      "d": 1.0
    }
  ]
}
```

## API Reference

### CATEngine

```python
engine = CATEngine(cat_config, llm_config, item_bank)

# Run single test
result = await engine.run_test()

# Run batch tests
results = await engine.run_tests_batch(n_tests=10)

# Create session for manual control
session = engine.create_session()
```

### CATResult

```python
result.final_theta      # Final ability estimate
result.final_sem        # Final standard error
result.ci_lower         # 95% CI lower bound
result.ci_upper         # 95% CI upper bound
result.num_items        # Items administered
result.accuracy         # Response accuracy
result.test_duration    # Test duration (seconds)
result.theta_estimates  # History of theta estimates
result.sem_history      # History of SEM values
result.administered_items  # Indices of administered items
result.responses        # Binary responses (0/1)
result.detailed_log     # Step-by-step log
result.stop_reason      # Why test stopped
```

## Development

### Setup

```bash
git clone https://github.com/yourusername/benchmarkcat.git
cd benchmarkcat
pip install -e ".[dev]"
```

### Run Tests

```bash
pytest tests/ -v
```

### Type Checking

```bash
mypy src/benchmarkcat
```

## License

MIT License - see [LICENSE](LICENSE) for details.

## Citation

If you use BenchmarkCAT in your research, please cite:

```bibtex
@software{benchmarkcat2024,
  title = {BenchmarkCAT: Computerized Adaptive Testing for LLM Benchmarks},
  author = {Your Name},
  year = {2024},
  url = {https://github.com/yourusername/benchmarkcat}
}
```

## Acknowledgments

- [catsim](https://github.com/douglasrizzo/catsim) - CAT simulation library
- [pydantic](https://pydantic-docs.helpmanual.io/) - Data validation

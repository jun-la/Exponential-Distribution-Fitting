# CLAUDE.md - AI Assistant Guide for Exponential Distribution Fitting

## Project Overview

**Exponential Distribution Fitting** is a Python library for fitting exponential distributions to data, generating sample data, and performing statistical analysis. The library provides a clean, object-oriented API with comprehensive statistical methods, visualization capabilities, and robust file I/O functionality.

### Purpose
- Fit exponential distributions using maximum likelihood estimation (MLE)
- Perform statistical analysis and goodness-of-fit testing
- Visualize distributions with histograms and Q-Q plots
- Load and process data from various file formats (CSV, TSV, text)

### Key Characteristics
- Production-ready statistical library
- Educational/research-oriented
- Pure Python with scientific computing stack
- Well-tested with comprehensive test suite (25+ test cases)
- Minimal dependencies, focused functionality

## Codebase Structure

```
Exponential-Distribution-Fitting/
├── exponential_fit.py          # Core library (main module, ~450 lines)
├── test_exponential_fit.py     # Unit test suite (25 test cases, ~500 lines)
├── example_usage.py            # Usage examples and demonstrations (~270 lines)
├── setup.py                    # Package configuration
├── requirements.txt            # Python dependencies
├── README.md                   # User documentation
├── PROJECT_SUMMARY.md          # Project summary (auto-generated)
├── FILE_READING_SUMMARY.md     # File I/O documentation
├── .gitignore                  # Git ignore patterns (comprehensive)
└── sample_data.*              # Sample data files (CSV, TSV, TXT)
```

### File Responsibilities

**exponential_fit.py** - The single core module containing:
- `ExponentialFitter` class (main API)
- Convenience functions: `fit_exponential_distribution()`, `fit_exponential_from_file()`, `fit_exponential_from_simple_text()`
- All statistical, file I/O, and visualization functionality
- Standalone executable example in `__main__`

**test_exponential_fit.py** - Complete test suite:
- Multiple test classes organized by functionality
- Edge case testing (single values, negative data, empty data)
- Statistical validation tests
- File I/O tests
- Visualization tests (non-blocking)

**example_usage.py** - Seven comprehensive examples:
- Basic usage, external data fitting
- Statistical analysis, edge cases
- Visualization, accuracy comparison
- File reading demonstrations

## Core Components

### ExponentialFitter Class

The main class providing all functionality:

```python
class ExponentialFitter:
    def __init__(self, data=None)
    def generate_sample_data(lambda_param, sample_size, random_state)
    def fit_exponential(data=None)
    def goodness_of_fit_test(alpha=0.05)
    def plot_fit(bins=50, figsize=(12, 8))
    def get_summary_stats()
    def load_data_from_file(file_path, column, delimiter, skip_rows, header, encoding)
    def load_data_from_simple_text(file_path, encoding)
```

**Key attributes:**
- `self.data`: NumPy array of input data
- `self.lambda_hat`: Fitted rate parameter (λ)
- `self.fitted_dist`: scipy.stats distribution object
- `self.fit_results`: Dictionary of fit results

### Mathematical Foundation

**Exponential Distribution:**
- PDF: f(x) = λe^(-λx) for x ≥ 0
- Mean: E[X] = 1/λ
- Variance: Var[X] = 1/λ²
- Standard Deviation: σ = 1/λ

**Maximum Likelihood Estimation:**
- λ̂ = 1/x̄ (where x̄ is sample mean)
- This is the optimal unbiased estimator

**Implementation location:** `exponential_fit.py:195-238` (fit_exponential method)

### Data Processing Pipeline

1. **Data Input** → Load from file or accept array
2. **Validation** → Remove non-positive values, check for empty data
3. **Fitting** → Calculate MLE estimate (λ̂ = 1/mean)
4. **Testing** → Kolmogorov-Smirnov goodness-of-fit test
5. **Visualization** → Histogram + Q-Q plot

## Dependencies

Required packages (requirements.txt):
```
numpy>=1.21.0       # Numerical computing, array operations
scipy>=1.7.0        # Statistical functions, distributions
matplotlib>=3.5.0   # Plotting and visualization
pandas>=1.3.0       # Data manipulation, file reading
```

**Python version:** ≥3.7 (supports 3.7 through 3.11+)

**Dev dependencies** (setup.py extras):
- pytest, pytest-cov
- black, flake8

## Testing Conventions

### Test Organization

Tests are organized into functional classes in `test_exponential_fit.py`:

```python
class TestExponentialFitter         # Core functionality
class TestStatisticalProperties     # Statistical validation
class TestEdgeCases                 # Edge cases and error handling
class TestFileReading               # File I/O functionality
class TestVisualization             # Plotting (non-blocking)
```

### Running Tests

```bash
# Run all tests
python test_exponential_fit.py

# Run specific test class
python -m unittest test_exponential_fit.TestExponentialFitter

# Run with pytest (if installed)
pytest test_exponential_fit.py -v
```

### Test Patterns

**1. Data Generation Tests:**
- Validate parameters (positive lambda, positive sample size)
- Check random state reproducibility
- Verify output shape and type

**2. Fitting Tests:**
- Test with various data types (list, array, DataFrame)
- Edge cases: single values, all negative, mixed data
- Accuracy validation with known distributions

**3. Statistical Tests:**
- Kolmogorov-Smirnov goodness-of-fit
- Verify theoretical properties (mean = std = 1/λ)
- Skewness and kurtosis checks

**4. File I/O Tests:**
- CSV/TSV with headers and without
- Simple text files with comments
- Auto-delimiter detection
- Error handling (missing files, invalid columns)

**5. Visualization Tests:**
- Non-blocking plots (plt.ioff())
- Figure creation validation
- No hanging processes

### Key Testing Principle

All tests must be:
- **Deterministic** - Use `random_state` for reproducibility
- **Independent** - No test dependencies
- **Fast** - Complete suite runs in seconds
- **Comprehensive** - Cover edge cases and error paths

## Code Conventions and Standards

### Code Style

**Formatting:**
- 4-space indentation
- Maximum line length: ~100 characters (flexible)
- PEP 8 compliant
- Use black formatter for consistency

**Naming:**
- `snake_case` for functions, methods, variables
- `PascalCase` for classes
- Descriptive names (e.g., `lambda_hat`, `fit_results`, not `lh`, `fr`)

**Docstrings:**
- All public methods have comprehensive docstrings
- Format: Google-style or NumPy-style
- Include Parameters, Returns, Raises sections
- Mathematical notation in docstrings where appropriate

**Example:**
```python
def fit_exponential(self, data=None):
    """
    Fit exponential distribution to data using maximum likelihood estimation.

    Parameters:
    -----------
    data : array-like, optional
        Data to fit. If None, uses self.data

    Returns:
    --------
    dict
        Dictionary containing fit results
    """
```

### Error Handling

**Pattern: Validate early, fail fast**

```python
# Check for None/empty data
if self.data is None:
    raise ValueError("No data provided for fitting")

# Validate parameters
if lambda_param <= 0:
    raise ValueError("Lambda parameter must be positive")

# Handle edge cases gracefully
data_clean = self.data[self.data > 0]
if len(data_clean) == 0:
    raise ValueError("No positive values in data for exponential fitting")
```

**Common exceptions:**
- `ValueError` - Invalid input data or parameters
- `FileNotFoundError` - Missing data files
- Custom exceptions avoided (use standard library)

### Warnings

Warnings are suppressed at module level:
```python
import warnings
warnings.filterwarnings('ignore')
```

This is intentional to avoid scipy/matplotlib warnings in production use.

## Key Patterns and Practices

### 1. Constructor Pattern

```python
class ExponentialFitter:
    def __init__(self, data=None):
        self.data = np.array(data) if data is not None else None
        self.lambda_hat = None
        self.fitted_dist = None
        self.fit_results = {}
```

- Lazy initialization (data optional)
- State tracked in instance attributes
- Results cached in dictionaries

### 2. Method Chaining Pattern

```python
fitter = ExponentialFitter()
data = fitter.generate_sample_data(lambda_param=1.5, sample_size=1000)
results = fitter.fit_exponential()
gof = fitter.goodness_of_fit_test()
```

- Methods operate on instance state
- Results stored in instance for later access
- Enables progressive analysis workflow

### 3. Convenience Functions

High-level functions for common workflows:

```python
# One-step fitting
fitter = fit_exponential_distribution(data, plot=True)

# One-step file reading and fitting
fitter = fit_exponential_from_file("data.csv", column="values", plot=True)
```

These wrap the class API for simplicity.

### 4. Data Cleaning Pattern

Exponential distribution requires x > 0:

```python
# Always filter to positive values
data_clean = self.data[self.data > 0]

# Track what was removed
self.fit_results = {
    'original_size': len(self.data),
    'sample_size': len(data_clean),
    'removed_negative': len(self.data) - len(data_clean)
}
```

### 5. Visualization Pattern

```python
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
# ... create plots ...
plt.tight_layout()
plt.show()
return fig
```

- Always return figure object
- Use tight_layout() for spacing
- Provide configurable figsize
- Two-panel layout (histogram + Q-Q plot)

## File I/O Handling

### Supported Formats

**1. CSV/TSV Files with Headers:**
```python
fitter.load_data_from_file(
    "data.csv",
    column="values",    # Column name or index
    header=0,          # Header row (0-indexed)
    delimiter=","      # Optional (auto-detected if None)
)
```

**2. Simple Text Files:**
```python
fitter.load_data_from_simple_text("data.txt")
# Format: one number per line
# Lines starting with # are comments
```

### Auto-Detection Logic

Delimiter auto-detection (exponential_fit.py:94-105):
1. Read first line
2. Check for tab, comma, semicolon
3. Fall back to pandas auto-detection

### File Reading Patterns

**Using pandas for robustness:**
```python
df = pd.read_csv(file_path, delimiter=delimiter, skiprows=skip_rows,
                 header=header, encoding=encoding)

# Handle missing values
data = pd.to_numeric(data, errors='coerce')
data = data[~pd.isna(data)]
```

**Error handling:**
- `FileNotFoundError` - File doesn't exist
- `ValueError` - Invalid column, empty file, no valid data
- `pd.errors.ParserError` - Malformed file

## Common Development Tasks

### Adding a New Statistical Test

1. Add method to `ExponentialFitter` class
2. Follow existing pattern (return dict with results)
3. Add corresponding test in `test_exponential_fit.py`
4. Update docstring with test description
5. Add example in `example_usage.py` (optional)

### Adding File Format Support

1. Add new method or extend `load_data_from_file()`
2. Add auto-detection logic if applicable
3. Add test cases with sample data file
4. Update README.md file format documentation
5. Create sample file in repository

### Modifying Fitting Algorithm

1. Locate `fit_exponential()` method (exponential_fit.py:195)
2. Modify MLE calculation or add alternative method
3. Update `fit_results` dictionary structure
4. Update tests to validate new behavior
5. Update docstring and README mathematical background

### Adding Visualization Options

1. Modify `plot_fit()` method (exponential_fit.py:272)
2. Add parameters for customization
3. Maintain backward compatibility (default parameters)
4. Test in `TestVisualization` class (use plt.ioff())
5. Add example demonstrating new feature

## AI Assistant Guidelines

### When Working on This Codebase

**DO:**
- Read existing code before proposing changes
- Maintain consistency with existing patterns
- Add tests for new functionality
- Update docstrings when changing signatures
- Preserve the simple, focused nature of the library
- Use NumPy/SciPy idiomatic code
- Handle edge cases (empty data, single values, negative values)

**DON'T:**
- Add unnecessary dependencies
- Over-engineer solutions
- Break backward compatibility without discussion
- Skip test coverage for new features
- Add features outside the project scope
- Modify the core MLE algorithm without strong justification
- Add emojis to code or documentation (unless explicitly requested)

### Code Review Checklist

Before submitting changes, verify:

- [ ] All tests pass: `python test_exponential_fit.py`
- [ ] New functionality has corresponding tests
- [ ] Docstrings updated for modified functions
- [ ] README.md updated if API changed
- [ ] Code follows existing style conventions
- [ ] No new dependencies added (or justified if necessary)
- [ ] Edge cases handled (None, empty, negative values)
- [ ] No breaking changes to existing API
- [ ] Example in `example_usage.py` if significant feature

### Understanding the Flow

**Typical usage flow:**
```
1. Create ExponentialFitter instance
2. Load/generate data
3. Fit exponential distribution (calculates λ̂)
4. Optional: goodness-of-fit test
5. Optional: get summary statistics
6. Optional: visualize results
```

**Key state transitions:**
- `self.data` = None → loaded with data
- `self.lambda_hat` = None → calculated during fit
- `self.fitted_dist` = None → created during fit
- `self.fit_results` = {} → populated during fit

### Common Modification Scenarios

**Scenario 1: User wants to add confidence intervals**
- Location: Add method to `ExponentialFitter` class
- Use scipy.stats for interval calculation
- Return dict with lower/upper bounds
- Add to `get_summary_stats()` output

**Scenario 2: User wants different distribution**
- This is out of scope (library is exponential-specific)
- Suggest creating separate module/library
- Could discuss extensibility architecture

**Scenario 3: User wants batch processing**
- Add class method or standalone function
- Iterate over files/datasets
- Return list of ExponentialFitter objects or summary DataFrame
- Add tests with multiple files

**Scenario 4: Performance optimization needed**
- Profile first: `python -m cProfile script.py`
- Likely bottleneck: plotting (not fitting)
- MLE calculation is already O(n) optimal
- Consider vectorization, avoiding repeated calculations

### Testing Strategy for Changes

**For bug fixes:**
1. Write test that reproduces bug
2. Verify test fails
3. Fix bug
4. Verify test passes
5. Check no regressions in other tests

**For new features:**
1. Write tests first (TDD approach)
2. Implement feature
3. Verify all tests pass
4. Add edge case tests
5. Add integration example

### Repository Context

**Git workflow:**
- Main branch: Not specified in git status
- Current branch: `claude/claude-md-miawi3x7z3p249bw-01EQDWEpAvuMEqpMNZEATHrn`
- Recent commits focus on file upload functionality
- Use descriptive commit messages

**Deployment:**
- PyPI package name: `exponential-fit`
- Version: 1.0.0 (setup.py)
- Entry point: `exponential-fit` command (defined but not implemented)

## Quick Reference

### Key File Locations

- Main module: `exponential_fit.py`
- Tests: `test_exponential_fit.py`
- Examples: `example_usage.py`
- Dependencies: `requirements.txt`
- Package config: `setup.py`

### Common Commands

```bash
# Install dependencies
pip install -r requirements.txt

# Run tests
python test_exponential_fit.py

# Run examples
python example_usage.py

# Run main module demo
python exponential_fit.py

# Install package locally
pip install -e .

# Format code (if black installed)
black exponential_fit.py test_exponential_fit.py example_usage.py
```

### Important Code Locations

- MLE calculation: `exponential_fit.py:222-223`
- KS test: `exponential_fit.py:240-270`
- Plotting: `exponential_fit.py:272-312`
- File reading: `exponential_fit.py:57-193`
- Class definition: `exponential_fit.py:11-346`

## Mathematical Notes for AI Assistants

### Understanding the Statistics

**Maximum Likelihood Estimation:**
The MLE for exponential distribution has a closed-form solution:
- Given data x₁, x₂, ..., xₙ
- Log-likelihood: L(λ) = n·log(λ) - λ·Σxᵢ
- Maximizing gives: λ̂ = n / Σxᵢ = 1 / x̄

**Properties:**
- MLE is unbiased and efficient
- Variance of λ̂: Var(λ̂) = λ² / n
- Asymptotically normal: √n(λ̂ - λ) → N(0, λ²)

**Goodness of Fit:**
- Kolmogorov-Smirnov test compares empirical CDF to theoretical CDF
- Test statistic: D = max|F_empirical(x) - F_theoretical(x)|
- Null hypothesis: data follows specified exponential distribution
- p-value < α → reject null (data doesn't fit)

### When to Suggest Alternatives

If user's data shows:
- Mean ≠ Standard Deviation → May not be exponential
- Negative values → Not suitable for exponential
- Heavy tails → Consider Pareto or power-law
- Right-skewed but not exponential → Consider Gamma or Weibull

## Conclusion

This library is a focused, well-tested tool for exponential distribution fitting. When working with it:

1. Respect the simple, focused design
2. Maintain statistical rigor
3. Keep dependencies minimal
4. Test thoroughly
5. Document clearly
6. Follow established patterns

The codebase is production-ready but welcomes improvements that align with its core mission: making exponential distribution fitting accessible, reliable, and easy to use.

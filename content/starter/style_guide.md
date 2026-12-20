# Course Coding Style Guide (Scientific Computing with Python)

## Core principles
- **Reproducible**: fixed seeds when randomness is used; record versions; keep inputs/outputs.
- **Verifiable**: include sanity checks and cross-checks; do not trust a single run.
- **Readable**: clear names, small functions, docstrings, and consistent plotting.

## Arrays and shapes
- Always document expected shapes in docstrings.
- Prefer 1D arrays for state vectors when possible: `y.shape == (d,)`.
- For time series, prefer `(n_time, d)` for a trajectory matrix.

## Plots
- Label axes with units when applicable.
- Include legends for multi-line plots.
- Use `plt.tight_layout()`.

## Randomness
- Use NumPy Generator: `rng = np.random.default_rng(seed)`
- Store the seed used in the notebook/report.

## Verification checklist (required in submissions)
Include a short section at the end of each notebook/report:
1. **Sanity checks** (conservation, sign, bounds, units)
2. **Cross-check** (method comparison; solver tolerances; alternative implementation)
3. **Validation** (synthetic recovery; held-out test; known limiting case)
4. **Sensitivity/uncertainty** (bootstrap, perturbation, Monte Carlo convergence)

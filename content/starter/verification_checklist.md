# Verification Checklist

Use this for your team project, where the report must show how you verified your results. For assignments it is optional, but a good habit.

## A. Sanity checks (always)
- [ ] Units/scale are reasonable (order-of-magnitude check).
- [ ] State variables respect constraints (e.g., nonnegativity).
- [ ] Conservation laws verified when applicable (e.g., S+I+R=N).
- [ ] Limiting cases checked (e.g., β=0, γ=0).

## B. Cross-check (at least one)
- [ ] Compare two solvers/methods (Euler vs RK4 vs solve_ivp).
- [ ] Tolerance study (rtol/atol).
- [ ] Compare to a reference implementation or analytic solution (when available).

## C. Validation (at least one, when fitting a model to data)
- [ ] Fit-to-synthetic recovery test (known ground truth).
- [ ] Held-out prediction / train-test split (no leakage).
- [ ] Residual diagnostics (plot residuals; check structure).

## D. Uncertainty / sensitivity (at least one for projects)
- [ ] Bootstrap CI / predictive bands
- [ ] Parameter perturbation or local sensitivity
- [ ] Monte Carlo convergence (stochastic simulations)

## Evidence (what you include)
- A short table or plot for each checked item, plus 1–3 sentences interpreting it.

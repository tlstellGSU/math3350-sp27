---
title: "Assignment 7: Optimization; Solving Differential Equations"
---

This assignment goes with Chapters 7 and 8. Do it in **one new notebook of your own**, not in a chapter notebook. [Appendix B.3](I-colab.html#own-notebook) shows how to set it up and name it. Start your notebook with the cell below. It loads the libraries and the parts of [Chapter 7](07-optimization.html) that Parts 1–3 use, so your notebook runs on its own. A second cell, before Part 4, adds what the Chapter 8 parts need.

## Chapter 7 parts {#chapter-7}

```{.python .live .start}
# Start of the notebook: libraries and code from Chapter 7
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize, minimize_scalar, least_squares

rosen = lambda x: (1 - x[0])**2 + 100 * (x[1] - x[0]**2)**2
rosen_grad = lambda x: np.array([-2 * (1 - x[0]) - 400 * x[0] * (x[1] - x[0]**2), 200 * (x[1] - x[0]**2)])
rng = np.random.default_rng(7)
S = np.array([0.5, 1, 2, 4, 8, 16, 32, 64.0])     # prey per square meter
holling = lambda p, S: p[0] * S / (p[1] + S)
p_true = np.array([10.0, 5.0])                    # V (prey per day) and K (prey per square meter)
v_obs = holling(p_true, S) + rng.normal(0, 0.3, S.size)
fit = least_squares(lambda p: holling(p, S) - v_obs, x0=[5, 1])
```

For each part, add a heading, copy any starter code and check cell shown with it, and write your answer. Then continue in the same notebook with the [Chapter 8 parts](#chapter-8), and submit the one `.ipynb` file in iCollege.

**Part 1. Gradient descent with a line search.**

The function `descent(f, grad, x0, tol, max_iter)` below is [[alg:descent]] with $c = \tfrac12$. Each step starts with $\alpha = 1$ and halves it until
$$ f(\mathbf x - \alpha\nabla f) \le f(\mathbf x) - \tfrac{\alpha}{2}\,\|\nabla f\|^2. $$
The loop and the stopping test are written for you.

(a) *Code.* Complete `descent` by filling in the two `# TODO` lines.

```{.python .live .exercise}
# Part 1(a): your code
def descent(f, grad, x0, tol=1e-6, max_iter=50_000):
    """Gradient descent with backtracking. Returns (x, steps)."""
    x = np.array(x0, dtype=float)
    for k in range(max_iter):
        g = grad(x)
        if np.linalg.norm(g) < tol:
            return x, k
        alpha = 1.0
        while f(x - alpha * g) > f(x) - alpha / 2 * (g @ g):
            alpha = ...   # TODO: halve alpha
        x = ...           # TODO: take the step
    raise RuntimeError(f"no convergence after {max_iter} steps")
```

```{.python .live .check}
quad_f = lambda x: 0.5 * (x[0]**2 + 25 * x[1]**2)
quad_g = lambda x: np.array([x[0], 25 * x[1]])
xq, nq = descent(quad_f, quad_g, np.array([5.0, 1.0]))
assert np.linalg.norm(xq) < 1e-5 and nq < 2000
xr, nr = descent(rosen, rosen_grad, np.array([-1.2, 1.0]), tol=1e-5)
assert np.linalg.norm(xr - 1) < 1e-3, xr
try:
    descent(rosen, rosen_grad, np.array([-1.2, 1.0]), max_iter=3)
except RuntimeError:
    pass
else:
    raise AssertionError("expected a RuntimeError after max_iter steps")
print(f"All checks passed. Rosenbrock took {nr} steps.")
```

(b) *Explain.* On Rosenbrock's function from $(-1.2, 1)$ with `tol=1e-5`, you should find about 1,450 steps; BFGS in `minimize` needs about 30. Why does gradient descent need so many steps on this function? (Hint: the minimum lies at the bottom of a long, narrow, curved valley.)

**Part 2. Model-driven: the shape of a small cluster.**

Two atoms at distance $r$ have the Lennard-Jones energy $E(r) = r^{-12} - 2r^{-6}$, which is lowest at $r = 1$, with $E = -1$. The total energy of a cluster is the sum over all pairs of atoms.

(a) *Code.* Fill in the `# TODO` lines, so that the cell finds the lowest energy of **four** atoms in three dimensions by [[alg:multistart]] with 20 random starts.

```{.python .live .exercise}
# Part 2(a): your code
from itertools import combinations

def lj_energy(z):
    """Total Lennard-Jones energy. z lists the coordinates x1, y1, z1, x2, y2, z2, ..."""
    q = z.reshape(-1, 3)
    E = 0.0
    for i, j in combinations(range(len(q)), 2):
        r = np.linalg.norm(q[i] - q[j])
        E += r**-12 - 2 * r**-6
    return E

rs = np.random.default_rng(2)
energies, best = [], None
for trial in range(20):
    z0 = rs.uniform(-1, 1, 12)        # 4 atoms, 3 coordinates each
    sol = ...                         # TODO: minimize lj_energy from z0
    # TODO: append sol.fun to energies
    # TODO: if best is None or sol.fun < best.fun, set best = sol

low = min(energies)
print(f"lowest energy {low:.4f}, reached by {sum(abs(e - low) < 1e-4 for e in energies)} of 20 starts")
q = best.x.reshape(4, 3)
print("the six distances:", np.round([np.linalg.norm(q[i] - q[j]) for i, j in combinations(range(4), 2)], 3))
```

(b) *Explain.* You should find a lowest energy of $-6$, reached by most of the starts. What shape do the four atoms form? (Hint: there are six pairs, and each contributes at least $-1$.)

**Part 3. Data-driven: too little data.**

The function `standard_errors(q, m)` below returns the standard errors of a fit `q` from `least_squares` with $m$ data points and $n = 2$ parameters. The rest of the cell prints them for the start cell's fit to all eight points, and for a fit to the three smallest densities only.

(a) *Code.* Complete `standard_errors(q, m)`, using [[eq:nonlinear-cov]]. (Remember that `q.cost` is half the sum of squares.)

```{.python .live .exercise}
# Part 3(a): your code
def standard_errors(q, m):
    """Standard errors of the parameters of a least_squares result q, from m data points."""
    sigma2 = ...    # TODO: the estimate of sigma^2, with m - n = m - 2
    cov = ...       # TODO: sigma2 times the inverse of J^T J, where J = q.jac
    return np.sqrt(np.diag(cov))

print("all 8 points:", np.round(fit.x, 2), "±", np.round(standard_errors(fit, S.size), 2))

keep = S <= 2                         # only the three smallest densities
small = least_squares(lambda p: holling(p, S[keep]) - v_obs[keep], x0=[5, 1])
print("S <= 2 only: ", np.round(small.x, 2), "±", np.round(standard_errors(small, keep.sum()), 2))
```

```{.python .live .check}
se = standard_errors(fit, S.size)
assert np.allclose(se, [0.1823, 0.3432], atol=2e-4), se
print("All checks passed.")
```

(b) *Explain.* With all eight points you should find $V = 10.30 \pm 0.18$ and $K = 5.72 \pm 0.34$. With only $S \le 2$ you should find $V = 7.60 \pm 1.38$ and $K = 3.45 \pm 0.90$. Why can three measurements at small $S$ not pin down $V$ and $K$ separately? (Hint: when $S$ is much smaller than $K$, $VS/(K + S) \approx (V/K)\,S$.)

## Chapter 8 parts {#chapter-8}

Continue in the same notebook. Add the cell below before Part 4. It loads the parts of [Chapter 8](08-odes.html) that these parts use.

```{.python .live .start}
# Libraries and code from Chapter 8
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, least_squares

def time_grid(t0, t_end, h):
    """Equally spaced times from t0 to exactly t_end, with spacing h."""
    n_steps = round((t_end - t0) / h)
    if n_steps < 1 or abs(n_steps * h - (t_end - t0)) > 1e-9 * abs(t_end - t0):
        raise ValueError("t_end - t0 must be a positive whole number of steps h")
    return np.linspace(t0, t_end, n_steps + 1)
def euler(f, t0, t_end, y0, h, args=()):
    """
    Forward Euler for y' = f(t, y, *args).

    y0 may be a number or a vector. Returns t with shape (n,) and
    y with shape (n,) + y0.shape, so y[k] is the state at time t[k].
    """
    t = time_grid(t0, t_end, h)
    y0 = np.asarray(y0, dtype=float)
    y = np.zeros((len(t),) + y0.shape)
    y[0] = y0
    for k in range(len(t) - 1):
        y[k + 1] = y[k] + h * np.asarray(f(t[k], y[k], *args))
    return t, y
def logistic(t, x, alpha, K):
    return alpha * x * (1 - x / K)
def logistic_exact(t, x0, alpha, K):
    return K / (1 + (K - x0) / x0 * np.exp(-alpha * t))
def max_error(method, h, alpha=1.0, K=10.0, x0=1.0, t_end=10.0):
    """Largest error of a method on the logistic test problem."""
    t, x = method(logistic, 0, t_end, x0, h, args=(alpha, K))
    return float(np.max(np.abs(x - logistic_exact(t, x0, alpha, K))))
def sir_rhs(t, y, beta, gamma, N):
    """Right-hand side of the SIR model. y is [S, I, R]."""
    S, I, R = y
    new_infections = beta * S * I / N
    recoveries = gamma * I
    return np.array([-new_infections, new_infections - recoveries, recoveries])
def simulate_sir(beta, gamma, N, I_init, t_eval, rtol=1e-8, atol=1e-8):
    """Simulate the SIR model. Returns S, I, R at the times t_eval."""
    sol = solve_ivp(sir_rhs, (t_eval[0], t_eval[-1]), [N - I_init, I_init, 0],
                    args=(beta, gamma, N), t_eval=t_eval, rtol=rtol, atol=atol)
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.y
in_bed = np.array([3, 8, 26, 76, 225, 298, 258, 233, 189, 128, 68, 29, 14, 4])
days = np.arange(14.0)
N_school = 763
def residuals(p, t, data):
    beta, gamma, I_init = p
    return simulate_sir(beta, gamma, N_school, I_init, t)[1] - data
```

**Part 4. Heun and RK4.**

The functions `heun` and `rk4` below follow [[eq:heun]] and [[eq:rk4]]. The time grid, the array and the loop are the same as in `euler`. Each slope is computed with `np.asarray(f(t[k], y[k], *args))`, as in `euler`, so the functions work for numbers *and* vectors.

(a) *Code.* Complete `heun` and `rk4` by filling in the `# TODO` lines inside the loops.

```{.python .live .exercise}
# Part 4(a): your code
def heun(f, t0, t_end, y0, h, args=()):
    """Heun's method for y' = f(t, y, *args). Same interface as euler."""
    t = time_grid(t0, t_end, h)
    y0 = np.asarray(y0, dtype=float)
    y = np.zeros((len(t),) + y0.shape)
    y[0] = y0
    for k in range(len(t) - 1):
        k1 = np.asarray(f(t[k], y[k], *args))
        k2 = ...            # TODO: the slope at t[k] + h, at the point predicted by Euler
        y[k + 1] = ...      # TODO: average the two slopes
    return t, y

def rk4(f, t0, t_end, y0, h, args=()):
    """Classical fourth-order Runge-Kutta. Same interface as euler."""
    t = time_grid(t0, t_end, h)
    y0 = np.asarray(y0, dtype=float)
    y = np.zeros((len(t),) + y0.shape)
    y[0] = y0
    for k in range(len(t) - 1):
        k1 = np.asarray(f(t[k], y[k], *args))
        k2 = ...            # TODO
        k3 = ...            # TODO
        k4 = ...            # TODO
        y[k + 1] = ...      # TODO
    return t, y
```

```{.python .live .check}
for method, p in [(heun, 2), (rk4, 4)]:
    observed = np.log2(max_error(method, 0.0625) / max_error(method, 0.03125))
    assert abs(observed - p) < 0.2, f"{method.__name__}: observed order {observed:.2f}, expected {p}"
    t, y = method(sir_rhs, 0, 100, [999_900, 100, 0], 0.5, args=(0.35, 0.10, 1e6))
    assert y.shape == (201, 3), f"{method.__name__}: y has shape {y.shape}"
    assert np.max(np.abs(y.sum(axis=1) - 1e6)) < 1e-6, f"{method.__name__}: population not conserved"
# a right side that depends on t: Heun is exact for y' = t, RK4 for y' = t**3 (a stage at the wrong time fails)
assert abs(heun(lambda t, y: t, 0, 1, 0.0, 0.25)[1][-1] - 0.5) < 1e-12, "heun: is k2 evaluated at t[k] + h?"
assert abs(rk4(lambda t, y: t**3, 0, 1, 0.0, 0.25)[1][-1] - 0.25) < 1e-12, "rk4: check the times of k2, k3 and k4"
print("All checks passed.")
print(f"Heun, h = 0.25: error {max_error(heun, 0.25):.1e}")
print(f"RK4,  h = 0.5:  error {max_error(rk4, 0.5):.1e}")
```

(b) *Explain.* On $[0, 10]$, Heun with $h = 0.25$ and RK4 with $h = 0.5$ both use 80 evaluations of $f$. You should find errors of about $2.5\times10^{-2}$ and $6.3\times10^{-4}$. Each RK4 step costs twice as much as a Heun step. Why does RK4 still win at equal cost?

**Part 5. Model-driven: conservation is not accuracy.**

The cell below runs Euler's method on the SIR model with the very large step $h = 5$ days, and compares it with an accurate solution from `simulate_sir`.

(a) *Code.* Fill in the two `# TODO` lines.

```{.python .live .exercise}
# Part 5(a): your code
N = 1e6
t, y = euler(sir_rhs, 0, 100, [N - 100, 100, 0], 5.0, args=(0.35, 0.10, N))
S_ref, I_ref, R_ref = simulate_sir(0.35, 0.10, N, 100, t)

conservation_error = ...    # TODO: the largest |S + I + R - N| over the Euler steps (y[:, 0] + y[:, 1] + y[:, 2])
error_in_I = ...            # TODO: the largest |I_euler - I_ref|, where I_euler = y[:, 1]
print(f"conservation error {conservation_error:.1e} people; error in I {error_in_I:,.0f} people")

plt.figure()
plt.plot(t, y[:, 1], "o-", label="Euler, h = 5")
plt.plot(t, I_ref, "k--", label="accurate")
plt.xlabel("time (days)"); plt.ylabel("infected"); plt.legend(); plt.tight_layout(); plt.show()
```

(b) *Explain.* You should find a conservation error below $10^{-9}$ people (rounding only), but an error in $I$ of about 330,000 people. Why does Euler's method keep $S + I + R = N$ at every step, however large $h$ is? (Hint: add up the three components of `sir_rhs`.)

**Part 6. Data-driven: predicting before the peak.**

The school data peak on day 5. The cell below fits the SIR model to the first $n$ days only, for $n = 5, 6, 7, 8$ and 14, and predicts the height and day of the peak. The fit is the one from [the chapter](08-odes.html#influenza).

(a) *Code.* Fill in the `# TODO` so that the fit uses only `days[:n]` and `in_bed[:n]`.

```{.python .live .exercise}
# Part 6(a): your code
tt = np.linspace(0, 13, 300)
for n in [5, 6, 7, 8, 14]:
    q = least_squares(residuals, x0=[1.5, 0.5, 2.0], args=...,    # TODO: the first n days and counts
                      bounds=([0, 0.01, 0.01], [10, 5, 50]), x_scale=[1, 0.5, 2])
    beta, gamma, I_init = q.x
    I_pred = simulate_sir(beta, gamma, N_school, I_init, tt)[1]
    print(f"{n:2d} days: beta = {beta:.2f}, gamma = {gamma:.2f}, R0 = {beta / gamma:6.2f}, "
          f"peak {I_pred.max():.0f} boys on day {tt[I_pred.argmax()]:.1f}")
```

(b) *Explain.* From 6 days on you should find a peak of about 300 boys near day 5, close to the observed 298. With 5 days, $\gamma$ runs into its lower bound $0.01$, and the predicted peak is far too high. Why can the first five days not pin down $\beta$ and $\gamma$ separately? (Hint: while $S \approx N$, $dI/dt \approx (\beta - \gamma)\,I$.)

**Part 7. Theory: Heun's method.**

Heun's method [[eq:heun]] is a one-step method with increment function
$$ \Psi(t, y; h) = \tfrac12\Big(f(t, y) + f\big(t + h,\ y + h\,f(t, y)\big)\Big). $$

Write your answers in a Markdown cell of your notebook; math works between `$` signs.

(a) *By hand.* Take $y' = -2y$ with $y(0) = 1$. Compute one step of Heun's method, giving $k_1$, $k_2$ and $y_1$, first with $h = 0.5$ and then with $h = 1.5$.

(b) *By hand.* Compare each $y_1$ from (a) with the exact value $e^{-2h}$.

(c) *By hand.* Compare each $y_1$ from (a) with $R(z) = 1 + z + z^2/2$ from [[eq:amplification]] at $z = h\lambda = -2h$.

(d) *Fill in the missing step.* Suppose $|f(t, u) - f(t, v)| \le L|u - v|$ for all $t$, $u$ and $v$. Then
$$ \begin{aligned} &|\Psi(t, u; h) - \Psi(t, v; h)| \\ &\quad \le \tfrac12|f(t, u) - f(t, v)| \\ &\qquad + \tfrac12\Big|f\big(t + h,\ u + hf(t, u)\big) - f\big(t + h,\ v + hf(t, v)\big)\Big|. \end{aligned} $$
The first term is at most $\tfrac12 L|u - v|$. Show that the second is at most $\tfrac12 L(1 + hL)|u - v|$. (*Hint:* apply the Lipschitz condition at time $t + h$, then $|a + b| \le |a| + |b|$, then the Lipschitz condition at time $t$.)

(e) *Proof.* Add the two bounds of (d) to get the Lipschitz constant $\Lambda = L(1 + hL/2)$ that [[thm:ode-one-step]] needs.

(f) *Proof.* Show that for real $z$, $|R(z)| \le 1$ exactly when $-2 \le z \le 0$. (Hint: first show that $R(z) = \tfrac12(z + 1)^2 + \tfrac12$, so $R(z) \ge \tfrac12$ and only $R(z) \le 1$ needs checking.)

(g) *Explain.* Use (a) and (c) to explain in one sentence why Heun's method is not A-stable, unlike backward Euler ([[thm:ode-stability]]).

**Part 8. AI Acknowledgement.**

State which AI tools you used, what they assisted with, and how you verified the result. If you used none, write "AI Acknowledgement: none."

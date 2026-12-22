---
title: "Assignment 6: Least Squares Without Losing Digits"
---

This assignment goes with Chapters 5 and 6, and it returns to the least-squares fits of [Chapter 3](03-fitting.html#least-squares). Chapter 3 solved them with the normal equations [[eq:normal]]. Chapter 6 ([Least squares with QR](06-eigen.html#qr-ls)) claimed that QR does better when the columns of $A$ are nearly dependent, because $\kappa(A^{\mathsf T}A) = \kappa(A)^2$. Here you test that claim on a physics model, where the true answer is known, and on real data, where it is not. You will also meet a second, often simpler, cure: changing the variable so that the matrix is well conditioned to begin with.

Do it in a **new notebook of your own**, not in the chapter notebook. [Appendix B.3](I-colab.html#own-notebook) shows how to set it up and name it. Start your notebook with the cell below. It loads the libraries and the census data of [Chapter 3](03-fitting.html#census), so your notebook runs on its own.

```{.python .live .start}
# Start of the notebook: libraries and data used in this assignment
import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import solve_triangular

# U.S. resident population at each census, in millions (Chapter 3)
year = np.arange(1910, 2021, 10)
pop = np.array([92.228531, 106.021568, 123.202660, 132.165129, 151.325798, 179.323175,
                203.211926, 226.545805, 248.709873, 281.421906, 308.745538, 331.449281])
```

For each part, add a heading, copy any starter code and check cell shown with it, and write your answer. Submit your `.ipynb` file in iCollege.

**Part 1. Two ways to solve least squares.**

The cell below holds two functions. `ls_normal` forms and solves the normal equations [[eq:normal]]. `ls_qr` follows [[alg:qr-ls]]: it factors $A = QR$ with `np.linalg.qr`, which returns the reduced factorization ($Q$ is $m \times n$ and $R$ is $n \times n$), and then solves $R\mathbf c = Q^{\mathsf T}\mathbf y$ with `solve_triangular`. The check compares both with NumPy's own `np.linalg.lstsq` on a small, well-conditioned problem, where all three must agree.

(a) *Code.* Complete the two functions.

```{.python .live .exercise}
# Part 1(a): your code
def ls_normal(A, y):
    """Least squares by the normal equations A^T A c = A^T y."""
    M = None          # TODO: the matrix A^T A
    b = None          # TODO: the vector A^T y
    return np.linalg.solve(M, b)

def ls_qr(A, y):
    """Least squares by QR: A = QR, then solve R c = Q^T y."""
    Q, R = None, None # TODO: the reduced QR factorization of A
    return None       # TODO: solve R c = Q^T y with solve_triangular
```

```{.python .live .check}
A = np.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0], [1.0, 3.0]])
y = np.array([1.0, 3.0, 4.0, 4.0])
best = np.linalg.lstsq(A, y, rcond=None)[0]
assert np.allclose(ls_normal(A, y), best), "ls_normal does not match lstsq"
assert np.allclose(ls_qr(A, y), best), "ls_qr does not match lstsq"
print("All checks passed. Both give", np.round(best, 4))
```

**Part 2. Model-driven: a mixture of decaying isotopes.**

Just after a burst of neutrons, a sample contains several short-lived radioactive isotopes. Its activity is a sum of decaying exponentials, one for each isotope,
$$ y(t) = c_1e^{-\lambda_1t} + c_2e^{-\lambda_2t} + \cdots + c_ne^{-\lambda_nt}. $$
The decay constants $\lambda_j$ are known from tables, and the amounts $c_j$ are unknown. The model is linear in the $c_j$, so fitting it is a least-squares problem with columns $e^{-\lambda_jt}$. The columns look more and more alike as $n$ grows, so $A$ becomes ill conditioned.

Take the hypothetical decay constants $\lambda_j = 0.5j$ per hour, $j = 1, \ldots, n$, and 61 measurement times from 0 to 6 hours. So that you know the right answer, the data come from the model itself, with every $c_j = 1$. Then the only errors in the fit are rounding errors. The code below does this for $n = 2, \ldots, 10$.

(a) *Code.* Fill in the `# TODO` lines. The loop prints $\kappa(A)$ and the relative error $\|\hat{\mathbf c} - \mathbf c\|/\|\mathbf c\|$ of each method. The last lines fit a straight line to $\log_{10}(\text{error})$ against $\log_{10}\kappa(A)$, for $n \ge 4$. You should find a slope of about 2 for the normal equations and about 1 for QR.

```{.python .live .exercise}
# Part 2(a): your code
t = np.linspace(0, 6, 61)                       # hours
ns = range(2, 11)
kappas, err_normal, err_qr = [], [], []
for n in ns:
    lam = 0.5 * np.arange(1, n + 1)             # decay constants, per hour (hypothetical)
    A = None                                    # TODO: the 61 x n matrix with entries exp(-lam[j] t[i])
    c_true = np.ones(n)
    y = A @ c_true                              # exact model values
    kappas.append(np.linalg.cond(A))
    err_normal.append(None)                     # TODO: relative error of ls_normal(A, y)
    err_qr.append(None)                         # TODO: relative error of ls_qr(A, y)
    print(f"n = {n:2d}   cond(A) = {kappas[-1]:8.1e}   normal equations {err_normal[-1]:8.1e}   QR {err_qr[-1]:8.1e}")

lk = np.log10(kappas[2:])
slope_normal = np.polyfit(lk, np.log10(err_normal[2:]), 1)[0]
slope_qr = None                                 # TODO: the same fit for the QR errors
print(f"slope: normal equations {slope_normal:.2f}, QR {slope_qr:.2f}")
plt.loglog(kappas, err_normal, "o-", label="normal equations")
plt.loglog(kappas, err_qr, "s-", label="QR")
plt.xlabel("condition number of A"); plt.ylabel("relative error in c"); plt.legend(); plt.show()
```

```{.python .live .check}
assert len(err_qr) == 9 and all(e is not None for e in err_normal + err_qr), "fill in both errors"
assert err_normal[-1] > 1e3 * err_qr[-1], "at n = 10 the normal equations should be far worse than QR"
assert 1.5 < slope_normal < 2.6 and 0.5 < slope_qr < 1.5, "the slopes should be near 2 and near 1"
print("All checks passed.")
```

(b) *Explain.* Why are the slopes in (a) about 2 and about 1? Use $\kappa(A^{\mathsf T}A) = \kappa(A)^2$ and the rule of thumb of [Chapter 5](05-linear.html#conditioning): a computed answer loses about $\log_{10}\kappa$ of its 16 digits.

(c) *Explain.* At $n = 10$, about how many correct digits does each method give?

(d) *Explain.* Real measurements have noise. The cell below adds random noise of relative size $10^{-4}$ to the data for $n = 6$ and fits again. When you run it, both methods give about the same, much larger, error. Explain why a better algorithm does not help here. (*Hint:* QR removes the damage done by rounding inside the algorithm. Does it change how sensitive the problem itself is to errors in $\mathbf y$?)

```{.python .live}
rng = np.random.default_rng(1)
t = np.linspace(0, 6, 61)
lam = 0.5 * np.arange(1, 7)
A = np.exp(-np.outer(t, lam))
y_noisy = A @ np.ones(6) * (1 + 1e-4 * rng.standard_normal(t.size))
Q, R = np.linalg.qr(A)
for name, c_fit in [("normal equations", np.linalg.solve(A.T @ A, A.T @ y_noisy)),
                    ("QR", solve_triangular(R, Q.T @ y_noisy))]:
    print(f"{name:17s} relative error {np.linalg.norm(c_fit - 1) / np.sqrt(6):.1e}")
print(f"cond(A) = {np.linalg.cond(A):.1e}")
```

**Part 3. Data-driven: a census polynomial in raw years.**

This part fits a polynomial of degree 4 to the census data of [Chapter 3](03-fitting.html#census) by least squares. The polynomial is written in the obvious way, in powers of the year:
$$ p(t) = c_0 + c_1t + c_2t^2 + c_3t^3 + c_4t^4, \qquad t = \text{the year}. $$
The columns $1, t, t^2, t^3, t^4$ are nearly parallel: over 1910–2020, $t$ changes by only about 3% from its middle value, so each column is almost a multiple of the one before.

One cure is to change the variable: fit the same degree-4 polynomial in $s = (t - 1965)/55$, which runs from $-1$ to $1$. A polynomial of degree 4 in $t$ is also a polynomial of degree 4 in $s$, so in exact arithmetic the best-fitting curve is the same. Any difference between the fitted values is therefore rounding error. The QR fit in $s$ is the reference. The code fits the raw years with both methods, and prints $\kappa(A)$, $\kappa(B)$ and the size of each residual $\|\mathbf y - A\hat{\mathbf c}\|$.

(a) *Code.* Fill in the three `# TODO` lines: the matrix `A` for the raw years, the matrix `B` for $s$, and the reference fit `fit_ref` from `ls_qr`.

```{.python .live .exercise}
# Part 3(a): your code
t_raw = year.astype(float)
A = None                         # TODO: columns 1, t, t^2, t^3, t^4 (np.vander with increasing=True)
fit_normal = A @ ls_normal(A, pop)
fit_qr = A @ ls_qr(A, pop)

s = (t_raw - 1965) / 55
B = None                         # TODO: the same columns, but for s
fit_ref = None                   # TODO: the fitted values B @ c, with c from ls_qr

print(f"cond(A), raw years : {np.linalg.cond(A):.1e}")
print(f"cond(B), scaled    : {np.linalg.cond(B):.1f}")
for name, fit in [("normal, raw years", fit_normal), ("QR, raw years", fit_qr), ("QR, scaled", fit_ref)]:
    print(f"{name:18s} residual {np.linalg.norm(pop - fit):.4f}   largest difference from reference {np.max(np.abs(fit - fit_ref)):.1e} million")
```

```{.python .live .check}
assert np.linalg.cond(B) < 100, "B should be well conditioned"
assert np.max(np.abs(fit_qr - fit_ref)) < 1e-3, "QR on raw years should reproduce the reference fit"
assert np.linalg.norm(pop - fit_ref) <= np.linalg.norm(pop - fit_normal) + 1e-9, "no fit can have a smaller residual than the reference"
print("All checks passed.")
```

(b) *Run.* Which fit has the largest residual?

(c) *Explain.* Why can the fit of (b) not be the true least-squares answer?

(d) *Explain.* Why is $\kappa(B)$ so much smaller than $\kappa(A)$? (When $\kappa(A)$ is beyond $1/u \approx 10^{16}$, the printed value is itself rough; only its size matters.)

(e) *Explain.* Of the two cures, QR and changing the variable, which would you use first for a polynomial fit, and why?

**Part 4. Theory: how the normal equations can lose everything.**

A matrix usually credited to [Läuchli (1961)](L-references.html#lauchli) shows the trouble in its simplest form. For a small number $\varepsilon > 0$, let
$$ A = \begin{pmatrix} 1 & 1\\ \varepsilon & 0\\ 0 & \varepsilon \end{pmatrix}. $$

Write your answers in a Markdown cell of your notebook; math works between `$` signs.

(a) *By hand.* Compute $A^{\mathsf T}A$.

(b) *By hand.* Find the eigenvalues of $A^{\mathsf T}A$ with the trace and determinant ([Appendix A.3](C-linear-algebra.html#eigen)), and show that they are $2 + \varepsilon^2$ and $\varepsilon^2$.

(c) *By hand.* The singular values of $A$ are the square roots of the eigenvalues in (b) ([Chapter 6](06-eigen.html#svd)). Deduce that $\kappa_2(A) = \sqrt{2 + \varepsilon^2}/\varepsilon$.

(d) *By hand.* Deduce that $\kappa_2(A^{\mathsf T}A) = \kappa_2(A)^2$.

(e) *By hand.* Take $\varepsilon = 10^{-9}$. Evaluate $\kappa_2(A)$ and $\kappa_2(A^{\mathsf T}A)$ approximately, and compare each with $1/u \approx 9 \times 10^{15}$ ([Chapter 1](01-foundations.html#floating-point)).

(f) *Explain.* With $\varepsilon = 10^{-9}$, explain why the computer stores $1 + \varepsilon^2$ as exactly $1$, so that the computed $A^{\mathsf T}A$ is singular, although the columns of $A$ are not parallel.

(g) *Run.* Run the cell below, which tries both methods on data with the exact answer $\mathbf c = (1, 1)$, and say what it shows.

```{.python .live}
eps = 1e-9
A = np.array([[1.0, 1.0], [eps, 0.0], [0.0, eps]])
y = A @ np.array([1.0, 1.0])
print("computed A^T A:\n", A.T @ A)
try:
    print("normal equations:", np.linalg.solve(A.T @ A, A.T @ y))
except np.linalg.LinAlgError as err:
    print("normal equations fail:", err)
Q, R = np.linalg.qr(A)
print("QR:", solve_triangular(R, Q.T @ y))
```

(h) *Fill in the missing step.* Let $A$ ($m \times n$) have independent columns, and let $A = QR$ be its reduced QR factorization, so $Q^{\mathsf T}Q = I$ and $R$ is upper triangular with nonzero diagonal entries. The argument that QR solves the normal equations without ever forming $A^{\mathsf T}A$ reads:

1. The normal equations are $A^{\mathsf T}A\mathbf c = A^{\mathsf T}\mathbf y$.
2. *(missing step)*
3. So the normal equations say $R^{\mathsf T}(R\mathbf c - Q^{\mathsf T}\mathbf y) = \mathbf 0$.
4. $R^{\mathsf T}$ is invertible, so $R\mathbf c = Q^{\mathsf T}\mathbf y$, which is [[alg:qr-ls]].

Write step 2: substitute $A = QR$ into both sides and simplify, using $Q^{\mathsf T}Q = I$ and $(QR)^{\mathsf T} = R^{\mathsf T}Q^{\mathsf T}$ ([Appendix A.3](C-linear-algebra.html#maps)).

(i) *Explain.* In one sentence, why is $R^{\mathsf T}$ in step 4 of (h) invertible?

**Part 5. AI Acknowledgement.**

State which AI tools you used, what they assisted with, and how you verified the result. If you used none, write "AI Acknowledgement: none."

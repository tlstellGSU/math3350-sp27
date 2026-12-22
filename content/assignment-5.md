---
title: "Assignment 5: Linear Systems; Eigenvalues, QR and the SVD"
---

This assignment goes with Chapters 5 and 6. Do it in **one new notebook of your own**, not in a chapter notebook. [Appendix B.3](I-colab.html#own-notebook) shows how to set it up and name it. Start your notebook with the cell below. It loads the libraries and the parts of [Chapter 5](05-linear.html) that Parts 1–3 use, so your notebook runs on its own. A second cell, before Part 4, adds what the Chapter 6 parts need.

## Chapter 5 parts {#chapter-5}

```{.python .live .start}
# Start of the notebook: libraries and code from Chapter 5
import numpy as np
import matplotlib.pyplot as plt
import scipy.linalg as sla
import scipy.sparse as sp
import scipy.sparse.linalg as spla

def lu_no_pivot(A):
    """A = L U, without row exchanges. For teaching only."""
    U = np.array(A, dtype=float)
    n = len(U)
    L = np.eye(n)
    for j in range(n - 1):
        for i in range(j + 1, n):
            L[i, j] = U[i, j] / U[j, j]
            U[i, j:] -= L[i, j] * U[j, j:]
            U[i, j] = 0.0
    return L, U

# the deblurring example
noise = 0.001
n = 60
s = np.linspace(0, 1, n)
A = np.exp(-((s[:, None] - s[None, :]) / 0.03)**2)
A /= A.sum(axis=1, keepdims=True)                             # each row averages nearby values
x_true = ((s > 0.2) & (s < 0.4)) + np.exp(-((s - 0.7) / 0.06)**2)
b = A @ x_true + noise * np.random.default_rng(0).normal(size=n)
```

For each part, add a heading, copy any starter code and check cell shown with it, and write your answer. Then continue in the same notebook with the [Chapter 6 parts](#chapter-6), and submit the one `.ipynb` file in iCollege.

**Part 1. Triangular solves.**

The cell below holds `forward_sub(L, b)` and `back_sub(U, b)` from [[eq:substitution]], with one line missing in each. Here $L$ need not have ones on its diagonal, so `forward_sub` also divides by `L[i, i]`, just as `back_sub` divides by `U[i, i]`.

(a) *Code.* Complete `forward_sub` and `back_sub` without calling a solver. Each TODO is one line. The sum over $j < i$ is `L[i, :i] @ y[:i]`, and the sum over $j > i$ is `U[i, i+1:] @ x[i+1:]`.

```{.python .live .exercise}
# Part 1(a): your code
def forward_sub(L, b):
    """Solve L y = b for lower-triangular L."""
    n = len(b)
    y = np.zeros(n)
    for i in range(n):
        # TODO: y[i] = (b[i] - sum over j < i of L[i, j] y[j]) / L[i, i]
        pass
    return y

def back_sub(U, b):
    """Solve U x = b for upper-triangular U."""
    n = len(b)
    x = np.zeros(n)
    for i in reversed(range(n)):
        # TODO: x[i] = (b[i] - sum over j > i of U[i, j] x[j]) / U[i, i]
        pass
    return x
```

```{.python .live .check}
M = np.random.default_rng(1).normal(size=(6, 6)) + 10 * np.eye(6)
rhs = np.arange(1.0, 7.0)
Lm, Um = lu_no_pivot(M)
assert np.allclose(Lm @ forward_sub(Lm, rhs), rhs)
Lt = np.tril(M)                                   # a lower triangle without ones on its diagonal
assert np.allclose(Lt @ forward_sub(Lt, rhs), rhs)
assert np.allclose(Um @ back_sub(Um, rhs), rhs)
assert np.allclose(back_sub(Um, forward_sub(Lm, rhs)), np.linalg.solve(M, rhs))
print("All checks passed.")
```

**Part 2. Model-driven: a longer ladder.**

This part extends the [ladder circuit](05-linear.html#circuit) to $n$ nodes. Each node has a 100 Ω resistor to the previous node (or to the 10 V battery, for node 1) and a 200 Ω resistor to ground. With $n = 3$ you get the chapter's circuit, which the check cell tests. The plotting lines at the end of the cell show the node voltages for 3, 5, 10 and 20 nodes.

(a) *Code.* Complete the loop that builds the matrix, using the pattern below [[eq:circuit]]. Then run the plotting lines.

```{.python .live .exercise}
# Part 2(a): your code
def ladder(n):
    """Matrix and right-hand side of Kirchhoff's current law for a ladder with n nodes."""
    G_s, G_g = 1 / 100, 1 / 200          # conductances (siemens) of the series and ground resistors
    A = np.zeros((n, n))
    b = np.zeros(n)
    b[0] = 10 * G_s                      # node 1 is joined to the 10 V battery
    for i in range(n):
        # TODO: set A[i, i], the sum of the conductances that touch node i
        #       (G_s behind it, G_g to ground, and G_s ahead of it unless it is the last node)
        # TODO: if i > 0, set A[i, i - 1] and A[i - 1, i] to minus the conductance between the two nodes
        pass
    return A, b

plt.figure()
for nodes in [3, 5, 10, 20]:
    v = np.linalg.solve(*ladder(nodes))
    plt.semilogy(np.arange(1, nodes + 1), v, "o-", label=f"{nodes} nodes")
plt.xlabel("node"); plt.ylabel("voltage (V)"); plt.legend(); plt.tight_layout(); plt.show()
v = np.linalg.solve(*ladder(20))
print("v[i+1] / v[i] for 20 nodes:", np.round(v[1:] / v[:-1], 3))
```

```{.python .live .check}
A3, b3 = ladder(3)
assert np.allclose(A3, [[0.025, -0.01, 0], [-0.01, 0.025, -0.01], [0, -0.01, 0.015]]), "the matrix for 3 nodes is wrong"
assert np.allclose(b3, [0.1, 0, 0])
assert np.allclose(ladder(20)[0], ladder(20)[0].T), "the matrix should be symmetric"
assert abs(np.linalg.solve(*ladder(5))[0] - 5.0073) < 1e-4
print("All checks passed.")
```

(b) *Explain.* Away from the last node, by what factor does the voltage fall from one node to the next?

**Part 3. Data-driven: choosing λ.**

This part uses the [deblurring example](05-linear.html#inverse) with noise 0.001. The start cell has already built `A`, `b` and `x_true`.

(a) *Code.* Complete the loop so that it solves the regularized system [[eq:ridge]] for each $\lambda = 10^{-8}, 10^{-7}, \ldots, 10^{0}$. You should find the smallest error, about 0.36, at $\lambda = 10^{-4}$, and an error of about 1.9 at $\lambda = 10^{-8}$.

```{.python .live .exercise}
# Part 3(a): your code
lams = 10.0 ** np.arange(-8, 1)          # 1e-8, 1e-7, ..., 1
errors = []
for lam in lams:
    # TODO: solve (A^T A + lam I) x = A^T b with np.linalg.solve, and call the result x_reg
    x_reg = ...
    errors.append(np.linalg.norm(x_reg - x_true))

plt.figure()
plt.loglog(lams, errors, "o-")
plt.xlabel("lambda"); plt.ylabel("error"); plt.tight_layout(); plt.show()
print(f"smallest error {min(errors):.3f} at lambda = {lams[np.argmin(errors)]:.0e}")
```

(b) *Explain.* Why is the error so large when $\lambda$ is very small?

## Chapter 6 parts {#chapter-6}

Continue in the same notebook. Add the cell below before Part 4. It loads the parts of [Chapter 6](06-eigen.html) that these parts use.

```{.python .live .start}
# Libraries and code from Chapter 6
import numpy as np
import matplotlib.pyplot as plt
import scipy.linalg as sla

rng = np.random.default_rng(6)
pos = np.linspace(0, 1, 40)
time = np.linspace(0, 10, 200)
patterns = np.array([np.sin(np.pi * pos), np.sin(2 * np.pi * pos)])
amounts = np.column_stack([3 * np.cos(2.0 * time), 1.2 * np.cos(4.1 * time)])
data = amounts @ patterns + rng.normal(0, 0.3, (200, 40))
```

**Part 4. The power method.**

The cell below holds `power_method(A, x0, tol, max_iter)`, which follows [[alg:power]]. The loop and the final `RuntimeError` are written for you.

(a) *Code.* Complete `power_method`: fill in the Rayleigh quotient $\lambda = \mathbf x^{\mathsf T}A\mathbf x$, the stopping test $\|A\mathbf x - \lambda\mathbf x\| <$ `tol` $\cdot\,|\lambda|$, and the rescaling to length 1.

```{.python .live .exercise}
# Part 4(a): your code
def power_method(A, x0, tol=1e-10, max_iter=10_000):
    """Eigenvalue of largest size, with its eigenvector. Returns (lam, x, steps)."""
    x = np.asarray(x0, dtype=float)
    x = x / np.linalg.norm(x)
    for k in range(1, max_iter + 1):
        z = A @ x
        # TODO: lam = the Rayleigh quotient x^T z
        # TODO: if ||z - lam x|| < tol * |lam|, return lam, x, k
        # TODO: rescale: x = z / ||z||
        pass
    raise RuntimeError("the power method did not converge")
```

```{.python .live .check}
M = np.array([[4.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 2.0]])
l1, x1, steps = power_method(M, np.ones(3))
assert abs(l1 - np.max(np.linalg.eigvalsh(M))) < 1e-9
assert np.linalg.norm(M @ x1 - l1 * x1) < 1e-8 and abs(np.linalg.norm(x1) - 1) < 1e-12
l2, _, _ = power_method(-M, np.ones(3))
assert abs(l2 + np.max(np.linalg.eigvalsh(M))) < 1e-9, "a negative dominant eigenvalue should work too"
try:
    power_method(np.array([[0.0, 1.0], [-1.0, 0.0]]), np.array([1.0, 0.0]), max_iter=200)
except RuntimeError:
    pass
else:
    raise AssertionError("a rotation has no real eigenvector; expected a RuntimeError")
print("All checks passed.")
```

**Part 5. Model-driven: a structured population.**

A **Leslie matrix** moves a population with three age classes forward by one year. The first row holds births per female, and the entries below the diagonal hold survival probabilities (the numbers are made up):

$$ L = \begin{pmatrix} 0 & 1.2 & 0.9\\ 0.5 & 0 & 0\\ 0 & 0.6 & 0 \end{pmatrix}. $$

The largest eigenvalue is the long-term growth factor per year. Its eigenvector, scaled to add to 1, is the stable age distribution.

(a) *Code.* Fill in the two TODO lines: one calls your `power_method`, and one advances the simulation by a year. The two printed growth rates should agree and be close to 0.94.

```{.python .live .exercise}
# Part 5(a): your code
L = np.array([[0.0, 1.2, 0.9],
              [0.5, 0.0, 0.0],
              [0.0, 0.6, 0.0]])

# TODO: run power_method on L from np.ones(3)
lam, x, steps = ...
ages = x / x.sum()                       # fractions in each age class
print(f"eigenvalue {lam:.4f} after {steps} steps; stable age distribution {np.round(ages, 3)}")

# Check by simulation: 50 years, starting from 100 animals in each class
pop = np.array([100.0, 100.0, 100.0])
for year in range(50):
    previous = pop
    # TODO: one year later, pop is L times pop
    pop = ...
print(f"simulated growth rate {pop.sum() / previous.sum():.4f}; age distribution {np.round(pop / pop.sum(), 3)}")
```

(b) *Explain.* Is the population growing or shrinking in the long run, and by about what percentage per year?

**Part 6. Data-driven: how many patterns?**

This part raises the noise in the [sensor example](06-eigen.html#pca) from 0.3 to 1, 2, 4, 6 and 8. The loop below rebuilds the data at each noise level.

(a) *Code.* Fill in the line that computes the singular values, and run the cell. At noise 0.3 you should find $\sigma_2/\sigma_3 \approx 9$: the second singular value stands well above the flat floor of noise values that starts at $\sigma_3$.

```{.python .live .exercise}
# Part 6(a): your code
plt.figure()
for level in [0.3, 1, 2, 4, 6, 8]:
    noisy = amounts @ patterns + np.random.default_rng(6).normal(0, level, (200, 40))
    X = noisy - noisy.mean(axis=0)
    # TODO: the singular values of X, largest first (np.linalg.svd with compute_uv=False)
    sig = ...
    plt.semilogy(np.arange(1, 21), sig[:20], "o-", ms=3, label=f"noise {level}")
    print(f"noise {level}: first four singular values {np.round(sig[:4], 1)}, sigma_2 / sigma_3 = {sig[1] / sig[2]:.2f}")
plt.xlabel("component"); plt.ylabel("singular value"); plt.legend(); plt.tight_layout(); plt.show()
```

(b) *Explain.* At which noise level does $\sigma_2$ stop standing out from that floor, so that the second pattern is lost in the noise? (More than one answer can be defended; say which level you choose and why.)

**Part 7. Theory: Gauss–Seidel for strictly diagonally dominant matrices.**

[[thm:ch5-jacobi]] proves that Jacobi converges when $A$ is strictly diagonally dominant. This part proves the same for Gauss–Seidel. One Gauss–Seidel sweep computes, for $i = 1, \ldots, n$ in order,
$$ x_i^{\text{new}} = \frac{1}{a_{ii}}\Big(b_i - \sum_{j<i}a_{ij}x_j^{\text{new}} - \sum_{j>i}a_{ij}x_j^{\text{old}}\Big). $$
Let $\mathbf x$ be the exact solution, let $\mathbf e = \mathbf x^{\text{old}} - \mathbf x$ and $\mathbf e' = \mathbf x^{\text{new}} - \mathbf x$, and let $\alpha_i = \sum_{j<i}|a_{ij}|/|a_{ii}|$ and $\beta_i = \sum_{j>i}|a_{ij}|/|a_{ii}|$. Strict diagonal dominance says that $\alpha_i + \beta_i < 1$ for every $i$.

Write your answers in a Markdown cell of your notebook; math works between `$` signs.

(a) *Proof.* The exact solution satisfies row $i$ of $A\mathbf x = \mathbf b$, which says $x_i = \frac{1}{a_{ii}}\big(b_i - \sum_{j<i}a_{ij}x_j - \sum_{j>i}a_{ij}x_j\big)$. Subtract this from the sweep formula above, and show that
$$ e'_i = -\frac{1}{a_{ii}}\Big(\sum_{j<i}a_{ij}e'_j + \sum_{j>i}a_{ij}e_j\Big). $$

(b) *Explain.* Let $\gamma = \max_i \beta_i/(1 - \alpha_i)$. The argument that one sweep shrinks the error, $\|\mathbf e'\|_\infty \le \gamma\,\|\mathbf e\|_\infty$ with $\gamma < 1$, reads:

1. Choose $i$ with $|e'_i| = \|\mathbf e'\|_\infty$. Taking absolute values in (a), with $|e'_j| \le \|\mathbf e'\|_\infty$ and $|e_j| \le \|\mathbf e\|_\infty$, gives $\|\mathbf e'\|_\infty \le \alpha_i\|\mathbf e'\|_\infty + \beta_i\|\mathbf e\|_\infty$.
2. Rearranging, $(1 - \alpha_i)\|\mathbf e'\|_\infty \le \beta_i\|\mathbf e\|_\infty$, so $\|\mathbf e'\|_\infty \le \dfrac{\beta_i}{1 - \alpha_i}\|\mathbf e\|_\infty \le \gamma\,\|\mathbf e\|_\infty$.
3. Each $\beta_i/(1 - \alpha_i) < 1$, so $\gamma < 1$.

Explain why dividing by $1 - \alpha_i$ in step 2 is allowed and keeps the direction of the inequality. It follows from $\alpha_i + \beta_i < 1$ and $\beta_i \ge 0$.

(c) *Explain.* Why is each $\beta_i/(1 - \alpha_i) < 1$ in step 3 of the argument in (b)? It follows from $\alpha_i + \beta_i < 1$ and $\beta_i \ge 0$.

(d) *By hand.* For the system $3x_1 + x_2 = 5$, $x_1 + 2x_2 = 5$, whose solution is $(1, 2)$, compute $\gamma$.

(e) *By hand.* For the system of (d), do two Gauss–Seidel sweeps from $\mathbf x = (0, 0)$.

(f) *By hand.* Let $\mathbf e_k$ be the error after $k$ sweeps in (e). Check that $\|\mathbf e_1\|_\infty \le \gamma\,\|\mathbf e_0\|_\infty$ and $\|\mathbf e_2\|_\infty \le \gamma\,\|\mathbf e_1\|_\infty$, with $\gamma$ from (d).

**Part 8. AI Acknowledgement.**

State which AI tools you used, what they assisted with, and how you verified the result. If you used none, write "AI Acknowledgement: none."

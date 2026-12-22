---
title: "From Mathematics to NumPy"
---

::: {.callout .objectives title="After this appendix you can"}
- Translate a subscript, a sum or a matrix formula into NumPy, with the index shifts right.
- Predict the shape of the result of `@`, `*` and broadcasting before you run the code.
- Replace a loop over entries by one array operation, and know when not to.
- Pick the right `np.linalg` function, and read its output correctly.
- Compare floating-point numbers with a tolerance you can justify.
- Turn a pseudocode algorithm from the chapters into working Python, line by line.
:::

The chapters state their algorithms in mathematical pseudocode, with indices that start at 1. Python starts at 0, and NumPy has its own rules for shapes. This appendix is the dictionary between the two. It assumes the basics of [Chapter 1](01-foundations.html#arrays) and [Appendix B.5](G-coding.html#numpy); [Appendix B.7](H-debugging.html) covers errors and tracebacks.

```{.python .live .setup}
import numpy as np
import scipy.linalg as sla
from scipy.integrate import solve_ivp
```

## Indices {#indices}

In mathematics an $n$-vector has entries $x_1, \ldots, x_n$, and a matrix has entries $a_{ij}$ with $i, j = 1, \ldots, n$. In NumPy they are `x[0]`, …, `x[n-1]` and `A[i-1, j-1]`. Every subscript in a formula shifts down by one in code.

| Mathematics | NumPy | Note |
|:---|:---|:---|
| $x_1$, $x_n$ | `x[0]`, `x[n-1]` or `x[-1]` | negative indices count from the end |
| $a_{ij}$ | `A[i-1, j-1]` | one pair of brackets, not `A[i-1][j-1]` |
| row $i$ of $A$; column $j$ | `A[i-1, :]` (or `A[i-1]`); `A[:, j-1]` | shapes `(n,)` and `(m,)` for an $m \times n$ matrix |
| $x_i, \ldots, x_n$ | `x[i-1:]` | |
| $x_i, \ldots, x_j$ | `x[i-1:j]` | the end is **excluded**, so $j$ stays $j$ |
| $a_{i,\,j:n}$ (row $i$, columns $j$ to $n$) | `A[i-1, j-1:n]` or `A[i-1, j-1:]` | |
| $\sum_{i=1}^{n} x_i$ | `for i in range(n):` … `x[i]` | `range(n)` is $0, \ldots, n-1$ |
| $\sum_{j=1}^{i-1} l_{ij}y_j$ | `L[i, :i] @ y[:i]` (with 0-based `i`) | the empty sum is 0 |
| for $i = n$ down to $1$ | `for i in range(n-1, -1, -1):` | `range(a, b, -1)` stops *before* `b` |

Two rules explain the whole table:

- `range(a, b)` and the slice `a:b` both include `a` and exclude `b`. They contain `b - a` items.
- A 1-based inclusive range $i..j$ becomes the 0-based half-open range `i-1:j`. The start shifts; the end does not, because the shift and the exclusion cancel.

When a loop variable is used both as an index and as a number in a formula, the shift matters twice. In the trapezoid rule $x_i = a + ih$ for $i = 0, \ldots, n$, the math already starts at 0, so `x[i] = a + i*h` with `range(n + 1)`. In the Hilbert matrix $H_{ij} = 1/(i + j - 1)$ with $i, j \ge 1$, the 0-based entry is `H[i, j] = 1 / (i + j + 1)`. Check one entry by hand.

```{.python .live}
x = np.array([10, 20, 30, 40, 50])
print(x[0], x[-1], x[1:3], x[3:], x[::-1])
n = 4
print("range(n):", list(range(n)), "  down to 0:", list(range(n - 1, -1, -1)))

H = np.array([[1 / (i + j + 1) for j in range(n)] for i in range(n)])
print("H[0, 0] =", H[0, 0], "(that is h_11 = 1/1);  H[3, 3] =", H[3, 3], "(h_44 = 1/7)")
print("matches scipy:", np.allclose(H, sla.hilbert(n)))
```

## Shapes {#shapes}

Every array has a **shape**, a tuple of sizes. A NumPy vector has shape `(n,)`: it has one axis, and it is *neither a row nor a column*. Linear algebra books distinguish $\mathbf x$ (a column) from $\mathbf x^{\mathsf T}$ (a row); NumPy does not, and `x.T` is the same as `x` for a 1-D array.

| Object | Shape | Made by |
|:---|:---|:---|
| vector | `(n,)` | `np.zeros(n)`, `np.linspace(a, b, n)`, `A[i]`, `A[:, j]` |
| column matrix $n\times1$ | `(n, 1)` | `x.reshape(n, 1)`, `x[:, None]`, `A[:, [j]]` |
| row matrix $1\times n$ | `(1, n)` | `x.reshape(1, n)`, `x[None, :]` |
| matrix $m\times n$ | `(m, n)` | `np.zeros((m, n))`, `np.array([[...], [...]])` |
| scalar | `()` | `x @ x`, `np.sum(x)` |

Products involving 1-D vectors follow the meaning you almost always want: `A @ x` is $A\mathbf x$ (shape `(m,)`), `x @ A` is $\mathbf x^{\mathsf T}A$, and `x @ y` is the dot product $\mathbf x^{\mathsf T}\mathbf y$, a scalar. The outer product $\mathbf x\mathbf y^{\mathsf T}$ needs `np.outer(x, y)`, or `x[:, None] * y[None, :]`. Making a vector into an `(n, 1)` column is rarely needed, and it can silently turn later operations into matrices, as the next section shows.

`reshape` reads the entries in row order (the last index changes fastest), and `-1` means "whatever size is left": `np.arange(6).reshape(2, -1)` is `[[0, 1, 2], [3, 4, 5]]`.

```{.python .live}
x = np.array([1.0, 2.0, 3.0])
print("x.shape", x.shape, "  x.T.shape", x.T.shape)
print("x @ x =", x @ x)
print("np.outer(x, x) =\n", np.outer(x, x))
col = x.reshape(3, 1)
print("col.T @ col has shape", (col.T @ col).shape, "and value", (col.T @ col)[0, 0])
print(np.arange(6).reshape(2, -1))
```

## Products and broadcasting {#products}

There are three different products, and they are easy to confuse:

| Code | Meaning | Shapes |
|:---|:---|:---|
| `A @ B` | matrix product $AB$ | `(m, k) @ (k, n)` → `(m, n)` |
| `A * B` | entry by entry, $a_{ij}b_{ij}$ (the Hadamard product) | equal shapes, or shapes that broadcast |
| `np.dot(A, B)` | same as `@` for 1-D and 2-D arrays | use `@` instead |

`A * B` is **not** matrix multiplication. For two square matrices of the same size both run without error, and usually give different answers.

**Broadcasting** decides what `*`, `+`, `-`, `/` and comparisons do when the shapes differ. Line the shapes up on the right. Moving left, each pair of sizes must agree: they are equal, or one of them is 1 and is stretched to match. If one shape runs out of sizes first, its missing sizes count as 1. Otherwise NumPy raises an error.

**Worked example.** A data set `X` has 5 measurements (rows) from 3 sensors (columns), shape `(5, 3)`.

| Expression | Shapes, aligned on the right | Result |
|:---|:---|:---|
| `X - X.mean(axis=0)` | `(5, 3)` and `(3,)` | `(5, 3)`: each column minus its mean |
| `X - X.mean(axis=1)` | `(5, 3)` and `(5,)`: 3 against 5 | error |
| `X - X.mean(axis=1, keepdims=True)` | `(5, 3)` and `(5, 1)` | `(5, 3)`: each row minus its mean |
| `x - y` with `x` `(3,)`, `y` `(3, 1)` | `(3,)` becomes `(1, 3)` | `(3, 3)`, entries $x_j - y_i$ |

The last line is the dangerous one. It does not fail; it returns a matrix where you expected a vector, and the error appears much later, or never.

```{.python .live}
X = np.arange(15.0).reshape(5, 3)
print("column means:", X.mean(axis=0))
print("after centering:", (X - X.mean(axis=0)).mean(axis=0))
try:
    X - X.mean(axis=1)
except ValueError as e:
    print("ValueError:", e)

x = np.array([1.0, 2.0, 3.0])
y = x.reshape(3, 1)
print("shape of x - y:", (x - y).shape)
```

## Sums and loops into array operations {#vectorize}

A loop that runs over the entries of an array can usually be replaced by one array operation. It is shorter, closer to the formula, and usually much faster, because the loop runs in compiled code ([Appendix B.5](G-coding.html#numpy) shows how to measure it).

| Formula | Loop | Array operation |
|:---|:---|:---|
| $s = \sum_{i=1}^n x_i^2$ | `s = 0.0` / `for i in range(n): s += x[i]**2` | `np.sum(x**2)` or `x @ x` |
| $y_i = \sum_j a_{ij}x_j$ | double loop over `i`, `j` | `A @ x` |
| $d_i = x_{i+1} - x_i$, $i = 1..n-1$ | `d[i] = x[i+1] - x[i]` | `x[1:] - x[:-1]` or `np.diff(x)` |
| $T = h\big[\tfrac12f_0 + f_1 + \cdots + f_{n-1} + \tfrac12f_n\big]$ | loop with special ends | `h * (f.sum() - (f[0] + f[-1]) / 2)` |
| $c_{ij} = \lVert\mathbf p_i - \mathbf q_j\rVert$ | double loop | `np.linalg.norm(P[:, None, :] - Q[None, :, :], axis=2)` |
| $m = \max_i\lvert x_i\rvert$, and where | loop with `if` | `np.max(np.abs(x))`, `np.argmax(np.abs(x))` |

Not every loop can go. When step $i$ needs the *result* of step $i-1$, the loop is essential: time stepping in [Chapter 8](08-odes.html), the elimination loop in LU, and the substitutions below. Even then, the inner sums can often be vectorized. Forward substitution ([[alg:substitution]]) shows the pattern:

| Pseudocode (1-based) | Python (0-based) |
|:---|:---|
| for $i = 1, \ldots, n$ do | `for i in range(n):` |
| $y_i \gets \big(b_i - \sum_{j=1}^{i-1}L_{ij}y_j\big)/L_{ii}$ | `y[i] = (b[i] - L[i, :i] @ y[:i]) / L[i, i]` |

The sum over $j = 1, \ldots, i-1$ is over 0-based `j = 0, …, i-1`, which is the slice `:i`. For `i = 0` it is empty, and `L[0, :0] @ y[:0]` is `0.0`, just as the empty sum is 0.

```{.python .live}
def forward_sub(L, b):
    n = len(b)
    y = np.zeros(n)
    for i in range(n):
        y[i] = (b[i] - L[i, :i] @ y[:i]) / L[i, i]
    return y

L = np.array([[1.0, 0, 0], [2, 1, 0], [4, 3, 1]])      # the L of Chapter 5
b = np.array([4.0, 10, 24])
print("y =", forward_sub(L, b), "  scipy:", sla.solve_triangular(L, b, lower=True))
```

This gives $y = (4, 2, 2)$, as in the hand computation of [Chapter 5](05-linear.html#lu).

## Linear algebra names {#linalg}

| Mathematics | NumPy / SciPy | Watch out for |
|:---|:---|:---|
| solve $A\mathbf x = \mathbf b$ | `np.linalg.solve(A, b)` | never `np.linalg.inv(A) @ b` |
| many right-hand sides | `F = sla.lu_factor(A)`, then `sla.lu_solve(F, b)` | factor once ([Chapter 5](05-linear.html#lu)) |
| triangular solve | `sla.solve_triangular(L, b, lower=True)` | the default is upper triangular |
| least squares $\min\lVert A\mathbf c - \mathbf y\rVert_2$ | `np.linalg.lstsq(A, y, rcond=None)[0]` | it returns a tuple; the solution is item 0 |
| eigenvalues, general $A$ | `lam, V = np.linalg.eig(A)` | may be complex; not sorted; eigenvectors are the **columns** `V[:, i]` |
| eigenvalues, symmetric $A$ | `lam, V = np.linalg.eigh(A)` | real, **ascending**; orthonormal columns; reads **only the lower triangle** |
| SVD $A = U\Sigma V^{\mathsf T}$ | `U, s, Vt = np.linalg.svd(A)` | returns $V^{\mathsf T}$, not $V$; `s` is 1-D and descending |
| $\lVert\mathbf x\rVert_2$ | `np.linalg.norm(x)` | |
| $\lVert A\rVert_2$, $\lVert A\rVert_\infty$, $\lVert A\rVert_1$ | `norm(A, 2)`, `norm(A, np.inf)`, `norm(A, 1)` | `norm(A)` alone is the **Frobenius** norm |
| $\kappa_2(A)$ | `np.linalg.cond(A)` | 2-norm by default; `cond(A, np.inf)` for the $\infty$-norm |

**Never form the inverse to solve a system.** `solve(A, b)` factors $A$ once and substitutes. `inv(A) @ b` costs about three times as much, and it is usually less accurate ([Chapter 5](05-linear.html#lu)). The same goes for formulas: $\mathbf x = A^{-1}\mathbf b$ in a book means "solve", and $(A^{\mathsf T}A)^{-1}A^{\mathsf T}\mathbf y$ means "use `lstsq`".

**`eigh` trusts you.** It assumes symmetry and reads only the lower triangle, so a nonsymmetric matrix gives a confident wrong answer:

```{.python .live}
R = np.array([[0.0, 1.0], [-1.0, 0.0]])          # a rotation: eigenvalues are +i and -i
print("eig :", np.linalg.eig(R)[0])
print("eigh:", np.linalg.eigh(R)[0], "  (wrong: eigh used the symmetric matrix [[0, -1], [-1, 0]])")

A = np.array([[3.0, 1.0], [1.0, 2.0], [0.0, 1.0]])
U, s, Vt = np.linalg.svd(A, full_matrices=False)  # reduced SVD: U is 3x2
print("s =", s)
print("U * s @ Vt reproduces A:", np.allclose(U * s @ Vt, A))   # U * s scales column i by s[i]
print("first right singular vector v_1 = Vt[0] =", Vt[0])
```

Two idioms in the last lines are worth learning. First, `U * s` multiplies column $i$ of `U` by $\sigma_i$, which gives $U\Sigma$ without building $\Sigma$. Second, `Vt[0]`, a row of $V^{\mathsf T}$, is the first right singular vector $\mathbf v_1$.

## Floating-point comparisons {#comparisons}

Floating-point results carry rounding errors ([Chapter 1](01-foundations.html#floating-point), [Appendix A.6](N-error-analysis.html#model)), so `==` on computed floats is almost always a bug. `0.1 + 0.2 == 0.3` is `False`. Compare with a tolerance instead:

| Tool | Test | Defaults |
|:---|:---|:---|
| `np.isclose(a, b)` | $\lvert a - b\rvert \le \mathtt{atol} + \mathtt{rtol}\,\lvert b\rvert$, entry by entry | `rtol=1e-5`, `atol=1e-8` |
| `np.allclose(a, b)` | the same, for all entries | same |
| `math.isclose(a, b)` | $\lvert a - b\rvert \le \max(\mathtt{rel\_tol}\max(\lvert a\rvert, \lvert b\rvert),\ \mathtt{abs\_tol})$ | `rel_tol=1e-9`, `abs_tol=0` |
| `np.testing.assert_allclose(actual, desired)` | like `isclose`, and raises an error with a report | `rtol=1e-7`, `atol=0` |

Two traps in `np.isclose`:

- **The default `atol=1e-8` makes every tiny number "close".** `np.isclose(1e-10, 2e-10)` is `True`, although one is twice the other. When the values are small, as with concentrations in mol/L or lengths in meters at the cell scale, set `atol=0` or a value with the right units.
- **It is not symmetric**: the relative part uses $\lvert b\rvert$ only. Put the trusted value second.

**Choosing a tolerance.** A tolerance should come from an error estimate, not from habit. A result that has gone through a computation with condition number $\kappa$ can be trusted to about $\kappa u$ relative error at best ([Appendix A.6](N-error-analysis.html#stability)). A result of a method with truncation error $O(h^p)$ is only as good as that error. Use a tolerance somewhat larger than the error you expect, and say why.

**When `==` is right.** Comparing with an exact value that was assigned, not computed, is fine: a test `if pivot == 0` catches an exact zero pivot, as in [[alg:lu]]. Integers compare exactly. `np.nan == np.nan` is `False`; use `np.isnan`.

```{.python .live}
print(0.1 + 0.2 == 0.3, np.isclose(0.1 + 0.2, 0.3))
print("isclose(1e-10, 2e-10):", np.isclose(1e-10, 2e-10), "   with atol=0:", np.isclose(1e-10, 2e-10, atol=0))
t, h, steps = 0.0, 0.1, 0
for _ in range(10):
    t += h
print(f"ten steps of 0.1 give t = {t!r}; t == 1.0 is {t == 1.0}")
print("safer: t = k*h with an integer k:", 10 * h)
```

## Algorithms line by line {#translations}

This section translates three algorithm boxes from the chapters into Python, one line at a time, and checks each against a library routine. The three are a **selection**: the Thomas algorithm ([[alg:thomas]]), LU factorization with partial pivoting ([[alg:lu]]), and the classical Runge–Kutta method through the general explicit Runge–Kutta step ([[alg:runge-kutta]]). The same method works for every other algorithm in the course:

1. Decide how each quantity is stored, and write down its index shift.
2. Translate one line at a time, keeping the variable names of the pseudocode.
3. Copy any input that the algorithm overwrites.
4. Test on a problem with a known answer, and against a library.

### The Thomas algorithm

[[alg:thomas]] in [Chapter 5](05-linear.html#sparse) numbers the lower diagonal $l_2, \ldots, l_n$, the diagonal $d_1, \ldots, d_n$ and the upper diagonal $u_1, \ldots, u_{n-1}$. Store them as arrays `l` and `u` of length $n - 1$ and `d`, `b` of length $n$. Then:

- $d_i$, $b_i$, $x_i$ are `d[i-1]`, `b[i-1]`, `x[i-1]` (the usual shift by one);
- $u_i$ is `u[i-1]` (also shift by one);
- $l_i$ is `l[i-2]`, a **shift by two**, because the lower diagonal starts at $l_2$.

In the table, the code's `i` is the 0-based index: code `i` equals the pseudocode's $i - 1$.

| Pseudocode (1-based) | Python (0-based) | Shift |
|:---|:---|:---|
| Input $l, d, u, \mathbf b$ | `def thomas(l, d, u, b):` | |
| (the algorithm overwrites $d$ and $\mathbf b$) | `d = np.array(d, dtype=float)`; `b = np.array(b, dtype=float)` | copy, so the caller's arrays are unchanged |
| for $i = 2, \ldots, n$ do | `for i in range(1, n):` | $i = 2..n$ → `1..n-1` |
| $w \gets l_i/d_{i-1}$ | `w = l[i-1] / d[i-1]` | first pass: $l_2$ is `l[0]`, $d_1$ is `d[0]` |
| $d_i \gets d_i - w\,u_{i-1}$ | `d[i] = d[i] - w * u[i-1]` | first pass: $u_1$ is `u[0]` |
| $b_i \gets b_i - w\,b_{i-1}$ | `b[i] = b[i] - w * b[i-1]` | |
| $x_n \gets b_n/d_n$ | `x[n-1] = b[n-1] / d[n-1]` | or `x[-1] = b[-1] / d[-1]` |
| for $i = n-1$ down to $1$ do | `for i in range(n-2, -1, -1):` | $n-1..1$ → `n-2..0` |
| $x_i \gets (b_i - u_i\,x_{i+1})/d_i$ | `x[i] = (b[i] - u[i] * x[i+1]) / d[i]` | first pass: $u_{n-1}$ is `u[n-2]` |
| return $\mathbf x$ | `return x` | |

```{.python .live}
def thomas(l, d, u, b):
    """Thomas algorithm. l, u have length n-1; d, b have length n; l[0] is the pseudocode's l_2.
    No pivoting, so the matrix should be strictly diagonally dominant or symmetric positive definite."""
    d = np.array(d, dtype=float)
    b = np.array(b, dtype=float)
    n = len(d)
    for i in range(1, n):
        w = l[i - 1] / d[i - 1]
        d[i] = d[i] - w * u[i - 1]
        b[i] = b[i] - w * b[i - 1]
    x = np.zeros(n)
    x[n - 1] = b[n - 1] / d[n - 1]
    for i in range(n - 2, -1, -1):
        x[i] = (b[i] - u[i] * x[i + 1]) / d[i]
    return x

# Test 1: the rod of Chapter 5, -u'' = pi^2 sin(pi x), exact solution sin(pi x)
n = 1000
h = 1 / (n + 1)
xs = np.linspace(0, 1, n + 2)[1:-1]
off = -np.ones(n - 1) / h**2
u_rod = thomas(off, 2 * np.ones(n) / h**2, off, np.pi**2 * np.sin(np.pi * xs))
print(f"rod, n = {n}: largest error {np.max(np.abs(u_rod - np.sin(np.pi * xs))):.1e}  (O(h^2) = {h**2:.1e})")

# Test 2: a random diagonally dominant system, against scipy's banded solver
rng = np.random.default_rng(1)
n = 8
l, u = rng.uniform(-1, 1, n - 1), rng.uniform(-1, 1, n - 1)
d, b = rng.uniform(3, 4, n), rng.uniform(-1, 1, n)
ab = np.zeros((3, n))
ab[0, 1:], ab[1], ab[2, :-1] = u, d, l           # scipy's banded storage
x_lib = sla.solve_banded((1, 1), ab, b)
d_before = d.copy()
print("agrees with solve_banded:", np.allclose(thomas(l, d, u, b), x_lib, rtol=1e-12, atol=0))
print("caller's d unchanged:", np.array_equal(d, d_before))
```

### LU factorization with partial pivoting

[[alg:lu]] in [Chapter 5](05-linear.html#pivoting) works on a copy $U$ of $A$. Every index shifts by one. Three lines need more care than the others:

- **The pivot search.** `np.argmax(np.abs(U[j:, j]))` returns a position *within the slice*, which starts at row `j`. Add `j` to get the row of `U`.
- **The row exchange.** `U[[j, k]] = U[[k, j]]` exchanges two rows. The tempting `U[j], U[k] = U[k], U[j]` does not: the right side holds *views* of the rows, so the second assignment copies the already overwritten row back (practice problem 3).
- **"The finished columns of $L$"** are columns $1, \ldots, j-1$ in the pseudocode, which are 0-based columns `0, …, j-1`, the slice `:j` for the 0-based `j`.

| Pseudocode (1-based) | Python (0-based) |
|:---|:---|
| $U \gets A$, $L \gets I$, $P \gets I$ | `U = np.array(A, dtype=float)`; `L = np.eye(n)`; `P = np.eye(n)` |
| for $j = 1, \ldots, n-1$ do | `for j in range(n - 1):` |
| $k \gets$ the row $\ge j$ with the largest $\lvert U_{kj}\rvert$ | `k = j + np.argmax(np.abs(U[j:, j]))` |
| if $U_{kj} = 0$ then fail | `if U[k, j] == 0: raise ValueError("A is singular")` |
| exchange rows $j$ and $k$ of $U$, of $P$, | `U[[j, k]] = U[[k, j]]`; `P[[j, k]] = P[[k, j]]` |
| and of the finished columns of $L$ | `L[[j, k], :j] = L[[k, j], :j]` |
| for $i = j+1, \ldots, n$ do | `for i in range(j + 1, n):` |
| $L_{ij} \gets U_{ij}/U_{jj}$ | `L[i, j] = U[i, j] / U[j, j]` |
| $U_{i,\,j:n} \gets U_{i,\,j:n} - L_{ij}\,U_{j,\,j:n}$ | `U[i, j:] = U[i, j:] - L[i, j] * U[j, j:]` |
| return $P, L, U$ | `return P, L, U` |

The `dtype=float` matters: if `A` holds integers, `U = np.array(A)` is an integer array, and every update is silently truncated (practice problem 4). In the update of row $i$, the pseudocode's columns $j, \ldots, n$ are the 0-based columns `j`, …, `n-1`, where the code's `j` is the pseudocode's $j - 1$. That is the slice `j:`. The pseudocode never sets $U_{ij}$ to zero explicitly. The update makes it $U_{ij} - (U_{ij}/U_{jj})U_{jj}$, which in floating point can be a tiny rounding error instead of an exact 0. Chapter 5's `lu_no_pivot` sets it to `0.0` for that reason, and `np.triu(U)` does the same afterwards.

SciPy's `sla.lu(A)` returns `P, L, U` with $A = PLU$, while the chapter's convention is $PA = LU$. The two permutation matrices are transposes of each other.

```{.python .live}
def lu_pp(A):
    """PA = LU with partial pivoting (the chapter's Algorithm for LU)."""
    U = np.array(A, dtype=float)
    n = U.shape[0]
    L = np.eye(n)
    P = np.eye(n)
    for j in range(n - 1):
        k = j + np.argmax(np.abs(U[j:, j]))
        if U[k, j] == 0:
            raise ValueError("A is singular")
        U[[j, k]] = U[[k, j]]
        P[[j, k]] = P[[k, j]]
        L[[j, k], :j] = L[[k, j], :j]
        for i in range(j + 1, n):
            L[i, j] = U[i, j] / U[j, j]
            U[i, j:] = U[i, j:] - L[i, j] * U[j, j:]
    return P, L, U

rng = np.random.default_rng(2)
A = rng.standard_normal((5, 5))
P, L, U = lu_pp(A)
print("PA = LU:", np.allclose(P @ A, L @ U))
print("largest |multiplier|:", f"{np.max(np.abs(np.tril(L, -1))):.3f}")
Ps, Ls, Us = sla.lu(A)                            # scipy: A = Ps Ls Us
print("same as scipy (P = Ps^T):", np.allclose(P, Ps.T), np.allclose(L, Ls), np.allclose(U, Us))

# The example of Chapter 5 that needs a row exchange
A2 = np.array([[1e-20, 1.0], [1.0, 1.0]])
P2, L2, U2 = lu_pp(A2)
y = sla.solve_triangular(L2, P2 @ np.array([1.0, 2.0]), lower=True)
print("solution of the tiny-pivot example:", sla.solve_triangular(U2, y))
```

### The classical Runge–Kutta method (RK4)

RK4 is written out in [[eq:rk4]]. In code it is cleanest as one case of the general explicit step, [[alg:runge-kutta]], with the Butcher table of [Chapter 8](08-odes.html#rk) stored in arrays `a`, `b`, `c`. Stage $i$ ($i = 1, \ldots, s$) is row `i-1` of an array `k`, so that the stages may be vectors.

| Pseudocode (1-based) | Python (0-based) |
|:---|:---|
| Input: $c_i$, $a_{ij}$ ($j < i$), $b_i$ | `c = np.array([0, 1/2, 1/2, 1])`, `b = np.array([1/6, 1/3, 1/3, 1/6])`, `a` a 4×4 array, zero on and above the diagonal |
| (storage for $k_1, \ldots, k_s$) | `k = np.zeros((s,) + np.shape(y))` |
| for $i = 1, \ldots, s$ do | `for i in range(s):` |
| $k_i \gets f\big(t_n + c_ih,\ y_n + h\sum_{j<i}a_{ij}k_j\big)$ | `k[i] = f(t + c[i] * h, y + h * (a[i, :i] @ k[:i]))` |
| return $y_n + h\sum_i b_ik_i$ | `return y + h * (b @ k)` |

The sum $\sum_{j<i} a_{ij}k_j$ is over $j = 1, \ldots, i-1$; with 0-based `i` it is over `j = 0, …, i-1`, which is `a[i, :i] @ k[:i]`. For the first stage it is an empty sum, and `a[0, :0] @ k[:0]` is zero, of the right shape. With $a_{21} = a_{32} = \tfrac12$ and $a_{43} = 1$, the 0-based entries are `a[1, 0]`, `a[2, 1]` and `a[3, 2]`.

```{.python .live}
c = np.array([0, 1/2, 1/2, 1])
b = np.array([1/6, 1/3, 1/3, 1/6])
a = np.zeros((4, 4))
a[1, 0], a[2, 1], a[3, 2] = 1/2, 1/2, 1

def rk_step(f, t, y, h, a=a, b=b, c=c):
    """One step of an explicit Runge-Kutta method (RK4 by default)."""
    s = len(b)
    k = np.zeros((s,) + np.shape(y))
    for i in range(s):
        k[i] = f(t + c[i] * h, y + h * (a[i, :i] @ k[:i]))
    return y + h * (b @ k)

def rk4(f, t0, t_end, y0, n_steps):
    h = (t_end - t0) / n_steps
    y = np.array(y0, dtype=float)
    for m in range(n_steps):
        y = rk_step(f, t0 + m * h, y, h)
    return y

logistic = lambda t, x: x * (1 - x / 10)                 # alpha = 1, K = 10
print(f"one step, h = 1, from x0 = 1: {rk_step(logistic, 0.0, 1.0, 1.0):.4f}  (Chapter 8: 2.3160)")

exact = 10 / (1 + 9 * np.exp(-2.0))                      # x(2)
errs = [abs(rk4(logistic, 0, 2, 1.0, N) - exact) for N in [10, 20, 40]]
print("errors at t = 2:", [f"{e:.2e}" for e in errs], " observed orders:", np.round(np.log2(np.array(errs[:-1]) / errs[1:]), 2))

# A system: the harmonic oscillator y'' = -y as (y, v), against solve_ivp
osc = lambda t, z: np.array([z[1], -z[0]])
mine = rk4(osc, 0, 5, [1.0, 0.0], 200)
lib = solve_ivp(osc, (0, 5), [1.0, 0.0], rtol=1e-11, atol=1e-12).y[:, -1]
print("system, agrees with solve_ivp to", f"{np.max(np.abs(mine - lib)):.1e}", "  exact (cos 5, -sin 5):", np.round([np.cos(5), -np.sin(5)], 6))
```

## Practice {#practice}

These are exam-style questions: read the code, predict what it prints, and fix it. Do them by hand, without a computer.

**1. (Off by one.)** The code should compute $\sum_{i=1}^{n} i^2$ for $n = 4$.

```python
n = 4
total = 0
for i in range(1, n):
    total += i**2
print(total)
```

(a) What does it print?

(b) What is the correct value?

(c) Fix the loop.

(d) Write the sum as one NumPy expression.

<details><summary>Solution</summary>

(a) `range(1, 4)` is 1, 2, 3, so it prints `14`.

(b) The correct value is $1 + 4 + 9 + 16 = 30$.

(c) `for i in range(1, n + 1):`.

(d) `np.sum(np.arange(1, n + 1)**2)`, or `(np.arange(1, n + 1)**2).sum()`.

</details>

**2. (Shapes.)** What does each line print?

```python
x = np.array([1.0, 2.0, 3.0])
y = x.reshape(3, 1)
print(x.T @ x, x.T.shape)
print((x - y).shape)
print((x - y)[0])
print(np.outer(x, x)[1, 2])
```

<details><summary>Solution</summary>

- `14.0 (3,)`: `x.T` is the same 1-D array, and `x @ x` is the dot product $1 + 4 + 9$.
- `(3, 3)`: `(3,)` and `(3, 1)` broadcast to `(3, 3)`, with entries $x_j - y_i$.
- `[0. 1. 2.]`: row 0 is $x_j - y_0 = x_j - 1$.
- `6.0`: entry `[1, 2]` of $\mathbf x\mathbf x^{\mathsf T}$ is $x_2x_3 = 2\cdot3$ in 1-based terms.

</details>

**3. (A row exchange.)** A student's pivoting step is

```python
U = np.array([[1.0, 2.0], [3.0, 4.0]])
U[0], U[1] = U[1], U[0]
print(U)
```

(a) What does it print?

(b) Explain why it prints that.

(c) Give a correct line.

<details><summary>Solution</summary>

(a)
```
[[3. 4.]
 [3. 4.]]
```
(b) The right side is the tuple `(U[1], U[0])` of **views** into `U`, not copies. The first assignment copies row 1 into row 0. The view `U[0]` now holds `[3, 4]`, so the second assignment copies `[3, 4]` into row 1.

(c) `U[[0, 1]] = U[[1, 0]]` (fancy indexing on the right makes a copy), or `U[[j, k]] = U[[k, j]]` in general.

</details>

**4. (A silent truncation.)** The code below does one step of elimination. The matrix is the one in [Chapter 5](05-linear.html#lu), with a different second row:

```python
A = np.array([[2, 1], [4, 3]])
A[1] = A[1] - 2.5 * A[0]
print(A)
```

(a) What should the second row be in exact arithmetic?

(b) What does the code print?

(c) Explain why it prints that.

(d) Fix it.

<details><summary>Solution</summary>

(a) $(4 - 5,\ 3 - 2.5) = (-1, 0.5)$.

(b) It prints
```
[[ 2  1]
 [-1  0]]
```

(c) `A` is an integer array, because every entry was written as an integer. The right side is a float array. Assigning it into an integer array truncates $0.5$ to $0$ without any warning.

(d) `A = np.array([[2, 1], [4, 3]], dtype=float)`, as `lu_no_pivot` in Chapter 5 and `lu_pp` above do.

</details>

**5. (A loop that never ends.)** A simulation should stop at $t = 1$:

```python
t, h, steps = 0.0, 0.1, 0
while t != 1.0:
    t += h
    steps += 1
    if steps > 20:
        break
print(steps, t)
```

(a) What does it print?

(b) Why does `t` never equal `1.0`?

(c) Rewrite the loop so that it takes exactly 10 steps and ends at exactly $t = 1$.

<details><summary>Solution</summary>

(a) `21 2.1000000000000005`: the safety `break` is what stops it.

(b) 0.1 is not a binary fraction ([Chapter 1](01-foundations.html#floating-point)). After ten additions `t` is `0.9999999999999999`, so the test `t != 1.0` is still true. From then on, `t` only moves away from 1.

(c) Count steps with an integer and compute `t` from it:
```python
n_steps = round(1.0 / h)          # 10
for k in range(1, n_steps + 1):
    t = k * h                     # k*h, not repeated addition
```
At `k = 10`, `t = 10 * 0.1`, which rounds to exactly `1.0`. (In general, `np.linspace(0, 1, n_steps + 1)` gives the times with both ends exact.)

</details>

**6. (Centering data.)** `X` holds 5 measurements (rows) from each of 3 sensors (columns). The code should subtract each sensor's mean from that sensor's column.

```python
X = np.arange(15.0).reshape(5, 3)
Xc = X - X.mean(axis=1)
```

(a) What happens?

(b) Fix it.

(c) After the fix, what should `Xc.mean(axis=0)` print?

(d) If `X` had 3 measurements from 3 sensors, what would the buggy line do?

<details><summary>Solution</summary>

(a) `ValueError: operands could not be broadcast together with shapes (5,3) (5,)`. `X.mean(axis=1)` is the mean of each *row*, shape `(5,)`, and 5 does not match the trailing size 3.

(b) `Xc = X - X.mean(axis=0)`: shape `(3,)` broadcasts across the rows.

(c) `Xc.mean(axis=0)` prints `[0. 0. 0.]`.

(d) With shape `(3, 3)`, the row means have shape `(3,)`, which broadcasts. The code runs without error and subtracts the mean of row $j$ from column $j$. The answer is wrong and there is no message. This is why you should check shapes, not just whether the code runs.

</details>

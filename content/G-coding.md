---
title: "Coding Tutorials"
---

::: {.callout .objectives title="After this appendix you can"}
- Write clear functions with docstrings, default arguments and tests.
- Replace Python loops with NumPy array operations, and predict the shape of the result.
- Make figures that answer a question, with labels, units and the right scales.
- Find the right SciPy routine, read its result, and check that it succeeded.
- Read and write data files, and make random experiments reproducible.
:::

[Chapter 1](01-foundations.html) introduces Python. This appendix goes further, in six short tutorials that you can read in any order. Every box runs in your browser. Change the code and run it again: that is the fastest way to learn what each line does.

```{.python .live .setup}
import numpy as np
import matplotlib.pyplot as plt
```

## 1. Python that reads well {#python}

### Formatting numbers

Scientific results need the right number of digits. An **f-string** puts values into text, and the part after `:` sets the format:

```{.python .live}
x = 2 / 3
err = 1.234567e-7
n = 1234567
print(f"{x}")          # all the digits Python thinks are needed
print(f"{x:.4f}")      # 4 digits after the point
print(f"{err:.2e}")    # scientific notation, 2 digits after the point
print(f"{n:,}")        # thousands separators
print(f"{x:10.4f}|")   # width 10, for lining up tables
print(f"{x = :.3f}")   # name and value, handy when debugging
```

Report errors and tolerances in `e` format. Report other quantities with only as many significant digits as their accuracy supports.

### Containers

| Type | Example | Use it for |
|:---|:---|:---|
| list | `[1, 2.5, "a"]` | an ordered collection that grows |
| tuple | `(3, 4)` | a fixed group, such as a point or a function's several results |
| dict | `{"beta": 0.35, "gamma": 0.1}` | values looked up by name, such as parameters |
| NumPy array | `np.array([1.0, 2.5])` | numbers you compute with |

```{.python .live}
params = {"beta": 0.35, "gamma": 0.10}
params["N"] = 1_000_000                     # add an entry
for name, value in params.items():
    print(f"{name:>6s} = {value}")
print("R0 =", params["beta"] / params["gamma"])

squares = [k**2 for k in range(6)]          # a list comprehension
evens = [k for k in squares if k % 2 == 0]
print(squares, evens)
```

A **comprehension** builds a list from a loop in one line. Use it when the line stays short. For numbers, a NumPy array is usually better still ([section 2](#numpy)).

### Functions

A good function does one job, has a name that says what that job is, and documents its inputs and outputs:

```{.python .live}
def cooling_time(T0, T_room, T_target, k):
    """Time for Newton's law of cooling to bring T0 down to T_target.

    Temperatures in the same units; k in 1/minute. Returns minutes.
    """
    if not (T_room < T_target < T0):
        raise ValueError("need T_room < T_target < T0")
    return np.log((T0 - T_room) / (T_target - T_room)) / k

print(f"{cooling_time(90, 20, 60, 0.1):.2f} minutes")
print(f"{cooling_time(T0=90, T_room=20, T_target=60, k=0.05):.2f} minutes")   # keyword arguments
```

Raising an error for impossible inputs is better than returning a wrong number quietly. Naming the arguments in a call, as in the second `print`, prevents mixing up values of the same type.

**Default arguments** make common choices automatic: `def bisection(f, a, b, tol=1e-10)`. Never use a list or an array as a default value. The default is created once and shared by every call, so changes leak from one call into the next. Use `None` as the default, and create the list or array inside the function.

**Several results** come back as a tuple, which you can unpack: `root, history = bisection(f, 0, 1)`.

A **lambda** is a one-line function without a name, useful for passing a formula to another function: `brentq(lambda x: x - np.cos(x), 0, 1)`.

## 2. NumPy: think in arrays {#numpy}

### Make arrays

```{.python .live}
print(np.linspace(0, 1, 5))        # 5 points from 0 to 1, both ends included
print(np.arange(0, 1, 0.25))       # step 0.25, the end excluded
print(np.zeros((2, 3)))            # shape (rows, columns)
print(np.eye(3))
print(np.full(4, 7.0))
print(np.arange(6).reshape(2, 3))  # same numbers, new shape
```

Use `linspace` when you know the number of points, and `arange` for whole numbers. With a fractional step, `arange` may include or miss the end point because of rounding, as in [Chapter 1](01-foundations.html#floating-point).

### Shape, indexing and masks

```{.python .live}
A = np.arange(12).reshape(3, 4)
print(A, A.shape, A.ndim, A.dtype, sep="\n")
print(A[1, 2], A[-1], A[:, 0])        # one entry, the last row, the first column
print(A[A % 2 == 0])                  # a boolean mask picks entries
B = A.astype(float)
B[B > 6] = np.nan                     # replace selected entries
print(B)
print(np.nanmean(B, axis=0))          # column means that ignore NaN
```

### Watch the type

An array has one type, its `dtype`. Putting a fraction into an integer array *silently* drops the fraction:

```{.python .live}
x = np.array([1, 2, 3])
x[0] = 0.9
print(x, x.dtype)                 # 0.9 became 0
y = np.array([1, 2, 3], dtype=float)
y[0] = 0.9
print(y, y.dtype)
```

Create arrays of results with `np.zeros(n)`, which makes a `float` array, or write `1.0` instead of `1` when you type the entries. Integers have a second trap: they have a fixed size and wrap around silently when a result is too large. On this website NumPy's integers are 32-bit (`int32`), with a largest value of about $2.1\times10^9$. On most computers they are 64-bit, with a largest value of about $9.2\times10^{18}$. So the same code can give different answers in the two places. Convert to `float` before squaring or multiplying large integers.

### Broadcasting

Operations between arrays of different shapes follow one rule. Compare the shapes from the right. Two sizes are compatible if they are equal or one of them is 1, and a size of 1 is stretched to match. A missing size counts as 1.

| Shapes | Result | Why |
|:---|:---|:---|
| `(3,)` and `(3,)` | `(3,)` | equal |
| `(4, 3)` and `(3,)` | `(4, 3)` | the row is used for every row |
| `(4, 1)` and `(3,)` | `(4, 3)` | every pair: a table |
| `(4, 3)` and `(4,)` | error | 3 and 4 differ |

```{.python .live}
t = np.linspace(0, 10, 5)            # times, shape (5,)
k = np.array([0.05, 0.1, 0.2])       # rates, shape (3,)
T = 20 + 70 * np.exp(-k[:, None] * t[None, :])   # (3, 1) with (1, 5) gives (3, 5)
print(T.shape)
print(np.round(T, 1))                # one row per rate, one column per time
```

`k[:, None]` turns a row of 3 into a column of shape `(3, 1)`. Building a table of a formula over two variables this way replaces two nested loops.

### Vectorize, and measure

A Python loop handles one number at a time. A NumPy operation runs a compiled loop over the whole array. The difference is often a factor of 50 or more:

```{.python .live}
import time
x = np.random.default_rng(0).random(1_000_000)

t0 = time.perf_counter()
total = 0.0
for v in x:
    total += v * v
t_loop = time.perf_counter() - t0

t0 = time.perf_counter()
total_np = np.dot(x, x)
t_np = time.perf_counter() - t0

print(f"loop: {t_loop:.3f} s   NumPy: {t_np:.5f} s   about {t_loop / t_np:.0f} times faster")
print("same answer:", np.isclose(total, total_np))
```

Some algorithms are loops by nature: each step of Newton's method or of Euler's method needs the previous one. Vectorize the work *inside* each step, not the steps themselves.

## 3. Figures that answer a question {#plots}

Decide first what the figure should show, then choose the plot. Use the object style, `fig, ax = plt.subplots()`, which scales to several panels:

```{.python .live}
h = np.logspace(-1, -10, 30)
err = np.abs((np.sin(1 + h) - np.sin(1)) / h - np.cos(1))

fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
ax[0].plot(h, err, "o-")
ax[0].set_title("linear axes: hides the story")
ax[1].loglog(h, err, "o-", label="forward difference")
ax[1].loglog(h, h / 2 * np.sin(1), "--", label="truncation, slope 1")
ax[1].set_title("log–log axes: shows two regimes")
for a in ax:
    a.set_xlabel("step h"); a.set_ylabel("error")
ax[1].legend()
plt.tight_layout(); plt.show()
```

| Data | Axes |
|:---|:---|
| error against step size, cost against size | `loglog`: power laws become straight lines, and the slope is the power |
| error against iteration, a quantity that grows or decays exponentially | `semilogy`: exponentials become straight lines |
| everything else | linear |

A checklist for every figure you submit: axis labels with units, a legend if there is more than one line, a sensible scale, and a sentence in the text that says what the reader should see. Save figures for a report with `fig.savefig("name.png", dpi=200, bbox_inches="tight")`, or as `.pdf` for print.

## 4. SciPy: a map {#scipy}

| Problem | Routine | Chapter |
|:---|:---|:---|
| Root of one function in an interval | `scipy.optimize.brentq` | [2](02-roots.html) |
| Root of a system | `scipy.optimize.root` | [2](02-roots.html) |
| Interpolation | `scipy.interpolate.CubicSpline` | [3](03-fitting.html) |
| Integral of a function | `scipy.integrate.quad` | [4](04-calculus.html) |
| Integral of sampled data | `scipy.integrate.trapezoid`, `simpson` | [4](04-calculus.html) |
| Linear system, factorization | `scipy.linalg.solve`, `lu_factor`, `cholesky` | [5](05-linear.html) |
| Sparse linear system | `scipy.sparse.linalg.spsolve`, `cg` | [5](05-linear.html) |
| Eigenvalues, SVD | `numpy.linalg.eigh`, `svd` | [6](06-eigen.html) |
| Minimize, fit | `scipy.optimize.minimize`, `least_squares` | [7](07-optimization.html) |
| Initial value problem | `scipy.integrate.solve_ivp` | [8](08-odes.html) |
| Random numbers and sampling | `np.random.default_rng` | [10](10-markov.html) |

Many routines return a **result object**. Always look at whether it succeeded before using the answer:

```{.python .live}
from scipy.optimize import minimize
from scipy.integrate import quad

res = minimize(lambda p: (p[0] - 1)**2 + 10 * (p[1] + 2)**2, x0=[0, 0])
print(res.success, res.message)
print("x =", res.x, " f =", res.fun, " evaluations:", res.nfev)

value, error_estimate = quad(np.exp, 0, 1)
print(f"quad: {value:.15f} ± {error_estimate:.1e}  (exact {np.e - 1:.15f})")
```

To learn a routine, run `help(minimize)`, or read its page in the SciPy documentation. The examples at the end of each page are often the quickest way in.

## 5. Data in and out {#data}

Most data arrive as text files with comma-separated values (CSV). For files of numbers, NumPy is enough:

```{.python .live}
from pathlib import Path
Path("cooling.csv").write_text("minutes,celsius\n0,90.1\n5,79.6\n10,71.2\n15,63.8\n")

data = np.loadtxt("cooling.csv", delimiter=",", skiprows=1)
t, T = data[:, 0], data[:, 1]
print(t, T)

np.savetxt("fitted.csv", np.column_stack([t, T - 20]), delimiter=",",
           header="minutes,excess_celsius", comments="", fmt="%.3f")
print(Path("fitted.csv").read_text())
```

For files with missing values use `np.genfromtxt`, which fills them with `nan`. For files with columns of text and dates, use pandas on your own computer:

```python
import pandas as pd
df = pd.read_csv("measurements.csv", parse_dates=["date"])
print(df.head())                 # the first rows
print(df.describe())             # count, mean, spread of each numeric column
x = df["temperature"].to_numpy()
```

Keep the original data file unchanged. Do all cleaning in code, so anyone can repeat it.

## 6. Reproducible experiments {#reproducible}

### Random numbers

Create one random number generator with a **seed**, and pass it to everything that needs randomness:

```{.python .live}
def noisy_measurements(rng, n=5, sigma=0.3):
    return 10 + rng.normal(0, sigma, n)

print(noisy_measurements(np.random.default_rng(42)))
print(noisy_measurements(np.random.default_rng(42)))    # the same seed: the same numbers
print(noisy_measurements(np.random.default_rng(43)))
```

A seed makes a result repeatable, but it does not make it typical. Run a random experiment with several seeds before drawing conclusions.

### Test your functions

A test is a known answer that your code must reproduce. Write tests while you write the function, and run them every time you change it:

```{.python .live}
def mean_and_sd(x):
    """Sample mean and sample standard deviation (with n - 1)."""
    x = np.asarray(x, dtype=float)
    m = x.sum() / x.size
    return m, np.sqrt(((x - m)**2).sum() / (x.size - 1))

# Tests: answers known by hand, and agreement with a trusted library
m, s = mean_and_sd([2, 4, 4, 4, 5, 5, 7, 9])
assert m == 5 and np.isclose(s, np.sqrt(32 / 7)), (m, s)
z = np.random.default_rng(0).normal(size=1000)
assert np.allclose(mean_and_sd(z), (z.mean(), z.std(ddof=1)))
print("All tests passed.")
```

Good tests for numerical code compare with a case solved by hand, a trusted library, a property that must hold (such as conservation), or the predicted order of accuracy. Use `np.isclose` or `np.allclose` instead of `==` for floating-point results. On your own computer, the `pytest` package, which is in the course requirements, finds and runs every function whose name starts with `test_`.

### Organize a project

```text
project/
├── README.md          what the project does and how to run it
├── requirements.txt   the packages it needs
├── data/              original data, never edited by hand
├── src/               functions, in .py files, with tests
├── notebooks/         short notebooks that import from src and make figures
└── figures/           generated by code, never edited by hand
```

Move a function out of the notebook into `src` as soon as two notebooks need it. Then your project is easier to check, and your teammates can test and reuse your work.

## Practice {#practice}

**1.** Make a table of $\sin(kx)$ for $k = 1, 2, 3$ and 100 points $x$ in $[0, \pi]$, with no loops. What is its shape? Plot the three rows in one figure.

<details><summary>Answer</summary>

`x = np.linspace(0, np.pi, 100); k = np.arange(1, 4); S = np.sin(k[:, None] * x)` has shape `(3, 100)`. Then `plt.plot(x, S.T)` plots each row: `plot` draws the *columns* of a two-dimensional array, so transpose it.
</details>

**2.** Predict the result of each line, then check:

```python
np.ones((3, 1)) + np.arange(4)
np.ones((3, 2)) + np.arange(3)
np.arange(5)[1:-1]
```

<details><summary>Answer</summary>

Line 1: a `(3, 4)` array whose rows are all `[1, 2, 3, 4]`. Line 2: an error, because the sizes 2 and 3 differ. Line 3: `[1, 2, 3]`.
</details>

**3.** Rewrite this loop as one NumPy line, and time both for `n = 10**6`:

```python
total = 0.0
for k in range(1, n + 1):
    total += 1 / k**3
```

<details><summary>Answer</summary>

`k = np.arange(1, n + 1); total = np.sum(1.0 / k.astype(float)**3)`. The conversion to `float` matters. `np.arange` makes integers, and `k**3` on integers overflows without any warning once the cube passes the largest integer the type can hold. In the browser, NumPy's integers are 32-bit, so that happens for $k > 1290$, and the sum comes out wrong. On most computers they are 64-bit, which postpones the problem to $k > 2{,}097{,}151$ but does not remove it. Check the type with `k.dtype`. The exact sum is $1.2020569\ldots$, and stopping at $n$ leaves out about $1/(2n^2)$.
</details>

**4.** Write `to_kelvin(celsius)` that works for numbers and for arrays, and raises a `ValueError` if any temperature is below absolute zero, $-273.15$ °C. Write two tests.

<details><summary>Answer</summary>

```python
def to_kelvin(celsius):
    celsius = np.asarray(celsius, dtype=float)
    if np.any(celsius < -273.15):
        raise ValueError("temperature below absolute zero")
    return celsius + 273.15

assert np.isclose(to_kelvin(25), 298.15)
assert np.allclose(to_kelvin([-273.15, 0]), [0, 273.15])
```
</details>

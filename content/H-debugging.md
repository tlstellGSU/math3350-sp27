---
title: "Debugging"
---

::: {.callout .objectives title="After this appendix you can"}
- Read a traceback from the bottom up, and find the line in *your* code that failed.
- Recognize the ten errors that cause most failures in this course, and fix each one.
- Find bugs that raise no error at all, using tests, plots and the order of accuracy.
- Use `print`, `assert`, `breakpoint()` and the VS Code debugger to watch a program run.
:::

Every program of any size has bugs at first. Debugging is not a sign of failure. It is a skill with a method, and it gets faster with practice.

## The method {#method}

1. **Reproduce.** Make the failure happen on demand, with the smallest input you can.
2. **Read.** Read the whole error message, starting from the last line.
3. **Locate.** Find the first place where the program's state differs from what you expect. Print or inspect values on either side of a suspect line.
4. **Explain.** State the cause in one sentence before you change anything. "The loop stops one step early because `range(n)` ends at `n - 1`."
5. **Fix, then guard.** Make the fix, and add a test that would have caught the bug, so it cannot return unnoticed.

The common mistake is to skip steps 3 and 4 and change code at random until the error goes away. That often trades a loud bug for a quiet one.

```{.python .live .setup}
import numpy as np
import matplotlib.pyplot as plt
```

## Reading a traceback {#traceback}

When Python stops with an error, it prints a **traceback**: the chain of function calls that led to the failure, oldest first. Run this:

```{.python .live .error}
def total_energy(masses, speeds):
    return sum(kinetic(m, v) for m, v in zip(masses, speeds))

def kinetic(m, v):
    return 0.5 * m * v**2

print(total_energy([1.0, 2.0], [3.0, "4.0"]))
```

Read it from the bottom:

- **The last line** names the error and says what was wrong: `TypeError: unsupported operand type(s) for ** or pow(): 'str' and 'int'`. A string reached arithmetic.
- **The lines above** show where. The last frame is `kinetic`, at `v**2`. Above it are two frames for the line inside `total_energy`: one labeled `<genexpr>`, for the generator expression inside `sum`, and one for `total_energy` itself. The top one is your call with `"4.0"`.
- **The bug is usually in your code, not in a library.** If the bottom frames are inside NumPy or SciPy, go up to the last frame in your own code. That is where the bad value went in.

## The ten common errors {#common}

| Error | What it usually means here | First thing to check |
|:---|:---|:---|
| `NameError: name 'x' is not defined` | A cell or box that defines `x` was not run, or the name is misspelled | Run the earlier cells, top to bottom |
| `TypeError: 'float' object is not callable` (or `'int'`, `'numpy.float64'`) | A variable has replaced a function, for example `f = f(2)` | Names: do not reuse `f`, `sum`, `max`, `list` for values |
| `TypeError: f() missing 1 required positional argument` | Called with too few arguments, or `args=` forgotten in `solve_ivp` | The function's definition and the call |
| `IndexError: index 10 is out of bounds for axis 0 with size 10` | Off by one: indices run from 0 to `n - 1` | Loop bounds, `range(n)` versus `range(n + 1)` |
| `ValueError: operands could not be broadcast together with shapes (50,) (49,)`, or in a plot, `x and y must have same first dimension` | Arrays of different lengths, often after `np.diff` | Print `x.shape` for each array in the line |
| `ValueError: setting an array element with a sequence` | A function returned an array where a number was expected | What each part of the function returns |
| `AttributeError: 'list' object has no attribute 'shape'` | A list where an array was expected | Wrap it: `np.asarray(x)` |
| `ZeroDivisionError` | Division by zero in plain Python | Why the divisor is zero |
| `IndentationError` | Spaces and tabs mixed, or a block not indented | Turn on visible whitespace ([Appendix B.2](F-vscode.html#settings)) |
| `ModuleNotFoundError` | The package is not in the Python that runs the code | The interpreter or kernel ([Appendix B.2](F-vscode.html#interpreter)) |

Try a few. Each of these boxes fails on purpose. Read the message, then fix the code and run it again.

```{.python .live .error}
t = np.linspace(0, 1, 50)
y = t**2
slope = np.diff(y) / np.diff(t)
plt.plot(t, slope)                     # 50 times, 49 slopes
```

```{.python .live .error}
def f(x):
    return x**2 - 2
f = f(1.5)                             # the name now holds a number
print(f(1.4))
```

```{.python .live .error}
x = np.linspace(0, 1, 10)
for i in range(len(x)):
    print(x[i + 1] - x[i])             # the last i has no i + 1
```

## Bugs without an error message {#silent}

The dangerous bugs are the quiet ones: the program runs, prints a number, and the number is wrong. Numerical code has four classic sources of them.

**1. Integer arrays.** Assigning a fraction into an integer array drops the fraction without a word:

```{.python .live}
T = np.array([90, 80, 70])             # integers
T[0] = T[0] * 0.95                     # 85.5 becomes 85
print(T, T.dtype)
```

**2. NaN spreads.** Once a `nan` appears, every result computed from it is `nan`, and comparisons with it are always false, so a loop such as `while err > tol` may stop immediately:

```{.python .live}
x = np.array([1.0, 4.0, -1.0])
r = np.sqrt(x)                         # a warning, not an error
print(r, r.sum())
err = np.nan
print("err > 1e-8 is", err > 1e-8, "   err < 1e-8 is", err < 1e-8)
print("check with np.isfinite:", np.isfinite(r))
```

Make NumPy stop at the first bad value while you hunt for it: `np.seterr(all="raise")` turns these warnings into errors with a traceback.

**3. Units and conventions.** `np.sin` expects radians. A rate per hour used with times in minutes is off by 60. A model that is right in the wrong units still gives the wrong answer. Write units into names and comments: `k_per_min`, `t_hours`.

**4. Stopping too early.** A loop that reaches its iteration limit, or a solver that reports `success=False`, still returns a number. Always check `res.success` and look at the last few steps ([Chapter 2](02-roots.html)).

### Tests that catch quiet bugs

| Test | Example |
|:---|:---|
| A case you can solve by hand | the trapezoid rule is exact for straight lines |
| A trusted library | compare with `quad`, `solve_ivp`, `np.linalg.solve` |
| A property that must hold | conservation of $S + I + R$, symmetry, positivity |
| The predicted order of accuracy | halving $h$ divides the error by $2^p$ |
| A plot | residuals with a pattern, a curve with a kink |

The order of accuracy is the strongest of these. Here is a midpoint rule with a bug that is easy to miss. It gives sensible-looking answers:

```{.python .live .setup}
def midpoint_buggy(f, a, b, n):
    h = (b - a) / n
    x = np.linspace(a + h / 2, b - h / 2, n - 1)     # bug: n - 1 points instead of n
    return h * np.sum(f(x))

for n in [10, 20, 40, 80]:
    print(n, midpoint_buggy(np.sin, 0, np.pi, n))     # the exact value is 2
```

The answers look close to 2, and they improve as $n$ grows. Now measure the order, as in [Chapter 4](04-calculus.html):

```{.python .live}
errors = [abs(midpoint_buggy(np.sin, 0, np.pi, n) - 2) for n in [10, 20, 40, 80, 160]]
print("observed orders:", np.round(np.log2(np.array(errors[:-1]) / errors[1:]), 2))
```

The midpoint rule is second order, but this one shows order 1, so something is wrong. With `n - 1` points that still start at $a + h/2$ and end at $b - h/2$, the spacing is no longer $h$. Change `n - 1` to `n`, and the observed order becomes 2.00. The answers had looked fine. Only the order revealed the bug.

## Tools {#tools}

### `print` and `assert`

Print the values *and* their shapes and types near the suspect line. The `=` form saves typing:

```python
print(f"{x.shape=}, {y.shape=}, {x.dtype=}")
print(f"step {k}: {x=:.6f}, {f(x)=:.2e}")
```

An `assert` states what you believe at that point. If it is false, the program stops there, with your message:

```python
assert x.shape == y.shape, (x.shape, y.shape)
assert np.all(np.isfinite(T)), "temperature became nan or inf"
assert a < b, f"empty interval [{a}, {b}]"
```

Leave useful asserts in the code. They document what each function expects and catch the next bug early.

### `breakpoint()`

A call to `breakpoint()` pauses the program and opens the Python debugger (`pdb`) in the terminal, where you can inspect variables and step through the code. Type these commands at the `(Pdb)` prompt:

| Command | Does |
|:---|:---|
| `p x` | print `x` (any expression works) |
| `n` | run the next line |
| `s` | step into the function called on this line |
| `c` | continue until the next breakpoint |
| `l` | list the code around the current line |
| `w` | show where you are in the chain of calls |
| `q` | quit |

In a notebook, after an error, run `%debug` in a new cell to open the debugger at the place where it failed.

### The VS Code debugger {#vscode}

The debugger does the same with a mouse, and shows everything at once.

1. Click left of a line number to set a **breakpoint**, a red dot.
2. Press F5 and choose **Python File**, or for a notebook cell use **Debug Cell** from the menu next to the cell's run button.
3. The program stops at the breakpoint. The **Variables** panel shows every variable, and arrays can be expanded.
4. Step with F10 (next line), F11 (into a function) and Shift+F11 (out of it). Continue with F5.
5. Right-click a breakpoint to add a **condition**, such as `k == 37` or `not np.isfinite(err)`. The program then stops only when the condition is true. This is invaluable in a loop of 10,000 steps.

Add expressions to the **Watch** panel, such as `x.shape` or `abs(f(x))`, to see them update as you step.

## Notebooks keep hidden state {#notebooks}

A notebook remembers every variable from every cell you have run, in the order you ran them. Deleted and edited cells leave their variables behind. So a notebook can work for you and fail for someone else, or the reverse. Two rules prevent this:

- Run cells from top to bottom. If you go back and change an early cell, run everything after it again.
- Before you submit, use **Restart** and **Run All** ([Appendix B.2](F-vscode.html#run)).

## Asking for help {#help}

When you are stuck, write a **minimal example**: the shortest code that still shows the problem, with its exact output. Writing one often reveals the bug. If it does not, it lets someone else help you quickly. Include:

1. what you expected and what happened instead,
2. the full error message, or the wrong number and the right one,
3. the versions: `python --version` and `numpy.__version__`.

The course allows AI assistance on coursework at the level stated in the [syllabus](syllabus.html#ai). If an AI tool helps you find a bug, say so in your AI Acknowledgement, and check the fix yourself with a test. AI tools often propose changes that silence an error without fixing its cause.

## Practice {#practice}

**1.** This function should return the error of Euler's method for $y' = -y$, $y(0) = 1$, at $t = 1$. Its observed order is 1, exactly as expected for Euler's method, and yet it has a bug. Find it, and explain why the order test did not catch it.

```python
def euler_error(n):
    h = 1 / n
    y = 1.0
    for k in range(n - 1):
        y = y + h * (-y)
    return abs(y - np.exp(-1))
```

<details><summary>Answer</summary>

The loop takes `n - 1` steps, so it stops at $t = 1 - h$ and compares with the exact value at the wrong time. Stopping one step early changes the result by about $e^{-1}h$, which is itself first order, so the order test cannot see it. The two errors even have nearly the same size: for $n = 10$ the buggy and the correct versions give $0.0195$ and $0.0192$. An order test only catches bugs that change the order. The guard is to track the time: add `t += h` in the loop and `assert np.isclose(t, 1.0)` at the end.
</details>

**2.** A student writes `x = np.zeros(5); x[2] = np.sqrt(-1)`, and later finds `np.mean(x)` is `nan`. Where did the `nan` come from, and how could they have found it at once?

<details><summary>Answer</summary>

The `nan` came from `np.sqrt(-1)`, which returns `nan` with a warning. With `np.seterr(all="raise")`, that line would have raised a `FloatingPointError` at once. Another way is to put `assert np.all(np.isfinite(x))` after filling the array.
</details>

**3.** A loop `while abs(x_new - x) > tol:` never ends. Name two possible causes, and a way to make the loop safe.

<details><summary>Answer</summary>

Two possible causes: the iteration diverges or cycles, or `tol` is smaller than rounding allows (for example `1e-20` for numbers near 1). Make it safe with a maximum number of iterations that raises an error when reached, as the algorithms in [Chapter 2](02-roots.html) do.
</details>

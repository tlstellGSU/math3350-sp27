---
title: "Foundations of Scientific Computing"
---

::: {.callout .objectives title="Learning objectives"}
- Describe a scientific question as a model-driven task, a data-driven task, or both, and say how you would verify the answer.
- Write Python with variables, loops, conditions, functions and NumPy arrays, and make labelled plots.
- Predict the type of a Python value, convert between types, and choose a list, tuple, dictionary or array for a job.
- Write a short function as a lambda, and pass functions to other functions.
- Explain how floating-point numbers are stored, and predict when they will mislead you.
- Estimate how the time and memory a program needs grow with the size of the problem.
:::

::: {.callout .prereq title="What you need"}
- Taylor's theorem with a remainder, and the expansion $\cos x = 1 - x^2/2 + \cdots$ near $0$ ([Appendix A.1](A-calculus.html#taylor)).
- The derivative as the slope of the best linear approximation ([Appendix A.1](A-calculus.html#derivative)).
- Comparing a sum with an integral: the integral test ([Appendix A.1](A-calculus.html#series)).
- Big-O and little-o notation, for errors and for cost ([Appendix A.1](A-calculus.html#big-o)).
- Matrix–vector and matrix–matrix products ([Appendix A.3](C-linear-algebra.html#maps)).
- Solving a separable differential equation, such as Newton's law of cooling ([Appendix A.4](D-odes.html#exact)).

If any of these is unfamiliar, read that section first. [Appendix C.1](M-readiness.html) has a short self-check.
:::

::: {.callout .plan title="Two weeks"}
1. What scientific computing is; Python as a calculator; types and containers; errors
2. Conditions, loops, functions and lambda functions
3. Arrays (making, indexing, types and views) and plotting
4. Floating point; time and memory
:::

## What is scientific computing? {#framework}

Scientific computing uses computers to answer scientific questions in a way that other people can check. It combines two kinds of work:

| | Model-driven | Data-driven |
|:--|:---------------|:---------------|
| **Starts from** | a mechanism, written as equations | measurements |
| **Asks** | what must happen if these rules hold? | what pattern do these numbers contain? |
| **Typical tools** | differential equations, root-finding, integration | fitting, interpolation, decompositions |
| **Strength** | explains, and can predict new situations | needs few assumptions about the mechanism |
| **Weakness** | is wrong if the mechanism is wrong | is unreliable outside the range of the data |

Neither is enough alone. A model has parameters that only data can supply, and a pattern in data means little until something explains it. Most real work combines them, and then asks a third question: **how do we know the answer is right?**

![The cycle this course follows. A question leads to a model and to data. Computing connects them, and checking the answer leads to a better question.](fig:framework)

- **Verification**: are we solving the equations correctly? Test the code against exact solutions, conservation laws and known rates of convergence.
- **Validation**: are we solving the correct equations? Compare predictions with data that were *not* used to build the model.

Every chapter in this course uses this frame: a question, a model-driven part, a data-driven part, and a check.

### Model-driven and data-driven: one question, answered three ways {#coffee}

**Question.** A cup of coffee at 90°C sits in a 22°C room. When will it cool to 40°C?

You have measurements for the first 20 minutes only. (These are simulated, so that we know the truth.)

**The model.** Newton's law of cooling says that the temperature falls at a rate proportional to how far it is above the room temperature $T_r$:

$$ \frac{dT}{dt} = -k\,(T - T_r), \qquad T(0) = T_0. $$ {#eq:cooling}

Separate the variables and integrate: $\ln\frac{T - T_r}{T_0 - T_r} = -kt$, so

$$ T(t) = T_r + (T_0 - T_r)\,e^{-kt}. $$ {#eq:cooling-solution}

The model gives the *shape* of the curve. It does not give $k$, which depends on the cup. Taking logarithms turns [[eq:cooling-solution]] into a straight line, $\ln(T - T_r) = \ln(T_0 - T_r) - kt$, so the slope of the data on that scale estimates $-k$. Solving for the time to reach a temperature $T^*$ gives

$$ t^* = \frac1k \ln\frac{T_0 - T_r}{T^* - T_r}. $$ {#eq:cooling-time}

Run this box, which makes the data, then read on.

```{.python .live .setup}
import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(3350)
T_room, T_start, k_true = 22.0, 90.0, 0.045

def cooling(t, k):
    """Newton's law of cooling: temperature after t minutes."""
    return T_room + (T_start - T_room) * np.exp(-k * t)

t_all = np.arange(0, 61, 2.0)
T_all = cooling(t_all, k_true) + rng.normal(0, 0.8, t_all.size)
early = t_all <= 20                      # the data we are allowed to use
```

```{.python .live}
# Data-driven: fit a parabola to the first 20 minutes
coeffs = np.polyfit(t_all[early], T_all[early], 2)

# Both: the model supplies the shape, the data supply k
slope = np.polyfit(t_all[early], np.log(T_all[early] - T_room), 1)[0]
k_fit = -slope

tt = np.linspace(0, 60, 300)
plt.figure()
plt.plot(t_all[early], T_all[early], "o", label="data we used")
plt.plot(t_all[~early], T_all[~early], "o", mfc="none", label="data held back")
plt.plot(tt, np.polyval(coeffs, tt), "--", label="data only: parabola")
plt.plot(tt, cooling(tt, 0.07), ":", label="model only: guessed k = 0.07")
plt.plot(tt, cooling(tt, k_fit), label=f"model and data: k = {k_fit:.4f}")
plt.axhline(40, color="gray", lw=0.8)
plt.xlabel("time (min)"); plt.ylabel("temperature (°C)")
plt.ylim(0, 95); plt.legend(); plt.tight_layout(); plt.show()

print("model and data: reaches 40°C at", round(np.log((T_start - T_room) / (40 - T_room)) / k_fit, 1), "min")
print("truth:         ", round(np.log((T_start - T_room) / (40 - T_room)) / k_true, 1), "min")
```

- **Data only.** The parabola follows the measurements well, then claims that the coffee stops cooling and warms up again.
- **Model only.** The shape is right, but the guessed rate is wrong.
- **Both.** The model gives the shape and the data give the rate. The held-back points are the validation.

A good fit to the data you used is not evidence that a prediction is good. Remember this example all semester.

::: {.callout .note title="How the code boxes work"}
Press **Run** or Shift+Enter. The first run on a page downloads Python into your browser, which can take up to a minute. Boxes on a page share their variables, so run them from top to bottom, or use **Run all examples**. **Stop** ends a program that will not finish, and **Reset** restores the original code.
:::

::: {.callout .quiz title="Check yourself"}
1. The parabola follows the first 20 minutes of data closely. Why is that no evidence that it predicts the 40°C time well?
2. You compare your code's output with the exact solution [[eq:cooling-solution]]. Is that verification or validation? What about comparing it with the held-back points?
3. The straight-line fit of $\ln(T - T_r)$ against $t$ needs one number before it can start. Which one?

<details><summary>Answers</summary>

1. A fit is judged on the data it was built from. The parabola has three free coefficients, so it can follow those points whatever the mechanism. Nothing makes it keep falling toward $T_r$, and it turns back up. Only data that were not used in the fit can test a prediction.
2. Comparing with an exact solution is verification: it checks that the equations are solved correctly. Comparing with held-back measurements is validation: it checks whether the equations describe the coffee.
3. The room temperature $T_r$. Without it, $\ln(T - T_r)$ cannot be computed.

</details>
:::

## Python as a calculator

```{.python .live}
print(2 + 2)
print(17 / 3)        # division
print(17 // 3)       # floor division
print(17 % 3)        # remainder
print(2 ** 10)       # power
print(-3 ** 2)       # power comes before the minus sign
```

Before you run `-17 // 3`, predict the answer.

Names store values. The `=` sign means "compute the right side, then give it this name." It is not a statement of equality, so `n = n + 1` makes sense.

```{.python .live}
n = 10
n = n + 1
width, height = 20, 12
area = width * height
print(f"n = {n}, area = {area}, diagonal = {(width**2 + height**2) ** 0.5:.3f}")
```

Every value has a type, and the type decides what operations mean:

```{.python .live}
for value in [7, 7.0, "7", True, [7, 7]]:
    print(repr(value), type(value).__name__, value * 2)
```

### Types and conversions {#types}

The types you will use most are `int` (whole numbers), `float` (numbers with a decimal point), `complex`, `bool` (`True` or `False`, the result of a comparison), `str` (text) and `None` (no value). Python integers are exact and can be as large as memory allows. Floats carry about 16 significant digits, as the [floating-point section](#floating-point) explains.

```{.python .live}
print(type(3).__name__, type(3.0).__name__, type(3 + 4j).__name__, type(3 > 2).__name__, type("3").__name__, type(None).__name__)
print(2**100)                     # an exact integer, 31 digits long
print(7 / 2, 7 // 2, 6 / 2)       # / always gives a float, even when it divides evenly
print(int("42") + 1, float("2.5") * 2, str(3.0) + " m")   # convert between types
print(int(3.7), int(-3.7))        # int() drops the fraction: it rounds toward zero
print(round(2.5), round(3.5))     # a half goes to the even neighbor
print(True + True, 3 * (2 > 1))   # in arithmetic, True counts as 1 and False as 0
```

Two of these surprise people. `int(-3.7)` is $-3$, not $-4$: it rounds toward zero, while `//` rounds down (`-7 // 2` is $-4$). And `round(2.5)` is $2$, because Python rounds a half to the even neighbor, so that rounding many halves does not push a total up.

Python does not convert between text and numbers on its own. This box stops with a runtime error:

```{.python .live .error}
width = 20
print("width: " + width + " cm")
```

::: {.callout .tip collapse="true" title="Hint"}
`+` joins two strings or adds two numbers, but it cannot mix them. Use `str(width)`, or better, an f-string: `print(f"width: {width} cm")`.
:::

### Containers {#containers}

A **list** holds values in order and can grow. A **tuple** is a fixed group, such as a point, or the several results that a function returns. A **dictionary** (`dict`) looks values up by name, which makes it a good place for the parameters of a model.

```{.python .live}
masses = [1.2, 0.8, 2.5]               # a list (kg)
masses.append(1.0)                     # add an entry at the end
print(masses, len(masses), masses[0], masses[-1])

point = (3.0, 4.0)                     # a tuple
px, py = point                         # unpacking gives each entry a name
print("distance from the origin:", (px**2 + py**2) ** 0.5)

params = {"k": 0.045, "T_room": 22.0}  # a dictionary
print(params["k"], list(params))       # look up by name; the names
```

A name is a label on a value, not a box that holds a copy of it. After `alias = masses`, both names refer to the **same** list, so a change through one shows through the other. To get an independent list, copy it:

```{.python .live}
alias = masses              # a second name for the same list
backup = masses.copy()      # a new list with the same entries
alias.append(9.9)
print("masses:", masses)
print("backup:", backup)
```

The same rule holds for arrays, and it is the reason for the `double_in_place` example under [Functions](#functions) below. [Appendix B.5](G-coding.html#python) has more on containers, including list comprehensions.

### Three kinds of errors

| Kind | What happens | Example |
|:---|:---|:---|
| Syntax error | Python cannot read the code, so nothing runs | a missing colon after `for` |
| Runtime error (exception) | The code starts, then stops with a message | dividing by zero |
| Semantic error | The code finishes, and the answer is wrong | forgetting to divide by 100 for a percentage |

Semantic errors are the dangerous ones, because nothing tells you about them. Verification is how we find them. This box stops with a runtime error. Read the **last line** of the message first, then fix the code.

```{.python .live .error}
print(sin(3.14))
```

::: {.callout .tip collapse="true" title="Hint"}
Python does not load `sin` by default. Add `from math import sin` at the top, or use NumPy's `np.sin`.
:::

## Making decisions and repeating work {#loops}

An `if` statement chooses what to run. Indentation shows which lines belong to it.

```{.python .live}
reynolds = 3000   #@ slider 500 6000 500

if reynolds < 2300:
    flow = "laminar"
elif reynolds < 4000:
    flow = "transitional"
else:
    flow = "turbulent"
print(f"Pipe flow at Re = {reynolds} is usually {flow}.")
```

A `for` loop repeats a known number of times. This one adds the first $n$ terms of $\sum 1/k^2$, which converges to $\pi^2/6$:

```{.python .live}
n = 1000
total = 0.0
for k in range(1, n + 1):      # k = 1, 2, ..., n
    total = total + 1 / k**2
print("partial sum:", total)
print("shortfall:  ", np.pi**2 / 6 - total)
```

A `while` loop repeats until a condition fails. Use it when you do not know how many steps you need, and always include a limit:

```{.python .live}
# How many terms until the next one is smaller than the tolerance?
tol, k, total = 1e-6, 0, 0.0
while k < 10_000_000:
    k += 1
    term = 1 / k**2
    total += term
    if term < tol:
        break
print(f"stopped after {k} terms; shortfall is {np.pi**2 / 6 - total:.1e}, not {tol:.0e}")
```

The last term is below $10^{-6}$, but the error is about 1000 times larger. **A small last step does not mean a small error.** We will meet this trap again in [Chapter 2](02-roots.html).

**Why?** The shortfall is everything we left out. Compare the sum with an integral:

$$ \sum_{k=n+1}^{\infty} \frac{1}{k^2} \;\approx\; \int_n^\infty \frac{dx}{x^2} = \frac1n. $$ {#eq:tail}

The last term is $1/n^2$, but the tail is about $1/n$. With $n = 1001$, the last term is $10^{-6}$ and the tail is $10^{-3}$.

The comparison with an integral gives bounds on both sides, for every power $p > 1$:

::: {.theorem #thm:series-tail title="Tail of a p-series"}
Let $p > 1$ and let $n \ge 1$ be an integer. Then
$$ \frac{1}{(p-1)(n+1)^{p-1}} \;\le\; \sum_{k=n+1}^{\infty} \frac{1}{k^p} \;\le\; \frac{1}{(p-1)\,n^{p-1}}. $$
:::

<details class="proof"><summary>Proof</summary>

The function $x^{-p}$ is decreasing for $x > 0$. On $[k-1, k]$ it is at least $k^{-p}$, and on $[k, k+1]$ it is at most $k^{-p}$, so
$$ \int_k^{k+1} \frac{dx}{x^p} \;\le\; \frac{1}{k^p} \;\le\; \int_{k-1}^{k} \frac{dx}{x^p}. $$
Add these inequalities for $k = n+1, n+2, \ldots$. The intervals fit together, so the sums of the integrals are $\int_{n+1}^\infty x^{-p}\,dx = \dfrac{(n+1)^{1-p}}{p-1}$ on the left and $\int_{n}^\infty x^{-p}\,dx = \dfrac{n^{1-p}}{p-1}$ on the right. Both are finite because $p > 1$.

</details>

For $p = 2$ the tail lies between $1/(n+1)$ and $1/n$, which makes [[eq:tail]] precise. The bound needs only $n$, so it tells you in advance how many terms a given accuracy requires.

::: {.callout .quiz title="Check yourself"}
1. The `while` loop above stopped after 1001 terms. Use [[thm:series-tail]] to give an interval that contains its error.
2. How many terms of $\sum 1/k^3$ make the tail smaller than $10^{-6}$?
3. Why should every `while` loop have a limit on the number of steps?

<details><summary>Answers</summary>

1. Between $1/1002 \approx 9.98\times10^{-4}$ and $1/1001 \approx 9.99\times10^{-4}$. The printed shortfall is $1.0\times10^{-3}$.
2. The tail after $n$ terms is at most $1/(2n^2)$, which is below $10^{-6}$ when $n^2 > 5\times10^5$, so $n = 708$ terms are enough.
3. If the condition never fails, for example because of a bug or because the method does not converge, the loop runs forever. A limit turns that into a failure you can see and report.

</details>
:::

## Functions

A function packages a calculation so that you can name it, reuse it and test it. The text in triple quotes is a **docstring**: what goes in, and what comes out.

```{.python .live}
def mean_and_std(x):
    """Return the mean and sample standard deviation of a 1D sequence."""
    x = np.asarray(x, dtype=float)
    return np.mean(x), np.std(x, ddof=1)

m, s = mean_and_std([1, 2, 3, 4, 5])
print(f"mean = {m}, std = {s:.4f}")
```

::: {.callout .note title="Why ddof=1?"}
With `ddof=1`, NumPy divides by $n-1$ and gives the *sample* standard deviation, here $\sqrt{10/4} \approx 1.581$. The default, `ddof=0`, divides by $n$ and gives $\sqrt{10/5} \approx 1.414$. Both run without complaint, so using the wrong one is a semantic error.
:::

Functions can be passed to other functions. Most tools in this course take the problem as a function:

```{.python .live}
def tabulate(f, xs):
    """Print x and f(x) for each x in xs."""
    for x in xs:
        print(f"{x:6.2f} {f(x):10.5f}")

tabulate(np.cos, [0, 0.5, 1.0])
tabulate(lambda x: x**2 - 2, [1.0, 1.4, 1.5])    # lambda makes a short unnamed function
```

### Lambda functions {#lambda}

`lambda arguments: expression` makes a function whose body is a single expression, and returns its value. These two definitions make the same function:

```{.python .live}
def square(x):
    return x**2

square_too = lambda x: x**2
print(square(3), square_too(3))

hypotenuse = lambda a, b: (a**2 + b**2) ** 0.5      # several arguments
power = lambda x, p=2: x**p                         # a default value
print(hypotenuse(3, 4), power(3), power(3, 3))
```

Lambdas are most useful where a tool asks for a function. `sorted` takes a `key` function that says what to sort by:

```{.python .live}
metals = [("copper", 8.96), ("aluminum", 2.70), ("lead", 11.34), ("iron", 7.87)]   # density, g/cm³
print(sorted(metals, key=lambda m: m[1]))           # lightest first
print(max(metals, key=lambda m: m[1])[0])           # the densest
```

Most methods in this course work on a function of **one** variable, while a model usually has parameters too. A lambda fixes the parameters and leaves one variable free. The `cooling(t, k)` function from the [coffee example](#coffee) becomes a function of $t$ alone:

```{.python .live}
cup = lambda t: cooling(t, 0.045)                   # k fixed at 0.045 per minute
tabulate(cup, [0, 10, 20, 30])
```

A lambda looks up the names it uses when it is **called**, not when it is made. If a parameter changes in between, the function changes with it:

```{.python .live}
rate = 0.1
decay = lambda t: np.exp(-rate * t)
rate = 0.5                                          # changed after decay was made
print(decay(1.0), np.exp(-0.1), np.exp(-0.5))       # decay used rate = 0.5
```

This is a semantic error waiting to happen when you build several functions in a loop. Pass the parameter as an argument instead, or fix it with a default value: `lambda t, rate=rate: np.exp(-rate * t)` keeps the value that `rate` had when the lambda was made.

Use a lambda for a short formula that you pass to another function. Use `def` when the function needs more than one line, a docstring, or a test of its own.

Names created inside a function are **local**: they disappear when it returns. Lists and arrays are different, because a function receives the original object and not a copy:

```{.python .live}
def double_in_place(x):
    x *= 2

a = np.array([1.0, 2.0, 3.0])
b = a              # a second name for the SAME array
c = a.copy()       # a new array
double_in_place(a)
print("a:", a, " b:", b, " c:", c)
```

## Arrays {#arrays}

A **list** is a general container. A NumPy **array** holds numbers of one type and is built for arithmetic:

```{.python .live}
print([1, 2, 3] * 2)               # repeats the list
print(np.array([1, 2, 3]) * 2)     # doubles each entry

x = np.linspace(0, 1, 6)           # 6 equally spaced points, ends included
print(x)
print(x[0], x[-1], x[1:4])         # first, last, and positions 1, 2, 3
print(x[x > 0.5])                  # only the entries that satisfy a condition
```

![Indexing. Counting starts at 0 from the left and at $-1$ from the right. A slice includes its start and excludes its end.](fig:indexing)

Indexing starts at 0, and a slice `x[a:b]` includes `a` but not `b`.

### Making arrays {#making-arrays}

```{.python .live}
print(np.zeros(3), np.ones((2, 2)))
print(np.arange(0, 10, 3))         # start, stop, step: the stop is excluded
print(np.linspace(0, 1, 5))        # a number of points: both ends included
print(np.arange(6).reshape(2, 3))  # the same six numbers as 2 rows and 3 columns

r = np.array([0.5, 2.0, 1.5, 3.2, 0.7])
print(r.min(), r.max(), r.argmax(), r.mean())   # argmax is the POSITION of the largest
print(np.sqrt(r))                  # NumPy functions act on every entry
```

Use `linspace` when you know how many points you want, and `arange` for whole numbers. Functions from the `math` module take one number at a time, so `math.sin` fails on an array; use `np.sin`.

### An array has one type {#dtype}

Every entry of an array has the same type, its `dtype`. Putting a fraction into an integer array drops the fraction without any warning:

```{.python .live}
counts = np.array([1, 2, 3])       # integers, so the dtype is an integer type
counts[0] = 0.9
print(counts, counts.dtype)        # 0.9 became 0

values = np.array([1.0, 2.0, 3.0]) # write 1.0, not 1, or use np.zeros
values[0] = 0.9
print(values, values.dtype)
```

A slice of a list is a new list, but a slice of an array is a **view**: another way of looking at the same numbers. Changing the view changes the original:

```{.python .live}
y = np.array([1.0, 2.0, 3.0, 4.0])
front = y[:2]                      # a view of the first two entries
front[0] = 100.0
print("array:", y)

lst = [1.0, 2.0, 3.0, 4.0]
part = lst[:2]                     # a copy
part[0] = 100.0
print("list: ", lst)
```

Use `y[:2].copy()` when you want an independent piece. [Appendix B.5](G-coding.html#numpy) has more on making, indexing and masking arrays.

A two-dimensional array is a matrix. Its **shape** is (rows, columns), and an **axis** is the direction that an operation collapses:

```{.python .live}
A = np.array([[1.0, 2.0, 3.0],
              [4.0, 5.0, 6.0]])
v = np.array([1.0, 0.0, -1.0])

print("shape:", A.shape)
print("entry (1, 2):", A[1, 2], "  first column:", A[:, 0], "  second row:", A[1])
print("column sums:", A.sum(axis=0), "  row sums:", A.sum(axis=1))
print("A * v  (entry by entry):\n", A * v)
print("A @ v  (matrix times vector):", A @ v)
```

![An axis is the direction that disappears. Summing along axis 0 collapses the rows and gives one number per column.](fig:axes)

`A * v` works although the shapes differ, because NumPy **broadcasts** the smaller array across the larger one. This is convenient, and it is also a common source of semantic errors. Check shapes when a result surprises you.

::: {.callout .quiz title="Check yourself"}
Predict what each line prints, then run it to check.

1. `print(7 // 2 * 2.0)`
2. `print(int(-2.5))`
3. `a = [1, 2]; b = a; b.append(3); print(a)`
4. `print(np.arange(1, 2, 0.25))`
5. `g = lambda x, y=2: x**y; print(g(3))`
6. `v = np.array([2, 4, 6]); v[1] = 4.5; print(v)`

<details><summary>Answers</summary>

1. `6.0`. `7 // 2` is the integer `3`, and multiplying by a float gives a float.
2. `-2`. `int()` rounds toward zero.
3. `[1, 2, 3]`. `b` is a second name for the same list.
4. `[1.   1.25 1.5  1.75]`. The stop, `2`, is excluded.
5. `9`. `y` takes its default value, 2.
6. `[2 4 6]`. The array holds integers, so `4.5` becomes `4`.

</details>
:::

## Plotting

```{.python .live}
freq = 1.0   #@ slider 0.5 5 0.5
x = np.linspace(0, 2 * np.pi, 400)

plt.figure()
plt.plot(x, np.sin(freq * x), label=f"sin({freq} x)")
plt.plot(x, np.cos(freq * x), "--", label=f"cos({freq} x)")
plt.xlabel("x"); plt.ylabel("y")
plt.legend(); plt.tight_layout(); plt.show()
```

Every plot needs axis labels, with units when there are any, and a legend when there is more than one curve.

The axis scale decides what you can see. A power law $y = Cx^p$ is a straight line of slope $p$ on a **log–log** plot, and an exponential $y = Ce^{ax}$ is a straight line on a **semi-log** plot:

```{.python .live}
x = np.linspace(1, 100, 200)
fig, ax = plt.subplots(1, 3, figsize=(10, 3.2))
for a, name in zip(ax, ["linear", "semilogy", "loglog"]):
    draw = {"linear": a.plot, "semilogy": a.semilogy, "loglog": a.loglog}[name]
    draw(x, x**3, label="$x^3$")
    draw(x, np.exp(x / 8), label="$e^{x/8}$")
    a.set_title(name); a.set_xlabel("x"); a.legend()
plt.tight_layout(); plt.show()
```

## Floating-point numbers {#floating-point}

A computer stores a real number in a fixed number of bits, so it can store only some of them. Python's `float` is the IEEE 754 **double precision** format. Its 64 bits hold a sign, an exponent and a fraction:

$$ x = \pm\,(1.b_1 b_2 \ldots b_{52})_2 \times 2^{e}, \qquad -1022 \le e \le 1023. $$

| Part | Bits | Decides |
|:---|:---|:---|
| sign | 1 | positive or negative |
| exponent | 11 | the size of the number |
| fraction | 52 | the precision, about 16 significant decimal digits |

![The 64 bits that store 0.1. The exponent is stored with 1023 added, so the stored 1019 means $2^{-4}$. The fraction repeats 1001 1001 … and is rounded at the end.](fig:bits)

**By hand.** To write 0.1 in binary, double it repeatedly and record the integer part: $0.2 \to 0$, $0.4 \to 0$, $0.8 \to 0$, $1.6 \to 1$, $1.2 \to 1$, $0.4 \to 0$, and from here the pattern repeats. So

$$ 0.1 = (0.0\,0011\,0011\,0011\ldots)_2 = (1.1001\,1001\ldots)_2 \times 2^{-4}. $$

The decimal 0.1 is a repeating fraction in binary, just as 1/3 is in decimal, so it must be rounded:

```{.python .live}
print(f"{0.1:.25f}")
print(0.1 + 0.2, 0.1 + 0.2 == 0.3)
print(np.isclose(0.1 + 0.2, 0.3))      # compare floats with a tolerance
```

### Precision is relative

![Every positive number in a tiny floating-point system with 3 fraction bits and exponents from $-2$ to $2$. The spacing doubles at each power of 2, so the *relative* spacing stays about the same.](fig:spacing)

The gap between 1 and the next double is **machine epsilon**, $\varepsilon = 2^{-52} \approx 2.2 \times 10^{-16}$. Rounding to the nearest double makes a relative error of at most $\varepsilon/2$. The absolute gap grows with the number:

```{.python .live}
print("machine epsilon:", np.finfo(float).eps, " 2**-52 =", 2.0**-52)
for x in [1.0, 1e6, 1e16]:
    print(f"gap after {x:8.0e}: {np.spacing(x):.2e}")
print("1e16 + 1 == 1e16 ?", 1e16 + 1 == 1e16)
```

We can state this as one rule. If $\operatorname{fl}(x)$ is the double nearest to $x$, and $x$ is in the normal range, then

$$ \operatorname{fl}(x) = x(1 + \delta), \qquad |\delta| \le u = \tfrac12\varepsilon \approx 1.1\times10^{-16}. $$ {#eq:rounding}

Each arithmetic operation is also rounded correctly: when the exact result is in the normal range, $\operatorname{fl}(x + y) = (x+y)(1+\delta)$, and the same for $-$, $\times$ and $\div$. All of the error analysis in this course starts from this rule.

::: {.theorem #thm:fp-rounding title="Relative rounding error"}
Let $x$ be a real number with $2^{-1022} \le |x| \le x_{\max}$, where $x_{\max} = (2 - 2^{-52})\,2^{1023} \approx 1.8\times10^{308}$ is the largest double. Then the double $\operatorname{fl}(x)$ nearest to $x$ satisfies
$$ \frac{|\operatorname{fl}(x) - x|}{|x|} \le 2^{-53} = u. $$
Equivalently, $\operatorname{fl}(x) = x(1 + \delta)$ with $|\delta| \le u$, which is [[eq:rounding]].
:::

<details class="proof"><summary>Proof</summary>

The sign is stored separately, so take $x > 0$. Let $e$ be the integer with $2^e \le x < 2^{e+1}$. The range of $x$ gives $-1022 \le e \le 1023$, so every number $(1.b_1 \ldots b_{52})_2 \times 2^e$ is a double. These numbers are $2^e + j\,2^{e-52}$ for $j = 0, 1, \ldots, 2^{52} - 1$, equally spaced with gap $2^{e-52}$, and the next double after the last of them is $2^{e+1}$ (when $e = 1023$ there is none, but then $x \le x_{\max}$, the last of them). So $x$ lies between two doubles that are $2^{e-52}$ apart, and the nearer one is within half of that:
$$ |\operatorname{fl}(x) - x| \le 2^{e-53}. $$
Divide by $x \ge 2^e$.

</details>

The bound is relative because the gap grows with the number: dividing by $x$ cancels the factor $2^e$.

### How a computer adds and multiplies {#fp-arithmetic}

The rule $\operatorname{fl}(x \circ y) = (x \circ y)(1 + \delta)$ says *how much* error one operation makes. To see *where* it comes from, work in the tiny system of the spacing figure above: numbers $(1.b_1b_2b_3)_2 \times 2^e$ with 3 fraction bits. The gap after 1 is $\varepsilon = 2^{-3}$, so here $u = 2^{-4} = \tfrac1{16}$. A double works the same way with 52 fraction bits instead of 3.

**Addition.** Add $x = (1.011)_2 \times 2^1 = 2.75$ and $y = (1.101)_2 \times 2^{-1} = 0.8125$.

1. *Align the exponents.* Rewrite the smaller number with the larger exponent by shifting its significand right by $1 - (-1) = 2$ places: $y = (0.01101)_2 \times 2^1$.
2. *Add the significands.* $(1.01100)_2 + (0.01101)_2 = (1.11001)_2$, so the exact sum is $(1.11001)_2 \times 2^1 = 3.5625$.
3. *Normalize.* The result already has the form $1.\ldots$; if the sum had reached 2 or more, we would shift right once and add 1 to the exponent.
4. *Round to 3 fraction bits.* $1.110\,|\,01$: the bits cut off, $01$, are less than half of the last place ($10$), so round down. $\operatorname{fl}(x + y) = (1.110)_2 \times 2^1 = 3.5$.

The relative error is $0.0625/3.5625 \approx 0.018 \le u = 0.0625$, as the rule promises. The error came from step 1: aligning pushed the last bits of $y$ past the end of the significand. If $y$ is less than half the gap at $x$, all of its bits are pushed out and $\operatorname{fl}(x + y) = x$.

**Multiplication.** Multiply $x = (1.011)_2 \times 2^0 = 1.375$ by $y = (1.101)_2 \times 2^1 = 3.25$. No alignment is needed.

1. *Add the exponents:* $0 + 1 = 1$.
2. *Multiply the significands:* $(1.011)_2 \times (1.101)_2 = 1.375 \times 1.625 = 2.234375 = (10.001111)_2$. Two 4-bit significands give a product of up to 8 bits.
3. *Normalize:* $(10.001111)_2 \times 2^1 = (1.0001111)_2 \times 2^2$.
4. *Round to 3 fraction bits:* $1.000\,|\,1111$: the cut-off bits are more than half of the last place, so round up. $\operatorname{fl}(xy) = (1.001)_2 \times 2^2 = 4.5$.

The exact product is $4.46875$, so the relative error is $0.03125/4.46875 \approx 0.007 \le u$. Multiplication never loses bits to alignment; its only error is the final rounding of the long product. When the cut-off bits are *exactly* half of the last place, IEEE arithmetic rounds to the neighbor whose last bit is 0 (**round half to even**), so that ties do not always push results the same way.

The box below imitates the tiny system. `fl3` rounds a number to 3 fraction bits, using Python's `round`, which also rounds half to even.

```{.python .live}
import math

def fl3(x):
    """Round x to the nearest number (1.b1 b2 b3)_2 * 2**e, with ties to even."""
    if x == 0:
        return 0.0
    m, e = math.frexp(x)                  # x = m * 2**e with 0.5 <= |m| < 1
    return round(m * 16) * 2.0**(e - 4)   # keep 4 significant bits

u = 2.0**-4
for label, exact in [("2.75 + 0.8125", 2.75 + 0.8125), ("1.375 * 3.25", 1.375 * 3.25),
                     ("1.75 + 1.375", 1.75 + 1.375)]:
    rounded = fl3(exact)
    print(f"{label:14s} exact {exact:8.5f}   fl {rounded:5.3f}   relative error {abs(rounded - exact) / exact:.4f} <= u = {u}")
```

The last line is a tie: $1.75 + 1.375 = 3.125 = (1.1001)_2 \times 2^1$, exactly halfway between $3.0$ and $3.25$, and it rounds to the even neighbor $(1.100)_2 \times 2^1 = 3$.

Near $10^{16}$ the gap is 2, so adding 1 changes nothing. The 1 is exactly half the gap, and a tie is rounded to the neighbor whose last bit is 0, which is $10^{16}$ itself. Because each operation rounds, even the order of addition matters:

```{.python .live}
print((1e16 + 1.0) - 1e16, "versus", (1e16 - 1e16) + 1.0)

total = 0.0
for _ in range(10):
    total += 0.1
print(total == 1.0, total)
```

Rounding errors like this one build up over many operations. Library functions such as `np.sum` add in a careful order to keep them small.

**How fast do they build up?** Adding $n$ positive numbers from left to right rounds $n - 1$ times, so the relative error is at most about $n u$. Here is the precise statement.

::: {.theorem #thm:recursive-sum title="Error of recursive summation"}
Let $x_1, \ldots, x_n$ be doubles with exact sum $s = x_1 + \cdots + x_n$. Let $\hat s$ be the sum computed from left to right: $\hat s_1 = x_1$, $\hat s_k = \operatorname{fl}(\hat s_{k-1} + x_k)$ for $k = 2, \ldots, n$, and $\hat s = \hat s_n$. Suppose that no partial sum overflows and that $(n-1)u < 1$. Then
$$ |\hat s - s| \le \gamma_{n-1} \sum_{i=1}^n |x_i|, \qquad \gamma_m = \frac{mu}{1 - mu}. $$
For fixed $n$, $\gamma_{n-1} = (n-1)u + O(u^2)$ as $u \to 0$. So, to first order, $|\hat s - s| \le (n-1)\,u \sum |x_i|$.
:::

<details class="proof"><summary>Proof</summary>

Each addition satisfies $\hat s_k = (\hat s_{k-1} + x_k)(1 + \delta_k)$ with $|\delta_k| \le u$. (This is [[eq:rounding]] for sums in the normal range; a sum that falls below it is computed exactly, so $\delta_k = 0$.) Unrolling the recursion,
$$ \hat s = x_1 \prod_{k=2}^{n}(1 + \delta_k) + \sum_{i=2}^{n} x_i \prod_{k=i}^{n} (1 + \delta_k), $$
so $\hat s - s = \sum_i x_i (P_i - 1)$, where each $P_i$ is a product of at most $n - 1$ factors $1 + \delta_k$.

*Claim:* a product $P$ of $m$ such factors, with $mu < 1$, satisfies $|P - 1| \le \gamma_m$. Indeed $(1 - u)^m \le P \le (1 + u)^m$. For the upper side, $1 + t \le e^t$ and $e^{t} \le 1/(1 - t)$ for $0 \le t < 1$ give $(1 + u)^m - 1 \le e^{mu} - 1 \le \dfrac{1}{1 - mu} - 1 = \gamma_m$. For the lower side, Bernoulli's inequality $(1 - u)^m \ge 1 - mu$ gives $1 - P \le mu \le \gamma_m$.

Since $\gamma_m$ increases with $m$, every $|P_i - 1| \le \gamma_{n-1}$, and $|\hat s - s| \le \gamma_{n-1}\sum_i |x_i|$. Finally, $\gamma_{n-1} - (n-1)u = \dfrac{(n-1)^2u^2}{1 - (n-1)u}$, which is $O(u^2)$ for fixed $n$.

</details>

For positive numbers $\sum|x_i| = s$, so the relative error is at most $\gamma_{n-1} \approx (n-1)u$. Two remarks. First, $s$ is the exact sum of the *stored* numbers: the error made when 0.1 is first rounded to a double is separate. Second, this is a worst case. Adding 0.1 a million times, in the box below, gives an error of $1.3\times10^{-6}$, while the bound is $1.1\times10^{-5}$.

Two methods do much better. Adding in pairs, like a tournament, gives a bound that grows like $u\log_2 n$. This pairwise method is what `np.sum` uses on long arrays. **Compensated summation** tracks the lost digits and adds them back:

::: {.algorithm #alg:kahan title="Compensated (Kahan) summation"}
Input: numbers $x_1, \ldots, x_n$
Output: their sum $s$, with an error bound that hardly grows with $n$
$s \gets 0$, $c \gets 0$ // $c$ holds the digits lost so far
for $i = 1, \ldots, n$ do
  $y \gets x_i - c$
  $t \gets s + y$ // low digits of $y$ are lost here
  $c \gets (t - s) - y$ // recover what was lost
  $s \gets t$
return $s$
:::

In exact arithmetic $c$ is always zero. On a computer it recovers the rounding error of $s + y$ (exactly, when $|s| \ge |y|$), so the algorithm works *because* arithmetic is inexact.

```{.python .live}
def kahan(x):
    s = c = 0.0
    for value in x:
        y = value - c
        t = s + y
        c = (t - s) - y
        s = t
    return s

n = 1_000_000
naive = 0.0
for _ in range(n):
    naive += 0.1
print(f"left to right: error {abs(naive - n / 10):.1e}")
print(f"compensated:   error {abs(kahan([0.1] * n) - n / 10):.1e}")
```

### The limits

```{.python .live}
info = np.finfo(float)
print("largest:          ", info.max)
print("smallest normal:  ", info.tiny)
with np.errstate(all="ignore"):
    big = np.float64(1e308)
    print("overflow:         ", big * 10)
    print("underflow:        ", np.float64(1e-200) * 1e-200)
    print("inf - inf:        ", np.inf - np.inf)
print("nan == nan:       ", np.nan == np.nan, "  so use np.isnan")
```

Integers behave differently. Python's own integers never overflow, but NumPy's have a fixed size and wrap around without an error:

```{.python .live}
print(2**31)                                          # Python int: no limit
print(np.array([2**31 - 1], dtype=np.int32) + np.int32(1))   # 32-bit: wraps
```

### Cancellation

Subtracting two nearly equal numbers removes the digits they share and leaves the rounding errors. This is **catastrophic cancellation**. For small $x$, $(1 - \cos x)/x^2$ should be close to $1/2$:

```{.python .live}
print("     x        1 - cos x form     rewritten form")
for x in [1e-2, 1e-4, 1e-6, 1e-8]:
    direct = (1 - np.cos(x)) / x**2
    rewritten = 2 * np.sin(x / 2)**2 / x**2      # the same in exact arithmetic
    print(f"{x:8.0e}   {direct:16.12f}   {rewritten:16.12f}")
```

The two formulas are equal in algebra and different on a computer. When a result loses accuracy, look for a subtraction, and rewrite it.

**How much is lost?** Suppose that $a$ and $b$ carry relative errors of at most $u$. Then the relative error of $a - b$ is at most about

$$ \frac{|a| + |b|}{|a - b|}\; u. $$ {#eq:cancellation}

When $a \approx b$, the fraction is huge. For $1 - \cos x$ with $x = 10^{-4}$, it is $2/(5\times10^{-9}) = 4 \times 10^8$, so about 8 or 9 of the 16 digits are lost. The rewritten form uses $1 - \cos x = 2\sin^2(x/2)$, which has no subtraction.

![Relative error of the two formulas for $(1 - \cos x)/x^2$. The direct form loses digits steadily as $x$ shrinks, following the prediction $4u/x^2$.](fig:cancellation)

### The problem or the method?

Formula [[eq:cancellation]] measures how strongly one subtraction amplifies errors in its inputs. The same question can be asked of any function: if the input has a small relative error, how large is the relative error of the output?

::: {.theorem #thm:rel-condition title="Relative condition number"}
Let $f$ be twice continuously differentiable on an open interval that contains $x$, with $x \ne 0$ and $f(x) \ne 0$. Then, as $\delta \to 0$,
$$ \frac{f\big(x(1 + \delta)\big) - f(x)}{f(x)} = \frac{x\,f'(x)}{f(x)}\,\delta + O(\delta^2). $$
So, to first order, a relative error $\delta$ in $x$ becomes a relative error $\kappa_f(x)\,|\delta|$ in $f(x)$, where
$$ \kappa_f(x) = \left|\frac{x\,f'(x)}{f(x)}\right| $$
is the **relative condition number** of $f$ at $x$.
:::

<details class="proof"><summary>Proof</summary>

Choose $\rho > 0$ so that $[x - \rho, x + \rho]$ lies in the interval, and let $M_2$ be the maximum of $|f''|$ there. Put $h = x\delta$, and take $|\delta| \le \rho/|x|$ so that $|h| \le \rho$. Taylor's theorem with the Lagrange remainder ([Appendix A.1](A-calculus.html#taylor)) gives
$$ f(x + h) = f(x) + f'(x)\,h + \tfrac12 f''(\xi)\,h^2 $$
for some $\xi$ between $x$ and $x + h$. Divide by $f(x)$ and substitute $h = x\delta$:
$$ \frac{f(x + h) - f(x)}{f(x)} = \frac{x f'(x)}{f(x)}\,\delta + R, \qquad |R| \le \frac{M_2\,x^2}{2|f(x)|}\,\delta^2. $$

</details>

The condition number belongs to the *problem*, not to the formula used to compute it. Three examples:

- For $f(a) = a - b$ with $b$ fixed, $\kappa_f(a) = |a|/|a - b|$, which is huge when $a \approx b$. Perturbing $b$ as well gives [[eq:cancellation]].
- For $f(x) = 1 - \cos x$, $\kappa_f(x) = \dfrac{|x\sin x|}{1 - \cos x} \to 2$ as $x \to 0$. The problem is **well-conditioned**. The digits that the direct formula loses are lost by the *method*, which subtracts two rounded numbers that nearly agree, and the rewritten formula recovers them.
- For $f(x) = \ln x$, $\kappa_f(x) = 1/|\ln x|$, which is about 1000 at $x = 1.001$. This problem is **ill-conditioned**: if $x$ itself carries a relative error of $u$, about three of its digits are lost in $\ln x$ whatever formula you use.

A large error has two possible causes: an ill-conditioned problem, which no method can fix, or an unstable method, which a better formula can.

::: {.callout .tip title="Four habits"}
1. Compare floats with a tolerance, never with `==`.
2. Distrust the difference of two nearly equal numbers.
3. Think in relative error: 16 digits is the most you can ever have.
4. Report only the digits you can defend.
:::

::: {.callout .quiz title="Check yourself"}
1. Why is `0.5 + 0.25 == 0.75` true, while `0.1 + 0.2 == 0.3` is false?
2. You add $10^6$ positive doubles from left to right. What does [[thm:recursive-sum]] say about the relative error?
3. Suppose $x$ is given to full double precision. Computed directly, both $1 - \cos x$ at $x = 10^{-4}$ and $\ln x$ at $x = 1.001$ lose digits. Which one can a better formula fix, and why?

<details><summary>Answers</summary>

1. $0.5 = 2^{-1}$, $0.25 = 2^{-2}$ and $0.75$ are exact in binary, so nothing is rounded. $0.1$, $0.2$ and $0.3$ all repeat in binary and are rounded, and the rounded sum of the first two is not the rounded value of $0.3$.
2. It is at most $\gamma_{n-1} \approx (n - 1)u \approx 10^6 \times 1.1\times10^{-16} \approx 1.1\times10^{-10}$, so at least about 9 correct digits.
3. $1 - \cos x$: its condition number is about 2, so the loss comes from the subtraction in the formula, and $2\sin^2(x/2)$ avoids it. $\ln x$ near 1 has condition number about 1000, so the loss comes from the problem and no formula can avoid it. (If you are given $t = x - 1$ exactly instead, `np.log1p(t)` is accurate, but that is a different problem with a different input.)

</details>
:::

## Time complexity {#complexity}

Two programs can give the same answer with very different amounts of work. We count basic arithmetic operations as a function of the problem size $n$, and keep only the term that grows fastest. An algorithm is $O(g(n))$ if, for large $n$, its work is at most a constant times $g(n)$. Dropping the slower terms is justified by **little-o**: a term $t(n)$ is $o(g(n))$ when $t(n)/g(n) \to 0$. For example, in $n^2 + 100n$ the term $100n$ is $o(n^2)$, so it becomes a negligible fraction of the work ([Appendix A.1](A-calculus.html#big-o) has both definitions).

| Work | Example | If $n$ doubles, work grows by |
|:---|:---|:---|
| $O(1)$ | look up one array entry | nothing |
| $O(\log n)$ | binary search in a sorted list of $n$ entries | one more step |
| $O(n)$ | add $n$ numbers | 2 times |
| $O(n \log n)$ | sort $n$ numbers | a little over 2 times |
| $O(n^2)$ | multiply an $n \times n$ matrix by a vector | 4 times |
| $O(n^3)$ | multiply two $n \times n$ matrices, solve a linear system | 8 times |

![Growth of the common orders of work. On log–log axes the slope is the exponent. At $10^9$ operations per second, the dashed line is one second of work.](fig:growth)

The gap is not academic. At $10^9$ operations per second and $n = 10^6$, an $O(n\log n)$ method takes 0.02 seconds. An $O(n^2)$ method takes 17 minutes, and an $O(n^3)$ method takes 32 years.

To count, look at the loops. A matrix–vector product computes $n$ dot products, each with $n$ multiplications and $n-1$ additions, so it costs $n(2n-1) = 2n^2 - n$ operations. A matrix–matrix product is $n$ of those: $2n^3 - n^2$.

The algorithm matters more than the computer. Here are two ways to evaluate a polynomial $a_0 + a_1 x + \cdots + a_n x^n$, with the multiplications counted:

**From scratch.** The code below uses $k$ multiplications to build $x^k$ and one more for the coefficient. The total is $\sum_{k=0}^n (k+1) = (n+1)(n+2)/2$, which is $O(n^2)$.

**Horner's method.** Factor out $x$ repeatedly, and each coefficient needs only one multiplication and one addition:

$$ p(x) = a_0 + x\Big(a_1 + x\big(a_2 + \cdots + x(a_{n-1} + x\,a_n)\big)\Big). $$ {#eq:horner}

::: {.algorithm #alg:horner title="Horner's method"}
Input: coefficients $a_0, \ldots, a_n$ and a point $x$
Output: $p(x) = \sum_k a_k x^k$
$s \gets a_n$
for $k = n-1$ down to $0$ do
  $s \gets s\,x + a_k$
return $s$
:::

**By hand.** For $p(x) = 2 - 3x + 4x^2$ at $x = 5$: start with $4$, then $4\cdot5 - 3 = 17$, then $17\cdot5 + 2 = 87$.

```{.python .live}
def naive(a, x):
    """Compute each power from scratch."""
    total, mults = 0.0, 0
    for k, ak in enumerate(a):
        power = 1.0
        for _ in range(k):
            power *= x; mults += 1
        total += ak * power; mults += 1
    return total, mults

def horner(a, x):
    """Rewrite as a0 + x (a1 + x (a2 + ...))."""
    total, mults = 0.0, 0
    for ak in reversed(a):
        total = total * x + ak; mults += 1
    return total, mults

for n in [10, 100, 1000]:
    a = np.ones(n + 1)
    print(f"degree {n:5d}:  naive {naive(a, 0.5)[1]:8d}   Horner {horner(a, 0.5)[1]:6d} multiplications")
```

The counts match: $(n+1)(n+2)/2 = 66$ for $n = 10$. (The code starts Horner's method from $s = 0$, so it uses $n + 1$ multiplications instead of $n$.)

### Measuring time

Theory gives the growth rate. Measurement gives the constant, which can be large. NumPy's operations run in compiled code, so replacing a Python loop with one array operation changes the constant and not the order:

```{.python .live .setup}
import time

def seconds(f, min_time=0.05):
    """Average time for one call of f(), repeated until the clock is reliable."""
    repeats = 1
    while True:
        start = time.perf_counter()
        for _ in range(repeats):
            f()
        elapsed = time.perf_counter() - start
        if elapsed >= min_time:
            return elapsed / repeats
        repeats *= 2
```

```{.python .live}
def loop_sum(x):
    total = 0.0
    for value in x:
        total += value
    return total

ns = np.array([1000, 4000, 16000, 64000])
loop = np.array([seconds(lambda: loop_sum(np.ones(n))) for n in ns])
vect = np.array([seconds(lambda: np.sum(np.ones(n))) for n in ns])

plt.figure()
plt.loglog(ns, loop, "o-", label="Python loop")
plt.loglog(ns, vect, "s-", label="np.sum")
plt.xlabel("n"); plt.ylabel("seconds"); plt.legend(); plt.tight_layout(); plt.show()
print(f"slope for the loop: {np.polyfit(np.log(ns), np.log(loop), 1)[0]:.2f} (theory: 1)")
print(f"speedup at n = {ns[-1]}: about {loop[-1] / vect[-1]:.0f} times")
```

On a log–log plot, the slope is the exponent. Measured slopes are often below the theory for small $n$, because fixed overhead hides the growth.

## Memory {#memory}

A double takes 8 bytes. An $n \times n$ matrix takes $8n^2$ bytes, so memory, not time, is often the first limit you hit:

```{.python .live}
for n in [100, 1000, 10_000, 100_000]:
    print(f"n = {n:7,d}:  matrix of doubles {8 * n**2 / 1e9:10.4f} GB")

A = np.zeros((1000, 1000))
print("check:", A.nbytes, "bytes;  float32:", A.astype(np.float32).nbytes, "bytes")
```

At $n = 100{,}000$ the matrix needs 80 GB. If most of its entries are zero, storing only the nonzero ones solves the problem. We use this in [Chapter 5](05-linear.html).

![A slice is a second window onto the same memory. A copy has its own.](fig:views)

Slices are **views**: they share memory with the original. That saves space, and it means that changing one changes the other. Use `.copy()` when you need independent data.

```{.python .live}
x = np.arange(6)
view, copy = x[:3], x[:3].copy()
x[0] = 99
print("view:", view, " copy:", copy)
```

### Trading memory for time

Suppose that you need the sum of `x[a:b]` for many different pairs `a, b`. Adding each range from scratch costs $O(n)$ per question. Storing the running totals costs $O(n)$ memory once, and then every question takes one subtraction:

$$ \sum_{i=a}^{b-1} x_i = C_b - C_a, \qquad C_j = \sum_{i=0}^{j-1} x_i. $$ {#eq:prefix}

```{.python .live}
x = rng.random(100_000)
running = np.concatenate([[0.0], np.cumsum(x)])     # extra memory: n + 1 doubles

a, b = 12_345, 98_765
print("direct:      ", x[a:b].sum())
print("from totals: ", running[b] - running[a])
print(f"time ratio:   {seconds(lambda: x[a:b].sum()) / seconds(lambda: running[b] - running[a]):.0f}")
```

The last digits can differ. The second method subtracts two large running totals, so it gives up a little accuracy as well as memory.

::: {.callout .quiz title="Check yourself"}
1. You double $n$. By what factor do the time and the memory of a product of two $n \times n$ matrices grow?
2. How many bytes does a $1000 \times 1000$ array of `float32` need?
3. After `v = x[:3]`, you set `v[0] = 5`. What happens to `x`, and how do you prevent it?

<details><summary>Answers</summary>

1. The work, $2n^3 - n^2$, grows by about 8. The memory, $3 \times 8n^2$ bytes for the three matrices, grows by 4.
2. $10^6$ entries of 4 bytes each: $4\times10^6$ bytes, half of the 8 MB in double precision.
3. `x[0]` becomes 5 too, because a slice is a view of the same memory. Use `v = x[:3].copy()`.

</details>
:::

## Working on your own computer

For assignments you can use either of these:

- **Google Colab.** Upload a chapter notebook to read and run, or start a new notebook for an assignment ([Appendix B.3](I-colab.html)). There is nothing to install.
- **A local installation.** Download the [starter kit](files/starter-kit.zip) and follow [Appendix B.2](F-vscode.html), which sets up Python, VS Code and a virtual environment step by step. [Appendix B.1](E-terminal.html) introduces the terminal, if you have not used one.

::: {.callout .next title="Where this leads"}
The rule [[eq:rounding]] is the starting point of **backward error analysis**, which asks for which nearby input a computed answer is exactly right. Together with the condition number, it separates the error caused by the problem from the error caused by the method. In [Chapter 2](02-roots.html), the condition of a root limits every root-finder. In [Chapter 4](04-calculus.html#vcurve), rounding error competes with the error of the formula when you choose a step size. In [Chapter 5](05-linear.html), the condition number of a matrix predicts how many digits a linear solve loses. The standard reference is N. J. Higham, *Accuracy and Stability of Numerical Algorithms* (2nd edition, SIAM, 2002), whose Chapter 4 treats summation in depth.
:::

## Summary

| Idea | Remember |
|:---|:---|
| Framework | model + data + verification; hold back data to validate |
| Types | `/` always gives a float; `int()` drops the fraction; an array keeps one `dtype` |
| Names | `b = a` is a second name for the same list or array; `.copy()` makes a new one; an array slice is a view |
| Functions | `def` for anything with a name and a docstring; `lambda` for a short formula passed to another function |
| Floating point | about 16 digits, relative; watch for cancellation |
| Time | count operations; the slope on a log–log plot is the exponent |
| Memory | 8 bytes per double; $8n^2$ bytes for a matrix |

**References and further reading** (optional; full details in [Appendix C.5](L-references.html)): for Python itself, the free main texts: [Nelson](L-references.html#nelson), [Severance](L-references.html#severance) and [Wentworth et al.](L-references.html#wentworth); for this chapter's numerical topics, [Brown](L-references.html#brown), Ch. 2–7; [Mitsotakis](L-references.html#mitsotakis), Ch. 1–3; [Stanescu and Lee](L-references.html#stanescu), Ch. 2; [Smith](L-references.html#smith), Ch. 4; [Kutz](L-references.html#kutz), Ch. 1.

## Practice problems {#practice}

These problems are similar in scope to exam questions: about 10–15 minutes each, by hand with a calculator, without a computer. A solution is hidden under each one.

**Problem 1 (Physics: relativistic kinetic energy).** A particle with speed $v$ has kinetic energy $K = mc^2(\gamma - 1)$, where $\gamma = 1/\sqrt{1 - \beta^2}$ and $\beta = v/c$. At everyday speeds $\gamma$ is very close to 1.

(a) Show that $\gamma - 1 = \dfrac{\beta^2\gamma^2}{\gamma + 1}$.

(b) Explain why the form in (a) does not suffer from cancellation.

(c) Let $v = 30$ m/s, and take $c \approx 3\times10^8$ m/s, $\gamma - 1 \approx \beta^2/2$ and $u \approx 1.1\times10^{-16}$. Use [[eq:cancellation]] to estimate the relative error of computing $\gamma - 1$ directly.

(d) The code below computes $\gamma - 1$ both ways, and its printed output follows it.

```python
c = 2.99792458e8                     # speed of light, m/s
for v in [3e7, 3e5, 3e3, 3e1]:
    b2 = (v / c)**2
    g = 1 / np.sqrt(1 - b2)
    print(f"{v:6.0e}  {g - 1:.6e}  {b2 * g**2 / (g + 1):.6e}")
```

```
 3e+07  5.044846e-03  5.044846e-03
 3e+05  5.006929e-07  5.006929e-07
 3e+03  5.006928e-11  5.006925e-11
 3e+01  5.107026e-15  5.006925e-15
```

Which column do you trust at $v = 30$ m/s?

(e) How many digits of the other column are correct at $v = 30$ m/s?

(f) Does your answer to (e) agree with the estimate in (c)?

<details><summary>Solution</summary>

(a) From $\gamma^2(1 - \beta^2) = 1$ we get $\gamma^2 - 1 = \beta^2\gamma^2$. Then $\gamma - 1 = \dfrac{\gamma^2 - 1}{\gamma + 1} = \dfrac{\beta^2\gamma^2}{\gamma + 1}$.

(b) Apart from $1 - \beta^2$ inside $\gamma$, this form only multiplies, divides and adds positive numbers. That one subtraction takes a tiny number from 1, so $|a| + |b| \approx |a - b|$ in [[eq:cancellation]] and nothing is amplified.

(c) $\beta = 10^{-7}$, so $\gamma - 1 \approx 5\times10^{-15}$. In [[eq:cancellation]], $a = \gamma \approx 1$ and $b = 1$, so the factor is $2/(5\times10^{-15}) = 4\times10^{14}$, and the relative error can be up to about $4\times10^{14} \times 1.1\times10^{-16} \approx 0.04$, or 4%.

(d) Trust the last column, the stable form.

(e) At 30 m/s the direct form gives $5.107\times10^{-15}$ instead of $5.007\times10^{-15}$: an error of 2%, so only the first digit is right.

(f) Yes. That is within the estimate of about 4% from (c). At 3000 m/s the direct form is off in the seventh digit, a relative error of about $6\times10^{-7}$, again within the estimate $4u/\beta^2 \approx 4\times10^{-6}$.

</details>

**Problem 2 (Astronomy: positions in single precision).** A solar-system code measures positions from the Sun in meters. Earth is about $1.496\times10^{11}$ m away, and $2^{37} \approx 1.374\times10^{11}$.

(a) Find the gap between consecutive doubles near $1.496\times10^{11}$.

(b) NumPy's `float32` (single precision) has 23 fraction bits instead of 52. Find its gap near $1.496\times10^{11}$.

(c) The argument of [[thm:fp-rounding]] with 23 fraction bits gives $u = 2^{-24} \approx 6.0\times10^{-8}$ for single precision. Bound the error, in meters, of storing Earth's distance in each format.

(d) This code moves a body 1 km at a time, 1000 times, and prints `0.0`.

```python
x = np.float32(1.495978707e11)   # Earth-Sun distance in meters, single precision
start = x
for _ in range(1000):
    x = x + np.float32(1000.0)   # move 1 km at a time
print(x - start)
```

Explain why it prints `0.0`.

(e) Suggest two fixes.

<details><summary>Solution</summary>

(a) Since $2^{37} \le 1.496\times10^{11} < 2^{38}$, the number is $(1.b_1b_2\ldots)_2 \times 2^{37}$. With 52 fraction bits the gap is $2^{37-52} = 2^{-15} \approx 3.05\times10^{-5}$ m, about 30 micrometers.

(b) As in (a), with 23 bits the gap is $2^{37-23} = 2^{14} = 16384$ m.

(c) Double: $u|x| \approx 1.1\times10^{-16} \times 1.5\times10^{11} \approx 1.7\times10^{-5}$ m. Single: $6.0\times10^{-8} \times 1.5\times10^{11} \approx 9\times10^{3}$ m. Each is slightly larger than half the gap from (a) and (b), $1.5\times10^{-5}$ m and 8192 m, as a bound must be.

(d) Each step adds 1000 m to a number whose neighbors are 16384 m away. Since 1000 m is less than half the gap, $x + 1000$ rounds back to $x$, and after 1000 steps nothing has moved, although the true displacement is $10^6$ m.

(e) There are two fixes. Store the position in double precision, where the gap is $3\times10^{-5}$ m. Or keep the large distance fixed and add up the small displacement in a separate variable, `d = d + 1000.0`, so that small numbers are added to each other.

</details>

**Problem 3 (Chemistry: how accurate is a pH?).** The pH of a solution is $\mathrm{pH} = -\log_{10} c$, where $c$ is the hydrogen-ion concentration in mol/L (treating activity as concentration).

(a) Use [[thm:rel-condition]] to show that the relative condition number of the pH, as a function of $c$, is $\kappa = 1/|\ln c| = 1/(|\mathrm{pH}|\ln 10)$.

(b) A concentration near $1.0\times10^{-7}$ mol/L is known to within 5%. Estimate the relative error of the pH. Use $\ln 10 \approx 2.30$.

(c) Estimate the absolute error of the pH in (b), in pH units.

(d) At $c = 0.9$ mol/L, with the same 5% uncertainty, the pH is about $0.046$ and $\kappa \approx 9.5$. Does that make the pH of a strong acid hard to determine? Explain your answer using the absolute error.

<details><summary>Solution</summary>

(a) $f(c) = -\ln c/\ln 10$, so $f'(c) = -1/(c\ln 10)$ and
$$ \kappa = \left|\frac{c\,f'(c)}{f(c)}\right| = \left|\frac{-1/\ln 10}{-\ln c/\ln 10}\right| = \frac{1}{|\ln c|}. $$
Since $\ln c = -\mathrm{pH}\cdot\ln 10$, this equals $1/(|\mathrm{pH}|\ln 10)$. The theorem needs $c > 0$ and $f(c) \ne 0$, that is $c \ne 1$.

(b) At pH 7, $\kappa = 1/(7 \times 2.30) \approx 0.062$. A 5% error in $c$ gives a relative error of about $0.062 \times 5\% \approx 0.31\%$ in the pH.

(c) The absolute error is the relative error from (b) times the pH, $0.0031 \times 7 \approx 0.02$ pH units.

(d) No. The absolute error of the pH is $|f'(c)|\,|\Delta c| = \dfrac{1}{\ln 10}\,\dfrac{|\Delta c|}{c} \approx 0.05/2.30 \approx 0.02$ at every concentration. The condition number is large only because the pH itself is close to 0, so a fixed absolute error is a large fraction of it. A relative condition number is the wrong measure for an output near zero.

</details>

**Problem 4 (Engineering: a data logger's clock).** A logger takes 10 samples per second and keeps the time by adding $0.1$ s at each sample. This code runs it for one day, $864\,000$ samples:

```python
t = 0.0
for _ in range(864_000):      # one day of samples at 10 per second
    t += 0.1
print(t, t - 86400)
```

```
86400.00000054126 5.412584869191051e-07
```

(a) Take $u \approx 1.1\times10^{-16}$, and treat each step as adding the stored double nearest to $0.1$. Use [[thm:recursive-sum]] to bound the error of `t`.

(b) Compare the printed error with your bound.

(c) By what factor does the bound grow if the logger runs for 100 days?

(d) Rewrite the loop so that the time of sample $k$ (for $k = 1, 2, \ldots$) has a relative error of at most $u$.

(e) Explain why your version in (d) achieves this.

<details><summary>Solution</summary>

(a) There are $n \approx 8.64\times10^5$ additions, and $\sum|x_i| \approx 8.64\times10^4$. The bound is about $n\,u\sum|x_i| \approx 8.64\times10^5 \times 1.1\times10^{-16} \times 8.64\times10^4 \approx 8\times10^{-6}$ s. Storing $0.1$ adds a separate error of about $5.6\times10^{-18}$ per step, only $5\times10^{-12}$ s in total.

(b) The printed error, $5.4\times10^{-7}$ s, is within the bound and about 15 times smaller, because the bound is a worst case.

(c) Both $n$ and $\sum|x_i|$ grow by 100, so the bound grows by $10^4$, to about $0.08$ s.

(d) Count samples with an integer and compute the time from the count:

```python
for k in range(1, 864_001):
    t = k / 10
```

(e) The integer `k` is exact (any integer below $2^{53}$ is a double), and $10$ is exact, so the only rounding is the one division, with relative error at most $u$ by [[eq:rounding]]. The error no longer grows with the number of samples.

</details>

**Problem 5 (Biology: comparing DNA sequences).** A study compares $n$ DNA sequences, each $L$ letters long, by counting the positions where two sequences differ:

```python
def all_distances(seqs):
    """Number of mismatched positions for every pair of equal-length sequences."""
    n = len(seqs)
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            D[i, j] = sum(a != b for a, b in zip(seqs[i], seqs[j]))
            D[j, i] = D[i, j]
    return D
```

(a) How many letter comparisons does `all_distances` make? Give the exact count.

(b) What is the order of the count in (a), in terms of $n$ and $L$?

(c) Assume $10^8$ comparisons per second. Estimate the time for $n = 1000$, $L = 500$, and for $n = 10^5$, $L = 500$.

(d) How much memory does `D` need for $n = 10^5$?

(e) Describe a way to store the same information in about 10 GB.

<details><summary>Solution</summary>

(a) The inner loop runs once for each pair $i < j$, which is $n(n-1)/2$ pairs, and each pair compares $L$ letters. The count is $L\,n(n-1)/2$.

(b) The count in (a) is $O(n^2L)$.

(c) For $n = 1000$: $500 \times 499\,500 \approx 2.5\times10^8$ comparisons, about 2.5 s. For $n = 10^5$: about $500 \times 5\times10^9 = 2.5\times10^{12}$ comparisons, about $2.5\times10^4$ s, or 7 hours. The time grows by $10^4$ when $n$ grows by 100, as $O(n^2)$ predicts.

(d) $8n^2 = 8\times10^{10}$ bytes, 80 GB.

(e) `D` is symmetric with zeros on the diagonal, so only the $n(n-1)/2 \approx 5\times10^9$ entries above the diagonal are needed. They are integers from 0 to 500, which fit in 2-byte integers (`np.int16`). That needs $5\times10^9 \times 2 = 10^{10}$ bytes, 10 GB.

</details>

**Problem 6 (Engineering: a calibration polynomial).** A temperature sensor is calibrated by $T(v) = 1 + 25v - 0.5v^2 + 0.1v^3$, with $v$ in mV and $T$ in °C. (The coefficients are hypothetical.)

(a) Evaluate $T(2)$ by Horner's method [[alg:horner]], showing each step.

(b) A student's version, below, prints `107.1`.

```python
def horner(a, x):
    """Evaluate a[0] + a[1] x + ... + a[n] x**n."""
    s = 0.0
    for ak in a:
        s = s * x + ak
    return s

print(horner([1.0, 25.0, -0.5, 0.1], 2.0))
```

Explain what it computed.

(c) Write the corrected line of the student's code.

(d) A logger applies a degree-9 calibration polynomial to $10^6$ readings. How many multiplications does computing each power from scratch take?

(e) How many multiplications does Horner's method take for the same readings?

<details><summary>Solution</summary>

(a) Start with $s = 0.1$. Then $s = 0.1 \cdot 2 - 0.5 = -0.3$, then $s = -0.3 \cdot 2 + 25 = 24.4$, then $s = 24.4 \cdot 2 + 1 = 49.8$. So $T(2) = 49.8$ °C.

(b) The loop starts from `a[0]`, so `a[0]` is multiplied by $x$ most often. It computes $a_0x^3 + a_1x^2 + a_2x + a_3 = 8 + 100 - 1 + 0.1 = 107.1$: the polynomial with its coefficients reversed.

(c) The corrected line is

```python
    for ak in reversed(a):
```

(d) With $n = 9$, computing each power from scratch takes $(n+1)(n+2)/2 = 55$ multiplications per reading, so $5.5\times10^7$.

(e) Horner: $n = 9$ per reading, so $9\times10^6$ (or $10^7$ if the loop starts from $s = 0$, as here).

</details>

**Problem 7 (Physics: the Stefan–Boltzmann constant).** The power radiated per unit area by a black body is $\sigma T^4$, and the constant $\sigma$ contains the integral
$$ \int_0^\infty \frac{x^3}{e^x - 1}\,dx = 6\sum_{k=1}^\infty \frac{1}{k^4} = \frac{\pi^4}{15}. $$
A student sums the series until a term is below $10^{-9}$:

```python
tol, k, total = 1e-9, 0, 0.0
while True:
    k += 1
    term = 1 / k**4
    total += term
    if term < tol:
        break
print(k, term, np.pi**4 / 90 - total)
```

```
178 9.961391082604142e-10 5.860805019075599e-08
```

(a) Use [[thm:series-tail]] to explain the printed error from the value of $k$ alone.

(b) Why is the error about 60 times the tolerance?

(c) Show that $n = 700$ terms guarantee a tail below $10^{-9}$.

(d) Use [[thm:series-tail]] with $n = 2$ to bracket $\sum 1/k^4$ by hand.

(e) Check that $\pi^4/90 \approx 1.0823$ lies in your interval from (d).

<details><summary>Solution</summary>

(a) With $p = 4$ the tail after $n = 178$ terms lies between $1/\big(3 \cdot 179^3\big) \approx 5.81\times10^{-8}$ and $1/\big(3 \cdot 178^3\big) \approx 5.91\times10^{-8}$, and the printed error $5.86\times10^{-8}$ is between them.

(b) The loop stops when the *last term* $1/k^4$ is small, but the error is the *tail*, about $1/(3k^3)$. Their ratio is about $k/3 \approx 60$.

(c) $700^3 = 3.43\times10^8$, so the tail is at most $1/(3 \times 3.43\times10^8) \approx 9.7\times10^{-10} < 10^{-9}$.

(d) $1 + \tfrac1{16} = 1.0625$. The tail is between $1/(3 \cdot 3^3) = 1/81 \approx 0.0123$ and $1/(3 \cdot 2^3) = 1/24 \approx 0.0417$. So the sum lies in $[1.0748, 1.1042]$.

(e) The interval from (d) contains $1.0823$.

</details>

**Problem 8 (Engineering: arithmetic on a low-precision chip).** Very small sensor chips sometimes use short floating-point formats to save memory and power. Take the toy format of [How a computer adds and multiplies](#fp-arithmetic): numbers $(1.b_1b_2b_3)_2 \times 2^e$ with 3 fraction bits, rounding to nearest with ties to even, and (for this problem) no limit on $e$. Here $u = 2^{-4}$.

(a) Compute $\operatorname{fl}(x + y)$ for $x = (1.001)_2 \times 2^1$ and $y = (1.111)_2 \times 2^{-2}$, showing the alignment, the exact sum in binary and the rounding.

(b) Check that the relative error of the result in (a) is at most $u$.

(c) Compute $\operatorname{fl}(x^2)$ for $x = (1.111)_2 \times 2^0$, showing each step as in (a).

(d) Check that the relative error of the result in (c) is at most $u$.

(e) Compute $\operatorname{fl}\big(\operatorname{fl}(1 + \tfrac1{16}) + \tfrac1{16}\big)$ and $\operatorname{fl}\big(1 + \operatorname{fl}(\tfrac1{16} + \tfrac1{16})\big)$.

(f) What do the two results in (e) show about the order of addition?

(g) Which order is better?

<details><summary>Solution</summary>

(a) $x = 2.25$ and $y = 0.46875$. Align $y$ to exponent 1 by shifting 3 places: $y = (0.001111)_2 \times 2^1$. Add: $(1.001000)_2 + (0.001111)_2 = (1.010111)_2$, so the exact sum is $(1.010111)_2 \times 2^1 = 2.71875$. Round: $1.010\,|\,111$; the cut-off bits are more than half, so round up to $(1.011)_2 \times 2^1 = 2.75$.

(b) Relative error $0.03125/2.71875 \approx 0.0115 \le u = 0.0625$.

(c) $x = 1.875$. Exponents: $0 + 0 = 0$. Significands: $1.875^2 = 3.515625 = (11.100001)_2$. Normalize: $(1.1100001)_2 \times 2^1$. Round: $1.110\,|\,0001$, less than half, so round down to $(1.110)_2 \times 2^1 = 3.5$.

(d) Relative error $0.015625/3.515625 \approx 0.0044 \le u = 0.0625$.

(e) $1 + \tfrac1{16} = (1.0001)_2$ is exactly halfway between $1 = (1.000)_2$ and $1.125 = (1.001)_2$; ties go to the even neighbor, $1$. Adding $\tfrac1{16}$ again gives $1$ for the same reason. So the first order gives $1$. In the second order, $\tfrac1{16} + \tfrac1{16} = \tfrac18 = (1.000)_2 \times 2^{-3}$ exactly, and $1 + \tfrac18 = (1.001)_2$ is representable, so the result is $1.125$, the exact answer.

(f) Floating-point addition is not associative.

(g) Adding the small numbers first keeps them from being lost one at a time against the large one, which is why sums are more accurate when the small terms are added first. Pairwise summation, which `np.sum` uses, attacks the same loss differently: it keeps the numbers being added of similar size.

</details>

## Assignment 1 {#assignment}

The assignment for this chapter is on its own page: **[Assignment 1](assignment-1.html)**.

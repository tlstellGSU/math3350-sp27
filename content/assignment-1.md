---
title: "Assignment 1: Foundations of Scientific Computing"
---

This assignment goes with Chapter 1, *Foundations of Scientific Computing*. Do it in a **new notebook of your own**, not in the chapter notebook. [Appendix B.3](I-colab.html#own-notebook) shows how to set it up and name it. Start your notebook with the cell below. It loads the libraries and the parts of [Chapter 1](01-foundations.html) that the assignment uses, so your notebook runs on its own.

```{.python .live .start}
# Start of the notebook: libraries and code from Chapter 1
import numpy as np
import matplotlib.pyplot as plt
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

For each part, add a heading, copy any starter code and check cell shown with it, and write your answer. Submit your `.ipynb` file in iCollege. You can try everything on this page first, but the page does not save or submit your work.

**Part 1. Framework.**

This part is about a scientific question of your own choice. Answer each item in a few sentences.

(a) *Explain.* State a scientific question that interests you.

(b) *Explain.* Describe a model-driven way to approach your question.

(c) *Explain.* Describe a data-driven way to approach your question.

(d) *Explain.* Describe how you would verify or validate the answer.

**Part 2. A function with a test.**

The line `raise ValueError("b must be nonzero")` stops a function with that error ([Appendix B.5](G-coding.html) shows more).

(a) *Code.* Write `relative_error(a, b)`, which returns $|a-b|/|b|$. Raise a `ValueError` if `b` is zero.

```{.python .live .exercise}
# Part 2(a): your code
def relative_error(a, b):
    """Return |a - b| / |b|. Raise ValueError if b == 0."""
    # TODO
    raise NotImplementedError
```

```{.python .live .check}
assert abs(relative_error(1.1, 1.0) - 0.1) < 1e-12
assert abs(relative_error(-3.0, -2.0) - 0.5) < 1e-12
try:
    relative_error(1.0, 0.0)
except ValueError:
    pass
else:
    raise AssertionError("expected a ValueError when b is 0")
print("All checks passed.")
```

**Part 3. Cancellation.**

The formula $x = (-b \pm \sqrt{b^2 - 4ac})/(2a)$ loses accuracy when $b^2 \gg |4ac|$.

(a) *Code.* Write `stable_roots(a, b, c)` for a quadratic with real roots and $b \ne 0$. First compute the root whose formula involves no subtraction. Then get the other root from the product of the roots, $x_1 x_2 = c/a$. Return the two roots in order of increasing absolute value.

```{.python .live .exercise}
# Part 3(a): your code
def stable_roots(a, b, c):
    """Return the real roots of a x^2 + b x + c, smaller magnitude first."""
    # TODO
    raise NotImplementedError
```

```{.python .live .check}
for coeffs, expected in [((1, -3, 2), (1, 2)), ((1, 1e8, 1), (-1e-8, -1e8)), ((1, -1e8, 1), (1e-8, 1e8))]:
    roots = stable_roots(*coeffs)
    for r, e in zip(roots, expected):
        assert abs(r - e) <= 1e-12 * abs(e), f"{coeffs}: got {roots}, expected {expected}"
print("All checks passed.")
```

**Part 4. Convergence.**

For $\sum 1/k^2$, the shortfall after $n$ terms is $\pi^2/6 - \sum_{k=1}^n 1/k^2$.

(a) *Plot.* Plot the shortfall against $n$ for $n = 10, 100, 1000, 10000$ on log–log axes.

(b) *Code.* Estimate the slope of the plot in (a).

(c) *Explain.* Say what the slope from (b) means.

```{.python .live .exercise}
# Part 4(a): your code
```

**Part 5. Time and memory.**

The start cell defines `seconds`, which measures the average time of one call of a function. A weather model stores 10 variables on a $1000 \times 1000 \times 50$ grid in double precision.

(a) *Code.* Use `seconds` to time `A @ B` for random $n \times n$ matrices with $n = 100, 200, 400$.

(b) *Code.* Estimate the exponent from your timings in (a), and report the exponent you measure.

(c) *Explain.* Compare the exponent from (b) with the theory. Expect a value between about 2 and 3, not exactly 3. At these sizes the library uses several cores and the cache, so small products are relatively slow.

(d) *Code.* Compute the memory that one snapshot of the weather model needs.

(e) *Code.* Compute the memory that hourly snapshots over 10 days need.

(f) *Explain.* Suggest two ways to reduce the memory in (e).

```{.python .live .exercise}
# Part 5(a): your code
```

**Part 6. Theory: pairwise summation.**

[[thm:recursive-sum]] bounds the error of adding $n$ numbers from left to right by about $(n-1)u\sum|x_i|$. The chapter says that adding in pairs does much better. This part shows why, for $n = 2^k$ numbers. **Pairwise summation** adds $x_1 + x_2$, $x_3 + x_4$, and so on, which leaves $2^{k-1}$ partial sums. It then adds those in pairs in the same way, and repeats until one number is left. Assume that no partial sum overflows, so that every addition satisfies $\operatorname{fl}(a + b) = (a + b)(1 + \delta)$ with $|\delta| \le u$.

Write your answers in a Markdown cell of your notebook; math works between `$` signs.

(a) *Proof.* Show that pairwise summation uses $n - 1$ additions in all, the same number as adding from left to right.

(b) *By hand.* Take $n = 8$, so $k = 3$. Draw the tree of additions: $a_1 = \operatorname{fl}(x_1 + x_2)$, $a_2 = \operatorname{fl}(x_3 + x_4)$, and so on, then $b_1 = \operatorname{fl}(a_1 + a_2)$, $b_2 = \operatorname{fl}(a_3 + a_4)$, and $\hat s = \operatorname{fl}(b_1 + b_2)$.

(c) *By hand.* Give each addition in (b) its own $\delta$, so that $\hat s = \sum_{i=1}^8 x_iP_i$, where each $P_i$ is a product of factors $1 + \delta$. Write out $P_1$ and $P_5$.

(d) *By hand.* How many factors does each $P_i$ in (c) have?

(e) *Explain.* Explain in a sentence why, for $n = 2^k$, each $P_i$ has exactly $k$ factors.

(f) *Fill in the missing step.* Use this fact, from the proof of [[thm:recursive-sum]]: a product $P$ of $m$ factors $1 + \delta$ with every $|\delta| \le u$ and $mu < 1$ satisfies $|P - 1| \le \gamma_m = mu/(1 - mu)$. The argument for the error of pairwise summation reads:

1. By (c) and (e), $\hat s - s = \sum_{i=1}^n x_i(P_i - 1)$, where each $P_i$ has $k$ factors.
2. *(missing step)*
3. Therefore, if $ku < 1$, $|\hat s - s| \le \gamma_k\sum_{i=1}^n |x_i|$.

Write step 2, using the triangle inequality and the fact above.

(g) *By hand.* For $n = 2^{20}$ positive numbers, compare the two first-order bounds on the relative error, $(n-1)u$ and $ku$, with $u = 2^{-53} \approx 1.1\times10^{-16}$.

(h) *By hand.* How many correct decimal digits does each bound in (g) guarantee?

**Part 7. AI Acknowledgement.**

State which AI tools you used, what they assisted with, and how you verified the result. If you used none, write "AI Acknowledgement: none."

---
title: "Assignment 2: Root-Finding and Nonlinear Systems"
---

This assignment goes with Chapter 2, *Root-Finding and Nonlinear Systems*. Do it in a **new notebook of your own**, not in the chapter notebook. [Appendix B.3](I-colab.html#own-notebook) shows how to set it up and name it. Start your notebook with the cell below. It loads the libraries the assignment uses, so your notebook runs on its own.

```{.python .live .start}
# Start of the notebook: libraries and code from Chapter 2
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import brentq
```

For each part, add a heading, copy any starter code and check cell shown with it, and write your answer. Submit your `.ipynb` file in iCollege.

**Part 1. Newton's method.**

This part builds the Newton solver that the later parts use.

(a) *Code.* Write `newton(f, df, x0, tol, max_iter)`. Return the root and the array of iterates. Stop when the step is smaller than `tol * max(1, |x|)`. Raise a `RuntimeError` if the derivative is zero or if the method has not converged after `max_iter` steps.

```{.python .live .exercise}
# Part 1(a): your code
def newton(f, df, x0, tol=1e-12, max_iter=50):
    """Newton's method. Returns (root, history)."""
    # TODO
    raise NotImplementedError
```

```{.python .live .check}
r2, h = newton(lambda x: x**2 - 2, lambda x: 2 * x, 1.0)
assert abs(r2 - np.sqrt(2)) < 1e-12
assert len(h) <= 8, f"took {len(h)} iterates; quadratic convergence needs fewer"
for bad in [(lambda x: x**2 + 1, lambda x: 2 * x, 0.0), (np.arctan, lambda x: 1 / (1 + x**2), 1.5)]:
    try:
        with np.errstate(all="ignore"):
            newton(*bad)
    except RuntimeError:
        pass
    else:
        raise AssertionError("expected a RuntimeError when the method fails")
print("All checks passed.")
```

**Part 2. Observed order.**

This part compares the observed orders of your `newton` at a simple root and at a double root.

(a) *Code.* Apply your `newton` to $f(x) = x - \cos x$ from $x_0 = 0$, and compute the observed orders.

(b) *Code.* Do the same for $f(x) = (x-1)^2 e^x$ from $x_0 = 2$.

(c) *Explain.* Explain the difference between the observed orders in (a) and (b).

```{.python .live .exercise}
# Part 2(a): your code
```

**Part 3. When Newton fails.**

This part runs your `newton` on $\arctan x$ from two starting points.

(a) *Run.* Run your `newton` on $\arctan x$ from $x_0 = 1.3$ and $x_0 = 1.5$.

(b) *Plot.* Plot the iterates or draw the tangent lines.

(c) *Explain.* Explain what happens.

```{.python .live .exercise}
# Part 3(a): your code
```

**Part 4. Model-driven: Kepler's equation.**

Take Kepler's equation, $E - e\sin E = M$, with eccentricity $e = 0.99$.

(a) *Code.* Solve it with your `newton` for 200 equally spaced values of $M$ in $[0, 2\pi]$ (for example `np.linspace(0, 2 * np.pi, 200)`), starting from $E_0 = M$.

(b) *Run.* Report the largest residual of the solves in (a).

(c) *Run.* Report the largest number of steps of the solves in (a).

(d) *Code.* If any value of $M$ fails, find a better starting guess.

```{.python .live .exercise}
# Part 4(a): your code
```

**Part 5. Data-driven: Newton's law of cooling.**

A cup of coffee starts at 90°C in a 22°C room and measures 61.5°C after 12 minutes.

(a) *Code.* Use root-finding to estimate the constant $k$ in Newton's law of cooling, [[eq:cooling-solution]].

(b) *Code.* Check your estimate of $k$ from (a) against the exact formula.

(c) *Code.* If the thermometer is accurate to ±1°C, what range of $k$ is consistent with the measurement?

```{.python .live .exercise}
# Part 5(a): your code
```

**Part 6. Theory: Newton's method at a multiple root.**

[[thm:newton]] assumes $f'(r) \ne 0$. This part explains what you observed in Part 2 when that assumption fails. Let
$$ f(x) = (x - r)^m\,q(x), $$
where $m \ge 2$ is an integer and $q$ is continuously differentiable near $r$ with $q(r) \ne 0$, so $r$ is a root of multiplicity $m$. Write $e_n = x_n - r$, and assume that no iterate equals $r$ exactly.

Write your answers in a Markdown cell of your notebook; math works between `$` signs.

(a) *Proof.* Show that a Newton step gives exactly
$$ e_{n+1} = e_n\,\frac{(m - 1)\,q(x_n) + e_n\,q'(x_n)}{m\,q(x_n) + e_n\,q'(x_n)} $$
whenever the denominator is not zero.

(b) *Proof.* Suppose the iterates converge to $r$, so $e_n \to 0$ and $x_n \to r$. Divide the formula in (a) by $e_n$ and let $n \to \infty$ to show that $e_{n+1}/e_n \to 1 - 1/m$. (Use that $q$ and $q'$ are continuous, so $q(x_n) \to q(r) \ne 0$.)

(c) *Explain.* Why does the limit in (b) mean the convergence is only linear?

(d) *Proof.* The **modified Newton method** is $x_{n+1} = x_n - m\,f(x_n)/f'(x_n)$. Following the algebra of (a), show that it gives
$$ e_{n+1} = e_n^2\,\frac{q'(x_n)}{m\,q(x_n) + e_n\,q'(x_n)}. $$

(e) *Proof.* Assuming again that the iterates converge to $r$, find the limit of $e_{n+1}/e_n^2$ for the modified method.

(f) *Explain.* Why does the limit in (e) mean the convergence is quadratic?

(g) *By hand.* Apply (a)–(f) to $f(x) = (x - 1)^2e^x$ from Part 2. Find the limits of $e_{n+1}/e_n$ for Newton's method and of $e_{n+1}/e_n^2$ for the modified method.

(h) *Code.* Check the limits from (g) numerically (extend your Part 2 code to the modified method).

(i) *Explain.* Why is the modified method rarely usable as it stands?

**Part 7. AI Acknowledgement.**

State which AI tools you used, what they assisted with, and how you verified the result. If you used none, write "AI Acknowledgement: none."

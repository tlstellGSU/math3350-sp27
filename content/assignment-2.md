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

**Part 1. Newton's method.** Write `newton(f, df, x0, tol, max_iter)`. Return the root and the array of iterates. Stop when the step is smaller than `tol * max(1, |x|)`. Raise a `RuntimeError` if the derivative is zero or if the method has not converged after `max_iter` steps.

```{.python .live .exercise}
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

**Part 2. Observed order.** Apply your `newton` to $f(x) = x - \cos x$ from $x_0 = 0$, and compute the observed orders. Then do the same for $f(x) = (x-1)^2 e^x$ from $x_0 = 2$. Explain the difference.

```{.python .live .exercise}
# Part 2: your code
```

**Part 3. When Newton fails.** Run your `newton` on $\arctan x$ from $x_0 = 1.3$ and $x_0 = 1.5$. Plot the iterates or draw the tangent lines, and explain what happens.

```{.python .live .exercise}
# Part 3: your code
```

**Part 4. Model-driven.** Solve Kepler's equation for $e = 0.99$ and 200 values of $M$ with your `newton`, starting from $E_0 = M$. Report the largest residual and the largest number of steps. If any value of $M$ fails, find a better starting guess.

```{.python .live .exercise}
# Part 4: your code
```

**Part 5. Data-driven.** A cup of coffee starts at 90°C in a 22°C room and measures 61.5°C after 12 minutes. Use root-finding to estimate $k$ in Newton's law of cooling, and check it against the exact formula. If the thermometer is accurate to ±1°C, what range of $k$ is consistent with the measurement?

```{.python .live .exercise}
# Part 5: your code
```

**Part 6. Theory.** [[thm:newton]] assumes $f'(r) \ne 0$. This part explains what you observed in Part 2 when that assumption fails. Let
$$ f(x) = (x - r)^m\,q(x), $$
where $m \ge 2$ is an integer and $q$ is continuously differentiable near $r$ with $q(r) \ne 0$, so $r$ is a root of multiplicity $m$. Write $e_n = x_n - r$, and assume that no iterate equals $r$ exactly.

(a) Show that a Newton step gives exactly
$$ e_{n+1} = e_n\,\frac{(m - 1)\,q(x_n) + e_n\,q'(x_n)}{m\,q(x_n) + e_n\,q'(x_n)} $$
whenever the denominator is not zero.

(b) Suppose the iterates converge to $r$, so $e_n \to 0$ and $x_n \to r$. Divide the formula in (a) by $e_n$ and let $n \to \infty$ to show that $e_{n+1}/e_n \to 1 - 1/m$. (Use that $q$ and $q'$ are continuous, so $q(x_n) \to q(r) \ne 0$.) Why does this mean the convergence is only linear?

(c) The **modified Newton method** is $x_{n+1} = x_n - m\,f(x_n)/f'(x_n)$. Following the algebra of (a), show that it gives
$$ e_{n+1} = e_n^2\,\frac{q'(x_n)}{m\,q(x_n) + e_n\,q'(x_n)}. $$
Assuming again that the iterates converge to $r$, find the limit of $e_{n+1}/e_n^2$. Why does this mean the convergence is quadratic?

(d) Apply (a)–(c) to $f(x) = (x - 1)^2e^x$ from Part 2. Find the limits of $e_{n+1}/e_n$ for Newton's method and of $e_{n+1}/e_n^2$ for the modified method, and check them numerically (extend your Part 2 code to the modified method). Why is the modified method rarely usable as it stands?

Write your answer in a Markdown cell of your notebook; math works between `$` signs.

**Part 7. AI Acknowledgement.** State which AI tools you used, what they assisted with, and how you verified the result. If you used none, write "AI Acknowledgement: none."

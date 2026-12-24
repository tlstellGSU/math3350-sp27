---
title: "Root-Finding and Nonlinear Systems"
---

::: {.callout .objectives title="Learning objectives"}
- Turn a scientific question into an equation $f(x) = 0$.
- Use bisection, fixed-point iteration, Newton's method and the secant method, and say when each can fail.
- Measure how fast an iteration converges.
- Solve a system of nonlinear equations with Newton's method.
:::

::: {.callout .prereq title="What you need"}
- The intermediate value theorem ([Appendix A.1](A-calculus.html#limits)).
- The mean value theorem ([Appendix A.1](A-calculus.html#derivative)).
- Taylor's theorem with the Lagrange remainder ([Appendix A.1](A-calculus.html#taylor)).
- The Jacobian matrix and the linear approximation $\mathbf F(\mathbf x + \mathbf s) \approx \mathbf F(\mathbf x) + J(\mathbf x)\,\mathbf s$ ([Appendix A.2](B-multivariable.html#jacobian)).
- Solving a $2 \times 2$ linear system, and when a matrix is invertible ([Appendix A.3](C-linear-algebra.html#determinants)).
- Big-O and little-o notation ([Appendix A.1](A-calculus.html#big-o)), and matrix norms ([Appendix A.3](C-linear-algebra.html#norms)), used in the convergence theorems.
- Rounding error and cancellation ([Chapter 1](01-foundations.html#floating-point)).

If any of these is unfamiliar, read that section first. [Appendix C.1](M-readiness.html) has a short self-check.
:::

::: {.callout .frame title="The question: how far has a satellite moved along its orbit?"}
| | |
|:--|:---------------|
| **Model-driven** | Kepler's equation gives the position implicitly: solve $E - e\sin E = M$ for $E$ |
| **Data-driven** | Find the drag coefficient that makes a model pass through a measurement |
| **Verification** | Residuals, a bracket that traps the root, and the observed order of convergence |
:::

::: {.callout .plan title="One week"}
1. Bisection, fixed points, and how to stop
2. Newton, secant, and systems of equations
:::

## Equations you cannot solve by hand

The simple equation $x = \cos x$ has exactly one solution, and no formula for it. The same is true of most equations in science. We write the problem as $f(x) = 0$, here $f(x) = x - \cos x$, and call a solution a **root**.

Every method in this chapter is **iterative**: it produces $x_0, x_1, x_2, \ldots$ that should approach the root $r$. We ask four things of each one. Does it converge? How fast? When should it stop? How can it fail?

To answer "how fast", let $e_n = x_n - r$ be the error after $n$ steps. The sequence converges with **order** $p$ and **rate** $C$ if

$$ \lim_{n\to\infty} \frac{|e_{n+1}|}{|e_n|^p} = C, \qquad 0 < C < \infty. $$ {#eq:order}

- $p = 1$ with $C < 1$ is **linear** convergence. Each step multiplies the error by about $C$, so each step adds the same number of correct digits.
- $p = 2$ is **quadratic** convergence. Each step roughly doubles the number of correct digits.
- $1 < p < 2$ lies in between. Every order $p > 1$, quadratic included, gives $|e_{n+1}|/|e_n| \approx C|e_n|^{p-1} \to 0$, that is, $e_{n+1} = o(e_n)$ in little-o notation ([Appendix A.1](A-calculus.html#big-o)). Convergence like this is called **superlinear**.

```{.python .live .setup}
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import brentq

def f(x):
    return x - np.cos(x)
```

```{.python .live}
x = np.linspace(-1, 2, 200)
plt.figure()
plt.plot(x, f(x), label="x - cos x")
plt.axhline(0, color="gray", lw=0.8)
plt.xlabel("x"); plt.ylabel("f(x)"); plt.legend(); plt.tight_layout(); plt.show()
```

**Always plot first.** A plot shows how many roots there are and roughly where.

## Bisection {#bisection}

If $f$ is continuous and $f(a)$ and $f(b)$ have opposite signs, the intermediate value theorem guarantees a root between $a$ and $b$. Look at the midpoint, keep the half where the sign changes, and repeat.

![Bisection on $f(x) = x - \cos x$, the example in the table below. Step through it with the controls. The shaded interval always contains the root, and each step keeps the half where $f$ changes sign. The bars underneath record every interval, so you can watch the width halve.](anim:bisection)

::: {.algorithm #alg:bisection title="Bisection"}
Input: a continuous function $f$, an interval $[a, b]$ with $f(a)\,f(b) < 0$, and a tolerance $\delta > 0$
Output: a number $m$ within $\delta$ of a root of $f$
repeat
  $m \gets a + (b - a)/2$ // safer than $(a+b)/2$
  if $f(m) = 0$ or $(b - a)/2 < \delta$ then return $m$
  if $f(a)\,f(m) < 0$ then
    $b \gets m$ // the root is in the left half
  else
    $a \gets m$ // the root is in the right half
:::

**By hand.** For $f(x) = x - \cos x$ on $[0, 1]$, $f(0) = -1$ and $f(1) = 0.4597$:

| Step | $a$ | $b$ | $m$ | $f(m)$ | Keep |
|:--|:--|:--|:--|:--|:--|
| 1 | 0 | 1 | 0.5 | $-0.3776$ | right half |
| 2 | 0.5 | 1 | 0.75 | $+0.0183$ | left half |
| 3 | 0.5 | 0.75 | 0.625 | $-0.1860$ | right half |
| 4 | 0.625 | 0.75 | 0.6875 | $-0.0853$ | right half |

After four steps the root is trapped in $[0.6875, 0.75]$.

```{.python .live .setup}
def bisection(f, a, b, tol=1e-12):
    """Root of f in [a, b], where f(a) and f(b) have opposite signs. Returns (root, history)."""
    fa, fb = f(a), f(b)
    if fa * fb > 0:
        raise ValueError("f(a) and f(b) must have opposite signs")
    history = []
    while True:
        m = a + (b - a) / 2
        history.append(m)
        fm = f(m)
        if fm == 0 or (b - a) / 2 < tol:
            return m, np.array(history)
        if fa * fm < 0:
            b = m
        else:
            a, fa = m, fm
```

```{.python .live}
root, history = bisection(f, 0, 1)
print("root:", root, " residual f(root):", f(root), " steps:", len(history))
```

### Why it always works, and how long it takes

Call the intervals $[a_n, b_n]$, with $[a_0, b_0] = [a, b]$. Each is half as long as the one before, so $b_n - a_n = (b-a)/2^n$. The root $r$ is inside $[a_n, b_n]$ and $m_n$ is its midpoint, so

$$ |m_n - r| \le \frac{b_n - a_n}{2} = \frac{b - a}{2^{\,n+1}}. $$ {#eq:bisection-bound}

To make this smaller than $\delta$, solve for $n$:

$$ n > \log_2\frac{b-a}{\delta} - 1. $$ {#eq:bisection-steps}

For $b - a = 1$ and $\delta = 10^{-12}$, that is $n > 38.9$. Counting from $n = 0$, the code needs 40 midpoints, which is what it reported. The count does **not** depend on $f$. That guarantee is bisection's strength. Its weakness is speed: each step gains one binary digit, so it takes more than three steps per decimal digit.

The argument above assumed one root $r$ that stays inside every interval. If $[a, b]$ contains several roots, could the intervals trap different roots at different steps? No:

::: {.theorem #thm:bisection title="Convergence of bisection"}
Let $f$ be continuous on $[a, b]$ with $f(a)\,f(b) < 0$. Let $[a_n, b_n]$ and $m_n$, $n = 0, 1, 2, \ldots$, be the intervals and midpoints that [[alg:bisection]] produces when its tolerance test is ignored, with $[a_0, b_0] = [a, b]$. If some $f(m_n) = 0$, then $m_n$ is a root. Otherwise $a_n$ and $b_n$ have a common limit $r$, which is a root of $f$, and for every $n$
$$ |m_n - r| \le \frac{b - a}{2^{n+1}}. $$
:::

<details class="proof"><summary>Proof</summary>

Suppose no $f(m_n)$ is zero. Each step keeps a half on which $f$ changes sign, so $f(a_n)\,f(b_n) < 0$ for every $n$. The left ends $a_n$ never decrease and are bounded above by $b$; the right ends $b_n$ never increase and are bounded below by $a$. So both sequences converge, and since $b_n - a_n = (b - a)/2^n \to 0$, they have the same limit $r$, with $a_n \le r \le b_n$ for every $n$.

By continuity, $f(a_n)\,f(b_n) \to f(r)^2$. A limit of negative numbers is at most $0$, so $f(r)^2 \le 0$, and $f(r) = 0$.

Finally, $r$ lies in $[a_n, b_n]$ and $m_n$ is its midpoint, so $|m_n - r| \le (b_n - a_n)/2 = (b - a)/2^{n+1}$, which is [[eq:bisection-bound]].

</details>

So the step count [[eq:bisection-steps]] holds for every continuous $f$ with a sign change, with no other assumption.

## Fixed-point iteration

Rewrite the equation as $x = g(x)$, and repeat

$$ x_{n+1} = g(x_n). $$ {#eq:fixed-point}

A number with $r = g(r)$ is a **fixed point** of $g$.

::: {.algorithm #alg:fixed-point title="Fixed-point iteration"}
Input: a function $g$, a starting guess $x_0$, a tolerance $\delta$, and a limit $n_{\max}$
Output: an approximate solution of $x = g(x)$
for $n = 0, 1, \ldots, n_{\max} - 1$ do
  $x_{n+1} \gets g(x_n)$
  if $|x_{n+1} - x_n| < \delta$ then return $x_{n+1}$
fail: no convergence after $n_{\max}$ steps
:::

For $x = \cos x$, this is pressing the cosine key on a calculator over and over. The animation shows the iteration as a **cobweb** diagram: a path that alternates between the curve $y = \cos x$ and the line $y = x$. The example box below draws the same picture from any start you choose.

![Fixed-point iteration for $x = \cos x$ from $x_0 = -1$. Step through it. Going vertically to the curve applies $g$; going horizontally to the line $y = x$ makes the result the next input.](anim:cobweb-cos)

```{.python .live}
x0 = -1.0   #@ slider -1.5 1.5 0.1
x, path = x0, [x0]
for _ in range(25):
    x = np.cos(x)
    path.append(x)

g = np.linspace(-1.6, 1.6, 200)
plt.figure(figsize=(5, 5))
plt.plot(g, np.cos(g), label="y = cos x"); plt.plot(g, g, label="y = x")
for a, b in zip(path[:-1], path[1:]):
    plt.plot([a, a, b], [a, b, b], color="gray", lw=0.8)
plt.xlabel("$x_n$"); plt.ylabel("$x_{n+1}$"); plt.legend(); plt.tight_layout(); plt.show()
print("after 25 steps:", x, " error:", abs(x - bisection(f, 0, 1)[0]))
```

### When does it converge?

Since $x_{n+1} = g(x_n)$ and $r = g(r)$, the mean value theorem gives a point $\xi_n$ between $x_n$ and $r$ with

$$ e_{n+1} = g(x_n) - g(r) = g'(\xi_n)\, e_n. $$ {#eq:fp-error}

Suppose that $|g'(x)| \le L < 1$ on an interval $[r - \rho, r + \rho]$, and that $x_0$ lies in it. Then $|e_{n+1}| \le L|e_n|$, so $|e_n| \le L^n|e_0| \to 0$. As $x_n \to r$, the factor approaches $g'(r)$. The iteration converges near $r$ if $|g'(r)| < 1$, and is pushed away if $|g'(r)| > 1$.

The same argument, made global, is one of the most useful theorems in numerical analysis:

::: {.theorem #thm:contraction title="Contraction mapping"}
Let $g$ be continuous on $[a, b]$ and differentiable on $(a, b)$, with $g(x) \in [a, b]$ for every $x \in [a, b]$ and $|g'(x)| \le L < 1$ on $(a, b)$. Then $g$ has exactly one fixed point $r$ in $[a, b]$. For every $x_0 \in [a, b]$, the iteration $x_{n+1} = g(x_n)$ converges to $r$, and
$$ |x_n - r| \le L^n\,|x_0 - r| \le \frac{L^n}{1 - L}\,|x_1 - x_0|. $$
:::

<details class="proof"><summary>Proof</summary>

*Existence.* Let $h(x) = g(x) - x$. Since $g(a) \ge a$ and $g(b) \le b$, $h(a) \ge 0 \ge h(b)$, and the intermediate value theorem gives an $r$ with $h(r) = 0$.

*Uniqueness.* If $r$ and $s$ are fixed points, the mean value theorem gives $|r - s| = |g(r) - g(s)| = |g'(\xi)|\,|r - s| \le L|r - s|$. Since $L < 1$, $r = s$.

*Convergence.* Every $x_n$ stays in $[a, b]$ because $g$ maps the interval into itself. By [[eq:fp-error]], $|x_{n+1} - r| \le L|x_n - r|$, so $|x_n - r| \le L^n|x_0 - r| \to 0$.

*The computable bound.* $|x_0 - r| \le |x_0 - x_1| + |x_1 - r| \le |x_1 - x_0| + L|x_0 - r|$, so $|x_0 - r| \le |x_1 - x_0|/(1 - L)$.

</details>

The last bound uses only quantities you can compute, $x_0$, $x_1$ and $L$, so it tells you in advance how many steps are enough.

![The same iteration with four different slopes at the fixed point. The path alternates between the curve and the line $y = x$. It settles when the slope is between $-1$ and $1$. A negative slope makes it spiral.](fig:cobweb)

For $g = \cos$, $g'(r) = -\sin(0.739) \approx -0.67$, so each step multiplies the error by about $-0.67$: it shrinks to about two-thirds of its size and changes sign, which draws the spiral.

There are many ways to write $x = g(x)$, and they behave very differently. For $x^2 = 2$, try $g(x) = 2/x$, then $g(x) = \tfrac12(x + 2/x)$:

```{.python .live}
for name, g in [("2/x", lambda x: 2 / x), ("(x + 2/x)/2", lambda x: (x + 2 / x) / 2)]:
    x, xs = 1.0, []
    for _ in range(5):
        x = g(x); xs.append(x)
    print(f"{name:12s}", "  ".join(f"{v:.12f}" for v in xs))
```

The second one, known since Babylonian times, roughly **doubles** the number of correct digits each step. It is a special case of Newton's method.

::: {.callout .quiz title="Check yourself"}
1. How many bisection midpoints guarantee an error below $10^{-6}$ on $[0, 1]$?
2. For $x^2 = 2$ and $g(x) = 2/x$, compute $g'(\sqrt2)$. What do the iterates from $x_0 = 1$ do, and why does [[thm:contraction]] not apply?
3. Why does [[thm:contraction]] require $g$ to map $[a, b]$ into itself, and not only $|g'| \le L < 1$?

<details><summary>Answers</summary>

1. By [[eq:bisection-steps]], $n > \log_2 10^6 - 1 \approx 18.9$, so $n = 19$. Counting from $n = 0$, that is 20 midpoints.
2. $g'(x) = -2/x^2$, so $g'(\sqrt2) = -1$. The iterates are $2, 1, 2, 1, \ldots$: they cycle forever. Since $|g'(\sqrt2)| = 1$, no interval that contains $\sqrt2$ has $|g'| \le L < 1$ on it.
3. The bound $|e_{n+1}| \le L|e_n|$ holds only while the iterates stay where $|g'| \le L$. If $g$ can send a point outside $[a, b]$, the next step may land where the slope is steeper and the argument breaks.

</details>
:::

## Newton's method {#newton}

Near $x_n$, replace $f$ by its tangent line,

$$ f(x) \approx f(x_n) + f'(x_n)(x - x_n), $$

and solve for where the line is zero:

$$ x_{n+1} = x_n - \frac{f(x_n)}{f'(x_n)}. $$ {#eq:newton}

![Newton's method on $f(x) = x^2 - 2$ from $x_0 = 1$, the example in the table below. Step through it. Each tangent line points to the next guess. The lower panel tracks the error on a log scale, where quadratic convergence shows as a curve that bends ever more steeply downward.](anim:newton)

::: {.algorithm #alg:newton title="Newton's method"}
Input: $f$, its derivative $f'$, a starting guess $x_0$, a tolerance $\delta$, and a limit $n_{\max}$
Output: an approximate root of $f$
for $n = 0, 1, \ldots, n_{\max} - 1$ do
  if $f'(x_n) = 0$ then fail: the tangent line is horizontal
  $s \gets -f(x_n)/f'(x_n)$
  $x_{n+1} \gets x_n + s$
  if $|s| < \delta\,\max(1, |x_{n+1}|)$ then return $x_{n+1}$
fail: no convergence after $n_{\max}$ steps
:::

**By hand.** For $f(x) = x^2 - 2$, the step simplifies to $x_{n+1} = \tfrac12(x_n + 2/x_n)$, the Babylonian rule. From $x_0 = 1$:

| $n$ | $x_n$ | $\lvert e_n\rvert$ | $\lvert e_{n}\rvert / e_{n-1}^2$ |
|:--|:--|:--|:--|
| 0 | 1 | $4.1\times10^{-1}$ | |
| 1 | 1.5 | $8.6\times10^{-2}$ | 0.500 |
| 2 | 1.4166667 | $2.5\times10^{-3}$ | 0.333 |
| 3 | 1.4142157 | $2.1\times10^{-6}$ | 0.353 |
| 4 | 1.4142136 | $1.6\times10^{-12}$ | 0.354 |

The last column settles at $f''(r)/(2f'(r)) = 1/(2\sqrt2) \approx 0.354$. The next result explains why.

### Why convergence is quadratic

Expand $f$ around $x_n$ and evaluate at the root, where $f(r) = 0$:

$$ 0 = f(r) = f(x_n) + f'(x_n)(r - x_n) + \tfrac12 f''(\xi_n)(r - x_n)^2. $$

Divide by $f'(x_n)$. The first two terms are $f(x_n)/f'(x_n) + r - x_n = r - x_{n+1} = -e_{n+1}$, so

$$ e_{n+1} = \frac{f''(\xi_n)}{2f'(x_n)}\, e_n^2 \;\approx\; \frac{f''(r)}{2f'(r)}\, e_n^2. $$ {#eq:newton-error}

This needs $f'(r) \ne 0$, a **simple** root, and a guess that is close enough.

::: {.theorem #thm:newton title="Local quadratic convergence of Newton's method"}
Let $f$ be twice continuously differentiable near a root $r$, with $f'(r) \ne 0$. Then there is a $\delta > 0$ such that for every $x_0$ with $|x_0 - r| \le \delta$, the Newton iterates stay in $[r - \delta, r + \delta]$, converge to $r$, and satisfy
$$ |e_{n+1}| \le M\,|e_n|^2, \qquad M = \frac{\max_{|x - r| \le \delta}|f''(x)|}{2\min_{|x - r| \le \delta}|f'(x)|}. $$
Moreover, if no iterate lands exactly on $r$ (so that every $e_n \ne 0$), then $e_{n+1}/e_n^2 \to f''(r)/(2f'(r))$, and the order is exactly 2 when $f''(r) \ne 0$.
:::

<details class="proof"><summary>Proof</summary>

Since $f'$ is continuous and $f'(r) \ne 0$, there is a $\delta_0 > 0$ with $f' \ne 0$ on $[r - \delta_0, r + \delta_0]$. For $\delta \le \delta_0$ the constant $M(\delta)$ above is finite, and it can only decrease as $\delta$ shrinks. Choose $\delta \le \delta_0$ with $M(\delta_0)\,\delta \le \tfrac12$.

If $|e_n| \le \delta$, then [[eq:newton-error]] gives $|e_{n+1}| \le M|e_n|^2 \le M\delta\,|e_n| \le \tfrac12|e_n|$. So $x_{n+1}$ is again within $\delta$ of $r$, and by induction $|e_n| \le 2^{-n}\delta \to 0$.

Finally, $\xi_n$ lies between $x_n$ and $r$, so $\xi_n \to r$ and $x_n \to r$. By continuity of $f''$ and $f'$, $e_{n+1}/e_n^2 = f''(\xi_n)/(2f'(x_n)) \to f''(r)/(2f'(r))$.

</details>

The theorem is *local*: it promises nothing about how close "close enough" is. The failures below all start outside that neighborhood.

When Newton's method works, it is fast: an error of $10^{-3}$ becomes about $10^{-6}$, then $10^{-12}$. The price is that you need $f'$ and a starting guess that is close enough. Newton's method can fail when:

- the starting guess is poor, so that it jumps away or cycles;
- $f'(x_n)$ is zero or nearly zero;
- $r$ is a **multiple root**, where $f'(r) = 0$. It then converges only linearly.

![Three ways to fail. Left: on $\arctan x$, a start that is too far away jumps farther each time. Middle: near a flat point, the tangent sends the next guess far away. Right: on $x^3 - 2x + 2$ from $x_0 = 0$, the guesses cycle between 0 and 1 forever.](fig:newton-fails)

**Multiple roots.** If $f(x) = (x - r)^m q(x)$ with $q(r) \ne 0$, then near $r$, $f/f' \approx (x - r)/m$. Newton's step removes only $1/m$ of the error, so $e_{n+1} \approx (1 - \tfrac1m)e_n$. For a double root the error halves each time, no faster than bisection.

**Damping.** A common protection is to shorten the step when it does not help: try $x_n + \lambda s$ with $\lambda = 1, \tfrac12, \tfrac14, \ldots$ until $|f|$ decreases. Near the root the full step is accepted, and quadratic convergence returns.

You will write Newton's method in the assignment, and see it fail.

## The secant method

If $f'$ is not available, replace the tangent line by the line through the last two points:

$$ x_{n+1} = x_n - f(x_n)\,\frac{x_n - x_{n-1}}{f(x_n) - f(x_{n-1})}. $$ {#eq:secant}

![The secant method on $f(x) = x - \cos x$ from $x_0 = 0$ and $x_1 = 1$. Step through it. The line through the two latest points crosses zero at the next one. Four steps reach an error of about $2\times10^{-8}$.](anim:secant)

::: {.algorithm #alg:secant title="Secant method"}
Input: $f$, two starting points $x_0, x_1$, a tolerance $\delta$, and a limit $n_{\max}$
Output: an approximate root of $f$
$f_0 \gets f(x_0)$, $f_1 \gets f(x_1)$
for $n = 1, \ldots, n_{\max}$ do
  if $f_1 = f_0$ then fail: the secant line is horizontal
  $x_2 \gets x_1 - f_1\,(x_1 - x_0)/(f_1 - f_0)$
  if $|x_2 - x_1| < \delta\,\max(1, |x_2|)$ then return $x_2$
  $(x_0, f_0) \gets (x_1, f_1)$
  $(x_1, f_1) \gets (x_2, f(x_2))$ // the only new evaluation
fail: no convergence after $n_{\max}$ steps
:::

```{.python .live .setup}
def secant(f, x0, x1, tol=1e-12, max_iter=50):
    """Secant method. Returns (root, history). Raises RuntimeError if it does not converge."""
    history = [x0, x1]
    f0, f1 = f(x0), f(x1)
    for _ in range(max_iter):
        if f1 == f0:
            raise RuntimeError("flat secant line")
        x2 = x1 - f1 * (x1 - x0) / (f1 - f0)
        history.append(x2)
        if abs(x2 - x1) < tol * max(1, abs(x2)):
            return x2, np.array(history)
        x0, f0, x1, f1 = x1, f1, x2, f(x2)
    raise RuntimeError("secant method did not converge")
```

**Where the order comes from.** Taylor expansions give

$$ e_{n+1} \approx \frac{f''(r)}{2f'(r)}\; e_n\, e_{n-1}. $$ {#eq:secant-error}

Try $|e_{n+1}| = C|e_n|^p$, which also means $|e_{n-1}| = (|e_n|/C)^{1/p}$. Matching the powers of $|e_n|$ in [[eq:secant-error]] requires $p = 1 + 1/p$, or $p^2 - p - 1 = 0$, so

$$ p = \frac{1 + \sqrt5}{2} \approx 1.618, $$

the golden ratio. That is slower than Newton per step. But a Newton step needs two evaluations, $f$ and $f'$, and a secant step needs one. Two secant steps cost the same as one Newton step and raise the error to the power $p^2 \approx 2.618$.

The argument above guessed the form $|e_{n+1}| = C|e_n|^p$. The theorem below proves it, with the constant.

::: {.theorem #thm:secant-order title="Convergence of the secant method"}
Let $f$ be twice continuously differentiable near a root $r$, with $f'(r) \ne 0$. Then there is a $\delta > 0$ with the following property. For any two different starting points $x_0, x_1$ in $[r - \delta, r + \delta]$, the secant iterates [[eq:secant]] are defined, stay in $[r - \delta, r + \delta]$, and converge to $r$, unless some $x_n$ equals $r$ exactly, where the method has found the root. Their errors satisfy
$$ e_{n+1} = \frac{f''(\zeta_n)}{2f'(\eta_n)}\; e_n\, e_{n-1} $$
for some $\zeta_n$ and $\eta_n$ in $[r - \delta, r + \delta]$. If also $f''(r) \ne 0$ and no iterate equals $r$, the order is $p = (1 + \sqrt5)/2$:
$$ \lim_{n\to\infty} \frac{|e_{n+1}|}{|e_n|^p} = \left|\frac{f''(r)}{2f'(r)}\right|^{p - 1}. $$
:::

<details class="proof"><summary>Proof</summary>

*The error formula.* Let $\ell(x) = f(x_n) + D_n(x - x_n)$ be the secant line, with slope $D_n = \big(f(x_n) - f(x_{n-1})\big)/(x_n - x_{n-1})$. The mean value theorem gives $D_n = f'(\eta_n)$ for some $\eta_n$ between $x_{n-1}$ and $x_n$. The next iterate is the zero of $\ell$, so $x_{n+1} = x_n - f(x_n)/D_n$, and subtracting $r$ gives
$$ e_{n+1} = \frac{D_n e_n - f(x_n)}{D_n} = \frac{-\ell(r)}{D_n} = \frac{f(r) - \ell(r)}{D_n}. $$
To evaluate $f(r) - \ell(r)$, choose $K$ so that $\varphi(x) = f(x) - \ell(x) - K(x - x_{n-1})(x - x_n)$ vanishes at $x = r$. Then $\varphi$ has three different zeros, $x_{n-1}$, $x_n$ and $r$. By Rolle's theorem $\varphi'$ has two zeros between them, and $\varphi''$ has a zero $\zeta_n$ between those. Since $\ell'' = 0$, $\varphi''(\zeta_n) = f''(\zeta_n) - 2K = 0$. So $f(r) - \ell(r) = \tfrac12 f''(\zeta_n)(r - x_{n-1})(r - x_n) = \tfrac12 f''(\zeta_n)\,e_{n-1}e_n$, which gives the formula.

*Convergence.* As in the proof of [[thm:newton]], choose $\delta$ so that $f' \ne 0$ on $[r - \delta, r + \delta]$ and $M\delta \le \tfrac12$, where $M = \max|f''|/(2\min|f'|)$ over that interval. Since $f'$ does not vanish, $f$ is strictly monotone there, so two different points in the interval have different values of $f$, and $D_n \ne 0$. If $x_{n-1}$ and $x_n$ are in the interval, the formula gives $|e_{n+1}| \le M|e_n|\,|e_{n-1}| \le M\delta\,|e_n| \le \tfrac12|e_n|$. So $x_{n+1}$ is in the interval too, and $x_{n+1} \ne x_n$ unless $f(x_n) = 0$. By induction, $|e_n| \le 2^{1-n}\delta \to 0$.

*The order.* Now let $f''(r) \ne 0$, put $K = |f''(r)/(2f'(r))| > 0$, and let $K_n = |f''(\zeta_n)/(2f'(\eta_n))|$. Since $\zeta_n$ and $\eta_n$ lie in the smallest interval that contains $x_{n-1}$, $x_n$ and $r$, they tend to $r$, and $K_n \to K$. No $e_n$ is zero, so we may take logarithms: let $z_n = \ln\big(|e_{n+1}|/|e_n|^p\big)$. The error formula gives $\ln|e_{n+1}| = \ln K_n + \ln|e_n| + \ln|e_{n-1}|$, and the definition of $z_{n-1}$ gives $\ln|e_{n-1}| = (\ln|e_n| - z_{n-1})/p$. Substituting,
$$ z_n = \ln K_n + \Big(1 - p + \frac1p\Big)\ln|e_n| - \frac{z_{n-1}}{p}. $$
Because $p^2 = p + 1$, $1/p = p - 1$, and the middle term is zero. So $z_n = \ln K_n - z_{n-1}/p$. Let $z^* = (p - 1)\ln K$, which satisfies $z^* = \ln K - z^*/p$. Then $w_n = |z_n - z^*|$ satisfies $w_n \le |\ln K_n - \ln K| + w_{n-1}/p$. The first term tends to $0$; call a bound for it $B$. Then $w_n \le B + w_{n-1}/p$ keeps $w_n$ bounded, and taking the limit superior gives $\lambda \le \lambda/p$ for $\lambda = \limsup w_n$. Since $1/p < 1$, $\lambda = 0$. Hence $z_n \to z^*$, and $|e_{n+1}|/|e_n|^p \to e^{z^*} = K^{p-1}$.

</details>

### The best of both: Brent's method {#brent}

Bisection is safe and slow. The secant method is fast and can escape. Brent's method combines them, and it is what `brentq` runs:

::: {.algorithm #alg:brent title="Safeguarded root-finding (the idea behind Brent's method)"}
Input: a continuous $f$, $[a, b]$ with $f(a)\,f(b) < 0$, and a tolerance $\delta$
Output: a root of $f$
while $|b - a| > \delta$ do
  propose $x$ from a secant step, or from a curve through three points
  if $x$ is outside the bracket or the bracket is shrinking too slowly then
    $x \gets (a + b)/2$ // fall back to bisection
  replace $a$ or $b$ by $x$, keeping the sign change
return the endpoint with the smaller $|f|$
:::

::: {.callout .quiz title="Check yourself"}
1. Write Newton's method for $f(x) = x^2 - a$ with $a > 0$. What does $e_{n+1}/e_n^2$ approach?
2. Newton's method is applied to $f(x) = (x - 2)^3$. How fast does it converge, and which hypothesis of [[thm:newton]] fails?
3. Each evaluation of $f$ takes a minute, and so does each evaluation of $f'$. Which needs less time to reach full accuracy from a good start, Newton or secant?

<details><summary>Answers</summary>

1. $x_{n+1} = \tfrac12(x_n + a/x_n)$. By [[thm:newton]] the ratio tends to $f''(r)/(2f'(r)) = 2/(2 \cdot 2\sqrt a) = 1/(2\sqrt a)$.
2. Linearly: with $m = 3$, each step multiplies the error by $1 - \tfrac13 = \tfrac23$. The hypothesis $f'(r) \ne 0$ fails.
3. Usually the secant method. Per minute of evaluations, Newton raises the error to the power $2^{1/2} \approx 1.41$ and secant to the power $p \approx 1.62$.

</details>
:::

## Verify: how fast does it really converge? {#order}

If $|e_{n+1}| \approx C|e_n|^p$, then two successive steps give two equations. Dividing them removes $C$, and the **observed order** is

$$ p \approx \frac{\log|e_{n+1}/e_n|}{\log|e_n/e_{n-1}|}. $$ {#eq:observed-order}

A plot of error against step shows the difference at once:

```{.python .live}
r = brentq(f, 0, 1, xtol=1e-15, rtol=1e-15)        # reference value

_, hb = bisection(f, 0, 1)
_, hs = secant(f, 0.0, 1.0)
plt.figure()
for h, name in [(hb, "bisection"), (hs, "secant")]:
    plt.semilogy(np.maximum(np.abs(h - r), 1e-17), "o-", ms=4, label=name)
plt.xlabel("step"); plt.ylabel("error"); plt.legend(); plt.tight_layout(); plt.show()

e = np.abs(hs - r); e = e[e > 1e-14]
print("secant observed orders:", np.round(np.log(e[2:] / e[1:-1]) / np.log(e[1:-1] / e[:-2]), 2))
```

### When to stop

There are two natural tests, and neither is safe alone:

- **Small step**, $|x_{n+1} - x_n| < \delta$. A slow method can take small steps while still far away, as the series in [Chapter 1](01-foundations.html) did.
- **Small residual**, $|f(x_n)| < \delta$. Near a simple root, $|f(x)| \approx |f'(r)|\,|x - r|$. If $f$ is nearly flat there, or the root is a multiple root (where this relation fails), a tiny residual can hide a large error.

Both facts come from $f(x) \approx f'(r)(x - r)$. It also says how accurate a root *can* be. If $f$ is computed with an error of size $\eta$, the root is uncertain by about

$$ |x - r| \approx \frac{\eta}{|f'(r)|}. $$ {#eq:root-conditioning}

A root where the curve crosses zero at a shallow angle is **ill-conditioned**. No method can find it accurately.

::: {.theorem #thm:root-conditioning title="Conditioning of a simple root"}
Let $f$ be continuously differentiable on $I = [r - \delta, r + \delta]$, with $f(r) = 0$ and $|f'(x)| \ge m > 0$ for all $x$ in $I$. Suppose that the function actually computed is $\tilde f = f + E$, with $|E(x)| \le \eta$ on $I$.

1. Every root $\tilde r$ of $\tilde f$ in $I$ satisfies $|\tilde r - r| \le \eta/m$.
2. If $E$ is continuous and $\eta < m\delta$, then $\tilde f$ has at least one root in $I$.
:::

<details class="proof"><summary>Proof</summary>

1. Since $\tilde f(\tilde r) = 0$, $|f(\tilde r)| = |E(\tilde r)| \le \eta$. By the mean value theorem, $f(\tilde r) = f(\tilde r) - f(r) = f'(\xi)(\tilde r - r)$ for some $\xi$ in $I$, so $m|\tilde r - r| \le \eta$.

2. $f'$ is continuous and never zero on $I$, so by the intermediate value theorem it has one sign there. Replacing $f$ and $E$ by $-f$ and $-E$ if necessary, $f' \ge m$ on $I$. The mean value theorem gives $f(r + \delta) \ge m\delta$ and $f(r - \delta) \le -m\delta$. So $\tilde f(r + \delta) \ge m\delta - \eta > 0$ and $\tilde f(r - \delta) \le -m\delta + \eta < 0$, and the intermediate value theorem gives a root of $\tilde f$ in $I$.

</details>

Since $f'$ is continuous, $m$ approaches $|f'(r)|$ as $\delta$ shrinks. For small $\eta$ the bound $\eta/m$ is then the first-order estimate [[eq:root-conditioning]], and the quantity $1/|f'(r)|$ is the (absolute) **condition number** of the root. The same argument with $E = 0$ explains the residual test: any $x$ in $I$ with $|f(x)| \le \tau$ is within $\tau/m$ of $r$. When $f'(r) = 0$, as for a multiple root, no $m > 0$ exists, and a small residual proves nothing.

![A steep crossing pins down the root. At a shallow crossing, the same uncertainty in $f$ (the band) allows a wide range of roots.](fig:root-conditioning)

```{.python .live}
p = lambda x: (x - 1)**5          # a root of multiplicity 5 at x = 1
x = 1.01
print(f"error {abs(x - 1):.0e}, residual {abs(p(x)):.0e}")
```

Use both tests, set a maximum number of steps, and report failure clearly. A bracket is better still, because it proves where the root is.

::: {.callout .tip title="What to use in practice"}
`scipy.optimize.brentq` keeps a bracket like bisection and is usually as fast as the secant method. If you can bracket the root, use it. `scipy.optimize.root` handles systems.
:::

::: {.callout .quiz title="Check yourself"}
1. Three successive errors are $10^{-2}$, $10^{-4}$ and $10^{-8}$. What order does [[eq:observed-order]] give?
2. For $p(x) = (x - 1)^5$, the point $x = 1.01$ has residual $10^{-10}$ and error $10^{-2}$. Which hypothesis of [[thm:root-conditioning]] fails?
3. A function $f$ is computed with errors up to $10^{-12}$, and $|f'| \ge 10^{-4}$ near a root. How accurately can any method locate the root?

<details><summary>Answers</summary>

1. $\log(10^{-8}/10^{-4}) / \log(10^{-4}/10^{-2}) = (-4)/(-2) = 2$.
2. $p'(1) = 0$, so there is no interval around the root on which $|p'| \ge m > 0$.
3. To within about $10^{-12}/10^{-4} = 10^{-8}$, by [[thm:root-conditioning]].

</details>
:::

## Model-driven: where is the satellite? {#kepler}

A satellite moves faster when it is closer to the planet, so its angle is not proportional to time. Let $M$ be the **mean anomaly**, which increases steadily from 0 to $2\pi$ over one orbit, and let $e$ be the eccentricity, $0 \le e < 1$. (In this section $e$ is the eccentricity, not an error $e_n$.) The **eccentric anomaly** $E$, which gives the position, satisfies Kepler's equation

$$ E - e \sin E = M. $$

![Left: the eccentric anomaly $E$ is measured on a circle around the ellipse. Right: $M = E - e\sin E$ increases steadily, so each $M$ has exactly one $E$, but there is no formula for it.](fig:kepler)

Once $E$ is known, the position with the planet at the origin is $x = a(\cos E - e)$ and $y = a\sqrt{1 - e^2}\,\sin E$, where $a$ is the long half-axis.

There is no formula for $E$. Since $\tfrac{d}{dE}(E - e\sin E) = 1 - e\cos E > 0$, there is exactly one solution, and it lies between $M - e$ and $M + e$. That is a bracket.

```{.python .live}
ecc = 0.6   #@ slider 0 0.9 0.1
M = np.linspace(0, 2 * np.pi, 25)[:-1]              # equal time steps
E = np.array([brentq(lambda E: E - ecc * np.sin(E) - m, m - 1, m + 1) for m in M])
x, y = np.cos(E) - ecc, np.sqrt(1 - ecc**2) * np.sin(E)   # planet at the origin

plt.figure(figsize=(6, 5))
plt.plot(x, y, "o", label="satellite, equal time steps")
plt.plot(0, 0, "k*", ms=12, label="planet")
plt.axis("equal"); plt.xlabel("x / a"); plt.ylabel("y / a")
plt.legend(loc="upper right"); plt.tight_layout(); plt.show()
print("largest residual:", np.max(np.abs(E - ecc * np.sin(E) - M)))
```

The points crowd together far from the planet, where the satellite is slow.

## Data-driven: find the parameter that matches a measurement {#match}

Root-finding also runs a model backwards. A skydiver falls with air resistance proportional to speed, and the speed after $t$ seconds is

$$ v(t) = \frac{mg}{c}\left(1 - e^{-ct/m}\right). $$

Suppose that we measure $v = 41.0$ m/s at $t = 8$ s (a hypothetical measurement) for a diver with $m = 70$ kg. What is the drag coefficient $c$? It cannot be isolated, but it is the root of *model minus measurement*:

```{.python .live}
m, grav, t_obs, v_obs = 70.0, 9.81, 8.0, 41.0
mismatch = lambda c: m * grav / c * (1 - np.exp(-c * t_obs / m)) - v_obs

c = brentq(mismatch, 1, 100)
print(f"drag coefficient: {c:.3f} kg/s,  terminal speed: {m * grav / c:.1f} m/s")

# How much does the answer depend on the measurement?
for v_obs in [40.0, 41.0, 42.0]:
    print(f"  v = {v_obs}: c = {brentq(mismatch, 1, 100):.2f}")
```

An error of 1 m/s in the measurement, about 2.4%, changes $c$ by about 4.3%, so this problem nearly doubles the relative error. One measurement always gives an answer, and it says nothing about how good the model is. [Chapter 3](03-fitting.html) uses many measurements at once.

## Model-driven: which cable sags more? {#catenary}

Two cables carry the same extra metre of length. Cable A spans $d = 100$ m and is $L = 101$ m long. Cable B spans 50 m and is 51 m long. Which hangs lower at its middle? The numbers are hypothetical.

A uniform cable hanging under its own weight takes the shape of a **catenary**, $y = a\cosh(x/a)$, with the lowest point at $x = 0$. The constant $a$, in meters, is the horizontal tension divided by the weight per meter. The length of the cable fixes $a$:

$$ L = 2a\sinh\!\Big(\frac{d}{2a}\Big), \qquad \text{sag} = a\Big(\cosh\frac{d}{2a} - 1\Big). $$ {#eq:catenary}

The sag is easy once $a$ is known, but there is no formula for $a$. Write $u = d/(2a)$. Then the length condition becomes

$$ \frac{\sinh u}{u} = \frac Ld, $$

and the sag is $\tfrac d2(\cosh u - 1)/u$. The left side equals 1 in the limit $u \to 0$, and it increases without bound, so for every $L > d$ there is exactly one root. It is bracketed by a tiny $u$ and $u = 20$.

**Verify first.** For a shallow cable, $\sinh u/u \approx 1 + u^2/6$ and $(\cosh u - 1)/u \approx u/2$. Eliminating $u$ gives an approximate formula, $\text{sag} \approx \sqrt{3d(L - d)/8}$. Our root should agree with it when the extra length $L - d$ is small.

```{.python .live}
def sag(d, L):
    """Sag of a catenary of length L between supports d apart at the same height."""
    u = brentq(lambda u: np.sinh(u) / u - L / d, 1e-9, 20)
    return d / 2 * (np.cosh(u) - 1) / u

print("  span   length     sag   shallow formula")
for d, L in [(100, 100.1), (100, 101), (50, 51), (100, 102)]:
    print(f"{d:6.0f} {L:8.1f} {sag(d, L):7.3f} {np.sqrt(3 * d * (L - d) / 8):9.3f}")

extra = np.linspace(0.01, 10, 200)
plt.figure()
plt.plot(extra, [sag(100, 100 + e) for e in extra], label="catenary, by root-finding")
plt.plot(extra, np.sqrt(3 * 100 * extra / 8), "--", label="shallow formula")
plt.xlabel("extra length L - d (m), for a 100 m span"); plt.ylabel("sag (m)")
plt.legend(); plt.tight_layout(); plt.show()
```

Cable A sags 6.15 m and cable B 4.36 m. The same extra metre lowers the long span more, though by a smaller fraction of its length (6.1% against 8.7%). The formula agrees with the roots to within 1% here, and it gets better as the extra length shrinks. So the root-finder passes a check, and the formula has been checked in return.

Two features of the answer are hard to guess:

- **A little extra length gives a lot of sag.** A cable only 10 cm longer than its 100 m span still sags 1.94 m. Near $L = d$ the sag grows like the square root of the extra length, and a square root is steep near zero.
- **Only the ratio matters.** A 102 m cable on a 100 m span and a 51 m cable on a 50 m span have the same $L/d$, hence the same root $u = 0.3454$. Their sags, 8.72 m and 4.36 m, are in the ratio of the spans. When a problem depends on one ratio, solve it once.

## Systems of equations {#systems}

For several equations, $\mathbf F(\mathbf x) = \mathbf 0$, each equation has its own linear approximation. Together they are

$$ \mathbf F(\mathbf x_n + \mathbf s) \approx \mathbf F(\mathbf x_n) + J(\mathbf x_n)\,\mathbf s, \qquad J_{ij} = \frac{\partial F_i}{\partial x_j}, $$

where $J$ is the **Jacobian** matrix. Setting the right side to zero gives a linear system for the step:

$$ J(\mathbf x_n)\,\mathbf s = -\mathbf F(\mathbf x_n), \qquad \mathbf x_{n+1} = \mathbf x_n + \mathbf s. $$ {#eq:newton-system}

::: {.algorithm #alg:newton-system title="Newton's method for systems"}
Input: $\mathbf F$, its Jacobian $J$, a starting guess $\mathbf x$, a tolerance $\delta$, and a limit $n_{\max}$
Output: an approximate solution of $\mathbf F(\mathbf x) = \mathbf 0$
for $n = 1, \ldots, n_{\max}$ do
  solve $J(\mathbf x)\,\mathbf s = -\mathbf F(\mathbf x)$ // a linear system, Chapter 5
  $\mathbf x \gets \mathbf x + \mathbf s$
  if $\|\mathbf s\| < \delta\,\max(1, \|\mathbf x\|)$ then return $\mathbf x$
fail: no convergence after $n_{\max}$ steps
:::

Where do the circle $x^2 + y^2 = 4$ and the curve $y = e^{x} - 1$ cross?

Here

$$ \mathbf F = \begin{pmatrix} x^2 + y^2 - 4\\ y - e^x + 1\end{pmatrix}, \qquad J = \begin{pmatrix} 2x & 2y\\ -e^x & 1\end{pmatrix}. $$

![Newton's method for two equations. From $(1, 1)$ it reaches one crossing, and from $(-1, -1)$ it reaches the other.](fig:newton-2d)

```{.python .live}
def F(v):
    x, y = v
    return np.array([x**2 + y**2 - 4, y - np.exp(x) + 1])

def J(v):
    x, y = v
    return np.array([[2 * x, 2 * y], [-np.exp(x), 1.0]])

v = np.array([1.0, 1.0])
for n in range(7):
    print(n, v, " |F| =", f"{np.linalg.norm(F(v)):.1e}")
    v = v + np.linalg.solve(J(v), -F(v))
```

Start from $(-1, -1)$ instead and you reach the other crossing. Newton's method finds *a* root, not *the* root, and in several dimensions there is no bracket to protect you.

The printed $|\mathbf F|$ squares at each step once it is small, as in one dimension. The theorem below explains why. It uses any vector norm, and the matrix norm that goes with it ([Appendix A.3](C-linear-algebra.html#norms)).

::: {.theorem #thm:newton-system title="Local quadratic convergence of Newton's method for systems"}
Let $\mathbf F: \mathbb R^m \to \mathbb R^m$ have continuous first and second partial derivatives near a point $\mathbf r$ with $\mathbf F(\mathbf r) = \mathbf 0$, and let the Jacobian $J(\mathbf r)$ be nonsingular. Then there are $\delta > 0$ and $M > 0$ such that for every $\mathbf x_0$ with $\|\mathbf x_0 - \mathbf r\| \le \delta$, the Newton iterates [[eq:newton-system]] are defined, stay within $\delta$ of $\mathbf r$, converge to $\mathbf r$, and satisfy
$$ \|\mathbf x_{n+1} - \mathbf r\| \le M\,\|\mathbf x_n - \mathbf r\|^2. $$
:::

<details class="proof"><summary>Proof sketch</summary>

Two facts are used without proof. (i) Since $J$ is continuous and $J(\mathbf r)$ is nonsingular, $J(\mathbf x)$ is nonsingular near $\mathbf r$, with $\|J(\mathbf x)^{-1}\| \le \beta$ for some constant $\beta$. (ii) Since the second partial derivatives are continuous, $J$ is Lipschitz near $\mathbf r$: $\|J(\mathbf x) - J(\mathbf y)\| \le \gamma\|\mathbf x - \mathbf y\|$.

The mean value theorem does not hold for vector-valued functions, so use the fundamental theorem of calculus along the segment from $\mathbf x = \mathbf x_n$ to $\mathbf r$:
$$ \mathbf F(\mathbf r) - \mathbf F(\mathbf x) - J(\mathbf x)(\mathbf r - \mathbf x) = \int_0^1 \big[J\big(\mathbf x + t(\mathbf r - \mathbf x)\big) - J(\mathbf x)\big](\mathbf r - \mathbf x)\,dt. $$
By (ii) the integrand has norm at most $\gamma t\,\|\mathbf r - \mathbf x\|^2$, so the right side has norm at most $\tfrac{\gamma}{2}\|\mathbf x - \mathbf r\|^2$. Since $\mathbf F(\mathbf r) = \mathbf 0$ and $\mathbf x_{n+1} = \mathbf x - J(\mathbf x)^{-1}\mathbf F(\mathbf x)$,
$$ \mathbf x_{n+1} - \mathbf r = J(\mathbf x)^{-1}\big[\mathbf F(\mathbf r) - \mathbf F(\mathbf x) - J(\mathbf x)(\mathbf r - \mathbf x)\big], $$
and by (i), $\|\mathbf x_{n+1} - \mathbf r\| \le \tfrac{\beta\gamma}{2}\|\mathbf x_n - \mathbf r\|^2$. With $M = \beta\gamma/2$ and $M\delta \le \tfrac12$, the induction in the proof of [[thm:newton]] finishes the argument. A complete proof is in Dennis and Schnabel, *Numerical Methods for Unconstrained Optimization and Nonlinear Equations*, Chapter 5.

</details>

If $J(\mathbf r)$ is singular, the theorem says nothing, and convergence is usually slower, as at a multiple root in one dimension.

With $m$ unknowns, each step solves an $m \times m$ linear system, at a cost of about $\tfrac23m^3$ operations. If $J$ is hard to derive, estimate column $j$ by a difference quotient, $\big(\mathbf F(\mathbf x + h\mathbf e_j) - \mathbf F(\mathbf x)\big)/h$, at the cost of $m$ extra evaluations of $\mathbf F$. [Chapter 4](04-calculus.html#vcurve) explains how to choose $h$.

::: {.callout .quiz title="Check yourself"}
1. Compute the Jacobian of the circle-and-exponential system at the start $(1, 1)$, and show that it is nonsingular.
2. In one dimension, a bracket protects the iteration. Why is a bracket much harder to use in two dimensions?
3. A system has $m = 1000$ unknowns, and you estimate the Jacobian by differences. What does one Newton step cost, roughly?

<details><summary>Answers</summary>

1. $J(1, 1) = \begin{pmatrix} 2 & 2\\ -e & 1\end{pmatrix}$, with determinant $2 + 2e \approx 7.4 \ne 0$.
2. A bracket rests on the intermediate value theorem: one function changes sign on an interval. In two dimensions each equation has a whole curve of zeros, and the signs of $\mathbf F$ at a few points do not show that the two curves cross inside a region. (Extensions of the intermediate value theorem exist, but they need sign conditions along entire edges of a box.)
3. About $m = 1000$ extra evaluations of $\mathbf F$ for the Jacobian, plus a linear solve of about $\tfrac23 m^3 \approx 7\times10^8$ operations.

</details>
:::

::: {.callout .next title="Where this leads"}
Every convergence theorem in this chapter is local: it assumes a start that is close enough, without saying how close. The Newton–Kantorovich theorem closes that gap: from bounds on $\mathbf F$ and $J$ at $\mathbf x_0$, together with a Lipschitz bound on $J$ nearby, it proves that a root exists close to $\mathbf x_0$ and that Newton's method converges to it. Quasi-Newton methods such as Broyden's method update an approximate Jacobian at each step instead of recomputing it, as the secant method does in one dimension, and line searches make Newton's method much more robust to poor starts. Newton's method returns inside implicit ODE solvers in [Chapter 8](08-odes.html), and for nonlinear boundary value problems. J. E. Dennis Jr. and R. B. Schnabel, *Numerical Methods for Unconstrained Optimization and Nonlinear Equations* (SIAM, 1996), treats these topics in depth.
:::

## Summary

| Method | Needs | Convergence | Can it fail? |
|:---|:---|:---|:---|
| Bisection | a sign change | one binary digit per step | no, for continuous $f$ |
| Fixed point | $x = g(x)$ | linear, factor $\lvert g'(r)\rvert$ | yes, if $\lvert g'(r)\rvert > 1$, and possibly if $= 1$ |
| Newton | $f'$ and a good guess | quadratic at a simple root | yes |
| Secant | two starting points | order about 1.618 | yes |
| `brentq` | a sign change | fast in practice | no, for continuous $f$ |

**References and further reading** (optional; full details in [Appendix C.5](L-references.html)): [Brown](L-references.html#brown), Ch. 11; [Stanescu and Lee](L-references.html#stanescu), Ch. 4 and 5.2; [Mitsotakis](L-references.html#mitsotakis), Ch. 5; [Kutz](L-references.html#kutz), 1.3 and 2.6.

## Practice problems {#practice}

These problems are similar in scope to exam questions: about 10–15 minutes each, by hand with a calculator, without a computer. A solution is hidden under each one.

**Problem 1 (Astronomy: Kepler's equation).** An orbit has eccentricity $e = 0.2$. (In this problem $e$ is the eccentricity, as in the section on [Kepler's equation](#kepler).) We want the eccentric anomaly $E$ at mean anomaly $M = \pi/2$, the root of $f(E) = E - e\sin E - M$.

(a) Show that $f$ has exactly one root for any $M$ and any $0 \le e < 1$. *Hint:* $f'(E) \ge 1 - e > 0$, so $f$ is increasing. For existence, use the intermediate value theorem on $[M - e, M + e]$, as in the Kepler section.

(b) Write Newton's iteration for $f$.

(c) Show that the first step of the iteration in (b) from $E_0 = M$ is $E_1 = M + \dfrac{e\sin M}{1 - e\cos M}$.

(d) Compute $E_1$ for $M = \pi/2$, using $\pi/2 \approx 1.5708$.

(e) This code prints $n$, $E_n$ and the size of the step $|E_n - E_{n-1}|$.

```python
e, M = 0.2, np.pi / 2
E = M
for n in range(1, 5):
    step = -(E - e * np.sin(E) - M) / (1 - e * np.cos(E))
    E = E + step
    print(f"{n}  {E:.15f}  {abs(step):.2e}")
```

```
1  1.770796326794897  2.00e-01
2  1.766961995182251  3.83e-03
3  1.766960607982920  1.39e-06
4  1.766960607982739  1.82e-13
```

What order of convergence do the steps show?

(f) The step $|E_{n+1} - E_n|$ is close to the error $|E_n - r|$. Use the output in (e) to estimate the limit of $|E_{n+1} - r|/|E_n - r|^2$.

(g) At the root, $\sin r \approx 0.981$ and $\cos r \approx -0.195$. Compare your estimate from (f) with the value [[thm:newton]] predicts.

<details><summary>Solution</summary>

(a) $f'(E) = 1 - e\cos E \ge 1 - e > 0$, so $f$ is strictly increasing and has at most one root. Since $|e\sin E| \le e$, $f(M - e) \le 0 \le f(M + e)$, and the intermediate value theorem gives a root in $[M - e, M + e]$.

(b) Newton's iteration is $E_{n+1} = E_n - \dfrac{E_n - e\sin E_n - M}{1 - e\cos E_n}$.

(c) At $E_0 = M$ the numerator is $-e\sin M$, which gives the formula.

(d) $\sin(\pi/2) = 1$ and $\cos(\pi/2) = 0$, so $E_1 = \pi/2 + 0.2 \approx 1.7708$, as printed.

(e) Quadratic: the step sizes go $3.8\times10^{-3}$, $1.4\times10^{-6}$, $1.8\times10^{-13}$, so the exponent roughly doubles each time.

(f) The ratios are $1.39\times10^{-6}/(3.83\times10^{-3})^2 \approx 0.095$ and $1.82\times10^{-13}/(1.39\times10^{-6})^2 \approx 0.094$.

(g) [[thm:newton]] predicts $\dfrac{f''(r)}{2f'(r)} = \dfrac{e\sin r}{2(1 - e\cos r)} \approx \dfrac{0.2 \times 0.981}{2(1 + 0.2 \times 0.195)} \approx \dfrac{0.196}{2.08} \approx 0.094$. They agree.

</details>

**Problem 2 (Chemistry: the van der Waals equation).** The molar volume $v$ (L/mol) of a gas at pressure $P$ and temperature $T$ satisfies the van der Waals equation, $f(v) = \left(P + \dfrac{a}{v^2}\right)(v - b) - RT = 0$, where $a, b > 0$ depend on the gas and only $v > b$ is physical. For CO₂, $a = 3.640$ L²·bar/mol² and $b = 0.04267$ L/mol, and $R = 0.083145$ L·bar/(mol·K).

(a) Show that every root with $v > b$ lies in the interval $(b,\; b + RT/P)$. *Hint:* for $v \ge b + RT/P$, dropping the $a/v^2$ term can only make $f$ smaller, so compare $f(v)$ with $P(v - b) - RT$.

(b) Show that $f$ changes sign on the interval in (a).

(c) For $T = 320$ K and $P = 20$ bar, Newton's method started from the ideal-gas volume $v_0 = RT/P$ prints the iterates below.

```
n = 0   v = 1.330320000000
n = 1   v = 1.231011277694
n = 2   v = 1.230175358815
n = 3   v = 1.230175289988
```

Take $v_3$ as the root. Compute the errors $e_0, e_1, e_2$.

(d) Compute the ratios $|e_{n+1}|/|e_n|$ and $|e_{n+1}|/|e_n|^2$ from the errors in (c).

(e) Compute the observed order [[eq:observed-order]].

(f) What order and rate do the results of (d) and (e) show?

(g) A student's bisection for $T = 320$ K and $P = 20$ bar prints `0.04267 -26.6064`.

```python
a, b, R = 3.640, 0.04267, 0.083145   # CO2: L^2 bar/mol^2, L/mol, L bar/(mol K)
T, P = 320.0, 20.0
f = lambda v: (P + a / v**2) * (v - b) - R * T

lo, hi = b, b + R * T / P
for _ in range(60):
    mid = (lo + hi) / 2
    if f(lo) * f(mid) < 0:
        lo = mid
    else:
        hi = mid
print(mid, f(mid))
```

Explain what went wrong.

(h) Correct the code in (g).

<details><summary>Solution</summary>

(a) For $v \ge b + RT/P$, $f(v) \ge P(v - b) + \dfrac{a}{v^2}(v - b) - RT \ge \dfrac{a}{v^2}(v - b) > 0$, so there is no root there.

(b) $f(b) = -RT < 0$, and by (a), $f(b + RT/P) > 0$. The function is continuous for $v > 0$, so a root lies in $(b, b + RT/P)$.

(c) The errors are $e_0 \approx 1.0014\times10^{-1}$, $e_1 \approx 8.360\times10^{-4}$ and $e_2 \approx 6.883\times10^{-8}$. (The error of $v_3$ itself is about $5\times10^{-16}$, so using it as the root is safe.)

(d) The ratios $|e_{n+1}|/|e_n|$ are $8.3\times10^{-3}$ and $8.2\times10^{-5}$: they shrink toward 0, so the convergence is faster than linear. The ratios $|e_{n+1}|/|e_n|^2$ are $0.083$ and $0.098$, roughly constant.

(e) [[eq:observed-order]] gives $p \approx \ln(8.23\times10^{-5})/\ln(8.35\times10^{-3}) \approx 1.97$.

(f) The order is 2 with rate $C \approx 0.1$, as expected for Newton's method at a simple root: the theory gives $C = |f''(r)/(2f'(r))| \approx 0.0986$. The number of correct digits roughly doubles, from 1 to 3 to 7.

(g) The two branches are swapped. When `f(lo)` and `f(mid)` have opposite signs, the root is in the *left* half, so `hi` should move. Here the root is to the right of the first midpoint, so `f(lo) * f(mid) > 0` and the code sets `hi = mid`, throwing away the half with the root. The interval then shrinks onto $v = b$, where $f(b) = -RT = -26.6064$. The printed residual shows the failure at once.

(h) The correction is

```python
    if f(lo) * f(mid) < 0:
        hi = mid
    else:
        lo = mid
```

after which the code prints $v \approx 1.2302$ L/mol, a little below the ideal-gas value $RT/P \approx 1.330$ L/mol.

</details>

**Problem 3 (Geology: a lead–lead age).** In an old mineral, uranium-238 decays to lead-206 and uranium-235 decays to lead-207. After $t$ years the ratio of the two kinds of radiogenic lead is
$$ R(t) = \frac{1}{137.88}\,\frac{e^{\lambda_5 t} - 1}{e^{\lambda_8 t} - 1}, $$
with decay constants $\lambda_8 = 1.55125\times10^{-10}$ per year for uranium-238 and $\lambda_5 = 9.8485\times10^{-10}$ per year for uranium-235. The number $137.88$ is the conventional present-day ratio of uranium-238 to uranium-235. There is no formula for $t$ in terms of $R$. This code tabulates $R$ and a difference estimate of its slope:

```python
lam238, lam235, U = 1.55125e-10, 9.8485e-10, 137.88     # 1/yr, 1/yr, 238U/235U today

def ratio(t):
    """Radiogenic 207Pb/206Pb ratio after t years."""
    return (np.exp(lam235 * t) - 1) / (U * (np.exp(lam238 * t) - 1))

for t in [1e9, 2e9, 3e9, 4e9]:
    slope = (ratio(t + 1e6) - ratio(t - 1e6)) / 2e6
    print(f"t = {t:.0e} yr   ratio = {ratio(t):.5f}   slope = {slope:.3e} per yr")
print(ratio(0.0))
```

```
t = 1e+09 yr   ratio = 0.07250   slope = 3.570e-11 per yr
t = 2e+09 yr   ratio = 0.12299   slope = 6.923e-11 per yr
t = 3e+09 yr   ratio = 0.22266   slope = 1.385e-10 per yr
t = 4e+09 yr   ratio = 0.42501   slope = 2.843e-10 per yr
nan
```

(NumPy also prints `RuntimeWarning: invalid value encountered in scalar divide`.)

(a) Show that $R(t) \to \lambda_5/(137.88\,\lambda_8) \approx 0.046$ as $t \to 0$.

(b) Why does the last line print `nan`?

(c) What goes wrong if you call `brentq` to find an age on the bracket $[0, 4.6\times10^9]$?

(d) A mineral has a measured ratio of $0.2227$ (a hypothetical sample). Use the table to bracket its age.

(e) How many bisection midpoints locate the age within $10^6$ years, starting from the bracket in (d)?

(f) The ratio is uncertain by $\pm 0.0010$. Use [[thm:root-conditioning]] to estimate the resulting uncertainty in the age.

<details><summary>Solution</summary>

(a) For small $t$, $e^{\lambda t} - 1 = \lambda t + O(t^2)$, so $R(t) = \dfrac{1}{137.88}\cdot\dfrac{\lambda_5 t + O(t^2)}{\lambda_8 t + O(t^2)} \to \dfrac{\lambda_5}{137.88\,\lambda_8} = \dfrac{6.349}{137.88} \approx 0.046$.

(b) At $t = 0$ the code computes $0/0$, which is `nan`.

(c) `brentq` checks the end values first and stops with an error, because `nan` has no sign. Start the bracket at a small positive age instead, such as $10^6$ years, where $R \approx 0.046$ is below any ratio of interest.

(d) $R(3\times10^9) = 0.22266 < 0.2227 < 0.42501 = R(4\times10^9)$, so the age is in $[3\times10^9, 4\times10^9]$ years, just above $3\times10^9$.

(e) With width $10^9$ and $\delta = 10^6$, [[eq:bisection-steps]] gives $n > \log_2 1000 - 1 \approx 8.97$, so $n = 9$: 10 midpoints.

(f) The root of $R(t) - 0.2227$ moves when the data change by $\eta = 0.0010$. By [[thm:root-conditioning]], to first order the age moves by $\eta/|R'(t)| \approx 0.0010/(1.385\times10^{-10}) \approx 7\times10^6$ years. So the age is about 3.00 billion years, $\pm 7$ million years. (Solving for the ratios $0.2217$ and $0.2237$ gives ages $7.2$ million years below and above.)

</details>

**Problem 4 (Climate science: an ice–albedo feedback).** In a simple energy-balance model, a planet absorbs sunlight $\tfrac14S\,(1 - \alpha)$ per square meter and radiates $\epsilon\sigma T^4$. Here $S = 1361$ W/m² is the solar constant, $\sigma = 5.67\times10^{-8}$ W/(m²·K⁴), and the effective emissivity $\epsilon = 0.61$ (not machine epsilon) stands in for the greenhouse effect. The **albedo** $\alpha$, the fraction of sunlight reflected, depends on temperature: ice reflects more than ocean. Take the hypothetical but typical shape $\alpha(T) = 0.5 - 0.2\tanh\big((T - 265)/10\big)$, which runs from $0.7$ (ice-covered) to $0.3$ (ice-free). An equilibrium temperature solves $T = g(T)$ with
$$ g(T) = \left(\frac{S\,(1 - \alpha(T))}{4\epsilon\sigma}\right)^{1/4}. $$

(a) Show that $g'(T) = \dfrac{g(T)}{4}\cdot\dfrac{-\alpha'(T)}{1 - \alpha(T)}$ with $-\alpha'(T) = 0.02\,\operatorname{sech}^2\big((T - 265)/10\big)$.

(b) Show that $g$ is increasing.

(c) Show that $0 < g'(T) \le 0.4$ for $T \ge 280$ K. (Use $g(T) < 288.1$ K, $\operatorname{sech}^2(1.5) \approx 0.181$ and $\alpha(280) \approx 0.319$.)

(d) You are given $g(280) \approx 286.1$ and $g(320) \approx 288.1$. Show that [[thm:contraction]] applies on $[280, 320]$.

(e) Find a number of iterations that guarantees an error below $10^{-6}$ K from any start in $[280, 320]$. ($0.4^{20} \approx 1.1\times10^{-8}$.)

(f) The code below prints the first iterates from $T_0 = 300$ K, and where four different starts end up.

```python
S, eps, sigma = 1361.0, 0.61, 5.670e-8
albedo = lambda T: 0.5 - 0.2 * np.tanh((T - 265) / 10)
g = lambda T: (S * (1 - albedo(T)) / (4 * eps * sigma))**0.25
T = 300.0
for k in range(1, 7):
    T_new = g(T)
    print(f"{k}  {T_new:.10f}  {abs(T_new - T):.2e}")
    T = T_new
for T0 in [300.0, 220.0, 266.0, 264.0]:
    T = T0
    for _ in range(8):
        T = g(T)
    print(f"start {T0:5.1f} K -> {T:.2f} K")
```

```
1  288.0310328679  1.20e+01
2  287.6606327381  3.70e-01
3  287.6295308343  3.11e-02
4  287.6268146527  2.72e-03
5  287.6265766543  2.38e-04
6  287.6265557943  2.09e-05
start 300.0 K -> 287.63 K
start 220.0 K -> 233.21 K
start 266.0 K -> 287.63 K
start 264.0 K -> 233.21 K
```

How fast do the steps shrink?

(g) Why do the iterates approach the root from one side only?

(h) The model also has a third equilibrium, near $265.1$ K, where $g' \approx 2.64$. Why does the iteration never find this equilibrium?

(i) What does your answer to (h) say about that climate?

<details><summary>Solution</summary>

(a) $g = c\,(1 - \alpha)^{1/4}$ with $c$ constant, so $g' = \tfrac14c\,(1 - \alpha)^{-3/4}(-\alpha') = \dfrac{g}{4}\cdot\dfrac{-\alpha'}{1 - \alpha}$. Differentiating $\alpha$ gives $-\alpha' = \tfrac{0.2}{10}\operatorname{sech}^2\big((T - 265)/10\big)$.

(b) By (a), $-\alpha' > 0$, so $g' > 0$.

(c) For $T \ge 280$: $\operatorname{sech}^2$ is decreasing in $T$ there, so $-\alpha' \le 0.02 \times 0.181 = 0.0036$; $\alpha$ is decreasing, so $1 - \alpha \ge 1 - 0.319 = 0.681$; and $g < 288.1$. Hence $g' \le \dfrac{288.1}{4}\cdot\dfrac{0.0036}{0.681} \approx 0.38 \le 0.4$.

(d) $g$ is increasing, so it maps $[280, 320]$ onto $[g(280), g(320)] \approx [286.1, 288.1]$, inside $[280, 320]$. With $L = 0.4$ the theorem gives one fixed point there.

(e) The theorem with $L = 0.4$ also gives $|T_n - r| \le 0.4^n|T_0 - r| \le 40 \times 0.4^n$. This is below $10^{-6}$ when $0.4^n < 2.5\times10^{-8}$; since $0.4^{20} \approx 1.1\times10^{-8}$, $n = 20$ iterations are enough.

(f) The steps shrink by a factor of about $0.084$, then $0.087$, then $0.0875$ per iteration: linear convergence, much faster than the bound $0.4$, because the factor near the root is $g'(r) \approx 0.088$ at $r = 287.63$ K.

(g) Since $g' > 0$, the error $e_{n+1} \approx g'(r)\,e_n$ keeps its sign, so the iterates come down from above without crossing. (When $g'(r) < 0$ the error changes sign at each step instead, and the iterates alternate around the root.)

(h) At the middle equilibrium $|g'| \approx 2.64 > 1$, so a small error grows by a factor of about $2.6$ per step, and the iteration moves away from it. From $266$ K it goes to the warm climate, and from $264$ K to the ice-covered one, $233.2$ K. Finding the middle equilibrium needs a method that does not depend on $|g'| < 1$, such as bisection on $g(T) - T$ over $[260, 270]$.

(i) Physically, the middle climate is unstable: a small warming melts ice, which lowers the albedo and warms the planet further.

</details>

**Problem 5 (Neuroscience: a resting potential).** In the Goldman–Hodgkin–Katz (GHK) model, the current of an ion with charge $+1$ through a membrane at potential $V$ is
$$ I = P\,F\,u\,\frac{c_{\text{in}} - c_{\text{out}}\,e^{-u}}{1 - e^{-u}}, \qquad u = \frac{FV}{RT}, $$
where $P$ is the membrane's permeability to the ion, $c_{\text{in}}$ and $c_{\text{out}}$ are its concentrations inside and outside, $F$ is Faraday's constant, $R$ is the gas constant and $T$ is the temperature. The resting potential is the $V$ at which the potassium and sodium currents add to zero.

(a) The two currents share the factor $F\,u/(1 - e^{-u})$, which you may assume is never zero. Show that the total current $I_{\mathrm K} + I_{\mathrm{Na}}$ is zero exactly when
$$ V = \frac{RT}{F}\ln\frac{P_{\mathrm K}[\mathrm K]_{\text{out}} + P_{\mathrm{Na}}[\mathrm{Na}]_{\text{out}}}{P_{\mathrm K}[\mathrm K]_{\text{in}} + P_{\mathrm{Na}}[\mathrm{Na}]_{\text{in}}}, $$
the GHK voltage equation.

(b) Take representative values $[\mathrm K]_{\text{out}} = 5$, $[\mathrm K]_{\text{in}} = 140$, $[\mathrm{Na}]_{\text{out}} = 145$ and $[\mathrm{Na}]_{\text{in}} = 10$ mM, with $P_{\mathrm{Na}}/P_{\mathrm K} = 0.05$. At 37 °C, $RT/F \approx 26.7$ mV. Compute $V$ by hand. You may use $\ln(12.25/140.5) \approx -2.44$.

(c) A student checks (b) by finding the root of the total current with `brentq`. The code stops with `ValueError: f(a) and f(b) must have different signs`.

```python
from scipy.optimize import brentq
R, F, T = 8.314, 96485.0, 37.0                    # J/(mol K), C/mol, temperature
K_o, K_i, Na_o, Na_i = 5.0, 140.0, 145.0, 10.0    # concentrations, mM
P_K, P_Na = 1.0, 0.05                             # relative permeabilities

def ghk_current(V, P, c_in, c_out):
    """GHK current of a +1 ion (arbitrary units); V in mV."""
    u = V / 1000 * F / (R * T)
    return P * u * (c_in - c_out * np.exp(-u)) / (1 - np.exp(-u))

total = lambda V: ghk_current(V, P_K, K_i, K_o) + ghk_current(V, P_Na, Na_i, Na_o)
V_rest = brentq(total, -120.0, -10.0)
print(f"resting potential: {V_rest:.1f} mV")
```

Find the bug.

(d) Write the corrected line.

(e) Explain why the bracket in (c) failed.

<details><summary>Solution</summary>

(a) Both currents share the factor $F\,u/(1 - e^{-u})$:
$$ \begin{aligned} I_{\mathrm K} + I_{\mathrm{Na}} = \frac{F\,u}{1 - e^{-u}}\Big[&\big(P_{\mathrm K}[\mathrm K]_{\text{in}} + P_{\mathrm{Na}}[\mathrm{Na}]_{\text{in}}\big) \\ &- \big(P_{\mathrm K}[\mathrm K]_{\text{out}} + P_{\mathrm{Na}}[\mathrm{Na}]_{\text{out}}\big)e^{-u}\Big]. \end{aligned} $$
For $u \ne 0$, $u$ and $1 - e^{-u}$ have the same sign, so the factor is positive. At $u = 0$ the formula is a removable $0/0$, and $u/(1 - e^{-u}) \to 1$ as $u \to 0$, so the factor stays positive there too. The total is therefore zero exactly when the bracket is zero, that is when $e^{-u} = \dfrac{P_{\mathrm K}[\mathrm K]_{\text{in}} + P_{\mathrm{Na}}[\mathrm{Na}]_{\text{in}}}{P_{\mathrm K}[\mathrm K]_{\text{out}} + P_{\mathrm{Na}}[\mathrm{Na}]_{\text{out}}}$. Take logarithms and multiply by $RT/F$.

(b) The numerator is $5 + 0.05 \times 145 = 12.25$ and the denominator is $140 + 0.05 \times 10 = 140.5$. So $V \approx 26.7 \times (-2.44) \approx -65$ mV.

(c) The temperature must be in kelvin.

(d) The corrected line is

```python
R, F, T = 8.314, 96485.0, 310.15                  # J/(mol K), C/mol, K
```

(e) With $T = 37$, the code uses $RT/F \approx 3.19$ mV instead of $26.7$ mV, so the zero of the total current moves to about $3.19 \times (-2.44) \approx -7.8$ mV. That is outside $[-120, -10]$, so the total current has the same sign at both ends and `brentq` refuses to start. With the correction it prints `resting potential: -65.2 mV`, which agrees with (b): the closed form verifies the root-finder.

</details>

**Problem 6 (Engineering: a two-link robot arm).** A planar arm has two links of length 1 m. With joint angles $\theta_1$ and $\theta_2$, its hand is at
$$ x = \cos\theta_1 + \cos(\theta_1 + \theta_2), \qquad y = \sin\theta_1 + \sin(\theta_1 + \theta_2). $$
To reach a target $(x^*, y^*)$, solve $\mathbf F(\theta_1, \theta_2) = (x - x^*,\; y - y^*) = \mathbf 0$.

(a) Find the Jacobian $J(\theta_1, \theta_2)$.

(b) Show that $\det J = \sin\theta_2$.

(c) The target is $(0.9, 1.2)$. Starting from $(\theta_1, \theta_2) = (0, \pi/2)$, take one Newton step by hand.

(d) This code runs Newton's method from $(0, \pi/2)$ toward two targets and prints $|\mathbf F|$ after each step.

```python
def F(th, target):
    t1, t2 = th
    return np.array([np.cos(t1) + np.cos(t1 + t2), np.sin(t1) + np.sin(t1 + t2)]) - target

def J(th):
    t1, t2 = th
    return np.array([[-np.sin(t1) - np.sin(t1 + t2), -np.sin(t1 + t2)],
                     [ np.cos(t1) + np.cos(t1 + t2),  np.cos(t1 + t2)]])

for target in [np.array([0.9, 1.2]), np.array([0.0, 2.0])]:
    th = np.array([0.0, np.pi / 2])
    norms = []
    for n in range(6):
        th = th + np.linalg.solve(J(th), -F(th, target))
        norms.append(np.linalg.norm(F(th, target)))
    print(target, "  ".join(f"{r:.1e}" for r in norms))
```

```
[0.9 1.2] 2.1e-02  2.2e-04  2.4e-08  2.2e-16  0.0e+00  0.0e+00
[0. 2.] 6.9e-01  2.3e-01  4.6e-02  1.1e-02  2.7e-03  6.7e-04
```

Explain the difference between the two rows, using [[thm:newton-system]].

<details><summary>Solution</summary>

(a) Write $s_1 = \sin\theta_1$, $c_1 = \cos\theta_1$, $s_{12} = \sin(\theta_1 + \theta_2)$ and $c_{12} = \cos(\theta_1 + \theta_2)$. Then
$$ J = \begin{pmatrix} -s_1 - s_{12} & -s_{12}\\ c_1 + c_{12} & c_{12}\end{pmatrix}. $$

(b) With $J$ from (a),
$$ \det J = (-s_1 - s_{12})\,c_{12} + s_{12}(c_1 + c_{12}) = s_{12}c_1 - s_1c_{12} = \sin\theta_2. $$

(c) At $(0, \pi/2)$ the hand is at $(1, 1)$, so $\mathbf F = (0.1, -0.2)$, and $J = \begin{pmatrix} -1 & -1\\ 1 & 0\end{pmatrix}$. Solve $J\mathbf d = -\mathbf F = (-0.1, 0.2)$ for the step $\mathbf d = (d_1, d_2)$: the second row gives $d_1 = 0.2$, and the first gives $-0.2 - d_2 = -0.1$, so $d_2 = -0.1$. The new angles are $(0.2,\; \pi/2 - 0.1) \approx (0.2, 1.471)$.

(d) For $(0.9, 1.2)$ the residual squares at each step, $2\times10^{-4}$, $2\times10^{-8}$, $2\times10^{-16}$: quadratic convergence. The solution has $\theta_2 \approx 1.45$, so $\det J = \sin\theta_2 \ne 0$ and [[thm:newton-system]] applies. The target $(0, 2)$ is at full reach, where the only solution is $\theta_2 = 0$ and $\det J = 0$, so the hypothesis fails. The residual falls only by a factor of about 4 per step: linear convergence. Near full reach the residual is proportional to $\theta_2^2$, so the angle error is only halving at each step, like Newton's method at a double root.

</details>

**Problem 7 (Food science: chilling a slab of cheese).** A block of cheese $4$ cm thick is moved from a warm room into a cold store. Far from its edges it behaves like a slab of half-thickness $L = 0.02$ m. After the first ten minutes or so, the temperature at its center follows
$$ \theta(t) = \frac{T_{\text{center}}(t) - T_{\text{store}}}{T_0 - T_{\text{store}}} \approx C_1 e^{-\lambda^2 \alpha t/L^2}, \qquad C_1 = \frac{4\sin\lambda}{2\lambda + \sin 2\lambda}, $$
where $\lambda$ is the smallest positive root of $\lambda\tan\lambda = \mathrm{Bi}$. The Biot number $\mathrm{Bi}$ compares cooling at the surface with conduction inside. Take $\mathrm{Bi} = 1$ and thermal diffusivity $\alpha = 1.3\times10^{-7}$ m²/s (hypothetical values). Let $f(\lambda) = \lambda\tan\lambda - 1$. Use $\tan 0.5 = 0.5463$, $\tan 0.75 = 0.9316$, $\tan 0.875 = 1.1974$, $\tan 1 = 1.5574$, $\sin 0.8603 = 0.7580$, $\sin 1.7206 = 0.9888$ and $\ln 11.19 = 2.415$.

(a) Show that $f$ has a root in $(0, 1)$.

(b) Starting from $[0.5, 1.0]$, take two bisection steps. Give the interval after each step.

(c) Find $f'(\lambda)$.

(d) Take one Newton step [[eq:newton]] from $\lambda_0 = 0.875$.

(e) Using $\lambda = 0.8603$, compute $C_1$.

(f) How long does the center take to reach $\theta = 0.1$?

(g) $f$ has another root near $3.43$. Explain why the slowest-cooling term, and so the time in (f), comes from the smallest root.

<details><summary>Solution</summary>

(a) $f$ is continuous on $[0, 1]$, because $\tan$ is continuous on $[0, \pi/2)$ and $1 < \pi/2$. Also $f(0) = -1 < 0$ and $f(1) = 1.5574 - 1 = 0.557 > 0$, so by the intermediate value theorem $f$ has a root in $(0, 1)$.

(b) $f(0.5) = -0.727$ and $f(1.0) = 0.557$. The midpoint $0.75$ gives $f = -0.301 < 0$, so the root is in $[0.75, 1.0]$. The midpoint $0.875$ gives $f = 0.048 > 0$, so it is in $[0.75, 0.875]$.

(c) $f'(\lambda) = \tan\lambda + \lambda\sec^2\lambda$.

(d) $f(0.875) = 0.0477$ and $f'(0.875) = 1.1974 + 0.875 \times 2.4338 = 3.327$, so $\lambda_1 = 0.875 - 0.0477/3.327 = 0.8607$. The root is $0.86033$: one Newton step got three digits.

(e) $\sin 0.8603 = 0.7580$ and $\sin 1.7206 = 0.9888$, so $C_1 = 3.0320/2.7094 \approx 1.119$.

(f) Solve $1.119\,e^{-\lambda^2\alpha t/L^2} = 0.1$: $\lambda^2\alpha t/L^2 = \ln 11.19 = 2.415$, so $t = 2.415 \times (0.02)^2/(0.7401 \times 1.3\times10^{-7}) \approx 1.0\times10^4$ s, about $2.8$ hours.

(g) The full solution is a sum of terms $C_k e^{-\lambda_k^2\alpha t/L^2}$, one for each root. The term from $\lambda_2 \approx 3.43$ decays $(3.43/0.86)^2 \approx 16$ times faster, so after about ten minutes (when $\alpha t/L^2 \approx 0.2$) the other terms add up to under $2\%$ of the first, and the term with the smallest root sets how long cooling takes.

</details>

## Assignment 2 {#assignment}

The assignment for this chapter is on its own page: **[Assignment 2](assignment-2.html)**.

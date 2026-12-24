---
title: "Interpolation and Least Squares"
---

::: {.callout .objectives title="Learning objectives"}
- Decide whether a problem calls for interpolation or for fitting.
- Build polynomial and spline interpolants, and explain why high-degree polynomials can fail.
- Derive and solve a linear least-squares problem, and read its residuals.
- Test a fit on data it has not seen.
- Give a 95% interval and a p-value for a fitted slope, and check the p-value by simulation.
:::

::: {.callout .prereq title="What you need"}
- The mean value theorem and its special case, Rolle's theorem: between two zeros of a differentiable function, its derivative has a zero ([Appendix A.1](A-calculus.html#derivative)).
- Taylor's theorem with the Lagrange remainder, whose proof the interpolation error copies ([Appendix A.1](A-calculus.html#taylor)).
- The fundamental theorem of calculus ([Appendix A.1](A-calculus.html#integrals)), and integration by parts, which follows from it and the product rule.
- A minimum of a smooth function of several variables has a zero gradient ([Appendix A.2](B-multivariable.html#critical)).
- Matrix products, the transpose and the $2 \times 2$ inverse ([Appendix A.3](C-linear-algebra.html#maps)); orthogonality and the projection picture of least squares ([Appendix A.3](C-linear-algebra.html#orthogonal)); positive definite matrices ([Appendix A.3](C-linear-algebra.html#definite)). Rank–nullity is used only in an optional proof.
- The gradient of $\mathbf b^{\mathsf T}\mathbf c$ and of $\mathbf c^{\mathsf T}M\mathbf c$ ([Appendix A.2](B-multivariable.html#gradient)).
- Variance and covariance, for the standard errors of a fit, and the 95% interval for a mean ([Appendix A.5](Q-probability.html#expectation)).

If any of these is unfamiliar, read that section first. [Appendix C.1](M-readiness.html) has a short self-check.
:::

::: {.callout .frame title="The question: what was the population between censuses, and what comes next?"}
| | |
|:--|:---------------|
| **Model-driven** | Assume a growth law, and estimate its parameters |
| **Data-driven** | Let a spline or polynomial follow the measurements |
| **Verification** | Reproduce known functions; hold back data; look at the residuals |
:::

::: {.callout .plan title="One week"}
1. Interpolation: polynomials and splines
2. Least squares, residuals, held-out data, and whether a trend is real
:::

## Two different jobs

Given points $(x_i, y_i)$:

- **Interpolation** passes a curve exactly *through* every point. Use it when the values are accurate and you need numbers in between.
- **Fitting** passes a simple curve *near* the points. Use it when the values contain noise, or when you want to estimate the parameters of a model.

Interpolating noisy data reproduces the noise. Fitting exact data throws information away.

![The same 9 noisy points. Interpolation must pass through each of them, noise included. A fit smooths the noise.](fig:interp-vs-fit)

```{.python .live .setup}
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline, BarycentricInterpolator

runge = lambda x: 1 / (1 + 25 * x**2)       # used below
xx = np.linspace(-1, 1, 1001)
```

## Polynomial interpolation {#polynomial}

Through $n+1$ points with distinct $x_i$ there is exactly one polynomial of degree at most $n$. Lagrange's form writes it down directly:

$$ p(x) = \sum_{i=0}^{n} y_i\, \ell_i(x), \qquad \ell_i(x) = \prod_{j \ne i} \frac{x - x_j}{x_i - x_j}. $$ {#eq:lagrange}

Each $\ell_i$ equals 1 at $x_i$ and 0 at the other points, so $p(x_i) = y_i$.

::: {.theorem #thm:fit-interp-unique title="Existence and uniqueness of the interpolating polynomial"}
Let $x_0, \ldots, x_n$ be distinct real numbers, and let $y_0, \ldots, y_n$ be any real numbers. There is exactly one polynomial $p$ of degree at most $n$ with $p(x_i) = y_i$ for $i = 0, \ldots, n$.
:::

<details class="proof"><summary>Proof</summary>

*Existence.* The nodes are distinct, so the denominators in [[eq:lagrange]] are not zero. Each $\ell_i$ is a product of $n$ linear factors, so it has degree $n$, and $p$ has degree at most $n$. Since $\ell_i(x_j)$ is 1 for $j = i$ and 0 for $j \ne i$, $p(x_j) = y_j$.

*Uniqueness.* Suppose $p$ and $q$ both qualify. Then $d = p - q$ has degree at most $n$ and $d(x_i) = 0$ at the $n+1$ distinct nodes. A nonzero polynomial of degree at most $n$ has at most $n$ roots, because each root $x_i$ splits off a factor $(x - x_i)$. So $d = 0$ and $p = q$.

</details>

In the language of linear algebra, write $p$ in the basis $1, x, \ldots, x^n$. The theorem says that the $(n+1) \times (n+1)$ system for its coefficients always has exactly one solution. So the matrix of that system, the Vandermonde matrix, is invertible when the nodes are distinct.

![Left: the four basis polynomials for the points 0, 1, 2 and 3. Each is 1 at its own point and 0 at the others. Right: scaled by the data and added, they give the interpolant.](fig:lagrange)

**By hand.** For the points $(0, 1)$, $(1, 3)$ and $(2, 2)$:

$$ \begin{aligned} p(x) &= 1\cdot\frac{(x-1)(x-2)}{(0-1)(0-2)} + 3\cdot\frac{(x-0)(x-2)}{(1-0)(1-2)} \\ &\quad + 2\cdot\frac{(x-0)(x-1)}{(2-0)(2-1)} \\ &= 1 + \tfrac72x - \tfrac32x^2. \end{aligned} $$

Check: $p(1) = 1 + 3.5 - 1.5 = 3$ and $p(2) = 1 + 7 - 6 = 2$.

::: {.algorithm #alg:lagrange title="Lagrange interpolation"}
Input: nodes $x_0, \ldots, x_n$, values $y_0, \ldots, y_n$, and a point $x$
Output: $p(x)$
$s \gets 0$
for $i = 0, \ldots, n$ do
  $\ell \gets 1$
  for each $j \ne i$ do $\ell \gets \ell\,(x - x_j)/(x_i - x_j)$
  $s \gets s + y_i\,\ell$
return $s$ // $O(n^2)$ work for each point $x$
:::

```{.python .live .setup}
def lagrange(x_nodes, y_nodes, x):
    """Evaluate the interpolating polynomial at the points x."""
    x = np.asarray(x, dtype=float)
    total = np.zeros_like(x)
    for i, (xi, yi) in enumerate(zip(x_nodes, y_nodes)):
        basis = np.ones_like(x)
        for j, xj in enumerate(x_nodes):
            if j != i:
                basis *= (x - xj) / (xi - xj)
        total += yi * basis
    return total
```

```{.python .live}
nodes = np.array([0.0, 1.0, 2.0, 3.0])
p = lambda x: 2 * x**3 - x + 5             # a cubic needs 4 points
x = np.linspace(0, 3, 7)
print("largest error:", np.max(np.abs(lagrange(nodes, p(nodes), x) - p(x))))
```

That is a verification: the method must reproduce any cubic exactly, up to rounding.

### Newton's form: add a point without starting over

Lagrange's form must be rebuilt when a point is added. Newton's form is not:

$$ p(x) = c_0 + c_1(x - x_0) + c_2(x - x_0)(x - x_1) + \cdots $$ {#eq:newton-form}

The coefficients are **divided differences**. Start with $f[x_i] = y_i$ and repeat

$$ \begin{gathered} f[x_i, \ldots, x_{i+k}] = \frac{f[x_{i+1}, \ldots, x_{i+k}] - f[x_i, \ldots, x_{i+k-1}]}{x_{i+k} - x_i}, \\ c_k = f[x_0, \ldots, x_k]. \end{gathered} $$ {#eq:divided-differences}

::: {.algorithm #alg:divided-differences title="Newton's form of the interpolant"}
Input: nodes $x_0, \ldots, x_n$, values $y_0, \ldots, y_n$, and a point $x$
Output: $p(x)$
$c_i \gets y_i$ for each $i$
for $k = 1, \ldots, n$ do // $O(n^2)$ work, once
  for $i = n$ down to $k$ do $c_i \gets (c_i - c_{i-1})/(x_i - x_{i-k})$
$s \gets c_n$
for $k = n-1$ down to $0$ do $s \gets s\,(x - x_k) + c_k$ // Horner: $O(n)$ per point
return $s$
:::

For the three points above, the table is

| $x_i$ | $y_i$ | first | second |
|:--|:--|:--|:--|
| 0 | **1** | **2** | $\mathbf{-3/2}$ |
| 1 | 3 | $-1$ | |
| 2 | 2 | | |

so $p(x) = 1 + 2x - \tfrac32x(x-1) = 1 + \tfrac72x - \tfrac32x^2$, as before.

### More points can make it worse

If $f$ has $n+1$ continuous derivatives, the error at $x$ is

$$ f(x) - p(x) = \frac{f^{(n+1)}(\xi)}{(n+1)!} \prod_{i=0}^n (x - x_i) $$ {#eq:interp-error}

for some $\xi$ in the smallest interval that contains the nodes and $x$. Here is the precise statement.

::: {.theorem #thm:fit-interp-error title="Interpolation error"}
Let $p$ be the polynomial of degree at most $n$ that interpolates $f$ at distinct nodes $x_0, \ldots, x_n$, let $x$ be a real number, and let $I$ be the smallest closed interval that contains $x_0, \ldots, x_n$ and $x$. If $f$ is $n+1$ times continuously differentiable on $I$, then there is a $\xi$ in $I$ for which [[eq:interp-error]] holds. Consequently, if $|f^{(n+1)}| \le M$ on $I$, then
$$ |f(x) - p(x)| \le \frac{M}{(n+1)!}\prod_{i=0}^n |x - x_i|. $$
:::

<details class="proof"><summary>Proof</summary>

If $x$ is one of the nodes, both sides of [[eq:interp-error]] are zero and any $\xi$ works. Otherwise let $\omega(t) = \prod_{i=0}^n (t - x_i)$, so $\omega(x) \ne 0$. Define the number $K = \big(f(x) - p(x)\big)/\omega(x)$ and the function

$$ g(t) = f(t) - p(t) - K\,\omega(t). $$

Then $g$ is $n+1$ times continuously differentiable on $I$, and it vanishes at the $n+2$ distinct points $x_0, \ldots, x_n, x$ of $I$. By Rolle's theorem, $g'$ vanishes at some point strictly between each pair of neighboring zeros of $g$, so $g'$ has at least $n+1$ distinct zeros in $I$. Repeating the argument, $g''$ has at least $n$, and finally $g^{(n+1)}$ has at least one zero $\xi$ in $I$.

Since $p$ has degree at most $n$, $p^{(n+1)} = 0$. Since $\omega$ is a polynomial of degree $n+1$ with leading coefficient 1, $\omega^{(n+1)} = (n+1)!$. So $0 = g^{(n+1)}(\xi) = f^{(n+1)}(\xi) - K\,(n+1)!$, which gives $K = f^{(n+1)}(\xi)/(n+1)!$. That is [[eq:interp-error]]. The bound follows by taking absolute values.

</details>

The point $\xi$ depends on $x$ and is unknown. If $x$ lies outside the nodes, $I$ is larger than the interval of the nodes, and the product $|\omega(x)|$, where $\omega(x) = \prod_{i=0}^n (x - x_i)$, grows quickly. That is why extrapolation with a polynomial is risky.

Of the two factors in [[eq:interp-error]], we control only the product $\omega(x)$, through the choice of nodes. For equally spaced points it is much larger near the ends than in the middle. The **Chebyshev points**

$$ x_i = \cos\frac{(2i+1)\pi}{2(n+1)}, \qquad i = 0, \ldots, n, $$ {#eq:chebyshev}

make its largest value on $[-1, 1]$ as small as possible, namely $2^{-n}$.

![The product in the error formula for 11 points. Equal spacing gives large values near the ends. Chebyshev points, which crowd toward the ends, spread the error evenly.](fig:node-polynomial)

Runge's function shows what that can do:

```{.python .live}
n = 11   #@ slider 3 25 2
equal = np.linspace(-1, 1, n)
cheb = np.cos((2 * np.arange(n) + 1) * np.pi / (2 * n))      # Chebyshev points

fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
for a, pts, name in [(ax[0], equal, "equally spaced"), (ax[1], cheb, "Chebyshev")]:
    yy = BarycentricInterpolator(pts, runge(pts))(xx)
    a.plot(xx, runge(xx), "k--", label="exact"); a.plot(xx, yy, label="polynomial")
    a.plot(pts, runge(pts), "o", ms=4)
    a.set_title(f"{name}: largest error {np.max(np.abs(yy - runge(xx))):.2g}")
    a.set_ylim(-1, 2); a.set_xlabel("x"); a.legend()
plt.tight_layout(); plt.show()
```

With equal spacing, adding points makes the error *grow*. Chebyshev points crowd toward the ends and cure it. But measured data rarely come at Chebyshev points, so we need another idea.

::: {.callout .quiz title="Check yourself"}
1. Five points have distinct $x$ values. How many polynomials of degree at most 4 pass through them? Of degree at most 5?
2. The data come from a cubic polynomial $f$. How many nodes make the interpolant equal to $f$ everywhere, and how does [[eq:interp-error]] show it?
3. Why does [[eq:interp-error]] not promise that more equally spaced nodes give a smaller error?

<details><summary>Answers</summary>

1. Exactly one of degree at most 4, by [[thm:fit-interp-unique]]. Infinitely many of degree at most 5: if $p$ is one, so is $p + c\,\omega$ for every number $c$, where $\omega(x) = \prod_i (x - x_i)$ has degree 5.
2. Four nodes ($n = 3$). Then the error involves $f^{(4)}$, which is identically zero for a cubic.
3. The factor $f^{(n+1)}(\xi)/(n+1)!$ need not shrink. For Runge's function, $|f^{(k)}(0)| = k!\,5^k$ for every even $k$, so $\max|f^{(n+1)}|/(n+1)!$ is at least $5^{n+1}$ when $n + 1$ is even. That grows faster than $\max|\omega|$ shrinks for equal spacing, and $|\omega(x)|$ is much larger near the ends than in the middle.

</details>
:::

## Splines {#splines}

The simplest idea is to join the points with straight lines. The resulting broken line has error at most $\tfrac{h^2}{8}\max|f''|$, but it has corners. A **cubic spline** uses a separate cubic between each pair of neighboring points, joined so that the function and its first two derivatives are continuous. Each piece has low degree, so it cannot oscillate wildly.

Count the conditions. With $n$ intervals there are $4n$ coefficients. Matching the values at both ends of each interval gives $2n$ equations, and matching the first and second derivatives at the $n-1$ inner points gives $2(n-1)$ more. That is $4n - 2$, so two extra conditions are needed. A **natural** spline sets the second derivative to zero at both ends. SciPy's default, **not-a-knot**, makes the third derivative continuous at the first and last inner points.

![Left: straight lines leave corners, and a cubic spline does not. Right: each piece of the spline is a different cubic, shown extended past its own interval.](fig:spline)

### How a spline is computed

Let $M_i = S''(x_i)$ be the unknown second derivatives, and $h_i = x_{i+1} - x_i$. On each interval $S''$ is linear between $M_i$ and $M_{i+1}$. Integrating twice, and matching the values at both ends, gives

$$ \begin{aligned} S(x) &= \frac{M_i(x_{i+1}-x)^3 + M_{i+1}(x-x_i)^3}{6h_i} \\ &\quad + \Big(\frac{y_i}{h_i} - \frac{M_ih_i}{6}\Big)(x_{i+1}-x) \\ &\quad + \Big(\frac{y_{i+1}}{h_i} - \frac{M_{i+1}h_i}{6}\Big)(x - x_i). \end{aligned} $$ {#eq:spline-piece}

Only the first derivatives remain to be matched. At each inner point that gives one equation with three unknowns:

$$ \begin{aligned} &h_{i-1}M_{i-1} + 2(h_{i-1}+h_i)M_i + h_iM_{i+1} \\ &\qquad = 6\left(\frac{y_{i+1}-y_i}{h_i} - \frac{y_i-y_{i-1}}{h_{i-1}}\right). \end{aligned} $$ {#eq:spline-system}

::: {.algorithm #alg:spline title="Natural cubic spline"}
Input: points $(x_0, y_0), \ldots, (x_n, y_n)$ with $x_0 < \cdots < x_n$, and a point $x$
Output: $S(x)$
$h_i \gets x_{i+1} - x_i$ for $i = 0, \ldots, n-1$
$M_0 \gets 0$, $M_n \gets 0$ // the natural end conditions
solve the tridiagonal system for $M_1, \ldots, M_{n-1}$ // $O(n)$, Chapter 5
find $i$ with $x_i \le x \le x_{i+1}$ // binary search, $O(\log n)$
return the cubic on interval $i$, evaluated at $x$
:::

The box below builds the system in [[eq:spline-system]] and compares the result with SciPy.

```{.python .live}
def natural_spline(xs, ys, x):
    """Natural cubic spline through (xs, ys), evaluated at the points x."""
    n, h = len(xs) - 1, np.diff(xs)
    A, rhs = np.eye(n + 1), np.zeros(n + 1)
    for i in range(1, n):
        A[i, i - 1:i + 2] = h[i - 1], 2 * (h[i - 1] + h[i]), h[i]
        rhs[i] = 6 * ((ys[i + 1] - ys[i]) / h[i] - (ys[i] - ys[i - 1]) / h[i - 1])
    M = np.linalg.solve(A, rhs)
    i = np.clip(np.searchsorted(xs, x) - 1, 0, n - 1)
    left, right = x - xs[i], xs[i + 1] - x
    return ((M[i] * right**3 + M[i + 1] * left**3) / (6 * h[i])
            + (ys[i] / h[i] - M[i] * h[i] / 6) * right + (ys[i + 1] / h[i] - M[i + 1] * h[i] / 6) * left)

xs = np.array([0.0, 1.0, 2.5, 3.0, 4.5, 6.0])
ys = np.array([0.0, 2.0, 1.0, 1.5, 3.0, 0.5])
x = np.linspace(0, 6, 400)
ours = natural_spline(xs, ys, x)
plt.figure()
plt.plot(x, ours, label="natural cubic spline"); plt.plot(xs, ys, "o", label="data")
plt.xlabel("x"); plt.ylabel("y"); plt.legend(); plt.tight_layout(); plt.show()
print("largest difference from SciPy:", np.max(np.abs(ours - CubicSpline(xs, ys, bc_type="natural")(x))))
```

```{.python .live}
print("  n     spline error")
for n in [6, 11, 21, 41, 81]:
    pts = np.linspace(-1, 1, n)
    print(f"{n:4d}   {np.max(np.abs(CubicSpline(pts, runge(pts))(xx) - runge(xx))):.2e}")
```

For a smooth function, the error of a cubic spline is $O(h^4)$: once the spacing is small enough to resolve the peak, halving it divides the error by about 16. In the table above that happens only at the finest spacings; before that, the ratios jump around.

### Why "natural"

A draftsman's spline is a thin flexible strip bent through pins. For small slopes, its bending energy is proportional to $\int (y'')^2\,dx$, and the strip takes the shape that makes this energy smallest. The natural cubic spline has the same property.

::: {.theorem #thm:fit-spline-min title="The natural spline bends least"}
Let $x_0 < x_1 < \cdots < x_n$ with $n \ge 1$, let $S$ be the natural cubic spline through the points $(x_i, y_i)$, and let $g$ be any twice continuously differentiable function on $[x_0, x_n]$ with $g(x_i) = y_i$ for every $i$. Then
$$ \int_{x_0}^{x_n} S''(x)^2\,dx \le \int_{x_0}^{x_n} g''(x)^2\,dx, $$
with equality only if $g = S$.
:::

<details class="proof"><summary>Proof</summary>

Let $e = g - S$. It is twice continuously differentiable on $[x_0, x_n]$, because $g$ and $S$ are, and $e(x_i) = 0$ for every $i$. Expanding $g'' = S'' + e''$,

$$ \int_{x_0}^{x_n} (g'')^2\,dx = \int_{x_0}^{x_n} (S'')^2\,dx + 2\int_{x_0}^{x_n} S''e''\,dx + \int_{x_0}^{x_n} (e'')^2\,dx. $$

We show that the middle integral is zero. On $[x_i, x_{i+1}]$, $S$ is a cubic, so $S'''$ is a constant $c_i$ there. Integrating by parts,

$$ \begin{aligned} \int_{x_i}^{x_{i+1}} S''e''\,dx &= \Big[S''e'\Big]_{x_i}^{x_{i+1}} - c_i\int_{x_i}^{x_{i+1}} e'\,dx \\ &= \Big[S''e'\Big]_{x_i}^{x_{i+1}} - c_i\big(e(x_{i+1}) - e(x_i)\big) \\ &= \Big[S''e'\Big]_{x_i}^{x_{i+1}}. \end{aligned} $$

Both $S''$ and $e'$ are continuous, so when we add over $i$ the inner terms cancel, leaving $S''(x_n)e'(x_n) - S''(x_0)e'(x_0)$. This is zero, because the natural end conditions make $S''(x_0) = S''(x_n) = 0$.

So $\int (g'')^2 = \int (S'')^2 + \int (e'')^2 \ge \int (S'')^2$. Equality forces $\int (e'')^2 = 0$, so the continuous function $e''$ is identically zero and $e$ is a straight line. It vanishes at $x_0$ and $x_n$, so $e = 0$ and $g = S$.

</details>

The theorem says the natural spline is the *smoothest* interpolant in this sense, not the most accurate. Its end conditions $S'' = 0$ are wrong for most functions, and near the ends its error is only $O(h^2)$. SciPy's default, not-a-knot, keeps the $O(h^4)$ above.

::: {.callout .quiz title="Check yourself"}
1. Why does a cubic spline with $n$ intervals need exactly two conditions beyond matching values and the continuity of $S'$ and $S''$?
2. The data are sampled from $f(x) = x^2$. Does the natural cubic spline reproduce $f$ exactly? Does the not-a-knot spline, with at least four points?
3. In the proof of [[thm:fit-spline-min]], where were the natural end conditions used, and where was the fact that $g$ passes through the data used?

<details><summary>Answers</summary>

1. There are $4n$ coefficients, and the matching and continuity conditions give $2n + 2(n-1) = 4n - 2$ equations.
2. Natural: no, because $f'' = 2$ at the ends while the natural spline has $S'' = 0$ there. Not-a-knot: yes. The parabola itself is a cubic spline that satisfies every condition, including continuity of the third derivative, and those conditions have only one solution.
3. The end conditions removed the two boundary terms $S''(x_0)e'(x_0)$ and $S''(x_n)e'(x_n)$. Interpolation made $e(x_i) = 0$, which removed the terms $c_i\big(e(x_{i+1}) - e(x_i)\big)$ and made $e$ zero at both ends in the equality case.

</details>
:::

## Data-driven: filling in the census {#census}

These are the resident populations of the United States at each census, from the [Census Bureau](https://www.census.gov/data/tables/time-series/dec/popchange-data-text.html):

```{.python .live .setup}
year = np.arange(1910, 2021, 10)
pop = np.array([92.228531, 106.021568, 123.202660, 132.165129, 151.325798, 179.323175,
                203.211926, 226.545805, 248.709873, 281.421906, 308.745538, 331.449281])  # millions
```

A census is an accurate count, so interpolation is the right tool for the years in between. To test it, remove one census and predict it from the others:

```{.python .live}
print("year    actual   spline without it   error (%)")
for k in range(1, len(year) - 1):
    keep = np.arange(len(year)) != k
    guess = CubicSpline(year[keep], pop[keep])(year[k])
    print(f"{year[k]}  {pop[k]:8.2f}   {guess:12.2f}   {100 * (guess - pop[k]) / pop[k]:10.2f}")
```

Removing one point at a time and predicting it is called **leave-one-out cross-validation**. It measures what you care about, which is the error at points the method has not seen.

::: {.algorithm #alg:loocv title="Leave-one-out cross-validation"}
Input: data $(x_1, y_1), \ldots, (x_m, y_m)$ and a method that turns data into a prediction function
Output: an estimate of the prediction error
for $i = 1, \ldots, m$ do
  build the predictor $\hat f_{-i}$ from all the data except point $i$
  $e_i \gets y_i - \hat f_{-i}(x_i)$
return $\sqrt{\tfrac1m\sum_i e_i^2}$
:::

## Least squares {#least-squares}

Suppose that the data contain noise and we believe that $y \approx c_0 + c_1 x$. With more points than coefficients, no line passes through all of them. We choose the one that minimizes the sum of squared **residuals** $r_i = y_i - (c_0 + c_1 x_i)$:

![Left: least squares minimizes the total area of the squares built on the residuals. Right: in the space of data vectors, the best prediction $A\mathbf c$ is the perpendicular projection of $\mathbf y$ onto the columns of $A$.](fig:least-squares)

$$ S(\mathbf c) = \sum_i r_i^2 = \|\mathbf y - A\mathbf c\|^2, \qquad
A = \begin{pmatrix} 1 & x_1 \\ 1 & x_2 \\ \vdots & \vdots \end{pmatrix}. $$ {#eq:sse}

**Derivation.** Multiply out $S(\mathbf c) = \mathbf y^{\mathsf T}\mathbf y - 2\mathbf c^{\mathsf T}A^{\mathsf T}\mathbf y + \mathbf c^{\mathsf T}A^{\mathsf T}A\,\mathbf c$. By the rules $\nabla(\mathbf b^{\mathsf T}\mathbf c) = \mathbf b$ and $\nabla(\mathbf c^{\mathsf T}M\mathbf c) = 2M\mathbf c$ for symmetric $M$ ([Appendix A.2](B-multivariable.html#gradient)), the gradient is $\nabla S = -2A^{\mathsf T}\mathbf y + 2A^{\mathsf T}A\,\mathbf c$. (For a straight line you can check this by writing $S$ out in $c_0$ and $c_1$ and taking the two partial derivatives.) Setting it to zero gives the **normal equations**

$$ A^{\mathsf T} A\, \mathbf c = A^{\mathsf T}\mathbf y. $$ {#eq:normal}

They say that the residual vector is perpendicular to every column of $A$. The matrix of second derivatives is $2A^{\mathsf T}A$, which is positive definite when the columns of $A$ are independent, so this is a minimum. The model must be linear in the *coefficients*, but the columns can be any functions of $x$, such as $x^2$, $\sin x$ or $e^{-x}$.

The derivation shows that a minimizer must solve the normal equations. The theorem below proves the converse without calculus, and says when the answer is unique.

::: {.theorem #thm:fit-normal title="Least squares and the normal equations"}
Let $A$ be an $m \times p$ matrix and $\mathbf y$ a vector in $\mathbb R^m$.

1. A vector $\hat{\mathbf c}$ minimizes $\|\mathbf y - A\mathbf c\|$ over all $\mathbf c$ in $\mathbb R^p$ if and only if it solves the normal equations [[eq:normal]].
2. The normal equations always have a solution, so a minimizer always exists.
3. The minimizer is unique if and only if the $p$ columns of $A$ are linearly independent. Then $A^{\mathsf T}A$ is invertible and $\hat{\mathbf c} = (A^{\mathsf T}A)^{-1}A^{\mathsf T}\mathbf y$.
:::

<details class="proof"><summary>Proof</summary>

*A key identity.* Let $\hat{\mathbf c}$ solve the normal equations, and let $\mathbf r = \mathbf y - A\hat{\mathbf c}$, so $A^{\mathsf T}\mathbf r = \mathbf 0$. For any $\mathbf c$, $\mathbf y - A\mathbf c = \mathbf r + A(\hat{\mathbf c} - \mathbf c)$, and $\mathbf r^{\mathsf T}A(\hat{\mathbf c} - \mathbf c) = (A^{\mathsf T}\mathbf r)^{\mathsf T}(\hat{\mathbf c} - \mathbf c) = 0$. By Pythagoras,

$$ \|\mathbf y - A\mathbf c\|^2 = \|\mathbf r\|^2 + \|A(\hat{\mathbf c} - \mathbf c)\|^2 \ge \|\mathbf r\|^2. \qquad (*) $$

So every solution of the normal equations is a minimizer.

*Null spaces.* If $A\mathbf z = \mathbf 0$, then $A^{\mathsf T}A\mathbf z = \mathbf 0$. Conversely, if $A^{\mathsf T}A\mathbf z = \mathbf 0$, then $\|A\mathbf z\|^2 = \mathbf z^{\mathsf T}A^{\mathsf T}A\mathbf z = 0$, so $A\mathbf z = \mathbf 0$. Hence $\operatorname{null}(A^{\mathsf T}A) = \operatorname{null}(A)$.

*Existence (part 2).* By rank–nullity, $A^{\mathsf T}A$ and $A$ have the same rank, which is also the rank of $A^{\mathsf T}$. Every column of $A^{\mathsf T}A$ has the form $A^{\mathsf T}\mathbf w$, so $\operatorname{col}(A^{\mathsf T}A) \subseteq \operatorname{col}(A^{\mathsf T})$, and the two spaces have the same dimension, so they are equal. Therefore $A^{\mathsf T}\mathbf y$ lies in $\operatorname{col}(A^{\mathsf T}A)$, and the normal equations have a solution $\hat{\mathbf c}$. By $(*)$ it is a minimizer.

*The converse in part 1.* Let $\mathbf c^*$ be any minimizer. By $(*)$, $\|\mathbf y - A\mathbf c^*\|^2 = \|\mathbf r\|^2 + \|A(\hat{\mathbf c} - \mathbf c^*)\|^2$, and minimality gives $\|\mathbf y - A\mathbf c^*\| \le \|\mathbf r\|$. So $A(\hat{\mathbf c} - \mathbf c^*) = \mathbf 0$, and $A^{\mathsf T}A\mathbf c^* = A^{\mathsf T}A\hat{\mathbf c} = A^{\mathsf T}\mathbf y$.

*Uniqueness (part 3).* The same argument shows that the minimizers are exactly the vectors $\hat{\mathbf c} + \mathbf z$ with $\mathbf z$ in $\operatorname{null}(A)$. There is only one exactly when $\operatorname{null}(A) = \{\mathbf 0\}$, that is, when the columns are independent. Then $\operatorname{null}(A^{\mathsf T}A) = \{\mathbf 0\}$ as well, so the square matrix $A^{\mathsf T}A$ is invertible.

</details>

Even when the minimizer is not unique, the fitted values $A\hat{\mathbf c}$ and the residual are: by $(*)$, all minimizers give the same $A\mathbf c$.

For a straight line, the two equations can be solved by hand. With means $\bar x$ and $\bar y$,

$$ c_1 = \frac{\sum_i (x_i - \bar x)(y_i - \bar y)}{\sum_i (x_i - \bar x)^2}, \qquad c_0 = \bar y - c_1\bar x. $$ {#eq:line-fit}

**By hand.** For $(0, 1)$, $(1, 2)$, $(2, 2)$ and $(3, 4)$: $\bar x = 1.5$ and $\bar y = 2.25$. The numerator and denominator of [[eq:line-fit]] are $4.5$ and $5$, so $c_1 = 0.9$ and $c_0 = 2.25 - 1.35 = 0.9$. The residuals are $0.1, 0.2, -0.7, 0.4$, and they add to zero.

::: {.algorithm #alg:least-squares title="Linear least squares"}
Input: data $(x_1, y_1), \ldots, (x_m, y_m)$ and basis functions $\phi_1, \ldots, \phi_p$ with $p < m$
Output: coefficients $\mathbf c$ and their standard errors
$A_{ij} \gets \phi_j(x_i)$ // one column per basis function
solve $\min_{\mathbf c}\|\mathbf y - A\mathbf c\|$ // normal equations, or QR in Chapter 6
$\mathbf r \gets \mathbf y - A\mathbf c$
$\hat\sigma^2 \gets \|\mathbf r\|^2/(m - p)$
$\mathrm{se}_j \gets \sqrt{\hat\sigma^2\,[(A^{\mathsf T}A)^{-1}]_{jj}}$
plot $\mathbf r$ against $x$, and check that no pattern remains
return $\mathbf c$ and $\mathrm{se}$
:::

```{.python .live}
rng = np.random.default_rng(1)
x = np.linspace(0, 10, 30)
y = 1.5 + 0.8 * x + rng.normal(0, 1.0, x.size)        # truth: 1.5 and 0.8

A = np.column_stack([np.ones_like(x), x])
c = np.linalg.solve(A.T @ A, A.T @ y)
resid = y - A @ c

print("coefficients:     ", c)
print("np.linalg.lstsq:  ", np.linalg.lstsq(A, y, rcond=None)[0])
print("A^T r (should be 0):", A.T @ resid)

fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
ax[0].plot(x, y, "o"); ax[0].plot(x, A @ c); ax[0].set_xlabel("x"); ax[0].set_ylabel("y")
ax[1].stem(x, resid); ax[1].set_xlabel("x"); ax[1].set_ylabel("residual")
plt.tight_layout(); plt.show()
```

The normal equations are fine for small problems. They square the sensitivity of the problem to rounding, so library routines use the QR or SVD methods of [Chapter 6](06-eigen.html) instead.

### How uncertain are the coefficients?

The coefficients are a linear function of the data, $\mathbf c = (A^{\mathsf T}A)^{-1}A^{\mathsf T}\mathbf y = B\mathbf y$. If the errors in $\mathbf y$ are independent with the same standard deviation $\sigma$, then the covariance matrix of $\mathbf c$ is $B(\sigma^2I)B^{\mathsf T}$, which simplifies to

$$ \operatorname{Cov}(\mathbf c) = \sigma^2 (A^{\mathsf T}A)^{-1}. $$ {#eq:covariance}

With $m$ points and $p$ coefficients, we estimate $\sigma^2$ by $S/(m - p)$:

```{.python .live}
m, p = A.shape
sigma2 = resid @ resid / (m - p)
se = np.sqrt(np.diag(sigma2 * np.linalg.inv(A.T @ A)))
for name, value, err in zip(["intercept", "slope"], c, se):
    print(f"{name:10s} {value:.3f} ± {err:.3f}")
```

Because we simulated the data, we can check this claim. Repeat the experiment many times, and compare the spread of the slopes with the formula:

```{.python .live}
slopes = [np.polyfit(x, 1.5 + 0.8 * x + rng.normal(0, 1.0, x.size), 1)[0] for _ in range(2000)]
print("spread of slopes in 2000 experiments:", np.std(slopes))
print("formula with the true sigma = 1:     ", np.sqrt(np.linalg.inv(A.T @ A)[1, 1]))
```

### Data-driven: is the trend real? {#inference}

A standard error says how much a coefficient would vary from one data set to the next. Two questions follow. What range of values does the true slope probably lie in, and could the true slope be zero, with the trend we see produced by noise alone? This section answers both with the standard tools of statistics, and then checks the answer by simulation.

**A 95% interval.** [Appendix A.5](Q-probability.html#mean) builds the interval $\bar X \pm 1.96\,\mathrm{se}$ for a mean of many values. Two things change for a fitted coefficient $c_j$ with $m$ points and $p$ coefficients. The standard deviation $\sigma$ is estimated from only $m - p$ residuals, and the estimate itself varies from one data set to the next. If the errors are independent and normally distributed, with mean zero and equal variances, then $(c_j - c_j^{\text{true}})/\mathrm{se}_j$ has **Student's $t$ distribution** with $m - p$ degrees of freedom ([Student, 1908](L-references.html#student)). It is shaped like the standard normal but has heavier tails, and it approaches the normal as $m - p$ grows. So the 95% interval is

$$ c_j \pm t^*\,\mathrm{se}_j, $$ {#eq:t-interval}

where $t^*$ is the 97.5th percentile of the $t$ distribution with $m - p$ degrees of freedom. It comes from a table or from `scipy.stats.t.ppf(0.975, m - p)`. It is $4.30$ for 2 degrees of freedom, $2.05$ for 28, and $1.96$ in the limit.

**A test of "no trend".** Suppose that the true slope were zero. Then $t = c_1/\mathrm{se}_1$ would have the $t$ distribution with $m - p$ degrees of freedom. The **p-value** is the probability, under that assumption, of a $|t|$ at least as large as the one observed. A small p-value, conventionally below $0.05$, says that data like ours would be rare if there were no trend. The test and the interval agree: the p-value is below $0.05$ exactly when the 95% interval does not contain zero. A p-value is *not* the probability that the slope is zero, and a large one does not show that the slope is zero. It may only mean that there are too few data to tell.

**How much does the line explain?** The **coefficient of determination**

$$ R^2 = 1 - \frac{\sum_i r_i^2}{\sum_i (y_i - \bar y)^2} $$ {#eq:r-squared}

is the fraction of the variation of $y$ about its mean that the fit accounts for. For a straight line it equals $r^2$, the square of the correlation coefficient of $x$ and $y$. A trend can be real and still explain little of the variation.

The box below asks whether a flowering plant now blooms earlier in spring. The bloom dates are simulated, with a true trend of $-0.15$ days per year and year-to-year noise with a standard deviation of 4 days. The data are kept in a **pandas** `DataFrame`, a table with named columns, and `describe()` prints the basic statistics of each column. Then `scipy.stats.linregress` fits the line and returns the slope, its standard error, $r$ and the p-value. The code also computes the interval [[eq:t-interval]] and the statistic $t$ itself.

```{.python .live}
import pandas as pd
from scipy import stats

n_years = 30   #@ slider 10 60 5
rng = np.random.default_rng(7)
years = np.arange(1995, 1995 + n_years)
bloom = np.round(110 - 0.15 * (years - 1995) + rng.normal(0, 4, n_years))   # simulated days of the year
df = pd.DataFrame({"year": years, "bloom_day": bloom})
print(df.describe().round(2))

fit = stats.linregress(df["year"], df["bloom_day"])
dof = n_years - 2
tstar = stats.t.ppf(0.975, dof)
print(f"\nslope {fit.slope:.3f} ± {fit.stderr:.3f} days per year (one standard error)")
print(f"95% interval for the slope: {fit.slope - tstar * fit.stderr:.3f} to {fit.slope + tstar * fit.stderr:.3f}")
print(f"t = {fit.slope / fit.stderr:.2f} with {dof} degrees of freedom, p-value {fit.pvalue:.4f}")
print(f"R^2 = {fit.rvalue**2:.2f}")
```

With 30 years, the slope is $-0.233 \pm 0.070$ days per year, and the 95% interval runs from $-0.376$ to $-0.089$. It does not contain zero, and the p-value is $0.0025$. The interval does contain the true value $-0.15$. Yet $R^2 = 0.28$: the trend accounts for only about a quarter of the year-to-year scatter. Move the slider down to 10 or 15 years. The noise is the same, but the interval widens until it contains zero, and the p-value rises.

**Check it by simulation.** The p-value rests on assumptions about the errors. A **permutation test** needs fewer. If the bloom date did not depend on the year, then every way of matching the dates to the years would be equally likely. So shuffle the dates many times, refit, and count how often a shuffled slope is at least as steep as the real one. The fraction is a p-value computed by simulation instead of from a formula.

```{.python .live}
shuffled = np.array([np.polyfit(years, rng.permutation(bloom), 1)[0] for _ in range(10_000)])
print(f"permutation p-value: {np.mean(np.abs(shuffled) >= abs(fit.slope)):.4f}")
print(f"t-test p-value:      {fit.pvalue:.4f}")
plt.figure()
plt.hist(shuffled, bins=50, color="0.7")
plt.axvline(fit.slope, color="C3", label="observed slope")
plt.xlabel("slope of shuffled data (days per year)"); plt.ylabel("count")
plt.legend(); plt.tight_layout(); plt.show()
```

The permutation test gives a p-value of about $0.002$, close to the $t$ test's $0.0025$. Two methods built on different assumptions agree, which is the same kind of check as comparing a formula with a simulation earlier in this section.

::: {.callout .warning title="What a test cannot tell you"}
A small p-value says that a trend is unlikely to be noise. It does not say that the trend is large, that a straight line is the right model, or what causes it. Plot the residuals, and ask whether the model makes sense. Running many tests and reporting only the ones with small p-values makes "significant" results appear by chance.
:::

::: {.callout .quiz title="Check yourself"}
1. In the hand example above, the residuals add to zero. Would they for the model $y \approx c_1 x$, with no constant term? What do the normal equations guarantee instead?
2. You fit $y \approx c_0 + c_1x + c_2(2x + 1)$. What does [[thm:fit-normal]] say about the coefficients, and about the fitted values?
3. Why can adding a basis function never increase the sum of squared residuals on the data used in the fit?
4. A straight line fitted to 6 points has slope $2.0$ with standard error $0.5$. The 97.5th percentile of the $t$ distribution with 4 degrees of freedom is $2.776$. Give the 95% interval for the slope. Is the trend significant at the 0.05 level?
5. A different fit gives a p-value of $0.3$ for its slope. Does that show that the slope is zero?

<details><summary>Answers</summary>

1. Not in general. With one column $\mathbf x$, the normal equation is $\mathbf x^{\mathsf T}\mathbf r = 0$, that is, $\sum_i x_i r_i = 0$. The residuals add to zero when a column of ones is among the columns of $A$.
2. The third column equals the first plus twice the second, so the columns are dependent. A minimizer exists but is not unique: infinitely many coefficient vectors give the same, smallest, residual. The fitted values $A\hat{\mathbf c}$ are the same for all of them.
3. The larger model contains the smaller one: set the new coefficient to zero. A minimum over a larger set cannot be larger. This is why, in the forecasting example below, the error on the fitted data never rises as the degree rises.
4. There are $6 - 2 = 4$ degrees of freedom, so the interval is $2.0 \pm 2.776 \cdot 0.5 = 2.0 \pm 1.39$, from $0.61$ to $3.39$. It does not contain zero, so the p-value is below $0.05$ and the trend is significant at that level.
5. No. It says only that data like these would be common if the slope were zero. The slope may be small, or the data too few or too noisy to detect it. The 95% interval, which contains zero here, shows which slopes are still possible.

</details>
:::

## Model-driven and data-driven: forecasting {#forecast}

Now a harder question. Using the censuses from 1910 to 1990 only, predict 2000, 2010 and 2020. Compare three choices:

- **Data-driven, flexible:** a polynomial of high degree
- **Data-driven, simple:** a parabola
- **Model-driven:** exponential growth $P = P_0 e^{a s}$, with $s = (t - 1910)/10$ in decades and $a$ the growth rate per decade. Taking logarithms makes it linear: $\ln P = \ln P_0 + a s$

```{.python .live}
degree = 6   #@ slider 1 8 1
s = (year - 1910) / 10                # decades since 1910: small numbers keep the fit accurate
train = year <= 1990
ss = np.linspace(0, 11.5, 300)

flexible = np.polyfit(s[train], pop[train], degree)
parabola = np.polyfit(s[train], pop[train], 2)
rate, lnP0 = np.polyfit(s[train], np.log(pop[train]), 1)
models = {f"degree {degree}": lambda u: np.polyval(flexible, u),
          "parabola": lambda u: np.polyval(parabola, u),
          "exponential": lambda u: np.exp(lnP0 + rate * u)}

plt.figure()
plt.plot(year[train], pop[train], "ko", label="used in the fit")
plt.plot(year[~train], pop[~train], "ko", mfc="none", label="held back")
for name, g in models.items():
    plt.plot(1910 + 10 * ss, g(ss), label=name)
plt.ylim(50, 450); plt.xlabel("year"); plt.ylabel("population (millions)")
plt.legend(); plt.tight_layout(); plt.show()

print("model           RMS error, used   RMS error, held back")
for name, g in models.items():
    e = g(s) - pop
    print(f"{name:14s} {np.sqrt(np.mean(e[train]**2)):12.2f} {np.sqrt(np.mean(e[~train]**2)):18.2f}")
```

Raise the degree and watch the two columns. The error on the data used never rises. The error on the held-back data is smallest near degree 2, jumps up and down over the next few degrees, and is enormous from degree 6 on. Fitting noise and detail that do not carry over is called **overfitting**.

![Error against polynomial degree for noisy data, averaged over 400 simulated experiments. The error on the fitted points keeps falling. The error on new points falls, then rises.](fig:overfitting)

Notice also that the exponential model is not the winner. Its assumption, a constant growth rate, is false for this century of data. A model-driven method is only as good as its mechanism, and the held-back data are what reveal that.

::: {.callout .warning title="Extrapolation"}
Inside the range of the data, several different curves can all be good. Outside it, they disagree, and nothing in the data says which one is right. Only a model you trust, or new data, can.
:::

::: {.callout .next title="Where this leads"}
Interpolation is the first step of approximation theory, which asks how well, and how cheaply, a function can be approximated. For smooth functions, interpolants at Chebyshev points are close to the best possible polynomial approximation, and L. N. Trefethen's *Approximation Theory and Approximation Practice* (SIAM, 2013) is a readable account. C. de Boor's *A Practical Guide to Splines* (Springer, revised edition 2001) is the standard reference on splines. Least squares returns in [Chapter 6](06-eigen.html), which solves it stably with QR and the SVD, and in [Chapter 7](07-optimization.html), for models that are nonlinear in their parameters. In statistics, the Gauss–Markov theorem says that when the errors have mean zero, equal variances and no correlation, least squares gives the smallest variance among all linear unbiased estimates of the coefficients.
:::

## Summary

| Situation | Use |
|:---|:---|
| Accurate values, need numbers in between | cubic spline |
| You choose where to sample a smooth function | polynomial at Chebyshev points |
| Noisy data, model linear in its coefficients | linear least squares |
| Noisy data, model nonlinear in its parameters | [Chapter 7](07-optimization.html) |
| Is a fitted trend real? | $t$ interval and p-value; check with a permutation test |

**References and further reading** (optional; full details in [Appendix C.5](L-references.html)): [Brown](L-references.html#brown), Ch. 12; [Stanescu and Lee](L-references.html#stanescu), Ch. 6; [Mitsotakis](L-references.html#mitsotakis), Ch. 6; [Kutz](L-references.html#kutz), 4.1–4.3. Hermite interpolation ([Mitsotakis](L-references.html#mitsotakis), 6.3) and bilinear interpolation ([Brown](L-references.html#brown), 12.8) are optional.

## Practice problems {#practice}

These problems are similar in scope to exam questions: about 10–15 minutes each, by hand with a calculator, without a computer. A solution is hidden under each one.

**Problem 1 (Geology: temperature in a borehole).** Temperatures measured down a borehole (hypothetical data):

| depth $z$ (hundreds of m) | 0 | 1 | 2 | 3 |
|:--|:--|:--|:--|:--|
| temperature $T$ (°C) | 12.1 | 14.8 | 17.9 | 20.6 |

(a) Fit $T \approx c_0 + c_1 z$ by least squares, using [[eq:line-fit]].

(b) Using the fit from (a), what is the geothermal gradient in °C per km?

(c) Compute the residuals of the fit from (a), and check that they add to zero.

(d) Prove that the residuals of *every* least-squares fit whose basis includes the constant function 1 add to zero.

(e) For a straight line, show that $[(A^{\mathsf T}A)^{-1}]_{22} = 1/\sum_i (z_i - \bar z)^2$. *Hint:* use the $2 \times 2$ inverse formula and the identity $m\sum z_i^2 - (\sum z_i)^2 = m\sum (z_i - \bar z)^2$.

(f) Using (e) and [[eq:covariance]], with $\sigma^2$ estimated by $S/(m - p)$, find the standard error of the slope.

<details><summary>Solution</summary>

(a) $\bar z = 1.5$ and $\bar T = 65.4/4 = 16.35$. The deviations of $T$ are $-4.25, -1.55, 1.55, 4.25$, so $\sum (z_i - \bar z)(T_i - \bar T) = 6.375 + 0.775 + 0.775 + 6.375 = 14.3$, and $\sum (z_i - \bar z)^2 = 5$. Then $c_1 = 2.86$ °C per 100 m, and $c_0 = 16.35 - 2.86 \cdot 1.5 = 12.06$ °C.

(b) The gradient is $28.6$ °C per km.

(c) The fitted values are $12.06, 14.92, 17.78, 20.64$, so the residuals are $0.04, -0.12, 0.12, -0.04$, which add to 0.

(d) In general, if the first column of $A$ is all ones, the first row of the normal equations $A^{\mathsf T}\mathbf r = \mathbf 0$ ([[thm:fit-normal]]) reads $\sum_i r_i = 0$.

(e) $A^{\mathsf T}A = \begin{pmatrix} m & \sum z_i \\ \sum z_i & \sum z_i^2 \end{pmatrix}$, whose determinant is $m\sum z_i^2 - (\sum z_i)^2 = m\sum (z_i - \bar z)^2$. The $(2,2)$ entry of the inverse is $m$ divided by the determinant, which is $1/\sum (z_i - \bar z)^2$.

(f) Here $S = 0.0016 + 0.0144 + 0.0144 + 0.0016 = 0.032$, so $\hat\sigma^2 = 0.032/(4 - 2) = 0.016$ and the standard error is $\sqrt{0.016/5} \approx 0.057$ °C per 100 m. The gradient is $28.6 \pm 0.6$ °C per km (plus or minus one standard error; a 95% interval would use $t^* = 4.30$ for 2 degrees of freedom, [[eq:t-interval]]).

</details>

**Problem 2 (Chemistry: an Arrhenius fit).** The rate constant of a reaction was measured at three temperatures (hypothetical data):

| $T$ (K) | 333.3 | 312.5 | 294.1 |
|:--|:--|:--|:--|
| $x = 1000/T$ ($10^{-3}$ K$^{-1}$) | 3.0 | 3.2 | 3.4 |
| $\ln k$, with $k$ in 1/s | $-2.10$ | $-3.31$ | $-4.50$ |

The Arrhenius law is $k = A\,e^{-E_a/(RT)}$ with $R = 8.314$ J/(mol·K).

(a) Show that taking logarithms gives a model that is linear in its coefficients.

(b) Name the basis functions and the coefficients of the model in (a).

(c) Fit a line to $\ln k$ against $x$ by hand.

(d) Using the slope from (c), find $E_a$ in kJ/mol.

(e) A student wrote the code below. It runs without an error and prints `Ea = 2315 J/mol`.

```python
T = np.array([333.3, 312.5, 294.1])          # K
k = np.array([0.1225, 0.03652, 0.01111])     # 1/s
slope, intercept = np.polyfit(1 / T, k, 1)
print(f"Ea = {-slope * 8.314:.0f} J/mol")
```

Read the code and find the bug.

(f) Write the corrected line.

<details><summary>Solution</summary>

(a) $\ln k = \ln A - \dfrac{E_a}{R}\cdot\dfrac1T$. The model is linear in $\ln A$ and $-E_a/R$, although it is not linear in $A$.

(b) The basis functions are $1$ and $1/T$, and the coefficients are $\ln A$ and $-E_a/R$.

(c) $\bar x = 3.2$ and $\overline{\ln k} = -9.91/3 = -3.3033$. Then
$$
\begin{aligned} \sum (x_i - \bar x)(\ln k_i - \overline{\ln k}) &= (-0.2)(1.2033) + 0 + (0.2)(-1.1967) \\ &= -0.48 \end{aligned}
$$
and $\sum (x_i - \bar x)^2 = 0.08$, so the slope is $-6.0$. (The intercept is $\ln A = -3.3033 + 6.0 \cdot 3.2 = 15.90$, so $A \approx 8\times10^6$ 1/s.)

(d) Since $x = 1000/T$, the slope is $-E_a/(1000R)$, so $E_a = 6000 \cdot 8.314 \approx 49.9$ kJ/mol.

(e) The code fits $k$ itself against $1/T$, but only $\ln k$ is linear in $1/T$.

(f) The corrected line is

```python
slope, intercept = np.polyfit(1 / T, np.log(k), 1)
```

and then the code prints `Ea = 49901 J/mol`, which agrees with (d). (The order of `slope, intercept` is right: `np.polyfit` returns the highest power first.)

</details>

**Problem 3 (Neuroscience: a firing-rate curve).** A neuron's firing rate was measured at four injected currents (hypothetical data):

| current $I$ (nA) | 0.2 | 0.4 | 0.6 | 0.8 |
|:--|:--|:--|:--|:--|
| rate $r$ (Hz) | 4 | 18 | 26 | 31 |

(a) Using the first three points, build the divided-difference table.

(b) Using the table from (a), write the interpolating polynomial $p_2$ in Newton's form [[eq:newton-form]].

(c) Use $p_2$ to estimate the rate at 0.5 nA.

(d) Add the fourth point. Compute the one new coefficient without redoing the table of (a).

(e) Use the cubic $p_3$ from (d) to estimate the rate at 0.5 nA.

(f) The cubic $p_3$ gives $p_3(1.2) = 44$ Hz, while $p_2(1.2) = 14$ Hz. Explain why the two agree well at 0.5 nA and badly at 1.2 nA.

(g) Would you trust either value at 1.2 nA?

<details><summary>Solution</summary>

(a) First differences: $(18 - 4)/0.2 = 70$ and $(26 - 18)/0.2 = 40$. Second difference: $(40 - 70)/0.4 = -75$.

(b) $p_2(I) = 4 + 70(I - 0.2) - 75(I - 0.2)(I - 0.4)$.

(c) $p_2(0.5) = 4 + 21 - 75(0.3)(0.1) = 22.75$ Hz.

(d) The new first difference is $(31 - 26)/0.2 = 25$, the new second difference $(25 - 40)/0.4 = -37.5$, and the new third difference $\bigl(-37.5 - (-75)\bigr)/0.6 = 62.5$. So $p_3(I) = p_2(I) + 62.5(I - 0.2)(I - 0.4)(I - 0.6)$.

(e) $p_3(0.5) = 22.75 + 62.5(0.3)(0.1)(-0.1) = 22.5625$ Hz.

(f) The two differ by $62.5\,(I - 0.2)(I - 0.4)(I - 0.6)$. At 0.5 nA the product is $-0.003$, so they differ by $0.19$ Hz. At 1.2 nA it is $(1.0)(0.8)(0.6) = 0.48$, so they differ by 30 Hz. Outside the nodes the product in [[eq:interp-error]] grows quickly, and the interval for $\xi$ grows with it.

(g) Neither value should be trusted: 1.2 nA is an extrapolation, and nothing in four points says how the curve behaves beyond them.

</details>

**Problem 4 (Astronomy: interpolating an almanac).** In a simple model, the Sun's declination in degrees on day $t$ of the year is $\delta(t) = 23.44\sin\big(2\pi(t - 80)/365.25\big)$. An almanac lists $\delta$ once a day, and a reader interpolates between the entries.

(a) From [[thm:fit-interp-error]] with $n = 1$, prove that linear interpolation between neighbors $h$ apart has error at most $\tfrac{h^2}{8}\max|f''|$ between them.

(b) Bound the error of linear interpolation in the daily table, in degrees and in arcseconds (1° = 3600″).

(c) A cheaper table lists $\delta$ every 5 days. Bound the error of linear interpolation in it.

(d) Show that $|(t + h)\,t\,(t - h)| \le \tfrac{2h^3}{3\sqrt3}$ for $|t| \le h$.

(e) Use (d) to bound the error of quadratic interpolation through three consecutive entries of the 5-day table.

<details><summary>Solution</summary>

(a) With nodes $x_0$ and $x_1 = x_0 + h$ and $x$ between them, $f(x) - p(x) = \tfrac12 f''(\xi)(x - x_0)(x - x_1)$. The product $|(x - x_0)(x - x_1)|$ is largest at the midpoint, where it equals $h^2/4$. So the error is at most $\tfrac12 \cdot \tfrac{h^2}{4}\max|f''| = \tfrac{h^2}{8}\max|f''|$.

(b) With $\nu = 2\pi/365.25 = 0.01720$ per day, $|\delta''| \le 23.44\,\nu^2 = 6.94\times10^{-3}$ degrees per day squared. With $h = 1$ day, the bound is $6.94\times10^{-3}/8 = 8.7\times10^{-4}$ degrees, about 3.1″.

(c) Linear, $h = 5$: the bound is 25 times larger, $0.022$ degrees, about 78″.

(d) Put the middle node at $t = 0$. The function $q(t) = t(t^2 - h^2)$ is zero at $t = 0, \pm h$, and $q'(t) = 3t^2 - h^2 = 0$ at $t = \pm h/\sqrt3$, where $|q| = \tfrac{h}{\sqrt3}\cdot\tfrac{2h^2}{3} = \tfrac{2h^3}{3\sqrt3}$.

(e) For $h = 5$ the bound of (d) is $48.1$. With $|\delta'''| \le 23.44\,\nu^3 = 1.19\times10^{-4}$, the bound is $\tfrac{1.19\times10^{-4}}{6}\cdot 48.1 = 9.6\times10^{-4}$ degrees, about 3.4″. Quadratic interpolation in the 5-day table is about as accurate as linear interpolation in the daily one.

</details>

**Problem 5 (Biology: choosing a model for growth data).** The optical density of a bacterial culture is read every hour (hypothetical data). The code below fits polynomials of several degrees. For each degree it prints the RMS error on the fitted data and the leave-one-out RMS error; its output follows the code.

```python
t = np.arange(0, 12.5, 1.0)                        # hours
od = np.array([0.05, 0.12, 0.16, 0.18, 0.28, 0.40, 0.58,
               0.71, 0.87, 0.90, 1.09, 1.09, 1.16])
s = t / 12                                         # rescaled time, in [0, 1]

print("degree   RMS on fitted data   leave-one-out RMS")
for deg in [1, 2, 3, 4, 6, 8, 10]:
    fit_rms = np.sqrt(np.mean((np.polyval(np.polyfit(s, od, deg), s) - od)**2))
    e = []
    for i in range(len(s)):
        keep = np.arange(len(s)) != i
        c = np.polyfit(s[keep], od[keep], deg)
        e.append(od[i] - np.polyval(c, s[i]))
    print(f"{deg:4d} {fit_rms:16.3f} {np.sqrt(np.mean(np.square(e))):18.3f}")
```

```
degree   RMS on fitted data   leave-one-out RMS
   1            0.064              0.076
   2            0.061              0.086
   3            0.031              0.051
   4            0.031              0.073
   6            0.023              0.083
   8            0.021              0.586
  10            0.012              3.735
```

(a) Why can the middle column never increase as the degree rises?

(b) What would the middle column be for degree 12, and why?

(c) Which degree would you choose?

(d) Why does the last column grow so much at degrees 8 and 10?

(e) Why are the first and last points special in the leave-one-out loop?

(f) Cultures like this often follow logistic growth. Name one advantage of fitting a logistic curve over the polynomial you chose in (c).

<details><summary>Solution</summary>

(a) A polynomial of degree $d$ is also a polynomial of degree $d + 1$, with a zero leading coefficient, so the minimum over the larger set cannot be larger.

(b) With 13 points at distinct times, degree 12 passes through every point ([[thm:fit-interp-unique]]), so the RMS on the fitted data would be 0, up to rounding.

(c) Degree 3, which has the smallest leave-one-out error, 0.051.

(d) At high degree the polynomial follows the noise, and between and beyond the remaining points it oscillates, so its predictions at the left-out points are poor. This is overfitting.

(e) Leaving out the first or the last point makes its prediction an *extrapolation*, where polynomials are least reliable (the product in [[eq:interp-error]] is largest there).

(f) A logistic curve has three parameters with a meaning (initial density, growth rate and carrying capacity), and it levels off beyond the data, while a cubic eventually turns away. It is nonlinear in its parameters, so it needs the methods of [Chapter 7](07-optimization.html).

</details>

**Problem 6 (Engineering: a drafting spline).** A thin flexible strip is pinned at the points $(0, 0)$, $(1, 0.1)$ and $(2, 0)$, in meters (a hypothetical setup). Model its shape by the natural cubic spline through the three points.

(a) Use [[eq:spline-system]] to find $M_1 = S''(1)$.

(b) Use [[eq:spline-piece]] to find $S$ on $[0, 1]$.

(c) Evaluate $S(0.5)$.

(d) Compute $\int_0^2 S''(x)^2\,dx$.

(e) Compute the same integral for the parabola through the three points, and compare it with (d).

(f) Explain the comparison in (e) with [[thm:fit-spline-min]].

<details><summary>Solution</summary>

(a) Here $h_0 = h_1 = 1$ and $M_0 = M_2 = 0$, so $4M_1 = 6\big((0 - 0.1) - (0.1 - 0)\big) = -1.2$, and $M_1 = -0.3$ per meter.

(b) On $[0, 1]$, $S(x) = \dfrac{-0.3\,x^3}{6} + 0\cdot(1 - x) + \Big(0.1 + \dfrac{0.3}{6}\Big)x = -0.05x^3 + 0.15x$. (Check: $S(1) = 0.1$, and $S'(1) = 0$, as symmetry requires.)

(c) $S(0.5) = -0.00625 + 0.075 = 0.06875$ m.

(d) $S''(x) = -0.3x$ on $[0, 1]$, and the right half is the mirror image, so $\int_0^2 (S'')^2\,dx = 2\int_0^1 0.09x^2\,dx = 0.06$.

(e) The parabola is $y = 0.2x - 0.1x^2$, with $y'' = -0.2$, so its integral is $0.04 \cdot 2 = 0.08$, larger than the spline's $0.06$.

(f) The parabola is twice continuously differentiable and passes through the three points, so the theorem says its integral is at least that of the spline, and here it is strictly larger.

</details>

**Problem 7 (Physics: a spring constant).** A spring is stretched by known amounts and the force is measured (hypothetical data):

| stretch $x$ (m) | 0.01 | 0.02 | 0.03 | 0.04 |
|:--|:--|:--|:--|:--|
| force $F$ (N) | 0.52 | 0.98 | 1.53 | 2.01 |

Hooke's law, $F = kx$, has no constant term.

(a) Show that the least-squares estimate is $\hat k = \sum_i x_iF_i \big/ \sum_i x_i^2$ by minimizing $S(k)$.

(b) Show the same formula from the normal equations.

(c) Compute $\hat k$.

(d) Compute the residuals of the fit from (c).

(e) Do the residuals add to zero?

(f) What do the residuals satisfy instead?

(g) Find the standard error of $\hat k$ from [[eq:covariance]], with $p = 1$.

<details><summary>Solution</summary>

(a) $S(k) = \sum_i (F_i - kx_i)^2$ has $S'(k) = -2\sum_i x_i(F_i - kx_i) = 0$ when $k\sum x_i^2 = \sum x_iF_i$. Since $S'' = 2\sum x_i^2 > 0$, it is a minimum.

(b) With the single column $A = \mathbf x$, the normal equations $\mathbf x^{\mathsf T}\mathbf x\,k = \mathbf x^{\mathsf T}\mathbf F$ say the same.

(c) $\sum x_iF_i = 0.0052 + 0.0196 + 0.0459 + 0.0804 = 0.1511$ and $\sum x_i^2 = 0.0030$, so $\hat k = 50.37$ N/m.

(d) The residuals are $0.0163, -0.0273, 0.0190, -0.0047$ N.

(e) They add to $0.0033$, not zero, because there is no constant column.

(f) Instead $\sum x_ir_i = 0$.

(g) $S = 0.001397$, so $\hat\sigma^2 = S/(4 - 1) = 4.66\times10^{-4}$ and $\hat\sigma = 0.0216$ N. With one column, $(A^{\mathsf T}A)^{-1} = 1/\sum x_i^2$, so the standard error is $\hat\sigma/\sqrt{0.003} \approx 0.39$ N/m. So $k = 50.4 \pm 0.4$ N/m.

</details>

**Problem 8 (Ecology: is a lake warming?).** The mean July surface temperature of a lake was recorded in five consecutive years (hypothetical data). The years are coded $x = -2, -1, 0, 1, 2$, so that $\bar x = 0$ and $\sum_i x_i^2 = 10$.

| year $x$ | $-2$ | $-1$ | $0$ | $1$ | $2$ |
|:--|:--|:--|:--|:--|:--|
| temperature $y$ (°C) | 20.9 | 21.0 | 21.5 | 21.3 | 21.8 |

Fit $y \approx c_0 + c_1x$ by least squares. The 97.5th percentile of the $t$ distribution with 3 degrees of freedom is $3.182$.

(a) Find $c_0$ and $c_1$ with [[eq:line-fit]].

(b) Compute the residuals and their sum of squares $S$.

(c) Find the standard error of the slope. Use $\hat\sigma^2 = S/(m - p)$ and $[(A^{\mathsf T}A)^{-1}]_{22} = 1/\sum_i(x_i - \bar x)^2$ (Problem 1 shows this).

(d) Give the 95% interval [[eq:t-interval]] for the slope.

(e) Is the warming trend significant at the 0.05 level? Answer from your interval.

(f) A permutation test tried all $5! = 120$ orderings of the five temperatures, and 6 of them gave a slope at least $0.21$ in size. What p-value does the test give?

(g) Explain why no permutation test on these five years can give a p-value below $2/120$.

<details><summary>Solution</summary>

(a) $\bar y = 106.5/5 = 21.3$, and $\sum_i x_iy_i = -41.8 - 21.0 + 0 + 21.3 + 43.6 = 2.1$. Since $\bar x = 0$, $c_1 = 2.1/10 = 0.21$ °C per year and $c_0 = \bar y = 21.3$ °C.

(b) The fitted values are $20.88, 21.09, 21.30, 21.51, 21.72$, so the residuals are $0.02, -0.09, 0.20, -0.21, 0.08$ (they add to zero). Then $S = 0.0004 + 0.0081 + 0.0400 + 0.0441 + 0.0064 = 0.099$.

(c) $\hat\sigma^2 = 0.099/(5 - 2) = 0.033$, so $\mathrm{se}_1 = \sqrt{0.033/10} \approx 0.0574$ °C per year.

(d) $0.21 \pm 3.182 \cdot 0.0574 = 0.21 \pm 0.183$, from about $0.027$ to $0.393$ °C per year.

(e) Yes. The interval does not contain zero, so the p-value is below $0.05$. (In fact $t = 0.21/0.0574 \approx 3.66$, and $p \approx 0.035$.) The interval is wide, though: five years say only that the warming is somewhere between about $0.03$ and $0.4$ °C per year.

(f) $p = 6/120 = 0.05$. It is a little larger than the $t$ test's $0.035$; with so few points, the two methods can differ, and the evidence is best called borderline.

(g) The observed ordering gives slope $0.21$, and the reversed ordering gives $-0.21$. Both are at least $0.21$ in size, so at least 2 of the 120 orderings always count.

</details>

**Problem 9 (Food science: a D-value from a survival curve).** A milk sample with bacteria was held at a fixed temperature, and the surviving bacteria were counted every 5 seconds (hypothetical data). If each second kills the same fraction of the cells, then $\log_{10} N$ falls on a straight line in $t$. The **D-value** is the time for a tenfold drop, so the slope of that line is $-1/D$.

| time $t$ (s) | 0 | 5 | 10 | 15 | 20 |
|:--|:--|:--|:--|:--|:--|
| $\log_{10} N$ ($N$ in cells/mL) | 6.0 | 5.2 | 4.3 | 3.6 | 2.9 |

(a) Explain why "the same fraction killed each second" makes $\log_{10} N$, rather than $N$, linear in $t$.

(b) Find the slope $c_1$ of the least-squares line with [[eq:line-fit]].

(c) Find the D-value.

(d) Find the residuals of the fit.

(e) How long a hold gives a 5-log (a $10^5$-fold) reduction?

(f) A process designer wants a 12-log reduction. Explain why extrapolating this line from 3 logs to 12 logs is risky.

<details><summary>Solution</summary>

(a) If a fraction $q$ survives each second, then $N(t) = N_0q^t$, which is exponential in $t$. Taking logarithms, $\log_{10}N = \log_{10}N_0 + t\log_{10}q$, which is a straight line in $t$.

(b) $\bar t = 10$ and $\bar y = 22.0/5 = 4.4$. The deviations are $t_i - \bar t = -10, -5, 0, 5, 10$ and $y_i - \bar y = 1.6, 0.8, -0.1, -0.8, -1.5$. So $\sum(t_i - \bar t)(y_i - \bar y) = -16 - 4 + 0 - 4 - 15 = -39$, $\sum(t_i - \bar t)^2 = 250$, and $c_1 = -39/250 = -0.156$ per second.

(c) $D = -1/c_1 = 1/0.156 \approx 6.4$ s.

(d) $c_0 = 4.4 + 0.156 \times 10 = 5.96$. The fitted values are $5.96, 5.18, 4.40, 3.62, 2.84$, so the residuals are $0.04, 0.02, -0.10, -0.02, 0.06$.

(e) $5D \approx 32$ s.

(f) The data cover only about 3 logs, from $10^6$ down to $10^3$ cells/mL. Nothing in them shows whether the line stays straight beyond that: survival curves often bend ("tail") when a small, more resistant group of cells is left, and then the true time for 12 logs is longer than the line predicts. Extrapolating four times past the data is a guess.

</details>

## Assignment 3 {#assignment}

The assignment for this chapter is on its own page: **[Assignment 3](assignment-3.html)**.

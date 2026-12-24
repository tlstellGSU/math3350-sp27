---
title: "Calculus of One Variable"
---

::: {.callout .objectives title="After this appendix you can"}
- State the intermediate value, mean value and Taylor theorems with their hypotheses, and say which numerical method relies on each.
- Bound the error of a Taylor polynomial, and use big-O notation correctly.
- Use the contraction mapping theorem to show that a function has one fixed point and that iteration finds it.
- Use the fundamental theorem of calculus and the mean value theorem for integrals to derive quadrature errors.
- Decide whether a series converges, and bound the error of stopping it early.
:::

This appendix collects the results from Calculus I and II that the course uses, with the hypotheses stated in full. Numerical methods are built on these theorems, and they fail exactly when a hypothesis fails. Most arguments are in collapsible boxes, labeled **Proof** when they are complete and **Proof sketch** when a detail is left out. You can skip them on a first reading. A good free textbook for more is *Calculus, Volumes 1 and 2* from OpenStax.

```{.python .live .setup}
import numpy as np
import matplotlib.pyplot as plt
from math import factorial
```

## Limits and continuity {#limits}

A function $f$ is **continuous** at $c$ if $f(x) \to f(c)$ as $x \to c$. It is continuous on an interval if it is continuous at every point of it. Sums, products, quotients (where the denominator is not zero) and compositions of continuous functions are continuous, and so are polynomials, $e^x$, $\sin x$, $\cos x$, and $\ln x$ for $x > 0$.

::: {.callout .note title="Intermediate value theorem"}
If $f$ is continuous on $[a, b]$ and $y$ lies between $f(a)$ and $f(b)$, then $f(c) = y$ for some $c$ in $[a, b]$. In particular, if $f(a)$ and $f(b)$ have opposite signs, then $f$ has a root in $(a, b)$.
:::

This theorem is why bisection works ([Algorithm [[alg:bisection]]](02-roots.html#bisection)). It needs **continuity**. The function $f(x) = 1/x$ on $[-1, 2]$ has $f(-1) = -1$ and $f(2) = \tfrac12$, but no root. Bisection on it closes in on the discontinuity at $0$, where $f$ blows up, and reports it as a root (about $-2\times10^{-13}$). So check $|f|$ at the answer.

The theorem says a root exists, not how many. If $f(a)f(b) > 0$, there may still be an even number of roots between them.

## The derivative {#derivative}

The **derivative** is the limit of difference quotients,

$$ f'(x) = \lim_{h \to 0} \frac{f(x + h) - f(x)}{h}. $$ {#eq:derivative}

Numerical differentiation ([Chapter 4](04-calculus.html#derivatives)) stops before the limit, with a small but finite $h$. The tangent line $f(x) + f'(x)\,h$ is the best linear approximation of $f(x+h)$ near $h = 0$. Newton's method ([[eq:newton]]) replaces $f$ by exactly this line and solves for its root.

::: {.callout .note title="Mean value theorem"}
If $f$ is continuous on $[a, b]$ and differentiable on $(a, b)$, then
$$ f(b) - f(a) = f'(\xi)\,(b - a) \quad \text{for some } \xi \text{ in } (a, b). $$
:::

In words, some tangent is parallel to the chord. The point $\xi$ exists, but the theorem does not say where it is. Numerical analysis uses the theorem to *bound* errors: if $|f'| \le L$ on the interval, then $|f(b) - f(a)| \le L\,|b - a|$. A function with that property is called **Lipschitz** with constant $L$.

![The mean value theorem for $f(x) = x^3 - x$ on $[0, 2]$. The chord (dashed) has slope $3$. The tangent at $\xi = 2/\sqrt3 \approx 1.155$ has the same slope.](fig:mvt)

The fixed-point error [[eq:fp-error]] in Chapter 2 is the mean value theorem applied to $g$ between $x_n$ and the root.

## Taylor's theorem {#taylor}

A polynomial that matches $f$ and its first $n$ derivatives at $a$ is the **Taylor polynomial** of degree $n$:

$$ p_n(x) = \sum_{k=0}^{n} \frac{f^{(k)}(a)}{k!}\,(x - a)^k. $$ {#eq:taylor-poly}

::: {.callout .note title="Taylor's theorem, with the Lagrange remainder"}
Suppose $f$ has $n + 1$ derivatives on an open interval that contains $a$ and $x$. Then
$$ f(x) = p_n(x) + \frac{f^{(n+1)}(\xi)}{(n+1)!}\,(x - a)^{n+1} \quad \text{for some } \xi \text{ between } a \text{ and } x. $$
:::

The case $n = 0$ is the mean value theorem. The remainder looks like the next term of the series, except that the derivative is taken at an unknown point $\xi$. So if $|f^{(n+1)}| \le M$ between $a$ and $x$,

$$ |f(x) - p_n(x)| \le \frac{M}{(n+1)!}\,|x - a|^{n+1}. $$ {#eq:taylor-bound}

<details class="proof"><summary>Proof sketch</summary>

Fix $x \ne a$, and choose the number $K$ so that $F(t) = f(t) - p_n(t) - K(t - a)^{n+1}$ vanishes at $t = x$. Here $p_n$ is the Taylor polynomial about $a$, so $F$ and its first $n$ derivatives vanish at $t = a$. By the mean value theorem (Rolle's case), $F'$ vanishes somewhere between $a$ and $x$. Then $F''$ vanishes between $a$ and that point, and so on, until $F^{(n+1)}(\xi) = 0$ for some $\xi$. Since $p_n$ has degree $n$, $F^{(n+1)}(\xi) = f^{(n+1)}(\xi) - (n+1)!\,K = 0$, which gives the formula for $K$.

</details>

**Example.** Approximate $e^{0.5}$ with $p_3$ about $a = 0$: $1 + 0.5 + 0.125 + 0.0208\overline{3} = 1.6458\overline{3}$. The remainder is $e^\xi (0.5)^4 / 24$ with $0 < \xi < 0.5$, so the error lies between $0.0625/24 \approx 0.00260$ and $e^{0.5}\cdot 0.0625/24 \approx 0.00429$. The true error is $e^{0.5} - 1.6458\overline{3} \approx 0.00289$, inside the bounds.

![Taylor polynomials of $\cos x$ about $0$, of degree $0, 2, 4, \ldots, 12$. Step through them. Each step adds one more nonzero term, and the polynomial stays close to $\cos x$ over a wider interval. Far from $0$, every polynomial eventually leaves the curve, which is why the error bound grows with $|x - a|$.](anim:taylor)

```{.python .live}
n = 4   #@ slider 0 12 2
x = 2.0
p = sum((-1)**k * x**(2*k) / factorial(2*k) for k in range(n // 2 + 1))   # cos x up to degree n
bound = x**(n + 2) / factorial(n + 2)    # |derivatives of cos| <= 1; the next nonzero term has degree n+2
print(f"degree {n}: p = {p:.10f}   cos x = {np.cos(x):.10f}")
print(f"error {abs(p - np.cos(x)):.2e}  <=  bound {bound:.2e}")
```

(The slider takes even degrees only. For $\cos x$ the coefficient of degree $n + 1$ is then zero, so $p_n = p_{n+1}$, and Taylor's theorem for $p_{n+1}$ gives a remainder of degree $n + 2$. That is why the bound uses $n + 2$. For an odd $n$ it would be wrong.)

### Where Taylor's theorem appears

| Use | Chapter |
|:---|:---|
| Finite-difference errors, from $f(x \pm h)$ | [[eq:taylor-pair]] |
| Newton's method converges quadratically | [[eq:newton-error]] |
| The midpoint and trapezoid errors | [[eq:midpoint-error]] |
| The local error of Euler's method | [[eq:euler-local]] |
| Interpolation error, a relative of the remainder | [[eq:interp-error]] |
| The quadratic model of optimization, in several variables | [[eq:quadratic-model]] and [Appendix A.2](B-multivariable.html#taylor) |

### Big-O and little-o notation {#big-o}

We write $E(h) = O(h^p)$ **as $h \to 0$** if there are constants $C$ and $h_0 > 0$ with $|E(h)| \le C h^p$ whenever $0 < h \le h_0$. Taylor's theorem with a bounded derivative gives exactly this: $f(x + h) - f(x) - hf'(x) = O(h^2)$.

The same symbol is used **as $n \to \infty$** for cost: $O(n^3)$ operations means at most $Cn^3$ for large $n$ ([Chapter 1](01-foundations.html#complexity)). The direction of the limit changes the meaning. For errors, a *higher* power of $h$ is better. For cost, a *lower* power of $n$ is better.

To *measure* $p$, double or halve the parameter: if $E \approx Ch^p$, then $E(h)/E(h/2) \approx 2^p$, so $p \approx \log_2\big(E(h)/E(h/2)\big)$. This is how [Chapter 8](08-odes.html#order) measures the order of an ODE method. (For an iteration, the observed order [[eq:observed-order]] compares successive errors instead.)

**Little-o.** Big-O says a quantity is *at most* comparable to $h^p$. Little-o says it is *negligible* compared with $h^p$: we write $E(h) = o(h^p)$ **as $h \to 0$** if
$$ \lim_{h \to 0} \frac{E(h)}{h^p} = 0, $$
that is, for every $c > 0$ there is an $h_0 > 0$ with $|E(h)| \le c\,|h|^p$ whenever $0 < |h| \le h_0$. (When only $h > 0$ makes sense, as for a step size, read this for $0 < h \le h_0$, as in the big-O definition.) The constant in big-O is some fixed $C$; in little-o it can be made as small as we like.

- $o(h^p)$ implies $O(h^p)$, but not the other way: $h^p$ itself is $O(h^p)$ and not $o(h^p)$.
- $O(h^{q})$ with $q > p$ implies $o(h^p)$, since $Ch^q/h^p = Ch^{q-p} \to 0$. The converse fails: $h^p/\ln(1/h)$ is $o(h^p)$ but not $O(h^q)$ for any $q > p$.
- **Differentiability is a little-o statement.** $f$ is differentiable at $x$ exactly when $f(x + h) = f(x) + hf'(x) + o(h)$. If $f''$ is also bounded near $x$, Taylor's theorem improves the remainder to $O(h^2)$, a stronger statement. Here is the same idea numerically: $\sin h - h$ is $o(h^2)$, in fact $-h^3/6 + O(h^5)$.

```{.python .live}
for h in [1e-1, 1e-2, 1e-3]:
    r = np.sin(h) - h
    print(f"h = {h:.0e}:  (sin h - h)/h^2 = {r / h**2:+.2e}  (tends to 0)   (sin h - h)/h^3 = {r / h**3:+.5f}  (tends to -1/6)")
```

As $n \to \infty$ the same symbols compare growth. $n^2 = o(n^3)$, because $n^2/n^3 \to 0$. The cost of Gaussian elimination, $\tfrac23n^3 + O(n^2)$, can be written $\tfrac23 n^3\,(1 + o(1))$: the lower-order terms are a vanishing *fraction* of the total, which is why counting only the leading term is safe for large $n$. Two quantities with $f = g\,(1 + o(1))$ are called **asymptotically equal**, written $f \sim g$.

Little-o also describes speeds of convergence. An iteration converges **superlinearly** when $e_{n+1} = o(e_n)$: the ratio $|e_{n+1}|/|e_n|$ tends to 0, so it eventually beats every linear rate (compare the order of convergence [[eq:order]] in Chapter 2).

## Fixed points and contractions {#contraction}

::: {.callout .note title="Contraction mapping theorem, on an interval"}
Suppose $g$ is differentiable on $[a, b]$, maps $[a, b]$ into itself, and satisfies $|g'(x)| \le L < 1$ there. Then

1. $g$ has exactly one fixed point $r = g(r)$ in $[a, b]$;
2. for every $x_0$ in $[a, b]$, the iteration $x_{n+1} = g(x_n)$ converges to $r$;
3. $|x_n - r| \le L^n\,|x_0 - r|$.
:::

<details class="proof"><summary>Proof</summary>

*Existence:* $h(x) = g(x) - x$ has $h(a) = g(a) - a \ge 0$ and $h(b) = g(b) - b \le 0$, because $g$ maps into $[a, b]$. By the intermediate value theorem, $h$ has a root. *Uniqueness:* if $r$ and $s$ are both fixed points, the mean value theorem gives $|r - s| = |g(r) - g(s)| \le L|r - s|$, which forces $r = s$ since $L < 1$. *Convergence:* every $x_n$ stays in $[a, b]$, and $|x_{n+1} - r| = |g(x_n) - g(r)| \le L\,|x_n - r|$. Repeat $n$ times.

</details>

**Example.** $g(x) = \cos x$ on $[0, 1]$. It maps $[0, 1]$ into $[\cos 1, 1] \approx [0.540, 1]$, and $|g'(x)| = \sin x \le \sin 1 \approx 0.841$. So the iteration converges from any start in $[0, 1]$ to the root $r \approx 0.739085$ of $x - \cos x$. Near $r$ the error shrinks by about $|g'(r)| = \sin r \approx 0.674$ per step, which is the rate in [Chapter 2](02-roots.html#fixed-point-iteration).

The hypotheses matter. Without "into itself", the iterates can leave the interval where $|g'| < 1$. With $|g'(r)| > 1$, small errors grow, and the iteration moves away from $r$ even if it starts close. With $|g'(r)| = 1$ the test says nothing: $g(x) = \sin x$ has $g'(0) = 1$, and its iterates still creep toward $0$, very slowly.

## Integrals {#integrals}

The integral of a continuous $f$ is the limit of Riemann sums. Quadrature rules are carefully chosen Riemann sums with a fixed $n$.

::: {.callout .note title="Fundamental theorem of calculus"}
If $f$ is continuous on $[a, b]$ and $F' = f$ there, then $\displaystyle\int_a^b f(x)\,dx = F(b) - F(a)$. Also, $\dfrac{d}{dx}\displaystyle\int_a^x f(t)\,dt = f(x)$.
:::

The second part turns an initial value problem into an integral equation: $y' = f(t, y)$ with $y(t_0) = y_0$ holds exactly when $y(t) = y_0 + \int_{t_0}^{t} f(s, y(s))\,ds$. Each ODE method of [Chapter 8](08-odes.html) is a quadrature rule for this integral over one step. Euler's method is the left-endpoint rule, and Heun's method is the trapezoid rule.

::: {.callout .note title="Mean value theorem for integrals"}
If $f$ is continuous on $[a, b]$, and $w$ is integrable and does **not change sign** on $[a, b]$, then
$$ \int_a^b f(x)\,w(x)\,dx = f(\eta)\int_a^b w(x)\,dx \quad \text{for some } \eta \text{ in } [a, b]. $$
:::

**The trapezoid error, from these pieces (proof sketch).** On $[a, b]$ with $h = b - a$, let $p$ be the line through $(a, f(a))$ and $(b, f(b))$. The interpolation error [[eq:interp-error]] with $n = 1$ is $f(x) - p(x) = \tfrac12 f''(\xi_x)\,(x - a)(x - b)$. The weight $w(x) = (x - a)(x - b)$ is $\le 0$ on the whole interval, so it does not change sign, and

$$ \begin{aligned} &\int_a^b f\,dx - \frac h2\big(f(a) + f(b)\big) \\ &\qquad = \frac{f''(\eta)}{2}\int_a^b (x - a)(x - b)\,dx = -\frac{h^3}{12}\,f''(\eta). \end{aligned} $$ {#eq:trapezoid-one}

(The sketch assumes that $x \mapsto f''(\xi_x)$ is continuous, which can be proved.) Adding $n$ such panels, each of width $h = (b-a)/n$, gives the composite error $-\tfrac{b-a}{12}h^2 f''(\eta)$ in [Chapter 4](04-calculus.html#integration). The same argument fails for Simpson's rule, whose weight changes sign, and needs a different trick.

**Improper integrals.** $\int_1^\infty x^{-p}\,dx$ converges exactly when $p > 1$, to $1/(p - 1)$. $\int_0^1 x^{-p}\,dx$ converges exactly when $p < 1$. A singular integrand, such as $1/\sqrt{x}$ at $0$, slows standard quadrature down, because the error formulas need bounded derivatives ([Chapter 4](04-calculus.html)).

## Sequences and series {#series}

A series $\sum a_k$ **converges** if its partial sums $s_n = \sum_{k=1}^n a_k$ have a limit. In numerical work, the questions are *whether* it converges and *how fast*. Asking how fast is the same as asking how many terms you need.

| Test | Statement | Error after $n$ terms |
|:---|:---|:---|
| Geometric | $\sum_{k \ge 0} r^k = \dfrac{1}{1 - r}$ when $\lvert r\rvert < 1$; diverges otherwise | $\dfrac{\lvert r\rvert^{n}}{1 - \lvert r\rvert}$, for the terms from $k = n$ on |
| Integral | If $f$ is positive, continuous and decreasing, $\sum f(k)$ and $\int_1^\infty f$ converge together | $\int_{n+1}^\infty f \le \text{tail} \le \int_n^\infty f$ |
| Alternating | If $b_k$ decreases to $0$, $\sum (-1)^k b_k$ converges | $\le b_{n+1}$, the first omitted term |
| Ratio | If $\lvert a_{k+1}/a_k\rvert \to \rho < 1$, the series converges absolutely; if $\rho > 1$, it diverges | like a geometric series with ratio $\rho$ |

The integral test explains the tail [[eq:tail]] in Chapter 1: $\sum_{k > n} 1/k^2$ lies between $1/(n + 1)$ and $1/n$. So $\sum 1/k^2$ converges, but slowly: an error of $10^{-6}$ needs about a million terms. The ratio test is inconclusive when $\rho = 1$, which is exactly the case of these slow series.

```{.python .live}
# Two series and how many terms each needs
n = np.arange(1, 10_001, dtype=float)          # float: powers of n would overflow 32-bit integers
zeta3 = 1.2020569031595943                      # the sum of 1/k^3
tail_true = zeta3 - np.cumsum(1.0 / n**3)
for N in [10, 100, 10_000]:                     # integral test: tail between 1/(2(N+1)^2) and 1/(2N^2)
    print(f"sum 1/k^3, N = {N:>6}: tail {tail_true[N-1]:.3e},  bounds [{1/(2*(N+1)**2):.3e}, {1/(2*N**2):.3e}]")

alt = np.cumsum((-1.0)**(n + 1) / n)                # 1 - 1/2 + 1/3 - ...  = ln 2
for N in [10, 1000]:
    print(f"alternating, N = {N:>5}: error {abs(alt[N-1] - np.log(2)):.3e}  <= 1/(N+1) = {1/(N+1):.3e}")
```

### Taylor series

If the remainder of Taylor's theorem tends to zero as $n \to \infty$, then $f$ equals its **Taylor series** there:

| Function | Series about $0$ | Valid for |
|:---|:---|:---|
| $e^x$ | $\sum_{k\ge0} x^k/k!$ | all $x$ |
| $\sin x$ | $\sum_{k\ge0} (-1)^k x^{2k+1}/(2k+1)!$ | all $x$ |
| $\cos x$ | $\sum_{k\ge0} (-1)^k x^{2k}/(2k)!$ | all $x$ |
| $\dfrac{1}{1 - x}$ | $\sum_{k\ge0} x^k$ | $\lvert x\rvert < 1$ |
| $\ln(1 + x)$ | $\sum_{k\ge1} (-1)^{k+1} x^k/k$ | $-1 < x \le 1$ |

Convergent is not the same as useful. The series for $e^{-20}$ converges, but its terms reach about $4\times10^{7}$ before they shrink, and in floating point the cancellation destroys the answer ([Chapter 1](01-foundations.html#cancellation)). Computing $1/e^{20}$ instead avoids it. A library function such as `np.exp` does better still. It reduces $x$ to a small interval first, then uses a short polynomial there.

```{.python .live}
def exp_series(x, terms=150):
    total, term = 0.0, 1.0
    for k in range(terms):
        total += term
        term *= x / (k + 1)
    return total

x = -20.0
print(f"series for e^x   : {exp_series(x):.6e}")
print(f"1 / series(-x)   : {1 / exp_series(-x):.6e}")
print(f"np.exp           : {np.exp(x):.6e}")
print(f"largest term     : {max(abs(x)**k / factorial(k) for k in range(60)):.3e}")
```

## Practice {#practice}

**1.** Show that $x^3 + x - 1 = 0$ has exactly one real root, and find an interval of width $1/4$ that contains it. (Hint: the intermediate value theorem for existence, the sign of $f'$ for uniqueness.)

<details><summary>Answer</summary>

$f(0) = -1 < 0$ and $f(1) = 1 > 0$, so a root lies in $(0, 1)$ by the intermediate value theorem. $f'(x) = 3x^2 + 1 > 0$, so $f$ is increasing and has only one root. $f(0.5) = -0.375$ and $f(0.75) = 0.171875$, so the root is in $[0.5, 0.75]$. (It is $r \approx 0.6823$.)
</details>

**2.** How large must $n$ be for the Taylor polynomial of $e^x$ about $0$ to approximate $e^1$ with an error below $10^{-8}$?

<details><summary>Answer</summary>

The remainder is $e^\xi/(n+1)!$ with $0 < \xi < 1$, so it is at most $e/(n+1)!$. This is below $10^{-8}$ when $(n+1)! > 2.72\times10^8$. Since $11! \approx 4.0\times10^7$ and $12! \approx 4.8\times10^8$, $n = 11$ suffices.
</details>

**3.** Use the contraction theorem to show that $x_{n+1} = \tfrac12(x_n + 2/x_n)$ converges to $\sqrt2$ from any $x_0$ in $[1, 2]$.

<details><summary>Answer</summary>

$g(x) = \tfrac12(x + 2/x)$ has $g'(x) = \tfrac12(1 - 2/x^2)$, which lies in $[-\tfrac12, \tfrac14]$ on $[1, 2]$, so $|g'| \le \tfrac12$. And $g$ maps $[1, 2]$ into $[\sqrt2, 1.5]$, since its minimum on the interval is $g(\sqrt2) = \sqrt2$ and $g(1) = g(2) = 1.5$. The theorem applies. (Convergence is in fact much faster than $L^n$: this is Newton's method for $x^2 - 2$, and $g'(\sqrt2) = 0$.)
</details>

**4.** Show that the midpoint rule on one interval $[m - h/2, m + h/2]$ is exact for every straight line. Then use [[eq:midpoint-error]] to explain why its error is about half that of the trapezoid rule, with the opposite sign.

<details><summary>Answer</summary>

For $f(x) = c_0 + c_1(x - m)$, the odd term integrates to zero, so the integral is $hc_0 = hf(m)$. From [[eq:midpoint-error]], the exact integral minus the midpoint value is $+\tfrac{h^3}{24}f''$. From [[eq:trapezoid-one]], minus the trapezoid value it is $-\tfrac{h^3}{12}f''$: twice the size and the opposite sign. This is the reason Simpson's rule, which is $\tfrac23$ midpoint plus $\tfrac13$ trapezoid, cancels the $h^3$ term.
</details>

**5. (Astronomy.)** The eccentric anomaly $E$ of a planet on an orbit of eccentricity $e$ solves Kepler's equation $E - e\sin E = M$, where $M$ is the mean anomaly ([Chapter 2](02-roots.html#kepler)). Take $e = 0.2$ and $M = 1$.

(a) Show that the equation has exactly one real solution. (Hint: the intermediate value theorem for existence, the sign of $f'$ for uniqueness.)

(b) Show that $g(E) = M + e\sin E$ satisfies the hypotheses of the contraction mapping theorem on $[0, \pi]$, with $L = 0.2$.

(c) Start at $x_0 = M$. Use the theorem to find an $n$ that guarantees $\lvert x_n - r\rvert < 10^{-6}$. (Hint: $\lvert x_0 - r\rvert = e\lvert\sin r\rvert$.)

(d) Compute $x_1$ and $x_2$ to five decimals, using $\sin 1 \approx 0.84147$ and $\sin(1.16829) \approx 0.92008$.

<details><summary>Answer</summary>

(a) Let $f(E) = E - 0.2\sin E - 1$. It is continuous, with $f(0) = -1 < 0$ and $f(\pi) = \pi - 1 > 0$, so it has a root by the intermediate value theorem. Since $f'(E) = 1 - 0.2\cos E \ge 0.8 > 0$, $f$ is increasing on the whole line, so the root is unique.

(b) $g$ is differentiable, and $g(E)$ lies in $[1 - 0.2, 1 + 0.2] = [0.8, 1.2]$, which is inside $[0, \pi]$. And $\lvert g'(E)\rvert = 0.2\lvert\cos E\rvert \le 0.2 = L < 1$.

(c) $x_0 - r = M - (M + e\sin r) = -e\sin r$, so $\lvert x_0 - r\rvert \le 0.2$. The theorem gives $\lvert x_n - r\rvert \le 0.2^n\cdot 0.2 = 0.2^{n+1}$. Since $0.2^8 \approx 2.6\times10^{-6}$ and $0.2^9 \approx 5.1\times10^{-7}$, $n = 8$ guarantees it.

(d) $x_1 = 1 + 0.2\sin 1 \approx 1.16829$ and $x_2 = 1 + 0.2\sin(1.16829) \approx 1.18402$. The root is $r \approx 1.185324$. In fact $\lvert x_5 - r\rvert \approx 5.6\times10^{-7}$ already: near the root, the error shrinks by about $\lvert g'(r)\rvert = 0.2\cos r \approx 0.075$ per step, much better than the guaranteed $L = 0.2$.
</details>

**6. (Physics.)** A particle of mass $m$ and speed $v$ has kinetic energy $\mathrm{KE} = mc^2\big((1 - v^2/c^2)^{-1/2} - 1\big)$, where $c$ is the speed of light.

(a) Let $x = v^2/c^2$ and $\phi(x) = (1 - x)^{-1/2}$. Write Taylor's theorem for $\phi$ about $0$ with $n = 1$ and its Lagrange remainder.

(b) Deduce that $\mathrm{KE} = \tfrac12 mv^2\,\big(1 + \tfrac34 x\,(1 - \xi)^{-5/2}\big)$ for some $\xi$ in $(0, x)$.

(c) The classical formula $\tfrac12 mv^2$ falls short of KE by the fraction $(\text{KE} - \tfrac12 mv^2)/\tfrac12 mv^2$. Find a lower and an upper bound for this fraction at $v = 0.1c$. (Use $0.99^{-5/2} \approx 1.0254$.)

<details><summary>Answer</summary>

(a) $\phi'(x) = \tfrac12(1 - x)^{-3/2}$ and $\phi''(x) = \tfrac34(1 - x)^{-5/2}$, so $\phi(x) = 1 + \tfrac12 x + \tfrac38(1 - \xi)^{-5/2}x^2$ for some $\xi$ between $0$ and $x$. This needs $\phi$ twice differentiable on an interval containing $0$ and $x$, which holds for $0 \le x < 1$.

(b) $\mathrm{KE} = mc^2\big(\tfrac12 x + \tfrac38(1 - \xi)^{-5/2}x^2\big)$. Since $mc^2x = mv^2$, this is $\tfrac12 mv^2\big(1 + \tfrac34 x(1 - \xi)^{-5/2}\big)$.

(c) The kinetic energy exceeds $\tfrac12mv^2$ by the fraction $\tfrac34 x(1 - \xi)^{-5/2}$ with $x = 0.01$ and $0 < \xi < 0.01$. The factor $(1 - \xi)^{-5/2}$ lies between $1$ and $0.99^{-5/2}$, so the relative error lies between $0.0075$ and $0.0075\cdot 0.99^{-5/2} \approx 0.00769$. (The exact value is $0.00756$, within the bounds.) At $v = 0.1c$ the classical formula is low by under $1\%$.
</details>

**7. (Chemistry.)** The enthalpy needed to heat one mole of a substance from $T_1$ to $T_2$ at constant pressure is $\Delta H = \int_{T_1}^{T_2} C_p(T)\,dT$. Take the heat capacity $C_p(T) = a + bT + c/T^2$ with the hypothetical coefficients $a = 30$ J/(mol K), $b = 0.01$ J/(mol K²) and $c = -2\times10^5$ J K/mol, and $[T_1, T_2] = [300, 500]$ K.

(a) Find $\Delta H$ exactly with the fundamental theorem of calculus.

(b) On $[T_1, T_2]$, the composite trapezoid rule with $n$ panels of width $h = (T_2 - T_1)/n$ has the error (exact minus rule) $-\tfrac{T_2 - T_1}{12}h^2 C_p''(\eta)$ for some $\eta$ in $[T_1, T_2]$. Show that the trapezoid value is too low for every $n$.

(c) Find the smallest $n$ for which this formula guarantees an error below $5$ J/mol.

<details><summary>Answer</summary>

(a) An antiderivative is $aT + \tfrac b2T^2 - c/T$. So
$$
\begin{aligned}
\Delta H &= 30(200) + 0.005(500^2 - 300^2) - c\big(\tfrac1{500} - \tfrac1{300}\big)\\
&= 6000 + 800 - 266.\overline{6} \approx 6533.3 \text{ J/mol}.
\end{aligned}
$$

(b) $C_p''(T) = 6c/T^4 < 0$, because $c < 0$. So the error, exact minus trapezoid, is $-\tfrac{200}{12}h^2C_p''(\eta) > 0$: the rule underestimates. (A concave integrand lies above its chords.)

(c) $\lvert C_p''\rvert = 6\lvert c\rvert/T^4$ is largest at $T = 300$: $1.2\times10^6/300^4 \approx 1.48\times10^{-4}$. The bound is $\tfrac{200}{12}\big(\tfrac{200}{n}\big)^2(1.48\times10^{-4}) \approx 98.8/n^2$. It is below $5$ when $n^2 > 19.8$, so $n = 5$ (bound $\approx 3.95$). With $n = 4$ the actual error is $2.40$ J/mol: the bound uses the worst value of $C_p''$, and is pessimistic.
</details>

**8. (Neuroscience.)** A neuron receives one input spike every $\Delta = 10$ ms. Each spike raises the membrane potential by $A = 0.5$ mV, and that bump then decays like $e^{-t/\tau}$ with $\tau = 20$ ms. Assume the bumps add linearly. (This is a simplification, and the numbers are hypothetical.)

(Use $e^{-1/2} \approx 0.6065$, $e^{-1/4} \approx 0.7788$ and $\ln 10 \approx 2.303$.)

(a) Just after the $n$th spike, the potential above rest is $V_n = \sum_{k=0}^{n-1} A r^k$. What is $r$?

(b) Find $V_n$ in closed form.

(c) Find the limit $V_\infty$ of $V_n$.

(d) After how many spikes is $V_n$ within $1\%$ of $V_\infty$?

(e) If the spikes came twice as often, would $V_\infty$ double? Explain with the formula.

<details><summary>Answer</summary>

(a) A bump from $k$ spikes earlier has decayed for $k\Delta$, by the factor $e^{-k\Delta/\tau} = r^k$ with $r = e^{-\Delta/\tau} = e^{-1/2} \approx 0.6065$.

(b) This is a geometric sum, $V_n = A\,\dfrac{1 - r^n}{1 - r}$.

(c) Since $0 < r < 1$, $V_\infty = \dfrac{A}{1 - r} \approx \dfrac{0.5}{0.3935} \approx 1.271$ mV.

(d) $V_\infty - V_n = V_\infty r^n$, so the relative gap is $r^n = e^{-n/2}$. It is below $0.01$ when $n > 2\ln 100 \approx 9.21$, so after $10$ spikes ($e^{-5} \approx 0.0067$; after $9$ it is $e^{-4.5} \approx 0.011$).

(e) No. With $\Delta = 5$ ms, $r = e^{-1/4} \approx 0.779$ and $V_\infty = 0.5/0.221 \approx 2.26$ mV, less than twice $1.27$. For $\Delta \ll \tau$, $1 - r \approx \Delta/\tau$, so $V_\infty \approx A\tau/\Delta$, and then halving $\Delta$ does nearly double it.
</details>

**9.** True or false? Give a one-line reason for each.

(a) $h^2 = o(h)$ as $h \to 0$.

(b) $h = O(h^2)$ as $h \to 0$.

(c) $1 - \cos h = O(h^2)$ as $h \to 0$.

(d) $1 - \cos h = o(h)$ as $h \to 0$.

(e) $n\log n = o(n^2)$ as $n \to \infty$.

(f) If $E(h) = o(h^2)$, then $E(h)/E(h/2) \to 4$ as $h \to 0$. (Hint: try $E(h) = h^3$ and $E(h) = h^4$.)

<details><summary>Answer</summary>

(a) True: $h^2/h = h \to 0$.

(b) False: $h/h^2 = 1/h$ is unbounded as $h \to 0$. (The reverse, $h^2 = O(h)$, is true.)

(c) True: $1 - \cos h = h^2/2 + O(h^4)$, so $(1 - \cos h)/h^2 \to \tfrac12$, which is bounded.

(d) True: by the expansion in (c), $(1 - \cos h)/h \to 0$.

(e) True: $n\log n/n^2 = \log n/n \to 0$.

(f) False. Little-o says only that $E$ is small compared with $h^2$, not how it behaves. $E(h) = h^3$ is $o(h^2)$ and gives the ratio $8$; $E(h) = h^4$ gives $16$. Measuring the order by this ratio needs $E(h) \approx Ch^p$ with $C \ne 0$, which is a statement about the leading term, not a big-O or little-o bound.

</details>


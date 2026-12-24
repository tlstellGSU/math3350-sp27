---
title: "Numerical Differentiation and Integration"
---

::: {.callout .objectives title="Learning objectives"}
- Derive finite-difference formulas from Taylor series, and state their order.
- Check a derivation with SymPy, and turn an exact derivative into a NumPy function.
- Explain why a smaller step can make a derivative worse, and choose a good step.
- Use the midpoint, trapezoid and Simpson rules, Gaussian quadrature and Monte Carlo integration.
- Improve and check an answer with Richardson extrapolation.
:::

::: {.callout .prereq title="What you need"}
- Taylor's theorem with the Lagrange remainder ([Appendix A.1](A-calculus.html#taylor)), and big-O notation as $h \to 0$ ([Appendix A.1](A-calculus.html#big-o)).
- The intermediate value theorem: a continuous function on an interval takes every value between two of its values ([Appendix A.1](A-calculus.html#limits)).
- The fundamental theorem of calculus and the mean value theorem for integrals ([Appendix A.1](A-calculus.html#integrals)).
- Unit roundoff: a stored number is $x(1 + \delta)$ with $|\delta| \le u \approx 1.1\times10^{-16}$ ([Chapter 1](01-foundations.html#floating-point)).
- The interpolating polynomial and its uniqueness ([Chapter 3](03-fitting.html#polynomial)).
- Double integrals and volumes of regions ([Appendix A.2](B-multivariable.html#integrals)).
- For differentiating noisy data and for the Monte Carlo section: expectation, variance and independence, and the variance of a mean ([Appendix A.5](Q-probability.html#expectation), [Appendix A.5](Q-probability.html#mean)).

If any of these is unfamiliar, read that section first. [Appendix C.1](M-readiness.html) has a short self-check.
:::

::: {.callout .frame title="The question: how fast was the skier going, and how much energy did they use?"}
| | |
|:--|:---------------|
| **Model-driven** | Differentiate or integrate a known function to a chosen accuracy: the heat capacity of copper |
| **Data-driven** | Differentiate and integrate measurements, which are noisy and unevenly spaced |
| **Verification** | Observed order of accuracy; Richardson error estimates; exact integrals |
:::

::: {.callout .plan title="One week"}
1. Derivatives: Taylor series by hand and with SymPy, truncation against rounding, and noisy data
2. Integrals: rules, orders, extrapolation, the Debye heat capacity, and Monte Carlo
:::

## Derivatives from Taylor series {#derivatives}

Taylor's theorem says how a smooth function changes over a small step $h$:

$$ f(x+h) = f(x) + h f'(x) + \tfrac{h^2}{2} f''(x) + \tfrac{h^3}{6} f'''(x) + \cdots $$

Solving for $f'(x)$ gives the **forward difference**. Subtracting the same series for $f(x-h)$ cancels the $h^2$ term and gives the **centered difference**:

$$ \begin{aligned} \frac{f(x+h)-f(x)}{h} &= f'(x) + \tfrac h2 f''(x) + \cdots, \\ \frac{f(x+h)-f(x-h)}{2h} &= f'(x) + \tfrac{h^2}{6} f'''(x) + \cdots \end{aligned} $$

The first is first order, and the second is second order for the same effort. Adding the two series gives the second derivative:

$$ \frac{f(x+h) - 2f(x) + f(x-h)}{h^2} = f''(x) + \tfrac{h^2}{12} f^{(4)}(x) + \cdots $$

![Three estimates of the slope at $x$. The forward and backward differences use one neighbor. The centered difference uses both, and its line is nearly parallel to the tangent.](fig:differences)

**In detail.** Write both series with their remainders:

$$ \begin{aligned} f(x+h) &= f + hf' + \tfrac{h^2}{2}f'' + \tfrac{h^3}{6}f'''(\xi_1),\\ f(x-h) &= f - hf' + \tfrac{h^2}{2}f'' - \tfrac{h^3}{6}f'''(\xi_2). \end{aligned} $$ {#eq:taylor-pair}

Subtract them, and $f$ and $f''$ cancel. Divide by $2h$, and the error is $\tfrac{h^2}{6}f'''$. Any other formula can be found in the same way: choose the points, write their Taylor series, and pick weights that cancel everything except the derivative you want.

::: {.theorem #thm:quad-fd-error title="Error of the forward and centered differences"}
Let $h > 0$.

1. If $f$ is twice continuously differentiable on $[x, x+h]$, then for some $\xi$ in $[x, x+h]$,
$$ \frac{f(x+h) - f(x)}{h} - f'(x) = \frac h2 f''(\xi). $$
2. If $f$ is three times continuously differentiable on $[x-h, x+h]$, then for some $\xi$ in $[x-h, x+h]$,
$$ \frac{f(x+h) - f(x-h)}{2h} - f'(x) = \frac{h^2}{6} f'''(\xi). $$
:::

<details class="proof"><summary>Proof</summary>

*Part 1.* Taylor's theorem with $n = 1$ gives $f(x+h) = f(x) + hf'(x) + \tfrac{h^2}{2}f''(\xi)$ for some $\xi$ between $x$ and $x+h$. Subtract $f(x)$ and divide by $h$.

*Part 2.* Subtract the two lines of [[eq:taylor-pair]]: $f(x+h) - f(x-h) = 2hf'(x) + \tfrac{h^3}{6}\big(f'''(\xi_1) + f'''(\xi_2)\big)$, with $\xi_1$ in $[x, x+h]$ and $\xi_2$ in $[x-h, x]$. Divide by $2h$:

$$ \frac{f(x+h) - f(x-h)}{2h} - f'(x) = \frac{h^2}{6}\cdot\frac{f'''(\xi_1) + f'''(\xi_2)}{2}. $$

The average of two values of the continuous function $f'''$ lies between them, so by the intermediate value theorem it equals $f'''(\xi)$ for some $\xi$ between $\xi_1$ and $\xi_2$.

</details>

| Formula | Estimates | Error | Order |
|:---|:---|:---|:---|
| $\dfrac{f(x+h) - f(x)}{h}$ | $f'$ | $\tfrac h2 f''$ | 1 |
| $\dfrac{f(x+h) - f(x-h)}{2h}$ | $f'$ | $\tfrac{h^2}{6} f'''$ | 2 |
| $\dfrac{-3f(x) + 4f(x+h) - f(x+2h)}{2h}$ | $f'$ at a left end | $-\tfrac{h^2}{3} f'''$ | 2 |
| $\dfrac{f(x+h) - 2f(x) + f(x-h)}{h^2}$ | $f''$ | $\tfrac{h^2}{12} f^{(4)}$ | 2 |

In this table, the error is the estimate minus the exact derivative.

**By hand.** For $f(x) = x^3$ at $x = 1$ with $h = 0.1$, the exact slope is 3. The forward difference gives $(1.331 - 1)/0.1 = 3.31$. The centered difference gives $(1.331 - 0.729)/0.2 = 3.01$. The predicted errors are $\tfrac{0.1}{2}\cdot6 = 0.3$ and $\tfrac{0.01}{6}\cdot6 = 0.01$.

### Let the computer do the algebra: SymPy {#symbolic}

The Taylor-series algebra above is easy to get wrong by hand. **SymPy** ([Meurer et al.](L-references.html#sympy)) is a Python library for **symbolic** computation: it works with letters and exact fractions, as you would on paper, instead of with floating-point numbers. It does not replace the derivation, but it can check one.

First, let SymPy expand the centered difference for a function $f$ that it knows nothing about. `sp.symbols` creates the letters, `sp.Function` an unknown function, and `sp.series` the Taylor series in $h$ up to, but not including, $h^5$:

```{.python .live}
import sympy as sp

x, h = sp.symbols("x h")
f = sp.Function("f")
centered_formula = (f(x + h) - f(x - h)) / (2 * h)
print(sp.series(centered_formula, h, 0, 5).removeO().doit())
```

The output is $f'(x) + \tfrac{h^2}{6}f'''(x) + \tfrac{h^4}{120}f^{(5)}(x)$, written in SymPy's notation, where `Derivative(f(x), (x, 3))` is $f'''(x)$. The second term is the error in the table, and SymPy has also found the next one.

SymPy can also *derive* a formula. The left-end formula of the table uses $f(x)$, $f(x+h)$ and $f(x+2h)$. Write each as a Taylor series with unknown derivative values $d_0 = f(x)$, $d_1 = f'(x)$, and so on. Then choose weights $a, b, c$ so that $\big(af(x) + bf(x+h) + cf(x+2h)\big)/h$ equals $d_1$ plus terms of order $h^2$: the coefficients of $h^{-1}$ and $h^1$ must vanish, and the coefficient of $h^0$ must be $d_1$. That is three linear equations for three unknowns, and `sp.solve` solves them exactly:

```{.python .live}
a, b, c = sp.symbols("a b c")
d = sp.symbols("d0:6")                       # d[k] stands for the k-th derivative of f at x

def taylor(s):
    """Taylor series of f(x + s h) up to h^5."""
    return sum(d[k] * (s * h)**k / sp.factorial(k) for k in range(6))

estimate = sp.expand((a * taylor(0) + b * taylor(1) + c * taylor(2)) / h)
weights = sp.solve([estimate.coeff(h, -1), estimate.coeff(h, 0) - d[1], estimate.coeff(h, 1)], [a, b, c])
print("weights:", weights)
print("estimate:", sp.expand(estimate.subs(weights)))
```

It prints the weights $-\tfrac32$, $2$ and $-\tfrac12$, which is the table's $\big(-3f(x) + 4f(x+h) - f(x+2h)\big)/(2h)$, and the estimate $d_1 - \tfrac{h^2}{3}d_3 + \cdots$, which is its error $-\tfrac{h^2}{3}f'''$.

Finally, SymPy can supply the exact answer that a numerical method is tested against. `sp.diff` differentiates exactly, and `sp.lambdify` turns the result into an ordinary NumPy function. The box below checks the error of the centered difference for $g(x) = e^{-x}\sin 3x$ at $x = 1$ against the prediction $\tfrac{h^2}{6}g'''(1)$:

```{.python .live}
import numpy as np                           # lambdify needs NumPy loaded

g = sp.exp(-x) * sp.sin(3 * x)
print("g'(x) =", sp.diff(g, x))
g_num = sp.lambdify(x, g, "numpy")
dg_num = sp.lambdify(x, sp.diff(g, x), "numpy")
d3g_num = sp.lambdify(x, sp.diff(g, x, 3), "numpy")
for step in [0.1, 0.05, 0.025]:
    error = (g_num(1 + step) - g_num(1 - step)) / (2 * step) - dg_num(1.0)
    print(f"h = {step:<6} error {error:.3e}   predicted {step**2 / 6 * d3g_num(1.0):.3e}")
```

The error and the prediction agree to three digits, and halving $h$ divides both by 4.

Symbolic computation has limits. Many integrals, such as the Debye integral later in this chapter, have no formula in terms of elementary functions. For that one, SymPy integrates by parts once and returns the rest, $\int_0^a x^3/(e^x - 1)\,dx$, unevaluated; a number still needs quadrature. Exact expressions can also grow very large. A good habit is to do the algebra symbolically where it is short, and to do the computing with NumPy.

```{.python .live .setup}
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import quad

def forward(f, x, h):
    return (f(x + h) - f(x)) / h

def centered(f, x, h):
    return (f(x + h) - f(x - h)) / (2 * h)
```

### Smaller is not always better {#vcurve}

```{.python .live}
hs = 10.0 ** np.arange(-15, 0.1, 0.5)
exact = np.cos(1.0)
plt.figure()
for method in [forward, centered]:
    err = np.abs(method(np.sin, 1.0, hs) - exact)
    plt.loglog(hs, np.maximum(err, 1e-17), "o-", ms=4, label=method.__name__)
plt.xlabel("step h"); plt.ylabel("error in the derivative of sin at 1")
plt.legend(); plt.tight_layout(); plt.show()
```

Read the plot from right to left. At first the error falls with slope 1 or 2, which is the **truncation error**. Then it rises, because $f(x+h)$ and $f(x)$ become nearly equal and their difference loses digits. That **rounding error** is about $\varepsilon|f|/h$.

**The best step.** Each value of $f$ carries a rounding error of at most about $u|f|$, where $u = \varepsilon/2$. For the forward difference, the total error is therefore about

$$ E(h) \approx \underbrace{\tfrac h2|f''|}_{\text{truncation}} + \underbrace{\tfrac{2u|f|}{h}}_{\text{rounding}}. $$ {#eq:total-error}

Set $E'(h) = 0$ to find the smallest value:

$$ h^* = 2\sqrt{u\,\frac{|f|}{|f''|}} \approx 10^{-8}, \qquad E(h^*) \approx 10^{-8}. $$ {#eq:best-step}

The same calculation for the centered difference, with truncation $\tfrac{h^2}{6}|f'''|$ and rounding $u|f|/h$, gives $h^* = (3u|f|/|f'''|)^{1/3} \approx 10^{-5}$ and an error near $10^{-11}$. A forward difference can give at most about half of the digits, and a centered one about two-thirds.

The theorem below makes this precise for a simple model of the errors: each value of $f$ has an error of at most $\eta$, and the subtraction and division are done exactly. For a correctly rounded value, $\eta \approx u|f|$. For measured data, $\eta$ is the measurement error.

::: {.theorem #thm:quad-fd-step title="The step that balances truncation and rounding"}
Suppose the values used in place of $f(x \pm h)$ and $f(x)$ each differ from the true values by at most $\eta > 0$, and that the rest of the arithmetic is exact. Let $\tilde D_h$ be the computed forward difference and $\tilde C_h$ the computed centered difference.

1. If $f$ is twice continuously differentiable and $|f''| \le M_2$ on $[x, x+h]$, then $|\tilde D_h - f'(x)| \le E_1(h) = \tfrac h2 M_2 + \tfrac{2\eta}{h}$. Over $h > 0$, $E_1$ is smallest at $h^* = 2\sqrt{\eta/M_2}$, where $E_1(h^*) = 2\sqrt{\eta M_2}$.
2. If $f$ is three times continuously differentiable and $|f'''| \le M_3$ on $[x-h, x+h]$, then $|\tilde C_h - f'(x)| \le E_2(h) = \tfrac{h^2}{6}M_3 + \tfrac{\eta}{h}$. Over $h > 0$, $E_2$ is smallest at $h^* = (3\eta/M_3)^{1/3}$, where $E_2(h^*) = \tfrac12 M_3^{1/3}(3\eta)^{2/3}$.

Here $M_2, M_3 > 0$, and the bounds on $f''$ and $f'''$ must hold for the steps $h$ considered.
:::

<details class="proof"><summary>Proof</summary>

*Part 1.* Write the computed values as $f(x+h) + \delta_1$ and $f(x) + \delta_0$ with $|\delta_0|, |\delta_1| \le \eta$. Then

$$ \tilde D_h - f'(x) = \Big(\frac{f(x+h) - f(x)}{h} - f'(x)\Big) + \frac{\delta_1 - \delta_0}{h}. $$

By [[thm:quad-fd-error]] the first term is at most $\tfrac h2 M_2$ in size, and the second is at most $2\eta/h$. Next, $E_1'(h) = \tfrac12 M_2 - 2\eta/h^2$ is negative for $h < h^*$ and positive for $h > h^*$, so $h^*$ gives the smallest value. At $h^*$ the two terms are equal, each $\sqrt{\eta M_2}$.

*Part 2.* In the same way, $\tilde C_h - f'(x)$ is the truncation error, at most $\tfrac{h^2}{6}M_3$, plus $(\delta_1 - \delta_{-1})/(2h)$, at most $\eta/h$. Then $E_2'(h) = \tfrac h3 M_3 - \eta/h^2$ changes sign from negative to positive at $h^3 = 3\eta/M_3$. There $\eta/h^* = \tfrac13 M_3 (h^*)^2$, so $E_2(h^*) = \tfrac12 M_3 (h^*)^2 = \tfrac12 M_3^{1/3}(3\eta)^{2/3}$.

</details>

With $\eta = u|f|$, part 1 is [[eq:best-step]]. For $\sin$ at $x = 1$, with $M_2 = \sin 1$ and $M_3 = \cos 1$, the bounds are smallest at $h^* \approx 2.1\times10^{-8}$ (forward, $E_1 \approx 1.8\times10^{-8}$) and $h^* \approx 8.0\times10^{-6}$ (centered, $E_2 \approx 1.7\times10^{-11}$). These are bounds under this model of the errors. (In real arithmetic $x \pm h$ is itself rounded, which adds roughly $u|x f'(x)|$ to $\eta$; for $\sin$ at $x = 1$ this changes $h^*$ by less than a factor of 2.) In the rounding regime, the actual errors in the plot above are scattered below these bounds, because rounding errors are not all of the largest size and partly cancel. The slopes of the two arms of the V are as predicted, though. On the grid of steps in the plot, the smallest errors occur near $h = 10^{-8}$ (forward) and $h \approx 3\times10^{-6}$ (centered), within a factor of 3 of $h^*$. The same balance for a formula of order $p$, with truncation $Ch^p$ and rounding $D\eta/h$, gives $h^* \propto \eta^{1/(p+1)}$ and an error $\propto \eta^{p/(p+1)}$. For the fourth-order formula of [[alg:differentiate]] below, that is $h \propto u^{1/5}$.

![The two parts of the error in a centered difference. Their sum has a minimum where they balance.](fig:step-tradeoff)

::: {.algorithm #alg:differentiate title="Derivative with an error estimate"}
Input: a smooth $f$, a point $x$, and the typical scale $L$ over which $f$ changes
Output: an estimate of $f'(x)$ and of its error
$h \gets u^{1/5} L$ // larger than for a plain centered difference
$D_1 \gets \big(f(x+h) - f(x-h)\big)/(2h)$
$D_2 \gets \big(f(x+h/2) - f(x-h/2)\big)/h$
$e \gets (D_2 - D_1)/3$ // Richardson extrapolation, below
return $D_2 + e$, with error estimate $|e|$ for $D_2$
:::

::: {.callout .quiz title="Check yourself"}
1. For $f(x) = x^2$, which of the forward and centered differences is exact for every $h$, apart from rounding? Use [[thm:quad-fd-error]].
2. In single precision, $u = 2^{-24} \approx 6\times10^{-8}$. For a centered difference with $|f|$ and $|f'''|$ near 1, roughly what step is best, and how accurate can the derivative be?
3. Why is the best step for the forward difference near $10^{-8}$, and not as small as possible?
4. In the SymPy derivation of the left-end formula, why are there exactly three equations, and which coefficient of $h$ gives the error term?

<details><summary>Answers</summary>

1. The centered difference: its error involves $f'''$, which is zero. The forward difference has error $\tfrac h2 f'' = h$.
2. By [[thm:quad-fd-step]] with $\eta = u$, $h^* = (3u)^{1/3} \approx 5.6\times10^{-3}$, and the error bound is $\tfrac12(3u)^{2/3} \approx 1.6\times10^{-5}$.
3. Truncation error falls like $h$, but rounding error grows like $u|f|/h$. Below $h^*$ the rounding term dominates, and the error grows as $h$ shrinks.
4. There are three unknown weights, so three conditions fix them: the coefficient of $h^{-1}$ is zero (no $f(x)/h$ term), the coefficient of $h^0$ is $d_1$, and the coefficient of $h^1$ is zero. The first coefficient that is left over, that of $h^2$, is the error term, $-\tfrac13 d_3 = -\tfrac13 f'''(x)$.

</details>
:::

## Data-driven: differentiating measurements {#noisy}

A skier's position is measured 10 times per second with an error of about 2 cm. (These are simulated data with a known truth.) What is the speed?

```{.python .live .setup}
rng = np.random.default_rng(4)
t = np.arange(0, 20.05, 0.1)
speed = lambda t: 6 + 2 * np.sin(0.6 * t)                              # m/s, the truth
position = lambda t: 6 * t + (2 / 0.6) * (1 - np.cos(0.6 * t))         # its integral
x_obs = position(t) + rng.normal(0, 0.02, t.size)
```

```{.python .live}
k = 1   #@ slider 1 20 1
v = (x_obs[2 * k:] - x_obs[:-2 * k]) / (t[2 * k:] - t[:-2 * k])        # centered, h = k * 0.1 s
tm = t[k:-k]

plt.figure()
plt.plot(tm, v, lw=0.9, label=f"centered difference, h = {0.1 * k:.1f} s")
plt.plot(t, speed(t), "k--", label="true speed")
plt.xlabel("time (s)"); plt.ylabel("speed (m/s)"); plt.legend(); plt.tight_layout(); plt.show()
print(f"RMS error: {np.sqrt(np.mean((v - speed(tm))**2)):.3f} m/s")
```

Two independent errors of size $\sigma$ add to an error of size $\sqrt2\,\sigma$ in the difference, so the noise in the estimated speed is

$$ \operatorname{sd}\!\left(\frac{x_{i+k} - x_{i-k}}{2h}\right) = \frac{\sqrt2\,\sigma}{2h} = \frac{\sigma}{\sqrt2\,h}. $$ {#eq:noise-amplification}

With $\sigma = 0.02$ m and $h = 0.1$ s, that is 0.14 m/s, which matches the output above. Differentiation **amplifies** noise. It is the same tradeoff as before, with the noise $\sigma$ in place of the rounding error $u|f|$: a small $h$ gives noise, and a large $h$ blurs the signal. Move the slider to find the best $h$.

A better way is often to fit a smooth curve first, with the tools of [Chapter 3](03-fitting.html), and then differentiate the curve.

## Integration rules {#integration}

To approximate $\int_a^b f(x)\,dx$, divide $[a,b]$ into $n$ intervals of width $h = (b-a)/n$, replace $f$ by something simple on each, and add the areas.

![The four basic rules on $\int_0^2 f(x)\,dx$ with two intervals. Simpson's rule uses both intervals for one parabola.](fig:rules)

| Rule | On each interval, replace $f$ by | Error | Order |
|:---|:---|:---|:---|
| Left endpoint | its value at the left end | $\tfrac{b-a}{2}\,h f'(\xi)$ | 1 |
| Midpoint | its value in the middle | $\tfrac{b-a}{24}\,h^2 f''(\xi)$ | 2 |
| Trapezoid | a line through both ends | $-\tfrac{b-a}{12}\,h^2 f''(\xi)$ | 2 |
| Simpson | a parabola through three points | $-\tfrac{b-a}{180}\,h^4 f^{(4)}(\xi)$ | 4 |

Here the error is the exact integral minus the rule, and $\xi$ is some point in the interval.

**Where the errors come from.** On one interval of width $h$ with center $m$, integrate the Taylor series around $m$. Odd terms cancel:

$$ \int_{m-h/2}^{m+h/2} f\,dx = h f(m) + \frac{h^3}{24}f''(m) + O(h^5). $$ {#eq:midpoint-error}

The first term is the midpoint rule, so its error on one interval is $\tfrac{h^3}{24}f''$. There are $(b-a)/h$ intervals, so the total is $\tfrac{b-a}{24}h^2f''$. One power of $h$ is lost in adding up. The trapezoid rule works in the same way, with $-\tfrac{h^3}{12}f''$.

Two facts are worth noticing. The midpoint rule is about twice as accurate as the trapezoid rule, and its error has the opposite sign. And combining them as $\tfrac23 M_n + \tfrac13 T_n$, with the same $n$ intervals, cancels the $h^2$ error. The result is exactly Simpson's rule $S_{2n}$ on the $2n$ half-intervals, whose points are the ends and the midpoints.

With points $x_i = a + ih$, the trapezoid and Simpson rules are

$$ T = h\left[\tfrac12 f(x_0) + f(x_1) + \cdots + f(x_{n-1}) + \tfrac12 f(x_n)\right], $$ {#eq:trapezoid}

$$ \begin{aligned} S = \tfrac h3\Big[&f(x_0) + 4f(x_1) + 2f(x_2) + 4f(x_3) + \cdots \\ &+ 4f(x_{n-1}) + f(x_n)\Big], \qquad n \text{ even}. \end{aligned} $$ {#eq:simpson}

::: {.algorithm #alg:trapezoid title="Composite trapezoid rule"}
Input: $f$, an interval $[a, b]$, and the number of intervals $n$
Output: an approximation of $\int_a^b f(x)\,dx$
$h \gets (b - a)/n$
$s \gets \tfrac12\big(f(a) + f(b)\big)$
for $i = 1, \ldots, n-1$ do $s \gets s + f(a + ih)$
return $h\,s$
:::

::: {.algorithm #alg:simpson title="Composite Simpson rule"}
Input: $f$, an interval $[a, b]$, and an even number of intervals $n$
Output: an approximation of $\int_a^b f(x)\,dx$
if $n$ is odd then fail: $n$ must be even
$h \gets (b - a)/n$
$s \gets f(a) + f(b)$
for $i = 1, \ldots, n-1$ do
  if $i$ is odd then $s \gets s + 4f(a + ih)$ else $s \gets s + 2f(a + ih)$
return $h\,s/3$
:::

**Where Simpson's weights come from.** Take one pair of intervals, $[0, 2]$ with $h = 1$, and ask for weights $w_0, w_1, w_2$ such that $w_0f(0) + w_1f(1) + w_2f(2)$ integrates $1$, $x$ and $x^2$ exactly. That is three linear equations. SymPy solves them and then tests the rule on $x^3$ and $x^4$:

```{.python .live}
import sympy as sp
x = sp.symbols("x")
w = sp.symbols("w0:3")
rule = lambda p: w[0] * p.subs(x, 0) + w[1] * p.subs(x, 1) + w[2] * p.subs(x, 2)
weights = sp.solve([sp.Eq(rule(x**k), sp.integrate(x**k, (x, 0, 2))) for k in range(3)], w)
print("weights:", weights)
for k in [3, 4]:
    print(f"x^{k}: exact {sp.integrate(x**k, (x, 0, 2))}, rule {rule(x**k).subs(weights)}")
```

The weights are $\tfrac13, \tfrac43, \tfrac13$, which is $\tfrac h3(1, 4, 1)$. The rule is also exact for $x^3$ (both give 4), by symmetry, but not for $x^4$ ($\tfrac{32}{5}$ against $\tfrac{20}{3}$). That is why Simpson's error involves $f^{(4)}$ and is of order 4.

The theorem below proves the trapezoid and Simpson rows of the table. It uses the table's sign convention: exact integral minus rule.

::: {.theorem #thm:quad-composite title="Errors of the composite trapezoid and Simpson rules"}
Let $h = (b - a)/n$ and $x_i = a + ih$.

1. If $f$ is twice continuously differentiable on $[a, b]$, then for some $\xi$ in $[a, b]$,
$$ \int_a^b f(x)\,dx - T = -\frac{b-a}{12}\,h^2 f''(\xi). $$
2. If $n$ is even and $f$ is four times continuously differentiable on $[a, b]$, then for some $\xi$ in $[a, b]$,
$$ \int_a^b f(x)\,dx - S = -\frac{b-a}{180}\,h^4 f^{(4)}(\xi). $$
:::

<details class="proof"><summary>Proof of part 1, and a sketch for part 2</summary>

*Part 1, one interval.* On $[x_i, x_{i+1}]$, let $K(x) = \tfrac12(x - x_i)(x - x_{i+1})$, so $K'' = 1$, $K'(x_i) = -\tfrac h2$ and $K'(x_{i+1}) = \tfrac h2$, and $K$ vanishes at both ends. Integrating by parts twice,

$$ \begin{aligned} \int_{x_i}^{x_{i+1}} K f''\,dx &= \Big[Kf'\Big]_{x_i}^{x_{i+1}} - \int_{x_i}^{x_{i+1}} K'f'\,dx \\ &= 0 - \Big[K'f\Big]_{x_i}^{x_{i+1}} + \int_{x_i}^{x_{i+1}} f\,dx \\ &= \int_{x_i}^{x_{i+1}} f\,dx - \frac h2\big(f(x_i) + f(x_{i+1})\big). \end{aligned} $$

So the error on one interval is $\int K f''\,dx$. Here $K \le 0$ does not change sign, so the mean value theorem for integrals gives a point $\zeta_i$ in $[x_i, x_{i+1}]$ with

$$ \int_{x_i}^{x_{i+1}} K f''\,dx = f''(\zeta_i)\int_{x_i}^{x_{i+1}} K\,dx = -\frac{h^3}{12}\,f''(\zeta_i). $$

*Part 1, adding up.* The total error is $-\tfrac{h^3}{12}\sum_{i=0}^{n-1} f''(\zeta_i) = -\tfrac{h^3 n}{12}\cdot\tfrac1n\sum_i f''(\zeta_i)$. The average lies between the smallest and largest values of the continuous function $f''$ on $[a, b]$, so by the intermediate value theorem it equals $f''(\xi)$ for some $\xi$ in $[a, b]$. Since $hn = b - a$, the error is $-\tfrac{b-a}{12}h^2 f''(\xi)$.

*Part 2, sketch.* On one pair of intervals $[m - h, m + h]$, Simpson's rule is exact for $1$, $x - m$, $(x - m)^2$ and $(x - m)^3$, which you can check directly. For a rule that is exact for cubics, the **Peano kernel theorem** writes the error as $\int_{-h}^{h} k(t)\,f^{(4)}(m + t)\,dt$. For Simpson's rule the kernel is $k(t) = -\tfrac1{72}(h - |t|)^3(h + 3|t|)$. It is $\le 0$, and its integral is $-h^5/90$, so the mean value theorem for integrals gives the error $-\tfrac{h^5}{90}f^{(4)}(\zeta)$ on each pair. Adding the $n/2$ pairs as in part 1 gives $-\tfrac{h^5}{90}\cdot\tfrac n2 f^{(4)}(\xi) = -\tfrac{b-a}{180}h^4 f^{(4)}(\xi)$. The Peano kernel theorem is proved in J. Stoer and R. Bulirsch, *Introduction to Numerical Analysis* (3rd edition, Springer, 2002), Section 3.2, "Peano's error representation".

</details>

The midpoint row can be proved in the same way as part 1. On an interval $[\alpha, \beta]$ with midpoint $m$, use the kernel $K(x) = \tfrac12(x - \alpha)^2$ on the left half and $\tfrac12(x - \beta)^2$ on the right half. This gives $\int_\alpha^\beta f\,dx - hf(m) = \tfrac{h^3}{24}f''(\zeta)$; we omit the details.

**By hand.** For $\int_0^1 e^x\,dx = 1.71828$ with $n = 2$ and $h = 0.5$, the values of $e^x$ are $1$, $1.64872$ and $2.71828$.

| Rule | Calculation | Result | Error |
|:---|:---|:---|:---|
| Trapezoid | $0.5\,(0.5 + 1.64872 + 1.35914)$ | 1.75393 | $-0.0357$ |
| Midpoint | $0.5\,(e^{0.25} + e^{0.75})$ | 1.70051 | $+0.0178$ |
| Simpson | $\tfrac{0.5}{3}(1 + 4\cdot1.64872 + 2.71828)$ | 1.71886 | $-0.0006$ |

```{.python .live .setup}
def midpoint(f, a, b, n):
    """Composite midpoint rule with n intervals."""
    h = (b - a) / n
    return h * np.sum(f(a + h * (np.arange(n) + 0.5)))


def order_table(rule, f, a, b, exact, ns=(4, 8, 16, 32, 64)):
    """Print the error and observed order as n doubles."""
    print("   n       error    observed order")
    previous = None
    for n in ns:
        e = abs(rule(f, a, b, n) - exact)
        print(f"{n:4d}  {e:.3e}" + ("" if previous is None else f"   {np.log2(previous / e):8.2f}"))
        previous = e
```

```{.python .live}
order_table(midpoint, np.sin, 0, np.pi, exact=2.0)
```

You will write the trapezoid and Simpson rules in the assignment.

### When the order is not what you expect

The error formulas assume that the derivatives exist and are bounded. The slope of $\sqrt x$ is infinite at 0, so the midpoint rule cannot reach second order there. For a smooth *periodic* function over a full period, the opposite happens: the midpoint rule converges much faster than any power of $h$:

```{.python .live}
print("sqrt(x) on [0, 1]")
order_table(midpoint, np.sqrt, 0, 1, exact=2 / 3)

from scipy.special import i0           # the exact integral is 2 pi I_0(1)
print("\nexp(cos x) over one period")
order_table(midpoint, lambda x: np.exp(np.cos(x)), 0, 2 * np.pi, exact=2 * np.pi * i0(1), ns=(2, 4, 8))
```

::: {.callout .quiz title="Check yourself"}
1. $f$ is concave ($f'' < 0$) on $[a, b]$. Does the trapezoid rule overestimate or underestimate $\int_a^b f\,dx$?
2. The midpoint and trapezoid error formulas assume a continuous second derivative. ([[thm:quad-composite]] proves the trapezoid case; the midpoint case is similar.) Which part of that assumption fails for $\sqrt x$ on $[0, 1]$, and what does the midpoint order table show as a result?
3. Simpson's rule is built from parabolas. Why is it exact for cubics?

<details><summary>Answers</summary>

1. It underestimates. The exact integral minus $T$ is $-\tfrac{b-a}{12}h^2f''(\xi) > 0$. Geometrically, the chords lie below a concave curve.
2. $f''(x) = -\tfrac14x^{-3/2}$ is not continuous on $[0, 1]$: it is unbounded near 0. The error formula then promises nothing, and the observed order is about 1.5, not 2.
3. Its error is proportional to $f^{(4)}$, which is zero for a cubic. Directly: on $[m - h, m + h]$, the rule is exact for $1$, $x - m$ and $(x - m)^2$, and both the rule and the integral give zero for the odd function $(x - m)^3$.

</details>
:::

## Richardson extrapolation {#richardson}

If you know the order, you can estimate the error *without knowing the exact answer*. Suppose a method with step $h$ gives $A(h) = A + Ch^p + \cdots$, where $A$ is the exact answer. Compute it twice:

$$ A(h) \approx A + Ch^p, \qquad A(h/2) \approx A + \frac{Ch^p}{2^p}. $$

Subtracting gives $Ch^p$, and then

$$ A \approx A(h/2) + \frac{A(h/2) - A(h)}{2^p - 1}. $$ {#eq:richardson}

The last term estimates the error in $A(h/2)$, and adding it gives a more accurate answer. For the centered difference, $p = 2$:

```{.python .live}
h = 0.1
d1, d2 = centered(np.sin, 1.0, h), centered(np.sin, 1.0, h / 2)
estimate = (d2 - d1) / 3
print(f"error in D(h/2), actual:    {np.cos(1.0) - d2:.3e}")    # here error = exact - estimate
print(f"error in D(h/2), estimated: {estimate:.3e}")
print(f"error after extrapolation:  {np.cos(1.0) - (d2 + estimate):.3e}")
```

This is one of the most useful verification tools in the course. 

### Romberg integration {#romberg}

For a smooth function, the error of the trapezoid rule is a series in even powers, $C_1h^2 + C_2h^4 + C_3h^6 + \cdots$. Richardson extrapolation removes the first term, then the second, and so on. Let $R_{k,0}$ be the trapezoid rule with $2^k$ intervals, and

$$ R_{k,j} = R_{k,j-1} + \frac{R_{k,j-1} - R_{k-1,j-1}}{4^j - 1}. $$ {#eq:romberg}

The column $j = 1$ is Simpson's rule.

![The trapezoid rule on $\int_0^\pi \sin x\,dx = 2$ with $1, 2, 4, 8, 16$ intervals, the first five entries of the first column of the Romberg table below. Step through it. Each halving keeps the old points, adds the midpoints, and cuts the error by about 4.](anim:trapezoid-refine)

::: {.algorithm #alg:romberg title="Romberg integration"}
Input: a smooth $f$, an interval $[a, b]$, a tolerance $\delta$, and a limit $k_{\max}$
Output: an approximation of $\int_a^b f(x)\,dx$
$h \gets b - a$, $R_{0,0} \gets \tfrac h2\big(f(a) + f(b)\big)$
for $k = 1, \ldots, k_{\max}$ do
  $h \gets h/2$
  $R_{k,0} \gets \tfrac12R_{k-1,0} + h\sum_{i\ \mathrm{odd}} f(a + ih)$ // reuse all the old points
  for $j = 1, \ldots, k$ do
    $R_{k,j} \gets R_{k,j-1} + (R_{k,j-1} - R_{k-1,j-1})/(4^j - 1)$
  if $|R_{k,k} - R_{k-1,k-1}| < \delta$ then return $R_{k,k}$
fail: the tolerance was not reached
:::

![Error of Romberg integration for $\int_0^\pi \sin x\,dx$. Each column of the table converges faster than the one before.](fig:romberg)

```{.python .live}
def romberg(f, a, b, levels):
    R = np.zeros((levels, levels))
    h = b - a
    R[0, 0] = h / 2 * (f(a) + f(b))
    for k in range(1, levels):
        h /= 2
        new = a + h * np.arange(1, 2**k, 2)                  # only the points not used before
        R[k, 0] = R[k - 1, 0] / 2 + h * np.sum(f(new))
        for j in range(1, k + 1):
            R[k, j] = R[k, j - 1] + (R[k, j - 1] - R[k - 1, j - 1]) / (4**j - 1)
    return R

R = romberg(np.sin, 0, np.pi, 6)                             # exact value: 2
for k in range(6):
    print("  ".join(f"{R[k, j]:.10f}" for j in range(k + 1)))
print("points used:", 2**5 + 1, "  error:", abs(R[-1, -1] - 2))
```


A related check needs no exact answer at all. Compute with $h$, $h/2$ and $h/4$. If the method is working at order $p$, then $\dfrac{A(h) - A(h/2)}{A(h/2) - A(h/4)} \approx 2^p$.

## Gaussian quadrature and adaptive methods

The rules above fix the points and choose the weights. **Gaussian quadrature** chooses both, so it has twice as many free choices:

$$ \int_{-1}^1 f(x)\,dx \approx \sum_{i=1}^n w_i f(x_i). $$ {#eq:gauss}

**Two points, by hand.** Ask that the rule be exact for $1, x, x^2$ and $x^3$. By symmetry the points are $\pm s$ with equal weights $w$. Then $2w = 2$ and $2ws^2 = \tfrac23$, so $w = 1$ and $s = 1/\sqrt3$. In general, the points are the roots of the Legendre polynomial of degree $n$. To use another interval, map it: $x = \tfrac{a+b}{2} + \tfrac{b-a}{2}\,t$ and $dx = \tfrac{b-a}{2}\,dt$.

![Gauss points for 2 to 6 points. The area of each dot is proportional to its weight. Like Chebyshev points, they crowd toward the ends.](fig:gauss)

 With $n$ points, the Gauss rule integrates every polynomial up to degree $2n-1$ exactly:

```{.python .live}
nodes, weights = np.polynomial.legendre.leggauss(3)     # on [-1, 1]
gauss = lambda f, a, b: (b - a) / 2 * np.sum(weights * f((a + b) / 2 + (b - a) / 2 * nodes))

print("degree 5, exact 1/6:", gauss(lambda x: x**5, 0, 1))
print("degree 6, exact 1/7:", gauss(lambda x: x**6, 0, 1), " vs", 1 / 7)

value, estimate = quad(np.sin, 0, np.pi)
print(f"quad: {value:.15f}, estimated error {estimate:.0e}")
print("infinite range:", quad(lambda x: np.exp(-x**2), -np.inf, np.inf)[0], " vs", np.sqrt(np.pi))
```

The Legendre polynomial $P_n$ is defined, up to a constant factor, by orthogonality: it has degree $n$, and $\int_{-1}^1 P_n(x)\,q(x)\,dx = 0$ for every polynomial $q$ of degree less than $n$. (For example, $P_2 \propto x^2 - \tfrac13$, whose roots are $\pm1/\sqrt3$.)

::: {.theorem #thm:quad-gauss title="Exactness of Gaussian quadrature"}
Let $n \ge 1$, and let $P_n$ be a polynomial of degree $n$ with $\int_{-1}^1 P_n\,q\,dx = 0$ for every polynomial $q$ of degree less than $n$.

1. $P_n$ has $n$ distinct real roots $x_1, \ldots, x_n$, all in $(-1, 1)$.
2. With these nodes and the weights $w_i = \int_{-1}^1 \ell_i(x)\,dx$, where $\ell_i$ are the Lagrange basis polynomials [[eq:lagrange]] of the nodes, the rule [[eq:gauss]] is exact for every polynomial of degree at most $2n - 1$.
3. No rule with $n$ points, whatever its nodes and weights, is exact for every polynomial of degree $2n$. In particular, the rule of part 2 is exact for no polynomial of degree exactly $2n$.
:::

<details class="proof"><summary>Proof</summary>

*Part 1.* Let $z_1, \ldots, z_k$ be the points of $(-1, 1)$ where $P_n$ changes sign, so $k \le n$. Suppose $k < n$. Then $q(x) = \prod_{j=1}^k (x - z_j)$ (with $q = 1$ if $k = 0$) has degree less than $n$ and changes sign at exactly the same points, so $P_n q$ does not change sign on $(-1, 1)$. It is a nonzero polynomial, so $\int_{-1}^1 P_n q\,dx \ne 0$, which contradicts orthogonality. Hence $k = n$: $P_n$ has $n$ distinct roots in $(-1, 1)$, and since its degree is $n$, these are all of its roots.

*Part 2.* First, the rule is exact for every polynomial $r$ of degree at most $n - 1$: by [[thm:fit-interp-unique]], $r$ equals its interpolant $\sum_i r(x_i)\ell_i$, and integrating gives $\int_{-1}^1 r\,dx = \sum_i w_i r(x_i)$. Now let $p$ have degree at most $2n - 1$. Divide by $P_n$: $p = qP_n + r$, with $q$ and $r$ of degree at most $n - 1$. Then $\int_{-1}^1 p\,dx = \int_{-1}^1 qP_n\,dx + \int_{-1}^1 r\,dx = \int_{-1}^1 r\,dx$ by orthogonality. The rule gives $\sum_i w_i\big(q(x_i)P_n(x_i) + r(x_i)\big) = \sum_i w_i r(x_i)$, because $P_n(x_i) = 0$. The two agree.

*Part 3.* Take any nodes $t_1, \ldots, t_n$ and weights, and let $p(x) = \prod_{i=1}^n (x - t_i)^2$, of degree $2n$. The rule gives 0, because $p(t_i) = 0$. But $p \ge 0$ and $p$ is not identically zero, so $\int_{-1}^1 p\,dx > 0$.

For the Gauss rule, let $p$ have degree exactly $2n$ and leading coefficient $a \ne 0$, and let $\pi(x) = \prod_{i=1}^n (x - x_i)^2$. Then $p - a\pi$ has degree at most $2n - 1$, so the rule is exact for it by part 2, and the error for $p$ equals the error for $a\pi$, which is $a\int_{-1}^1 \pi\,dx \ne 0$.

</details>

So the output above is what the theorem predicts: 3 points are exact for $x^5$ but not for $x^6$. On another interval the mapped rule has the same property, since the map $x = \tfrac{a+b}{2} + \tfrac{b-a}{2}t$ does not change the degree of a polynomial.

### Put the points where they are needed {#adaptive}

An **adaptive** method compares two estimates on each interval. If they disagree, it splits the interval and tries again:

::: {.algorithm #alg:adaptive title="Adaptive Simpson: $Q(a, b, \delta)$"}
Input: $f$, an interval $[a, b]$, and a tolerance $\delta$
Output: an approximation of $\int_a^b f(x)\,dx$
$m \gets (a + b)/2$
$S_1 \gets$ Simpson's rule on $[a, b]$
$S_2 \gets$ Simpson's rule on $[a, m]$ plus Simpson's rule on $[m, b]$
if $|S_2 - S_1| < 15\,\delta$ then return $S_2 + (S_2 - S_1)/15$ // Richardson with $p = 4$
return $Q(a, m, \delta/2) + Q(m, b, \delta/2)$
:::

![Adaptive Simpson on a function with a narrow peak, level by level. Step through it. At each level every remaining interval is tested: green ones pass and are kept, orange ones are split in half. Only the intervals near the peak need many levels. The ticks in the last step mark all 81 places where the function was evaluated.](anim:adaptive)

`scipy.integrate.quad` is adaptive too, with a Gauss rule on each interval. It only knows about the points it samples, though, so a narrow spike can fool it:

```{.python .live}
spike = lambda x: np.exp(-((x - 37.3) / 0.01)**2)
print("exact:             ", 0.01 * np.sqrt(np.pi))
print("quad on [0, 1000]: ", quad(spike, 0, 1000)[0])
print("told where to look:", quad(spike, 0, 1000, points=[37.2, 37.4], limit=200)[0])
```

The second line, which misses the spike, comes with no warning. Plot your integrand.

::: {.callout .quiz title="Check yourself"}
1. How many Gauss points are needed to integrate every polynomial of degree 9 exactly?
2. The points $\pm1/\sqrt3$ were found above by asking for exactness up to degree 3. Check that they are the roots of $P_2 \propto x^2 - \tfrac13$, and find the error of the two-point rule for $x^4$ on $[-1, 1]$.
3. Gauss points never include the ends of the interval. Why is that useful for $\int_0^1 x^{-1/2}\,dx$?

<details><summary>Answers</summary>

1. Five, since $2n - 1 \ge 9$ needs $n \ge 5$.
2. $x^2 - \tfrac13 = 0$ at $x = \pm1/\sqrt3$. For $x^4$ the exact integral is $\tfrac25$ and the rule gives $2\cdot\tfrac19 = \tfrac29$, so the error is $\tfrac25 - \tfrac29 = \tfrac{8}{45}$.
3. The integrand is infinite at $x = 0$, so any rule that uses an endpoint fails. A Gauss rule can be applied, though it converges slowly, because the integrand is not smooth.

</details>
:::

## Model-driven: the heat capacity of a solid {#debye}

How much heat does it take to warm a block of copper by one degree? Classical physics says $3R \approx 24.9$ J/(mol·K) at every temperature (the Dulong–Petit law), but at low temperature the measured value falls toward zero. Debye's model explains this by treating the vibrations of the crystal as sound waves. It gives the molar heat capacity as an integral with no closed form:

$$ \frac{C(T)}{3R} = 3\Big(\frac{T}{\Theta}\Big)^3 \int_0^{\Theta/T} \frac{x^4 e^x}{(e^x - 1)^2}\,dx. $$ {#eq:debye}

Here $\Theta$ is the **Debye temperature** of the material; for copper it is about 343 K ([Kittel](L-references.html#kittel)). The model has two limits that we can check exactly, which is what makes it a good test of a quadrature rule:

- **High temperature.** The upper limit $y = \Theta/T$ is small, the integrand is close to $x^2$, and $C/3R \approx 1 - y^2/20$, which tends to 1: the classical value.
- **Low temperature.** The upper limit is large, and the integral approaches $\int_0^\infty = 4\pi^4/15$. So $C/3R \approx \tfrac{4\pi^4}{5}(T/\Theta)^3$, Debye's $T^3$ law.

Before integrating, look at the integrand as written. At $x = 0$ it is $0/0$. For large $x$, $e^x$ overflows, and the formula gives $\infty/\infty$. Just above 0, the subtraction $e^x - 1$ loses digits to cancellation, as in [Chapter 1](01-foundations.html#cancellation). Multiplying top and bottom by $e^{-2x}$ gives $x^4e^{-x}/(1 - e^{-x})^2$, where nothing overflows, and `np.expm1` computes $e^{-x} - 1$ without cancellation. The limit at $0$ is $0$, since the integrand behaves like $x^2$ there.

```{.python .live}
x = np.array([0.0, 1e-8, 400.0, 800.0])
with np.errstate(all="ignore"):
    print("as written:", x**4 * np.exp(x) / (np.exp(x) - 1)**2)

def g(x):
    """x^4 e^x / (e^x - 1)^2, written so that it neither overflows nor divides 0 by 0."""
    x = np.asarray(x, dtype=float)
    safe = np.where(x > 0, x, 1.0)                          # the limit at 0 is 0
    return np.where(x > 0, safe**4 * np.exp(-safe) / np.expm1(-safe)**2, 0.0)

print("rewritten: ", g(x))

nodes, weights = np.polynomial.legendre.leggauss(40)
def heat(T, theta=343.0):
    """Debye heat capacity C/(3R), by a 40-point Gauss rule on [0, theta/T]."""
    y = theta / T
    return 3 / y**3 * (y / 2 * np.sum(weights * g(y / 2 * (nodes + 1))))

print("\n   T (K)   C/3R, Gauss   C/3R, quad   T^3 law      1 - y^2/20")
for T in [10, 50, 100, 200, 343, 1000]:
    y = 343.0 / T
    q = 3 / y**3 * quad(g, 0, y)[0]
    low = f"{4 * np.pi**4 / 5 / y**3:.8f}" if T <= 50 else "    -     "    # each limit only near its range
    high = f"{1 - y**2 / 20:.8f}" if T >= 343 else "    -     "
    print(f"{T:8.0f}   {heat(T):.8f}    {q:.8f}   {low}   {high}")
print("integral to infinity:", quad(g, 0, np.inf)[0], "  exact:", 4 * np.pi**4 / 15)

temps = np.linspace(2, 700, 300)
plt.figure()
plt.plot(temps, [heat(T) for T in temps], label="Debye model")
plt.plot(temps[temps < 90], 4 * np.pi**4 / 5 * (temps[temps < 90] / 343)**3, "--", label="$T^3$ law")
plt.axhline(1, color="gray", ls=":", label="classical value")
plt.xlabel("temperature T (K)"); plt.ylabel("C / 3R for copper"); plt.legend(); plt.tight_layout(); plt.show()
```

Each check tests something different:

- At 10 K the Gauss rule agrees with the $T^3$ law to all printed digits. That checks the rule on a long interval where the integrand is nearly zero beyond $x \approx 20$. At 50 K the law is already 20% too high.
- At 1000 K it agrees with $1 - y^2/20$ to $2.5\times10^{-5}$, the size of the next term, $y^4/560$.
- `quad` and the Gauss rule, two independent methods, agree to eight digits at every temperature.

In between, neither limit applies, and only the integral gives the answer: at room temperature, copper's heat capacity is still about 6% below the classical value.

## Model-driven: which ramp is fastest? {#ramps}

A bead starts from rest and slides without friction down a wire, from the origin to a point $L = 1$ m across and $H = 1$ m down. Which shape of wire gets it there first: a straight line, a parabola, or a quarter circle?

Energy conservation gives the speed at depth $h$ below the start: $v = \sqrt{2gh}$. The time is the integral of distance over speed. For a curve with depth $h(x) = -y(x)$ it is

$$ T = \int_0^L \frac{\sqrt{1 + y'(x)^2}}{\sqrt{2g\,h(x)}}\,dx. $$ {#eq:ramp-time}

The integrand is infinite at $x = 0$, where the bead has no speed yet. The integral is still finite, like $\int_0^1 t^{-1/2}\,dt$ in [Practice Problem 4](#practice). Each ramp gives a different integral:

- **Straight line.** The speed grows steadily, and $T = \sqrt{2(L^2 + H^2)/(gH)}$ exactly.
- **Quarter circle** of radius 1 m, starting straight down and ending level. With the angle $\theta$ as the variable, $ds = R\,d\theta$ and $h = R\sin\theta$, so $T = \sqrt{R/(2g)}\int_0^{\pi/2}(\sin\theta)^{-1/2}\,d\theta$. This integral has no elementary antiderivative. Its value can be written with the gamma function, $\Gamma(1/4)^2/(2\sqrt{2\pi}) = 2.62206$, and that gives a check.
- **Parabola** $y = -H\big(1 - (1 - x/L)^2\big)$, also level at the bottom. Its integral has no elementary antiderivative either. The substitution $x = 1 - \sin\varphi$ turns it into $(2g)^{-1/2}\int_0^{\pi/2}\sqrt{1 + 4\sin^2\varphi}\,d\varphi$, a *complete elliptic integral of the second kind*. That is a tabulated special function, and SciPy evaluates it as `ellipe(-4)`.

**First, the circle, where we know the answer.** A Gauss rule never evaluates the end points, so it does not fail at $\theta = 0$, but it converges slowly. The substitution $\theta = s^2$, $d\theta = 2s\,ds$, turns the integrand into $2s/\sqrt{\sin s^2}$, which tends to 2 as $s \to 0$. That integrand is smooth.

```{.python .live}
exact = 2.6220575542921198          # Gamma(1/4)^2 / (2 sqrt(2 pi))

print("  n   error, plain Gauss   error, after theta = s^2")
for n in [5, 10, 20, 40]:
    nodes, weights = np.polynomial.legendre.leggauss(n)
    b = np.pi / 2;  th = b / 2 * (nodes + 1)
    plain = b / 2 * np.sum(weights / np.sqrt(np.sin(th)))
    b = np.sqrt(np.pi / 2);  s = b / 2 * (nodes + 1)
    smooth = b / 2 * np.sum(weights * 2 * s / np.sqrt(np.sin(s**2)))
    print(f"{n:3d}   {abs(plain - exact):.2e}             {abs(smooth - exact):.2e}")
```

Without the substitution, doubling $n$ only halves the error. After it, 20 points reach rounding error. When an integrand blows up at an end, remove the blow-up before choosing a rule.

**Now the race.** `quad` copes with a $t^{-1/2}$ end point on its own, and the Gauss rule after substitution gives a second, independent value for each integral.

```{.python .live}
from scipy.special import ellipe
grav, L, H = 9.81, 1.0, 1.0

def parabola_speed(x):                       # integrand of the ramp-time integral, for the parabola
    slope = 2 * H / L * (1 - x / L)
    depth = H * (x / L) * (2 - x / L)
    return np.sqrt(1 + slope**2) / np.sqrt(2 * grav * depth)

nodes, weights = np.polynomial.legendre.leggauss(40)
s = np.sqrt(L) / 2 * (nodes + 1)             # x = s^2 removes the blow-up at x = 0
t_par_gauss = np.sqrt(L) / 2 * np.sum(weights * 2 * s * parabola_speed(s**2))

t_line = np.sqrt(2 * (L**2 + H**2) / (grav * H))
t_circle = np.sqrt(H / (2 * grav)) * quad(lambda th: 1 / np.sqrt(np.sin(th)), 0, np.pi / 2)[0]
t_par = quad(parabola_speed, 0, L)[0]
t_par_elliptic = ellipe(-4) / np.sqrt(2 * grav)        # valid for L = H = 1 only

print(f"straight line : {t_line:.4f} s   (exact formula)")
print(f"parabola      : {t_par:.4f} s   (quad)   {t_par_gauss:.4f} s   (Gauss, 40 points)   {t_par_elliptic:.4f} s   (elliptic)")
print(f"quarter circle: {t_circle:.4f} s   (quad)   {np.sqrt(H / (2 * grav)) * exact:.4f} s   (gamma function)")
```

The straight line, the shortest path, is the slowest, at 0.639 s. The curves drop steeply first and use the speed they gain. The quarter circle, 0.592 s, beats the parabola, 0.595 s, by a few milliseconds. Nothing in the three formulas makes that obvious. All the methods agree on every printed digit.

The fastest curve of all is a **cycloid**, the path of a point on a rolling wheel. This was Johann Bernoulli's *brachistochrone* problem of 1696, and its proof belongs to the calculus of variations. The cycloid $x = r(\theta - \sin\theta)$, $y = -r(1 - \cos\theta)$ reaches the end point at the angle $\theta_1$ that solves $(\theta - \sin\theta)/(1 - \cos\theta) = L/H$, and the time is $\theta_1\sqrt{r/g}$. Finding $\theta_1$ is a root-finding problem of [Chapter 2](02-roots.html). Here $\theta_1 = 2.412$, $r = 0.573$ m, and the time is 0.583 s.

## Data-driven: integrating measurements {#sampled}

With data you cannot choose the points. The trapezoid rule handles uneven spacing directly. Suppose that a sensor gives the skier's power output at irregular times. (The numbers are invented for practice.) Energy is the integral of power:

$$ E = \int_0^T P(t)\,dt \approx \sum_i \frac{P_i + P_{i+1}}{2}\,(t_{i+1} - t_i). $$ {#eq:uneven-trapezoid}

![The trapezoid rule on unevenly spaced measurements. Wide gaps count for more, which the plain average of the readings ignores.](fig:energy)

```{.python .live}
from scipy.integrate import trapezoid, cumulative_trapezoid
minutes = np.array([0, 2, 5, 7, 11, 15, 18, 24, 30])
watts = np.array([120, 180, 210, 260, 240, 300, 220, 190, 110])

energy = trapezoid(watts, 60 * minutes) / 1000
running = cumulative_trapezoid(watts, 60 * minutes, initial=0) / 1000
print(f"energy: {energy:.0f} kJ,  average power: {1000 * energy / (60 * 30):.0f} W")
print(f"average of the readings alone: {watts.mean():.0f} W")
print("half of the energy was used by minute", round(np.interp(energy / 2, running, minutes), 1))
```

The plain average of the readings ignores the uneven spacing, so it answers a different question. Integration is kind to noise: random errors partly cancel in a sum, while differentiation amplifies them.

## Monte Carlo integration {#monte-carlo}

An integral is an average times a volume. So take $N$ random points in the region, average $f$, and multiply by the volume $V$:

$$ \int_\Omega f\,dV \approx \hat I = \frac VN\sum_{i=1}^N f(\mathbf x_i), \qquad \operatorname{se}(\hat I) = \frac{V\sigma_f}{\sqrt N}. $$ {#eq:monte-carlo}

Here $\sigma_f$ is the standard deviation of $f$ over the region, which we estimate from the sample. The formula follows because the variance of an average of $N$ independent values is $\sigma_f^2/N$.

::: {.theorem #thm:quad-mc title="Monte Carlo standard error"}
Let $\Omega$ be a region of volume $V$, let $\mathbf x_1, \ldots, \mathbf x_N$ be independent and uniformly distributed in $\Omega$, and let $\int_\Omega f^2\,dV$ be finite. Write $I = \int_\Omega f\,dV$, $\mu_f = I/V$ and $\sigma_f^2 = \tfrac1V\int_\Omega (f - \mu_f)^2\,dV$. Then the estimate $\hat I$ in [[eq:monte-carlo]] satisfies
$$ \operatorname{E}[\hat I] = I, \qquad \operatorname{sd}(\hat I) = \frac{V\sigma_f}{\sqrt N}. $$
Moreover, if $\sigma_f > 0$, then as $N \to \infty$ (by the central limit theorem, stated without proof in [Appendix A.5](Q-probability.html#mean)) the distribution of $(\hat I - I)\big/(V\sigma_f/\sqrt N)$ approaches the standard normal distribution. So for large $N$, $\hat I$ is within two standard errors of $I$ about 95% of the time.
:::

<details class="proof"><summary>Proof</summary>

Let $Y_i = f(\mathbf x_i)$. Since $\mathbf x_i$ is uniform on $\Omega$, its density is $1/V$ there, so $\operatorname{E}[Y_i] = \tfrac1V\int_\Omega f\,dV = \mu_f$ and $\operatorname{Var}(Y_i) = \tfrac1V\int_\Omega (f - \mu_f)^2\,dV = \sigma_f^2$, which is finite because $\int_\Omega f^2\,dV$ is. By linearity of expectation, $\operatorname{E}[\hat I] = \tfrac VN\cdot N\mu_f = I$. The $Y_i$ are independent, so the variance of their sum is the sum of their variances, $N\sigma_f^2$. Hence $\operatorname{Var}(\hat I) = \tfrac{V^2}{N^2}\cdot N\sigma_f^2 = V^2\sigma_f^2/N$. Take the square root.

</details>

In practice $\sigma_f$ is unknown, and [[alg:monte-carlo]] replaces it by the sample standard deviation $s$. The theorem then holds approximately, and the approximation is poor when $N$ is small or when few samples land where $f$ is large.

::: {.algorithm #alg:monte-carlo title="Monte Carlo integration"}
Input: $f$, a region $\Omega$ of volume $V$ that we can sample uniformly, and $N$
Output: an estimate of the integral and its standard error
for $i = 1, \ldots, N$ do
  draw $\mathbf x_i$ uniformly from $\Omega$
  $f_i \gets f(\mathbf x_i)$
$\bar f \gets \tfrac1N\sum f_i$, $s^2 \gets \tfrac{1}{N-1}\sum(f_i - \bar f)^2$
return $V\bar f$, with standard error $Vs/\sqrt N$
:::

![Left: estimating $\pi$ from the share of random points that fall in a quarter circle. Right: ten independent runs. The errors stay near the standard-error line $4\sqrt{p(1-p)/N}$, with $p = \pi/4$, which falls like $1/\sqrt N$.](fig:monte-carlo)

One hundred times more work gives one more digit. That is poor in one dimension. But the rate **does not depend on the dimension**, while a grid with 10 points per axis needs $10^d$ points in $d$ dimensions.

The volume of the unit ball in $d$ dimensions is $\pi^{d/2}/\Gamma(d/2+1)$, which gives us a test:

```{.python .live}
d = 5   #@ slider 2 10 1
from scipy.special import gamma
exact = np.pi**(d / 2) / gamma(d / 2 + 1)
print(f"dimension {d}, exact volume {exact:.4f}")
print("       N    estimate   standard error   actual error")
for N in [100, 1000, 10_000, 100_000]:
    inside = np.sum(rng.uniform(-1, 1, (N, d))**2, axis=1) < 1
    estimate, se = 2**d * inside.mean(), 2**d * inside.std(ddof=1) / np.sqrt(N)
    print(f"{N:8d} {estimate:10.4f} {se:12.4f} {abs(estimate - exact):15.4f}")
```

Raise the dimension to 10 and look at small $N$. With few or no points inside the ball, the standard error is unreliable too.

A Monte Carlo answer always needs its standard error. A number without one is not finished.

::: {.callout .quiz title="Check yourself"}
1. A Monte Carlo estimate has standard error 0.02. How many times more points are needed to bring it to 0.01?
2. A run that estimates $\pi$ gives $3.10$ with standard error $0.02$. Is something wrong with the code?
3. Why does Monte Carlo beat a product of one-dimensional rules in 20 dimensions, although it loses badly in one?

<details><summary>Answers</summary>

1. Four times, since the standard error falls like $1/\sqrt N$.
2. Not necessarily. The error, $0.042$, is about 2.1 standard errors, and by the central limit theorem an error that large happens about 4% of the time. Rerun with a different seed or more points before deciding.
3. A product rule with $k$ points per axis needs $k^{20}$ evaluations, and its accuracy for a given total number of points $N$ degrades as the dimension grows. The Monte Carlo standard error $V\sigma_f/\sqrt N$ has no explicit dependence on the dimension.

</details>
:::

::: {.callout .next title="Where this leads"}
The error of the trapezoid rule has a full expansion in even powers of $h$, the Euler–Maclaurin formula. Its coefficients involve odd derivatives of $f$ at the two ends, which explains both Romberg integration and the very fast convergence for smooth periodic functions seen above. Gaussian quadrature belongs to the theory of orthogonal polynomials, and P. J. Davis and P. Rabinowitz, *Methods of Numerical Integration* (2nd edition, Academic Press, 1984), is the classic reference for both. Automatic differentiation computes derivatives of a program to rounding accuracy with no step size, and quasi-Monte Carlo methods use evenly spread points to beat the $1/\sqrt N$ rate for smooth integrands. The ODE methods of [Chapter 8](08-odes.html) are quadrature rules applied one step at a time, and the finite differences of this chapter return for boundary value problems in [Chapter 8](08-odes.html#bvp).
:::

## Summary

| Task | Good first choice | Check |
|:---|:---|:---|
| Derivative of a function | centered difference, $h \approx 10^{-5}$ times the scale of $x$ | Richardson |
| Deriving or checking a formula | SymPy: `series`, `solve`, `diff` | compare with `lambdify` on a known function |
| Derivative of noisy data | fit a smooth curve, then differentiate | vary the smoothing |
| Integral of a smooth function | `quad` | plot it; compare with a rule |
| Integrand that overflows or is $0/0$ | rewrite it algebraically; `np.expm1`, `np.log1p` | evaluate it at the ends; known limits |
| Integrand infinite at an end, like $t^{-1/2}$ | substitute $t = s^2$; `quad` | two methods agree; a case with a known value |
| Integral of measurements | trapezoid rule | coarsen the data and compare |
| Many dimensions | Monte Carlo | standard error |

**References and further reading** (optional; full details in [Appendix C.5](L-references.html)): [Brown](L-references.html#brown), Ch. 13, 14, 16 and 17.6; [Stanescu and Lee](L-references.html#stanescu), Ch. 7 and 9; [Mitsotakis](L-references.html#mitsotakis), Ch. 7 and 8.1; [Smith](L-references.html#smith), 7.1–7.4; [Kutz](L-references.html#kutz), Ch. 3.

## Practice problems {#practice}

These problems are similar in scope to exam questions: about 10–15 minutes each, by hand with a calculator, without a computer. A solution is hidden under each one.

**Problem 1 (Physics: velocity and acceleration from positions).** A cart's position is recorded every 0.1 s (hypothetical data):

| $t$ (s) | 0 | 0.1 | 0.2 | 0.3 | 0.4 |
|:--|:--|:--|:--|:--|:--|
| $x$ (m) | 0.000 | 0.052 | 0.108 | 0.168 | 0.232 |

(a) Estimate the velocity at $t = 0.2$ s with the centered formula from the table of formulas.

(b) Estimate the acceleration at $t = 0.2$ s with the centered second-difference formula.

(c) Estimate the velocity at $t = 0$ with the one-sided formula from the table of formulas.

(d) These data happen to lie exactly on a quadratic. Use the error terms in the table of formulas to explain why all three estimates in (a)–(c) are then exact.

(e) Real positions carry independent errors of standard deviation $\sigma = 1$ mm. Derive the standard deviation of the centered velocity, and evaluate it for $h = 0.1$ s.

(f) With the same errors, derive the standard deviation of the second-difference acceleration, and evaluate it for $h = 0.1$ s.

<details><summary>Solution</summary>

(a) $v(0.2) \approx (0.168 - 0.052)/0.2 = 0.58$ m/s.

(b) $a(0.2) \approx (0.168 - 2\cdot0.108 + 0.052)/0.01 = 0.004/0.01 = 0.40$ m/s².

(c) $v(0) \approx (-3\cdot0 + 4\cdot0.052 - 0.108)/0.2 = 0.50$ m/s.

(d) The errors are $\tfrac{h^2}{6}f'''$, $\tfrac{h^2}{12}f^{(4)}$ and $-\tfrac{h^2}{3}f'''$. For a quadratic, $f''' = f^{(4)} = 0$, so the formulas are exact. (Indeed $x = 0.5t + 0.2t^2$, with $v = 0.5 + 0.4t$ and $a = 0.4$.)

(e) For independent errors, $\operatorname{Var}(\sum_i c_i e_i) = \sigma^2\sum_i c_i^2$. The centered velocity has coefficients $\pm\tfrac1{2h}$, so its standard deviation is $\sigma\sqrt2/(2h) = \sigma/(\sqrt2\,h) = 0.0071$ m/s.

(f) By the same variance formula, the second difference has coefficients $1, -2, 1$ divided by $h^2$, so its standard deviation is $\sqrt6\,\sigma/h^2 = 0.24$ m/s², more than half of the true acceleration. A second derivative amplifies noise by $1/h^2$, not $1/h$.

</details>

**Problem 2 (Materials science: stretching a polymer).** A single polymer chain can be pulled by the tip of an atomic force microscope. For a chain of contour length $L_c$ and persistence length $P$ (the length over which it stays roughly straight), the worm-like-chain model gives the force at extension $x$ approximately as ([Marko and Siggia](L-references.html#marko-siggia))
$$ F = \frac{kT}{P}\,f(s), \qquad f(s) = \frac{1}{4(1 - s)^2} - \frac14 + s, \qquad s = \frac{x}{L_c}. $$
So the work to stretch the chain to $s = 0.8$ is $W = L_c\,\dfrac{kT}{P}\displaystyle\int_0^{0.8} f(s)\,ds$. Here is $f$ to four decimals:

| $s$ | 0 | 0.2 | 0.4 | 0.6 | 0.8 |
|:--|:--|:--|:--|:--|:--|
| $f(s)$ | 0 | 0.3406 | 0.8444 | 1.9125 | 6.8000 |

(a) Compute the trapezoid estimates $T_2$ ($h = 0.4$) and $T_4$ ($h = 0.2$) of $\int_0^{0.8}f\,ds$.

(b) Compute Simpson's estimate $S_4$.

(c) Apply Richardson extrapolation [[eq:richardson]] with $p = 2$ to $T_2$ and $T_4$.

(d) Use the extrapolation of (c) to estimate the error of $T_4$.

(e) The function $f$ is convex. Is the sign of your estimate in (d) consistent with [[thm:quad-composite]]?

(f) Integrate $f$ exactly.

(g) Using (f), how large are the true errors of $T_4$ and $S_4$?

(h) Why does the estimate of (d) fall short? (Compare $f''(s) = \tfrac32(1 - s)^{-4}$ at the two ends.)

(i) For a chain with $L_c = 1$ µm and $P = 1$ nm, the prefactor is $L_c\,kT/P = 1000\,kT$. What is the work $W$ then?

<details><summary>Solution</summary>

(a) $T_2 = 0.4\,(0/2 + 0.8444 + 6.8/2) = 1.6978$. $T_4 = 0.2\,(0/2 + 0.3406 + 0.8444 + 1.9125 + 6.8/2) = 1.2995$.

(b) $S_4 = \tfrac{0.2}{3}\,(0 + 4\cdot0.3406 + 2\cdot0.8444 + 4\cdot1.9125 + 6.8) = 1.1667$.

(c) $T_4 + (T_4 - T_2)/3 = 1.2995 - 0.1328 = 1.1667$, which is $S_4$ again (Richardson with $p = 2$ on the trapezoid rule is always Simpson's rule).

(d) The estimated error of $T_4$ is $(T_4 - T_2)/3 \approx -0.133$: the exact value is smaller.

(e) For convex $f$, the theorem gives exact minus $T$ equal to $-\tfrac{b-a}{12}h^2f''(\xi) < 0$, so the trapezoid rule overestimates. The signs agree.

(f) An antiderivative is $\dfrac{1}{4(1 - s)} - \dfrac s4 + \dfrac{s^2}{2}$, so the integral is $(1.25 - 0.2 + 0.32) - 0.25 = 1.12$.

(g) The true errors are $1.12 - 1.2995 \approx -0.180$ for $T_4$ and $1.12 - 1.1667 \approx -0.047$ for $S_4$.

(h) The estimate $-0.133$ has the right sign but is too small, because it assumes the error is $Ch^2$ with the *same* $C$ at $h = 0.4$ and $0.2$. Here $f'' = 1.5$ at $s = 0$ but $1.5/0.2^4 = 937.5$ at $s = 0.8$: $f$ has a pole at $s = 1$, and with $h = 0.4$ the step is not small compared with the distance to it. (With finer steps the trapezoid errors shrink by $3.2$, $3.6$ and $3.9$ as $h$ halves, approaching the $4$ that the theory predicts.)

(i) The work is $1.12 \times 1000\,kT = 1120\,kT$, about $4.6\times10^{-18}$ J at room temperature, where $kT \approx 4.1\times10^{-21}$ J.

</details>

**Problem 3 (Astronomy: the energy of a stellar flare).** During a flare, a star's luminosity rises above its usual level. The extra luminosity, in units of $10^{21}$ W, is sampled every 2 minutes (hypothetical data): $0, 6, 4, 2, 1$. The energy of the flare is the integral of the extra luminosity over time. A student wrote this function and tested it on $x^2$. Read the code and its printed output below.

```python
import numpy as np

def simpson(y, h):
    """Composite Simpson rule for samples y[0], ..., y[n] spaced h apart, n even."""
    w = np.ones(len(y))
    w[1:-1:2] = 2
    w[2:-1:2] = 4
    return h / 3 * np.sum(w * y)

x = np.linspace(0, 2, 5)
print(simpson(x**2, 0.5))      # the exact integral is 8/3
```

```
2.1666666666666665
```

(a) Simpson's rule should be exact for $x^2$. Find the bug.

(b) Write the corrected lines.

(c) Check by hand that the corrected rule gives $8/3$.

(d) With the corrected rule, compute the flare's energy in joules.

(e) Compute the energy with the trapezoid rule on the same samples, and compare it with (d).

(f) The two estimates differ by about 9%. What does that suggest about the 2-minute sampling?

(g) What would you do to check the answer?

<details><summary>Solution</summary>

(a) The weights are swapped: the odd-numbered samples need weight 4, and the even-numbered inner samples weight 2.

(b) The corrected lines are `w[1:-1:2] = 4` and `w[2:-1:2] = 2`.

(c) By hand, $\tfrac{0.5}{3}(0 + 4\cdot0.25 + 2\cdot1 + 4\cdot2.25 + 4) = \tfrac{0.5}{3}\cdot16 = \tfrac83$. (The buggy version gives $\tfrac{0.5}{3}(0 + 0.5 + 4 + 4.5 + 4) = \tfrac{0.5}{3}\cdot 13 = 2.1667$.)

(d) $h = 120$ s. Simpson: $\tfrac{120}{3}(0 + 4\cdot6 + 2\cdot4 + 4\cdot2 + 1) = 40\cdot41 = 1640$, so the energy is $1.64\times10^{24}$ J.

(e) Trapezoid: $120\,(0 + 6 + 4 + 2 + 1/2) = 1500$, so $1.50\times10^{24}$ J, less than Simpson's estimate.

(f) For a smooth, well-resolved integrand the two rules agree much more closely, since their errors are $O(h^2)$ and $O(h^4)$. A 9% difference suggests that the fast rise of the flare, between the first two samples, is not resolved. The error formulas assume that the derivatives are moderate on the scale of $h$.

(g) Sample more often, or compare the estimates from every second sample with those from all samples, as in Richardson extrapolation.

</details>

**Problem 4 (Geology: heat lost by the ocean floor).** In the half-space cooling model of oceanic lithosphere, the heat flux through the sea floor is proportional to $t^{-1/2}$, where $t$ is the age of the floor. The total heat lost per unit area up to age $T$ is $\int_0^T C\,t^{-1/2}\,dt$. In scaled units, the code below applies the midpoint rule to $\int_0^1 t^{-1/2}\,dt = 2$.

```python
import numpy as np

def midpoint(f, a, b, n):
    h = (b - a) / n
    return h * np.sum(f(a + h * (np.arange(n) + 0.5)))

q = lambda t: 1 / np.sqrt(t)         # heat flux, scaled; exact integral on [0, 1] is 2
previous = None
for n in [4, 16, 64, 256, 1024]:
    e = abs(midpoint(q, 0, 1, n) - 2)
    print(f"{n:5d}  {e:.4f}" + ("" if previous is None else f"  {np.log(previous / e) / np.log(4):.2f}"))
    previous = e
```

```
    4  0.3012
   16  0.1511  0.50
   64  0.0756  0.50
  256  0.0378  0.50
 1024  0.0189  0.50
```

(a) Why does the code use the midpoint rule and not the trapezoid rule?

(b) What does the third column measure?

(c) Why does the formula for the third column divide by $\log 4$?

(d) The midpoint rule is second order. Why is the observed order 0.5?

(e) Use the trend in the table to estimate how many intervals would give an error of $10^{-6}$.

(f) Substitute $t = s^2$ and show that the integral becomes one that the midpoint rule computes exactly with $n = 1$.

<details><summary>Solution</summary>

(a) The trapezoid rule needs $q(0)$, which is infinite. The midpoint rule never evaluates the end points.

(b) The third column is the observed order $p$.

(c) The number of intervals $n$ grows by a factor of 4 between rows, so $e \propto n^{-p}$ gives $p = \log(e_{\text{old}}/e_{\text{new}})/\log 4$.

(d) The second-order error formula needs $q''$ continuous on $[0, 1]$, but $q''(t) = \tfrac34t^{-5/2}$ is unbounded near 0. The error is dominated by the first interval, and falls only like $n^{-1/2}$.

(e) From $e \approx 0.0189\sqrt{1024/n}$, an error of $10^{-6}$ needs $n \approx 1024\,(0.0189/10^{-6})^2 \approx 3.7\times10^{11}$ intervals, which is far too many.

(f) With $t = s^2$, $dt = 2s\,ds$, and $\int_0^1 t^{-1/2}\,dt = \int_0^1 s^{-1}\cdot 2s\,ds = \int_0^1 2\,ds$. The integrand is the constant 2, and every rule in this chapter, including the midpoint rule with $n = 1$, gives exactly 2. In general the substitution removes a $t^{-1/2}$ singularity at an end point.

</details>

**Problem 5 (Chemistry: a reaction rate from concentration readings).** A spectrometer reads the concentration $c(t)$ of a reactant with an error of at most $\eta = 5\times10^{-4}$ mol/L. In this experiment $|c''| \le 4\times10^{-5}$ mol/(L s²) and $|c'''| \le 8\times10^{-7}$ mol/(L s³). (These bounds hold for the hypothetical first-order decay $c = 0.10\,e^{-0.02t}$.) The rate is $-c'(t)$, and readings can be taken at any time.

(a) Show that the forward difference has error at most $\tfrac h2M_2 + 2\eta/h$, where $M_2$ is the bound on $|c''|$ given above. To do so, split the error into the truncation error of [[thm:quad-fd-error]] and two reading errors of at most $\eta$ each, divided by $h$, as in the optional proof of [[thm:quad-fd-step]].

(b) Find the step that minimizes the bound of (a).

(c) Evaluate the best step and the bound at $t = 0$.

(d) Compare the bound of (c) with the true rate at $t = 0$, $0.02\cdot0.10 = 2\times10^{-3}$ mol/(L s).

(e) At $t = 20$ s you can use a centered difference. Find its best step and error bound, with $M_3$ the bound on $|c'''|$ given above.

(f) Compare the bound of (e) with the rate at $t = 20$ s, $1.34\times10^{-3}$ mol/(L s).

<details><summary>Solution</summary>

(a) The computed quotient is $\big(c(h) + \delta_1 - c(0) - \delta_0\big)/h$. Its error is the truncation error $\tfrac h2c''(\xi)$, at most $\tfrac h2M_2$, plus $(\delta_1 - \delta_0)/h$, at most $2\eta/h$.

(b) Setting the derivative $\tfrac12M_2 - 2\eta/h^2$ to zero gives $h^* = 2\sqrt{\eta/M_2}$, and the bound there is $2\sqrt{\eta M_2}$.

(c) $\eta/M_2 = 12.5$ s², so $h^* = 2\sqrt{12.5} \approx 7.1$ s. The bound is $2\sqrt{5\times10^{-4}\cdot4\times10^{-5}} = 2\sqrt{2\times10^{-8}} \approx 2.8\times10^{-4}$ mol/(L s).

(d) The bound is about 14% of the rate.

(e) $h^* = (3\eta/M_3)^{1/3} = (1875)^{1/3} \approx 12.3$ s, and the bound is $\tfrac12M_3^{1/3}(3\eta)^{2/3} \approx 6.1\times10^{-5}$ mol/(L s).

(f) The bound is about 4.5% of the rate. With noisy readings, even the best step gives only one or two correct digits, much worse than with rounding errors alone.

</details>

**Problem 6 (Neuroscience: the charge carried by a synaptic current).** A synaptic current is modeled, on $0 \le t \le 4$ ms, by the hypothetical cubic $I(t) = 3t(4 - t)^2$ pA. The charge is $Q = \int_0^4 I\,dt$, in pA·ms, which is femtocoulombs (fC).

(a) Compute $Q$ exactly.

(b) How many Gauss points does [[thm:quad-gauss]] say are needed to get $Q$ exactly?

(c) This code should apply the two-point Gauss rule, but it prints `32.0`.

```python
nodes, weights = np.polynomial.legendre.leggauss(2)
gauss = lambda f, a, b: np.sum(weights * f((a + b) / 2 + (b - a) / 2 * nodes))
I = lambda t: 3 * t * (4 - t)**2          # pA, with t in ms
print(gauss(I, 0, 4))
```

Find the bug.

(d) Write the corrected line.

(e) If the current were modeled by a polynomial of degree 4 instead, would the two-point rule still be exact? Justify your answer with the error for $x^4$ on $[-1, 1]$.

<details><summary>Solution</summary>

(a) $I = 3(16t - 8t^2 + t^3)$, so $Q = 3\big(8t^2 - \tfrac83t^3 + \tfrac14t^4\big)\big|_0^4 = 3(128 - 170.67 + 64) = 64$ fC.

(b) The degree is 3, and $2n - 1 \ge 3$ needs $n = 2$ points.

(c) The factor $dt = \tfrac{b-a}{2}\,dx$ from the change of interval, with $x \in [-1, 1]$ the Gauss variable, is missing, so the result is too small by $\tfrac{b-a}{2} = 2$.

(d) The corrected line is

```python
gauss = lambda f, a, b: (b - a) / 2 * np.sum(weights * f((a + b) / 2 + (b - a) / 2 * nodes))
```

which prints 64.0, up to rounding.

(e) No. The two-point rule gives $\tfrac29$ for $\int_{-1}^1 x^4\,dx = \tfrac25$, an error of $\tfrac8{45}$, as part 3 of [[thm:quad-gauss]] predicts for degree $2n = 4$. By the last sentence of part 3, no polynomial of degree exactly 4 is integrated exactly by the two-point rule. Three points would be exact.

</details>

**Problem 7 (Biology: the volume of a cell nucleus).** A nucleus is modeled as an ellipsoid with semi-axes $a = 4$, $b = 3$ and $c = 2$ micrometers (hypothetical values). Its volume is estimated by hit-or-miss Monte Carlo: draw points uniformly in the box $[-a, a]\times[-b, b]\times[-c, c]$ and count the fraction inside. The exact volume is $\tfrac43\pi abc \approx 100.53$ µm³. Read the code below and its printed output.

```python
import numpy as np
rng = np.random.default_rng(0)
a, b, c = 4.0, 3.0, 2.0                       # semi-axes in micrometers
box = 8 * a * b * c                           # volume of the box [-a, a] x [-b, b] x [-c, c]
for N in [100, 10_000, 1_000_000]:
    p = rng.uniform(-1, 1, (N, 3)) * [a, b, c]
    inside = (p[:, 0] / a)**2 + (p[:, 1] / b)**2 + (p[:, 2] / c)**2 < 1
    est = box * inside.mean()
    se = box * inside.std(ddof=1) / np.sqrt(N)
    print(f"{N:9d}  {est:8.2f}  {se:6.2f}")
```

```
      100     86.40    9.60
    10000    101.40    0.96
  1000000    100.54    0.10
```

(a) Here $f$ is 1 inside the ellipsoid and 0 outside. Let $p$ be the fraction of the box inside the ellipsoid. Show that $\sigma_f^2 = p(1 - p)$.

(b) Use (a) and [[thm:quad-mc]] to write the standard error of the estimate.

(c) Show that $p = \pi/6$ for every $a$, $b$ and $c$.

(d) Compute the standard error for $N = 10^4$.

(e) Compute the number of points needed for a standard error of 0.1 µm³.

(f) Is each line of the output consistent with the exact volume?

(g) What does the table show about the cost of each extra digit?

<details><summary>Solution</summary>

(a) $\mu_f = p$, and $f^2 = f$, so $\sigma_f^2 = \tfrac1V\int f^2\,dV - \mu_f^2 = p - p^2 = p(1 - p)$.

(b) The standard error is $V\sqrt{p(1 - p)/N}$, where $V = 8abc$ is the volume of the box.

(c) $p = \tfrac43\pi abc/(8abc) = \pi/6 \approx 0.5236$.

(d) From (c), $p(1 - p) \approx 0.2494$. With $V = 192$ µm³ and $N = 10^4$, the standard error is $192\sqrt{0.2494}/100 \approx 0.96$ µm³, which matches the printed value.

(e) A standard error of 0.1 µm³ needs $N = 192^2\cdot0.2494/0.1^2 \approx 9.2\times10^5$ points.

(f) The errors are $14.1$, $0.87$ and $0.01$ µm³, that is, about 1.5, 0.9 and 0.1 standard errors. All are consistent with the exact value.

(g) Each factor of 100 in $N$ divides the standard error by 10, so each extra digit costs 100 times as many points.

</details>

**Problem 8 (Geophysics: acceleration from a GPS station).** A GPS receiver records the height $f(t)$ of a point on the ground every $h$ seconds, and its acceleration is $f''(t)$. Two formulas are available:

$$ C = \frac{f(t+h) - 2f(t) + f(t-h)}{h^2}, \qquad B = \frac{f(t+2h) - 2f(t+h) + f(t)}{h^2}. $$

The formula $B$ uses only readings at $t$ and later. A student expanded both with SymPy, as in the section [Let the computer do the algebra](#symbolic), and the code printed

```
h**2*Derivative(f(x), (x, 4))/12 + Derivative(f(x), (x, 2))
7*h**2*Derivative(f(x), (x, 4))/12 + h*Derivative(f(x), (x, 3)) + Derivative(f(x), (x, 2))
```

for $C$ and $B$, in that order.

(a) From the printed output, give the leading error term and the order of each formula.

(b) Using Taylor series, show that $f(t+2h) - 2f(t+h) + f(t) = h^2f''(t) + h^3f'''(t) + O(h^4)$, which confirms the $h$ term of $B$.

(c) For $f(t) = t^3$ at $t = 1$ with $h = 0.1$, compute the errors of $C$ and $B$.

(d) Compare each error with the leading error term from (a).

(e) Explain why a station that reports the acceleration at its newest reading cannot use $C$.

(f) The mirror image of $B$ is $\big(f(t) - 2f(t-h) + f(t-2h)\big)/h^2$, which uses the newest reading and the two before it. What is its leading error term?

<details><summary>Solution</summary>

(a) $C = f'' + \tfrac{h^2}{12}f^{(4)} + \cdots$: error $\tfrac{h^2}{12}f^{(4)}$, order 2. $B = f'' + hf''' + \cdots$: error $hf'''$, order 1.

(b) $f(t+h) = f + hf' + \tfrac{h^2}{2}f'' + \tfrac{h^3}{6}f''' + O(h^4)$ and $f(t+2h) = f + 2hf' + 2h^2f'' + \tfrac43h^3f''' + O(h^4)$. Then $f(t+2h) - 2f(t+h) + f(t)$ has $f$-coefficient $1 - 2 + 1 = 0$, $f'$-coefficient $(2 - 2)h = 0$, $f''$-coefficient $(2 - 1)h^2 = h^2$ and $f'''$-coefficient $(\tfrac43 - \tfrac13)h^3 = h^3$.

(c) The exact value is $f''(1) = 6$. $C = (1.331 - 2 + 0.729)/0.01 = 6.0$, with error 0. $B = (1.728 - 2.662 + 1)/0.01 = 6.6$, with error $0.6$.

(d) For a cubic $f^{(4)} = 0$, so the error term of $C$ is zero, as observed. The error term of $B$ is $hf''' = 0.1 \cdot 6 = 0.6$, exactly the observed error, since its next term, $\tfrac{7h^2}{12}f^{(4)}$, is also zero.

(e) $C$ needs the reading at $t + h$, which does not exist yet when $t$ is the newest time.

(f) Replace $h$ by $-h$ in $B$: the error becomes $-hf'''$, so the formula is still first order. The station accepts a first-order error in exchange for an answer now.

</details>

**Problem 9 (Food science: how much heating did a can get?).** In canning, the killing power of heat at temperature $T$ (°C) is measured by the **lethal rate** $L(T) = 10^{(T - 121.1)/10}$: one minute at $121.1$ °C counts as one minute, and one minute $10$ °C cooler counts as a tenth of a minute. The total, $F_0 = \int L(T(t))\,dt$ in minutes, is the **lethality** of the process. A probe at the center of a can recorded (hypothetical data):

| time $t$ (min) | 0 | 5 | 10 | 15 | 20 | 25 | 30 |
|:--|:--|:--|:--|:--|:--|:--|:--|
| center temperature $T$ (°C) | 101.1 | 111.1 | 116.1 | 119.1 | 121.1 | 116.1 | 106.1 |

Use $10^{-0.5} = 0.316$, $10^{-0.2} = 0.631$, $10^{-1.5} = 0.0316$ and $10^{0.1} = 1.26$.

(a) Compute the lethal rate at each time.

(b) Estimate $F_0$ with the trapezoid rule [[eq:trapezoid]].

(c) Estimate $F_0$ with Simpson's rule [[eq:simpson]].

(d) The two estimates differ. Explain which one you would report, and why.

(e) The process must reach $F_0 \ge 6$ min (a hypothetical target). Is the target met?

(f) Suppose the reading at $20$ min was $1$ °C too low. By what factor does that change the lethal rate there?

(g) Explain why the readings below $110$ °C hardly matter to $F_0$.

<details><summary>Solution</summary>

(a) $L = 0.01, 0.1, 0.316, 0.631, 1, 0.316, 0.0316$.

(b) With $h = 5$ min,
$$
\begin{aligned} F_0 &\approx 5\,\big[\tfrac12(0.01) + 0.1 + 0.316 + 0.631 + 1 + 0.316 + \tfrac12(0.0316)\big] \\ &= 5 \times 2.384 = 11.92 \text{ min}. \end{aligned}
$$

(c)
$$
\begin{aligned} F_0 &\approx \tfrac53\,\big[0.01 + 4(0.1) + 2(0.316) + 4(0.631) \\ &\qquad + 2(1) + 4(0.316) + 0.0316\big] \\ &= \tfrac53 \times 6.862 = 11.44 \text{ min}. \end{aligned}
$$

(d) Simpson's rule, about $11.4$ min. Both rules use the same seven readings, but Simpson's rule is exact for cubics while the trapezoid rule is exact only for lines, and $L$ is strongly curved near its peak. The difference, about $0.5$ min, also says the error in the trapezoid value is of that size.

(e) Yes, easily: both estimates are near twice the target.

(f) $10^{0.1} \approx 1.26$: the true lethal rate at $20$ min is 26% larger than the one computed. Small temperature errors near the peak matter.

(g) Their lethal rates are $0.01$ to $0.03$, so each contributes less than a fifth of a minute out of about $11$. Ten degrees below $121.1$ °C, the heat kills ten times more slowly.

</details>

## Assignment 4 {#assignment}

The assignment for this chapter is on its own page: **[Assignment 4](assignment-4.html)**.

---
title: "Solving Differential Equations"
---

::: {.callout .objectives title="Learning objectives"}
- Turn assumptions about rates of change into a system of differential equations.
- Derive and implement Euler's method, and extend it to Heun's method and RK4.
- Measure a method's order, use `solve_ivp` with chosen tolerances, and recognize stiffness.
- Stop a solution at an event, such as a landing, and combine an ODE solver with a root-finder or an optimizer.
- Simulate a feedback controller whose force has limits, and see where the linear analysis stops applying.
- Fit a differential equation to data, and test what the fitted model predicts.
- Solve a boundary value problem by finite differences, and explain and measure its second-order accuracy.
:::

::: {.callout .prereq title="What you need"}
- Solving $y' = \lambda y$ and other linear first-order equations by hand ([Appendix A.4](D-odes.html#exact)).
- The Lipschitz condition, and existence and uniqueness of solutions ([Appendix A.4](D-odes.html#existence)).
- Grönwall's inequality: how fast nearby solutions can separate ([Appendix A.4](D-odes.html#gronwall)).
- Taylor's theorem with remainder ([Appendix A.1](A-calculus.html#taylor)) and the forward difference ([Chapter 4](04-calculus.html#derivatives)).
- Eigenvalues of a Jacobian, including complex ones, and the stability of an equilibrium ([Appendix A.4](D-odes.html#stability)); complex numbers, their modulus and the complex plane ([Appendix A.3](C-linear-algebra.html#complex)).
- Partial derivatives and the chain rule in two variables, for why Heun's method is second order ([Appendix A.2](B-multivariable.html#gradient)).
- Newton's method ([Chapter 2](02-roots.html#newton)) and nonlinear least squares ([Chapter 7](07-optimization.html#nonlinear-fit)).
- For the last section: boundary value problems, and why they can have no solution or many ([Appendix A.4](D-odes.html#bvp)); the centered second difference and its $O(h^2)$ error ([Chapter 4](04-calculus.html#derivatives)); tridiagonal systems and the Thomas algorithm ([Chapter 5](05-linear.html#sparse)); positive definite matrices ([Appendix A.3](C-linear-algebra.html#definite)) and the eigenvalues of the rod matrix ([Chapter 6](06-eigen.html#modes)).

If any of these is unfamiliar, read that section first. [Appendix C.1](M-readiness.html) has a short self-check.
:::

::: {.callout .frame title="The question: how does an outbreak of influenza spread through a school?"}
| | |
|:--|:---------------|
| **Model-driven** | The SIR equations describe infection and recovery |
| **Data-driven** | Estimate the rates from daily counts of sick boys |
| **Verification** | Order of accuracy, conservation, and an independent final-size equation |
:::

::: {.callout .plan title="One week"}
1. Euler, Heun and RK4; measuring the order
2. `solve_ivp` and stiffness; the SIR model meets data; finite differences for boundary value problems (the stability proof is for reading at home)
:::

## Initial value problems

A first-order **initial value problem** gives a rate of change and a starting point:

$$ \frac{dy}{dt} = f(t, y), \qquad y(t_0) = y_0. $$ {#eq:ivp}

Here $y$ can be a single number or a vector. Higher-order equations fit the same form: $y'' = -y$ becomes the pair $y' = z$, $z' = -y$.

Before computing a solution, it helps to know that there is exactly one. The condition that guarantees it is also the one that every error bound in this chapter uses.

::: {.theorem #thm:ode-picard title="Existence and uniqueness (Picard–Lindelöf)"}
Suppose $f(t, y)$ is continuous and **Lipschitz in $y$**: there is a constant $L$ with $\|f(t, u) - f(t, v)\| \le L\|u - v\|$ for all $t$ in $[t_0, T]$ and all $u$, $v$. Then [[eq:ivp]] has exactly one solution on $[t_0, T]$. If the Lipschitz condition holds only near $(t_0, y_0)$, there is still exactly one solution, for $t$ close enough to $t_0$.
:::

<details class="proof"><summary>Precise statement (optional)</summary>

Let $f(t, y)$ be continuous on the box $B = \{(t, y) : |t - t_0| \le a,\ \|y - y_0\| \le b\}$, and **Lipschitz in $y$** there: $\|f(t, u) - f(t, v)\| \le L\|u - v\|$ for all $(t, u)$ and $(t, v)$ in $B$. Let $F = \max_B\|f\|$. Then [[eq:ivp]] has exactly one solution on $|t - t_0| \le \min(a, b/F)$ (on $|t - t_0| \le a$ if $F = 0$). If $f$ is continuous on $[t_0, T] \times \mathbb R^n$ and Lipschitz in $y$ there with one constant $L$, the solution exists and is unique on all of $[t_0, T]$.

</details>

<details class="proof"><summary>Idea of the proof</summary>

Write the problem as $y(t) = y_0 + \int_{t_0}^t f(s, y(s))\,ds$ and iterate the right-hand side, starting from the constant $y_0$. The bound $F$ keeps the iterates inside $B$ for $|t - t_0| \le b/F$, and the Lipschitz condition makes the iteration a contraction in a suitable norm, so it has exactly one fixed point. [Appendix A.4](D-odes.html#existence) has a sketch and two examples where the hypotheses fail. A full proof is in Coddington and Levinson, *Theory of Ordinary Differential Equations*, Chapter 1.

</details>

Few nonlinear equations have a formula for the solution. **Logistic growth** does, which makes it a good test case:

$$ \frac{dx}{dt} = \alpha x \left(1 - \frac{x}{K}\right), \qquad
x(t) = \frac{K}{1 + \dfrac{K - x_0}{x_0}\, e^{-\alpha t}}. $$ {#eq:logistic}

## Euler's method {#euler}

Over a short step $h$, the solution is close to its tangent line. Starting at $(t_n, y_n)$ with slope $f(t_n, y_n)$:

$$ y_{n+1} = y_n + h\, f(t_n, y_n). $$ {#eq:euler}

![Euler's method with $h = 1$ on the logistic equation with $\alpha = 1$, $K = 10$, $x_0 = 1$, the example worked by hand below. Step through it. Each step follows the slope at its start. Errors carry forward, because each step starts from the previous estimate rather than from the true curve.](anim:euler)

This is the forward difference of [Chapter 4](04-calculus.html#derivatives), solved for $y_{n+1}$.

::: {.algorithm #alg:euler title="Euler's method"}
Input: $f$, a start $(t_0, y_0)$, an end time $T$, and a number of steps $N$
Output: approximations $y_n \approx y(t_n)$ at $t_n = t_0 + nh$
$h \gets (T - t_0)/N$
for $n = 0, \ldots, N-1$ do
  $y_{n+1} \gets y_n + h\,f(t_n, y_n)$
  $t_{n+1} \gets t_n + h$
return $t_0, \ldots, t_N$ and $y_0, \ldots, y_N$
:::

**The error, step by step.** By Taylor's theorem the true solution satisfies

$$ y(t_{n+1}) = y(t_n) + h\,f\big(t_n, y(t_n)\big) + \tfrac{h^2}{2}\,y''(\xi_n). $$ {#eq:euler-local}

The last term is the **local error**, the error made in one step from a correct start. Now let $e_n = y(t_n) - y_n$. Subtract [[eq:euler]] from [[eq:euler-local]], and suppose that $|f(t, a) - f(t, b)| \le L|a - b|$. With $M = \max|y''|$,

$$ |e_{n+1}| \le (1 + hL)\,|e_n| + \tfrac{M}{2}h^2. $$ {#eq:euler-recursion}

Each step multiplies the old error by at most $1 + hL$ and adds a new one. Adding up the $N = (T - t_0)/h$ steps, and using $1 + hL \le e^{hL}$, gives

$$ |e_n| \le \frac{Mh}{2L}\left(e^{L(t_n - t_0)} - 1\right). $$ {#eq:euler-global}

The **global error** is proportional to $h$: one power of $h$ is lost because the local errors of $1/h$ steps add up. Euler's method is **first order**. The factor $e^{L(t_n - t_0)}$ is a warning too: in a problem that amplifies differences, errors grow even when every step is accurate.

Here is the same result with every hypothesis stated.

::: {.theorem #thm:ode-euler-global title="Global error of Euler's method"}
Let $y$ solve [[eq:ivp]] on $[t_0, T]$, with $y$ twice continuously differentiable and $|y''(t)| \le M$ there. Let $D$ be an interval that contains every $y(t)$ and every Euler value $y_n$, and suppose $|f(t, u) - f(t, v)| \le L|u - v|$ for all $t \in [t_0, T]$ and $u, v \in D$, with $L > 0$. Then Euler's method with step $h$, started from $y_0 = y(t_0)$ and computed in exact arithmetic, satisfies
$$ |y(t_n) - y_n| \le \frac{hM}{2L}\left(e^{L(t_n - t_0)} - 1\right) \qquad\text{for every } t_n \le T. $$
:::

<details class="proof"><summary>Proof</summary>

Subtract [[eq:euler]] from [[eq:euler-local]]: $e_{n+1} = e_n + h\big(f(t_n, y(t_n)) - f(t_n, y_n)\big) + \tfrac{h^2}{2}y''(\xi_n)$. Both $y(t_n)$ and $y_n$ are in $D$, so the Lipschitz condition gives [[eq:euler-recursion]], $|e_{n+1}| \le (1 + hL)|e_n| + \tfrac M2h^2$.

Since $e_0 = 0$, induction on $n$ gives
$$ \begin{aligned} |e_n| \le \tfrac M2h^2\sum_{j=0}^{n-1}(1 + hL)^j &= \tfrac M2h^2\,\frac{(1 + hL)^n - 1}{hL} \\ &= \frac{hM}{2L}\big((1 + hL)^n - 1\big). \end{aligned} $$
Finally $1 + hL \le e^{hL}$, so $(1 + hL)^n \le e^{nhL} = e^{L(t_n - t_0)}$.

</details>

For a system, the same proof works with norms, with $M$ a bound on $\|y''\|$. (Taylor's theorem with an integral remainder replaces the single point $\xi_n$.) For the logistic example of the figure, $L = \alpha = 1$ on $[0, K]$ and $M = \max|x''| \approx 0.962$; with $h = 0.1$ the actual error stays below 75% of the bound. The bound is often far more pessimistic than that, as [Problem 2](#practice) below shows.

```{.python .live .setup}
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, least_squares


def time_grid(t0, t_end, h):
    """Equally spaced times from t0 to exactly t_end, with spacing h."""
    n_steps = round((t_end - t0) / h)
    if n_steps < 1 or abs(n_steps * h - (t_end - t0)) > 1e-9 * abs(t_end - t0):
        raise ValueError("t_end - t0 must be a positive whole number of steps h")
    return np.linspace(t0, t_end, n_steps + 1)


def euler(f, t0, t_end, y0, h, args=()):
    """
    Forward Euler for y' = f(t, y, *args).

    y0 may be a number or a vector. Returns t with shape (n,) and
    y with shape (n,) + y0.shape, so y[k] is the state at time t[k].
    """
    t = time_grid(t0, t_end, h)
    y0 = np.asarray(y0, dtype=float)
    y = np.zeros((len(t),) + y0.shape)
    y[0] = y0
    for k in range(len(t) - 1):
        y[k + 1] = y[k] + h * np.asarray(f(t[k], y[k], *args))
    return t, y


def logistic(t, x, alpha, K):
    return alpha * x * (1 - x / K)


def logistic_exact(t, x0, alpha, K):
    return K / (1 + (K - x0) / x0 * np.exp(-alpha * t))
```

```{.python .live}
n_steps = 10   #@ slider 4 40 1
h = 10 / n_steps
alpha, K, x0 = 1.0, 10.0, 1.0

t, x = euler(logistic, 0, 10, x0, h, args=(alpha, K))
tt = np.linspace(0, 10, 400)

plt.figure()
plt.plot(tt, logistic_exact(tt, x0, alpha, K), "k--", label="exact")
plt.plot(t, x, "o-", label=f"Euler, h = {h:.3g}")
plt.xlabel("t"); plt.ylabel("x"); plt.legend(); plt.tight_layout()
plt.show()
print("largest error:", np.max(np.abs(x - logistic_exact(t, x0, alpha, K))))
```

Try four steps, which gives $h = 2.5$. The exact solution never exceeds $K$. Does the numerical one?

**By hand.** With $\alpha = 1$, $K = 10$, $x_0 = 1$ and $h = 1$: the slope at the start is $1\cdot(1 - 0.1) = 0.9$, so $x_1 = 1.9$. The slope there is $1.9 \cdot 0.81 = 1.539$, so $x_2 = 3.439$. The exact values from [[eq:logistic]] are $x(1) = 2.320$ and $x(2) = 4.509$.

## Better slopes: Heun and RK4 {#rk}

Euler uses only the slope at the start of the step. Better methods sample more slopes.

**Heun's method** averages the slopes at the start and at the predicted end. It is **second order**:

$$
\begin{aligned}
k_1 &= f(t_n, y_n), \qquad k_2 = f(t_n + h,\; y_n + h k_1),\\
y_{n+1} &= y_n + \tfrac{h}{2}\,(k_1 + k_2).
\end{aligned}
$$ {#eq:heun}

The **classical Runge–Kutta method**, RK4, combines four slopes and is **fourth order**:

$$
\begin{aligned}
k_1 &= f(t_n, y_n),\\
k_2 &= f\!\left(t_n + \tfrac h2,\; y_n + \tfrac h2 k_1\right),\\
k_3 &= f\!\left(t_n + \tfrac h2,\; y_n + \tfrac h2 k_2\right),\\
k_4 &= f(t_n + h,\; y_n + h k_3),\\
y_{n+1} &= y_n + \tfrac h6\,(k_1 + 2k_2 + 2k_3 + k_4).
\end{aligned}
$$ {#eq:rk4}

![Where each method samples the slope in one step of size $h = 1$, for $y' = 1.2\cos(1.2t) - 0.3y$ with $y(0) = 1$. Step through the stages. Heun averages two slopes. RK4 takes a weighted average of four, two of them at the midpoint.](anim:stages)

If $f$ depends only on $t$, the step is an integral, $y_{n+1} = y_n + \int_{t_n}^{t_n+h} f(t)\,dt$. Then Heun's method is the trapezoid rule, and RK4 is Simpson's rule, since its two middle slopes are equal and $\tfrac16(1 + 2 + 2 + 1)$ gives Simpson's weights $\tfrac16, \tfrac46, \tfrac16$.

All of these are **explicit Runge–Kutta methods**. Each stage evaluates $f$ at a point built from the earlier stages, and the step is a weighted sum of the stages:

::: {.algorithm #alg:runge-kutta title="One step of an explicit Runge–Kutta method"}
Input: $f$, the state $(t_n, y_n)$, a step $h$, and coefficients $c_i$, $a_{ij}$ (for $j < i$) and $b_i$
Output: $y_{n+1}$
for $i = 1, \ldots, s$ do
  $k_i \gets f\big(t_n + c_ih,\; y_n + h\sum_{j<i} a_{ij}k_j\big)$
return $y_n + h\sum_i b_ik_i$
:::

The coefficients are usually written in a **Butcher table**, with $c_i$ on the left, $a_{ij}$ in the middle and $b_i$ along the bottom:

$$ \text{Heun: } \begin{array}{c|cc} 0 & & \\ 1 & 1 & \\ \hline & \tfrac12 & \tfrac12 \end{array} \qquad\qquad \text{RK4: } \begin{array}{c|cccc} 0 & & & & \\ \tfrac12 & \tfrac12 & & & \\ \tfrac12 & 0 & \tfrac12 & & \\ 1 & 0 & 0 & 1 & \\ \hline & \tfrac16 & \tfrac13 & \tfrac13 & \tfrac16 \end{array} $$

**Why Heun is second order.** Expand one step in powers of $h$. Since $y'' = f_t + f_yf$, the true solution gives $y(t + h) = y + hf + \tfrac{h^2}{2}(f_t + f_yf) + O(h^3)$. Heun's second slope is $k_2 = f(t + h, y + hf) = f + h(f_t + f_yf) + O(h^2)$, so its step is $y + \tfrac h2(f + k_2) = y + hf + \tfrac{h^2}{2}(f_t + f_yf) + O(h^3)$. The two agree up to $h^2$, so the local error is $O(h^3)$ and the global error is $O(h^2)$. The same bookkeeping, carried to $h^4$, gives the RK4 coefficients.

**Why local order $p + 1$ gives global order $p$.** Every method in this chapter has the form $y_{n+1} = y_n + h\,\Psi(t_n, y_n; h)$, with an **increment function** $\Psi$. For Euler, $\Psi = f$. For Heun, $\Psi = \tfrac12(k_1 + k_2)$. The **local truncation error** is the error of one step started on the exact solution,
$$ \tau_{n+1} = y(t_{n+1}) - y(t_n) - h\,\Psi\big(t_n, y(t_n); h\big), $$
and the method is **consistent of order $p$** if $|\tau_{n+1}| \le Ch^{p+1}$ for every step in $[t_0, T]$ and every $0 < h \le h_0$.

::: {.theorem #thm:ode-one-step title="Convergence of one-step methods"}
Let $y$ solve [[eq:ivp]] on $[t_0, T]$. Suppose that, for $0 < h \le h_0$, the method is consistent of order $p$ with constant $C$, and its increment function is Lipschitz in $y$: $|\Psi(t, u; h) - \Psi(t, v; h)| \le \Lambda|u - v|$ for all $t \in [t_0, T]$ and all $u, v$, with $\Lambda > 0$. Then, in exact arithmetic and starting from $y_0 = y(t_0)$,
$$ |y(t_n) - y_n| \le \frac{Ch^p}{\Lambda}\left(e^{\Lambda(t_n - t_0)} - 1\right) \qquad\text{for every } t_n \le T, $$
so the global error is $O(h^p)$.
:::

<details class="proof"><summary>Proof</summary>

Subtract $y_{n+1} = y_n + h\Psi(t_n, y_n; h)$ from $y(t_{n+1}) = y(t_n) + h\Psi(t_n, y(t_n); h) + \tau_{n+1}$. With $e_n = y(t_n) - y_n$,
$$ |e_{n+1}| \le |e_n| + h\Lambda|e_n| + Ch^{p+1} = (1 + h\Lambda)|e_n| + Ch^{p+1}. $$
This is [[eq:euler-recursion]] with $\Lambda$ for $L$ and $Ch^{p+1}$ for $\tfrac M2h^2$, and the rest of the proof of [[thm:ode-euler-global]] applies word for word.

</details>

Euler's method is the case $p = 1$, $\Psi = f$, $\Lambda = L$, $C = M/2$. For Heun's method and RK4, the expansion above (carried further for RK4) gives consistency of order 2 and 4 when $f$ is smooth enough, and $\Psi$ is Lipschitz whenever $f$ is (Part 7 of [Assignment 7](assignment-7.html#chapter-8) works this out for Heun). The full theory, including the order conditions for any Runge–Kutta method, is in Hairer, Nørsett and Wanner, *Solving Ordinary Differential Equations I*, Chapter II. The theorem explains the slopes in the convergence table below, and it says what a wrong slope means: either the method is not consistent of the order you think, or there is a bug.

**By hand.** One step of size $h = 1$ on the logistic example from $x_0 = 1$, where the exact value is $x(1) = 2.3197$:

| Method | Slopes | $x_1$ | Error |
|:---|:---|:---|:---|
| Euler | $k_1 = 0.9$ | 1.9 | 0.42 |
| Heun | $k_1 = 0.9$, $k_2 = f(1.9) = 1.539$ | 2.2195 | 0.10 |
| RK4 | $0.9$, $1.2398$, $1.3575$, $1.8017$ | 2.3160 | 0.0037 |

You will write Heun's method and RK4 in the assignment.

## Verify: measure the order {#order}

If the error behaves like $E(h) \approx C h^p$, then halving $h$ divides it by $2^p$. The **observed order** is $p \approx \log_2 \big(E(h)/E(h/2)\big)$.

```{.python .live .setup}
def max_error(method, h, alpha=1.0, K=10.0, x0=1.0, t_end=10.0):
    """Largest error of a method on the logistic test problem."""
    t, x = method(logistic, 0, t_end, x0, h, args=(alpha, K))
    return float(np.max(np.abs(x - logistic_exact(t, x0, alpha, K))))


def convergence_table(method, hs=(0.5, 0.25, 0.125, 0.0625, 0.03125)):
    """Print errors and observed orders for a decreasing sequence of steps."""
    errors = [max_error(method, h) for h in hs]
    print("      h        error     observed order")
    for k, (h, e) in enumerate(zip(hs, errors)):
        p = "" if k == 0 else f"{np.log(errors[k-1] / e) / np.log(hs[k-1] / h):8.2f}"
        print(f"{h:9.5f}  {e:11.3e}  {p}")
    return np.array(hs), np.array(errors)
```

```{.python .live}
hs, errors = convergence_table(euler)
```

The last column should approach 1. If you implement a fourth-order method and measure order 1, there is a bug, even if the plot looks perfect. This is one of the best tests in scientific computing.

![Error against step size on log–log axes, for the logistic example. The slopes are the orders. Each line ends where rounding starts to matter or where the step becomes too large.](fig:ode-order)

::: {.callout .quiz title="Check yourself"}
1. Halving the step divides a method's error by about 8. What is its order, and what is the order of its local truncation error?
2. For $y' = -100y$ the Lipschitz constant is $L = 100$. Does the error of Euler's method really grow like $e^{100t}$, as [[thm:ode-euler-global]] allows?
3. RK4 with step $h$ costs as many evaluations of $f$ as Euler with step $h/4$. On the logistic example with $h = 0.1$, which would you expect to be more accurate, and by roughly how much?

<details><summary>Answers</summary>

1. $2^p = 8$, so the order is $p = 3$, and the local truncation error is $O(h^4)$.
2. Not if the step is small enough. The Lipschitz constant bounds $|\partial f/\partial y|$ and ignores its sign. Here $\partial f/\partial y = -100$, so nearby solutions approach each other, and Euler damps earlier errors by the factor $|1 - 100h| < 1$ per step when $h < 0.02$. (For larger steps the errors do grow, but for a different reason: see [the stiff problems](#stiff).) The theorem gives an upper bound, not a prediction ([Appendix A.4](D-odes.html#gronwall)).
3. RK4. Its error behaves like $C_4h^4 = C_4 \cdot 10^{-4}$, and Euler's like $C_1h/4 = C_1 \cdot 0.025$, so with equal constants RK4 would win by a factor of 250. On this problem its constant is also smaller: the largest errors are about $1.2\times10^{-6}$ for RK4 and $0.032$ for Euler, a factor of about 27,000.

</details>
:::

## Using `solve_ivp` {#solve-ivp}

SciPy's `solve_ivp` chooses its own step size. At each step it estimates the local error, and it shrinks the step until the estimate is below roughly `atol + rtol * |y|`.

**How it estimates the error.** An **embedded pair** computes two results from the same stages, one of order $p$ and one of order $p+1$. Their difference estimates the local error of the less accurate one. That error behaves like $Ch^{p+1}$, so the step that would just meet a tolerance $\delta$ satisfies $C h_{\text{new}}^{p+1} = \delta$, which gives

$$ h_{\text{new}} = h\left(\frac{\delta}{\text{err}}\right)^{1/(p+1)}. $$ {#eq:step-control}

::: {.algorithm #alg:adaptive-step title="Adaptive step-size control"}
Input: $f$, $(t_0, y_0)$, an end time $T$, an embedded pair of orders $p$ and $p+1$, tolerances $\delta_r$ and $\delta_a$, and a first step $h$
Output: the accepted times and values
while $t < T$ do
  $h \gets \min(h, T - t)$
  compute $y^{(p)}$ and $y^{(p+1)}$ from the same stages
  $\text{err} \gets |y^{(p+1)} - y^{(p)}|/(\delta_a + \delta_r|y|)$ // 1 means just acceptable
  if $\text{err} \le 1$ then
    $t \gets t + h$, $y \gets y^{(p+1)}$ // keep the more accurate value
  $h \gets h\cdot\min\big(5,\ \max(0.2,\ 0.9\,\text{err}^{-1/(p+1)})\big)$ // grow or shrink, with limits
return the accepted points
:::

The factor 0.9 aims a little below the tolerance, so that fewer steps are rejected.

![The SIR model solved by RK45 at its default tolerances. The solver starts with a tiny trial step and lengthens it quickly, to 5–9 days through the peak and about 11 days in the tail. Only 27 steps cover 200 days. These default tolerances are loose: with `rtol=1e-8` and `atol=1e-8` the same run takes 220 steps.](fig:adaptive-steps)

The defaults are `rtol=1e-3` and `atol=1e-6`, and the default method, `RK45`, is an explicit Runge–Kutta pair of orders 5 and 4.

```python
sol = solve_ivp(f, (t0, t_end), y0, args=(...), t_eval=times, rtol=..., atol=...)
sol.t        # times, shape (n_times,)
sol.y        # states, shape (n_variables, n_times)
sol.success  # check this every time
sol.nfev     # number of evaluations of f, a measure of cost
```

::: {.callout .warning title="Three easy mistakes"}
- `solve_ivp` returns `sol.y` with shape (variables, times), which is the transpose of our `euler`.
- `t_eval` only chooses where the answer is *reported*. It does not make the answer more accurate. The tolerances do that.
- Older code uses `odeint`, which expects `f(y, t)` instead of `f(t, y)` unless you pass `tfirst=True`.
:::

### Stiff problems {#stiff}

Consider $y' = -\lambda\,(y - \cos t)$ with a large $\lambda$. After a short transient, the solution follows $\cos t$ smoothly. Even so, Euler multiplies any deviation by $(1 - h\lambda)$ at each step, so it is stable only when $|1 - h\lambda| \le 1$, that is, $h \le 2/\lambda$. The step is limited by stability, not by accuracy. Such problems are called **stiff**.

**The test equation.** Near any solution, small differences obey a linear equation, and each mode behaves like $y' = \lambda y$, where $\lambda$ may now be any real or complex number. (The $\lambda$ of the example above corresponds to $-\lambda$ here.) One step of a method turns $y_n$ into $R(z)\,y_n$ with $z = h\lambda$:

$$ \begin{aligned} R_{\text{Euler}}(z) &= 1 + z, \\ R_{\text{Heun}}(z) &= 1 + z + \tfrac{z^2}{2}, \\ R_{\text{RK4}}(z) &= 1 + z + \tfrac{z^2}{2} + \tfrac{z^3}{6} + \tfrac{z^4}{24}. \end{aligned} $$ {#eq:amplification}

These are the first terms of $e^z$, as they should be. The method is **stable** when $|R(z)| \le 1$. For a real $\lambda < 0$, Euler needs $-2 \le h\lambda$, which is $h \le 2/|\lambda|$.

![Stability regions in the complex plane of $z = h\lambda$. A method is stable where $|R(z)| \le 1$. The regions of explicit methods are bounded, so a large $|\lambda|$ forces a small step. Backward Euler is stable everywhere outside the orange disk.](fig:stability)

```{.python .live .setup}
def stiff(t, y, lam):
    return -lam * (y - np.cos(t))
```

```{.python .live}
n_steps = 22   #@ slider 10 80 1
h = 1 / n_steps
lam = 50.0
t, y = euler(stiff, 0, 1, 0.0, h, args=(lam,))
tt = np.linspace(0, 1, 300)
plt.figure()
plt.plot(tt, np.cos(tt), "k--", label="cos t")
plt.plot(t, y, "o-", ms=3, label=f"Euler, h = {h:.4f} (limit {2 / lam})")
plt.xlabel("t"); plt.ylabel("y"); plt.legend(); plt.tight_layout(); plt.show()
```

An **implicit** method has the unknown $y_{n+1}$ on both sides. Backward Euler is $y_{n+1} = y_n + h f(t_{n+1}, y_{n+1})$. Each step solves an equation, usually with Newton's method ([Chapter 2](02-roots.html#newton)), and in return the step limit disappears for problems like this one:

```{.python .live}
for method in ["RK45", "Radau", "BDF"]:
    sol = solve_ivp(stiff, (0, 10), [0.0], args=(5000.0,), method=method)
    print(f"{method:6s} steps: {len(sol.t) - 1:6d}   evaluations of f: {sol.nfev:6d}")
```

On the test equation, backward Euler gives $y_{n+1} = y_n + h\lambda y_{n+1}$, so

$$ R_{\text{backward}}(z) = \frac{1}{1 - z}, $$ {#eq:backward-euler}

and $|R| < 1$ for every $z$ with negative real part, however large the step.

::: {.theorem #thm:ode-stability title="Stability on the test equation"}
Apply a one-step method to $y' = \lambda y$, with $\lambda$ a complex number and step $h > 0$, and let $z = h\lambda$. If one step gives $y_{n+1} = R(z)\,y_n$, then $y_n = R(z)^n y_0$, and the values stay bounded for every $y_0$ exactly when $|R(z)| \le 1$.

1. **Euler:** $|1 + z| \le 1$, the disk of radius 1 centered at $-1$. For real $\lambda < 0$, this is $h \le 2/|\lambda|$.
2. **Backward Euler:** $|R(z)| \le 1$ exactly when $|1 - z| \ge 1$, the outside of the disk of radius 1 centered at $1$. This includes every $z$ with $\operatorname{Re} z \le 0$, so the method is stable for every $h > 0$ whenever $\operatorname{Re}\lambda \le 0$ (it is **A-stable**). If $\operatorname{Re} z < 0$, then $|R(z)| < 1$.
:::

<details class="proof"><summary>Proof</summary>

If $|R| \le 1$, then $|y_n| = |R|^n|y_0| \le |y_0|$. If $|R| > 1$ and $y_0 \ne 0$, then $|y_n| = |R|^n|y_0| \to \infty$.

1. Euler gives $y_{n+1} = (1 + h\lambda)y_n$, so $R = 1 + z$. For real $z = -h|\lambda|$, $|1 + z| \le 1$ means $-1 \le 1 - h|\lambda| \le 1$, that is, $h|\lambda| \le 2$.

2. Backward Euler gives $(1 - z)y_{n+1} = y_n$, so $R = 1/(1 - z)$ (for $z \ne 1$), and $|R| \le 1$ exactly when $|1 - z| \ge 1$. For any complex $w$, $|w| \ge \operatorname{Re} w$, so $|1 - z| \ge 1 - \operatorname{Re} z$. This is at least 1 when $\operatorname{Re} z \le 0$, and greater than 1 when $\operatorname{Re} z < 0$.

</details>

In the example above, the test-equation $\lambda$ is $-50$, so Euler needs $h \le 2/50 = 0.04$. The theorem is about the linear test equation. For a nonlinear problem, it applies to the eigenvalues of the Jacobian $\partial f/\partial y$ near the solution, which is a good guide but not a proof of stability.

::: {.algorithm #alg:backward-euler title="Backward Euler with Newton's method"}
Input: $f$, its Jacobian $J = \partial f/\partial y$, a start $(t_0, y_0)$, a step $h$, a number of steps $N$, and a tolerance $\delta$
Output: approximations $y_n \approx y(t_n)$
for $n = 0, \ldots, N-1$ do
  $t_{n+1} \gets t_n + h$, $z \gets y_n$ // first guess: the old value
  repeat
    $G \gets z - y_n - h\,f(t_{n+1}, z)$ // we want $G = 0$
    solve $\big(I - h\,J(t_{n+1}, z)\big)\,\Delta = -G$
    $z \gets z + \Delta$
  until $\|\Delta\| < \delta$
  $y_{n+1} \gets z$
return $y_0, \ldots, y_N$
:::

Each step costs a linear solve, which explicit methods avoid. For a stiff problem it pays, because the steps can be thousands of times longer.

Start with `RK45`. If it takes very many steps or fails, try `Radau`, `BDF` or `LSODA`.

::: {.callout .quiz title="Check yourself"}
1. What is the largest stable step for Euler's method on $y' = -1000y$?
2. Backward Euler with $h = 1$ on $y' = -1000y$ gives $y_1 = y_0/1001$. The exact value is $e^{-1000}y_0$. Is the step stable? Is it accurate?
3. Why does a step of backward Euler cost more than a step of forward Euler?

<details><summary>Answers</summary>

1. $\lambda = -1000$, so $h \le 2/1000 = 0.002$ by [[thm:ode-stability]].
2. Stable, since $|R| = 1/1001 < 1$. Not accurate in relative terms ($1/1001$ is nothing like $e^{-1000} \approx 5\times10^{-435}$), but both are negligible, which is all that matters for a transient that has died out. Stability lets you take a long step; it does not make that step accurate.
3. $y_{n+1}$ appears on both sides, so each step solves an equation, usually with Newton's method, which needs the Jacobian and a linear solve.

</details>
:::

## Model-driven: which throw lands farther? {#drag}

Two balls of the same size, 7 cm across, are thrown at 30 m/s from ground level. One has a mass of 150 g, about that of a baseball. The other is a 50 g foam ball. Without air both would land $v_0^2\sin 2\alpha/g = 91.7$ m away at the launch angle $\alpha = 45°$. With air, how far does each go, and is $45°$ still the best angle? The balls are hypothetical. We take the drag coefficient $C_d = 0.47$ of a smooth sphere and the air density $\rho = 1.2$ kg/m³.

Air pushes against the velocity with a force $\tfrac12\rho C_d A\,|\mathbf v|^2$, where $A$ is the cross-section. With $k = \rho C_dA/(2m)$, in units of 1/m, Newton's law reads

$$ \begin{gathered} x'' = -k\,|\mathbf v|\,x', \qquad y'' = -g - k\,|\mathbf v|\,y', \\ |\mathbf v| = \sqrt{x'^2 + y'^2}. \end{gathered} $$ {#eq:drag2d}

The factor $|\mathbf v|$ couples the two directions, so they cannot be solved one at a time as they can without air. No formula in elementary functions gives the landing point. In one dimension the same law has the $\tanh$ solution of [Practice Problem 2](#practice); in two it does not.

### Stopping at an event {#events}

We do not know when the ball lands, so we cannot choose the end time. Instead, `solve_ivp` can watch a function of the state and stop when it crosses zero. Here that function is the height $y$:

```python
def ground(t, s, k):
    return s[1]                 # the height y; the ball lands when it reaches 0
ground.terminal = True          # stop the integration at the first crossing
ground.direction = -1           # count only crossings from above (y falling)
sol = solve_ivp(f, (0, 60), s0, args=(k,), events=ground)
sol.t_events[0], sol.y_events[0]  # the landing time and the state at landing
```

After each step the solver checks whether the event function changed sign. If it did, the solver finds the crossing with a bracketing root-finder of [Chapter 2](02-roots.html#brent), applied to a polynomial that interpolates the step. The end time 60 s is only an upper limit. Without `direction`, the launch itself, where $y = 0$, counts as a landing, and the solver stops at $t = 0$.

**Verify first.** Two special cases have formulas. With $k = 0$ the range must be $v_0^2\sin 2\alpha/g$ and the flight time $2v_0\sin\alpha/g$. That tests gravity and the event, but not the drag terms, which it switches off. So we also throw the ball straight up. Then it moves only vertically, and with $v = y'$ the chain rule gives $v\,dv/dy = -g - kv^2$. Hence $\tfrac{d}{dy}(v^2 + g/k) = -2k(v^2 + g/k)$, so $v^2 + g/k$ decays like $e^{-2ky}$, and the ball stops rising at $y = \ln(1 + kv_0^2/g)/(2k)$. A second event, on the vertical speed, finds that top.

```{.python .live}
from scipy.optimize import minimize_scalar
grav, rho, Cd, diam = 9.81, 1.2, 0.47, 0.07

def flight(t, s, k):
    x, y, vx, vy = s
    speed = np.hypot(vx, vy)
    return [vx, vy, -k * speed * vx, -grav - k * speed * vy]

def ground(t, s, k):
    return s[1]
ground.terminal, ground.direction = True, -1

def throw(v0, angle, k):
    """Range (m) and flight time (s) of a ball launched at v0 m/s and angle degrees."""
    a = np.radians(angle)
    sol = solve_ivp(flight, (0, 60), [0, 0, v0 * np.cos(a), v0 * np.sin(a)], args=(k,),
                    events=ground, rtol=1e-10, atol=1e-10)
    assert sol.success and len(sol.t_events[0]) == 1
    return sol.y_events[0][0][0], sol.t_events[0][0]

x_land, t_land = throw(30, 45, 0.0)
print(f"no air:  range {x_land:.6f} m, exact {30**2 / grav:.6f};  time {t_land:.6f} s, exact {2 * 30 * np.sin(np.pi / 4) / grav:.6f}")

def top(t, s, k):
    return s[3]                 # the vertical speed; the ball is highest when it reaches 0
top.terminal, top.direction = True, -1

k_test = 0.01
sol = solve_ivp(flight, (0, 60), [0, 0, 0, 30], args=(k_test,), events=top, rtol=1e-10, atol=1e-10)
print(f"straight up with drag:  top {sol.y_events[0][0][1]:.6f} m, exact {np.log(1 + k_test * 30**2 / grav) / (2 * k_test):.6f}")
```

Both checks agree to every printed digit. The first tests gravity and the event finder, the second the drag terms. Now we throw at an angle with air.

```{.python .live}
area = np.pi * diam**2 / 4
balls = {"150 g ball": rho * Cd * area / (2 * 0.150), "50 g ball": rho * Cd * area / (2 * 0.050)}

angles = np.arange(25, 56, 1.0)
plt.figure()
for name, k in balls.items():
    ranges = [throw(30, a, k)[0] for a in angles]
    best = minimize_scalar(lambda a: -throw(30, a, k)[0], bounds=(20, 60), method="bounded")
    print(f"{name}: k = {k:.4f} 1/m;  45 degrees: {throw(30, 45, k)[0]:.1f} m;"
          f"  best angle {best.x:.1f} degrees: {-best.fun:.1f} m")
    plt.plot(angles, ranges, label=name)
plt.plot(angles, 30**2 * np.sin(2 * np.radians(angles)) / grav, "--", label="no air")
plt.xlabel("launch angle (degrees)"); plt.ylabel("range (m)"); plt.legend(); plt.tight_layout(); plt.show()

# How fast must each ball be thrown at 45 degrees to land 60 m away?  A root of range - 60.
for name, k in balls.items():
    v = brentq(lambda v: throw(v, 45, k)[0] - 60, 10, 200)
    print(f"{name}: {v:.1f} m/s to reach 60 m  (without air: {np.sqrt(60 * grav):.1f} m/s)")
```

Air costs the heavy ball a third of its range: it lands at 62.1 m instead of 91.7 m. The light ball, with three times the drag per kilogram, lands at 39.9 m. Neither does best at $45°$. The heavy ball goes farthest at $42.0°$ and the light one at $38.8°$, because a lower throw spends less time in the air losing speed. The differences near the top are small, though: the curves are flat there, as they must be at a maximum.

The last loop runs the model backwards, as in [Chapter 2](02-roots.html#match). Thrown at $45°$, the heavy ball needs 29.3 m/s to reach 60 m, while the light ball needs 48.7 m/s, twice the 24.3 m/s that would do without air. Drag grows with the square of speed, so every extra metre costs more than the last.

Three methods worked together here. An ODE solver produced the range, an optimizer of [Chapter 7](07-optimization.html) found the best angle, and a root-finder found the speed. Each called the solver dozens of times, and each trusted it, so check the solver before you build on it. Here the check is the drag-free case, plus one more: loosening `rtol` from $10^{-10}$ to $10^{-6}$ changes no printed digit.

## Model-driven: holding a drone at a height {#pid}

A drone of mass $m = 1$ kg hovers when its rotors push up with its weight, $mg = 9.81$ N. To climb to a new height it must push harder, then ease off in time so that it does not shoot past. Its flight computer does this with a **PID controller**, a feedback rule also used in thermostats, cruise control and chemical plants. How should the controller be tuned, and does the tuning that works on paper still work when the rotors have limits? The drone and its numbers are hypothetical.

Let $z$ be the height, $v = z'$ the vertical speed, $r$ the target height and $e = r - z$ the error. The controller asks for the thrust

$$ u = K_p\,e + K_i\,I - K_d\,v, \qquad I' = e. $$ {#eq:pid}

The three terms are the P, I and D of the name:

- **Proportional:** push harder the farther the drone is from the target.
- **Integral:** $I$ accumulates the past error, $I(t) = I(0) + \int_0^t e\,ds$, so a gap that persists is pushed against more and more strongly.
- **Derivative:** when $r$ is constant, $e' = -v$, so $-K_dv = K_d\,e'$. This term brakes the drone as it approaches the target. Using $-K_dv$ instead of $K_d\,e'$ avoids a jump in thrust at the moment the target changes.

The rotors can only push between $0$ and $u_{\max} = 20$ N, twice the weight. The thrust they deliver is $u$ clipped to that range, $\operatorname{sat}(u) = \min\big(\max(u, 0),\ u_{\max}\big)$. With air drag $c\,v$, where $c = 0.5$ kg/s, Newton's law and the integral give three equations:

$$ \begin{aligned} z' &= v, \\ m\,v' &= \operatorname{sat}(u) - mg - c\,v, \\ I' &= e. \end{aligned} $$ {#eq:drone}

The gains are $K_p = 3$ N/m, $K_i = 1$ N/(m·s) and $K_d = 2.5$ N·s/m.

### What we can do by hand {#pid-hand}

**P alone leaves a gap.** With $K_i = K_d = 0$, a steady hover has $v = 0$ and thrust $mg$. So $K_p\,e = mg$, and the drone settles $mg/K_p = 3.27$ m below its target. A larger $K_p$ shrinks the gap but never closes it.

**The integral closes it.** At any steady state $I' = e$ must be zero, so the drone sits exactly at $r$. The thrust that holds it up then comes from the integral alone: $K_i\,I = mg$.

**D damps the swing.** With P alone the height obeys $m z'' + c z' + K_p z = K_p r - mg$, with characteristic polynomial $s^2 + 0.5s + 3$. Its roots, $-0.25 \pm 1.71i$, are complex with a small real part, so the drone bobs up and down many times before it settles. The D term adds $K_d$ to $c$. With $c + K_d = 3$ the roots become $-1.5 \pm 0.87i$, whose real part is six times larger, so the swing dies out almost at once.

**While the rotors stay inside their limits, there is a formula.** Then $\operatorname{sat}(u) = u$ and [[eq:drone]] is linear. Differentiating the second equation once removes the integral:

$$ m z''' + (c + K_d)\,z'' + K_p\,z' + K_i\,z = K_i\,r. $$

Its characteristic polynomial is $s^3 + 3s^2 + 3s + 1 = (s+1)^3$: the gains were chosen to make it so. Its roots are the eigenvalues of the $3 \times 3$ matrix of the linear system [[eq:drone]] in $(z, v, I)$, so all three eigenvalues equal $-1$. Suppose the drone hovers at $z = 0$, with $K_i I = mg$, and is told to climb to $r$. Then $z(0) = z'(0) = 0$ and $z''(0) = K_pr/m = 3r$, and you can check by substitution that

$$ z(t) = r\Big[1 - \big(1 + t - t^2\big)\,e^{-t}\Big], \qquad t \text{ in seconds}. $$ {#eq:pid-exact}

The height peaks at $t = 3$ s at $r\,(1 + 5e^{-3}) = 1.25\,r$. All three eigenvalues are real, so the drone does not oscillate, but it still overshoots once, by 25%. The integral starts at its final value $mg/K_i$, and during the climb $e > 0$ pushes it higher. Only a period with $e < 0$, above the target, brings it back.

### When the rotors hit their limits {#windup}

Now order the hovering drone up 40 m. The formula would need $u(0) = K_p \cdot 40 + mg \approx 130$ N, but the rotors give at most 20 N. While the thrust is clipped the equations are no longer linear. Between the moments when the thrust reaches or leaves a limit they are linear again, but each of those moments is the root of an equation mixing polynomials and exponentials. Nothing gives those roots in closed form, so no formula covers the whole flight. The simulation does.

**Verify first.** A 2 m climb from hover never reaches a limit, so the simulation must match [[eq:pid-exact]]. With P alone, the drone must settle $mg/K_p$ below its target. In that run it starts at rest on a launch pad, with $I = 0$.

```{.python .live}
grav, mass, c_air, u_max = 9.81, 1.0, 0.5, 20.0
Kp, Ki, Kd = 3.0, 1.0, 2.5

def drone(t, s, r, gains, anti_windup):
    z, v, integral = s
    kp, ki, kd = gains
    e = r - z
    u = kp * e + ki * integral - kd * v          # the thrust the controller asks for
    thrust = min(max(u, 0.0), u_max)             # the thrust the rotors can deliver
    at_limit = (u > u_max and e > 0) or (u < 0 and e < 0)
    d_integral = 0.0 if (anti_windup and at_limit) else e
    return [v, (thrust - mass * grav - c_air * v) / mass, d_integral]

def fly(r, gains, s0, t_end, anti_windup=False, rtol=1e-10):
    """Times and states (z, v, integral) of a flight towards the target height r."""
    times = np.linspace(0, t_end, 3001)
    sol = solve_ivp(drone, (0, t_end), s0, t_eval=times, args=(r, gains, anti_windup),
                    rtol=rtol, atol=1e-10)
    assert sol.success
    return sol.t, sol.y

hover = [0.0, 0.0, mass * grav / Ki]    # at rest, held up by the integral: Ki I = mg
times, (z, v, integral) = fly(2.0, (Kp, Ki, Kd), hover, 20)
u = Kp * (2.0 - z) + Ki * integral - Kd * v
exact = 2.0 * (1 - (1 + times - times**2) * np.exp(-times))
print(f"2 m climb: thrust from {u.min():.2f} to {u.max():.2f} N;"
      f" error {np.abs(z - exact).max():.1e} m")

times, (z, v, integral) = fly(5.0, (Kp, 0, 0), [0, 0, 0], 60)
gap = mass * grav / Kp
print(f"P alone, target 5 m: settles at {z[-1]:.4f} m; predicted {5 - gap:.4f} m")
```

Both checks pass. Now the three controllers take off from the pad towards 5 m:

```{.python .live}
plt.figure()
for name, gains in {"P": (Kp, 0, 0), "PD": (Kp, 0, Kd), "PID": (Kp, Ki, Kd)}.items():
    times, (z, v, integral) = fly(5.0, gains, [0, 0, 0], 25)
    plt.plot(times, z, label=name)
plt.axhline(5.0, color="gray", ls=":", label="target")
plt.xlabel("time (s)"); plt.ylabel("height (m)"); plt.legend()
plt.tight_layout(); plt.show()
```

P alone bobs and settles 3.27 m short. D removes the bobbing but not the gap. The integral closes the gap. From the pad the integral starts at zero and must grow to $mg/K_i$. For this target the climb supplies almost exactly that, so the PID drone reaches 5 m without overshooting.

Now the 40 m climb from hover, with the rotor limits. The second run adds **anti-windup**: while the thrust is at a limit and the error pushes it further into that limit, the integral is paused.

```{.python .live}
def settle_time(times, z, r, tol=0.5):
    """The last time the height is more than tol metres from the target."""
    return times[np.abs(z - r) > tol][-1]

plt.figure()
times = np.linspace(0, 30, 3001)
formula = 40 * (1 - (1 + times - times**2) * np.exp(-times))
plt.plot(times, formula, "--", label="no limits (formula)")
for anti_windup in (False, True):
    times, (z, v, integral) = fly(40.0, (Kp, Ki, Kd), hover, 30, anti_windup)
    loose = fly(40.0, (Kp, Ki, Kd), hover, 30, anti_windup, rtol=1e-6)[1][0]
    label = "anti-windup" if anti_windup else "plain PID"
    settled = settle_time(times, z, 40.0)
    print(f"{label}: peak {z.max():.1f} m at {times[z.argmax()]:.1f} s"
          f" (rtol 1e-6: {loose.max():.1f} m); within 0.5 m from {settled:.1f} s;"
          f" largest Ki*I {Ki * integral.max():.0f} N")
    plt.plot(times, z, label=label)
plt.axhline(40.0, color="gray", ls=":", label="target")
plt.xlabel("time (s)"); plt.ylabel("height (m)"); plt.legend()
plt.tight_layout(); plt.show()
```

With no limits the formula predicts a peak of 50.0 m. With the real rotors the plain PID drone shoots up to 65.0 m, worse than the formula says. The limits slow the climb, so the error stays large for longer and the integral keeps growing. By the time the drone reaches 40 m, $K_iI$ is about 100 N, ten times the 9.81 N needed to hover. Only a negative error, that is, flying above the target, can wind it back down, and for two seconds the controller asks for negative thrust, so the rotors stop altogether. This is **integral windup**. With anti-windup the integral is paused while the rotors are at full power, so $K_iI$ reaches only 19 N instead of 100 N, and the drone peaks at 42.9 m and is within 0.5 m of the target after 9.2 s instead of 11.8 s.

The linear analysis (eigenvalues, the formula, the 25% overshoot) is exact up to the moment the thrust reaches a limit, and wrong after it. Real controllers live at those limits, so they are designed and checked by simulation. One numerical caution: $\operatorname{sat}$ has corners, and with anti-windup $I'$ even jumps from $e$ to $0$. So the right-hand side is not smooth there, and the error estimates of [[alg:adaptive-step]], which assume it is, are less reliable near those points. Loosening `rtol` from $10^{-10}$ to $10^{-6}$ changes no printed digit, so here they do no harm.

## Model-driven: the SIR equations {#sir}

Divide a population of constant size $N$ into **susceptible** ($S$), **infected** ($I$) and **recovered** ($R$) people, with two assumptions:

1. **Infection.** The population is well mixed. Each infected person transmits at rate $\beta$, and a fraction $S/N$ of those contacts are susceptible, so new infections occur at rate $\beta SI/N$.
2. **Recovery.** Each infected person recovers at a constant rate $\gamma$, so the average infectious period is $1/\gamma$.

![The SIR model as a flow between three compartments. The rates on the arrows give the equations.](fig:sir-flow)

$$
\frac{dS}{dt} = -\beta \frac{S I}{N},\qquad
\frac{dI}{dt} = \beta \frac{S I}{N} - \gamma I,\qquad
\frac{dR}{dt} = \gamma I.
$$ {#eq:sir}

```{.python .live .setup}
def sir_rhs(t, y, beta, gamma, N):
    """Right-hand side of the SIR model. y is [S, I, R]."""
    S, I, R = y
    new_infections = beta * S * I / N
    recoveries = gamma * I
    return np.array([-new_infections, new_infections - recoveries, recoveries])


def simulate_sir(beta, gamma, N, I_init, t_eval, rtol=1e-8, atol=1e-8):
    """Simulate the SIR model. Returns S, I, R at the times t_eval."""
    sol = solve_ivp(sir_rhs, (t_eval[0], t_eval[-1]), [N - I_init, I_init, 0],
                    args=(beta, gamma, N), t_eval=t_eval, rtol=rtol, atol=atol)
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.y
```

```{.python .live}
beta = 0.35     #@ slider 0.0 1.0 0.05
gamma = 0.10    #@ slider 0.05 0.5 0.05
N = 1_000_000
t = np.linspace(0, 200, 2001)
S, I, R = simulate_sir(beta, gamma, N, 100, t)

plt.figure()
for y, name in [(S, "susceptible"), (I, "infected"), (R, "recovered")]:
    plt.plot(t, y, label=name)
plt.xlabel("time (days)"); plt.ylabel("people"); plt.legend(); plt.tight_layout(); plt.show()
k = np.argmax(I)
print(f"R0 = {beta / gamma:.2f};  largest I = {I[k]:,.0f} at t = {t[k]:.1f} days")
if beta > gamma:
    print(f"S at the peak = {S[k]:,.0f};  N / R0 = {N * gamma / beta:,.0f}")
```

One infected person in a fully susceptible population infects $R_0 = \beta/\gamma$ others on average: rate $\beta$ for an average time $1/\gamma$. Rewriting $dI/dt = \gamma I\left(R_0 S/N - 1\right)$ shows that infections grow only while $S > N/R_0$, so an epidemic peaks when $S = N/R_0$.

### Two checks on the solver

**Conservation.** The three derivatives add to zero, so $S + I + R = N$ at all times.

**Final size.** Dividing $dS/dt$ by $dR/dt$ gives $dS/dR = -R_0S/N$, so $S = S(0)e^{-R_0R/N}$ when $R(0) = 0$. As $t\to\infty$, $I \to 0$, and the number $S_\infty$ of people never infected satisfies

$$ S_\infty = S(0)\, \exp\!\left(-R_0\, \frac{N - S_\infty}{N}\right). $$

This comes from calculus and root-finding, not from our solver, so it is an independent test.

Both checks, and the peak condition above, are consequences of the equations, and they can be proved without solving them.

::: {.theorem #thm:ode-sir title="Conservation and final size in the SIR model"}
Let $S$, $I$, $R$ solve [[eq:sir]] for $t \ge 0$, with $\beta, \gamma > 0$, $S(0) > 0$, $I(0) > 0$, $R(0) = 0$ and $S(0) + I(0) = N$. Let $R_0 = \beta/\gamma$. Then:

1. $S + I + R = N$ for all $t$, with $S > 0$, $I > 0$ and $R \ge 0$.
2. $I'(t) > 0$ exactly when $S(t) > N/R_0$.
3. $S(t) = S(0)\,e^{-R_0R(t)/N}$ for all $t \ge 0$.
4. As $t \to \infty$, $I(t) \to 0$, and $S(t)$ tends to a limit $S_\infty > 0$ that satisfies $S_\infty = S(0)\exp\big(-R_0(N - S_\infty)/N\big)$.
:::

<details class="proof"><summary>Proof</summary>

1. The three right-hand sides add to zero, so $S + I + R$ is constant, and it equals $N$ at $t = 0$. Since $I' = I\,(\beta S/N - \gamma)$, $I(t) = I(0)\exp\int_0^t(\beta S/N - \gamma)\,ds > 0$. In the same way $S(t) = S(0)\exp\big(-\int_0^t\beta I/N\,ds\big) > 0$, and $R(t) = \int_0^t\gamma I\,ds \ge 0$.

2. $I' = \gamma I\,(R_0S/N - 1)$ and $\gamma I > 0$, so $I'$ has the sign of $R_0S/N - 1$.

3. $(\ln S)' = S'/S = -\beta I/N = -(R_0/N)\,\gamma I = -(R_0/N)\,R'$. Integrate from $0$ to $t$ and use $R(0) = 0$.

4. $S$ is decreasing and positive, so it has a limit $S_\infty \ge 0$. $R$ is increasing and at most $N$, so it has a limit $R_\infty$. Then $I = N - S - R$ has a limit $I_\infty \ge 0$. If $I_\infty > 0$, then $R' = \gamma I > \gamma I_\infty/2$ for all large $t$, and $R$ would grow without bound. So $I_\infty = 0$ and $R_\infty = N - S_\infty$. Letting $t \to \infty$ in part 3 gives the equation, and its right side is positive, so $S_\infty > 0$.

</details>

Part 4 says that the epidemic ends before everyone has been infected: $S_\infty > 0$.

![Solutions of the SIR model in the $(S, I)$ plane for four values of $R_0$. Each curve peaks where $S = N/R_0$, which is marked, and ends at the final size $S_\infty$.](fig:sir-phase)

```{.python .live .setup}
def final_susceptible(R0, N, I_init):
    """Number never infected, from the final size equation (R0 > 1)."""
    return brentq(lambda s: s - (N - I_init) * np.exp(-R0 * (N - s) / N), 0, N / R0)
```

```{.python .live}
N = 1_000_000
S, I, R = simulate_sir(0.35, 0.10, N, 100, np.linspace(0, 400, 401))
print("conservation error:  ", np.max(np.abs(S + I + R - N)))
print(f"final size equation:  {final_susceptible(3.5, N, 100):,.2f} never infected")
print(f"simulation, t = 400:  {S[-1]:,.2f}")
```

::: {.callout .quiz title="Check yourself"}
1. If $R_0 = 0.8$, can the number of infected people ever increase?
2. For $R_0 = 3.5$, $N = 10^6$ and 100 people infected at the start, the final size equation gives $S_\infty \approx 34{,}011$. What fraction of the population is ever infected?
3. Why is the final size equation a stronger test of the code than running `solve_ivp` twice with different tolerances and comparing?

<details><summary>Answers</summary>

1. No. By part 2 of [[thm:ode-sir]], $I$ grows only while $S > N/R_0 = 1.25N$, which is impossible since $S < N$.
2. $1 - 34{,}011/10^6 \approx 0.966$, about 97%.
3. Two runs of the same code share its bugs. A wrong sign or rate in `sir_rhs` changes both runs in the same way, so they still agree. The final size equation is derived from the correct model by hand, so such a bug shows up as a mismatch.

</details>
:::

## Data-driven: a real outbreak {#influenza}

In January 1978, influenza spread through an English boarding school with 763 boys. These are the numbers of boys confined to bed each day, from 22 January to 4 February, reported in the *British Medical Journal* of March 4, 1978 ([reference](L-references.html#bmj1978)). The report gave them in a graph, so the exact values differ a little between sources. These come from the [`outbreaks` R package](https://www.reconverse.org/outbreaks/reference/influenza_england_1978_school.html). In total, 512 boys became ill.

```{.python .live .setup}
in_bed = np.array([3, 8, 26, 76, 225, 298, 258, 233, 189, 128, 68, 29, 14, 4])
days = np.arange(14.0)
N_school = 763
```

We treat the number in bed as $I(t)$, and choose $\beta$, $\gamma$ and $I(0)$ to minimize the sum of squares, as in [Chapter 7](07-optimization.html#nonlinear-fit). Every evaluation of the cost solves the differential equations once.

::: {.algorithm #alg:fit-ode title="Fitting a differential equation to data"}
Input: a model $y' = f(t, y; \mathbf p)$, data $(t_i, d_i)$, a map $g$ from the state to what was measured, and a first guess $\mathbf p$
Output: estimated parameters, their uncertainties, and a check
define $r_i(\mathbf p) = g\big(y(t_i; \mathbf p)\big) - d_i$ // each evaluation solves the equation
make the solver tolerances much smaller than the noise in the data
minimize $\|\mathbf r(\mathbf p)\|^2$ with Levenberg–Marquardt // Chapter 7
estimate the covariance from $\hat\sigma^2(J^{\mathsf T}J)^{-1}$
refit from several starting guesses, and refit simulated data with known $\mathbf p$
compare one prediction that was not used in the fit with independent data
return $\hat{\mathbf p}$, the uncertainties, and the result of the comparison
:::

The tolerances matter. The solver's error enters the residuals. If that error changes as the parameters change, the sum of squares becomes rough, and that confuses the optimizer.

```{.python .live}
def residuals(p, t, data):
    beta, gamma, I_init = p
    return simulate_sir(beta, gamma, N_school, I_init, t)[1] - data

fit = least_squares(residuals, x0=[1.5, 0.5, 2.0], args=(days, in_bed), bounds=([0, 0.01, 0.01], [10, 5, 50]), x_scale=[1, 0.5, 2])
beta, gamma, I_init = fit.x
R0 = beta / gamma
print(f"beta = {beta:.2f} per day, gamma = {gamma:.2f} per day, I(0) = {I_init:.1f}")
print(f"R0 = {R0:.2f}, average time infected = {1 / gamma:.1f} days")
print(f"typical residual = {np.sqrt(np.mean(fit.fun**2)):.0f} boys")

tt = np.linspace(0, 13, 300)
plt.figure()
plt.plot(days, in_bed, "o", label="in bed (data)")
plt.plot(tt, simulate_sir(beta, gamma, N_school, I_init, tt)[1], label="fitted SIR model")
plt.xlabel("days after 22 January 1978"); plt.ylabel("boys"); plt.legend(); plt.tight_layout(); plt.show()
```

With two parameters and a starting value, the model follows 14 measurements closely. Many reports would stop here.

### Validate: test a prediction that was not fitted {#validate}

We did not use the total number of boys who became ill. The model predicts it:

```{.python .live}
predicted = N_school - final_susceptible(R0, N_school, I_init)
print(f"the model predicts {predicted:.0f} boys infected ({100 * predicted / N_school:.0f}%)")
print(f"the report says 512 became ill ({100 * 512 / N_school:.0f}%)")
```

The fit is excellent, and this prediction is far off. Verification passed, so the solver is not the problem. Something in the *model*, or in how we connected it to the data, is wrong. Possible reasons include:

- Boys in bed are isolated, so "in bed" is not the same as "infectious".
- Some infected boys may not have felt ill, or were never counted.
- Some may have been immune at the start, so that $S(0) < N$.

All of these are testable, and each suggests the next model. Finding a failure like this is a success of the method: a good fit did not fool us.

## Boundary value problems: finite differences {#bvp}

An initial value problem gives everything at one point, and a solver marches away from it. A **boundary value problem** gives conditions at two ends. A bridge is fixed at both sides. A rod is held at a known temperature at each end. There is no single place to start from, and even a linear problem may have no solution, exactly one, or infinitely many ([Appendix A.4](D-odes.html#bvp)). The method of this section finds all the values at once, by solving one linear system.

### The discretization {#finite-differences}

Put $n$ points inside the interval, with spacing $h$, and replace each derivative by a difference. For the linear problem $-u'' = f$ with $u = 0$ at both ends,

$$ \frac{-u_{i-1} + 2u_i - u_{i+1}}{h^2} = f_i, \qquad i = 1, \ldots, n, $$ {#eq:fd}

which is the tridiagonal system of [Chapter 5](05-linear.html#sparse). From the table in [Chapter 4](04-calculus.html#derivatives), the second difference differs from $u''$ by $\tfrac{h^2}{12}u''''$ plus higher-order terms, so each row of [[eq:fd]] is off by $-\tfrac{h^2}{12}u''''$. Each equation is therefore wrong by $O(h^2)$. On $[0, 1]$ the system is also stable: the smallest eigenvalue of [[eq:rod-eigenvalues]], divided by $h^2$, is at least 8 and tends to $\pi^2$ as $h \to 0$. So the solution is wrong by $O(h^2)$ too, at least in the root-mean-square sense; the two theorems below make this precise and give the bound at every grid point.

![The stencil. Each equation links a point to its two neighbors. The values at the ends are known and move to the right-hand side.](fig:stencil)

::: {.algorithm #alg:fd title="Finite differences for a linear boundary value problem"}
Input: $-u'' + r(x)\,u = f(x)$ on $[a, b]$ with $u(a) = u_a$ and $u(b) = u_b$, and a number of inner points $n$
Output: approximations $u_i \approx u(x_i)$
$h \gets (b - a)/(n + 1)$, $x_i \gets a + ih$
for $i = 1, \ldots, n$ do
  row $i$: $-1/h^2$ at $i-1$, $\ 2/h^2 + r(x_i)$ at $i$, $\ -1/h^2$ at $i+1$; right-hand side $g_i = f(x_i)$
$g_1 \gets g_1 + u_a/h^2$, $g_n \gets g_n + u_b/h^2$ // known end values move to the right
solve the tridiagonal system // Thomas algorithm, $O(n)$
return $u_1, \ldots, u_n$, and check the observed order by halving $h$
:::

The system is solved by [[alg:thomas]] in $O(n)$ operations. That algorithm needs no pivoting when the matrix is symmetric positive definite, and part 1 of [[thm:bvp-stability]] below shows that it is whenever $r \ge 0$. (With $r = 0$ the rows are only weakly diagonally dominant, so diagonal dominance alone does not settle it; positive definiteness does.) The setup cell turns both algorithms into code:

```{.python .live .setup}
def thomas(lower, diag, upper, b):
    """Solve a tridiagonal system by the Thomas algorithm.
    Row i has lower[i-1], diag[i], upper[i]; lower and upper have length n - 1."""
    d = np.array(diag, dtype=float)
    b = np.array(b, dtype=float)
    n = len(d)
    for i in range(1, n):                      # eliminate
        w = lower[i - 1] / d[i - 1]
        d[i] -= w * upper[i - 1]
        b[i] -= w * b[i - 1]
    x = np.zeros(n)
    x[-1] = b[-1] / d[-1]
    for i in range(n - 2, -1, -1):             # back substitution
        x[i] = (b[i] - upper[i] * x[i + 1]) / d[i]
    return x


def fd_bvp(r, f, a, b, u_a, u_b, n):
    """Finite differences for -u'' + r(x) u = f(x), u(a) = u_a, u(b) = u_b, with n inner points."""
    h = (b - a) / (n + 1)
    x = a + h * np.arange(1, n + 1)
    diag = 2 / h**2 + r(x) * np.ones(n)
    off = np.full(n - 1, -1 / h**2)
    g = f(x) * np.ones(n)
    g[0] += u_a / h**2                          # known end values move to the right
    g[-1] += u_b / h**2
    return x, thomas(off, diag, off, g)
```

The observed order confirms the argument. The exact solution of $-u'' = \pi^2\sin\pi x$, $u(0) = u(1) = 0$, is $\sin\pi x$:

```{.python .live}
previous = None
print("    h          error    observed order")
for n in [9, 19, 39, 79, 159]:
    x, u = fd_bvp(lambda x: 0.0, lambda x: np.pi**2 * np.sin(np.pi * x), 0, 1, 0, 0, n)
    e = np.max(np.abs(u - np.sin(np.pi * x)))
    print(f"{1 / (n + 1):.5f}   {e:.3e}" + ("" if previous is None else f"   {np.log2(previous / e):8.2f}"))
    previous = e
```

### Stability and convergence

The argument "each equation is wrong by $O(h^2)$, and the system is stable" can be made into a theorem with explicit constants. Let $A$ be the matrix of [[alg:fd]]: row $i$ has $-1/h^2$ off the diagonal and $2/h^2 + r_i$ on it, with $r_i = r(x_i)$ and $h = (b - a)/(n + 1)$. For a vector $\mathbf v$, write $\|\mathbf v\|_\infty = \max_i |v_i|$, and $\mathbf v \ge \mathbf 0$ if every $v_i \ge 0$.

In words, when $r \ge 0$ the matrix $A$ behaves like the differential equation it comes from:

- **Maximum principle.** If every entry of $A\mathbf v$ is $\ge 0$, then every entry of $\mathbf v$ is $\ge 0$. (A load that pushes one way gives a solution on one side.)
- **Size bound.** The solution of $A\mathbf u = \mathbf g$ satisfies $\|\mathbf u\|_\infty \le \tfrac18(b - a)^2\|\mathbf g\|_\infty$.

$A$ is also symmetric and positive definite. The precise statement, [[thm:bvp-stability]], and its proof are in the box below.

<details class="proof"><summary>Precise statement and proof (optional)</summary>

::: {.theorem #thm:bvp-stability title="Stability of the finite-difference matrix"}
Suppose $r_i \ge 0$ for $i = 1, \ldots, n$. Then:

1. $A$ is symmetric and positive definite.
2. (*Discrete maximum principle*) If $A\mathbf v \ge \mathbf 0$, then $\mathbf v \ge \mathbf 0$.
3. For every vector $\mathbf v$,
$$ \|\mathbf v\|_\infty \le \frac{(b - a)^2}{8}\,\|A\mathbf v\|_\infty. $$
In particular, the solution of $A\mathbf u = \mathbf g$ satisfies $\|\mathbf u\|_\infty \le \tfrac18(b - a)^2\|\mathbf g\|_\infty$. For $r = 0$ on $[0, 1]$ the constant $\tfrac18$ is attained when $\mathbf g$ is constant and $n$ is odd.
:::

**Proof.** Extend every vector by $v_0 = v_{n+1} = 0$, so that $(A\mathbf v)_i = (2v_i - v_{i-1} - v_{i+1})/h^2 + r_iv_i$ for every $i$.

*1.* $A$ is symmetric by construction. Summing by parts, $\mathbf v^{\mathsf T}A\mathbf v = h^{-2}\sum_{i=0}^{n}(v_{i+1} - v_i)^2 + \sum_{i=1}^n r_iv_i^2$. Both sums are $\ge 0$. If the total is zero, every difference $v_{i+1} - v_i$ is zero, and since $v_0 = 0$, $\mathbf v = \mathbf 0$.

*2.* Suppose some $v_i < 0$. Let $k$ be the smallest index at which $\mathbf v$ takes its minimum value $v_k < 0$. Then $v_{k-1} > v_k$ (if $k = 1$, because $v_0 = 0$; otherwise because $k$ is the smallest such index), and $v_{k+1} \ge v_k$. So $(A\mathbf v)_k = \big[(v_k - v_{k-1}) + (v_k - v_{k+1})\big]/h^2 + r_kv_k < 0$, since the first difference is negative, the second is $\le 0$, and $r_kv_k \le 0$. This contradicts $A\mathbf v \ge \mathbf 0$.

*3.* Let $w_i = \tfrac12(x_i - a)(b - x_i)$. It is a quadratic with second derivative $-1$, so its second difference is exact: $(2w_i - w_{i-1} - w_{i+1})/h^2 = 1$, with $w_0 = w_{n+1} = 0$. Hence $(A\mathbf w)_i = 1 + r_iw_i \ge 1$. Let $G = \|A\mathbf v\|_\infty$. Then each entry of $A(G\mathbf w \pm \mathbf v)$ is $G(1 + r_iw_i) \pm (A\mathbf v)_i \ge G - |(A\mathbf v)_i| \ge 0$. By part 2, $G\mathbf w \pm \mathbf v \ge \mathbf 0$, so $|v_i| \le Gw_i \le G(b - a)^2/8$, since $(b - a)^2/8$ is the largest value of $\tfrac12(x - a)(b - x)$. For $r = 0$ on $[0, 1]$ with every $g_i = c$, the solution is $\mathbf u = c\,\mathbf w$. For odd $n$ the midpoint is a grid point, where $w_i = \tfrac18$, so equality holds.

</details>

Part 3 is most useful for a vector whose end values are zero, such as the error in the next theorem. With nonzero end values, [[alg:fd]] puts $u_a/h^2$ into $g_1$, and the bound, though true, is far from sharp. A numerical check: for $r = 0$ on $[0, 1]$, $\|A^{-1}\|_\infty$ is exactly $0.125$ for $n = 1, 3, 9, 39$ and slightly less for even $n$ ($0.1240$ for $n = 10$).

::: {.theorem #thm:bvp-convergence title="Second-order convergence of finite differences"}
Let $r$ and $f$ be continuous on $[a, b]$ with $r \ge 0$, and let the solution $u$ of $-u'' + r(x)\,u = f(x)$, $u(a) = u_a$, $u(b) = u_b$, have four continuous derivatives, with $M_4 = \max_{[a,b]}|u''''|$. Then the values $u_i$ computed by [[alg:fd]] satisfy
$$ \max_{1 \le i \le n}|u_i - u(x_i)| \le \frac{(b - a)^2M_4}{96}\,h^2. $$
:::

<details class="proof"><summary>Proof</summary>

*Consistency.* Taylor's theorem with four terms and a remainder gives $u(x_i \pm h) = u \pm hu' + \tfrac{h^2}{2}u'' \pm \tfrac{h^3}{6}u''' + \tfrac{h^4}{24}u''''(\xi_\pm)$, all at $x_i$ except the last. Adding, and using the intermediate value theorem on the average of $u''''(\xi_+)$ and $u''''(\xi_-)$,
$$ \frac{-u(x_{i-1}) + 2u(x_i) - u(x_{i+1})}{h^2} = -u''(x_i) - \frac{h^2}{12}u''''(\xi_i) $$
for some $\xi_i$ in $(x_{i-1}, x_{i+1})$. Let $\mathbf U$ be the vector of exact values $u(x_i)$. Because $u(a) = u_a$ and $u(b) = u_b$ are exactly the end values moved into $\mathbf g$, this says $A\mathbf U = \mathbf g + \mathbf t$ with truncation errors $t_i = -\tfrac{h^2}{12}u''''(\xi_i)$, so $\|\mathbf t\|_\infty \le h^2M_4/12$.

*Stability.* The computed vector satisfies $A\mathbf u = \mathbf g$. Subtracting, the error $\mathbf e = \mathbf u - \mathbf U$ satisfies $A\mathbf e = -\mathbf t$. By part 3 of [[thm:bvp-stability]], $\|\mathbf e\|_\infty \le \tfrac18(b - a)^2\|\mathbf t\|_\infty \le (b - a)^2M_4h^2/96$.

</details>

Check it on the table above: $u = \sin\pi x$ on $[0, 1]$ has $M_4 = \pi^4$, so the bound is $\pi^4h^2/96 \approx 1.015h^2$. The observed errors are $0.81$ times the bound at every $h$ (for example $5.14 \times 10^{-4}$ against $6.34 \times 10^{-4}$ at $h = 0.025$). The bound is close, and the ratio is constant, as an $O(h^2)$ error should be.

Nonlinear boundary value problems lead to nonlinear systems with the same tridiagonal pattern. Newton's method ([Chapter 2](02-roots.html#newton)) can solve them from a good enough first guess, with one tridiagonal solve per step, and SciPy's `solve_bvp` does something similar with a more accurate formula, adding points where they are needed.

::: {.callout .quiz title="Check yourself"}
1. [[thm:bvp-stability]] requires $r \ge 0$. Check that $u = \sin\pi x$ solves $-u'' - \pi^2u = 0$ with $u(0) = u(1) = 0$, an equation with $r = -\pi^2 < 0$. Since $u = 0$ is also a solution, what does this say about uniqueness when $r < 0$?
2. The finite-difference solution of $-u'' = 1$, $u(0) = u(1) = 0$ has no error at all, for every $n$. Which theorem explains this?
3. Halving $h$ reduced the error by a factor of about 4 in the table above. What factor would you expect for $u = e^x$ on $[0, 1]$, and why?

<details><summary>Answers</summary>

1. $-(\sin\pi x)'' = \pi^2\sin\pi x$, so $-u'' - \pi^2u = 0$, and $\sin 0 = \sin\pi = 0$. So this problem has two different solutions, $0$ and $\sin\pi x$: with $r$ negative, uniqueness can fail, which is why the theorem needs $r \ge 0$. (For reading: the optional proof uses $r \ge 0$ in all three parts.) Also, the matrix with the constant $r = -(2 - 2\cos\pi h)/h^2$ is singular, by [[eq:rod-eigenvalues]].
2. [[thm:bvp-convergence]]: the exact solution $x(1 - x)/2$ has $u'''' = 0$, so $M_4 = 0$ and the bound is zero.
3. Also about 4: $e^x$ is smooth, so the error behaves like a constant times $h^2$, and [[thm:bvp-convergence]] guarantees it is at most $(b-a)^2M_4h^2/96$ with $M_4 = e$.

</details>
:::

### Model-driven and data-driven: a cooling fin {#fin}

A metal fin of length $\ell$ is attached to a hot engine at temperature $T_b$, and loses heat to air at $T_a$. Let $\theta = T - T_a$ be the temperature above the air. Take a thin slice of the fin, of length $dx$, with cross-section area $A$ and perimeter $P$. Heat flows in along the fin by conduction, $-kA\theta'$ (Fourier's law, with conductivity $k$), and leaves through the surface at the rate $\eta P\,dx\,\theta$, where $\eta$ is the heat-transfer coefficient. In a steady state, what flows in minus what flows out along the fin equals what leaves through the surface:

$$ kA\,\theta'' = \eta P\,\theta, \qquad m^2 = \frac{\eta P}{kA}. $$ {#eq:fin-balance}

![The fin. Heat enters from the engine on the left, flows along the fin, and leaves through its surface into the air.](fig:fin)

With the engine end held hot and an insulated tip, the problem is

$$ \theta'' = m^2\,\theta, \qquad \theta(0) = T_b - T_a, \qquad \theta'(\ell) = 0. $$

The last condition says that no heat leaves through the tip, a good approximation because the tip's area is tiny compared with the fin's surface. The exact solution is

$$ \theta(x) = \theta(0)\,\frac{\cosh\big(m(\ell - x)\big)}{\cosh(m\ell)}, $$ {#eq:fin-exact}

which satisfies $\theta'' = m^2\theta$ and has $\theta'(\ell) = 0$. The **efficiency**, the heat lost compared with a fin that is at $\theta(0)$ everywhere, is the average of $\theta/\theta(0)$:

$$ \text{efficiency} = \frac{\tanh(m\ell)}{m\ell}. $$ {#eq:fin-efficiency}

For $m = 15$ per meter and $\ell = 0.1$ m, $m\ell = 1.5$, so the efficiency is $0.905/1.5 = 0.60$.

**The tip condition in the code.** The condition at the tip is on $\theta'$, not on $\theta$, so [[alg:fd]] and its two theorems do not apply as stated. A centered difference at the tip, $(\theta_{n+1} - \theta_{n-1})/(2h) = 0$, uses a "ghost" point outside the fin. It gives $\theta_{n+1} = \theta_{n-1}$, and the equation at the tip becomes $-2\theta_{n-1} + (2 + m^2h^2)\,\theta_n = 0$. That is the $-2$ in the code below. The matrix is no longer symmetric, but every row is strictly diagonally dominant ($2 + m^2h^2 > 2$), so [[alg:thomas]] still needs no pivoting. A one-sided difference at the tip would be only first order; the observed errors below show that the ghost point keeps the method second order.

The constant $m$ depends on the heat-transfer coefficient, which is hard to calculate and easy to infer from data. We solve the equation with finite differences, and fit $m$ to thermometer readings:

```{.python .live .setup}
def fin(m, length=0.1, excess=80.0, n=100):
    """Temperature excess along the fin. Returns positions x and theta at x = 0, h, ..., length."""
    h = length / n
    lower = np.full(n - 1, -1.0)
    lower[-1] = -2.0                  # the tip: theta' = 0 makes the outside neighbor equal the inside one
    rhs = np.zeros(n); rhs[0] = excess
    theta = thomas(lower, np.full(n, 2 + (m * h)**2), np.full(n - 1, -1.0), rhs)
    return np.linspace(0, length, n + 1), np.concatenate([[excess], theta])
```

```{.python .live}
# Verify: compare with the exact solution cosh(m (length - x)) / cosh(m length)
for n in [25, 50, 100]:
    x, th = fin(15.0, n=n)
    print(f"n = {n:3d}: largest error {np.max(np.abs(th - 80 * np.cosh(15 * (0.1 - x)) / np.cosh(1.5))):.2e} degrees")

# Infer m from six readings (simulated with m = 15 and an error of 0.5 degrees)
x_obs = np.array([0.01, 0.025, 0.04, 0.06, 0.08, 0.1])
T_obs = 80 * np.cosh(15 * (0.1 - x_obs)) / np.cosh(1.5) + np.random.default_rng(2).normal(0, 0.5, 6)
fit = least_squares(lambda p: np.interp(x_obs, *fin(p[0])) - T_obs, [5.0], bounds=(0.1, 100), x_scale=10)
se = np.sqrt(2 * fit.cost / 5 / (fit.jac.T @ fit.jac)[0, 0])
print(f"m = {fit.x[0]:.2f} ± {se:.2f} per meter (truth 15)")

x, th = fin(fit.x[0])
from scipy.integrate import trapezoid
print(f"efficiency: {100 * trapezoid(th, x) / (x[-1] - x[0]) / 80:.0f}% of the heat loss of a fin that is hot everywhere")
```

This small example contains the whole course. A balance law gave the equation, a linear solver gave its solution, an exact formula verified the code, and data gave the one number that theory could not.

::: {.callout .next title="Where this leads"}
Multistep methods (Adams and BDF) reuse earlier values instead of new stages, and their convergence theory adds a stability condition on the recurrence itself. Hairer, Nørsett and Wanner, *Solving Ordinary Differential Equations I: Nonstiff Problems*, and Hairer and Wanner, *Solving Ordinary Differential Equations II: Stiff and Differential-Algebraic Problems* (both Springer), are the standard references for order conditions, step-size control and stiffness. For orbits and other systems with a conserved energy, symplectic methods with a fixed step keep the energy error small and bounded over very long times; see Hairer, Lubich and Wanner, *Geometric Numerical Integration* (Springer). Chapter 9 uses these solvers to study equilibria, oscillations and chaos. The finite-difference theorems of the last section show that consistency plus stability gives convergence. They are the one-dimensional case of the error analysis of finite differences for partial differential equations, where the same maximum principle and comparison-function argument work for Poisson's equation in two and three dimensions; see R. J. LeVeque, *Finite Difference Methods for Ordinary and Partial Differential Equations* (SIAM, 2007; [reference](L-references.html#leveque)).
:::

## Summary

| Method | Order | Cost per step | Use |
|:---|:---|:---|:---|
| Euler | 1 | 1 evaluation of $f$ | learning, quick checks |
| Heun | 2 | 2 evaluations | simple and reasonable |
| RK4 | 4 | 4 evaluations | fixed-step work |
| `RK45` | 5(4) | 6 evaluations, adaptive step | first choice |
| `Radau`, `BDF` | implicit | Newton iterations with linear solves, adaptive step | stiff problems |
| Finite differences ([[alg:fd]]) | 2 | the whole interval at once: one tridiagonal solve | boundary value problems |
| `solve_ivp` with `events` | that of the method | one root-finding per crossing | stop at a landing or a threshold |
| `solve_ivp` with limits (`min`, `max`) in $f$ | that of the method away from the corners | as for the method | controllers with saturation; check by changing `rtol` |

**References and further reading** (optional; full details in [Appendix C.5](L-references.html)): [Brown](L-references.html#brown), Ch. 17–18; [Stanescu and Lee](L-references.html#stanescu), 10.1–10.8; [Mitsotakis](L-references.html#mitsotakis), 8.2–8.4; [Smith](L-references.html#smith), 7.6; [Kutz](L-references.html#kutz), 8.1–8.3. Multistep methods ([Stanescu and Lee](L-references.html#stanescu), 10.7) and implicit Runge–Kutta methods ([Mitsotakis](L-references.html#mitsotakis), 8.3.2) are optional.

## Practice problems {#practice}

These problems are similar in scope to exam questions: about 10–15 minutes each, by hand with a calculator, without a computer. When a problem shows code and its output, read them; you do not need to run anything. A solution is hidden under each one.

**Problem 1 (Chemistry: the reaction chain A → B → C).** In the first-order reactions $A \to B \to C$, the concentrations obey
$$ a' = -k_1a, \qquad b' = k_1a - k_2b, \qquad c' = k_2b, $$
with $a(0) = 1$ mol/L, $b(0) = c(0) = 0$, $k_1 = 1$ per minute and $k_2 = 2$ per minute.

(a) Show that $a + b + c$ is constant.

(b) Verify that $b(t) = e^{-t} - e^{-2t}$.

(c) Find the time when $b$ is largest, and that largest value.

(d) Take two steps of Euler's method with $h = 0.1$ min.

(e) Take one step of Heun's method [[eq:heun]] with $h = 0.1$ min.

(f) Compare your values of $b$ from (d) and (e) with the exact values $b(0.1) = 0.0861$ and $b(0.2) = 0.1484$.

(g) Now suppose B is very short-lived, with $k_2 = 1000$ per minute. Find the eigenvalues of the Jacobian.

(h) Using (g), find the largest stable step for Euler's method.

(i) Why is this problem called stiff?

(j) What would you use instead of Euler's method?

<details><summary>Solution</summary>

(a) $a' + b' + c' = -k_1a + k_1a - k_2b + k_2b = 0$.

(b) With $a = e^{-t}$, $b = e^{-t} - e^{-2t}$ gives $b' = -e^{-t} + 2e^{-2t}$ and $a - 2b = -e^{-t} + 2e^{-2t}$, so $b' = k_1a - k_2b$, and $b(0) = 0$.

(c) $b' = 0$ when $e^{-t} = 2e^{-2t}$, that is, $t = \ln 2 \approx 0.693$ min, where $b = \tfrac12 - \tfrac14 = 0.25$ mol/L.

(d) Euler: the slope at the start is $(-1, 1, 0)$, so $(a, b, c) = (0.9, 0.1, 0)$ after one step. The slope there is $(-0.9,\ 0.9 - 0.2,\ 0.2) = (-0.9, 0.7, 0.2)$, so the second step gives $(0.81, 0.17, 0.02)$.

(e) Heun: the first slope is $\mathbf s_1 = (-1, 1, 0)$, the predicted point is $(0.9, 0.1, 0)$, and the second slope is $\mathbf s_2 = (-0.9, 0.7, 0.2)$, so $\mathbf y_1 = (1, 0, 0) + 0.05\,(-1.9, 1.7, 0.2) = (0.905, 0.085, 0.01)$.

(f) Euler's $b$ is $0.1$ and $0.17$ against $0.0861$ and $0.1484$; Heun's $0.085$ is within $0.0011$. Both keep $a + b + c = 1$.

(g) The Jacobian $\begin{pmatrix} -k_1 & 0 & 0\\ k_1 & -k_2 & 0\\ 0 & k_2 & 0\end{pmatrix}$ is lower triangular, so its eigenvalues are $-1$, $-1000$ and $0$.

(h) By [[thm:ode-stability]], Euler needs $h \le 2/1000 = 0.002$ min.

(i) The step from (h) is tiny, although $a$ and $c$ change on a time scale of a minute. The step is limited by stability, not accuracy: the problem is stiff.

(j) Backward Euler is stable for every $h$, and `solve_ivp` with `method="Radau"` or `"BDF"` would be the practical choice.

</details>

**Problem 2 (Physics: a falling body with drag).** A skydiver falls from rest with quadratic air resistance:
$$ v' = g\left(1 - \frac{v^2}{v_T^2}\right), \qquad v(0) = 0, $$
with $g = 9.81$ m/s² and terminal speed $v_T = 50$ m/s. The exact solution is $v(t) = v_T\tanh(gt/v_T)$.

(a) Take two steps of Euler's method with $h = 1$ s. The exact values are $v(1) = 9.69$ and $v(2) = 18.67$ m/s.

(b) Let $f(v)$ be the right-hand side of the equation. On $0 \le v \le v_T$, show that $L = 2g/v_T$ is a Lipschitz constant. (*Hint:* find the largest $|\partial f/\partial v|$, as in [Appendix A.4](D-odes.html#existence).)

(c) Show that $|v''| \le M = 2g^2/v_T$. (*Hint:* differentiate the equation, $v'' = \frac{\partial f}{\partial v}\,v'$.)

(d) You may assume that the Euler values stay in $[0, v_T]$, which is true here, and use $e^{3.924} \approx 50.6$. Using $L$ from (b) and $M$ from (c), evaluate the bound of [[thm:ode-euler-global]] at $t = 10$ s for $h = 0.1$ s.

(e) The code

```python
g, vT, h = 9.81, 50.0, 0.1
v = 0.0
for n in range(100):                       # 100 steps of 0.1 s
    v = v + h * g * (1 - v**2 / vT**2)
exact = vT * np.tanh(g * 10 / vT)
print(f"Euler v(10) = {v:.4f} m/s, exact {exact:.4f} m/s, error {abs(v - exact):.1e}")
```

prints `Euler v(10) = 48.1579 m/s, exact 48.0621 m/s, error 9.6e-02`. Compare this error with the bound from (d).

(f) Explain the difference between the error and the bound.

<details><summary>Solution</summary>

(a) $v_1 = 0 + 1 \cdot 9.81 = 9.81$. Then $v_2 = 9.81 + 9.81\,(1 - 9.81^2/2500) = 9.81 + 9.81(0.9615) = 19.24$ m/s. Both are too large, by 0.12 and 0.57 m/s.

(b) $\partial f/\partial v = -2gv/v_T^2$, so $|\partial f/\partial v| \le 2g/v_T = 0.392$ per second on $[0, v_T]$, and the mean value theorem gives $L = 2g/v_T$.

(c) $v'' = -(2g/v_T^2)\,v\,v'$, with $0 \le v \le v_T$ and $0 \le v' \le g$, so $|v''| \le 2g^2/v_T$.

(d) $hM/(2L) = hg/2 = 0.49$ m/s and $e^{10L} - 1 \approx 49.6$, so the bound is about $24$ m/s.

(e) The actual error, $0.096$ m/s, is about 250 times smaller than the bound.

(f) The bound allows errors to be amplified by $e^{Lt}$, because $L$ bounds $|\partial f/\partial v|$ without its sign. Here $\partial f/\partial v \le 0$: solutions approach each other as they near $v_T$, so errors made early are damped instead of amplified. The theorem is a guarantee, and here a very cautious one.

</details>

**Problem 3 (Geology: the lead-210 decay chain).** Lead-210, used to date lake and marine sediments from the last century or so, decays through bismuth-210 to polonium-210. The half-lives are 22.2 years, 5.01 days and 138.4 days. The numbers of atoms $P$, $B$ and $O$ obey
$$ P' = -\lambda_PP, \qquad B' = \lambda_PP - \lambda_BB, \qquad O' = \lambda_BB - \lambda_OO, $$
with decay constants $\lambda = \ln 2/(\text{half-life})$.

(a) Compute $\lambda_P$, $\lambda_B$ and $\lambda_O$ per day ($\ln 2 \approx 0.693$, one year $= 365.25$ days).

(b) Find the eigenvalues of the Jacobian.

(c) Find the largest stable step for Euler's method.

(d) Using (c), find the least number of Euler steps that a 100-year simulation needs.

(e) Backward Euler with a step of one year multiplies each mode by $1/(1 + h\lambda)$. Compute these factors.

(f) Compare the factors from (e) with the exact factors $e^{-h\lambda}$, which are about $10^{-22}$, $0.160$ and $0.9693$.

(g) What does backward Euler get right?

(h) What does backward Euler get wrong?

(i) After a few weeks, $B$ changes only on the slow time scale of $P$. Setting $B' \approx 0$, find $B/P$.

(j) Using (i), show that the two isotopes then have the same activity $\lambda N$.

<details><summary>Solution</summary>

(a) $\lambda_P = 0.693/(22.2 \times 365.25) \approx 8.55\times10^{-5}$, $\lambda_B = 0.693/5.01 \approx 0.138$ and $\lambda_O = 0.693/138.4 \approx 0.00501$ per day.

(b) The Jacobian is lower triangular with diagonal $-\lambda_P, -\lambda_B, -\lambda_O$, which are its eigenvalues.

(c) Euler is stable only if $h \le 2/\lambda_B \approx 14.5$ days ([[thm:ode-stability]]).

(d) With that step, 100 years need at least $36{,}525/14.459 \approx 2526.1$, that is 2527 steps, although $P$ changes on a scale of decades. The ratio $\lambda_B/\lambda_P \approx 1600$ makes the problem stiff.

(e) With $h = 365.25$ days: $h\lambda_B \approx 50.5$, $h\lambda_O \approx 1.83$ and $h\lambda_P \approx 0.0312$, so the factors are $1/51.5 \approx 0.019$, $1/2.83 \approx 0.35$ and $1/1.0312 \approx 0.9697$.

(f) The slow lead-210 mode, which a 100-year study cares about, is off by about 0.05% per step; over 100 one-year steps this compounds to about 5% ($1.0005^{100} \approx 1.05$), so a 100-year run would use a shorter step or a higher-order method. The fast modes are damped, as they should be, but by the wrong amounts: 0.35 instead of 0.16 for polonium.

(g) All the factors are between 0 and 1, so nothing blows up or oscillates, and every mode decays, as it should. The qualitative behavior is right, although the slow mode is off by a few percent over a century, as (f) shows.

(h) The fast modes are damped by the wrong amounts, as (f) shows, so the details of the first year are wrong.

(i) $B' \approx 0$ gives $\lambda_BB \approx \lambda_PP$, so $B/P \approx \lambda_P/\lambda_B \approx 6.2\times10^{-4}$.

(j) From (i), the activities $\lambda_BB$ and $\lambda_PP$ are equal. This is why the activity of lead-210 in a sediment can be measured through its daughters once they have reached equilibrium: a few weeks for bismuth-210, about two years for polonium-210.

</details>

**Problem 4 (Astronomy: the energy of an orbit).** In units where $GM = 1$, a planet on a circular orbit of radius 1 has speed 1, period $2\pi$, and energy $E = \tfrac12|\mathbf v|^2 - 1/|\mathbf r| = -0.5$. This code integrates ten orbits with Euler's method and with RK4:

```python
def rhs(u):                                 # u = [x, y, vx, vy]
    r3 = (u[0]**2 + u[1]**2)**1.5
    return np.array([u[2], u[3], -u[0] / r3, -u[1] / r3])

def energy(u):
    return 0.5 * (u[2]**2 + u[3]**2) - 1 / np.hypot(u[0], u[1])

def euler_step(u, h):
    return u + h * rhs(u)

def rk4_step(u, h):
    k1 = rhs(u); k2 = rhs(u + h / 2 * k1)
    k3 = rhs(u + h / 2 * k2); k4 = rhs(u + h * k3)
    return u + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

for n in [2000, 4000]:                      # steps per orbit
    h = 2 * np.pi / n
    for name, step in [("Euler", euler_step), ("RK4", rk4_step)]:
        u = np.array([1.0, 0.0, 0.0, 1.0])  # circular orbit, energy -0.5
        for _ in range(10 * n):             # ten orbits
            u = step(u, h)
        print(f"{name:5s} h = 2pi/{n}: energy error {energy(u) + 0.5:+.1e}, "
              f"radius {np.hypot(u[0], u[1]):.6f}")
```

```
Euler h = 2pi/2000: energy error +1.1e-01, radius 1.294268
RK4   h = 2pi/2000: energy error -2.6e-13, radius 1.000000
Euler h = 2pi/4000: energy error +7.2e-02, radius 1.170288
RK4   h = 2pi/4000: energy error -2.3e-14, radius 1.000000
```

(a) As a simpler model of an oscillation, take $x' = v$, $v' = -x$ with energy $E = \tfrac12(x^2 + v^2)$. Show that one Euler step multiplies $E$ by exactly $1 + h^2$.

(b) Relate the factor $1 + h^2$ from (a) to $R(z) = 1 + z$ with $z = \pm ih$.

(c) What happens to the Euler orbit, according to the output?

(d) Is your answer to (c) consistent with (a)?

(e) Halving $h$ reduces Euler's energy error by a factor of only about 1.5, not 2. Why does that not contradict first-order convergence?

(f) Why should you not read an order from the two RK4 lines?

<details><summary>Solution</summary>

(a) $x_{n+1} = x_n + hv_n$ and $v_{n+1} = v_n - hx_n$, so
$$
\begin{aligned}
x_{n+1}^2 + v_{n+1}^2 &= x_n^2 + 2hx_nv_n + h^2v_n^2 + v_n^2 - 2hx_nv_n + h^2x_n^2\\
&= (1 + h^2)(x_n^2 + v_n^2).
\end{aligned}
$$

(b) The eigenvalues of this system are $\pm i$, so $z = \pm ih$ and $|R(z)|^2 = |1 \pm ih|^2 = 1 + h^2 > 1$: the imaginary axis is outside Euler's stability disk, and every step adds energy.

(c) Euler's energy rises by 0.11 (from $-0.5$ toward 0) and the radius grows by 29%: the planet spirals outward.

(d) This matches (a), where each step multiplies the size of the oscillation by $\sqrt{1 + h^2} > 1$.

(e) First order means the error is about $Ch$ *as $h \to 0$*. Here the error is not small (the radius is off by 17–29%), so higher-order terms still matter, and the ratio is still approaching 2.

(f) The RK4 errors are tiny. Rerunning in extended precision gives $-2.7\times10^{-13}$ at $h = 2\pi/2000$, the same as the printed value, so that one is the method's own error; at $h = 2\pi/4000$ it gives $-8.3\times10^{-15}$, so the printed $-2.3\times10^{-14}$ is mostly rounding from the 40,000 steps. The ratio of about 11 therefore mixes the method's error with rounding and does not measure the order.

</details>

**Problem 5 (Neuroscience: the leaky integrate-and-fire neuron).** Below threshold, the membrane potential of a model neuron obeys
$$ \tau_{\mathrm m} V' = -(V - E_{\mathrm L}) + RI, $$
with $\tau_{\mathrm m} = 10$ ms, $E_{\mathrm L} = -65$ mV and a constant input $RI = 20$ mV (hypothetical values). When $V$ reaches $V_{\text{th}} = -50$ mV, the neuron fires a spike and $V$ is reset to $E_{\mathrm L}$.

(a) Solve the equation with $V(0) = E_{\mathrm L}$. (*Hint:* with $u = V - E_{\mathrm L}$ it is the cooling law of [Chapter 1](01-foundations.html), solved in [Appendix A.4](D-odes.html#exact).)

(b) Using your solution from (a), show that the time to the first spike is $T = \tau_{\mathrm m}\ln\big(RI/(RI - (V_{\text{th}} - E_{\mathrm L}))\big)$.

(c) Using $\ln 4 \approx 1.386$, evaluate $T$.

(d) Using (c), find the firing rate.

(e) Take two Euler steps with $h = 1$ ms from $V = -65$ mV. The exact values are $-63.10$ and $-61.37$ mV.

(f) Explain from the shape of $V(t)$ why Euler's values in (e) are too high.

(g) What does that overshoot do to the computed spike time?

(h) For which steps $h$ is Euler's method stable for this equation?

(i) What does Euler do with $h = 15$ ms?

<details><summary>Solution</summary>

(a) Let $u = V - E_{\mathrm L}$. Then $\tau_{\mathrm m} u' = -u + RI$ with $u(0) = 0$, so $u = RI\,(1 - e^{-t/\tau_{\mathrm m}})$ and $V(t) = E_{\mathrm L} + RI\,(1 - e^{-t/\tau_{\mathrm m}})$.

(b) Setting $V = V_{\text{th}}$ gives $e^{-T/\tau_{\mathrm m}} = 1 - (V_{\text{th}} - E_{\mathrm L})/RI$, which is the formula.

(c) $T = 10\ln(20/5) = 10\ln 4 \approx 13.9$ ms.

(d) The neuron fires about $1000/13.9 \approx 72$ times per second.

(e) $V' = (-(V + 65) + 20)/10$. At $V = -65$, $V' = 2$ mV/ms, so $V_1 = -63.0$. There $V' = 1.8$, so $V_2 = -61.2$.

(f) $V(t)$ is concave ($V'' = -(RI/\tau_{\mathrm m}^2)e^{-t/\tau_{\mathrm m}} < 0$), so each tangent line lies above the curve and Euler overshoots.

(g) The computed potential reaches threshold early, so the computed spike comes too soon and the computed firing rate is too high.

(h) Differences between solutions obey $u' = -u/\tau_{\mathrm m}$, the test equation with $\lambda = -1/\tau_{\mathrm m}$. By [[thm:ode-stability]], Euler is stable for $h \le 2\tau_{\mathrm m} = 20$ ms.

(i) With $h = 15$ ms, each step multiplies the difference from the steady state by $1 - h/\tau_{\mathrm m} = -0.5$: the values overshoot and oscillate around it while they converge. Stable, but useless for timing spikes.

</details>

**Problem 6 (Nuclear science: a radioactive decay chain).** In a decay chain, a parent nuclide decays at rate $\lambda_P$ into a daughter that itself decays at rate $\lambda_D$. Take $\lambda_P = 0.054$ and $\lambda_D = 0.41$ per day. These give half-lives of about 12.8 and 1.7 days, roughly those of the fission products barium-140 and lanthanum-140. The parent fraction is $e^{-\lambda_Pt}$, and the daughter fraction $D(t)$ obeys
$$ D' = \lambda_Pe^{-\lambda_Pt} - \lambda_DD, \qquad D(0) = 0, $$
with exact solution $D(t) = \dfrac{\lambda_P}{\lambda_D - \lambda_P}\big(e^{-\lambda_Pt} - e^{-\lambda_Dt}\big)$, the simplest case of Bateman's equations. A student tests a Heun solver:

```python
lp, ld = 0.054, 0.41                       # per day: parent and daughter decay rates

def daughter(t, D):                        # daughter atoms, as a fraction of the original atoms
    return lp * np.exp(-lp * t) - ld * D

def exact(t):
    return lp / (ld - lp) * (np.exp(-lp * t) - np.exp(-ld * t))

def heun(f, t0, t_end, y0, h):
    n = round((t_end - t0) / h)
    t = t0 + h * np.arange(n + 1)
    y = np.zeros(n + 1); y[0] = y0
    for k in range(n):
        k1 = f(t[k], y[k])
        k2 = f(t[k], y[k] + h * k1)
        y[k + 1] = y[k] + h / 2 * (k1 + k2)
    return t, y

old = None
for h in [0.4, 0.2, 0.1, 0.05]:
    t, D = heun(daughter, 0, 20, 0.0, h)
    err = np.max(np.abs(D - exact(t)))
    ratio = "" if old is None else f"{old / err:6.2f}"
    print(f"h = {h:4.2f}   error {err:.3e}   {ratio}")
    old = err
```

```
h = 0.40   error 1.011e-03   
h = 0.20   error 5.114e-04     1.98
h = 0.10   error 2.583e-04     1.98
h = 0.05   error 1.299e-04     1.99
```

(a) What does the last column measure?

(b) What order does the table show?

(c) What order should Heun's method have?

(d) Find the bug and write the corrected line.

(e) Explain why the bug would *not* show up in the chapter's convergence test on the logistic equation.

(f) After the fix, the error at $h = 0.05$ days is $3.8\times10^{-6}$. Predict the error at $h = 0.025$ days.

(g) When does the daughter fraction peak? (Set $D' = 0$.)

<details><summary>Solution</summary>

(a) The ratio $E(2h)/E(h)$.

(b) A ratio of $2^p$ means order $p$; here the ratio is about 2, so the observed order is 1.

(c) Heun's method is second order, so the ratio should approach 4.

(d) The second slope is evaluated at the wrong time. The line should be `k2 = f(t[k] + h, y[k] + h * k1)`, as in [[eq:heun]].

(e) With the bug, $k_2 = f(t, y + hf) = f + hf_yf + O(h^2)$, which is missing the term $hf_t$, so the step is wrong by about $\tfrac{h^2}{2}f_t$: the local error is $O(h^2)$, and by [[thm:ode-one-step]] the global error is only $O(h)$. Here $f_t = -\lambda_P^2e^{-\lambda_Pt} \ne 0$ because the parent's decay feeds the daughter at a rate that changes with time. The logistic equation does not depend on $t$, so $f_t = 0$ and the bug has no effect there. A test problem should exercise every input of the function.

(f) Second order: halving $h$ divides the error by about 4, so about $9.5\times10^{-7}$. (Running it gives $9.46\times10^{-7}$.)

(g) From the exact solution, $D' = 0$ when $\lambda_Pe^{-\lambda_Pt} = \lambda_De^{-\lambda_Dt}$, that is, at $t = \dfrac{\ln(\lambda_D/\lambda_P)}{\lambda_D - \lambda_P} = \dfrac{\ln 7.59}{0.356} \approx 5.7$ days, when about $9.7\%$ of the original atoms are daughter atoms.

</details>

**Problem 7 (Engineering: a cable under a uniform load).** A hypothetical cable spans $\ell = 4$ m with tension $T = 500$ N and carries a load of $w = 20$ N/m. For small sag, the sag $u(x)$ (downward, in meters) satisfies $-u'' = w/T$ with $u(0) = u(4) = 0$.

(a) Use [[alg:fd]] with $n = 3$ inner points ($h = 1$ m). Write the three equations.

(b) Solve the equations of (a) by hand.

(c) Find the exact solution.

(d) Explain why your answers in (b) have no error at all.

(e) The load is replaced by an uneven one that varies between $0$ and $30$ N/m along the cable. Without solving anything, show that for every $n$ the finite-difference sag is never negative.

(f) Without solving anything, show that for every $n$ the finite-difference sag is never more than $0.12$ m.

<details><summary>Solution</summary>

(a) With $h = 1$ and $w/T = 0.04$, the equations are $2u_1 - u_2 = 0.04$, $-u_1 + 2u_2 - u_3 = 0.04$ and $-u_2 + 2u_3 = 0.04$.

(b) By symmetry $u_1 = u_3$, so $-2u_1 + 2u_2 = 0.04$. Adding this to the first equation gives $u_2 = 0.08$, and then $u_1 = u_3 = 0.06$ m.

(c) Integrating twice, $u = 0.02\,x(4 - x)$.

(d) The exact solution gives $u(1) = u(3) = 0.06$ and $u(2) = 0.08$. Since $u'''' = 0$, $M_4 = 0$ in [[thm:bvp-convergence]], so the error bound is zero: the centered second difference is exact for quadratics.

(e) Now $0 \le g_i = w(x_i)/T \le 30/500 = 0.06$ per meter, and $r = 0$. Since $A\mathbf u = \mathbf g \ge \mathbf 0$, part 2 of [[thm:bvp-stability]] gives $\mathbf u \ge \mathbf 0$.

(f) With $0 \le g_i \le 0.06$ per meter, as in (e), part 3 of [[thm:bvp-stability]] gives $\|\mathbf u\|_\infty \le \tfrac18(b - a)^2\|\mathbf g\|_\infty = \tfrac{16}{8} \times 0.06 = 0.12$ m.

</details>

**Problem 8 (Geology: a geotherm with radioactive heating).** In a hypothetical crust of thickness $\ell = 30$ km, radioactive decay produces heat at a constant rate $H = 10^{-6}$ W/m³, and the conductivity is $k = 2.5$ W/(m·K). With $x$ the depth, the steady temperature satisfies $-kT'' = H$, with $T(0) = 10$ °C at the surface and $T(\ell) = 500$ °C at the base.

(a) Show that $T(x) = T(0) + \big(T(\ell) - T(0)\big)\,x/\ell + \dfrac{H}{2k}\,x(\ell - x)$.

(b) How much warmer than the straight line is the middle of the crust?

(c) What is the temperature in the middle of the crust?

(d) The code below prints `temperature at 15 km: 255000045.00 C`.

```python
kc, H, depth, T_s, T_b = 2.5, 1e-6, 30e3, 10.0, 500.0    # W/(m K), W/m^3, m, deg C, deg C
n = 29
h = depth / (n + 1)
A = (2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)) / h**2
g = np.full(n, H / kc)
g[0] += T_s
g[-1] += T_b
T = np.linalg.solve(A, g)
print(f"temperature at 15 km: {T[n // 2]:.2f} C")
```

Find the bug and write the corrected lines.

(e) After the fix, what does the code print?

(f) Why does it print exactly that number?

<details><summary>Solution</summary>

(a) The linear part has second derivative 0, and $\big(\tfrac{H}{2k}x(\ell - x)\big)'' = \tfrac{H}{2k}(-2) = -H/k$, so $-kT'' = H$. At $x = 0$ and $x = \ell$ the quadratic term vanishes, so the end values hold.

(b) In the middle, the extra term is $H\ell^2/(8k) = 10^{-6} \times (3 \times 10^4)^2/20 = 45$ K.

(c) $T(15\text{ km}) = 10 + 245 + 45 = 300$ °C.

(d) The end values must be divided by $h^2$, as in [[alg:fd]]: `g[0] += T_s / h**2` and `g[-1] += T_b / h**2`. Here $h^2 = 10^6$ m², so the bug multiplies the end values by $10^6$ relative to the rest. That is exactly what the output shows: $255 \times 10^6 + 45$.

(e) It prints `temperature at 15 km: 300.00 C`.

(f) The solution is quadratic, so the finite-difference values are exact by [[thm:bvp-convergence]] ($M_4 = 0$), and $x = 15$ km is the grid point with index 14, that is $x_{15} = 15h$.

</details>

**Problem 9 (Food science: vitamin C in stored juice).** Vitamin C in a carton of juice is lost at a rate proportional to the amount left: $C' = -kC$, with $k = 0.02$ per day at $25$ °C and $C(0) = 40$ mg/100 mL (hypothetical values). Use $\ln 2 = 0.693$, $e^{-0.2} = 0.819$ and $e^{-0.4} = 0.670$.

(a) Write the exact solution $C(t)$.

(b) Find the half-life, the time for half the vitamin C to be lost.

(c) Take two Euler steps [[eq:euler]] with $h = 10$ days.

(d) Compare your answer to (c) with the exact value $C(20)$.

(e) For which step sizes $h$ do the Euler values stay positive?

(f) In a warm warehouse at $35$ °C the rate constant doubles (a hypothetical value). How long does it take there to lose half the vitamin C?

<details><summary>Solution</summary>

(a) $C(t) = 40\,e^{-0.02t}$ mg/100 mL, with $t$ in days.

(b) $e^{-0.02t} = \tfrac12$ gives $t = \ln 2/0.02 \approx 34.7$ days.

(c) Each step multiplies by $1 - hk = 0.8$: $C_1 = 32.0$ and $C_2 = 25.6$ mg/100 mL.

(d) $C(20) = 40\,e^{-0.4} \approx 26.8$, so the error is about $1.2$ mg/100 mL. Euler's factor $0.8$ is smaller than the true factor $e^{-0.2} \approx 0.819$ for each step, so Euler loses vitamin C too fast.

(e) $C_n = 40(1 - 0.02h)^n$ stays positive when $1 - 0.02h > 0$, that is, $h < 50$ days.

(f) $\ln 2/0.04 \approx 17.3$ days, half as long. Storing it $10$ °C warmer halves this juice's shelf life for vitamin C.

</details>

**Problem 10 (Engineering: cruise control).** A car of mass $m = 1000$ kg moving at speed $v$ feels a drag force $cv$ with $c = 50$ N·s/m. The engine pushes with a force $u$, so $m v' = u - cv$. The cruise control should hold the set speed $v_s = 25$ m/s. The values are hypothetical, and the drag is taken to be linear to keep the algebra short.

(a) A proportional controller pushes with $u = K_p(v_s - v)$, where $K_p = 450$ N·s/m. Find the speed at which the car settles.

(b) Explain why, for every $K_p > 0$, the speed in (a) falls short of $v_s$.

(c) A PI controller adds an integral term: $u = K_p e + K_i I$, with $e = v_s - v$, $I' = e$ and $K_i = 50$ N/m. Show that the car can only settle at $v = v_s$.

(d) Find the value of $I$ at that steady state.

(e) The car cruises steadily at 20 m/s with $I = 20$ m when the set speed is raised to 25 m/s. Take two steps of Euler's method with $h = 1$ s for $(v, I)$. The exact speeds are $v(1) = 21.86$ and $v(2) = 23.11$ m/s.

(f) Write the system as $\mathbf y' = A\mathbf y + \mathbf b$ for $\mathbf y = (v, I)$.

(g) Find the eigenvalues of $A$. Use $\sqrt{0.05} \approx 0.2236$.

(h) Using (g), find the largest step for which Euler's method is stable.

(i) The engine can push with at most 2000 N. Use your work in (e) to show that this limit matters right after the set speed is raised.

(j) The code

```python
def top_speed(F_max, clamp):
    def car(t, s):
        v, I = s
        e = 25 - v
        u = 450 * e + 50 * I                      # the force the PI controller asks for (N)
        force = min(max(u, 0), F_max)              # what the engine can deliver
        at_limit = (u > F_max and e > 0) or (u < 0 and e < 0)
        dI = 0 if (clamp and at_limit) else e      # clamping: pause the integral at a limit
        return [(force - 50 * v) / 1000, dI]
    sol = solve_ivp(car, (0, 120), [20, 20], max_step=0.01, rtol=1e-8)
    return sol.y[0].max()

for F_max, clamp in [(np.inf, False), (2000, False), (2000, True)]:
    print(f"limit {F_max} N, clamping {clamp}: top speed {top_speed(F_max, clamp):.2f} m/s")
```

prints

```
limit inf N, clamping False: top speed 25.31 m/s
limit 2000 N, clamping False: top speed 25.67 m/s
limit 2000 N, clamping True: top speed 25.02 m/s
```

Explain why the engine limit makes the car overshoot more.

(k) Explain why clamping removes most of the overshoot.

(l) Why can the eigenvalues from (g) not predict the second line of the output?

<details><summary>Solution</summary>

(a) At a steady state $v' = 0$, so $K_p(v_s - v) = cv$ and $v = K_pv_s/(K_p + c) = 450 \cdot 25/500 = 22.5$ m/s.

(b) Holding any speed $v > 0$ takes a force $cv > 0$, and a proportional controller pushes only when $v < v_s$. The gap is $cv_s/(K_p + c)$, which is positive for every $K_p$.

(c) At a steady state $I' = 0$, and $I' = e$, so $e = 0$ and $v = v_s$.

(d) Then $u = K_iI$ must balance the drag: $K_iI = cv_s = 1250$ N, so $I = 25$ m.

(e) At $t = 0$: $e = 5$ and $u = 450 \cdot 5 + 50 \cdot 20 = 3250$ N, so $v' = (3250 - 1000)/1000 = 2.25$ and $I' = 5$. Then $v_1 = 22.25$ m/s and $I_1 = 25$ m. At $t = 1$: $e = 2.75$ and $u = 1237.5 + 1250 = 2487.5$ N, so $v' = (2487.5 - 1112.5)/1000 = 1.375$ and $I' = 2.75$. Then $v_2 = 23.625$ m/s and $I_2 = 27.75$ m. Both speeds are too high, by $0.39$ and $0.51$ m/s.

(f) $v' = -0.5\,v + 0.05\,I + 11.25$ and $I' = -v + 25$, so
$$ A = \begin{pmatrix} -0.5 & 0.05 \\ -1 & 0 \end{pmatrix}, \qquad \mathbf b = \begin{pmatrix} 11.25 \\ 25 \end{pmatrix}. $$

(g) The characteristic polynomial is $\lambda^2 + 0.5\lambda + 0.05$, so $\lambda = (-0.5 \pm 0.2236)/2$, that is, $-0.138$ and $-0.362$ per second. Both are negative, so the speed approaches $v_s$.

(h) Both eigenvalues are real and negative, so by [[thm:ode-stability]] Euler needs $h \le 2/0.362 \approx 5.5$ s.

(i) At $t = 0$ the controller asks for $3250$ N, more than the engine can give, so for a while the car gets only 2000 N.

(j) With the limit the car speeds up more slowly, so the error stays positive for longer and $I$ grows larger than it would otherwise. When the car reaches 25 m/s, $K_iI$ is more than the 1250 N needed to hold that speed. The surplus can only shrink while $e < 0$, so the car goes faster than $v_s$ until it does. This is integral windup.

(k) Clamping stops $I$ from growing while the engine is at its limit and the error pushes further into it, so $I$ arrives near its steady value of 25 m and there is little surplus to remove.

(l) The eigenvalues describe the linear system of (f). The limit $\min(\max(u, 0), F_{\max})$ makes the equations nonlinear while the engine is at full force, so the linear analysis does not apply then. Even without the limit the car overshoots a little (the first line), although both eigenvalues are real: $e(t)$ is a sum of two decaying exponentials with coefficients of opposite sign, so it crosses zero once.

</details>

## Assignment 7 {#assignment}

The assignment for this chapter is on its own page: **[Assignment 7](assignment-7.html)**. It covers Chapters 7 and 8 in one notebook.

---
title: "Optimization"
---

::: {.callout .objectives title="Learning objectives"}
- State a scientific question as "minimize this function", with or without constraints.
- Use golden-section search, gradient descent and Newton's method, and compare their costs.
- Fit nonlinear models to data, and report the uncertainty of the parameters.
- Explain why stochastic gradient descent uses small random batches of data, and check it against an exact answer.
- Recognize local minima, and use several starting points.
:::

::: {.callout .prereq title="What you need"}
- The gradient, and why $-\nabla f$ is the direction of steepest decrease ([Appendix A.2](B-multivariable.html#gradient)).
- Taylor's theorem in several variables, with the Hessian matrix ([Appendix A.2](B-multivariable.html#taylor)).
- The second-derivative test at a critical point ([Appendix A.2](B-multivariable.html#critical)).
- Eigenvalues of symmetric matrices, and positive definite matrices ([Appendix A.3](C-linear-algebra.html#spectral), [definite matrices](C-linear-algebra.html#definite)).
- Lagrange multipliers ([Appendix A.2](B-multivariable.html#lagrange)).
- Newton's method for $f(x) = 0$ ([Chapter 2](02-roots.html#newton)) and linear least squares ([Chapter 3](03-fitting.html#least-squares)), with its standard errors ([[eq:covariance]]; variance and covariance are in [Appendix A.5](Q-probability.html#expectation)).

If any of these is unfamiliar, read that section first. [Appendix C.1](M-readiness.html) has a short self-check.
:::

::: {.callout .frame title="The question: which parameters fit best, and which design works best?"}
| | |
|:--|:---------------|
| **Model-driven** | Minimize energy, cost or time to find an equilibrium or a design |
| **Data-driven** | Minimize the mismatch between a model and measurements |
| **Verification** | Zero gradient, several starting points, and recovery of known parameters |
:::

::: {.callout .plan title="One week"}
1. One variable, gradients (including stochastic gradient descent) and Newton's method
2. Nonlinear fitting, local minima and constraints
:::

## What is a minimum?

We write every problem as *minimize* $f(\mathbf x)$, since maximizing $f$ is the same as minimizing $-f$. Near a point $\mathbf x$, a smooth function looks like

$$ \begin{gathered} f(\mathbf x + \mathbf s) \approx f(\mathbf x) + \nabla f(\mathbf x)^{\mathsf T}\mathbf s + \tfrac12\,\mathbf s^{\mathsf T}H(\mathbf x)\,\mathbf s, \\ H_{ij} = \frac{\partial^2 f}{\partial x_i\,\partial x_j}. \end{gathered} $$ {#eq:quadratic-model}

Every method in this chapter comes from this one formula. At a minimum in the interior, the linear term must vanish, or a small step against the gradient would go lower. So $\nabla f = \mathbf 0$. That is also true at maxima and saddle points. The **Hessian** $H$ tells them apart: if all its eigenvalues are positive, the point is a minimum. If some are negative, it is not.

![Three points with zero gradient. Only the signs of the eigenvalues of the Hessian tell them apart.](fig:critical-points)

The precise statement has a necessary half and a sufficient half, and they are not the same.

::: {.theorem #thm:opt-conditions title="Conditions for a local minimum"}
Let $f$ have continuous second partial derivatives on an open set containing $\mathbf x^*$, and let $H$ be its Hessian.

1. **Necessary.** If $\mathbf x^*$ is a local minimum of $f$, then $\nabla f(\mathbf x^*) = \mathbf 0$ and $H(\mathbf x^*)$ is positive semidefinite.
2. **Sufficient.** If $\nabla f(\mathbf x^*) = \mathbf 0$ and $H(\mathbf x^*)$ is positive definite, then $\mathbf x^*$ is a strict local minimum: $f(\mathbf x) > f(\mathbf x^*)$ for every $\mathbf x \ne \mathbf x^*$ close enough to $\mathbf x^*$.
:::

<details class="proof"><summary>Proof</summary>

Fix a vector $\mathbf s$ and let $\phi(t) = f(\mathbf x^* + t\mathbf s)$. By the chain rule ([Appendix A.2](B-multivariable.html#taylor)), $\phi'(t) = \nabla f(\mathbf x^* + t\mathbf s)^{\mathsf T}\mathbf s$ and $\phi''(t) = \mathbf s^{\mathsf T}H(\mathbf x^* + t\mathbf s)\,\mathbf s$, and $\phi''$ is continuous near $t = 0$.

*Necessary.* If $\mathbf x^*$ is a local minimum, then $t = 0$ is a local minimum of $\phi$. If $\phi'(0) \ne 0$, then $\phi(t) = \phi(0) + t\phi'(0) + o(t)$ is below $\phi(0)$ for small $t$ of the opposite sign, so $\phi'(0) = 0$. Taking $\mathbf s = \nabla f(\mathbf x^*)$ gives $\|\nabla f(\mathbf x^*)\|^2 = 0$. Next, Taylor's theorem in one variable gives $\phi(t) = \phi(0) + \tfrac12 t^2\phi''(\tau_t)$ with $\tau_t$ between $0$ and $t$. For small $t \ne 0$ the left side is at least $\phi(0)$, so $\phi''(\tau_t) \ge 0$. Letting $t \to 0$ and using continuity, $\mathbf s^{\mathsf T}H(\mathbf x^*)\mathbf s = \phi''(0) \ge 0$. This holds for every $\mathbf s$.

*Sufficient.* Let $\mu > 0$ be the smallest eigenvalue of $H(\mathbf x^*)$, so $\mathbf s^{\mathsf T}H(\mathbf x^*)\mathbf s \ge \mu\|\mathbf s\|^2$ (the Rayleigh quotient, [Appendix A.3](C-linear-algebra.html#spectral)). The entries of $H$ are continuous, so there is a $\rho > 0$ with $\|H(\mathbf y) - H(\mathbf x^*)\|_2 \le \mu/2$ whenever $\|\mathbf y - \mathbf x^*\| < \rho$. Let $0 < \|\mathbf s\| < \rho$. Taylor's theorem with $\nabla f(\mathbf x^*) = \mathbf 0$ gives $f(\mathbf x^* + \mathbf s) - f(\mathbf x^*) = \tfrac12\mathbf s^{\mathsf T}H(\mathbf y)\mathbf s$ for a point $\mathbf y$ on the segment, and

$$ \mathbf s^{\mathsf T}H(\mathbf y)\mathbf s \ge \mathbf s^{\mathsf T}H(\mathbf x^*)\mathbf s - \big\lvert\mathbf s^{\mathsf T}\big(H(\mathbf y) - H(\mathbf x^*)\big)\mathbf s\big\rvert \ge \mu\|\mathbf s\|^2 - \tfrac{\mu}{2}\|\mathbf s\|^2 > 0. $$

</details>

Neither half can be reversed. $f(x) = x^4$ has a strict minimum at $0$, but $f''(0) = 0$ is not positive. $f(x) = x^3$ has $f'(0) = 0$ and $f''(0) = 0 \ge 0$, but no minimum at $0$. When the Hessian at a critical point is semidefinite but singular, neither half decides.

So optimization is closely related to root-finding. The difference is that we can also compare values of $f$, and that gives us a way to check progress.

```{.python .live .setup}
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize, minimize_scalar, least_squares
```

## One variable: golden-section search {#golden}

Suppose that $f$ has a single minimum in $[a, b]$. Compare $f$ at two inside points $c < d$. If $f(c) < f(d)$, the minimum is in $[a, d]$. Otherwise it is in $[c, b]$. 

**Where to put the points.** Let each step keep a fraction $w$ of the interval, so on $[0, 1]$ the points are $c = 1 - w$ and $d = w$. If we keep $[0, w]$, its own right-hand inside point is at $w\cdot w$. We want that to be the old point $c$, so that its value can be reused:

$$ w^2 = 1 - w \quad\Longrightarrow\quad w = \frac{\sqrt5 - 1}{2} \approx 0.618. $$ {#eq:golden}

Each step then costs one new evaluation and shrinks the interval by the factor $0.618 = 1/\varphi$, where $\varphi$ is the golden ratio. Reaching a width $\delta$ takes about $\ln\big((b-a)/\delta\big)/0.481$ steps.

![Golden-section search on $f(x) = (x - 2)^2$ over $[0, 5]$. Step through it. Each row is one step, and the shaded band on the curve is the current bracket. The orange point is the only new evaluation, because the other one is reused.](anim:golden)

::: {.algorithm #alg:golden title="Golden-section search"}
Input: $f$ with a single minimum in $[a, b]$, and a tolerance $\delta$
Output: a point within $\delta/2$ of the minimum (in exact arithmetic; see the note below)
$w \gets (\sqrt5 - 1)/2$
$c \gets b - w(b - a)$, $d \gets a + w(b - a)$, and evaluate $f(c)$ and $f(d)$
while $b - a > \delta$ do
  if $f(c) < f(d)$ then
    $b \gets d$, $d \gets c$ // reuse $f(c)$
    $c \gets b - w(b - a)$, and evaluate $f(c)$
  else
    $a \gets c$, $c \gets d$ // reuse $f(d)$
    $d \gets a + w(b - a)$, and evaluate $f(d)$
return $(a + b)/2$
:::

**By hand.** For $f(x) = (x-2)^2$ on $[0, 5]$:

| $a$ | $b$ | $c$ | $d$ | $f(c)$ | $f(d)$ | Keep |
|:--|:--|:--|:--|:--|:--|:--|
| 0 | 5 | 1.910 | 3.090 | 0.008 | 1.188 | $[a, d]$ |
| 0 | 3.090 | 1.180 | 1.910 | 0.672 | 0.008 | $[c, b]$ |
| 1.180 | 3.090 | 1.910 | 2.361 | 0.008 | 0.130 | $[a, d]$ |

"A single minimum" needs a precise meaning. Call $f$ **unimodal** on $[a, b]$ if there is a point $x^*$ such that $f$ is strictly decreasing on $[a, x^*]$ and strictly increasing on $[x^*, b]$. No derivatives are assumed.

::: {.theorem #thm:opt-golden title="Golden-section search"}
Let $f$ be unimodal on $[a, b]$ with minimum at $x^*$, and run [[alg:golden]] in exact arithmetic. After every pass through the loop, $x^*$ is still in $[a, b]$, the new width $b - a$ is $w$ times the old one, and the two inside points are again $c = b - w(b - a)$ and $d = a + w(b - a)$, one of which was already evaluated. So after $k$ passes the width is $w^k(b_0 - a_0)$, and $f$ has been evaluated $k + 2$ times.
:::

<details class="proof"><summary>Proof</summary>

Suppose that at the start of a pass $c = b - w(b - a)$ and $d = a + w(b - a)$. Since $w^2 = 1 - w$ by [[eq:golden]], $c = a + (1 - w)(b - a) = a + w^2(b - a)$, and since $w^2 < w$, $a < c < d < b$.

*Case $f(c) < f(d)$.* If $x^* \ge d$, then $c < d \le x^*$ both lie where $f$ is strictly decreasing, so $f(c) > f(d)$, a contradiction. So $x^* < d$, and the new bracket $[a, d]$ contains $x^*$. Its width is $d - a = w(b - a)$. Its right inside point should be $a + w(d - a) = a + w^2(b - a)$, which is the old $c$: that is the reused value.

*Case $f(c) \ge f(d)$.* If $x^* \le c$, then $x^* \le c < d$ both lie where $f$ is strictly increasing, so $f(c) < f(d)$, a contradiction. So $x^* > c$, and the new bracket $[c, b]$ contains $x^*$. Its width is $b - c = w(b - a)$. Its left inside point should be $b - w(b - c) = b - w^2(b - a)$, which is the old $d$, because $d = b - (1 - w)(b - a)$.

In both cases the algorithm computes the one missing point from the same formula, so the assumption holds again at the next pass. The count follows: two evaluations before the loop, and one in each pass.

</details>

So the loop stops after the smallest $k$ with $w^k(b_0 - a_0) \le \delta$, that is, $k = \big\lceil \ln\big((b_0 - a_0)/\delta\big)/\ln(1/w)\big\rceil$ with $\ln(1/w) \approx 0.481$. The midpoint it returns is within $\delta/2$ of $x^*$. If $f$ is not unimodal, the comparison can throw away the part of the interval that contains the lowest value, and the search finds some other local minimum.


```{.python .live .setup}
def golden(f, a, b, tol=1e-8):
    """Minimize a function with a single minimum in [a, b]. Returns (x, number of evaluations)."""
    w = (np.sqrt(5) - 1) / 2
    c, d = b - w * (b - a), a + w * (b - a)
    fc, fd, count = f(c), f(d), 2
    while b - a > tol:
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - w * (b - a); fc = f(c)
        else:
            a, c, fc = c, d, fd
            d = a + w * (b - a); fd = f(d)
        count += 1
    return (a + b) / 2, count
```

### Model-driven: the cheapest can {#can}

A can must hold $V = 355$ cm³. Which radius uses the least metal? With height $h = V/(\pi r^2)$, the area is $A(r) = 2\pi r^2 + 2V/r$. Setting $A'(r) = 0$ gives $r = \sqrt[3]{V/(2\pi)}$, and so $h = 2r$.

```{.python .live}
V = 355.0
area = lambda r: 2 * np.pi * r**2 + 2 * V / r
r, count = golden(area, 1, 10)
exact = (V / (2 * np.pi))**(1 / 3)
print(f"golden section: r = {r:.10f} cm after {count} evaluations")
print(f"exact:          r = {exact:.10f} cm,  height / radius = {V / (np.pi * r**3):.6f}")
print(f"error: {abs(r - exact):.1e}")
```

Real cans are taller than this, so the model leaves something out, such as the thicker metal in the ends, the waste from cutting circles, or the shape of a hand. The optimum of a model is only as good as the model.

::: {.callout .note title="Why not ask for 15 digits?"}
Near a minimum, $f(x) \approx f(x^*) + \tfrac12 f''(x^*)(x-x^*)^2$. A change of $\delta$ in $x$ changes $f$ by about $\tfrac12 f''(x^*)\,\delta^2$. The rounding error in $f$ is about $\varepsilon|f(x^*)|$, and the change disappears into it once $\delta$ is near $\sqrt{2\varepsilon|f(x^*)|/f''(x^*)}$: roughly $\sqrt\varepsilon \approx 10^{-8}$ times the scale of the problem. (For the can, $f \approx 277$ and $f'' \approx 38$ give about $6\times10^{-8}$, the same order as the error of about $3\times10^{-8}$ that the code above prints, and larger than the $\delta/2$ that the algorithm promises in exact arithmetic.) Comparing values of $f$ cannot locate a minimum much better than that. Solving $f'(x) = 0$ can.
:::

::: {.callout .quiz title="Check yourself"}
1. Bisection keeps half of the interval at each step. Why does golden-section search not simply put $c$ and $d$ very close to the middle, so that it also keeps about half?
2. A function has two local minima in $[a, b]$. What can golden-section search return?
3. On the can problem, golden-section search with `tol=1e-8` stops with an error of about $3\times10^{-8}$. That is larger than the $\delta/2 = 5\times10^{-9}$ that [[thm:opt-golden]] promises. Which assumption of [[thm:opt-golden]] fails in the computer?

<details><summary>Answers</summary>

1. Two points near the middle are both new at every step, so each step costs two evaluations and keeps about half: a factor of about $\sqrt{1/2} \approx 0.707$ per evaluation. Golden section reuses one point and keeps $0.618$ per evaluation.
2. Possibly either one. The proof of [[thm:opt-golden]] uses unimodality to decide which piece can be thrown away. Without it, the comparison can discard the piece that holds the lower minimum.
3. Exact arithmetic. Near the minimum, $f(c)$ and $f(d)$ differ by less than the rounding error in $f$, so the comparisons no longer tell which side the minimum is on (see the note above).

</details>
:::

## Several variables: gradient descent {#gradient}

The gradient points in the direction of steepest increase, so step the other way:

$$ \mathbf x_{k+1} = \mathbf x_k - \alpha\, \nabla f(\mathbf x_k). $$ {#eq:gradient-descent}

(Of all directions of length 1, $-\nabla f/\|\nabla f\|$ lowers the linear term of [[eq:quadratic-model]] the most.)

The step size $\alpha$ matters. Take a quadratic with its minimum at $\mathbf x^*$ and Hessian eigenvalues between $\mu > 0$ and $L$. Then $\nabla f = H(\mathbf x - \mathbf x^*)$, so the error $\mathbf e = \mathbf x - \mathbf x^*$ obeys

$$ \mathbf e_{k+1} = (I - \alpha H)\,\mathbf e_k. $$ {#eq:gd-error}

Along an eigenvector with eigenvalue $\lambda$, the error is multiplied by $1 - \alpha\lambda$. This is smaller than 1 in size for every $\lambda$ only if $0 < \alpha < 2/L$. The best fixed step makes the two extreme factors equal in size:

$$ \alpha^* = \frac{2}{\mu + L}, \qquad \text{factor} = \frac{\kappa - 1}{\kappa + 1}, \qquad \kappa = \frac L\mu. $$ {#eq:gd-rate}

Here $\kappa$ is the condition number of $H$. With $\kappa = 10$ the factor is $9/11 \approx 0.82$, and each digit of accuracy costs 11 or 12 steps. With $\kappa = 1000$ it costs more than 1100.

![Gradient descent on $f = \tfrac12(x_1^2 + 10x_2^2)$ from $(8, 1.5)$ with three step sizes, side by side. Step through it to 25 steps. A small step is slow. The best fixed step zigzags but converges. A step above $2/L = 0.2$ diverges.](anim:gd-steps)

**By hand.** From $\mathbf x = (8, 1.5)$ with $\alpha = 0.1$: $\nabla f = (8, 15)$, so the next point is $(7.2, 0)$. The second coordinate is solved in one step because $\alpha = 1/10$ is the reciprocal of its eigenvalue. The first still has to shrink by $0.9$ per step.

```{.python .live}
alpha = 0.18    #@ slider 0.02 0.22 0.01
kappa = 10      # the Hessian is diag(1, 10), so alpha must be below 0.2
f = lambda x: 0.5 * (x[0]**2 + kappa * x[1]**2)
grad = lambda x: np.array([x[0], kappa * x[1]])

x = np.array([8.0, 1.5]); path = [x]
for _ in range(40):
    x = x - alpha * grad(x); path.append(x)
path = np.array(path)

g1, g2 = np.meshgrid(np.linspace(-9, 9, 200), np.linspace(-3, 3, 200))
plt.figure(figsize=(7, 3.6))
plt.contour(g1, g2, f([g1, g2]), levels=np.geomspace(0.1, 80, 12), cmap="viridis")
plt.plot(np.clip(path[:, 0], -9, 9), np.clip(path[:, 1], -3, 3), "r.-", lw=0.8)
plt.xlabel("$x_1$"); plt.ylabel("$x_2$"); plt.tight_layout(); plt.show()
print(f"distance from the minimum after 40 steps: {np.linalg.norm(x):.2e}")
```

In a long narrow valley, gradient descent zigzags. A small step is slow along the valley, and a large one bounces off the sides.

### Choosing the step as you go {#line-search}

For most functions $L$ is not known, and it changes from place to place. A **backtracking line search** tries a long step and shortens it until $f$ goes down enough. "Enough" means at least a fixed share $c$ of the decrease that the slope predicts. Along the line, the slope at $\alpha = 0$ is $-\|\nabla f\|^2$, so the test is

$$ f(\mathbf x - \alpha\nabla f) \le f(\mathbf x) - c\,\alpha\,\|\nabla f\|^2, \qquad 0 < c < 1. $$ {#eq:armijo}

![The function along the search direction. The dashed line starts at the tangent's height with a fraction $c$ of its slope. Steps are halved until the curve is below the line.](fig:backtracking)

::: {.algorithm #alg:descent title="Gradient descent with backtracking"}
Input: $f$, $\nabla f$, a starting point $\mathbf x$, a share $c$ (we use $\tfrac12$), a tolerance $\delta$, and a limit $k_{\max}$
Output: a point where the gradient is almost zero
for $k = 1, \ldots, k_{\max}$ do
  $\mathbf g \gets \nabla f(\mathbf x)$
  if $\|\mathbf g\| < \delta$ then return $\mathbf x$
  $\alpha \gets 1$
  while $f(\mathbf x - \alpha\mathbf g) > f(\mathbf x) - c\,\alpha\,\|\mathbf g\|^2$ do $\alpha \gets \alpha/2$
  $\mathbf x \gets \mathbf x - \alpha\mathbf g$
fail: no convergence after $k_{\max}$ steps
:::

**Does the inner loop end?** If the Hessian eigenvalues are at most $L$, then $f(\mathbf x - \alpha\mathbf g) \le f(\mathbf x) - \alpha\|\mathbf g\|^2 + \tfrac L2\alpha^2\|\mathbf g\|^2$. With $c = \tfrac12$, the test passes as soon as $\alpha \le 1/L$. So the search finds a safe step without knowing $L$.

**Exact line search.** At the other extreme, choose $\alpha_k$ to minimize $f(\mathbf x_k - \alpha\,\nabla f(\mathbf x_k))$ exactly. For a quadratic this has a formula. Any quadratic with a symmetric positive definite Hessian $H$ can be written $f(\mathbf x) = f^* + \tfrac12(\mathbf x - \mathbf x^*)^{\mathsf T}H(\mathbf x - \mathbf x^*)$. With $\mathbf g_k = \nabla f(\mathbf x_k)$, setting the derivative with respect to $\alpha$ to zero gives $\alpha_k = \mathbf g_k^{\mathsf T}\mathbf g_k/\mathbf g_k^{\mathsf T}H\mathbf g_k$. The natural way to measure the error is the **energy norm** $\|\mathbf e\|_H = \sqrt{\mathbf e^{\mathsf T}H\mathbf e}$, because $f(\mathbf x) - f^* = \tfrac12\|\mathbf x - \mathbf x^*\|_H^2$.

::: {.theorem #thm:opt-steepest title="Steepest descent with exact line search on a quadratic"}
Let $f(\mathbf x) = f^* + \tfrac12(\mathbf x - \mathbf x^*)^{\mathsf T}H(\mathbf x - \mathbf x^*)$, where $H$ is symmetric positive definite with eigenvalues in $[\mu, L]$, $\mu > 0$, and let $\kappa = L/\mu$. Let $\mathbf x_{k+1} = \mathbf x_k - \alpha_k\nabla f(\mathbf x_k)$ with the exact line search step $\alpha_k$. Then the errors $\mathbf e_k = \mathbf x_k - \mathbf x^*$ satisfy
$$ \begin{gathered} \|\mathbf e_{k+1}\|_H \le \frac{\kappa - 1}{\kappa + 1}\,\|\mathbf e_k\|_H, \\ \text{equivalently}\quad f(\mathbf x_{k+1}) - f^* \le \left(\frac{\kappa - 1}{\kappa + 1}\right)^2\big(f(\mathbf x_k) - f^*\big). \end{gathered} $$
:::

<details class="proof"><summary>Proof</summary>

The exact step does at least as well as any other step along the same line, in particular the fixed step $\alpha^* = 2/(\mu + L)$ of [[eq:gd-rate]]. So $\|\mathbf e_{k+1}\|_H^2 = 2\big(f(\mathbf x_{k+1}) - f^*\big) \le \|(I - \alpha^*H)\mathbf e_k\|_H^2$, using [[eq:gd-error]] for the step $\alpha^*$.

Write $\mathbf e_k = \sum_j c_j\mathbf v_j$ in an orthonormal basis of eigenvectors of $H$, with $H\mathbf v_j = \lambda_j\mathbf v_j$ ([Appendix A.3](C-linear-algebra.html#spectral)). Then $(I - \alpha^*H)\mathbf e_k = \sum_j (1 - \alpha^*\lambda_j)c_j\mathbf v_j$, and

$$ \begin{aligned} \|(I - \alpha^*H)\mathbf e_k\|_H^2 &= \sum_j \lambda_j(1 - \alpha^*\lambda_j)^2c_j^2 \\ &\le \max_j\,(1 - \alpha^*\lambda_j)^2 \sum_j\lambda_jc_j^2 \\ &= \max_j\,(1 - \alpha^*\lambda_j)^2\,\|\mathbf e_k\|_H^2. \end{aligned} $$

For $\lambda \in [\mu, L]$, $|1 - \alpha^*\lambda|$ is largest at the ends, where it equals $(L - \mu)/(L + \mu) = (\kappa - 1)/(\kappa + 1)$.

</details>

The line search does not need to know $\mu$ or $L$, yet it does as well as the best fixed step. It does not do better in the worst case: for $H = \operatorname{diag}(1, \kappa)$ and $\mathbf x_0 - \mathbf x^* = (\kappa, 1)$, one step gives $\mathbf x_1 - \mathbf x^* = \tfrac{\kappa - 1}{\kappa + 1}(\kappa, -1)$, and every later step reduces the energy norm by exactly $(\kappa - 1)/(\kappa + 1)$. That is the zigzag in the valley.

### Data-driven: a few data points at a time {#sgd}

When a model is fitted to data, the function to minimize is usually an average over the data points. For a model with coefficients $\mathbf c$ and $m$ points, the mean squared residual is

$$ F(\mathbf c) = \frac1m\sum_{i=1}^m \ell_i(\mathbf c), \qquad \ell_i(\mathbf c) = \big(y_i - \text{model}(x_i; \mathbf c)\big)^2, $$ {#eq:average-loss}

and its gradient is the average of the $m$ gradients $\nabla\ell_i$. One step of gradient descent therefore touches every data point. With millions of points, each step is expensive, and most of that work is spent making a step direction more precise than it needs to be.

**Stochastic gradient descent** replaces the full average by the average over a small random **batch** $B$ of $b$ points, drawn anew at every step:

$$ \mathbf c_{k+1} = \mathbf c_k - \alpha_k\,\frac1b\sum_{i\in B_k}\nabla\ell_i(\mathbf c_k). $$ {#eq:sgd}

If the batch is drawn uniformly at random, the batch gradient is an unbiased estimate of $\nabla F$: its expected value is the true gradient ([Appendix A.5](Q-probability.html#expectation)). Each step is cheap, but noisy. With a fixed step size the iterates do not settle at the minimum; they keep moving around it, in a region whose size grows with $\alpha$. So the step size is reduced as the iteration goes on. Robbins and Monro ([1951](L-references.html#robbins-monro)) showed that steps with $\sum_k\alpha_k = \infty$ and $\sum_k\alpha_k^2 < \infty$, such as $\alpha_k = \alpha_0/k$, are enough for convergence under suitable conditions. The first condition lets the iterates travel any distance, and the second makes the noise die out.

The box fits a straight line to $m = 100{,}000$ simulated points with both methods, and checks both against the exact least-squares answer from `np.linalg.lstsq`. The work is counted in passes through the data. One pass is one step of gradient descent, which uses the best fixed step of [[eq:gd-rate]] (the Hessian of $F$ is $\tfrac2m A^{\mathsf T}A$, which is close to $2\operatorname{diag}(1, \tfrac13)$ for these data, so $\mu \approx \tfrac23$, $L \approx 2$ and $\alpha^* \approx 0.75$). For stochastic gradient descent, one pass is $m/b$ steps, and the step size is $0.1/(1 + k)$ in pass $k = 0, 1, \ldots$

```{.python .live}
p = 5   #@ slider 3 10 1
batch = 2**p
rng = np.random.default_rng(3)
m = 100_000
x = rng.uniform(-1, 1, m)
y = 2.0 - 3.0 * x + rng.normal(0, 0.5, m)        # simulated: truth c0 = 2, c1 = -3
A = np.column_stack([np.ones(m), x])
best = np.linalg.lstsq(A, y, rcond=None)[0]      # the exact least-squares answer, to check against

def gradient(c, rows):
    """Gradient of the mean squared residual over the given rows."""
    r = y[rows] - A[rows] @ c
    return -2 * A[rows].T @ r / len(r)

passes = 5
c_full = np.zeros(2); c_sgd = np.zeros(2)
err_full = [np.linalg.norm(c_full - best)]; err_sgd = [np.linalg.norm(c_sgd - best)]
steps_per_pass = m // batch
for k in range(passes):
    c_full = c_full - 0.75 * gradient(c_full, np.arange(m))         # one step uses every point
    alpha = 0.1 / (1 + k)                                           # the step shrinks after each pass
    for _ in range(steps_per_pass):
        c_sgd = c_sgd - alpha * gradient(c_sgd, rng.integers(0, m, batch))
    err_full.append(np.linalg.norm(c_full - best)); err_sgd.append(np.linalg.norm(c_sgd - best))

print(f"least squares:       {best.round(4)}")
print(f"gradient descent:    {c_full.round(4)}   ({passes} steps)")
print(f"stochastic, b = {batch:<4} {c_sgd.round(4)}   ({passes * steps_per_pass} steps)")
plt.figure()
plt.semilogy(err_full, "o-", label="gradient descent, all points")
plt.semilogy(err_sgd, "s-", label=f"stochastic, batches of {batch}")
plt.xlabel("passes through the data"); plt.ylabel("distance from the least-squares answer")
plt.legend(); plt.tight_layout(); plt.show()
```

After five passes, gradient descent has taken five steps and is still $0.11$ from the least-squares answer, since each step halves the error ($(\kappa - 1)/(\kappa + 1) = \tfrac12$ with $\kappa = 3$). With batches of 32, stochastic gradient descent has taken 15,625 steps and is within $0.007$ of it. It is within $0.04$ after the first pass already. Its error does not fall smoothly: each pass ends at a slightly different place, because of the noise in the steps. Move the slider to change the batch size. Larger batches give fewer, steadier steps.

Is $0.007$ good enough? The data are noisy, and the standard errors of the fitted coefficients ([[eq:covariance]]) are about $0.002$ for the intercept and $0.003$ for the slope. Precision much beyond the uncertainty that the data themselves carry is not worth paying for. That is the reason stochastic methods stop early.

For this linear problem, `lstsq` is still the right tool: it finds the exact answer in one pass. Stochastic gradient descent matters when the model is nonlinear in many parameters and the data are too large to use at once. It is the method, in many variants, by which the models of machine learning, including neural networks, are fitted to data. This course stops at the method itself.

## Newton's method and quasi-Newton methods

Gradient descent uses only the slope. Newton's method uses the curvature as well: it jumps to the minimum of the quadratic model [[eq:quadratic-model]]. Setting the gradient of the model with respect to $\mathbf s$ to zero gives $\nabla f + H\mathbf s = \mathbf 0$. This is the same as solving $\nabla f = \mathbf 0$ with the method of [Chapter 2](02-roots.html), with $H$ as the Jacobian:

$$ H(\mathbf x_k)\,\mathbf s = -\nabla f(\mathbf x_k), \qquad \mathbf x_{k+1} = \mathbf x_k + \mathbf s. $$ {#eq:newton-opt}

It reaches the minimum of a quadratic in one step, whatever the condition number. Near a minimum where $H$ is positive definite and changes smoothly (is Lipschitz continuous), it converges quadratically. Far away it can head for a saddle point or a maximum, so practical codes add safeguards.

::: {.algorithm #alg:newton-opt title="Newton's method with safeguards"}
Input: $f$, $\nabla f$, the Hessian $H$, a starting point $\mathbf x$, a tolerance $\delta$, and a limit $k_{\max}$
Output: a point where the gradient is almost zero
for $k = 1, \ldots, k_{\max}$ do
  $\mathbf g \gets \nabla f(\mathbf x)$
  if $\|\mathbf g\| < \delta$ then return $\mathbf x$
  $\tau \gets 0$
  while the Cholesky factorization of $H(\mathbf x) + \tau I$ fails do increase $\tau$
  solve $(H(\mathbf x) + \tau I)\,\mathbf s = -\mathbf g$ // now $\mathbf s$ points downhill
  $\alpha \gets 1$
  while $f(\mathbf x + \alpha\mathbf s) > f(\mathbf x) + 10^{-4}\,\alpha\,\mathbf g^{\mathsf T}\mathbf s$ do $\alpha \gets \alpha/2$
  $\mathbf x \gets \mathbf x + \alpha\mathbf s$
fail: no convergence after $k_{\max}$ steps
:::

**By hand.** Minimize $f(x) = x - \ln x$, with its minimum at $x = 1$. Here $f' = 1 - 1/x$ and $f'' = 1/x^2$, so the step gives $x_{\text{new}} = x - x^2(1 - 1/x) = 2x - x^2$. From $x = 0.5$ the values are $0.75$, $0.9375$, $0.99609$, $0.999985$. The errors are exact squares: $1 - x_{\text{new}} = (1 - x)^2$.

In one variable, Newton's method for a minimum is Newton's method of Chapter 2 applied to $f'$, so its theorem carries over.

::: {.theorem #thm:opt-newton-1d title="Newton's method for a minimum in one variable"}
Let $f$ have three continuous derivatives near $x^*$, with $f'(x^*) = 0$ and $f''(x^*) > 0$. Then $x^*$ is a strict local minimum, and there is a $\delta > 0$ such that for every $x_0$ with $|x_0 - x^*| \le \delta$ the iterates $x_{k+1} = x_k - f'(x_k)/f''(x_k)$ converge to $x^*$ and, provided $x_k \ne x^*$ for every $k$,
$$ \frac{x_{k+1} - x^*}{(x_k - x^*)^2} \to \frac{f'''(x^*)}{2f''(x^*)}. $$
:::

<details class="proof"><summary>Proof</summary>

The minimum is strict by part 2 of [[thm:opt-conditions]]. The iteration is Newton's method for the root $x^*$ of $g = f'$. Here $g$ has two continuous derivatives near $x^*$ and $g'(x^*) = f''(x^*) \ne 0$, so [[thm:newton]] applies to $g$. Its limit $g''(x^*)/(2g'(x^*))$ is $f'''(x^*)/(2f''(x^*))$.

</details>

For $x - \ln x$, $f'''(1)/(2f''(1)) = -2/2 = -1$, and indeed $x_{\text{new}} - 1 = -(x - 1)^2$. The theorem is local, like [[thm:newton]], and it says nothing about $x_0$ far from $x^*$, where $f''$ may be negative and the step goes uphill. In several variables, Newton's method [[eq:newton-opt]] converges quadratically from every start close enough to $\mathbf x^*$ if $\nabla f(\mathbf x^*) = \mathbf 0$, $H(\mathbf x^*)$ is positive definite, and $H$ is Lipschitz continuous near $\mathbf x^*$ (Nocedal and Wright, *Numerical Optimization*, 2nd ed., Section 3.3).

Each step needs the Hessian and a linear solve, which costs $O(n^3)$ for $n$ variables. Gradient descent costs $O(n)$ per step beyond the gradient itself.

**Quasi-Newton** methods avoid the Hessian. They build an estimate of it from the gradients they have already computed, as the secant method does in one variable. If $\mathbf s$ is the last step and $\mathbf y$ is the change in the gradient, then $H\mathbf s \approx \mathbf y$. **BFGS** keeps a matrix $B \approx H^{-1}$ and updates it so that

$$ B_{\text{new}}\,\mathbf y = \mathbf s. $$ {#eq:secant-condition}

::: {.algorithm #alg:bfgs title="BFGS"}
Input: $f$, $\nabla f$, a starting point $\mathbf x$, a tolerance $\delta$, and a limit $k_{\max}$
Output: a point where the gradient is almost zero
$B \gets I$, $\mathbf g \gets \nabla f(\mathbf x)$
for $k = 1, \ldots, k_{\max}$ do
  if $\|\mathbf g\| < \delta$ then return $\mathbf x$
  $\mathbf p \gets -B\mathbf g$ // $O(n^2)$, no linear solve
  choose $\alpha$ by a line search along $\mathbf p$
  $\mathbf s \gets \alpha\mathbf p$, $\mathbf x \gets \mathbf x + \mathbf s$
  $\mathbf y \gets \nabla f(\mathbf x) - \mathbf g$, $\mathbf g \gets \mathbf g + \mathbf y$
  if $\mathbf y^{\mathsf T}\mathbf s > 0$ then // keeps $B$ positive definite
    $\rho \gets 1/(\mathbf y^{\mathsf T}\mathbf s)$
    $B \gets (I - \rho\,\mathbf s\mathbf y^{\mathsf T})\,B\,(I - \rho\,\mathbf y\mathbf s^{\mathsf T}) + \rho\,\mathbf s\mathbf s^{\mathsf T}$
fail: no convergence after $k_{\max}$ steps
:::

To check [[eq:secant-condition]], multiply the update by $\mathbf y$. Since $\rho\,\mathbf s^{\mathsf T}\mathbf y = 1$, the factor $(I - \rho\,\mathbf y\mathbf s^{\mathsf T})\mathbf y$ is zero, and the last term gives $\mathbf s$.

`scipy.optimize.minimize` uses BFGS by default when there are no constraints. Rosenbrock's curved valley is the classic test, with its minimum at $(1, 1)$:

```{.python .live .setup}
rosen = lambda x: (1 - x[0])**2 + 100 * (x[1] - x[0]**2)**2
rosen_grad = lambda x: np.array([-2 * (1 - x[0]) - 400 * x[0] * (x[1] - x[0]**2), 200 * (x[1] - x[0]**2)])
```

```{.python .live}
start = np.array([-1.2, 1.0])

x = start.copy()
for _ in range(10_000):
    x = x - 0.001 * rosen_grad(x)
print(f"gradient descent, 10,000 steps: error {np.linalg.norm(x - 1):.1e}")
for method in ["BFGS", "Nelder-Mead"]:
    sol = minimize(rosen, start, jac=rosen_grad if method == "BFGS" else None, method=method)
    print(f"{method:12s} {sol.nit:4d} steps: error {np.linalg.norm(sol.x - 1):.1e}, success: {sol.success}")
```

Nelder–Mead uses no derivatives. It is convenient for a few variables, and slow and unreliable for many.

![Paths on Rosenbrock's function from the same start. Gradient descent with backtracking has only crept along the valley after 100 steps. Newton's method reaches the minimum in about 20.](fig:descent-paths)

The next box runs Newton's method with a line search. The Hessian of Rosenbrock's function is positive definite at every point on this path, so no shift is needed:

```{.python .live}
rosen_hess = lambda x: np.array([[2 + 1200 * x[0]**2 - 400 * x[1], -400 * x[0]], [-400 * x[0], 200.0]])
x = np.array([-1.2, 1.0])
for k in range(50):
    g = rosen_grad(x)
    if np.linalg.norm(g) < 1e-10:
        break
    H = rosen_hess(x)
    assert np.all(np.linalg.eigvalsh(H) > 0)
    s = np.linalg.solve(H, -g)
    a = 1.0
    while rosen(x + a * s) > rosen(x) + 1e-4 * a * (g @ s):
        a /= 2
    x = x + a * s
    print(f"step {k + 1:2d}: length factor {a:<6} error {np.linalg.norm(x - 1):.1e}")
```

Some of the early steps are shortened by the line search. The last few take the full step, and the number of correct digits roughly doubles each time.

::: {.callout .tip title="Check your gradient"}
A wrong formula for the gradient is the most common bug in optimization. Compare it with a centered difference ([Chapter 4](04-calculus.html)) at a random point before you use it.
:::

::: {.callout .quiz title="Check yourself"}
1. The Hessian of a quadratic has eigenvalues 1 and 100. Gradient descent with the best fixed step reduces the error by what factor per step, and about how many steps does each correct digit cost?
2. Newton's method minimizes a quadratic in one step, whatever its condition number. Why is it not always the method of choice?
3. In BFGS, why is the update skipped when $\mathbf y^{\mathsf T}\mathbf s \le 0$?
4. Stochastic gradient descent with batches of 100 is run on $m = 10^6$ data points. How many steps make one pass through the data, and why is the step size reduced as the passes go on?

<details><summary>Answers</summary>

1. $\kappa = 100$, so the factor is $99/101 \approx 0.980$, and one digit costs $\ln 10/\ln(101/99) \approx 115$ steps.
2. Each step needs the Hessian and a linear solve, $O(n^3)$ work for $n$ variables. Far from a minimum the Hessian may not be positive definite, and then the step can head for a saddle point or a maximum; [[thm:opt-newton-1d]] is only local.
3. The update keeps $B$ positive definite only when $\mathbf y^{\mathsf T}\mathbf s > 0$. A positive definite $B$ makes $\mathbf p = -B\mathbf g$ a downhill direction, since $\mathbf g^{\mathsf T}\mathbf p = -\mathbf g^{\mathsf T}B\mathbf g < 0$.
4. One pass is $10^6/100 = 10^4$ steps. Each batch gradient is a noisy estimate of the true gradient, so with a fixed step the iterates keep moving around the minimum. Shrinking the step makes the noise die out, as in the Robbins–Monro conditions.

</details>
:::

## Data-driven: fitting a nonlinear model {#nonlinear-fit}

In [Chapter 3](03-fitting.html) the model was linear in its coefficients. Often it is not. A predator eats more when prey are common, but only up to a limit, because handling each prey takes time. Holling's model for the feeding rate at prey density $S$ is $v = V S/(K + S)$, where $V$ is the maximum rate and $K$ is the density that gives half of it. We want $V$ and $K$ from noisy measurements (simulated here, with known values), so we minimize the sum of squared residuals:

$$ \begin{gathered} \Phi(\mathbf p) = \tfrac12\|\mathbf r(\mathbf p)\|^2 = \tfrac12\sum_i r_i(\mathbf p)^2, \\ r_i = \frac{V S_i}{K + S_i} - v_i, \qquad \mathbf p = (V, K). \end{gathered} $$ {#eq:nonlinear-ls}


```{.python .live .setup}
rng = np.random.default_rng(7)
S = np.array([0.5, 1, 2, 4, 8, 16, 32, 64.0])     # prey per square meter
holling = lambda p, S: p[0] * S / (p[1] + S)
p_true = np.array([10.0, 5.0])                    # V (prey per day) and K (prey per square meter)
v_obs = holling(p_true, S) + rng.normal(0, 0.3, S.size)
```

```{.python .live}
fit = least_squares(lambda p: holling(p, S) - v_obs, x0=[5, 1])
dof = S.size - 2
sigma2 = 2 * fit.cost / dof                            # fit.cost is half the sum of squares
cov = sigma2 * np.linalg.inv(fit.jac.T @ fit.jac)
se = np.sqrt(np.diag(cov))
for name, value, err, true in zip(["V", "K"], fit.x, se, p_true):
    print(f"{name:5s} {value:6.2f} ± {err:.2f}   (truth {true})")

SS = np.linspace(0, 70, 300)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
ax[0].plot(S, v_obs, "o"); ax[0].plot(SS, holling(fit.x, SS)); ax[0].set_xlabel("prey density S"); ax[0].set_ylabel("feeding rate v")
VV, KK = np.meshgrid(np.linspace(8, 12, 120), np.linspace(2, 9, 120))
sse = sum((VV * s / (KK + s) - v)**2 for s, v in zip(S, v_obs))
ax[1].contourf(VV, KK, np.log10(sse), 20); ax[1].plot(*fit.x, "r*", ms=12)
ax[1].set_xlabel("V"); ax[1].set_ylabel("K"); ax[1].set_title("log10 of the sum of squares")
plt.tight_layout(); plt.show()
```

The valley in the right-hand plot is tilted and stretched: raising both parameters together barely changes the fit. The parameters are **correlated**, and the data constrain a combination of them better than either one alone. If you keep only the measurements with $S \le 2$, the valley becomes very long, and the data barely determine the parameters separately. The optimizer still returns a precise-looking answer. Look at the uncertainty, not only at the best values.

### Inside the solver: Gauss–Newton and Levenberg–Marquardt {#lm}

`least_squares` uses the structure of the problem. Let $J$ be the Jacobian of the residuals, $J_{ij} = \partial r_i/\partial p_j$. Differentiating [[eq:nonlinear-ls]] twice gives

$$ \nabla \Phi = J^{\mathsf T}\mathbf r, \qquad \nabla^2 \Phi = J^{\mathsf T}J + \sum_i r_i\,\nabla^2 r_i. $$ {#eq:ls-hessian}

When the residuals are small, the last sum is small. Dropping it turns Newton's method into the **Gauss–Newton** method, which needs no second derivatives:

$$ J^{\mathsf T}J\,\mathbf s = -J^{\mathsf T}\mathbf r. $$ {#eq:gauss-newton}

These are the normal equations [[eq:normal]] for the linearized problem, so each step is an ordinary linear fit. Far from the solution the step can be much too long. The **Levenberg–Marquardt** method adds $\lambda I$ to $J^{\mathsf T}J$, which is the regularization of [Chapter 5](05-linear.html#inverse) again. A small $\lambda$ gives Gauss–Newton. A large $\lambda$ gives a short step downhill, $\mathbf s \approx -\nabla \Phi/\lambda$.

::: {.algorithm #alg:lm title="Levenberg–Marquardt"}
Input: residuals $\mathbf r(\mathbf p)$, their Jacobian $J(\mathbf p)$, a starting guess $\mathbf p$, a tolerance $\delta$, and a limit $k_{\max}$
Output: parameters that minimize $\|\mathbf r(\mathbf p)\|^2$, at least locally
$\lambda \gets 10^{-2}$
for $k = 1, \ldots, k_{\max}$ do
  solve $(J^{\mathsf T}J + \lambda I)\,\mathbf s = -J^{\mathsf T}\mathbf r$
  if $\|\mathbf s\| < \delta\,(1 + \|\mathbf p\|)$ then return $\mathbf p$
  if $\|\mathbf r(\mathbf p + \mathbf s)\| < \|\mathbf r(\mathbf p)\|$ then
    $\mathbf p \gets \mathbf p + \mathbf s$, $\lambda \gets \lambda/10$ // success: trust the model more
  else $\lambda \gets 10\,\lambda$ // failure: take a shorter step
fail: no convergence after $k_{\max}$ steps
:::

For Holling's model, the two columns of $J$ are $\partial r_i/\partial V = S_i/(K + S_i)$ and $\partial r_i/\partial K = -VS_i/(K + S_i)^2$.

![Levenberg–Marquardt on the Holling fit. Left: the model after each of the first steps. Right: the path on the contours of the sum of squares.](fig:lm)

```{.python .live}
def holling_jac(p, S):
    return np.column_stack([S / (p[1] + S), -p[0] * S / (p[1] + S)**2])

p, damping = np.array([5.0, 1.0]), 1e-2
r = holling(p, S) - v_obs
for k in range(100):
    J = holling_jac(p, S)
    s = np.linalg.solve(J.T @ J + damping * np.eye(2), -J.T @ r)
    if np.linalg.norm(s) < 1e-10 * (1 + np.linalg.norm(p)):
        break
    r_new = holling(p + s, S) - v_obs
    if r_new @ r_new < r @ r:
        p, r, damping = p + s, r_new, damping / 10
        print(f"step {k + 1:2d}: V = {p[0]:8.5f}, K = {p[1]:8.5f}, sum of squares {r @ r:.6f}")
    else:
        damping *= 10
print("least_squares:", least_squares(lambda p: holling(p, S) - v_obs, x0=[5, 1], xtol=1e-12).x)
```

**Uncertainty.** Near the best fit the model is almost linear in the parameters, so the formula of Chapter 3, [[eq:covariance]], applies with $J$ in place of $A$:

$$ \operatorname{Cov}(\hat{\mathbf p}) \approx \hat\sigma^2(J^{\mathsf T}J)^{-1}, \qquad \hat\sigma^2 = \frac{\|\mathbf r\|^2}{m - n}. $$ {#eq:nonlinear-cov}

Here $m$ is the number of measurements and $n$ the number of parameters. It is an approximation, so it deserves a test. A 95% interval is the estimate $\pm$ about 2 standard errors ([Appendix A.5](Q-probability.html#mean)). With few measurements, $\hat\sigma$ is itself uncertain, so statisticians widen the interval with a slightly larger multiplier. This is the $t$ value for $m - n$ degrees of freedom, read from a table: for example, 2.447 for 6 degrees of freedom and 2.571 for 5.

### Test the method before trusting it {#recovery}

Simulate data with known parameters, fit them, and see whether you get the parameters back. Doing this many times also tests the error bars:

```{.python .live}
hits, trials = 0, 500
for _ in range(trials):
    v = holling(p_true, S) + rng.normal(0, 0.3, S.size)
    q = least_squares(lambda p: holling(p, S) - v, x0=[5, 1])
    s2 = 2 * q.cost / (S.size - 2)
    err = np.sqrt(s2 * np.linalg.inv(q.jac.T @ q.jac)[1, 1])
    hits += abs(q.x[1] - p_true[1]) < 2.447 * err          # 95% t-interval, 6 degrees of freedom
print(f"the 95% interval for K contained the truth in {100 * hits / trials:.0f}% of {trials} experiments")
```

## Local minima {#local}

An optimizer walks downhill from where it starts, so it finds *a* minimum. Fitting the frequency of a wave shows the problem clearly:

```{.python .live}
guess = 1.0   #@ slider 0.5 6 0.1
tt = np.linspace(0, 10, 60)
yy = np.sin(3 * tt) + np.random.default_rng(1).normal(0, 0.2, 60)
cost = lambda w: np.sum((np.sin(w * tt) - yy)**2)
sol = least_squares(lambda w: np.sin(w[0] * tt) - yy, [guess])

ww = np.linspace(0.2, 6.2, 800)
plt.figure()
plt.plot(ww, [cost(w) for w in ww])
plt.plot(guess, cost(guess), "ks", label="start"); plt.plot(sol.x[0], cost(sol.x[0]), "r*", ms=13, label="finish")
plt.xlabel("frequency"); plt.ylabel("sum of squares"); plt.legend(); plt.tight_layout(); plt.show()
print(f"found {sol.x[0]:.3f}; the truth is 3")
```

Whichever minimum it finds, the solver reports success. Protect yourself by plotting the function if you can, starting from many points, and using what you know to choose the starting guess.

**When local is global.** Some problems cannot have this difficulty. A set $D$ is **convex** if it contains the segment between any two of its points. A function $f$ is **convex** on $D$ if
$$ f\big(\theta\mathbf x + (1 - \theta)\mathbf y\big) \le \theta f(\mathbf x) + (1 - \theta)f(\mathbf y) \quad\text{for all } \mathbf x, \mathbf y \in D \text{ and } 0 \le \theta \le 1, $$
so the graph lies below every chord. It is **strictly convex** if the inequality is strict whenever $\mathbf x \ne \mathbf y$ and $0 < \theta < 1$. If $f$ has continuous second derivatives on an open convex set, it is convex there exactly when its Hessian is positive semidefinite at every point (Boyd and Vandenberghe, *Convex Optimization*, Section 3.1.4). The linear least-squares objective of Chapter 3 is convex. The sum of squares in the box above is not.

::: {.theorem #thm:opt-convex title="For a convex function, every local minimum is global"}
Let $f$ be convex on a convex set $D$. Then every local minimum of $f$ on $D$ is a global minimum on $D$, and the set of points where the minimum is reached is convex. If $f$ is strictly convex, there is at most one such point.
:::

<details class="proof"><summary>Proof</summary>

Let $\mathbf x^*$ be a local minimum, and suppose some $\mathbf y \in D$ has $f(\mathbf y) < f(\mathbf x^*)$. For $0 < \theta \le 1$ the point $\mathbf z_\theta = \mathbf x^* + \theta(\mathbf y - \mathbf x^*)$ is in $D$, and convexity gives $f(\mathbf z_\theta) \le (1 - \theta)f(\mathbf x^*) + \theta f(\mathbf y) < f(\mathbf x^*)$. As $\theta \to 0$, $\mathbf z_\theta \to \mathbf x^*$, so there are points arbitrarily close to $\mathbf x^*$ with smaller values. That contradicts local minimality.

If $\mathbf x$ and $\mathbf y$ both reach the minimum value $m$, then every point of the segment between them has $f \le \theta m + (1 - \theta)m = m$, so it reaches $m$ too. If $f$ is strictly convex and $\mathbf x \ne \mathbf y$, the midpoint would have $f < m$, which is impossible.

</details>

The converse is false: $(x^2 - 1)^2$ is not convex, yet both of its local minima, at $\pm1$, are global. Convexity is a guarantee you can check in advance, not a description of every easy problem.

![Where 60 starting points end up. Each gray line joins a start to its finish. Only the starts close to 3 find the best fit.](fig:multistart)

::: {.algorithm #alg:multistart title="Multistart"}
Input: $f$, a box of plausible starting points, a local method, the number of starts $N$, and a tolerance $\delta$ for calling two minima the same
Output: the best local minimum found
$f_{\text{best}} \gets \infty$, $c \gets 0$
for $i = 1, \ldots, N$ do
  draw $\mathbf x_0$ at random from the box
  $\mathbf x \gets$ the result of the local method from $\mathbf x_0$
  if the method converged then
    if $f(\mathbf x) < f_{\text{best}} - \delta$ then $\mathbf x_{\text{best}} \gets \mathbf x$, $f_{\text{best}} \gets f(\mathbf x)$, $c \gets 1$ // a new best
    else if $|f(\mathbf x) - f_{\text{best}}| \le \delta$ then $c \gets c + 1$ // the same minimum again
return $\mathbf x_{\text{best}}$, and $c$, the number of starts that reached it
:::

If a share $q$ of the box leads to the global minimum, then $N$ starts all miss it with probability $(1 - q)^N$. With $q = 0.1$, 44 starts find it with probability 99%. We rarely know $q$, so report how many starts agreed. For a global search, `scipy.optimize.differential_evolution` searches a whole region, at a much higher cost.

## Constraints {#constraints}

Many problems limit the choices: amounts are not negative, budgets are finite. With a constraint $g(\mathbf x) = 0$, we may move only along the curve $g = 0$. If $\nabla f$ had a part along that curve, we could move and improve $f$. So at the solution $\nabla f$ is perpendicular to the curve, as $\nabla g$ is:

$$ \nabla f = \lambda\,\nabla g, \qquad g(\mathbf x) = 0. $$ {#eq:lagrange-multiplier}

(This needs $\nabla g \neq \mathbf 0$ there.) The number $\lambda$ is the **Lagrange multiplier**.

![The fence problem. At the best point the constraint line touches a contour of the area without crossing it, so the two gradients are parallel.](fig:lagrange-multiplier)


A farmer has 100 m of fence for a rectangular field along a straight river, with no fence on the river side. What is the largest area?

```{.python .live}
sol = minimize(lambda x: -x[0] * x[1], x0=[10, 10], bounds=[(0, None), (0, None)],
               constraints={"type": "eq", "fun": lambda x: 2 * x[0] + x[1] - 100})
print("sides:", sol.x, " area:", -sol.fun, " fence used:", 2 * sol.x[0] + sol.x[1])
```

**By hand.** Let $f = xy$ and $g = 2x + y - 100$. The equation $\nabla f = \lambda\nabla g$ says $y = 2\lambda$ and $x = \lambda$, so $y = 2x$. The constraint gives $4x = 100$, so $x = 25$, $y = 50$, the area is 1250 m², and $\lambda = 25$.

The multiplier has a meaning: it is the rate at which the best value grows when the constraint is relaxed. With $F$ meters of fence the best area is $F^2/8$, and its derivative at $F = 100$ is $25$. One more meter of fence is worth about 25 m².

An inequality such as $x \ge 0$ is either **active**, when the solution sits on the boundary and the inequality acts like an equality, or inactive, when it can be ignored. `minimize` sorts this out for you. If the objective and all constraints are linear, the problem is a **linear program**. Use `scipy.optimize.linprog`, which finds the global optimum.


::: {.callout .quiz title="Check yourself"}
1. A fit reports `success: True`. Name two checks that would show whether it found the best fit.
2. Is $f(x, y) = x^2 + xy + y^2$ convex? Is its critical point a global minimum?
3. In the fence problem, what is the meaning of $\lambda = 25$, and what are its units?

<details><summary>Answers</summary>

1. Start from many points and see how many reach the same lowest value; fit simulated data with known parameters and see whether they come back. Plotting the sum of squares also helps when there are one or two parameters.
2. Yes. The Hessian is $\begin{pmatrix} 2 & 1\\ 1 & 2\end{pmatrix}$ at every point, with eigenvalues 1 and 3, so it is positive definite everywhere and $f$ is convex. The only critical point, $(0, 0)$, is a strict local minimum by [[thm:opt-conditions]] and a global one by [[thm:opt-convex]].
3. It is the rate at which the largest area grows as the fence gets longer: about 25 m² more area per extra meter of fence, so its units are m²/m, that is, meters.

</details>
:::

::: {.callout .next title="Where this leads"}
With inequality constraints, the Lagrange condition becomes the Karush–Kuhn–Tucker (KKT) conditions, which add a sign condition on each multiplier, and require it to be zero unless its constraint is active. Nocedal and Wright, *Numerical Optimization* (2nd ed., Springer, 2006), proves the convergence of line-search, trust-region, quasi-Newton and constrained methods. Boyd and Vandenberghe, *Convex Optimization* (Cambridge University Press, 2004), develops the convex problems, including linear programs, where every local minimum is global. The conjugate gradient method of Chapter 5 itself minimizes $\tfrac12\mathbf x^{\mathsf T}A\mathbf x - \mathbf b^{\mathsf T}\mathbf x$. Its energy-norm error after $k$ steps is at most $2\big((\sqrt\kappa - 1)/(\sqrt\kappa + 1)\big)^k$ times the initial one, much better than the $\big((\kappa - 1)/(\kappa + 1)\big)^k$ of [[thm:opt-steepest]]. In Chapter 8, the least-squares methods of this chapter fit a differential equation to data.
:::

## Summary

| Problem | Good first choice |
|:---|:---|
| One variable, bracketed | `minimize_scalar` |
| Smooth, several variables | BFGS, with a checked gradient |
| Sum of squares | `least_squares` |
| Average over too many data points to use at once | stochastic gradient descent, checked on a problem with a known answer |
| Several local minima | many starting points, or a global search |
| Linear objective and constraints | `linprog` |

**References and further reading** (optional; full details in [Appendix C.5](L-references.html)): [Stanescu and Lee](L-references.html#stanescu), Ch. 8; [Mitsotakis](L-references.html#mitsotakis), 11.1–11.3; [Kutz](L-references.html#kutz), 5.1–5.3. Linear programming ([Stanescu and Lee](L-references.html#stanescu), 8.5) is optional.

## Practice problems {#practice}

These problems are similar in scope to exam questions: about 10–15 minutes each, by hand with a calculator, without a computer. When a problem shows code and its output, read them; you do not need to run anything. A solution is hidden under each one.

**Problem 1 (Engineering: an open water tank).** An open-top cylindrical tank must hold $V = \pi$ m³ of water. The metal for the bottom and the side costs the same per square meter.

(a) Show that the area of metal is $A(r) = \pi r^2 + 2V/r$.

(b) Find the radius and height that minimize $A$.

(c) Show that $A$ is convex on $(0, \infty)$.

(d) Explain why your answer to (b) is the global minimum.

(e) Do one pass of golden-section search ([[alg:golden]]) on $[0.5, 2]$, with $w \approx 0.618$. Find $c$ and $d$.

(f) Use $A(c) \approx 9.47$ and $A(d) \approx 10.80$ to decide which bracket is kept.

(g) Give the one new point to be evaluated in the next pass.

(h) Starting from $[0.5, 2]$, how many passes are needed to shrink the bracket to a width of $10^{-3}$ m?

<details><summary>Solution</summary>

(a) The height is $h = V/(\pi r^2)$. The bottom has area $\pi r^2$ and the side $2\pi rh = 2V/r$.

(b) $A'(r) = 2\pi r - 2V/r^2 = 0$ gives $r^3 = V/\pi = 1$, so $r = 1$ m and $h = V/\pi = 1$ m. The best open tank is as tall as its radius, and $A = 3\pi \approx 9.42$ m².

(c) $A''(r) = 2\pi + 4V/r^3 > 0$ for every $r > 0$, so $A$ is convex on the convex set $(0, \infty)$.

(d) Since $A$ is convex by (c), $r = 1$ is a strict local minimum by [[thm:opt-conditions]], and a global one by [[thm:opt-convex]].

(e) $b - a = 1.5$, so $c = 2 - 0.618(1.5) = 1.073$ and $d = 0.5 + 0.618(1.5) = 1.427$.

(f) Since $A(c) < A(d)$, keep $[a, d] = [0.5, 1.427]$.

(g) The old $c = 1.073$ becomes the new $d$, and the new point is $c = 1.427 - 0.618(0.927) = 0.854$.

(h) By [[thm:opt-golden]] the width after $k$ passes is $1.5\,w^k$. We need $k \ge \ln(1500)/\ln(1/w) = 7.31/0.481 \approx 15.2$, so 16 passes (18 evaluations of $A$).

</details>

**Problem 2 (Physics: equilibrium of two springs).** Two identical springs of stiffness $k = 10$ N/m hang in series from a ceiling, and a force $F = 2$ N pulls down on the lower end. Let $x_1$ and $x_2$ be the downward displacements of the joint and of the lower end. Ignoring the springs' weight, the potential energy is
$$ U(x_1, x_2) = \tfrac12 k x_1^2 + \tfrac12 k (x_2 - x_1)^2 - F x_2. $$

(a) Find the equilibrium from $\nabla U = \mathbf 0$.

(b) Explain the answer to (a) physically.

(c) Find the Hessian $H$.

(d) Show that $H$ is positive definite.

(e) Explain why the equilibrium is the global minimum of $U$.

(f) Do one step of steepest descent with exact line search from $\mathbf x_0 = (0, 0)$, using $\alpha = \mathbf g^{\mathsf T}\mathbf g/\mathbf g^{\mathsf T}H\mathbf g$.

(g) The eigenvalues of $H$ are $k(3 \pm \sqrt5)/2$. Show that [[thm:opt-steepest]] gives the factor $\sqrt5/3 \approx 0.745$.

(h) Using the factor from (g), find how many steps guarantee that $U - U^*$ has dropped by a factor $10^{10}$.

<details><summary>Solution</summary>

(a) $\partial U/\partial x_1 = kx_1 - k(x_2 - x_1) = 0$ and $\partial U/\partial x_2 = k(x_2 - x_1) - F = 0$. Then $x_2 - x_1 = F/k = 0.2$ m and $x_1 = x_2 - x_1 = 0.2$ m, so $\mathbf x^* = (0.2, 0.4)$ m.

(b) Each spring carries the full force $F$ and stretches by $F/k$.

(c) $H = k\begin{pmatrix} 2 & -1\\ -1 & 1\end{pmatrix} = \begin{pmatrix} 20 & -10\\ -10 & 10\end{pmatrix}$.

(d) The trace of $H$, $30$, and its determinant, $100$, are positive, so both eigenvalues are positive.

(e) $H$ is the same at every point, so $U$ is convex, and the equilibrium is a strict local minimum ([[thm:opt-conditions]]) and the global minimum ([[thm:opt-convex]]).

(f) $\mathbf g = \nabla U(\mathbf 0) = (0, -2)$, $H\mathbf g = (20, -20)$, so $\mathbf g^{\mathsf T}\mathbf g = 4$, $\mathbf g^{\mathsf T}H\mathbf g = 40$ and $\alpha = 0.1$. Then $\mathbf x_1 = \mathbf 0 - 0.1\,\mathbf g = (0, 0.2)$.

(g) $(\kappa - 1)/(\kappa + 1) = (\lambda_{\max} - \lambda_{\min})/(\lambda_{\max} + \lambda_{\min}) = k\sqrt5/(3k) = \sqrt5/3$.

(h) Since $U - U^* = \tfrac12\|\mathbf e\|_H^2$, a factor $10^{10}$ in $U - U^*$ is a factor $10^5$ in the energy norm. The number of steps must be at least $\ln(10^5)/\ln(3/\sqrt5) \approx 11.51/0.294 \approx 39.2$, so 40 steps. This is a guarantee; a particular start can do better.

</details>

**Problem 3 (Chemistry: a first-order rate constant).** A reactant with a known starting concentration of 1 mol/L decays as $c(t) = e^{-kt}$ mol/L. Two hypothetical measurements are $c(1\text{ min}) = 0.61$ and $c(2\text{ min}) = 0.36$ mol/L.

(a) Write the residuals $r_i(k)$ and the Jacobian entries $J_i = dr_i/dk$.

(b) Show that for one parameter the Gauss–Newton step [[eq:gauss-newton]] is $s = -\sum_i J_ir_i/\sum_i J_i^2$.

(c) Take one Gauss–Newton step from $k_0 = 0.4$ per minute. Use $e^{-0.4} \approx 0.6703$ and $e^{-0.8} \approx 0.4493$.

(d) With six measurements, this code

```python
t = np.array([0.5, 1, 2, 3, 4, 6])                      # minutes
c = np.array([0.79, 0.60, 0.37, 0.22, 0.14, 0.05])      # mol/L (hypothetical)
fit = least_squares(lambda p: np.exp(-p[0] * t) - c, x0=[0.4])
J = fit.jac
s2 = 2 * fit.cost / (t.size - 1)
se = np.sqrt(s2 / (J[:, 0] @ J[:, 0]))
print(f"k = {fit.x[0]:.4f} per minute, standard error {se:.4f}")
print("residuals:", np.round(fit.fun, 3))
```

prints

```
k = 0.4987 per minute, standard error 0.0046
residuals: [-0.011  0.007 -0.001  0.004 -0.004  0.   ]
```

Why does the code divide by `t.size - 1`?

(e) The Student $t$ value for 5 degrees of freedom is 2.571. Use it to give a 95% interval for $k$.

(f) Using the fitted $k$, estimate the half-life.

(g) Do the residuals suggest that the first-order model is wrong?

<details><summary>Solution</summary>

(a) $r_i = e^{-kt_i} - c_i$ and $J_i = -t_ie^{-kt_i}$.

(b) With one parameter, $J^{\mathsf T}J = \sum J_i^2$ and $J^{\mathsf T}\mathbf r = \sum J_ir_i$ are numbers, so $J^{\mathsf T}J\,s = -J^{\mathsf T}\mathbf r$ gives the formula.

(c) $\mathbf r = (0.6703 - 0.61,\ 0.4493 - 0.36) = (0.0603,\ 0.0893)$ and $J = (-0.6703,\ -0.8987)$. Then $\sum J_ir_i = -0.0404 - 0.0803 = -0.1207$ and $\sum J_i^2 = 0.4493 + 0.8076 = 1.2569$, so $s = 0.0960$ and $k_1 = 0.496$ per minute. (The least-squares value for these two points is $0.504$; a second step reaches it to three digits.)

(d) $\hat\sigma^2 = \|\mathbf r\|^2/(m - n)$ by [[eq:nonlinear-cov]], with $m = 6$ measurements and $n = 1$ parameter.

(e) The interval is $0.4987 \pm 2.571(0.0046) = 0.4987 \pm 0.0118$, about $[0.487, 0.511]$ per minute.

(f) The half-life is $\ln 2/k \approx 1.39$ min.

(g) The residuals are small (at most 0.011) and change sign with no pattern, so they give no evidence against the model.

</details>

**Problem 4 (Biology: the period of a daily rhythm).** An animal's activity is recorded every 2 hours for 3 days (the data here are simulated). The model $\cos(2\pi t/P)$ is fitted for the period $P$, starting from six different guesses:

```python
rng = np.random.default_rng(3)
t = np.arange(0, 72, 2.0)                                # hours
y = np.cos(2 * np.pi * t / 24) + rng.normal(0, 0.3, t.size)
for P0 in [12, 18, 22, 26, 30, 40]:
    fit = least_squares(lambda p: np.cos(2 * np.pi * t / p[0]) - y, x0=[P0])
    print(f"start {P0:2d} h: period {fit.x[0]:6.2f} h, "
          f"sum of squares {2 * fit.cost:6.2f}, success {fit.success}")
```

```
start 12 h: period  11.14 h, sum of squares  39.06, success True
start 18 h: period  16.96 h, sum of squares  30.66, success True
start 22 h: period  23.86 h, sum of squares   3.63, success True
start 26 h: period  23.86 h, sum of squares   3.63, success True
start 30 h: period  23.86 h, sum of squares   3.63, success True
start 40 h: period  40.12 h, sum of squares  37.04, success True
```

(a) Which period would you report?

(b) What does `success True` mean for the other three periods?

(c) Explain why the sum of squares, as a function of $P$, has many local minima over three days of data.

(d) Suppose a third of the starting values in $[10, 40]$ lead to the best fit. How many random starts are needed to find it with probability at least 99%?

<details><summary>Solution</summary>

(a) $P = 23.86$ h, which has by far the smallest sum of squares and was reached from three starts.

(b) `success True` only means that the solver stopped at a point where it could not go further downhill: a local minimum. It does not mean the global one.

(c) Near $t = 70$ h, changing $P$ from 24 to 20 h changes the number of cycles from about 2.9 to 3.5, a shift of about half a cycle. So as $P$ varies, the model moves in and out of phase with the late data, and the sum of squares rises and falls repeatedly.

(d) All $N$ starts miss with probability $(2/3)^N \le 0.01$, so $N \ge \ln 0.01/\ln(2/3) \approx 11.4$: 12 starts. A better first guess is also available: the biology says a daily rhythm is near 24 h.

</details>

**Problem 5 (Astronomy: the color of a star).** By Planck's law, the light a star emits per unit wavelength is proportional to $x^5/(e^x - 1)$, where $x = hc/(\lambda k_BT)$ for wavelength $\lambda$ and temperature $T$. The brightest wavelength minimizes $f(x) = -5\ln x + \ln(e^x - 1)$.

(a) Show that $f'(x) = 0$ exactly when $x = 5(1 - e^{-x})$.

(b) Take one step of Newton's method for a minimum, $x_1 = x_0 - f'(x_0)/f''(x_0)$, from $x_0 = 5$. Use $e^{-5} \approx 0.006738$.

(c) The minimizer is $x^* = 4.96511$. Which theorem predicts how fast the iteration converges?

(d) Using that theorem, roughly how large will the error be after the next step?

(e) With $hc/k_B = 1.4388\times10^{-2}$ m·K, find the brightest wavelength for the Sun, whose effective temperature is 5772 K.

<details><summary>Solution</summary>

(a) $\dfrac{d}{dx}\ln(e^x - 1) = \dfrac{e^x}{e^x - 1} = \dfrac{1}{1 - e^{-x}}$, so $f'(x) = -\dfrac5x + \dfrac{1}{1 - e^{-x}}$, which is zero when $x = 5(1 - e^{-x})$.

(b) $f'(5) = -1 + 1/0.993262 = 0.006784$. Differentiating again, $f''(x) = 5/x^2 - e^{-x}/(1 - e^{-x})^2$, so $f''(5) = 0.2 - 0.006830 = 0.19317$. Then $x_1 = 5 - 0.006784/0.19317 = 5 - 0.0351 = 4.9649$.

(c) $f$ is smooth near $x^*$ and $f''(x^*) > 0$, so [[thm:opt-newton-1d]] applies: the error is roughly squared at each step.

(d) The error of $x_1$ is about $2.3\times10^{-4}$, so the next is of order $10^{-8}$ (in fact $1.0\times10^{-8}$).

(e) $\lambda_{\max}T = hc/(k_Bx^*) = 1.4388\times10^{-2}/4.9651 = 2.898\times10^{-3}$ m·K, which is Wien's displacement law. For the Sun, $\lambda_{\max} = 2.898\times10^{-3}/5772$ m $\approx 502$ nm, in the green part of the spectrum.

</details>

**Problem 6 (Chemistry: the length of a bond).** The Morse potential $V(r) = D\big(1 - e^{-a(r - r_e)}\big)^2$ models the energy of a diatomic molecule. This code is meant to run [[alg:descent]] in one variable, with parameters roughly those of the hydrogen molecule H₂:

```python
D, a, re = 4.7, 1.9, 0.74       # eV, 1/angstrom, angstrom (roughly H2)
V = lambda r: D * (1 - np.exp(-a * (r - re)))**2
dV = lambda r: 2 * D * a * np.exp(-a * (r - re)) * (1 - np.exp(-a * (r - re)))

r, alpha = 0.4, 1.0
for k in range(1, 201):
    g = dV(r)
    if abs(g) < 1e-8:
        break
    while V(r - alpha * g) > V(r) - 0.5 * alpha * g**2:
        alpha = alpha / 2
    r = r - alpha * g
print(f"steps {k}, r = {r:.6f}, |V'(r)| = {abs(dV(r)):.1e}, alpha = {alpha}")
```

It prints `steps 142, r = 0.740000, |V'(r)| = 8.9e-09, alpha = 0.00390625`. A correct version stops at `steps 29`.

(a) Find the line that differs from [[alg:descent]], and write the correction.

(b) The start $r = 0.4$ Å is on the steep repulsive wall of the potential. Explain why this start makes the bug costly.

(c) Show that $V''(r_e) = 2Da^2 \approx 33.9$ eV/Å².

(d) Near $r_e$, $V \approx \tfrac12V''(r_e)(r - r_e)^2$. Show that for this quadratic the test in the `while` loop passes exactly when $\alpha \le 1/V''(r_e) \approx 0.0295$.

(e) Using (d), which $\alpha$ does the corrected code use near the minimum?

(f) By what factor does each step with that $\alpha$ shrink the error?

<details><summary>Solution</summary>

(a) $\alpha$ is never reset to 1, so it can only shrink. Put `alpha = 1.0` inside the `for` loop, anywhere before the `while` loop, as in [[alg:descent]].

(b) On the steep wall $|V'|$ is large, so the first steps need a very small $\alpha$ to pass the test. Without the reset, that small $\alpha$ (here $1/256$) is kept for the rest of the run, also in the gentle region near the minimum where a step 4 times longer would be accepted.

(c) With $E = e^{-a(r - r_e)}$, $V' = 2DaE(1 - E)$ and $V'' = 2Da^2E(2E - 1)$, which is $2Da^2 = 2(4.7)(1.9)^2 \approx 33.9$ at $r_e$, where $E = 1$.

(d) For $V = \tfrac12L\varepsilon^2$ with $\varepsilon = r - r_e$ and $L = V''(r_e)$, $g = L\varepsilon$ and the test is $\tfrac12L(1 - \alpha L)^2\varepsilon^2 \le \tfrac12L\varepsilon^2 - \tfrac12\alpha L^2\varepsilon^2$, that is, $(1 - \alpha L)^2 \le 1 - \alpha L$, which holds exactly when $0 \le \alpha L \le 1$.

(e) Halving from 1, the first value below $0.0295$ is $1/64 \approx 0.0156$.

(f) Each step multiplies the error by $1 - L/64 \approx 0.47$. With $1/256$ the factor is $1 - L/256 \approx 0.87$, which explains the many extra steps.

</details>

**Problem 7 (Engineering: the strongest beam from a log).** The bending strength of a rectangular beam of width $w$ and height $h$ is proportional to $wh^2$. The beam is cut from a round log of diameter $d$, so $w^2 + h^2 = d^2$.

(a) Check the hypothesis that $\nabla g \ne \mathbf 0$, where $g = w^2 + h^2 - d^2$.

(b) Use a Lagrange multiplier ([[eq:lagrange-multiplier]]) to find the best $w$ and $h$, and the multiplier $\lambda$.

(c) Evaluate the answer to (b) for $d = 30$ cm.

(d) The constraint level is $d^2$. Use $\lambda$ to estimate how much $wh^2$ grows if the log is 31 cm instead of 30 cm.

<details><summary>Solution</summary>

(a) $\nabla g = (2w,\ 2h)$, which is never zero on the circle.

(b) Let $f = wh^2$. Then $\nabla f = (h^2,\ 2wh)$ and, from (a), $\nabla g = (2w,\ 2h)$. From $2wh = 2\lambda h$ with $h > 0$, $\lambda = w$. Then $h^2 = 2\lambda w = 2w^2$, and the constraint gives $3w^2 = d^2$. So $w = d/\sqrt3$, $h = \sqrt2\,w = d\sqrt{2/3}$, and $\lambda = d/\sqrt3$.

(c) $w = 17.3$ cm, $h = 24.5$ cm, with $h/w = \sqrt2$.

(d) The best value grows at the rate $\lambda$ per unit of $d^2$. From 30 to 31 cm, $d^2$ grows by 61 cm², so $wh^2$ grows by about $17.32 \times 61 \approx 1057$ cm³. (The exact best value is $2d^3/(3\sqrt3)$, which grows by 1074 cm³.)

</details>

**Problem 8 (Electrical engineering: a resistance from a data logger).** A data logger records the current $I$ through a resistor and the voltage $V$ across it (hypothetical data). Ohm's law says $V = cI$, where $c$ is the resistance in kΩ.

| current $I$ (mA) | 1 | 2 | 3 | 4 |
|:--|:--|:--|:--|:--|
| voltage $V$ (V) | 2.1 | 3.9 | 6.2 | 7.8 |

The average loss [[eq:average-loss]] is $F(c) = \tfrac14\sum_{i=1}^4\ell_i(c)$ with $\ell_i(c) = (V_i - cI_i)^2$.

(a) Find the exact least-squares value of $c$ by setting $F'(c) = 0$.

(b) Find the derivative $\ell_i'(c)$.

(c) Do two steps of stochastic gradient descent [[eq:sgd]] with batches of one point, from $c_0 = 0$ with $\alpha = 0.05$, using point 3 for the first step and point 1 for the second.

(d) Do one step of gradient descent with the full average $F'(c)$, from $c_0 = 0$ with $\alpha = 0.05$.

(e) Explain why, with a fixed $\alpha$ and batches of one point, the stochastic iterates never settle exactly at the answer of (a).

<details><summary>Solution</summary>

(a) $F'(c) = -\tfrac12\sum_i I_i(V_i - cI_i) = 0$ gives $c = \sum_i I_iV_i/\sum_i I_i^2 = (2.1 + 7.8 + 18.6 + 31.2)/30 = 59.7/30 = 1.99$ kΩ.

(b) $\ell_i'(c) = -2I_i(V_i - cI_i)$.

(c) Step 1, point 3: $\ell_3'(0) = -2 \cdot 3 \cdot 6.2 = -37.2$, so $c_1 = 0 + 0.05 \cdot 37.2 = 1.86$. Step 2, point 1: $\ell_1'(1.86) = -2 \cdot 1 \cdot (2.1 - 1.86) = -0.48$, so $c_2 = 1.86 + 0.05 \cdot 0.48 = 1.884$.

(d) $F'(0) = -\tfrac12 \cdot 59.7 = -29.85$, so $c_1 = 0.05 \cdot 29.85 \approx 1.49$. This one step used all four points; the two stochastic steps in (c) used two points and came closer to $1.99$.

(e) Each point has its own best value $V_i/I_i$: $2.1$, $1.95$, $2.07$ and $1.95$. At $c = 1.99$ the full gradient is zero, but the gradient of a single point is not, so a step with a fixed $\alpha$ moves $c$ away again. The iterates keep moving near $1.99$; only a step size that shrinks to zero lets them settle.

</details>

## Assignment 7 {#assignment}

The assignment for this chapter is on its own page: **[Assignment 7](assignment-7.html)**. It covers Chapters 7 and 8 in one notebook.

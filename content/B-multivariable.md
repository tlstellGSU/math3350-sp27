---
title: "Calculus of Several Variables"
---

::: {.callout .objectives title="After this appendix you can"}
- Compute gradients, Jacobians and Hessians, and use them to build linear and quadratic models.
- Explain why the negative gradient is the direction of steepest descent.
- Classify a critical point with the Hessian, and say when the test is inconclusive.
- State the Lagrange multiplier condition with its hypothesis, and apply it.
- Evaluate a double integral as an iterated integral, and change variables with a Jacobian determinant.
:::

Optimization ([Chapter 7](07-optimization.html)), Newton's method for systems ([Chapter 2](02-roots.html#systems)), stability of equilibria ([Chapter 9](09-dynamics.html)) and Monte Carlo integration ([Chapter 4](04-calculus.html#monte-carlo)) all use the calculus of several variables. This appendix collects it. Vectors are columns, written in bold, and $\mathbf x^{\mathsf T}\mathbf y$ is the dot product. A free textbook for more is OpenStax *Calculus, Volume 3*.

```{.python .live .setup}
import numpy as np
import matplotlib.pyplot as plt
```

## Vectors and lengths {#vectors}

The **length**, or 2-norm, of $\mathbf x$ in $\mathbb R^n$ is $\|\mathbf x\| = \sqrt{\mathbf x^{\mathsf T}\mathbf x}$. The dot product measures the angle $\theta$ between two vectors:

$$ \mathbf x^{\mathsf T}\mathbf y = \|\mathbf x\|\,\|\mathbf y\|\cos\theta, \qquad\text{so}\qquad |\mathbf x^{\mathsf T}\mathbf y| \le \|\mathbf x\|\,\|\mathbf y\|. $$ {#eq:cauchy-schwarz}

The inequality is the **Cauchy–Schwarz inequality**. Equality holds exactly when one vector is a multiple of the other. Two vectors are **orthogonal** when $\mathbf x^{\mathsf T}\mathbf y = 0$. [Appendix A.3](C-linear-algebra.html#norms) has other norms.

## Partial derivatives and the gradient {#gradient}

For $f(x, y)$, the **partial derivative** $\partial f/\partial x$ is the derivative in $x$ with $y$ held fixed. The **gradient** collects all the partial derivatives of $f: \mathbb R^n \to \mathbb R$ into a vector:

$$ \nabla f(\mathbf x) = \begin{pmatrix} \partial f/\partial x_1 \\ \vdots \\ \partial f/\partial x_n \end{pmatrix}. $$ {#eq:gradient}

**Example.** Let $f(x, y) = x^2y + \sin y$. To find $\partial f/\partial x$, treat $y$ as a constant: the term $x^2y$ is $y$ times $x^2$, and $\sin y$ is a constant, so $\partial f/\partial x = 2xy$. To find $\partial f/\partial y$, treat $x$ as a constant: $x^2y$ is the constant $x^2$ times $y$, so $\partial f/\partial y = x^2 + \cos y$. Then
$$ \nabla f(x, y) = \begin{pmatrix} 2xy \\ x^2 + \cos y \end{pmatrix}, \qquad \nabla f(1, \pi/2) = \begin{pmatrix} 2\cdot 1\cdot \pi/2 \\ 1 + \cos(\pi/2) \end{pmatrix} = \begin{pmatrix} \pi \\ 1 \end{pmatrix}. $$

**Two gradients of matrix expressions.** Least squares ([Chapter 3](03-fitting.html)) needs the gradients of a linear and a quadratic function of a vector $\mathbf c$. Let $\mathbf b$ be a fixed vector and $M$ a fixed symmetric matrix ($M^{\mathsf T} = M$). Then
$$ \nabla_{\mathbf c}\big(\mathbf b^{\mathsf T}\mathbf c\big) = \mathbf b, \qquad \nabla_{\mathbf c}\big(\mathbf c^{\mathsf T}M\mathbf c\big) = 2M\mathbf c. $$ {#eq:matrix-gradients}
The subscript $\mathbf c$ says which variable the derivatives are taken in. These are the vector versions of $(bc)' = b$ and $(mc^2)' = 2mc$. To see why, write out the case of two variables, $\mathbf c = (c_1, c_2)$, $\mathbf b = (b_1, b_2)$ and $M = \begin{pmatrix} m_{11} & m_{12}\\ m_{12} & m_{22}\end{pmatrix}$:

- $\mathbf b^{\mathsf T}\mathbf c = b_1c_1 + b_2c_2$. Its partial derivatives in $c_1$ and $c_2$ are $b_1$ and $b_2$, so the gradient is $\mathbf b$.
- $\mathbf c^{\mathsf T}M\mathbf c = m_{11}c_1^2 + 2m_{12}c_1c_2 + m_{22}c_2^2$. Its partial derivatives in $c_1$ and $c_2$ are $2m_{11}c_1 + 2m_{12}c_2$ and $2m_{12}c_1 + 2m_{22}c_2$. These are the two components of $2M\mathbf c = 2\begin{pmatrix} m_{11}c_1 + m_{12}c_2\\ m_{12}c_1 + m_{22}c_2\end{pmatrix}$.

The same bookkeeping works in any number of variables. For example, $S(\mathbf c) = \mathbf y^{\mathsf T}\mathbf y - 2(A^{\mathsf T}\mathbf y)^{\mathsf T}\mathbf c + \mathbf c^{\mathsf T}(A^{\mathsf T}A)\mathbf c$ has gradient $-2A^{\mathsf T}\mathbf y + 2A^{\mathsf T}A\,\mathbf c$, using $\mathbf b = A^{\mathsf T}\mathbf y$ and $M = A^{\mathsf T}A$, which is symmetric. Setting it to zero gives the normal equations of Chapter 3.

If the partial derivatives are continuous near $\mathbf x$, then $f$ is **differentiable** there, which means $f(\mathbf x + \mathbf s) = f(\mathbf x) + \nabla f(\mathbf x)^{\mathsf T}\mathbf s + o(\|\mathbf s\|)$. Here $o(\|\mathbf s\|)$ stands for an error whose ratio to $\|\mathbf s\|$ tends to $0$. So the tangent plane approximates $f$ better than linearly as $\mathbf s \to \mathbf 0$. The rate of change in the direction of a unit vector $\mathbf u$ is the **directional derivative**

$$ D_{\mathbf u} f(\mathbf x) = \nabla f(\mathbf x)^{\mathsf T}\mathbf u. $$ {#eq:directional}

::: {.callout .note title="The gradient is the direction of steepest ascent"}
Let $f$ be differentiable at $\mathbf x$ with $\nabla f(\mathbf x) \ne \mathbf 0$. Among all unit vectors $\mathbf u$, $D_{\mathbf u} f(\mathbf x)$ is largest for $\mathbf u = \nabla f/\|\nabla f\|$ and smallest for $\mathbf u = -\nabla f/\|\nabla f\|$. The gradient is orthogonal to the level set of $f$ through $\mathbf x$.
:::

<details class="proof"><summary>Proof</summary>

By Cauchy–Schwarz, $-\|\nabla f\| \le \nabla f^{\mathsf T}\mathbf u \le \|\nabla f\|$ for $\|\mathbf u\| = 1$, with equality on the right only for $\mathbf u = \nabla f/\|\nabla f\|$ and on the left only for its negative. Along a curve $\mathbf x(t)$ that stays in a level set, $f(\mathbf x(t))$ is constant, so by the chain rule $\nabla f^{\mathsf T}\mathbf x'(t) = 0$: the gradient is orthogonal to every tangent of the level set.

</details>

Gradient descent [[eq:gradient-descent]] steps along $-\nabla f$. "Steepest" is a local promise only. On a long narrow valley the steepest direction points across the valley, not along it, which is why gradient descent zigzags ([Chapter 7](07-optimization.html)).

![Contours of $f(x, y) = x^2 + 4y^2$ with the negative gradient at several points (arrows, scaled down). Each arrow is perpendicular to the contour through its point. The arrows point straight at the minimum only on the two axes.](fig:gradient-field)

## The Jacobian and the chain rule {#jacobian}

For a vector function $\mathbf F: \mathbb R^n \to \mathbb R^m$, the **Jacobian** is the $m \times n$ matrix of partial derivatives, one row per component:

$$ \begin{gathered} J(\mathbf x) = \begin{pmatrix} \partial F_1/\partial x_1 & \cdots & \partial F_1/\partial x_n \\ \vdots & & \vdots \\ \partial F_m/\partial x_1 & \cdots & \partial F_m/\partial x_n \end{pmatrix}, \\[4pt] \mathbf F(\mathbf x + \mathbf s) \approx \mathbf F(\mathbf x) + J(\mathbf x)\,\mathbf s. \end{gathered} $$ {#eq:jacobian}

Row $i$ is the gradient of $F_i$, transposed.

**Example.** Let $\mathbf F(x, y) = \begin{pmatrix} x^2 + y^2 - 4\\ e^x + y - 1\end{pmatrix}$. Row 1 holds the partial derivatives of $F_1 = x^2 + y^2 - 4$ in $x$ and in $y$: $2x$ and $2y$. Row 2 holds those of $F_2 = e^x + y - 1$: $e^x$ and $1$. So
$$ J(x, y) = \begin{pmatrix} 2x & 2y\\ e^x & 1\end{pmatrix}, \qquad J(0, 1) = \begin{pmatrix} 0 & 2\\ 1 & 1\end{pmatrix}. $$
At $(0, 1)$, $\mathbf F = (-3, 1)$, so for a small step $\mathbf s$ the linear model is $\mathbf F\big((0, 1) + \mathbf s\big) \approx \begin{pmatrix} -3\\ 1\end{pmatrix} + \begin{pmatrix} 0 & 2\\ 1 & 1\end{pmatrix}\mathbf s$. The code below checks this Jacobian at another point.

Newton's method for systems [[eq:newton-system]] solves this linear model for the $\mathbf s$ that makes it zero. The Jacobian of a dynamical system at an equilibrium decides its stability, unless one of its eigenvalues has zero real part ([Appendix A.4](D-odes.html#stability)).

**The chain rule.** If $\mathbf G: \mathbb R^n \to \mathbb R^m$ and $\mathbf F: \mathbb R^m \to \mathbb R^p$ are differentiable, then the Jacobian of $\mathbf F(\mathbf G(\mathbf x))$ is the product $J_{\mathbf F}(\mathbf G(\mathbf x))\,J_{\mathbf G}(\mathbf x)$. Two special cases are used constantly. Along a curve, $\frac{d}{dt} f(\mathbf x(t)) = \nabla f^{\mathsf T}\mathbf x'(t)$. And for least squares, the gradient of $S(\mathbf p) = \tfrac12\|\mathbf r(\mathbf p)\|^2$ in [[eq:nonlinear-ls]] is $J^{\mathsf T}\mathbf r$, where $J$ is the Jacobian of the residuals.

**Example.** Let $f(x, y) = x^2y$ and follow the curve $x(t) = \cos t$, $y(t) = \sin t$. The chain rule along a curve says
$$ \begin{aligned} \frac{d}{dt}f\big(x(t), y(t)\big) &= \frac{\partial f}{\partial x}\,x'(t) + \frac{\partial f}{\partial y}\,y'(t) \\ &= (2xy)(-\sin t) + (x^2)(\cos t) \\ &= -2\cos t\,\sin^2 t + \cos^3 t. \end{aligned} $$
Check by substituting first: $f = \cos^2 t\,\sin t$, and the product rule gives $2\cos t\,(-\sin t)\sin t + \cos^2 t\cos t$, the same answer.

**Checking derivatives.** Hand-coded gradients and Jacobians are a common source of bugs. Compare them with finite differences ([Chapter 4](04-calculus.html#derivatives)) before using them:

```{.python .live}
def F(v):
    x, y = v
    return np.array([x**2 + y**2 - 4, np.exp(x) + y - 1])

def J(v):                       # hand-coded Jacobian, one row per component
    x, y = v
    return np.array([[2*x, 2*y], [np.exp(x), 1.0]])

def J_fd(F, v, h=1e-6):         # centered differences, one column per variable
    cols = [(F(v + h*e) - F(v - h*e)) / (2*h) for e in np.eye(len(v))]
    return np.column_stack(cols)

v = np.array([1.0, -1.7])
print(J(v))
print("largest difference:", np.abs(J(v) - J_fd(F, v)).max())
```

A difference near $10^{-9}$ or below means the two agree. A difference in one entry of order $1$ points to the mistake.

## The Hessian and Taylor's theorem {#taylor}

The **Hessian** of $f: \mathbb R^n \to \mathbb R$ is the matrix of second partial derivatives, $H_{ij} = \partial^2 f/\partial x_i\,\partial x_j$. It is the Jacobian of the gradient.

::: {.callout .note title="Symmetry of second derivatives (Clairaut–Schwarz)"}
If the second partial derivatives of $f$ are continuous near $\mathbf x$, then $\dfrac{\partial^2 f}{\partial x_i\,\partial x_j} = \dfrac{\partial^2 f}{\partial x_j\,\partial x_i}$ there. So the Hessian is a symmetric matrix.
:::

Symmetry is what lets us use the spectral theorem ([Appendix A.3](C-linear-algebra.html#spectral)) on $H$: its eigenvalues are real, and its eigenvectors are orthogonal.

::: {.callout .note title="Taylor's theorem in several variables"}
If $f$ has continuous second partial derivatives on a region containing the segment from $\mathbf x$ to $\mathbf x + \mathbf s$, then
$$ f(\mathbf x + \mathbf s) = f(\mathbf x) + \nabla f(\mathbf x)^{\mathsf T}\mathbf s + \tfrac12\,\mathbf s^{\mathsf T} H(\mathbf x + t\mathbf s)\,\mathbf s \quad\text{for some } t \in (0, 1). $$
:::

<details class="proof"><summary>Proof</summary>

Apply the one-variable theorem ([Appendix A.1](A-calculus.html#taylor)) with $n = 1$ to $\phi(t) = f(\mathbf x + t\mathbf s)$ on $[0, 1]$. By the chain rule, $\phi'(t) = \nabla f(\mathbf x + t\mathbf s)^{\mathsf T}\mathbf s$ and $\phi''(t) = \mathbf s^{\mathsf T}H(\mathbf x + t\mathbf s)\,\mathbf s$.

</details>

Replacing $H(\mathbf x + t\mathbf s)$ by $H(\mathbf x)$ gives the **quadratic model** [[eq:quadratic-model]] of Chapter 7. Its error is $O(\|\mathbf s\|^3)$ if the third derivatives are bounded. Newton's method for optimization minimizes this model at every step.

## Critical points {#critical}

A **critical point** is a point where $\nabla f = \mathbf 0$. The Hessian there classifies it, through the signs of its eigenvalues ([Appendix A.3](C-linear-algebra.html#definite)). Let $f$ have continuous second derivatives near $\mathbf x^*$.

::: {.callout .note title="Second-derivative test"}
1. **Necessary condition.** If $\mathbf x^*$ is a local minimum, then $\nabla f(\mathbf x^*) = \mathbf 0$ and $H(\mathbf x^*)$ is positive *semi*definite (all eigenvalues $\ge 0$).
2. **Sufficient condition.** If $\nabla f(\mathbf x^*) = \mathbf 0$ and $H(\mathbf x^*)$ is positive definite (all eigenvalues $> 0$), then $\mathbf x^*$ is a strict local minimum.
3. **Saddle.** If $\nabla f(\mathbf x^*) = \mathbf 0$ and $H(\mathbf x^*)$ has a positive and a negative eigenvalue, then $\mathbf x^*$ is neither a minimum nor a maximum.
4. **Inconclusive.** If $H(\mathbf x^*)$ is semidefinite but singular (some eigenvalue $0$, the others of one sign), the test says nothing.
:::

<details class="proof"><summary>Proof sketch of 2</summary>

If $H(\mathbf x^*)$ is positive definite, then by continuity so is $H$ near $\mathbf x^*$. In Taylor's theorem the gradient term vanishes, so $f(\mathbf x^* + \mathbf s) - f(\mathbf x^*) = \tfrac12\mathbf s^{\mathsf T}H(\mathbf x^* + t\mathbf s)\mathbf s > 0$ for small $\mathbf s \ne \mathbf 0$.

</details>

Case 4 is real, not a technicality. $x^2 + y^4$ and $x^2 - y^4$ both have the Hessian $\begin{pmatrix} 2 & 0\\ 0 & 0\end{pmatrix}$ at the origin, but the first has a minimum there and the second a saddle. Numerically, a nearly singular Hessian means a flat valley: an optimizer stops early, and the fitted parameters along the flat direction are poorly determined ([Chapter 7](07-optimization.html)).

In two variables there is a shortcut. With $D = f_{xx}f_{yy} - f_{xy}^2 = \det H$: if $D > 0$ and $f_{xx} > 0$, a minimum; if $D > 0$ and $f_{xx} < 0$, a maximum; if $D < 0$, a saddle; if $D = 0$, inconclusive. (The determinant is the product of the two eigenvalues, so $D < 0$ means their signs differ.)

**Example.** $f(x, y) = x^3 - 3x + y^2$ has $\nabla f = (3x^2 - 3,\ 2y)$, which is zero at $(1, 0)$ and $(-1, 0)$. The Hessian is $\begin{pmatrix} 6x & 0\\ 0 & 2\end{pmatrix}$. At $(1, 0)$ it is $\operatorname{diag}(6, 2)$, positive definite: a strict local minimum with $f = -2$. At $(-1, 0)$ it is $\operatorname{diag}(-6, 2)$: a saddle. There is no global minimum, since $f \to -\infty$ as $x \to -\infty$. A local test cannot see that.

```{.python .live}
def grad(v):
    x, y = v
    return np.array([3*x**2 - 3, 2*y])

def hess(v):
    x, y = v
    return np.array([[6*x, 0.0], [0.0, 2.0]])

for p in [np.array([1.0, 0.0]), np.array([-1.0, 0.0])]:
    eig = np.linalg.eigvalsh(hess(p))
    kind = "minimum" if eig.min() > 0 else "maximum" if eig.max() < 0 else "saddle" if eig.min() * eig.max() < 0 else "inconclusive"
    print(p, "gradient", grad(p), "Hessian eigenvalues", eig, "->", kind)
```

## Constraints and Lagrange multipliers {#lagrange}

::: {.callout .note title="Lagrange multiplier theorem"}
Let $f$ and $g$ have continuous first partial derivatives. If $\mathbf x^*$ is a local minimum or maximum of $f$ on the set $g(\mathbf x) = 0$, **and $\nabla g(\mathbf x^*) \ne \mathbf 0$**, then there is a number $\lambda$ with
$$ \nabla f(\mathbf x^*) = \lambda\,\nabla g(\mathbf x^*). $$
:::

This is [[eq:lagrange-multiplier]] in Chapter 7. The reason: $\nabla g$ is orthogonal to the constraint set, and at a constrained extremum $\nabla f$ must be orthogonal to it too. Otherwise moving along the set would change $f$ to first order.

The hypothesis $\nabla g(\mathbf x^*) \ne \mathbf 0$ is necessary. Minimize $f(x, y) = x$ on the curve $g(x, y) = y^2 - x^3 = 0$. On the curve, $x = y^{2/3} \ge 0$, so the minimum is at the origin. There $\nabla f = (1, 0)$, but $\nabla g = (-3x^2, 2y) = (0, 0)$, and no $\lambda$ works. The curve has a cusp at the origin, and the method of Lagrange misses it. When you solve the Lagrange equations, also check the points where $\nabla g = \mathbf 0$.

**Example.** Find the rectangle of largest area with perimeter $P$. Maximize $f = xy$ subject to $g = 2x + 2y - P = 0$. Then $\nabla f = (y, x) = \lambda(2, 2)$ gives $x = y = P/4$: a square, with $\lambda = P/8$. The multiplier has a meaning: it is the rate at which the best area grows with the constraint level, $d(P^2/16)/dP = P/8$.

## Multiple integrals {#integrals}

::: {.callout .note title="Fubini's theorem, for rectangles"}
If $f$ is continuous on the rectangle $R = [a, b] \times [c, d]$, then
$$ \iint_R f\,dA = \int_a^b\!\left(\int_c^d f(x, y)\,dy\right) dx = \int_c^d\!\left(\int_a^b f(x, y)\,dx\right) dy. $$
:::

So a double integral can be computed one variable at a time, in either order. Continuity, or at least absolute integrability, is needed. Without it, the two orders can give different answers.

**Change of variables.** If $\mathbf x = \mathbf T(\mathbf u)$ maps a region $D$ one-to-one onto $\Omega$, with a continuous Jacobian, then

$$ \int_\Omega f(\mathbf x)\,d\mathbf x = \int_D f(\mathbf T(\mathbf u))\,\big|\det J_{\mathbf T}(\mathbf u)\big|\,d\mathbf u. $$ {#eq:change-of-variables}

For polar coordinates, $x = r\cos\theta$, $y = r\sin\theta$, the Jacobian of $\mathbf T(r, \theta) = (r\cos\theta, r\sin\theta)$ and its determinant are
$$ \begin{aligned} J_{\mathbf T} &= \begin{pmatrix} \partial x/\partial r & \partial x/\partial\theta\\ \partial y/\partial r & \partial y/\partial\theta\end{pmatrix} = \begin{pmatrix} \cos\theta & -r\sin\theta\\ \sin\theta & r\cos\theta\end{pmatrix}, \\[4pt] \det J_{\mathbf T} &= (\cos\theta)(r\cos\theta) - (-r\sin\theta)(\sin\theta) \\ &= r(\cos^2\theta + \sin^2\theta) = r, \end{aligned} $$
using $\det\begin{pmatrix} a & b\\ c & d\end{pmatrix} = ad - bc$. So $dA = r\,dr\,d\theta$.

**Example.** Over the unit disk, $\iint e^{-(x^2+y^2)}\,dA = \int_0^{2\pi}\!\int_0^1 e^{-r^2}\,r\,dr\,d\theta = \pi\,(1 - e^{-1}) \approx 1.98587$. Monte Carlo [[eq:monte-carlo]] estimates the same number by averaging over random points in the square $[-1, 1]^2$ and counting only those inside the disk:

```{.python .live}
log10N = 4   #@ slider 2 6 1
from scipy.integrate import dblquad
exact = np.pi * (1 - np.exp(-1))

rng = np.random.default_rng(1)
N = 10**log10N
x, y = rng.uniform(-1, 1, (2, N))
vals = np.where(x**2 + y**2 <= 1, np.exp(-(x**2 + y**2)), 0.0)
mc, se = 4 * vals.mean(), 4 * vals.std(ddof=1) / np.sqrt(N)          # area of the square is 4

iterated, _ = dblquad(lambda y, x: np.exp(-(x**2 + y**2)), -1, 1,
                      lambda x: -np.sqrt(1 - x**2), lambda x: np.sqrt(1 - x**2))
print(f"exact             {exact:.6f}")
print(f"iterated (Fubini) {iterated:.6f}")
print(f"Monte Carlo, N = {N:>7}: {mc:.6f} ± {se:.6f}   (error {abs(mc - exact):.1e})")
```

## Practice {#practice}

**1.** For $f(x, y) = x^2 y + e^{xy}$, find $\nabla f$ and $H$ at $(1, 0)$. Is $(1, 0)$ a critical point?

<details><summary>Answer</summary>

$\nabla f = (2xy + ye^{xy},\ x^2 + xe^{xy})$, which is $(0, 2)$ at $(1, 0)$, so it is not a critical point. $H = \begin{pmatrix} 2y + y^2e^{xy} & 2x + e^{xy} + xye^{xy}\\ 2x + e^{xy} + xye^{xy} & x^2e^{xy}\end{pmatrix}$, which is $\begin{pmatrix} 0 & 3\\ 3 & 1\end{pmatrix}$ at $(1, 0)$. Check both with finite differences.
</details>

**2.** Classify the critical points of $f(x, y) = x^4 + y^4 - 4xy$.

<details><summary>Answer</summary>

$\nabla f = (4x^3 - 4y,\ 4y^3 - 4x) = \mathbf 0$ gives $y = x^3$ and $x^9 = x$, so $x \in \{0, 1, -1\}$: the points $(0, 0)$, $(1, 1)$, $(-1, -1)$. $H = \begin{pmatrix} 12x^2 & -4\\ -4 & 12y^2\end{pmatrix}$. At the origin, $D = -16 < 0$: a saddle. At $(1, 1)$ and $(-1, -1)$, $D = 144 - 16 > 0$ with $f_{xx} = 12 > 0$: minima, with $f = -2$.
</details>

**3.** The steepest-descent direction depends on how the variables are scaled. Show this for $f(x, y) = x^2 + 4y^2$ at $(2, 1)$: compare $-\nabla f$ with the direction to the minimum. Then substitute $y = z/2$ and repeat.

<details><summary>Answer</summary>

$-\nabla f(2, 1) = (-4, -8)$, but the minimum is in the direction $(-2, -1)$. The angle between them is about $37°$. With $y = z/2$, $f = x^2 + z^2$, and at the same point $(x, z) = (2, 2)$ the negative gradient $(-4, -4)$ points exactly at the minimum. Rescaling the variables is a simple form of preconditioning.
</details>

**4.** Let $I = \int_{-\infty}^{\infty} e^{-x^2}\,dx$. Write one copy of $I$ in $x$ and one in $y$. Multiplying them and using Fubini gives the starting point
$$ I^2 = \iint_{\mathbb R^2} e^{-(x^2 + y^2)}\,dA. $$
Take this as given. Evaluate the double integral in polar coordinates, and conclude that $I = \sqrt\pi$.

<details><summary>Answer</summary>

Let $I$ be the integral. In polar coordinates $x^2 + y^2 = r^2$ and $dA = r\,dr\,d\theta$, and the whole plane is $0 \le r < \infty$, $0 \le \theta \le 2\pi$. So $I^2 = \int_0^{2\pi}\!\int_0^\infty e^{-r^2}r\,dr\,d\theta$. The inner integral, with $w = r^2$, is $\int_0^\infty \tfrac12e^{-w}\,dw = \tfrac12$. So $I^2 = 2\pi\cdot\tfrac12 = \pi$, and $I = \sqrt\pi$ because $I > 0$.
</details>

**5. (Engineering.)** A closed cylindrical tank must hold a volume $V$. Its material cost is proportional to its surface area $A(r, h) = 2\pi r^2 + 2\pi rh$.

(a) Minimize $A$ subject to $g(r, h) = \pi r^2h - V = 0$ with a Lagrange multiplier. Show that the best tank has $h = 2r$.

(b) Check the hypothesis of the theorem at the solution.

(c) For $V = 1$ m³, find $r$, $h$, the area and $\lambda$ (use $(2\pi)^{-1/3} \approx 0.542$).

(d) Show that $\lambda = dA^*/dV$, where $A^*(V)$ is the smallest area.

<details><summary>Answer</summary>

(a) $\nabla A = (4\pi r + 2\pi h,\ 2\pi r)$ and $\nabla g = (2\pi rh,\ \pi r^2)$. The second components give $2\pi r = \lambda\pi r^2$, so $\lambda = 2/r$. The first then gives $4\pi r + 2\pi h = (2/r)(2\pi rh) = 4\pi h$, so $h = 2r$: the height equals the diameter. The multiplier condition is only necessary, so check that this is the minimum: on the constraint, $h = V/(\pi r^2)$ and $A = 2\pi r^2 + 2V/r$, which tends to $\infty$ as $r \to 0^+$ and as $r \to \infty$. So $A$ has a global minimum at some $r > 0$, and that minimum must be at the only critical point.

(b) $\nabla g = (2\pi rh, \pi r^2) \ne \mathbf 0$ for every $r > 0$, so the theorem applies.

(c) $V = \pi r^2(2r) = 2\pi r^3$, so $r = (V/2\pi)^{1/3} \approx 0.542$ m, $h \approx 1.084$ m, and $A^* = 2\pi r^2 + 4\pi r^2 = 6\pi r^2 \approx 5.536$ m². Also $\lambda = 2/r \approx 3.69$ m⁻¹.

(d) With $r^2 = (V/2\pi)^{2/3}$, $A^*(V) = 6\pi(V/2\pi)^{2/3}$, and $dA^*/dV = \tfrac23\cdot 6\pi\,(V/2\pi)^{-1/3}/(2\pi) = 2/r = \lambda$: one more cubic meter costs about $3.69$ m² of material.
</details>

**6. (Geology.)** A hypothetical hill has elevation $h(x, y) = 400 - 0.0002x^2 - 0.0008y^2$ meters, where $x$ points east and $y$ points north, both in meters.

(a) Find $\nabla h$ at the point $P = (100, 50)$.

(b) Rain runs off along the direction of steepest descent. Find that unit direction. (Use $\sqrt{0.008} \approx 0.0894$.)

(c) Find the slope along the direction from (b), in m per m.

(d) A trail leaves $P$ heading northeast. Does it climb or descend, and how steeply?

(e) Find a unit vector tangent to the contour line through $P$.

(f) Check that the vector from (e) is orthogonal to $\nabla h$.

<details><summary>Answer</summary>

(a) $\nabla h = (-0.0004x,\ -0.0016y) = (-0.04,\ -0.08)$ at $P$.

(b) The steepest descent is along $-\nabla h/\lVert\nabla h\rVert = (0.04, 0.08)/0.0894 = (1, 2)/\sqrt5 \approx (0.447, 0.894)$, away from the summit at the origin.

(c) The slope is $\lVert\nabla h\rVert = \sqrt{0.0016 + 0.0064} = \sqrt{0.008} \approx 0.0894$ m per m, a gentle slope of about $5°$.

(d) With $\mathbf u = (1, 1)/\sqrt2$, $D_{\mathbf u}h = \nabla h^{\mathsf T}\mathbf u = (-0.04 - 0.08)/\sqrt2 \approx -0.0849$. It descends, at almost the steepest rate, because the northeast direction $(1, 1)/\sqrt2$ is close to the steepest descent direction $(1, 2)/\sqrt5$: the cosine of the angle between them is $3/\sqrt{10} \approx 0.95$.

(e) A vector orthogonal to $(-0.04, -0.08)$ is $(2, -1)/\sqrt5$. The contour is the ellipse $0.0002x^2 + 0.0008y^2 = 4$, on which $h = 396$ m.

(f) $(-0.04)(2) + (-0.08)(-1) = 0$.
</details>

**7. (Biology.)** A culture's bacterial count is measured every hour. The hypothetical values of $y = \log_{10}(\text{count})$ at $t = 0, 1, 2, 3$ h are $2.0, 2.7, 3.6, 4.3$. Fit the line $y \approx c_0 + c_1t$ by minimizing $S(c_0, c_1) = \sum_i (c_0 + c_1t_i - y_i)^2$.

(a) Set $\nabla S = \mathbf 0$ and solve for $c_0$ and $c_1$.

(b) Find the Hessian of $S$.

(c) Using the Hessian from (b), show that the critical point is a strict minimum.

(d) Why is it the global minimum? (Hint: a quadratic function equals its second-order Taylor expansion exactly.)

(e) Estimate the doubling time of the culture.

<details><summary>Answer</summary>

(a) $\partial S/\partial c_0 = 2\sum(c_0 + c_1t_i - y_i)$ and $\partial S/\partial c_1 = 2\sum t_i(c_0 + c_1t_i - y_i)$. With $\sum t_i = 6$, $\sum t_i^2 = 14$, $\sum y_i = 12.6$ and $\sum t_iy_i = 22.8$, setting both to zero gives $4c_0 + 6c_1 = 12.6$ and $6c_0 + 14c_1 = 22.8$. So $c_1 = 0.78$ per hour and $c_0 = 1.98$.

(b) $H = 2\begin{pmatrix} 4 & 6\\ 6 & 14\end{pmatrix} = \begin{pmatrix} 8 & 12\\ 12 & 28\end{pmatrix}$.

(c) $D = 224 - 144 = 80 > 0$ and $S_{c_0c_0} = 8 > 0$: a strict local minimum.

(d) $S$ is a quadratic, so $H$ is the same everywhere, and Taylor's theorem is exact with no remainder: $S(\mathbf c^* + \mathbf s) = S(\mathbf c^*) + \tfrac12\mathbf s^{\mathsf T}H\mathbf s > S(\mathbf c^*)$ for every $\mathbf s \ne \mathbf 0$. So it is the global minimum.

(e) The count grows by the factor $10^{0.78}$ per hour, and doubles when $0.78\,t = \log_{10}2$, that is, after $t \approx 0.301/0.78 \approx 0.386$ h, about $23$ minutes.
</details>

**8. (Astronomy.)** The stars in the disk of a spiral galaxy are often modeled with the surface density $\Sigma(r) = \Sigma_0 e^{-r/R_d}$. This is the mass per unit area at distance $r$ from the center, and $R_d$ is called the scale length.

(a) Use polar coordinates to find the mass $M(R)$ within radius $R$.

(b) Using (a), find the total mass.

(c) What fraction of the mass lies within $2R_d$? (Use $e^{-2} \approx 0.135$.)

(d) For a hypothetical galaxy with $\Sigma_0 = 800$ solar masses per pc² and $R_d = 3$ kpc, find the total mass.

<details><summary>Answer</summary>

(a) $M(R) = \int_0^{2\pi}\!\int_0^R \Sigma_0 e^{-r/R_d}\,r\,dr\,d\theta = 2\pi\Sigma_0\int_0^R re^{-r/R_d}\,dr$. By parts, $\int_0^R re^{-r/R_d}\,dr = R_d^2\big(1 - e^{-x}(1 + x)\big)$ with $x = R/R_d$. So $M(R) = 2\pi\Sigma_0R_d^2\big(1 - e^{-x}(1 + x)\big)$.

(b) The total mass, as $x \to \infty$, is $2\pi\Sigma_0R_d^2$.

(c) $1 - 3e^{-2} \approx 0.594$. (Half the mass lies within about $1.68R_d$.)

(d) $R_d = 3000$ pc, so the total is $2\pi\cdot 800\cdot 3000^2 \approx 4.5\times10^{10}$ solar masses.
</details>

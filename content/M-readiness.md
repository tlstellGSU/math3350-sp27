---
title: "Readiness Check"
---

This is an ungraded self-check for the first week. Nothing is submitted, and it counts toward nothing. Students arrive with different courses behind them, so most will find a topic or two to review. That is expected. Each answer links to the appendix section that covers the topic, and says which chapters use it, so you know what to read and by when.

The check covers what the prerequisites (Calculus I and II, plus multivariable calculus or a first course in linear algebra) should have given you. Most students have taken multivariable calculus or linear algebra, but not both, so expect one of those two sections to be largely new. Some topics are new for most students and are **not** expected as prior knowledge: differential equations, probability and complex numbers. The appendices teach them from the start ([A.4](D-odes.html), [A.5](Q-probability.html) and [A.3, Complex numbers](C-linear-algebra.html#complex)). The differential equations questions below are there to check your reading of Appendix A.4, not what you knew before the course.

## How to use this {#how}

- Set aside about an hour, or two sittings of 30–45 minutes. Use pencil and paper, and no computer or calculator: the exams are taken the same way.
- Answer each question before you open its answer. Then check your work against the worked answer.
- For every question you miss, read the linked appendix section before the chapter that needs it. The table at the end lists those chapters by topic.
- Skip a section if it is new to you, and come back to it with the appendix open.

## Calculus of one variable {#calculus}

**1.** Show that $f(x) = x^3 - 2x - 5$ has a root in $[2, 3]$. Which hypothesis on $f$ does your argument need?

<details><summary>Answer</summary>

$f(2) = 8 - 4 - 5 = -1 < 0$ and $f(3) = 27 - 6 - 5 = 16 > 0$. Since $f$ is a polynomial, it is continuous, so the intermediate value theorem gives a root in $(2, 3)$. The argument needs **continuity** on $[2, 3]$.

If you missed this: read [Appendix A.1, Limits and continuity](A-calculus.html#limits). Used in Chapter 2 (bisection and `brentq`) and Chapter 4.
</details>

**2.** Differentiate $f(x) = x\,e^{-x^2}$, and find where $f'(x) = 0$.

<details><summary>Answer</summary>

By the product and chain rules, $f'(x) = e^{-x^2} + x\cdot(-2x)e^{-x^2} = (1 - 2x^2)\,e^{-x^2}$. Since $e^{-x^2} > 0$, $f'(x) = 0$ exactly when $x = \pm 1/\sqrt2$.

If you missed this: the product and chain rules are Calculus I, reviewed in any calculus text; [Appendix A.1, The derivative](A-calculus.html#derivative) covers how the course uses derivatives. Used in Chapters 1, 2, 3, 4, 7 and 8.
</details>

**3.** State the mean value theorem. For $f(x) = \sqrt x$ on $[1, 4]$, find the point $\xi$ that it promises.

<details><summary>Answer</summary>

If $f$ is continuous on $[a, b]$ and differentiable on $(a, b)$, then $f(b) - f(a) = f'(\xi)(b - a)$ for some $\xi$ in $(a, b)$. Here the chord slope is $(2 - 1)/3 = 1/3$, and $f'(\xi) = 1/(2\sqrt\xi) = 1/3$ gives $\xi = 9/4$, which is in $(1, 4)$.

If you missed this: read [Appendix A.1, The derivative](A-calculus.html#derivative). Used in Chapter 2 (the fixed-point error and the contraction theorem).
</details>

**4.** Use the mean value theorem to show that $\lvert\sin a - \sin b\rvert \le \lvert a - b\rvert$ for all real $a$ and $b$.

<details><summary>Answer</summary>

For $a \ne b$, the theorem gives $\sin a - \sin b = \cos(\xi)\,(a - b)$ for some $\xi$ between them, and $\lvert\cos\xi\rvert \le 1$. (For $a = b$ both sides are $0$.) So $\sin$ is Lipschitz with constant $1$.

If you missed this: read [Appendix A.1, The derivative](A-calculus.html#derivative). Used in Chapters 2 and 8 (Lipschitz constants).
</details>

**5.** Write the Taylor polynomial $p_2$ of $\ln(1 + x)$ about $0$. Use the Lagrange remainder to bound $\lvert\ln(1.1) - p_2(0.1)\rvert$.

<details><summary>Answer</summary>

$f' = (1 + x)^{-1}$, $f'' = -(1 + x)^{-2}$, $f''' = 2(1 + x)^{-3}$, so $p_2(x) = x - x^2/2$ and $p_2(0.1) = 0.095$. The remainder is $f'''(\xi)\,x^3/3!$ with $0 < \xi < 0.1$, and $\lvert f'''(\xi)\rvert \le 2$ there. So the error is at most $2(0.1)^3/6 \approx 3.33\times10^{-4}$. (The true error is $\ln 1.1 - 0.095 \approx 3.10\times10^{-4}$.)

If you missed this: read [Appendix A.1, Taylor's theorem](A-calculus.html#taylor). Used in Chapters 1, 2, 3, 4, 7 and 8.
</details>

**6.** Compute $\displaystyle\int_0^1 x\,e^x\,dx$.

<details><summary>Answer</summary>

By parts, with $u = x$ and $dv = e^x\,dx$: $\int_0^1 xe^x\,dx = \big[xe^x\big]_0^1 - \int_0^1 e^x\,dx = e - (e - 1) = 1$.

If you missed this: read [Appendix A.1, Integrals](A-calculus.html#integrals). Used in Chapters 3, 4 and 8 (integration by parts is how Chapter 3 proves the spline's minimum property).
</details>

**7.** Find $\sum_{k=0}^\infty (2/3)^k$. If you stop after the terms $k = 0, \ldots, n - 1$, what is the error? How large must $n$ be for an error below $0.01$?

<details><summary>Answer</summary>

It is a geometric series with ratio $r = 2/3$, so the sum is $1/(1 - 2/3) = 3$. The omitted terms are $\sum_{k \ge n} (2/3)^k = (2/3)^n\cdot 3$. This is below $0.01$ when $(3/2)^n > 300$. Since $(3/2)^{14} \approx 292$ and $(3/2)^{15} \approx 438$, the answer is $n = 15$ ($3(2/3)^{15} \approx 0.0069$, while $3(2/3)^{14} \approx 0.0103$).

If you missed this: read [Appendix A.1, Sequences and series](A-calculus.html#series). Used in Chapters 1, 2 and 4 (an error that shrinks by a fixed factor per step, and error expansions).
</details>

**8.** Which of these converge? (a) $\sum_{k\ge1} 1/k$ (b) $\sum_{k\ge1} 1/k^2$ (c) $\sum_{k\ge1} k/2^k$.

<details><summary>Answer</summary>

(a) Diverges, by the integral test: $\int_1^\infty dx/x = \infty$. (b) Converges, by the integral test with $p = 2 > 1$. (c) Converges, by the ratio test: $\dfrac{(k+1)/2^{k+1}}{k/2^k} = \dfrac{k+1}{2k} \to \tfrac12 < 1$. (Its sum is $2$.)

If you missed this: read [Appendix A.1, Sequences and series](A-calculus.html#series). Used in Chapter 1 (how many terms a sum needs).
</details>

## Several variables {#multivariable}

**1.** Find $\partial f/\partial x$ and $\partial f/\partial y$ for $f(x, y) = x^2y + \sin(xy)$.

<details><summary>Answer</summary>

$\partial f/\partial x = 2xy + y\cos(xy)$ and $\partial f/\partial y = x^2 + x\cos(xy)$.

If you missed this: read [Appendix A.2, Partial derivatives and the gradient](B-multivariable.html#gradient). Used in Chapters 3, 5 and 7.
</details>

**2.** For $f(x, y) = x^2 + 3y^2$ at $(1, 1)$: in which unit direction does $f$ increase fastest, and at what rate? In which direction does it decrease fastest?

<details><summary>Answer</summary>

$\nabla f = (2x, 6y) = (2, 6)$. The fastest increase is along $\nabla f/\lVert\nabla f\rVert = (2, 6)/\sqrt{40} \approx (0.316, 0.949)$, at the rate $\lVert\nabla f\rVert = \sqrt{40} \approx 6.32$. The fastest decrease is along the opposite direction, $-(2, 6)/\sqrt{40}$, which is the step direction of gradient descent.

If you missed this: read [Appendix A.2, Partial derivatives and the gradient](B-multivariable.html#gradient). Used in Chapter 7.
</details>

**3.** Find the critical points of $f(x, y) = x^3 + xy + y^2$ and classify each with the Hessian.

<details><summary>Answer</summary>

$\nabla f = (3x^2 + y,\ x + 2y) = \mathbf 0$ gives $x = -2y$ and then $12y^2 + y = 0$, so the critical points are $(0, 0)$ and $(1/6, -1/12)$. The Hessian is $H = \begin{pmatrix} 6x & 1\\ 1 & 2\end{pmatrix}$. At $(0, 0)$, $D = \det H = -1 < 0$: a saddle. At $(1/6, -1/12)$, $H = \begin{pmatrix} 1 & 1\\ 1 & 2\end{pmatrix}$, with $D = 1 > 0$ and $f_{xx} = 1 > 0$: a strict local minimum.

If you missed this: read [Appendix A.2, The Hessian and Taylor's theorem](B-multivariable.html#taylor) and [Critical points](B-multivariable.html#critical). Used in Chapters 3 and 7.
</details>

**4.** Let $f(x, y) = x^2 + y^2$, and follow the curve $x = \cos t$, $y = 2\sin t$. Find $\frac{d}{dt}f(x(t), y(t))$ with the chain rule, and check it by substituting first.

<details><summary>Answer</summary>

Chain rule:
$$
\begin{aligned} \frac{d}{dt}f = f_x x' + f_y y' &= 2\cos t\,(-\sin t) + 4\sin t\,(2\cos t) \\ &= 6\sin t\cos t = 3\sin 2t. \end{aligned}
$$
Check: $f = \cos^2 t + 4\sin^2 t = 1 + 3\sin^2 t$, whose derivative is $6\sin t\cos t$.

If you missed this: read [Appendix A.2, The Jacobian and the chain rule](B-multivariable.html#jacobian). Used in Chapter 7 (the gradient of a least-squares objective) and Chapter 8 (why Heun's method is second order).
</details>

**5.** Find the Jacobian of $\mathbf F(x, y) = (x^2 - y,\ xy)$ at $(1, 2)$.

<details><summary>Answer</summary>

$J = \begin{pmatrix} 2x & -1\\ y & x\end{pmatrix}$, which is $\begin{pmatrix} 2 & -1\\ 2 & 1\end{pmatrix}$ at $(1, 2)$. One row per component, one column per variable.

If you missed this: read [Appendix A.2, The Jacobian and the chain rule](B-multivariable.html#jacobian). Used in Chapters 2, 7, 8 and 9.
</details>

**6.** Compute $\displaystyle\int_0^1\!\int_0^2 xy^2\,dy\,dx$.

<details><summary>Answer</summary>

The inner integral is $x\,[y^3/3]_0^2 = 8x/3$, and $\int_0^1 8x/3\,dx = 4/3$.

If you missed this: read [Appendix A.2, Multiple integrals](B-multivariable.html#integrals). Used in Chapter 4 (Monte Carlo integration).
</details>

## Linear algebra {#linear-algebra}

**1.** For $A = \begin{pmatrix} 1 & 2\\ 3 & 4\end{pmatrix}$ and $\mathbf x = (1, -1)$, compute $A\mathbf x$, and write it as a combination of the columns of $A$.

<details><summary>Answer</summary>

$A\mathbf x = (1 - 2,\ 3 - 4) = (-1, -1)$, which is $1\cdot(1, 3) + (-1)\cdot(2, 4)$.

If you missed this: read [Appendix A.3, Matrices as maps](C-linear-algebra.html#maps). Used in Chapters 1, 2, 3, 5, 6, 7, 8 and 10.
</details>

**2.** With $A$ as in question 1 and $B = \begin{pmatrix} 0 & 1\\ 1 & 0\end{pmatrix}$, compute $AB$ and $BA$.

<details><summary>Answer</summary>

$AB = \begin{pmatrix} 2 & 1\\ 4 & 3\end{pmatrix}$ (the columns of $A$ swapped) and $BA = \begin{pmatrix} 3 & 4\\ 1 & 2\end{pmatrix}$ (the rows swapped). So $AB \ne BA$: the order of a product matters.

If you missed this: read [Appendix A.3, Matrices as maps](C-linear-algebra.html#maps). Used in Chapters 5 and 6.
</details>

**3.** Solve by elimination: $x + y + z = 6$, $2y + 5z = -4$, $2x + 5y - z = 27$.

<details><summary>Answer</summary>

Subtract twice the first equation from the third: $3y - 3z = 15$, so $y = z + 5$. Then the second gives $2(z + 5) + 5z = -4$, so $z = -2$, $y = 3$, and $x = 6 - 3 + 2 = 5$. Check in the third equation: $10 + 15 + 2 = 27$.

If you missed this: read [Chapter 5, Gaussian elimination and LU](05-linear.html#lu), which does this procedure step by step; [Appendix A.3, Matrices as maps](C-linear-algebra.html#maps) says when a solution exists. Used in Chapter 5.
</details>

**4.** Find the rank of $A = \begin{pmatrix} 1 & 2 & 3\\ 4 & 5 & 6\\ 7 & 8 & 9\end{pmatrix}$. Is $A$ invertible? Find a nonzero $\mathbf x$ with $A\mathbf x = \mathbf 0$ if there is one.

<details><summary>Answer</summary>

Row 3 minus row 2 equals row 2 minus row 1, so the rows are dependent. The first two rows are independent, so the rank is $2$. So $A$ is not invertible. The vector $\mathbf x = (1, -2, 1)$ gives $A\mathbf x = \mathbf 0$ (the first column minus twice the second plus the third).

If you missed this: read [Appendix A.3, Matrices as maps](C-linear-algebra.html#maps). Used in Chapters 5 and 6.
</details>

**5.** Compute $\det\begin{pmatrix} 2 & 1 & 0\\ 1 & 3 & 1\\ 0 & 1 & 2\end{pmatrix}$.

<details><summary>Answer</summary>

Expanding along the first row: $2(3\cdot2 - 1\cdot1) - 1(1\cdot2 - 1\cdot0) + 0 = 10 - 2 = 8$.

If you missed this: read [Appendix A.3, Determinants](C-linear-algebra.html#determinants) for what a determinant means and how to compute one by cofactor expansion. Used in Chapter 2 (Newton's method for systems), Chapter 5 (the determinant of a triangular factor) and Chapters 6 and 9 (eigenvalues of a $2 \times 2$ matrix from the trace and determinant).
</details>

**6.** Find the eigenvalues and eigenvectors of $\begin{pmatrix} 2 & 1\\ 1 & 2\end{pmatrix}$.

<details><summary>Answer</summary>

$\det(A - \lambda I) = (2 - \lambda)^2 - 1 = 0$ gives $\lambda = 1$ and $\lambda = 3$. For $\lambda = 3$, $A - 3I = \begin{pmatrix} -1 & 1\\ 1 & -1\end{pmatrix}$, with eigenvector $(1, 1)$. For $\lambda = 1$, the eigenvector is $(1, -1)$. The matrix is symmetric, and the two eigenvectors are orthogonal. Check: the eigenvalues add up to the trace, $4$, and multiply to the determinant, $3$.

If you missed this: read [Appendix A.3, Eigenvalues and diagonalization](C-linear-algebra.html#eigen). Used in Chapters 5, 6, 7, 8 (stiffness), 9 and 10.
</details>

**7.** Find the orthogonal projection of $\mathbf b = (1, 2, 3)$ onto the line through $\mathbf a = (1, 1, 1)$, and check that the residual is orthogonal to $\mathbf a$.

<details><summary>Answer</summary>

$\mathbf p = \dfrac{\mathbf a^{\mathsf T}\mathbf b}{\mathbf a^{\mathsf T}\mathbf a}\,\mathbf a = \dfrac{6}{3}(1, 1, 1) = (2, 2, 2)$. The residual is $\mathbf b - \mathbf p = (-1, 0, 1)$, and $\mathbf a^{\mathsf T}(\mathbf b - \mathbf p) = -1 + 0 + 1 = 0$. This is least squares with one unknown: the best multiple of $\mathbf a$ is the mean of $\mathbf b$.

If you missed this: read [Appendix A.3, Orthogonality and least squares](C-linear-algebra.html#orthogonal). Used in Chapters 3 and 6.
</details>

**8.** For $\mathbf x = (3, -4, 0)$, compute $\lVert\mathbf x\rVert_1$, $\lVert\mathbf x\rVert_2$ and $\lVert\mathbf x\rVert_\infty$. For $A = \begin{pmatrix} 1 & -2\\ 3 & 4\end{pmatrix}$, compute $\lVert A\rVert_1$ and $\lVert A\rVert_\infty$.

<details><summary>Answer</summary>

$\lVert\mathbf x\rVert_1 = 7$, $\lVert\mathbf x\rVert_2 = 5$, $\lVert\mathbf x\rVert_\infty = 4$. $\lVert A\rVert_1$ is the largest column sum of absolute values, $\max(4, 6) = 6$. $\lVert A\rVert_\infty$ is the largest row sum, $\max(3, 7) = 7$.

If you missed this: read [Appendix A.3, Norms](C-linear-algebra.html#norms). Used in Chapters 2, 3, 5, 6, 7 and 10, and in the stopping tests of Chapters 8 and 9.
</details>

## Differential equations (new material) {#odes}

Most students have not taken a course in differential equations, and none is required. Read [Appendix A.4](D-odes.html) first, then try these questions.

**1.** Solve $y' = ky$ with $y(0) = y_0$. For $k = -0.2$ per hour, how long does it take $y$ to halve?

<details><summary>Answer</summary>

$y(t) = y_0e^{kt}$. Halving needs $e^{-0.2t} = 1/2$, so $t = \ln 2/0.2 \approx 3.47$ hours, whatever $y_0$ is.

If you missed this: read [Appendix A.4, Equations you can solve by hand](D-odes.html#exact). Used in Chapter 1 (Newton's law of cooling) and Chapter 8 (the test equation for stability).
</details>

**2.** Check that $y(t) = e^{-t} + t - 1$ solves $y' = t - y$ with $y(0) = 0$.

<details><summary>Answer</summary>

$y' = -e^{-t} + 1$, and $t - y = t - e^{-t} - t + 1 = 1 - e^{-t}$. They agree. Also $y(0) = 1 + 0 - 1 = 0$.

If you missed this: read [Appendix A.4, Equations you can solve by hand](D-odes.html#exact). Used in Chapters 1 and 8, which test numerical answers against exact ones.
</details>

**3.** Find the equilibria of $y' = y(1 - y)$ and decide whether each is stable.

<details><summary>Answer</summary>

$f(y) = y(1 - y) = 0$ at $y = 0$ and $y = 1$. With $f'(y) = 1 - 2y$: $f'(0) = 1 > 0$, so $0$ is unstable; $f'(1) = -1 < 0$, so $1$ is asymptotically stable. (A sign chart agrees: $f > 0$ between $0$ and $1$, and $f < 0$ above $1$.)

If you missed this: read [Appendix A.4, Equilibria and their stability](D-odes.html#stability). Used in Chapters 8 and 9.
</details>

**4.** Write $y'' + 3y' + 2y = 0$ as a first-order system. Find the eigenvalues of its matrix.

<details><summary>Answer</summary>

With $v = y'$: $y' = v$, $v' = -2y - 3v$, that is, $\begin{pmatrix} y\\ v\end{pmatrix}' = \begin{pmatrix} 0 & 1\\ -2 & -3\end{pmatrix}\begin{pmatrix} y\\ v\end{pmatrix}$. The trace is $-3$ and the determinant is $2$, so $\lambda^2 + 3\lambda + 2 = 0$ and $\lambda = -1, -2$. Every solution decays.

If you missed this: read [Appendix A.4, Vocabulary](D-odes.html#vocabulary) for the rewriting, and [Equations you can solve by hand](D-odes.html#exact) and [Appendix A.3, Eigenvalues](C-linear-algebra.html#eigen) for the eigenvalues. Used in Chapter 8 (solvers take first-order systems) and Chapter 9 (the pendulum).
</details>

**5.** Solve $y' = y^2$ with $y(0) = 1$. For which $t \ge 0$ does the solution exist?

<details><summary>Answer</summary>

Separate: $-1/y = t + C$, and $y(0) = 1$ gives $C = -1$, so $y = 1/(1 - t)$. It exists for $0 \le t < 1$ and blows up as $t \to 1$. A numerical solver run to $t = 2$ cannot succeed.

If you missed this: read [Appendix A.4, Existence and uniqueness](D-odes.html#existence). Used in Chapter 8.
</details>

## Reading code {#code}

Predict what each snippet prints, then check your prediction against the answer.

**1.**

```python
x = [10, 20, 30, 40]
print(x[1], x[-1], len(x))
print(x[1:3])
```

<details><summary>Answer</summary>

```
20 40 4
[20, 30]
```

Indexing starts at $0$, so `x[1]` is the second entry. `x[-1]` is the last. The slice `x[1:3]` includes index 1 and stops *before* index 3.

If you missed this: read [Chapter 1, Arrays](01-foundations.html#arrays), which covers zero-based indexing and slices, and [Appendix B.5, NumPy: think in arrays](G-coding.html#numpy). Used in every chapter.
</details>

**2.**

```python
for i in range(2, 8, 2):
    print(i)
print(list(range(4)))
```

<details><summary>Answer</summary>

```
2
4
6
[0, 1, 2, 3]
```

`range(a, b, step)` starts at `a` and stops before `b`, so $8$ is not printed. `range(4)` has four numbers, starting at $0$.

If you missed this: read [Chapter 1, Making decisions and repeating work](01-foundations.html#loops), which covers `range` and loops, and [Appendix B.5, Python that reads well](G-coding.html#python). Used in every chapter.
</details>

**3.**

```python
import numpy as np
A = np.array([[1, 2], [3, 4]])
v = np.array([1, 10])
print(A @ v)
print(A * v)
```

<details><summary>Answer</summary>

```
[21 43]
[[ 1 20]
 [ 3 40]]
```

`A @ v` is the matrix–vector product: $(1 + 20,\ 3 + 40)$. `A * v` multiplies entry by entry, with `v` used for every row (broadcasting), so the second column is multiplied by $10$. Confusing the two is a common bug.

If you missed this: read [Appendix B.5, NumPy: think in arrays](G-coding.html#numpy) and [Appendix A.3, Matrices as maps](C-linear-algebra.html#maps). `@` is used in Chapters 1, 3, 5, 6, 7 and 10.
</details>

**4.**

```python
total = 0
for k in range(1, 5):
    total += k**2
print(total)
```

<details><summary>Answer</summary>

```
30
```

The loop runs for $k = 1, 2, 3, 4$ and adds $1 + 4 + 9 + 16$. To include $k = 5$, the loop would need `range(1, 6)`.

If you missed this: read [Chapter 1, Making decisions and repeating work](01-foundations.html#loops) and [Appendix B.5, Python that reads well](G-coding.html#python). Used in every chapter, starting with Chapter 1.
</details>

## Where each topic is used {#where-used}

This list is built from the "What you need" box at the start of each chapter. The check above has no questions on the topics in the last group of rows, under *No question above*. Those sections are short, so read them when the chapter that needs them comes up.

| Topic | Appendix section | Chapters |
|:---|:---|:---|
| Continuity, intermediate value theorem | [A.1](A-calculus.html#limits) | 2, 4 |
| Derivative, mean value theorem, Lipschitz constants | [A.1](A-calculus.html#derivative) | 1, 2, 3, 4, 7, 8 |
| Taylor's theorem with remainder | [A.1](A-calculus.html#taylor) | 1, 2, 3, 4, 7, 8 |
| Integrals, fundamental theorem, integration by parts | [A.1](A-calculus.html#integrals) | 3, 4, 8 |
| Geometric and other series | [A.1](A-calculus.html#series) | 1, 2, 4 |
| Partial derivatives, gradient | [A.2](B-multivariable.html#gradient) | 3, 5, 7 |
| Jacobian, chain rule | [A.2](B-multivariable.html#jacobian) | 2, 7, 8, 9 |
| Hessian, critical points | [A.2](B-multivariable.html#taylor), [A.2](B-multivariable.html#critical) | 3, 7 |
| Double integrals | [A.2](B-multivariable.html#integrals) | 4 |
| Matrix–vector products, solving systems | [A.3](C-linear-algebra.html#maps), [Chapter 5](05-linear.html#lu) | 1, 2, 3, 5, 6, 7, 8, 10 |
| Rank and invertibility | [A.3](C-linear-algebra.html#maps) | 5, 6 |
| Determinants | [A.3](C-linear-algebra.html#determinants) | 2, 5, 6, 9 |
| Eigenvalues | [A.3](C-linear-algebra.html#eigen) | 5, 6, 7, 8, 9, 10 |
| Orthogonality, projection | [A.3](C-linear-algebra.html#orthogonal) | 3, 6 |
| Norms | [A.3](C-linear-algebra.html#norms) | 2, 3, 5, 6, 7, 10; stopping tests in 8 and 9 |
| $y' = ky$ and exact solutions | [A.4](D-odes.html#exact) | 1, 8 |
| Existence, uniqueness, blow-up | [A.4](D-odes.html#existence) | 8 |
| Equilibria and stability | [A.4](D-odes.html#stability) | 8, 9 |
| Second-order equation as a system | [A.4](D-odes.html#vocabulary) | 8, 9 |
| Reading Python and NumPy | [Chapter 1](01-foundations.html#arrays), [B.5](G-coding.html#python), [B.5](G-coding.html#numpy) | all |
| *No question above:* | | |
| Big-O and little-o notation | [A.1](A-calculus.html#big-o) | 1, 2, 4 |
| Lagrange multipliers | [A.2](B-multivariable.html#lagrange) | 7, 10 |
| Positive definite matrices | [A.3](C-linear-algebra.html#definite) | 5, 7, 8 |
| The spectral theorem | [A.3](C-linear-algebra.html#spectral) | 6, 7 |
| Powers of a matrix and iterations | [A.3](C-linear-algebra.html#iterations) | 5, 10 |
| Grönwall's inequality, how errors grow | [A.4](D-odes.html#gronwall) | 8, 9 |
| Conserved quantities | [A.4](D-odes.html#conserved) | 9 |
| Boundary value problems | [A.4](D-odes.html#bvp) | 8 |
| Conditional probability, total probability | [A.5](Q-probability.html#events) | 10 |
| Random variables, expectation, variance | [A.5](Q-probability.html#random-variables), [A.5](Q-probability.html#expectation) | 4, 10 |
| Complex numbers, complex eigenvalues | [A.3](C-linear-algebra.html#complex) | 6, 8, 9 (and inside proofs in 5 and 10) |
| Covariance, covariance matrices | [A.5](Q-probability.html#covariance) | 3 |
| Variance of a mean, central limit theorem | [A.5](Q-probability.html#mean) | 4, 10 |
| Common distributions; the exponential distribution | [A.5](Q-probability.html#distributions), [A.5](Q-probability.html#exponential) | 10 |

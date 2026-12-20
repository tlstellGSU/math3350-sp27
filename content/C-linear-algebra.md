---
title: "Linear Algebra"
---

::: {.callout .objectives title="After this appendix you can"}
- Decide when a linear system has a solution, and when it is unique.
- Compute and use vector and matrix norms, and relate them to the condition number.
- Explain least squares as an orthogonal projection, and say when its answer is unique.
- State when a matrix is diagonalizable, and what the spectral theorem and the SVD guarantee.
- Decide from the spectral radius whether a linear iteration converges, and bound eigenvalues with Gershgorin disks.
:::

Chapters [5](05-linear.html) and [6](06-eigen.html) use linear algebra throughout, and most other chapters end in a linear system. This appendix collects the theory with its hypotheses. Matrices are real unless stated otherwise. A free textbook for more is Jim Hefferon's *Linear Algebra*.

```{.python .live .setup}
import numpy as np
import matplotlib.pyplot as plt
np.set_printoptions(precision=4, suppress=True)
```

## Matrices as maps {#maps}

The product $A\mathbf x$ is a **combination of the columns** of $A$, with the entries of $\mathbf x$ as weights:

$$ A\mathbf x = x_1\mathbf a_1 + x_2\mathbf a_2 + \cdots + x_n\mathbf a_n. $$ {#eq:columns}

So solving $A\mathbf x = \mathbf b$ asks for the weights that build $\mathbf b$ out of the columns. The product $AB$ is the map "first $B$, then $A$", which is why $(AB)^{-1} = B^{-1}A^{-1}$ and $(AB)^{\mathsf T} = B^{\mathsf T}A^{\mathsf T}$ reverse the order.

Some vocabulary for an $m \times n$ matrix $A$:

- The **column space** $\operatorname{col}(A)$ is the set of all $A\mathbf x$: every combination of the columns.
- The **null space** $\operatorname{null}(A)$ is the set of all $\mathbf x$ with $A\mathbf x = \mathbf 0$.
- Vectors are **linearly independent** if no combination of them with weights not all zero gives $\mathbf 0$. The columns of $A$ are independent exactly when $\operatorname{null}(A) = \{\mathbf 0\}$.
- The **rank** is the number of independent columns, which is also the number of independent rows.

::: {.callout .note title="Rank–nullity"}
For an $m \times n$ matrix, $\operatorname{rank}(A) + \dim\operatorname{null}(A) = n$.
:::

**Solutions of $A\mathbf x = \mathbf b$.** A solution exists exactly when $\mathbf b$ is in $\operatorname{col}(A)$. If $\mathbf x_0$ is one solution, all solutions are $\mathbf x_0 + \mathbf z$ with $\mathbf z$ in $\operatorname{null}(A)$. So the solution is unique exactly when the null space is $\{\mathbf 0\}$.

::: {.callout .note title="Invertible matrix theorem (square matrices)"}
For an $n \times n$ matrix $A$, these are equivalent:

1. $A$ is invertible.
2. $A\mathbf x = \mathbf b$ has exactly one solution for every $\mathbf b$.
3. $A\mathbf x = \mathbf 0$ only for $\mathbf x = \mathbf 0$; the columns are independent.
4. $\operatorname{rank}(A) = n$.
5. $\det A \ne 0$.
6. $0$ is not an eigenvalue of $A$.
7. Gaussian elimination with row exchanges finds $n$ nonzero pivots, so $PA = LU$ with $U$ invertible.
:::

The theorem is exact, but a computer works with rounded numbers, and "invertible" is not a yes-or-no question there. A matrix with $\det A = 10^{-30}$ can be perfectly well conditioned (take $10^{-3}I$ of size $10$), and a matrix with determinant $1$ can be nearly singular. The condition number ([[eq:condition]]), not the determinant, measures how close to singular a matrix is.

## Norms {#norms}

A **norm** measures size. It is positive except at $\mathbf 0$, scales as $\|c\mathbf x\| = |c|\,\|\mathbf x\|$, and satisfies the triangle inequality $\|\mathbf x + \mathbf y\| \le \|\mathbf x\| + \|\mathbf y\|$. Three vector norms are common:

$$ \|\mathbf x\|_1 = \sum_i |x_i|, \qquad \|\mathbf x\|_2 = \Big(\sum_i x_i^2\Big)^{1/2}, \qquad \|\mathbf x\|_\infty = \max_i |x_i|. $$ {#eq:vector-norms}

In $\mathbb R^n$ they differ by at most a factor of $n$, so they agree on what converges. They disagree on how large an error is: an error of $10^{-6}$ in each of $10^6$ entries has $\|\cdot\|_\infty = 10^{-6}$, $\|\cdot\|_2 = 10^{-3}$, and $\|\cdot\|_1 = 1$.

The **matrix norm** induced by a vector norm is the largest stretch, $\|A\| = \max_{\mathbf x \ne \mathbf 0} \|A\mathbf x\|/\|\mathbf x\|$. By definition $\|A\mathbf x\| \le \|A\|\,\|\mathbf x\|$, and it follows that $\|AB\| \le \|A\|\,\|B\|$. For the three norms above:

| Norm | Formula | Cost |
|:---|:---|:---|
| $\|A\|_1$ | the largest column sum of $\lvert a_{ij}\rvert$ | cheap |
| $\|A\|_\infty$ | the largest row sum of $\lvert a_{ij}\rvert$ | cheap |
| $\|A\|_2$ | the largest singular value $\sigma_1$ ([below](#svd)) | an SVD or an iteration |

The **condition number** $\kappa(A) = \|A\|\,\|A^{-1}\|$ in [[eq:condition]] uses one of these. In the 2-norm, $\kappa_2(A) = \sigma_1/\sigma_n$.

```{.python .live}
A = np.array([[3.0, 0.0], [4.0, 5.0]])
print("1-norm  :", np.linalg.norm(A, 1),      "= largest column sum", np.abs(A).sum(axis=0).max())
print("inf-norm:", np.linalg.norm(A, np.inf), "= largest row sum   ", np.abs(A).sum(axis=1).max())
print("2-norm  :", np.linalg.norm(A, 2),      "= sigma_1           ", np.linalg.svd(A, compute_uv=False)[0])
print("kappa_2 :", np.linalg.cond(A))
```

## Orthogonality and least squares {#orthogonal}

A square matrix $Q$ with **orthonormal columns** has $Q^{\mathsf T}Q = I$, so $Q^{-1} = Q^{\mathsf T}$. It preserves lengths and angles: $\|Q\mathbf x\|_2 = \|\mathbf x\|_2$. That is why algorithms built from orthogonal matrices, such as QR, do not amplify rounding errors. A tall $m \times n$ matrix $Q$ with orthonormal columns still has $Q^{\mathsf T}Q = I_n$, and $P = QQ^{\mathsf T}$ is the **orthogonal projection** onto its column space.

::: {.callout .note title="Least squares is a projection"}
For an $m \times n$ matrix $A$ and $\mathbf b$ in $\mathbb R^m$, a vector $\hat{\mathbf x}$ minimizes $\|A\mathbf x - \mathbf b\|_2$ exactly when the residual is orthogonal to the column space, $A^{\mathsf T}(\mathbf b - A\hat{\mathbf x}) = \mathbf 0$. That is the normal equation [[eq:normal]]. A minimizer always exists. It is unique exactly when the columns of $A$ are independent.
:::

**Proof.** Write $\mathbf r = \mathbf b - A\hat{\mathbf x}$ with $A^{\mathsf T}\mathbf r = \mathbf 0$. For any $\mathbf x$, $\mathbf b - A\mathbf x = \mathbf r + A(\hat{\mathbf x} - \mathbf x)$, and the two parts are orthogonal, so by Pythagoras $\|\mathbf b - A\mathbf x\|^2 = \|\mathbf r\|^2 + \|A(\hat{\mathbf x} - \mathbf x)\|^2 \ge \|\mathbf r\|^2$. Equality holds exactly when $A(\hat{\mathbf x} - \mathbf x) = \mathbf 0$, so the minimizer is unique exactly when the null space of $A$ is $\{\mathbf 0\}$. In that case $A^{\mathsf T}A$ is invertible: if $A^{\mathsf T}A\mathbf z = \mathbf 0$, then $\|A\mathbf z\|^2 = \mathbf z^{\mathsf T}A^{\mathsf T}A\mathbf z = 0$, so $\mathbf z = \mathbf 0$. (A solution of the normal equation always exists, since $A^{\mathsf T}\mathbf b$ lies in the column space of $A^{\mathsf T}A$.)

The proof explains the warning in [Chapter 6](06-eigen.html): forming $A^{\mathsf T}A$ squares the condition number, $\kappa_2(A^{\mathsf T}A) = \kappa_2(A)^2$. QR solves the same problem through the projection, without squaring it.

## Determinants {#determinants}

The determinant of a square matrix is the factor by which it scales volume, with a sign for orientation. The properties used in this course:

- $\det(AB) = \det A\,\det B$, and $\det A^{\mathsf T} = \det A$.
- The determinant of a triangular matrix is the product of its diagonal. So with $PA = LU$, $\det A = \pm\prod u_{ii}$, which is how software computes it, in $O(n^3)$ operations. The cofactor formula takes $O(n!)$.
- Exchanging two rows changes the sign. Adding a multiple of one row to another changes nothing.
- $\det A$ is the product of the eigenvalues, and the trace $\sum a_{ii}$ is their sum.
- The Jacobian determinant is the local volume factor of a change of variables ([[eq:change-of-variables]]).

The determinant is rarely the right tool numerically. $\det(0.1 I_{100}) = 10^{-100}$ for a perfectly conditioned matrix, and determinants of large matrices overflow or underflow easily.

## Eigenvalues and diagonalization {#eigen}

A number $\lambda$ and a vector $\mathbf v \ne \mathbf 0$ with $A\mathbf v = \lambda\mathbf v$ are an **eigenvalue** and an **eigenvector**. The eigenvalues are the roots of the **characteristic polynomial** $\det(A - \lambda I)$, which has degree $n$. So an $n \times n$ matrix has exactly $n$ eigenvalues counted with multiplicity, possibly complex even when $A$ is real. The rotation $\begin{pmatrix} 0 & -1\\ 1 & 0\end{pmatrix}$ has eigenvalues $\pm i$: no real vector keeps its direction.

For a $2 \times 2$ matrix, with $\tau = \operatorname{tr}A$ and $\delta = \det A$,

$$ \lambda = \frac{\tau \pm \sqrt{\tau^2 - 4\delta}}{2}. $$ {#eq:eig-2x2}

[Appendix A.4](D-odes.html#stability) classifies equilibria of differential equations with this formula.

::: {.callout .note title="Diagonalization"}
An $n \times n$ matrix $A$ can be written $A = V\Lambda V^{-1}$, with $\Lambda$ diagonal, **exactly when it has $n$ linearly independent eigenvectors**. They are the columns of $V$, and the eigenvalues are on the diagonal of $\Lambda$. Eigenvectors for *distinct* eigenvalues are always independent, so $n$ distinct eigenvalues are enough. They are not necessary: the identity has one eigenvalue repeated $n$ times, and is diagonal already.
:::

If $A = V\Lambda V^{-1}$, then $A^k = V\Lambda^kV^{-1}$, which is the expansion [[eq:powers]] behind the power method, and $e^{tA} = Ve^{t\Lambda}V^{-1}$, which solves $\mathbf x' = A\mathbf x$ ([Appendix A.4](D-odes.html#exact)).

A matrix without $n$ independent eigenvectors is called **defective**. The simplest one is

$$ J = \begin{pmatrix} 1 & 1\\ 0 & 1 \end{pmatrix}, \qquad J^k = \begin{pmatrix} 1 & k\\ 0 & 1\end{pmatrix}. $$ {#eq:defective}

Its only eigenvalue is $1$, with the single eigenvector direction $(1, 0)$. Its powers grow like $k$, although every eigenvalue has size $1$. For defective matrices, the eigenvalues alone do not tell how fast powers grow or decay at first, and the eigenvalues themselves are sensitive to rounding.

```{.python .live}
J = np.array([[1.0, 1.0], [0.0, 1.0]])
print("J^10 =\n", np.linalg.matrix_power(J, 10))
lam, V = np.linalg.eig(J)
print("eigenvalues", lam, "  eigenvector matrix has rank", np.linalg.matrix_rank(V, tol=1e-8))
E = J + np.array([[0.0, 0.0], [1e-10, 0.0]])      # change one entry by 1e-10
print("after a 1e-10 change:", np.linalg.eigvals(E))  # the eigenvalues move by about 1e-5
```

## Symmetric matrices {#spectral}

::: {.callout .note title="Spectral theorem"}
If $A$ is real and symmetric, $A = A^{\mathsf T}$, then all its eigenvalues are real, and it has an orthonormal basis of eigenvectors. That is, $A = V\Lambda V^{\mathsf T}$ with $V^{\mathsf T}V = I$.
:::

This is [[eq:spectral]] in Chapter 6, where it is proved as [[thm:ch6-spectral]]. The theorem says more: even repeated eigenvalues come with a full set of orthogonal eigenvectors, so a symmetric matrix is never defective. Its eigenvalues are also well conditioned: changing $A$ by a symmetric $E$ moves each eigenvalue by at most $\|E\|_2$.

The **Rayleigh quotient** $R(\mathbf x) = \mathbf x^{\mathsf T}A\mathbf x/\mathbf x^{\mathsf T}\mathbf x$ of a symmetric matrix lies between its smallest and largest eigenvalues, and reaches them at the corresponding eigenvectors. [Chapter 6](06-eigen.html) uses it to estimate an eigenvalue from an approximate eigenvector.

### Definite matrices {#definite}

::: {.callout .note title="Positive definite matrices"}
For a symmetric matrix $A$, these are equivalent:

1. $\mathbf x^{\mathsf T}A\mathbf x > 0$ for every $\mathbf x \ne \mathbf 0$.
2. Every eigenvalue of $A$ is positive.
3. $A = LL^{\mathsf T}$ with $L$ lower triangular and with positive diagonal entries (the Cholesky factorization, [[alg:cholesky]]).
:::

Such a matrix is **positive definite**. With $\ge$ in place of $>$ in 1 and 2, it is positive **semidefinite**. With both signs among its eigenvalues, it is **indefinite**. These are exactly the cases of the second-derivative test ([Appendix A.2](B-multivariable.html#critical)), applied to the Hessian.

Positive definite matrices are everywhere in this course. $A^{\mathsf T}A$ is positive semidefinite, and positive definite when the columns of $A$ are independent. The rod matrix of Chapters 5 and 6 is positive definite, with eigenvalues $2 - 2\cos\frac{j\pi}{n+1} > 0$ ([[eq:rod-eigenvalues]]). The conjugate gradient method ([Chapter 5](05-linear.html)) requires positive definiteness, and Cholesky is the cheapest way to test for it: it succeeds exactly when the matrix is positive definite.

## The singular value decomposition {#svd}

::: {.callout .note title="Existence of the SVD"}
Every real $m \times n$ matrix $A$ can be written $A = U\Sigma V^{\mathsf T}$, with $U$ ($m \times m$) and $V$ ($n \times n$) orthogonal, and $\Sigma$ ($m \times n$) zero except for the **singular values** $\sigma_1 \ge \sigma_2 \ge \cdots \ge 0$ on its diagonal.
:::

**Where it comes from.** $A^{\mathsf T}A$ is symmetric and positive semidefinite, so by the spectral theorem it has orthonormal eigenvectors $\mathbf v_i$ with eigenvalues $\sigma_i^2 \ge 0$. For $\sigma_i > 0$, the vectors $\mathbf u_i = A\mathbf v_i/\sigma_i$ turn out to be orthonormal too, and $A\mathbf v_i = \sigma_i\mathbf u_i$. (Forming $A^{\mathsf T}A$ is how to understand the SVD, not how to compute it, for the reason in [the least squares section](#orthogonal).)

Geometrically, $A$ maps the unit sphere onto an ellipsoid whose semi-axes are $\sigma_i\mathbf u_i$:

![The matrix $A = \begin{pmatrix} 3 & 0\\ 4 & 5\end{pmatrix}$ maps the unit circle (left) onto an ellipse (right). The right singular vectors $\mathbf v_1, \mathbf v_2$ go to the semi-axes $\sigma_1\mathbf u_1$ and $\sigma_2\mathbf u_2$, with $\sigma_1 = 3\sqrt5 \approx 6.71$ and $\sigma_2 = \sqrt5 \approx 2.24$. The ratio $\kappa_2 = 3$ measures how flat the ellipse is.](fig:svd-ellipse)

What the singular values tell you:

| Quantity | In terms of the SVD |
|:---|:---|
| $\|A\|_2$ | $\sigma_1$ |
| $\kappa_2(A)$, square invertible $A$ | $\sigma_1/\sigma_n$ |
| rank | the number of nonzero $\sigma_i$; numerically, the number above a tolerance |
| best rank-$r$ approximation, in the 2-norm and the Frobenius norm | $A_r = \sum_{i \le r}\sigma_i\mathbf u_i\mathbf v_i^{\mathsf T}$, with $\|A - A_r\|_2 = \sigma_{r+1}$ and $\|A - A_r\|_F = \big(\sigma_{r+1}^2 + \cdots + \sigma_p^2\big)^{1/2}$, $p = \min(m, n)$ (Eckart–Young) |
| $\lvert\det A\rvert$, square $A$ | $\sigma_1\sigma_2\cdots\sigma_n$ |
| symmetric positive semidefinite $A$ | the singular values are the eigenvalues |

The low-rank approximation and principal component analysis of [Chapter 6](06-eigen.html#svd) use the fourth row.

```{.python .live}
A = np.array([[3.0, 0.0], [4.0, 5.0]])
U, s, Vt = np.linalg.svd(A)
print("singular values", s, "  exact", [3*np.sqrt(5), np.sqrt(5)])
print("eigenvalues of A^T A:", np.linalg.eigvalsh(A.T @ A), " = squares", s[::-1]**2)
print("U^T U =\n", U.T @ U)
print("A v_1 =", A @ Vt[0], " = sigma_1 u_1 =", s[0] * U[:, 0])
print("|det A| =", abs(np.linalg.det(A)), " = product of sigmas", s.prod())
```

## Linear iterations and the spectral radius {#iterations}

The **spectral radius** $\rho(M)$ is the largest size $|\lambda|$ of an eigenvalue of $M$.

::: {.callout .note title="Convergence of a linear iteration"}
The iteration $\mathbf x_{k+1} = M\mathbf x_k + \mathbf c$ converges to the solution of $\mathbf x = M\mathbf x + \mathbf c$ from **every** starting vector exactly when $\rho(M) < 1$. Also, $\rho(M) \le \|M\|$ for every induced norm, so $\|M\| < 1$ in any one norm is enough.
:::

**Proof sketch.** The error obeys $\mathbf e_{k+1} = M\mathbf e_k$, so $\mathbf e_k = M^k\mathbf e_0$. If $M$ is diagonalizable, $M^k = V\Lambda^kV^{-1}$ tends to zero exactly when every $|\lambda_i| < 1$. For a defective $M$, the powers carry extra factors like the $k$ in [[eq:defective]], but $k^j|\lambda|^k$ still tends to zero when $|\lambda| < 1$. For the norm bound: if $M\mathbf v = \lambda\mathbf v$, then $|\lambda|\,\|\mathbf v\| = \|M\mathbf v\| \le \|M\|\,\|\mathbf v\|$.

The Jacobi error [[eq:jacobi-error]] of Chapter 5 is such an iteration. Asymptotically, the error shrinks by the factor $\rho(M)$ per step, so reducing it by $10^{-d}$ takes about $d/(-\log_{10}\rho)$ steps. A spectral radius of $0.99$ needs about $230$ steps per factor of $10$.

::: {.callout .note title="Gershgorin's theorem"}
Every eigenvalue of an $n \times n$ matrix $A$ lies in at least one of the disks in the complex plane
$$ |z - a_{ii}| \le \sum_{j \ne i} |a_{ij}|, \qquad i = 1, \ldots, n. $$
:::

**Proof.** Let $A\mathbf v = \lambda\mathbf v$ and choose $i$ with $|v_i|$ largest. Row $i$ gives $(\lambda - a_{ii})v_i = \sum_{j\ne i} a_{ij}v_j$, so $|\lambda - a_{ii}| \le \sum_{j \ne i}|a_{ij}|\,|v_j|/|v_i| \le \sum_{j\ne i}|a_{ij}|$.

Two consequences used in Chapter 5:

- A **strictly diagonally dominant** matrix, $|a_{ii}| > \sum_{j\ne i}|a_{ij}|$ in every row, is invertible: no disk contains $0$.
- For such a matrix, **Jacobi converges**. Its matrix $M = -D^{-1}R$ has row sums $\sum_{j\ne i}|a_{ij}|/|a_{ii}| < 1$, so $\|M\|_\infty < 1$.

For the rod matrix (2 on the diagonal, $-1$ beside it), every disk is centered at $2$ with radius at most $2$, so its eigenvalues lie in $[0, 4]$ (real, by symmetry). The exact values [[eq:rod-eigenvalues]] fill that interval as $n$ grows. The rod matrix is not *strictly* dominant, and indeed its Jacobi matrix has $\rho(M) = \cos\frac{\pi}{n+1}$, just below $1$, which is why Jacobi is so slow on it.

```{.python .live}
n = 30
A = 2*np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
M = np.eye(n) - A / 2                     # Jacobi: M = -D^{-1} R with D = 2I
rho = np.abs(np.linalg.eigvals(M)).max()
print(f"rho(M) = {rho:.6f},  cos(pi/(n+1)) = {np.cos(np.pi/(n+1)):.6f}")
print(f"steps per factor of 10: {1/-np.log10(rho):.0f}")
eig = np.linalg.eigvalsh(A)
print(f"eigenvalues of A in [{eig.min():.4f}, {eig.max():.4f}], inside the Gershgorin interval [0, 4]")
```

## Practice {#practice}

**1.** Find the rank and a basis for the null space of $\begin{pmatrix} 1 & 2 & 3\\ 2 & 4 & 6\end{pmatrix}$. Check rank–nullity.

<details><summary>Answer</summary>

The second row is twice the first, so the rank is $1$. The null space is all $\mathbf x$ with $x_1 + 2x_2 + 3x_3 = 0$, with basis $(-2, 1, 0)$ and $(-3, 0, 1)$. Then $1 + 2 = 3 = n$.
</details>

**2.** Show that $\begin{pmatrix} 2 & 1\\ 0 & 2\end{pmatrix}$ is not diagonalizable, but $\begin{pmatrix} 2 & 1\\ 0 & 3\end{pmatrix}$ is.

<details><summary>Answer</summary>

The first has the eigenvalue $2$ twice, and $A - 2I = \begin{pmatrix} 0 & 1\\ 0 & 0\end{pmatrix}$ has a one-dimensional null space, so there is only one independent eigenvector. The second has two distinct eigenvalues, $2$ and $3$, which is enough.
</details>

**3.** Without computing eigenvalues, show that $A = \begin{pmatrix} 4 & 1 & 0\\ 1 & 5 & 2\\ 0 & 2 & 6\end{pmatrix}$ is positive definite.

<details><summary>Answer</summary>

It is symmetric, so its eigenvalues are real. Its Gershgorin disks are $[3, 5]$, $[2, 8]$ and $[4, 8]$, all to the right of $0$. So every eigenvalue is positive. (A Cholesky factorization succeeding is another proof.)
</details>

**4.** A matrix has singular values $10$, $1$ and $10^{-9}$. What is its 2-norm, its condition number, and its numerical rank with tolerance $10^{-8}$? What is the error of the best rank-2 approximation?

<details><summary>Answer</summary>

$\|A\|_2 = 10$, $\kappa_2 = 10^{10}$, the numerical rank is $2$, and $\|A - A_2\|_2 = 10^{-9}$.
</details>

**5. (Chemistry.)** Balance the combustion of propane, $x_1\,\mathrm{C_3H_8} + x_2\,\mathrm{O_2} \to x_3\,\mathrm{CO_2} + x_4\,\mathrm{H_2O}$.

(a) Write the conservation of carbon, hydrogen and oxygen as $A\mathbf x = \mathbf 0$ with a $3 \times 4$ matrix $A$.

(b) Find the rank of $A$ and the dimension of its null space. What does the dimension mean chemically?

(c) Find the smallest balanced equation in whole numbers.

<details><summary>Answer</summary>

(a) Count atoms, moving the products to the left side with a minus sign. Carbon: $3x_1 - x_3 = 0$. Hydrogen: $8x_1 - 2x_4 = 0$. Oxygen: $2x_2 - 2x_3 - x_4 = 0$. So
$$ A = \begin{pmatrix} 3 & 0 & -1 & 0\\ 8 & 0 & 0 & -2\\ 0 & 2 & -2 & -1\end{pmatrix}. $$

(b) The last three columns form the $3 \times 3$ matrix $\begin{pmatrix} 0 & -1 & 0\\ 0 & 0 & -2\\ 2 & -2 & -1\end{pmatrix}$. Expanding along its first column, its determinant is $2\big((-1)(-2) - 0\cdot 0\big) = 4 \ne 0$, so these columns are independent. A $3 \times 4$ matrix has rank at most $3$, so the rank is $3$, and by rank–nullity the null space has dimension $4 - 3 = 1$. Every balanced equation is a multiple of one: the reaction is balanced up to a common factor.

(c) Set $x_1 = 1$: then $x_3 = 3$, $x_4 = 4$, and $2x_2 = 6 + 4$, so $x_2 = 5$. The equation is $\mathrm{C_3H_8} + 5\,\mathrm{O_2} \to 3\,\mathrm{CO_2} + 4\,\mathrm{H_2O}$.
</details>

**6. (Engineering.)** Three equal masses hang in a vertical line between a fixed ceiling and a fixed floor, joined by four springs of stiffness $k = 100$ N/m. A load $\mathbf f$ (in N) moves the masses by $\mathbf u$ (in m), where $K\mathbf u = \mathbf f$ and
$$ K = k\begin{pmatrix} 2 & -1 & 0\\ -1 & 2 & -1\\ 0 & -1 & 2\end{pmatrix}. $$

(a) Show that $K$ is positive definite without computing its eigenvalues.

(b) Check that $K^{-1} = \dfrac{1}{4k}\begin{pmatrix} 3 & 2 & 1\\ 2 & 4 & 2\\ 1 & 2 & 3\end{pmatrix}$, and find $\mathbf u$ for $\mathbf f = (1, 1, 1)$.

(c) Compute $\kappa_\infty(K)$. The eigenvalues of $K/k$ are $2 - \sqrt2$, $2$ and $2 + \sqrt2$. Compute $\kappa_2(K)$.

<details><summary>Answer</summary>

(a) $K$ is symmetric, so its eigenvalues are real. Its Gershgorin intervals are $[100, 300]$, $[0, 400]$ and $[100, 300]$, which allow $0$, so Gershgorin alone is not enough. Use the quadratic form instead: $\mathbf u^{\mathsf T}K\mathbf u = k\big(u_1^2 + (u_2 - u_1)^2 + (u_3 - u_2)^2 + u_3^2\big)$, one term per spring. It is $\ge 0$, and it is $0$ only if $u_1 = 0$, $u_2 = u_1$, $u_3 = u_2$, that is, $\mathbf u = \mathbf 0$. So $K$ is positive definite. (A Cholesky factorization succeeding also proves it.)

(b) Multiply: for example, row 1 of $K/k$ times column 1 of $4kK^{-1}$ is $2\cdot 3 - 2 = 4$, and row 1 times column 2 is $2\cdot 2 - 4 = 0$. All nine entries of the product are $4$ on the diagonal and $0$ off it. Then $\mathbf u = \frac{1}{400}(6, 8, 6) = (0.015, 0.02, 0.015)$ m.

(c) $\lVert K\rVert_\infty = 4k = 400$, and $\lVert K^{-1}\rVert_\infty = 8/(4k) = 0.02$, so $\kappa_\infty = 8$. $K$ is symmetric positive definite, so its singular values are its eigenvalues and $\kappa_2 = \dfrac{2 + \sqrt2}{2 - \sqrt2} = 3 + 2\sqrt2 \approx 5.83$.
</details>

**7. (Geology.)** Rubidium-87 decays to strontium-87 with decay constant $\lambda_{\mathrm{Rb}} = 1.42\times10^{-11}$ per year (the conventional value, adopted in 1977 by Steiger and Jäger). Minerals that formed together at time $t$ ago satisfy the **isochron** relation
$$ \frac{^{87}\mathrm{Sr}}{^{86}\mathrm{Sr}} = \Big(\frac{^{87}\mathrm{Sr}}{^{86}\mathrm{Sr}}\Big)_0 + \big(e^{\lambda_{\mathrm{Rb}} t} - 1\big)\,\frac{^{87}\mathrm{Rb}}{^{86}\mathrm{Sr}}, $$
a straight line in the measured ratios. Three minerals from one rock give the hypothetical data $^{87}\mathrm{Rb}/^{86}\mathrm{Sr} = 1, 2, 3$ and $^{87}\mathrm{Sr}/^{86}\mathrm{Sr} = 0.710, 0.721, 0.730$.

(a) Write the least-squares problem for the intercept $c_0$ and slope $c_1$ as $A\mathbf c \approx \mathbf b$, and solve the normal equations.

(b) Compute the residual and check that it is orthogonal to the columns of $A$.

(c) Find the age of the rock. (Use $\ln 1.01 \approx 0.00995$.)

<details><summary>Answer</summary>

(a) $A = \begin{pmatrix} 1 & 1\\ 1 & 2\\ 1 & 3\end{pmatrix}$ and $\mathbf b = (0.710, 0.721, 0.730)$. The normal equations $A^{\mathsf T}A\mathbf c = A^{\mathsf T}\mathbf b$ are $3c_0 + 6c_1 = 2.161$ and $6c_0 + 14c_1 = 4.342$. Subtracting twice the first from the second gives $2c_1 = 0.020$, so $c_1 = 0.010$ and $c_0 = (2.161 - 0.060)/3 \approx 0.70033$.

(b) $A\mathbf c = (0.71033, 0.72033, 0.73033)$, so $\mathbf r = \mathbf b - A\mathbf c \approx (-0.00033, 0.00067, -0.00033)$, exactly $\tfrac{1}{3000}(-1, 2, -1)$. Then $\mathbf a_1^{\mathsf T}\mathbf r = (-1 + 2 - 1)/3000 = 0$ and $\mathbf a_2^{\mathsf T}\mathbf r = (-1 + 4 - 3)/3000 = 0$.

(c) $e^{\lambda_{\mathrm{Rb}} t} - 1 = c_1 = 0.010$, so $t = \ln(1.010)/(1.42\times10^{-11}) \approx 7.0\times10^8$ years, about $700$ million years. (The value recommended in 2015 by IUPAC and IUGS (Villa et al.), $1.3972\times10^{-11}$ per year, makes it about $1.6\%$ older.)
</details>

**8. (Neuroscience.)** A discrete-time linear model tracks the firing rates of an excitatory and an inhibitory population, $\mathbf x = (x_E, x_I)$, through $\mathbf x_{k+1} = W\mathbf x_k + \mathbf c$, with the hypothetical values
$$ W = \begin{pmatrix} 0.5 & -0.4\\ 0.6 & 0.1\end{pmatrix}, \qquad \mathbf c = \begin{pmatrix} 1\\ 0.5\end{pmatrix}. $$

(a) Use a matrix norm to show that the iteration converges from every start.

(b) Find the eigenvalues of $W$ from its trace and determinant, and the spectral radius. Will the rates approach their limit monotonically or with oscillations?

(c) Find the limit $\mathbf x^*$.

(d) About how many steps reduce the error by a factor of $10$?

(Use $\sqrt{0.29} \approx 0.539$ and $\log_{10}0.539 \approx -0.269$.)

<details><summary>Answer</summary>

(a) $\lVert W\rVert_\infty = \max(0.5 + 0.4,\ 0.6 + 0.1) = 0.9 < 1$, so $\rho(W) < 1$, and the iteration converges from every start.

(b) $\tau = 0.6$ and $\delta = 0.05 + 0.24 = 0.29$. Since $\tau^2 - 4\delta = 0.36 - 1.16 = -0.8 < 0$, the eigenvalues are complex: $\lambda = 0.3 \pm i\sqrt{0.2} \approx 0.3 \pm 0.447i$. For a complex pair, $\lvert\lambda\rvert^2 = \lambda\bar\lambda = \delta$, so $\rho(W) = \sqrt{0.29} \approx 0.539$. A complex pair rotates the error a bit each step, so the rates overshoot and approach the limit with damped oscillations.

(c) $\mathbf x^* = W\mathbf x^* + \mathbf c$, so $(I - W)\mathbf x^* = \mathbf c$ with $I - W = \begin{pmatrix} 0.5 & 0.4\\ -0.6 & 0.9\end{pmatrix}$ and $\det(I - W) = 0.45 + 0.24 = 0.69$. Then $\mathbf x^* = \dfrac{1}{0.69}\begin{pmatrix} 0.9 & -0.4\\ 0.6 & 0.5\end{pmatrix}\begin{pmatrix} 1\\ 0.5\end{pmatrix} = \dfrac{1}{0.69}\begin{pmatrix} 0.7\\ 0.85\end{pmatrix} \approx \begin{pmatrix} 1.014\\ 1.232\end{pmatrix}$.

(d) $1/0.269 \approx 3.7$, so about $4$ steps per factor of $10$.
</details>

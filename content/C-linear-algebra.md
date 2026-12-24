---
title: "Linear Algebra"
---

::: {.callout .objectives title="After this appendix you can"}
- Decide when a linear system has a solution, and when it is unique.
- Compute and use vector and matrix norms, and relate them to the condition number.
- Explain least squares as an orthogonal projection, and say when its answer is unique.
- State when a matrix is diagonalizable, and what the spectral theorem and the SVD guarantee.
- Decide from the spectral radius whether a linear iteration converges, and bound eigenvalues with Gershgorin disks.
- Add, multiply and take the modulus of complex numbers, and read off from $\alpha$ and $\beta$ how $e^{(\alpha + i\beta)t}$ grows, decays and oscillates.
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

**Computing $AB$.** The entry in row $i$ and column $j$ of $AB$ is row $i$ of $A$ times column $j$ of $B$: multiply matching entries and add. For example,

$$ \begin{pmatrix} 1 & 2\\ 3 & 4\end{pmatrix}\begin{pmatrix} 0 & 1\\ 1 & 0\end{pmatrix} = \begin{pmatrix} 1\cdot0 + 2\cdot1 & 1\cdot1 + 2\cdot0\\ 3\cdot0 + 4\cdot1 & 3\cdot1 + 4\cdot0\end{pmatrix} = \begin{pmatrix} 2 & 1\\ 4 & 3\end{pmatrix}. $$

The product needs the number of columns of $A$ to equal the number of rows of $B$. Order matters: in the other order the same two matrices give $\begin{pmatrix} 3 & 4\\ 1 & 2\end{pmatrix}$.

**The transpose.** $A^{\mathsf T}$ turns the rows of $A$ into columns: the entry in row $i$, column $j$ of $A^{\mathsf T}$ is $a_{ji}$. With $A$ and $B$ as above, $(AB)^{\mathsf T} = \begin{pmatrix} 2 & 4\\ 1 & 3\end{pmatrix}$, and $B^{\mathsf T}A^{\mathsf T} = \begin{pmatrix} 0 & 1\\ 1 & 0\end{pmatrix}\begin{pmatrix} 1 & 3\\ 2 & 4\end{pmatrix} = \begin{pmatrix} 2 & 4\\ 1 & 3\end{pmatrix}$, the same matrix. A matrix with $A^{\mathsf T} = A$ is **symmetric**. The dot product of two column vectors is $\mathbf x^{\mathsf T}\mathbf y = \sum_i x_iy_i$.

**The $2 \times 2$ inverse.** The inverse $A^{-1}$ satisfies $AA^{-1} = A^{-1}A = I$. For a $2 \times 2$ matrix with $ad - bc \ne 0$,

$$ \begin{pmatrix} a & b\\ c & d\end{pmatrix}^{-1} = \frac{1}{ad - bc}\begin{pmatrix} d & -b\\ -c & a\end{pmatrix}. $$ {#eq:inverse-2x2}

That is: swap the diagonal entries, change the sign of the other two, and divide by $ad - bc$. For example, $\begin{pmatrix} 1 & 2\\ 3 & 4\end{pmatrix}^{-1} = \frac{1}{-2}\begin{pmatrix} 4 & -2\\ -3 & 1\end{pmatrix} = \begin{pmatrix} -2 & 1\\ 1.5 & -0.5\end{pmatrix}$. Multiplying back gives $I$. If $ad - bc = 0$, the matrix has no inverse.

Some vocabulary for an $m \times n$ matrix $A$:

- The **column space** $\operatorname{col}(A)$ is the set of all $A\mathbf x$: every combination of the columns.
- The **null space** $\operatorname{null}(A)$ is the set of all $\mathbf x$ with $A\mathbf x = \mathbf 0$.
- Vectors are **linearly independent** if no combination of them with weights not all zero gives $\mathbf 0$. The columns of $A$ are independent exactly when $\operatorname{null}(A) = \{\mathbf 0\}$.
- The **rank** is the number of independent columns, which is also the number of independent rows.

::: {.callout .note title="Rank–nullity"}
For an $m \times n$ matrix, $\operatorname{rank}(A) + \dim\operatorname{null}(A) = n$.
:::

**Finding the rank and null space by row reduction.** Row operations (add a multiple of one row to another, swap two rows, multiply a row by a nonzero number) do not change the null space or the rank. Reduce until each nonzero row starts further right than the one above. Take

$$ A = \begin{pmatrix} 1 & 2 & 1\\ 2 & 4 & 3\\ 3 & 6 & 4\end{pmatrix}. $$

Subtract $2\times$ row 1 from row 2, and $3\times$ row 1 from row 3. Both new rows are $(0, 0, 1)$. Then subtract the new row 2 from the new row 3:

$$ \begin{pmatrix} 1 & 2 & 1\\ 0 & 0 & 1\\ 0 & 0 & 0\end{pmatrix}. $$

The first nonzero entry of each nonzero row is a **pivot**. There are two pivots (in columns 1 and 3), so the rank is $2$. Column 2 has no pivot, so $x_2$ is free: set $x_2 = s$. Row 2 says $x_3 = 0$, and row 1 says $x_1 + 2s + x_3 = 0$, so $x_1 = -2s$. Every null vector is $s(-2, 1, 0)$, so $(-2, 1, 0)$ is a basis of the null space, and $\operatorname{rank} + \dim\operatorname{null} = 2 + 1 = 3 = n$.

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

$$ \begin{aligned} \|\mathbf x\|_1 &= \sum_i |x_i|, \\ \|\mathbf x\|_2 &= \Big(\sum_i x_i^2\Big)^{1/2}, \\ \|\mathbf x\|_\infty &= \max_i |x_i|. \end{aligned} $$ {#eq:vector-norms}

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

<details class="proof"><summary>Proof</summary>

Write $\mathbf r = \mathbf b - A\hat{\mathbf x}$ with $A^{\mathsf T}\mathbf r = \mathbf 0$. For any $\mathbf x$, $\mathbf b - A\mathbf x = \mathbf r + A(\hat{\mathbf x} - \mathbf x)$, and the two parts are orthogonal, so by Pythagoras $\|\mathbf b - A\mathbf x\|^2 = \|\mathbf r\|^2 + \|A(\hat{\mathbf x} - \mathbf x)\|^2 \ge \|\mathbf r\|^2$. Equality holds exactly when $A(\hat{\mathbf x} - \mathbf x) = \mathbf 0$, so the minimizer is unique exactly when the null space of $A$ is $\{\mathbf 0\}$. In that case $A^{\mathsf T}A$ is invertible: if $A^{\mathsf T}A\mathbf z = \mathbf 0$, then $\|A\mathbf z\|^2 = \mathbf z^{\mathsf T}A^{\mathsf T}A\mathbf z = 0$, so $\mathbf z = \mathbf 0$. (A solution of the normal equation always exists, since $A^{\mathsf T}\mathbf b$ lies in the column space of $A^{\mathsf T}A$.)

</details>

The simplest case is one column, $A = \mathbf a$. The normal equation $(\mathbf a^{\mathsf T}\mathbf a)\,\hat x = \mathbf a^{\mathsf T}\mathbf b$ is one equation for one number, so $\hat x = \mathbf a^{\mathsf T}\mathbf b/\mathbf a^{\mathsf T}\mathbf a$, and the projection of $\mathbf b$ onto the line through $\mathbf a$ is $\dfrac{\mathbf a^{\mathsf T}\mathbf b}{\mathbf a^{\mathsf T}\mathbf a}\,\mathbf a$. For $\mathbf a = (1, 1)$ and $\mathbf b = (2, 0)$ it is $\tfrac22(1, 1) = (1, 1)$, and the residual $(1, -1)$ is orthogonal to $\mathbf a$.

The normal equation explains the warning in [Chapter 6](06-eigen.html): forming $A^{\mathsf T}A$ squares the condition number, $\kappa_2(A^{\mathsf T}A) = \kappa_2(A)^2$. QR solves the same problem through the projection, without squaring it.

## Determinants {#determinants}

The determinant of a square matrix is the factor by which it scales volume, with a sign for orientation. For $2 \times 2$ and $3 \times 3$ matrices, compute it by hand as follows. For $2 \times 2$,

$$ \det\begin{pmatrix} a & b\\ c & d\end{pmatrix} = ad - bc. $$ {#eq:det-2x2}

For example, $\det\begin{pmatrix} 1 & 2\\ 3 & 4\end{pmatrix} = 1\cdot4 - 2\cdot3 = -2$.

For $3 \times 3$, expand along the first row. Each entry $a_{1j}$ multiplies the $2 \times 2$ determinant that is left after deleting row 1 and column $j$, and the signs alternate $+, -, +$:

$$ \begin{aligned} \det A = {}&a_{11}\det\begin{pmatrix} a_{22} & a_{23}\\ a_{32} & a_{33}\end{pmatrix} - a_{12}\det\begin{pmatrix} a_{21} & a_{23}\\ a_{31} & a_{33}\end{pmatrix} \\ &+ a_{13}\det\begin{pmatrix} a_{21} & a_{22}\\ a_{31} & a_{32}\end{pmatrix}. \end{aligned} $$ {#eq:det-3x3}

For example,

$$ \det\begin{pmatrix} 2 & 1 & 0\\ 1 & 3 & 1\\ 0 & 1 & 2\end{pmatrix} = 2(3\cdot2 - 1\cdot1) - 1(1\cdot2 - 1\cdot0) + 0 = 10 - 2 = 8. $$

This is the **cofactor expansion**. Any row or column works, with the sign at position $(i, j)$ equal to $(-1)^{i+j}$, so a row or column with many zeros saves work.

The properties used in this course:

- $\det(AB) = \det A\,\det B$, and $\det A^{\mathsf T} = \det A$.
- The determinant of a triangular matrix is the product of its diagonal. So with $PA = LU$, $\det A = \pm\prod u_{ii}$, which is how software computes it, in $O(n^3)$ operations. The cofactor formula takes $O(n!)$.
- Exchanging two rows changes the sign. Adding a multiple of one row to another changes nothing.
- $\det A$ is the product of the eigenvalues, and the trace $\sum a_{ii}$ is their sum.
- The Jacobian determinant is the local volume factor of a change of variables ([[eq:change-of-variables]]).

The determinant is rarely the right tool numerically. $\det(0.1 I_{100}) = 10^{-100}$ for a perfectly conditioned matrix, and determinants of large matrices overflow or underflow easily.

## Complex numbers {#complex}

Eigenvalues of a real matrix can be complex ([below](#eigen)), and so can the roots of the polynomials that decide whether a numerical method for differential equations is stable. This section reviews everything about complex numbers that the course uses.

**The number $i$.** The equation $x^2 = -1$ has no real solution. We add a new number $i$ with

$$ i^2 = -1. $$

A **complex number** is $z = a + bi$ with $a$ and $b$ real. The real number $a = \operatorname{Re} z$ is its **real part**, and $b = \operatorname{Im} z$ is its **imaginary part** (a real number too). Real numbers are the complex numbers with $b = 0$.

**Arithmetic.** Add parts separately, and multiply out as with any binomial, then replace $i^2$ by $-1$. With $z = 3 + 4i$ and $w = 1 - 2i$:

$$ z + w = 4 + 2i, \qquad zw = 3 - 6i + 4i - 8i^2 = 3 - 2i + 8 = 11 - 2i. $$

**Conjugate and modulus.** The **conjugate** of $z = a + bi$ is $\bar z = a - bi$. The **modulus** (size) is $|z| = \sqrt{a^2 + b^2}$. They are linked by

$$ z\bar z = (a + bi)(a - bi) = a^2 - b^2i^2 = a^2 + b^2 = |z|^2. $$ {#eq:modulus}

For $z = 3 + 4i$: $\bar z = 3 - 4i$, $z\bar z = 9 + 16 = 25$, and $|z| = 5$. Another example used in [Chapter 8](08-odes.html): for a real number $h$, $|1 + ih| = \sqrt{1 + h^2}$, which is larger than $1$ unless $h = 0$. Since $a^2 \le a^2 + b^2$, the real part is never larger than the modulus: $\operatorname{Re} z \le |z|$.

**The complex plane.** Draw $z = a + bi$ as the point $(a, b)$, with the real part across and the imaginary part up. Then $|z|$ is the distance from $0$ to $z$, and $|z - c|$ is the distance from $z$ to $c$. So the set of $z$ with $|z - c| \le r$ is a **disk** of radius $r$ centered at $c$. For example, $|1 + z| = |z - (-1)|$, so the set $|1 + z| \le 1$ is the disk of radius $1$ centered at $-1$. It touches $0$ and reaches left to $-2$. Gershgorin's theorem ([below](#iterations)) and the stability regions of Chapter 8 are drawn with disks like this.

Distances in the plane obey the **triangle inequality**

$$ |z + w| \le |z| + |w|. $$

Going from $0$ to $z + w$ directly is no longer than going to $z$ first and then moving by $w$. For $z = 3 + 4i$ and $w = 1 - 2i$, $|z + w| = |4 + 2i| = \sqrt{20} \approx 4.47$, while $|z| + |w| = 5 + \sqrt5 \approx 7.24$.

**Complex roots of a quadratic.** The quadratic formula still works when the discriminant is negative, using $\sqrt{-d} = i\sqrt d$ for $d > 0$. The roots then come as a conjugate pair $\alpha \pm i\beta$. For example,

$$ \mu^2 + 2\mu + 5 = 0 \quad\Longrightarrow\quad \mu = \frac{-2 \pm \sqrt{4 - 20}}{2} = \frac{-2 \pm 4i}{2} = -1 \pm 2i. $$

Check: $(-1 + 2i)^2 = 1 - 4i - 4 = -3 - 4i$, and $-3 - 4i + 2(-1 + 2i) + 5 = 0$.

### Complex eigenvalues of a $2 \times 2$ matrix {#complex-pair}

If $\lambda_1$ and $\lambda_2$ are the eigenvalues of a $2 \times 2$ matrix $A$, the characteristic polynomial is $\lambda^2 - \tau\lambda + \delta = (\lambda - \lambda_1)(\lambda - \lambda_2)$. Matching coefficients gives

$$ \operatorname{tr}A = \tau = \lambda_1 + \lambda_2, \qquad \det A = \delta = \lambda_1\lambda_2. $$

For a complex pair $\alpha \pm i\beta$, this says $\tau = 2\alpha$ and $\delta = (\alpha + i\beta)(\alpha - i\beta) = \alpha^2 + \beta^2 = |\lambda|^2$. For example, $A = \begin{pmatrix} -1 & 2\\ -2 & -1\end{pmatrix}$ has $\tau = -2$ and $\delta = 1 + 4 = 5$, so its characteristic polynomial is $\lambda^2 + 2\lambda + 5$, and its eigenvalues are $-1 \pm 2i$ from the example above.

### Euler's formula {#euler}

The Taylor series of $e^x$, $\cos x$ and $\sin x$ ([Appendix A.1](A-calculus.html#series)) are

$$ \begin{aligned} e^x &= 1 + x + \frac{x^2}{2!} + \frac{x^3}{3!} + \cdots, \\ \cos x &= 1 - \frac{x^2}{2!} + \frac{x^4}{4!} - \cdots, \\ \sin x &= x - \frac{x^3}{3!} + \frac{x^5}{5!} - \cdots. \end{aligned} $$

Put $x = i\theta$ into the series for $e^x$. The powers of $i$ repeat: $i^2 = -1$, $i^3 = -i$, $i^4 = 1$. So

$$ e^{i\theta} = 1 + i\theta - \frac{\theta^2}{2!} - i\frac{\theta^3}{3!} + \frac{\theta^4}{4!} + \cdots. $$

The terms without $i$ are the series for $\cos\theta$, and the terms with $i$ are $i$ times the series for $\sin\theta$. This is **Euler's formula**, which we take as the definition of $e^{i\theta}$:

$$ e^{i\theta} = \cos\theta + i\sin\theta. $$ {#eq:euler-formula}

Its modulus is $|e^{i\theta}| = \sqrt{\cos^2\theta + \sin^2\theta} = 1$, so $e^{i\theta}$ is the point at angle $\theta$ on the unit circle. The usual rule $e^{u + v} = e^ue^v$ still holds for complex numbers, so for real $t$

$$ \begin{gathered} e^{(\alpha + i\beta)t} = e^{\alpha t}e^{i\beta t} = e^{\alpha t}(\cos\beta t + i\sin\beta t), \\ |e^{(\alpha + i\beta)t}| = e^{\alpha t}. \end{gathered} $$ {#eq:complex-exponential}

Read this as a point going around a circle while the radius changes. The factor $\cos\beta t + i\sin\beta t$ returns to the same value each time $\beta t$ grows by $2\pi$, so it oscillates with **period $2\pi/\beta$**. The size $e^{\alpha t}$ **decays** to $0$ if $\alpha < 0$, **grows** without bound if $\alpha > 0$, and stays at $1$ if $\alpha = 0$. For the roots $-1 \pm 2i$ above, $e^{(-1 + 2i)t} = e^{-t}(\cos 2t + i\sin 2t)$ oscillates with period $\pi$ and decays like $e^{-t}$. This is how complex eigenvalues produce damped or growing oscillations in Chapters 8 and 9. Only the real part $\alpha$ decides growth or decay; the imaginary part $\beta$ sets the rate of oscillation.

Python writes $i$ as `1j`.

```{.python .live}
z = 3 + 4j                  # or complex(3, 4)
w = 1 - 2j
print(z.real, z.imag)       # 3.0 4.0
print(z + w, z * w)         # (4+2j) (11-2j)
print(z.conjugate(), abs(z))  # (3-4j) 5.0
print(abs(1 + 2j))          # |1 + ih| with h = 2: sqrt(5) = 2.236...
print(abs(np.exp((-1 + 2j) * 1.3)), np.exp(-1.3))  # |e^{(a+ib)t}| = e^{at}
```

## Eigenvalues and diagonalization {#eigen}

A number $\lambda$ and a vector $\mathbf v \ne \mathbf 0$ with $A\mathbf v = \lambda\mathbf v$ are an **eigenvalue** and an **eigenvector**. The eigenvalues are the roots of the **characteristic polynomial** $\det(A - \lambda I)$, which has degree $n$. So an $n \times n$ matrix has exactly $n$ eigenvalues counted with multiplicity, possibly complex even when $A$ is real. The rotation $\begin{pmatrix} 0 & -1\\ 1 & 0\end{pmatrix}$ has eigenvalues $\pm i$: no real vector keeps its direction. ([Complex numbers](#complex) are reviewed above.)

**Finding eigenvalues and eigenvectors by hand.** Take $A = \begin{pmatrix} 2 & 1\\ 1 & 2\end{pmatrix}$. The characteristic polynomial is

$$ \det\begin{pmatrix} 2 - \lambda & 1\\ 1 & 2 - \lambda\end{pmatrix} = (2 - \lambda)^2 - 1 = \lambda^2 - 4\lambda + 3 = (\lambda - 3)(\lambda - 1), $$

so the eigenvalues are $3$ and $1$. For each one, solve $(A - \lambda I)\mathbf v = \mathbf 0$. For $\lambda = 3$, $A - 3I = \begin{pmatrix} -1 & 1\\ 1 & -1\end{pmatrix}$, and both rows say $v_1 = v_2$, so $\mathbf v = (1, 1)$. For $\lambda = 1$, $A - I = \begin{pmatrix} 1 & 1\\ 1 & 1\end{pmatrix}$ says $v_1 = -v_2$, so $\mathbf v = (1, -1)$. Check: $A(1, 1) = (3, 3)$ and $A(1, -1) = (1, -1)$. Any nonzero multiple of an eigenvector is also an eigenvector. Because $\lambda$ was chosen to make $A - \lambda I$ singular, the two rows of a $2 \times 2$ matrix $A - \lambda I$ always give the same condition, as here.

**Triangular matrices.** If $A$ is triangular (all zeros below the diagonal, or all zeros above it), then so is $A - \lambda I$, and its determinant is the product of its diagonal entries: $\det(A - \lambda I) = (a_{11} - \lambda)(a_{22} - \lambda)\cdots(a_{nn} - \lambda)$. So **the eigenvalues of a triangular matrix are its diagonal entries**. For example, $\begin{pmatrix} 2 & 5\\ 0 & 3\end{pmatrix}$ has $\det(A - \lambda I) = (2 - \lambda)(3 - \lambda) - 5\cdot0$, so its eigenvalues are $2$ and $3$.

For a $2 \times 2$ matrix, with $\tau = \operatorname{tr}A$ and $\delta = \det A$,

$$ \lambda = \frac{\tau \pm \sqrt{\tau^2 - 4\delta}}{2}. $$ {#eq:eig-2x2}

When $\tau^2 - 4\delta < 0$, the eigenvalues are a complex pair $\alpha \pm i\beta$ with $\tau = 2\alpha$ and $\delta = \alpha^2 + \beta^2$ ([see above](#complex-pair)). [Appendix A.4](D-odes.html#stability) classifies equilibria of differential equations with this formula.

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

**Where it comes from.** $A^{\mathsf T}A$ is symmetric and positive semidefinite, so by the spectral theorem it has orthonormal eigenvectors $\mathbf v_i$ with eigenvalues $\sigma_i^2 \ge 0$. For $\sigma_i > 0$, the vectors $\mathbf u_i = A\mathbf v_i/\sigma_i$ turn out to be orthonormal too, and $A\mathbf v_i = \sigma_i\mathbf u_i$. (Forming $A^{\mathsf T}A$ helps to understand the SVD, but it is not how to compute it. [The least squares section](#orthogonal) explains why.)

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
| symmetric $A$ | the singular values are the sizes $\lvert\lambda_i\rvert$ of the eigenvalues; e.g. $\begin{pmatrix} 1 & 2\\ 2 & 1\end{pmatrix}$ has eigenvalues $3, -1$ and singular values $3, 1$ |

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

<details class="proof"><summary>Proof sketch</summary>

The error obeys $\mathbf e_{k+1} = M\mathbf e_k$, so $\mathbf e_k = M^k\mathbf e_0$. If $M$ is diagonalizable, $M^k = V\Lambda^kV^{-1}$ tends to zero exactly when every $|\lambda_i| < 1$. For a defective $M$, the powers carry extra factors like the $k$ in [[eq:defective]], but $k^j|\lambda|^k$ still tends to zero when $|\lambda| < 1$. For the norm bound: if $M\mathbf v = \lambda\mathbf v$, then $|\lambda|\,\|\mathbf v\| = \|M\mathbf v\| \le \|M\|\,\|\mathbf v\|$.

</details>

The Jacobi error [[eq:jacobi-error]] of Chapter 5 is such an iteration. Asymptotically, the error shrinks by the factor $\rho(M)$ per step, so reducing it by $10^{-d}$ takes about $d/(-\log_{10}\rho)$ steps. A spectral radius of $0.99$ needs about $230$ steps per factor of $10$.

::: {.callout .note title="Gershgorin's theorem"}
Every eigenvalue of an $n \times n$ matrix $A$ lies in at least one of the disks in the complex plane
$$ |z - a_{ii}| \le \sum_{j \ne i} |a_{ij}|, \qquad i = 1, \ldots, n. $$
:::

<details class="proof"><summary>Proof</summary>

Let $A\mathbf v = \lambda\mathbf v$ and choose $i$ with $|v_i|$ largest. Row $i$ gives $(\lambda - a_{ii})v_i = \sum_{j\ne i} a_{ij}v_j$, so $|\lambda - a_{ii}| \le \sum_{j \ne i}|a_{ij}|\,|v_j|/|v_i| \le \sum_{j\ne i}|a_{ij}|$.

</details>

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

**3.** Without computing eigenvalues, show that $A = \begin{pmatrix} 4 & 1 & 0\\ 1 & 5 & 2\\ 0 & 2 & 6\end{pmatrix}$ is positive definite. (Hint: use Gershgorin disks, [above](#iterations).)

<details><summary>Answer</summary>

It is symmetric, so its eigenvalues are real. Its Gershgorin disks are $[3, 5]$, $[2, 8]$ and $[4, 8]$, all to the right of $0$. So every eigenvalue is positive. (A Cholesky factorization succeeding is another proof.)
</details>

**4.** A matrix has singular values $10$, $1$ and $10^{-9}$. What are its 2-norm, its condition number, and its numerical rank with tolerance $10^{-8}$? What is the error of the best rank-2 approximation?

<details><summary>Answer</summary>

$\|A\|_2 = 10$, $\kappa_2 = 10^{10}$, the numerical rank is $2$, and $\|A - A_2\|_2 = 10^{-9}$.
</details>

**5. (Chemistry.)** Balance the combustion of propane, $x_1\,\mathrm{C_3H_8} + x_2\,\mathrm{O_2} \to x_3\,\mathrm{CO_2} + x_4\,\mathrm{H_2O}$.

(a) Write the conservation of carbon, hydrogen and oxygen as $A\mathbf x = \mathbf 0$ with a $3 \times 4$ matrix $A$.

(b) Find the rank of $A$.

(c) Using (b), find the dimension of the null space of $A$.

(d) What does the dimension from (c) mean chemically?

(e) Find the smallest balanced equation in whole numbers.

<details><summary>Answer</summary>

(a) Count atoms, moving the products to the left side with a minus sign. Carbon: $3x_1 - x_3 = 0$. Hydrogen: $8x_1 - 2x_4 = 0$. Oxygen: $2x_2 - 2x_3 - x_4 = 0$. So
$$ A = \begin{pmatrix} 3 & 0 & -1 & 0\\ 8 & 0 & 0 & -2\\ 0 & 2 & -2 & -1\end{pmatrix}. $$

(b) The last three columns form the $3 \times 3$ matrix $\begin{pmatrix} 0 & -1 & 0\\ 0 & 0 & -2\\ 2 & -2 & -1\end{pmatrix}$. Expanding along its first column, its determinant is $2\big((-1)(-2) - 0\cdot 0\big) = 4 \ne 0$, so these columns are independent. A $3 \times 4$ matrix has rank at most $3$, so the rank is $3$.

(c) By rank–nullity, the null space has dimension $4 - 3 = 1$.

(d) Every balanced equation is a multiple of one: the reaction is balanced up to a common factor.

(e) Set $x_1 = 1$: then $x_3 = 3$, $x_4 = 4$, and $2x_2 = 6 + 4$, so $x_2 = 5$. The equation is $\mathrm{C_3H_8} + 5\,\mathrm{O_2} \to 3\,\mathrm{CO_2} + 4\,\mathrm{H_2O}$.
</details>

**6. (Engineering.)** Three equal masses hang in a vertical line between a fixed ceiling and a fixed floor, joined by four springs of stiffness $k = 100$ N/m. A load $\mathbf f$ (in N) moves the masses by $\mathbf u$ (in m), where $K\mathbf u = \mathbf f$ and
$$ K = k\begin{pmatrix} 2 & -1 & 0\\ -1 & 2 & -1\\ 0 & -1 & 2\end{pmatrix}. $$

(a) Show that $K$ is positive definite without computing its eigenvalues. (Hint: verify the identity $\mathbf u^{\mathsf T}K\mathbf u = k\big(u_1^2 + (u_2 - u_1)^2 + (u_3 - u_2)^2 + u_3^2\big)$ by expanding both sides, then explain why the right side is positive for every $\mathbf u \ne \mathbf 0$.)

(b) Check that $K^{-1} = \dfrac{1}{4k}\begin{pmatrix} 3 & 2 & 1\\ 2 & 4 & 2\\ 1 & 2 & 3\end{pmatrix}$.

(c) Using $K^{-1}$ from (b), find $\mathbf u$ for $\mathbf f = (1, 1, 1)$.

(d) Compute $\kappa_\infty(K)$.

(e) The eigenvalues of $K/k$ are $2 - \sqrt2$, $2$ and $2 + \sqrt2$. Compute $\kappa_2(K)$.

<details><summary>Answer</summary>

(a) $K$ is symmetric, so its eigenvalues are real. Its Gershgorin intervals are $[100, 300]$, $[0, 400]$ and $[100, 300]$, which allow $0$, so Gershgorin alone is not enough. Use the quadratic form instead. Both sides of the identity expand to $k(2u_1^2 + 2u_2^2 + 2u_3^2 - 2u_1u_2 - 2u_2u_3)$, so $\mathbf u^{\mathsf T}K\mathbf u = k\big(u_1^2 + (u_2 - u_1)^2 + (u_3 - u_2)^2 + u_3^2\big)$, one term per spring. It is $\ge 0$, and it is $0$ only if $u_1 = 0$, $u_2 = u_1$, $u_3 = u_2$, that is, $\mathbf u = \mathbf 0$. So $K$ is positive definite. (A Cholesky factorization succeeding also proves it.)

(b) Multiply: for example, row 1 of $K/k$ times column 1 of $4kK^{-1}$ is $2\cdot 3 - 2 = 4$, and row 1 times column 2 is $2\cdot 2 - 4 = 0$. All nine entries of the product are $4$ on the diagonal and $0$ off it.

(c) $\mathbf u = \frac{1}{400}(6, 8, 6) = (0.015, 0.02, 0.015)$ m.

(d) $\lVert K\rVert_\infty = 4k = 400$, and $\lVert K^{-1}\rVert_\infty = 8/(4k) = 0.02$, so $\kappa_\infty = 8$.

(e) $K$ is symmetric positive definite, so its singular values are its eigenvalues and $\kappa_2 = \dfrac{2 + \sqrt2}{2 - \sqrt2} = 3 + 2\sqrt2 \approx 5.83$.
</details>

**7. (Geology.)** Rubidium-87 decays to strontium-87 with decay constant $\lambda_{\mathrm{Rb}} = 1.42\times10^{-11}$ per year (the conventional value, adopted in 1977 by Steiger and Jäger). Minerals that formed together a time $t$ ago satisfy the **isochron** relation
$$ \frac{^{87}\mathrm{Sr}}{^{86}\mathrm{Sr}} = \Big(\frac{^{87}\mathrm{Sr}}{^{86}\mathrm{Sr}}\Big)_0 + \big(e^{\lambda_{\mathrm{Rb}} t} - 1\big)\,\frac{^{87}\mathrm{Rb}}{^{86}\mathrm{Sr}}, $$
a straight line in the measured ratios. Three minerals from one rock give the hypothetical data $^{87}\mathrm{Rb}/^{86}\mathrm{Sr} = 1, 2, 3$ and $^{87}\mathrm{Sr}/^{86}\mathrm{Sr} = 0.710, 0.721, 0.730$.

(a) Write the least-squares problem for the intercept $c_0$ and slope $c_1$ as $A\mathbf c \approx \mathbf b$.

(b) Solve the normal equations for the problem in (a).

(c) Using the fit from (b), compute the residual.

(d) Check that the residual from (c) is orthogonal to the columns of $A$.

(e) Using the slope from (b), find the age of the rock. (Use $\ln 1.01 \approx 0.00995$.)

<details><summary>Answer</summary>

(a) $A = \begin{pmatrix} 1 & 1\\ 1 & 2\\ 1 & 3\end{pmatrix}$ and $\mathbf b = (0.710, 0.721, 0.730)$.

(b) The normal equations $A^{\mathsf T}A\mathbf c = A^{\mathsf T}\mathbf b$ are $3c_0 + 6c_1 = 2.161$ and $6c_0 + 14c_1 = 4.342$. Subtracting twice the first from the second gives $2c_1 = 0.020$, so $c_1 = 0.010$ and $c_0 = (2.161 - 0.060)/3 \approx 0.70033$.

(c) $A\mathbf c = (0.71033, 0.72033, 0.73033)$, so $\mathbf r = \mathbf b - A\mathbf c \approx (-0.00033, 0.00067, -0.00033)$, exactly $\tfrac{1}{3000}(-1, 2, -1)$.

(d) $\mathbf a_1^{\mathsf T}\mathbf r = (-1 + 2 - 1)/3000 = 0$ and $\mathbf a_2^{\mathsf T}\mathbf r = (-1 + 4 - 3)/3000 = 0$.

(e) $e^{\lambda_{\mathrm{Rb}} t} - 1 = c_1 = 0.010$, so $t = \ln(1.010)/(1.42\times10^{-11}) \approx 7.0\times10^8$ years, about $700$ million years. (The value recommended in 2015 by IUPAC and IUGS (Villa et al.), $1.3972\times10^{-11}$ per year, makes it about $1.6\%$ older.)
</details>

**8. (Neuroscience.)** A discrete-time linear model tracks the firing rates $\mathbf x = (x_E, x_I)$ of an excitatory and an inhibitory population. It updates them by $\mathbf x_{k+1} = W\mathbf x_k + \mathbf c$, with the hypothetical values
$$ W = \begin{pmatrix} 0.5 & -0.4\\ 0.6 & 0.1\end{pmatrix}, \qquad \mathbf c = \begin{pmatrix} 1\\ 0.5\end{pmatrix}. $$

(Use $\sqrt{0.29} \approx 0.539$ and $\log_{10}0.539 \approx -0.269$.)

(a) Use a matrix norm to show that the iteration converges from every start.

(b) Find the eigenvalues of $W$ from its trace and determinant. (The eigenvalues are complex.)

(c) Find the spectral radius of $W$. (For $\lvert\lambda\rvert^2 = \lambda\bar\lambda$, see [complex numbers](#complex-pair).)

(d) Using (b), will the rates approach their limit monotonically or with oscillations?

(e) Find the limit $\mathbf x^*$.

(f) About how many steps reduce the error by a factor of $10$?

<details><summary>Answer</summary>

(a) $\lVert W\rVert_\infty = \max(0.5 + 0.4,\ 0.6 + 0.1) = 0.9 < 1$, so $\rho(W) < 1$, and the iteration converges from every start.

(b) $\tau = 0.6$ and $\delta = 0.05 + 0.24 = 0.29$. Since $\tau^2 - 4\delta = 0.36 - 1.16 = -0.8 < 0$, the eigenvalues are complex: $\lambda = 0.3 \pm i\sqrt{0.2} \approx 0.3 \pm 0.447i$.

(c) For a complex pair, $\lvert\lambda\rvert^2 = \lambda\bar\lambda = \delta$, so $\rho(W) = \sqrt{0.29} \approx 0.539$.

(d) A complex pair rotates the error a bit each step, so the rates overshoot and approach the limit with damped oscillations.

(e) $\mathbf x^* = W\mathbf x^* + \mathbf c$, so $(I - W)\mathbf x^* = \mathbf c$ with $I - W = \begin{pmatrix} 0.5 & 0.4\\ -0.6 & 0.9\end{pmatrix}$ and $\det(I - W) = 0.45 + 0.24 = 0.69$. Then $\mathbf x^* = \dfrac{1}{0.69}\begin{pmatrix} 0.9 & -0.4\\ 0.6 & 0.5\end{pmatrix}\begin{pmatrix} 1\\ 0.5\end{pmatrix} = \dfrac{1}{0.69}\begin{pmatrix} 0.7\\ 0.85\end{pmatrix} \approx \begin{pmatrix} 1.014\\ 1.232\end{pmatrix}$.

(f) $1/0.269 \approx 3.7$, so about $4$ steps per factor of $10$.
</details>

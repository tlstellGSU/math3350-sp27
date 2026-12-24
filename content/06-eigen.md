---
title: "Eigenvalues, QR and the SVD"
---

::: {.callout .objectives title="Learning objectives"}
- Explain what eigenvalues say about repeated or long-term behavior.
- Compute the largest eigenvalue with the power method, and predict how fast it converges.
- Use QR and the SVD to solve least-squares problems reliably.
- Reduce data with the SVD, and decide how many components to keep.
:::

::: {.callout .prereq title="What you need"}
- Eigenvalues as roots of $\det(A - \lambda I)$, the $2 \times 2$ formula, eigenvectors by hand, and diagonalization ([Appendix A.3](C-linear-algebra.html#eigen)).
- Complex numbers, for eigenvalues that are not real: modulus and the complex plane ([Appendix A.3](C-linear-algebra.html#complex)).
- Symmetric matrices and the Rayleigh quotient ([Appendix A.3](C-linear-algebra.html#spectral)).
- Orthogonal matrices, projections, and least squares by the normal equations ([Appendix A.3](C-linear-algebra.html#orthogonal), [Chapter 3](03-fitting.html#least-squares)).
- Vector and matrix norms, with $\|A\|_2 = \sigma_1$ ([Appendix A.3](C-linear-algebra.html#norms)).
- LU factorization and the condition number ([Chapter 5](05-linear.html#lu), [conditioning](05-linear.html#conditioning)).

If any of these is unfamiliar, read that section first. [Appendix C.1](M-readiness.html) has a short self-check.
:::

::: {.callout .frame title="The question: which patterns dominate a system?"}
| | |
|:--|:---------------|
| **Model-driven** | Eigenvectors of a model's matrix: vibration modes and long-run behavior |
| **Data-driven** | Singular vectors of a data matrix: the patterns that explain most of the variation |
| **Verification** | Residual $\|A\mathbf v - \lambda\mathbf v\|$, orthogonality, and known ground truth |
:::

::: {.callout .plan title="One week"}
1. Eigenvalues: vibrations, the power method and Markov chains
2. QR, the SVD and principal components
:::

## Eigenvalues and eigenvectors

A nonzero vector $\mathbf v$ is an **eigenvector** of a square matrix $A$ if $A$ only stretches it: $A\mathbf v = \lambda \mathbf v$. The factor $\lambda$ is the **eigenvalue**.

If $A$ has $n$ independent eigenvectors, write a starting vector as $\mathbf x = \sum c_i \mathbf v_i$. Applying $A$ repeatedly gives

$$ A^k \mathbf x = \sum_i c_i \lambda_i^k\, \mathbf v_i. $$ {#eq:powers}

For large $k$, the term with the largest $|\lambda_i|$ wins. Eigenvalues tell you the long-term behavior without running the simulation.

```{.python .live .setup}
import numpy as np
import matplotlib.pyplot as plt
import scipy.linalg as sla
```

```{.python .live}
A = np.array([[2.0, 1.0], [1.0, 3.0]])
angles = np.linspace(0, 2 * np.pi, 200)
circle = np.array([np.cos(angles), np.sin(angles)])
image = A @ circle
lam, V = np.linalg.eigh(A)

plt.figure(figsize=(5, 5))
plt.plot(*circle, label="unit circle"); plt.plot(*image, label="after applying A")
for l, v in zip(lam, V.T):
    plt.plot([0, l * v[0]], [0, l * v[1]], "o-", label=f"eigenvalue {l:.3f}")
plt.axis("equal"); plt.legend(loc="lower right"); plt.tight_layout(); plt.show()
print("residuals:", [float(np.linalg.norm(A @ v - l * v)) for l, v in zip(lam, V.T)])
```

For a **symmetric** matrix, the eigenvalues are real and the eigenvectors can be chosen perpendicular, so use `eigh`. For other matrices use `eig`, and expect that complex numbers may appear.

**By hand.** The eigenvalues of a $2 \times 2$ matrix solve $\det(A - \lambda I) = 0$. For the matrix above,

$$ (2 - \lambda)(3 - \lambda) - 1 = \lambda^2 - 5\lambda + 5 = 0, \qquad \lambda = \frac{5 \pm \sqrt5}{2} \approx 3.618,\ 1.382. $$

Two quick checks work for any size: the eigenvalues add up to the trace ($2 + 3 = 5$) and multiply to the determinant ($5$).

**Why symmetric matrices are special.** Let $A\mathbf v = \lambda\mathbf v$ and $A\mathbf w = \mu\mathbf w$ with $A = A^{\mathsf T}$. Then $\lambda\,\mathbf v^{\mathsf T}\mathbf w = (A\mathbf v)^{\mathsf T}\mathbf w = \mathbf v^{\mathsf T}(A\mathbf w) = \mu\,\mathbf v^{\mathsf T}\mathbf w$. If $\lambda \ne \mu$, the only possibility is $\mathbf v^{\mathsf T}\mathbf w = 0$. With an orthonormal set of eigenvectors in the columns of $V$,

$$ A = V\Lambda V^{\mathsf T}, \qquad \Lambda = \operatorname{diag}(\lambda_1, \ldots, \lambda_n). $$ {#eq:spectral}

The argument above assumes distinct eigenvalues. The full statement needs no such assumption:

::: {.theorem #thm:ch6-spectral title="Spectral theorem for real symmetric matrices"}
Let $A$ be a real symmetric $n \times n$ matrix. Then every eigenvalue of $A$ is real, and $A$ has $n$ orthonormal real eigenvectors. That is, $A = V\Lambda V^{\mathsf T}$ as in [[eq:spectral]], with $V^{\mathsf T}V = I$ and $\Lambda$ real and diagonal.
:::

<details class="proof"><summary>Proof</summary>

*Real eigenvalues.* Let $A\mathbf v = \lambda\mathbf v$ with $\mathbf v \ne \mathbf 0$, possibly complex, and let $\bar{\mathbf v}$ be its complex conjugate. Then $\bar{\mathbf v}^{\mathsf T}A\mathbf v = \lambda\,\bar{\mathbf v}^{\mathsf T}\mathbf v = \lambda\sum_i|v_i|^2$. The number $\bar{\mathbf v}^{\mathsf T}A\mathbf v$ is real: its conjugate is $\mathbf v^{\mathsf T}A\bar{\mathbf v}$, which equals its own transpose $\bar{\mathbf v}^{\mathsf T}A^{\mathsf T}\mathbf v = \bar{\mathbf v}^{\mathsf T}A\mathbf v$. Since $\sum_i|v_i|^2 > 0$, $\lambda$ is real. Then $A - \lambda I$ is a real singular matrix, so it has a real null vector: a real eigenvector.

*Orthonormal eigenvectors, by induction on $n$.* For $n = 1$ there is nothing to prove. The characteristic polynomial has a root, so $A$ has an eigenvalue $\lambda_1$, real by the first part, with a real unit eigenvector $\mathbf q_1$. Complete $\mathbf q_1$ to an orthogonal matrix $Q = (\mathbf q_1\ Q_2)$, by Gram–Schmidt. Then $Q_2^{\mathsf T}A\mathbf q_1 = \lambda_1Q_2^{\mathsf T}\mathbf q_1 = \mathbf 0$, and by symmetry
$$ Q^{\mathsf T}AQ = \begin{pmatrix} \lambda_1 & \mathbf 0^{\mathsf T}\\ \mathbf 0 & B\end{pmatrix}, \qquad B = Q_2^{\mathsf T}AQ_2. $$
$B$ is real symmetric of size $n - 1$, so by induction $B = W\Lambda'W^{\mathsf T}$ with $W$ orthogonal. Then $V = Q\begin{pmatrix} 1 & \mathbf 0^{\mathsf T}\\ \mathbf 0 & W\end{pmatrix}$ is orthogonal and $V^{\mathsf T}AV = \operatorname{diag}(\lambda_1, \Lambda')$.

</details>

A second theorem locates eigenvalues of any square matrix without computing them.

::: {.theorem #thm:ch6-gershgorin title="Gershgorin's circle theorem"}
Let $A$ be an $n \times n$ matrix, real or complex, and let $r_i = \sum_{j \ne i}|a_{ij}|$. Every eigenvalue of $A$ lies in at least one of the disks $|z - a_{ii}| \le r_i$, $i = 1, \ldots, n$, in the complex plane. The same is true with the column sums $\sum_{i \ne j}|a_{ij}|$ in place of the row sums.
:::

<details class="proof"><summary>Proof</summary>

Let $A\mathbf v = \lambda\mathbf v$ with $\mathbf v \ne \mathbf 0$, and choose $i$ with $|v_i|$ largest, so $|v_i| > 0$. Row $i$ of $A\mathbf v = \lambda\mathbf v$ gives $(\lambda - a_{ii})v_i = \sum_{j \ne i}a_{ij}v_j$. So $|\lambda - a_{ii}| \le \sum_{j \ne i}|a_{ij}|\,|v_j|/|v_i| \le r_i$. For the column version, apply this to $A^{\mathsf T}$, which has the same characteristic polynomial, $\det(A^{\mathsf T} - \lambda I) = \det(A - \lambda I)$, and so the same eigenvalues.

</details>

For $A = \begin{pmatrix} 2 & 1\\ 1 & 3\end{pmatrix}$, the disks are $|z - 2| \le 1$ and $|z - 3| \le 1$. The eigenvalues are real, by [[thm:ch6-spectral]], so they lie in $[1, 4]$. They are $1.382$ and $3.618$.

## Model-driven: how a structure vibrates {#modes}

Three equal masses on a line are joined to each other and to two walls by four equal springs. If $x_i$ is the displacement of mass $i$, each spring pulls with a force proportional to its stretch. Mass $i$ feels $k(x_{i+1} - x_i)$ from the right and $k(x_{i-1} - x_i)$ from the left.

![Three masses and four springs between two walls. The displacements $x_i$ are measured from rest.](fig:springs)

Newton's second law gives $m\ddot{\mathbf x} = -kK\mathbf x$ with

$$ K = \begin{pmatrix} 2 & -1 & 0\\ -1 & 2 & -1\\ 0 & -1 & 2 \end{pmatrix}. $$

Try $\mathbf x(t) = \mathbf v\cos(\omega t)$, a motion in which everything oscillates together. Then $\ddot{\mathbf x} = -\omega^2\mathbf x$, so

$$ K\mathbf v = \lambda\mathbf v, \qquad \lambda = \frac{m\omega^2}{k}, \qquad \omega = \sqrt{\lambda k/m}. $$ {#eq:modes}
 The eigenvectors are the **normal modes**, and the eigenvalues give the frequencies.

```{.python .live}
n = 3   #@ slider 2 12 1
K = 2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
lam, V = np.linalg.eigh(K)

plt.figure()
for j in range(min(3, n)):
    plt.plot(range(n + 2), np.concatenate([[0], V[:, j], [0]]), "o-", label=f"mode {j + 1}: $\\omega$ = {np.sqrt(lam[j]):.3f} $\\sqrt{{k/m}}$")
plt.axhline(0, color="gray", lw=0.6)
plt.xlabel("mass number (walls at the ends)"); plt.ylabel("displacement")
plt.legend(); plt.tight_layout(); plt.show()

exact = 2 - 2 * np.cos(np.arange(1, n + 1) * np.pi / (n + 1))
print("largest difference from the exact eigenvalues:", np.max(np.abs(lam - exact)))
```

Any motion of the system is a combination of these modes. $K$ is also the matrix of the rod in [Chapter 5](05-linear.html#sparse), up to the factor $1/h^2$.

**Where the exact eigenvalues come from.** Try $v_i = \sin(i\theta)$. The identity $\sin((i-1)\theta) + \sin((i+1)\theta) = 2\cos\theta\,\sin(i\theta)$ gives

$$ -v_{i-1} + 2v_i - v_{i+1} = (2 - 2\cos\theta)\,v_i. $$

The wall on the left needs $v_0 = 0$, which holds. The wall on the right needs $v_{n+1} = \sin((n+1)\theta) = 0$, so

$$ \theta_j = \frac{j\pi}{n+1}, \qquad \lambda_j = 2 - 2\cos\frac{j\pi}{n+1}, \qquad j = 1, \ldots, n. $$ {#eq:rod-eigenvalues}

For $n = 3$ the eigenvalues are $2 - \sqrt2$, $2$ and $2 + \sqrt2$. Check the first with $\mathbf v = (1, \sqrt2, 1)$: $K\mathbf v = (2 - \sqrt2,\ 2\sqrt2 - 2,\ 2 - \sqrt2) = (2 - \sqrt2)\,\mathbf v$.

## The power method {#power}

The formula for $A^k\mathbf x$ suggests an algorithm: multiply by $A$ over and over, and rescale each time so that the numbers stay reasonable. Suppose that $|\lambda_1| > |\lambda_2| \ge \cdots$, and that the start has some part along $\mathbf v_1$, so $c_1 \neq 0$. Factor $\lambda_1^k$ out of [[eq:powers]]:

$$ A^k\mathbf x = \lambda_1^k\left[c_1\mathbf v_1 + c_2\left(\frac{\lambda_2}{\lambda_1}\right)^{\!k}\mathbf v_2 + \cdots\right]. $$ {#eq:power-rate}

Everything after the first term dies out. The vector turns toward $\mathbf v_1$, and its error shrinks by a factor of about $|\lambda_2/\lambda_1|$ each step.

To estimate the eigenvalue from a vector $\mathbf x$, use the **Rayleigh quotient**

$$ \rho(\mathbf x) = \frac{\mathbf x^{\mathsf T}A\mathbf x}{\mathbf x^{\mathsf T}\mathbf x}. $$ {#eq:rayleigh}

(This $\rho(\mathbf x)$, a function of a vector, is not the spectral radius $\rho(M)$ of Chapter 5.)

It is the number $\rho$ that makes $\|A\mathbf x - \rho\mathbf x\|$ smallest. For a symmetric matrix its error is proportional to the *square* of the error in $\mathbf x$, so the eigenvalue converges twice as fast as the eigenvector.

::: {.theorem #thm:ch6-power title="Convergence of the power method"}
Let $A$ be a real $n \times n$ matrix with $n$ linearly independent eigenvectors $\mathbf v_1, \ldots, \mathbf v_n$, where $\|\mathbf v_1\|_2 = 1$, and with eigenvalues $|\lambda_1| > |\lambda_2| \ge \cdots \ge |\lambda_n|$. Let $\mathbf x_0 = \sum_i c_i\mathbf v_i$ be a real starting vector with $c_1 \ne 0$, and let $\mathbf x_k = A^k\mathbf x_0/\|A^k\mathbf x_0\|_2$. Then $\lambda_1$ is real, $\mathbf v_1$ can be chosen real, and there are signs $s_k = \pm1$ and a constant $C$, independent of $k$, such that for all large enough $k$
$$ \|s_k\mathbf x_k - \mathbf v_1\|_2 \le C\left|\frac{\lambda_2}{\lambda_1}\right|^k \qquad\text{and}\qquad |\rho(\mathbf x_k) - \lambda_1| \le C\left|\frac{\lambda_2}{\lambda_1}\right|^k. $$
If $A$ is also symmetric, then $|\rho(\mathbf x_k) - \lambda_1| \le C\,|\lambda_2/\lambda_1|^{2k}$.
:::

<details class="proof"><summary>Proof</summary>

*Real.* The nonreal eigenvalues of a real matrix come in conjugate pairs of equal size. Since $|\lambda_1|$ is strictly the largest, $\lambda_1$ is real, and $A - \lambda_1I$ has a real null vector. The other eigenvectors span the range of the real matrix $A - \lambda_1I$, so that span is closed under complex conjugation. Conjugating $\mathbf x_0 = c_1\mathbf v_1 + \sum_{i\ge2}c_i\mathbf v_i$ therefore gives another expansion of the same kind, and since the expansion is unique, $\bar c_1 = c_1$. So $c_1\mathbf v_1$ is real, and so is $\sum_{i\ge2}c_i\mathbf v_i$.

*The direction.* By [[eq:power-rate]], $A^k\mathbf x_0 = \lambda_1^kc_1(\mathbf v_1 + \mathbf w_k)$ with
$$ \mathbf w_k = \sum_{i \ge 2}\frac{c_i}{c_1}\left(\frac{\lambda_i}{\lambda_1}\right)^{k}\mathbf v_i, \qquad \|\mathbf w_k\|_2 \le B\left|\frac{\lambda_2}{\lambda_1}\right|^k, \quad B = \sum_{i\ge2}\left|\frac{c_i}{c_1}\right|\|\mathbf v_i\|_2. $$
The vector $\mathbf w_k$ is real. Let $s_k$ be the sign of $\lambda_1^kc_1$ and $N = \|\mathbf v_1 + \mathbf w_k\|_2$, so $s_k\mathbf x_k = (\mathbf v_1 + \mathbf w_k)/N$. Once $\|\mathbf w_k\|_2 \le \tfrac12$, we have $|N - 1| \le \|\mathbf w_k\|_2$ and $N \ge \tfrac12$, so
$$ \|s_k\mathbf x_k - \mathbf v_1\|_2 = \frac{\|\mathbf w_k + (1 - N)\mathbf v_1\|_2}{N} \le 4\|\mathbf w_k\|_2. $$

*The eigenvalue.* $\rho(\mathbf x) = \rho(-\mathbf x)$, and $\rho$ has bounded derivatives near the unit vector $\mathbf v_1$, where $\rho(\mathbf v_1) = \lambda_1$. So $|\rho(\mathbf x_k) - \lambda_1| \le \text{const}\cdot\|s_k\mathbf x_k - \mathbf v_1\|_2$.

*Symmetric $A$.* Take the $\mathbf v_i$ orthonormal ([[thm:ch6-spectral]]). With $a_i = c_i\lambda_i^k$, $\rho(\mathbf x_k) = \sum_i\lambda_ia_i^2/\sum_ia_i^2$, so
$$ |\rho(\mathbf x_k) - \lambda_1| = \frac{\big|\sum_{i\ge2}(\lambda_i - \lambda_1)a_i^2\big|}{\sum_i a_i^2} \le 2|\lambda_1|\sum_{i\ge2}\frac{c_i^2}{c_1^2}\left|\frac{\lambda_2}{\lambda_1}\right|^{2k}. $$

</details>

The hypotheses matter. If $|\lambda_1| = |\lambda_2|$, as for $\pm\lambda$ or a complex pair, the direction need not settle at all. If $c_1 = 0$ in exact arithmetic, the method cannot see $\mathbf v_1$. In floating point, rounding errors usually add a tiny component along $\mathbf v_1$, which then grows.

::: {.algorithm #alg:power title="Power method"}
Input: a square matrix $A$, a starting vector $\mathbf x$, a tolerance $\delta$, and a limit $k_{\max}$
Output: the eigenvalue of largest size, and its eigenvector
$\mathbf x \gets \mathbf x/\|\mathbf x\|$
for $k = 1, \ldots, k_{\max}$ do
  $\mathbf z \gets A\mathbf x$ // the only product with $A$
  $\lambda \gets \mathbf x^{\mathsf T}\mathbf z$ // Rayleigh quotient
  if $\|\mathbf z - \lambda\mathbf x\| < \delta\,|\lambda|$ then return $\lambda, \mathbf x$
  $\mathbf x \gets \mathbf z/\|\mathbf z\|$
fail: no convergence after $k_{\max}$ steps
:::

**By hand.** Take the matrix $A = \begin{pmatrix} 2 & 1\\ 1 & 3\end{pmatrix}$ again, with $\mathbf x = (1, 0)$. We may rescale by any convenient number:

| Step | $\mathbf x$ | $A\mathbf x$ | $\rho(\mathbf x)$ | Error in $\rho$ |
|:--|:--|:--|:--|:--|
| 0 | $(1, 0)$ | $(2, 1)$ | 2 | 1.618 |
| 1 | $(2, 1)$ | $(5, 5)$ | 3 | 0.618 |
| 2 | $(1, 1)$ | $(3, 4)$ | 3.5 | 0.118 |
| 3 | $(3, 4)$ | $(10, 15)$ | 3.6 | 0.018 |
| 4 | $(2, 3)$ | $(7, 11)$ | 3.6154 | 0.0026 |

The errors shrink by a factor of about $0.15 = (1.382/3.618)^2$, as predicted.

![The power method on the matrix above, from $\mathbf x = (1, 0)$ as in the table. Step through it. Left: each step turns the vector toward the dominant eigenvector. Right: the sine of the angle to $\mathbf v_1$ shrinks by the factor $|\lambda_2/\lambda_1|$ each step, and the error in the eigenvalue by its square.](anim:power)

**Other eigenvalues.** If $A\mathbf v = \lambda\mathbf v$, then $(A - \sigma I)^{-1}\mathbf v = \frac{1}{\lambda - \sigma}\mathbf v$. The eigenvalue of $A$ closest to the **shift** $\sigma$ becomes the largest one of $(A - \sigma I)^{-1}$, so the power method finds it:

::: {.algorithm #alg:inverse-iteration title="Shifted inverse iteration"}
Input: a square matrix $A$, a shift $\sigma$ that is not an eigenvalue, a starting vector $\mathbf x$, a tolerance $\delta$, and a limit $k_{\max}$
Output: the eigenvalue closest to $\sigma$, and its eigenvector
factor $P(A - \sigma I) = LU$ // once, $O(n^3)$
$\mathbf x \gets \mathbf x/\|\mathbf x\|$
for $k = 1, \ldots, k_{\max}$ do
  solve $(A - \sigma I)\mathbf z = \mathbf x$ with the factors // $O(n^2)$
  $\mathbf x \gets \mathbf z/\|\mathbf z\|$
  $\lambda \gets \mathbf x^{\mathsf T}A\mathbf x$
  if $\|A\mathbf x - \lambda\mathbf x\| < \delta\,\|A\|$ then return $\lambda, \mathbf x$
fail: no convergence after $k_{\max}$ steps
:::

You will write the power method in the assignment. Here is what it does, for a process whose largest eigenvalue we know in advance.

### Markov chains {#markov}

A student moves between three places each hour: the library, the café and home. Column $j$ of $P$ holds the probabilities of where they go next from place $j$, so each column adds to 1. If $\mathbf p$ holds this hour's probabilities, the next hour's are $P\mathbf p$.

![The chain as a graph. The number on each arrow is the probability of that move in one hour.](fig:markov)


```{.python .live}
P = np.array([[0.7, 0.3, 0.2],      # to the library
              [0.2, 0.4, 0.2],      # to the café
              [0.1, 0.3, 0.6]])     # to home
assert np.allclose(P.sum(axis=0), 1)

p = np.array([0.0, 0.0, 1.0])       # start at home
path = [p]
for _ in range(15):
    p = P @ p
    path.append(p)
path = np.array(path)

lam, V = np.linalg.eig(P)
k = np.argmax(lam.real)
steady = V[:, k].real / V[:, k].real.sum()

plt.figure()
for j, name in enumerate(["library", "café", "home"]):
    plt.plot(path[:, j], "o-", ms=4, label=name); plt.axhline(steady[j], color="gray", lw=0.6)
plt.xlabel("hour"); plt.ylabel("probability"); plt.legend(); plt.tight_layout(); plt.show()
print("steady state from the eigenvector:", steady)
print("eigenvalue sizes:", np.sort(np.abs(lam))[::-1])
```

**By hand.** The steady state solves $P\mathbf p = \mathbf p$. With $\mathbf p = (a, b, c)$, the first two rows give $-0.3a + 0.3b + 0.2c = 0$ and $0.2a - 0.6b + 0.2c = 0$. Subtract them to get $a = 1.8b$, and then $c = 1.2b$. The probabilities add to 1, so $4b = 1$ and $\mathbf p = (0.45, 0.25, 0.30)$.

**Why it works.** A matrix like $P$, with nonnegative entries and columns that each add to 1, is called **column-stochastic**.

::: {.theorem #thm:ch6-stochastic title="Eigenvalues of a column-stochastic matrix"}
Let $P$ be a real $n \times n$ matrix with $P_{ij} \ge 0$ for all $i, j$ and $\sum_i P_{ij} = 1$ for every column $j$. Then 1 is an eigenvalue of $P$, and every eigenvalue $\lambda$ of $P$ satisfies $|\lambda| \le 1$.
:::

<details class="proof"><summary>Proof</summary>

*1 is an eigenvalue.* The columns add to 1, so $\mathbf 1^{\mathsf T}P = \mathbf 1^{\mathsf T}$, that is, $P^{\mathsf T}\mathbf 1 = \mathbf 1$. So 1 is an eigenvalue of $P^{\mathsf T}$, and therefore of $P$, since $\det(P^{\mathsf T} - \lambda I) = \det(P - \lambda I)$.

*No eigenvalue is larger.* Let $P\mathbf x = \lambda\mathbf x$ with $\mathbf x \ne \mathbf 0$, possibly complex. Applying $P$ cannot increase the sum of absolute values. Because every $P_{ij} \ge 0$,
$$ \begin{aligned} |\lambda|\sum_i|x_i| = \sum_i\Big|\sum_j P_{ij}x_j\Big| &\le \sum_i\sum_j P_{ij}|x_j| \\ &= \sum_j|x_j|\sum_i P_{ij} = \sum_j|x_j|. \end{aligned} $$
Divide by $\sum_j|x_j| > 0$.

</details>

Both hypotheses are needed. The columns of $\begin{pmatrix} 2 & -1\\ -1 & 2\end{pmatrix}$ add to 1, but it has a negative entry, and its eigenvalues are 1 and 3. If, in addition, every entry of some power of $P$ is positive, the Perron–Frobenius theorem says more: the eigenvalue 1 is simple, every other eigenvalue has $|\lambda| < 1$, and the steady state has positive entries (Horn and Johnson, *Matrix Analysis*, Chapter 8). Then the chain forgets where it started and settles to that single steady state. How fast it settles is set by $|\lambda_2|$, where $\lambda_2$ is the second-largest eigenvalue in size. It can be negative or complex. For the chain above, the eigenvalues are $1$, $0.5$ and $0.2$. The original PageRank algorithm ranks web pages in this way, with one "place" per page.


::: {.callout .quiz title="Check yourself"}
1. Run the power method on $A = \begin{pmatrix} 1 & 0\\ 0 & -1\end{pmatrix}$ from $\mathbf x = (1, 1)$. What happens, and which hypothesis of [[thm:ch6-power]] fails?
2. The Leslie matrix of a population has eigenvalues $1.05$ and $-0.84$. By about what factor does the error in the power method's eigenvector shrink per step, and why does the estimate of the eigenvalue not converge twice as fast here?
3. The columns of $P$ add to 1, and $P$ has a negative entry. Does [[thm:ch6-stochastic]] still guarantee that $|\lambda| \le 1$?

<details><summary>Answers</summary>

1. $A\mathbf x = (1, -1)$, then $(1, 1)$ again: the vector flips back and forth and never settles. The hypothesis $|\lambda_1| > |\lambda_2|$ fails, since both eigenvalues have size 1.
2. By about $0.84/1.05 = 0.8$ per step. The squared rate of [[thm:ch6-power]] is proved only for symmetric matrices. For a typical nonsymmetric matrix, such as a Leslie matrix, the eigenvalue error shrinks at the same rate as the vector.
3. No. The proof uses $P_{ij} \ge 0$ in the triangle inequality. The matrix $\begin{pmatrix} 2 & -1\\ -1 & 2\end{pmatrix}$ has columns that add to 1 and an eigenvalue 3.

</details>
:::

## QR and least squares {#qr}

A matrix $Q$ with **orthonormal columns** (perpendicular unit vectors) has $Q^{\mathsf T}Q = I$; when it is square it is called **orthogonal**. It preserves lengths, so multiplying by it does not amplify errors. Every $m \times n$ matrix with $m \ge n$ can be written $A = QR$ with $R$ upper triangular.

To build it, take the columns of $A$ one at a time. Remove the part that points along each earlier direction, then rescale what is left to length 1:

$$ \mathbf w_j = \mathbf a_j - \sum_{i<j}(\mathbf q_i^{\mathsf T}\mathbf a_j)\,\mathbf q_i, \qquad \mathbf q_j = \frac{\mathbf w_j}{\|\mathbf w_j\|}. $$ {#eq:gram-schmidt}

![Gram–Schmidt with two vectors. Subtracting the projection of $\mathbf a_2$ onto $\mathbf q_1$ leaves a vector that is perpendicular to $\mathbf q_1$.](fig:gram-schmidt)

::: {.algorithm #alg:mgs title="QR factorization by modified Gram–Schmidt"}
Input: an $m \times n$ matrix $A$ with independent columns $\mathbf a_1, \ldots, \mathbf a_n$
Output: $Q$ with orthonormal columns and $R$ upper triangular, with $A = QR$
for $j = 1, \ldots, n$ do
  $\mathbf w \gets \mathbf a_j$
  for $i = 1, \ldots, j-1$ do
    $R_{ij} \gets \mathbf q_i^{\mathsf T}\mathbf w$ // uses the updated $\mathbf w$, not $\mathbf a_j$
    $\mathbf w \gets \mathbf w - R_{ij}\,\mathbf q_i$
  $R_{jj} \gets \|\mathbf w\|$
  $\mathbf q_j \gets \mathbf w/R_{jj}$
return $Q, R$ // about $2mn^2$ operations
:::

In exact arithmetic, using $\mathbf a_j$ in the inner loop would give the same result. On a computer it loses much more orthogonality. Libraries use a third method, Householder reflections, which is more accurate still.

**By hand.** For $\mathbf a_1 = (3, 4)$ and $\mathbf a_2 = (1, 2)$: $R_{11} = 5$ and $\mathbf q_1 = (0.6, 0.8)$. Then $R_{12} = 0.6 + 1.6 = 2.2$, and $\mathbf w = (1, 2) - 2.2\,(0.6, 0.8) = (-0.32, 0.24)$. So $R_{22} = 0.4$ and $\mathbf q_2 = (-0.8, 0.6)$.

```{.python .live}
def gram_schmidt(A, modified=True):
    m, n = A.shape
    Q, R = np.zeros((m, n)), np.zeros((n, n))
    for j in range(n):
        w = A[:, j].copy()
        for i in range(j):
            R[i, j] = Q[:, i] @ (w if modified else A[:, j])
            w -= R[i, j] * Q[:, i]
        R[j, j] = np.linalg.norm(w)
        Q[:, j] = w / R[j, j]
    return Q, R

print(gram_schmidt(np.array([[3.0, 1.0], [4.0, 2.0]])))
A = np.vander(np.linspace(0, 1, 50), 10)
print(f"\ncondition number {np.linalg.cond(A):.1e}; loss of orthogonality, size of Q'Q - I:")
for name, Q in [("classical", gram_schmidt(A, False)[0]), ("modified", gram_schmidt(A)[0]), ("Householder", np.linalg.qr(A)[0])]:
    print(f"  {name:12s} {np.linalg.norm(Q.T @ Q - np.eye(10)):.1e}")
```


### Least squares with QR {#qr-ls}

Split $\mathbf y$ into its projection $QQ^{\mathsf T}\mathbf y$ onto the columns of $A$, and the rest, which is perpendicular to them. By the theorem of Pythagoras,

$$ \|A\mathbf c - \mathbf y\|^2 = \|R\mathbf c - Q^{\mathsf T}\mathbf y\|^2 + \|\mathbf y - QQ^{\mathsf T}\mathbf y\|^2. $$ {#eq:qr-least-squares}

The second term does not depend on $\mathbf c$. The first is zero when $R\mathbf c = Q^{\mathsf T}\mathbf y$, so that is the solution.

::: {.algorithm #alg:qr-ls title="Least squares with QR"}
Input: an $m \times n$ matrix $A$ with independent columns, and $\mathbf y$
Output: the $\mathbf c$ that minimizes $\|A\mathbf c - \mathbf y\|$
factor $A = QR$
$\mathbf b \gets Q^{\mathsf T}\mathbf y$
solve $R\mathbf c = \mathbf b$ by back substitution
return $\mathbf c$
:::
 Compare this with the normal equations of [Chapter 3](03-fitting.html#least-squares), which work with $A^{\mathsf T}A$. Since $\kappa(A^{\mathsf T}A) = \kappa(A)^2$, they lose twice as many digits:

```{.python .live}
x = np.linspace(0, 1, 50)
print("degree   cond(A)    error, normal equations    error, QR")
for degree in [3, 6, 9]:
    A = np.vander(x, degree + 1)
    c_true = np.ones(degree + 1)
    y = A @ c_true
    normal = np.linalg.solve(A.T @ A, A.T @ y)
    Q, R = np.linalg.qr(A)
    qr = sla.solve_triangular(R, Q.T @ y)
    print(f"{degree:4d}    {np.linalg.cond(A):.1e}   {np.linalg.norm(normal - c_true):18.1e} {np.linalg.norm(qr - c_true):16.1e}")
```

### All eigenvalues at once: the QR algorithm {#qr-algorithm}

The power method finds one eigenvector. Library routines find all the eigenvalues by repeating two lines:

::: {.algorithm #alg:qr-iteration title="QR algorithm (basic form)"}
Input: a symmetric matrix $A$ whose eigenvalues have different sizes, a tolerance $\delta$, and a limit $k_{\max}$
Output: all the eigenvalues of $A$
for $k = 1, \ldots, k_{\max}$ do
  if the largest off-diagonal entry of $A$ is below $\delta$ in size then return the diagonal of $A$
  factor $A = QR$
  $A \gets RQ$
fail: no convergence after $k_{\max}$ steps // two eigenvalues of equal size, such as $\pm\lambda$, stall it
:::

**Why it works.** Since $R = Q^{\mathsf T}A$, the new matrix is

$$ RQ = Q^{\mathsf T}AQ. $$ {#eq:similarity}

If $A\mathbf v = \lambda\mathbf v$, then $(Q^{\mathsf T}AQ)(Q^{\mathsf T}\mathbf v) = \lambda\,(Q^{\mathsf T}\mathbf v)$, so every step keeps the eigenvalues. The steps amount to a power method on all the columns at once. When the eigenvalues have different sizes, entry $(i+1, i)$ shrinks by the factor $|\lambda_{i+1}/\lambda_i|$ each time.

![The QR algorithm on a symmetric $6 \times 6$ matrix. The size of each entry is shown on a logarithmic scale. The off-diagonal entries fade and the eigenvalues appear on the diagonal.](fig:qr-iteration)

```{.python .live}
B = np.random.default_rng(14).normal(size=(5, 5))
A = B + B.T
Ak = A.copy()
for k in range(1, 201):
    Q, R = np.linalg.qr(Ak)
    Ak = R @ Q
    if k in (1, 10, 50, 200):
        print(f"step {k:3d}: largest off-diagonal entry {np.max(np.abs(Ak - np.diag(np.diag(Ak)))):.1e}")
print("diagonal:", np.sort(np.diag(Ak)))
print("eigvalsh:", np.linalg.eigvalsh(A))
```

Real codes first reduce $A$ to a tridiagonal matrix and use shifts, which brings the cost to $O(n^3)$ for all the eigenvalues. They never compute the roots of the characteristic polynomial, because those roots can be extremely sensitive to rounding.

::: {.callout .quiz title="Check yourself"}
1. Why does least squares by QR lose about half as many digits as the normal equations?
2. $Q$ is square and orthogonal. What are $\kappa_2(Q)$ and the sizes of its eigenvalues?
3. Does one step $A \gets RQ$ of the QR algorithm change the eigenvalues of $A$? Does it keep $A$ symmetric?

<details><summary>Answers</summary>

1. The normal equations work with $A^{\mathsf T}A$, and $\kappa_2(A^{\mathsf T}A) = \kappa_2(A)^2$. QR works with $R$, and $\kappa_2(R) = \kappa_2(A)$ because $Q$ preserves lengths.
2. $\|Q\mathbf x\|_2 = \|\mathbf x\|_2$ for every $\mathbf x$, so $\|Q\|_2 = \|Q^{-1}\|_2 = 1$ and $\kappa_2(Q) = 1$. If $Q\mathbf v = \lambda\mathbf v$, then $|\lambda|\,\|\mathbf v\|_2 = \|\mathbf v\|_2$, so $|\lambda| = 1$.
3. No: $RQ = Q^{\mathsf T}AQ$ is similar to $A$ ([[eq:similarity]]). Yes: $(Q^{\mathsf T}AQ)^{\mathsf T} = Q^{\mathsf T}A^{\mathsf T}Q = Q^{\mathsf T}AQ$.

</details>
:::

## The singular value decomposition {#svd}

Eigenvectors need a square matrix. *Every* $m \times n$ matrix has a singular value decomposition

$$ A = U\Sigma V^{\mathsf T} = \sum_{i} \sigma_i\, \mathbf u_i \mathbf v_i^{\mathsf T}, \qquad \sigma_1 \ge \sigma_2 \ge \cdots \ge 0, $$ {#eq:svd}

with orthonormal columns in $U$ and $V$. It writes $A$ as a sum of simple rank-one patterns in order of importance.

![Every matrix does three things in turn: rotate (or reflect) by $V^{\mathsf T}$, stretch along the axes by $\Sigma$, and rotate by $U$. The colored vectors are $\mathbf v_1$ and $\mathbf v_2$.](fig:svd)

**Where it comes from.**

::: {.theorem #thm:ch6-svd title="Existence of the SVD"}
Let $A$ be a real $m \times n$ matrix and $p = \min(m, n)$. Then $A = U\Sigma V^{\mathsf T}$, where $U$ ($m \times m$) and $V$ ($n \times n$) are orthogonal, and $\Sigma$ ($m \times n$) is zero except for $\sigma_1 \ge \sigma_2 \ge \cdots \ge \sigma_p \ge 0$ on its diagonal. The numbers $\sigma_i^2$ are the $p$ largest eigenvalues of $A^{\mathsf T}A$.
:::

<details class="proof"><summary>Proof</summary>

The matrix $A^{\mathsf T}A$ is symmetric, so by [[thm:ch6-spectral]] it has orthonormal eigenvectors $\mathbf v_1, \ldots, \mathbf v_n$, ordered so that the eigenvalues $\mu_1 \ge \cdots \ge \mu_n$. Each $\mu_i = \mathbf v_i^{\mathsf T}A^{\mathsf T}A\mathbf v_i = \|A\mathbf v_i\|^2 \ge 0$. Let $\sigma_i = \sqrt{\mu_i}$, and let $r$ be the number of positive $\sigma_i$. Define $\mathbf u_i = A\mathbf v_i/\sigma_i$ for $i \le r$. These are orthonormal too:

$$ \mathbf u_i^{\mathsf T}\mathbf u_j = \frac{\mathbf v_i^{\mathsf T}A^{\mathsf T}A\mathbf v_j}{\sigma_i\sigma_j} = \frac{\sigma_j^2\,\mathbf v_i^{\mathsf T}\mathbf v_j}{\sigma_i\sigma_j} = \begin{cases} 1 & i = j\\ 0 & i \ne j. \end{cases} $$

So $r \le m$, and we can complete $\mathbf u_1, \ldots, \mathbf u_r$ to an orthonormal basis $\mathbf u_1, \ldots, \mathbf u_m$ of $\mathbb R^m$ (by Gram–Schmidt). For $i > r$, $\|A\mathbf v_i\|^2 = \sigma_i^2 = 0$, so $A\mathbf v_i = \mathbf 0$. Hence $A\mathbf v_i = \sigma_i\mathbf u_i$ for $i \le p$, and $A\mathbf v_i = \mathbf 0$ for $i > p$ (which happens only when $n > m$, and then $i > m \ge r$). Together this is $AV = U\Sigma$, and since $V$ is orthogonal, $A = U\Sigma V^{\mathsf T}$.

</details>

Forming $A^{\mathsf T}A$ is how to understand the SVD, not how to compute it: it squares the condition number.

**By hand.** For $A = \begin{pmatrix} 3 & 0\\ 4 & 5\end{pmatrix}$, $A^{\mathsf T}A = \begin{pmatrix} 25 & 20\\ 20 & 25\end{pmatrix}$ has eigenvalues 45 and 5 with eigenvectors $(1, 1)/\sqrt2$ and $(1, -1)/\sqrt2$. So $\sigma_1 = \sqrt{45}$ and $\sigma_2 = \sqrt5$. Then $\mathbf u_1 = A\mathbf v_1/\sigma_1 = (1, 3)/\sqrt{10}$ and $\mathbf u_2 = (3, -1)/\sqrt{10}$. Check: $\sigma_1\sigma_2 = 15 = |\det A|$.

Three facts make the SVD useful:

- The squared singular values are the eigenvalues of $A^{\mathsf T}A$.
- The condition number is $\kappa_2(A) = \sigma_1/\sigma_n$, for $A$ with full column rank.
- Keeping the first $r$ terms gives the **best** rank-$r$ approximation $A_r$, with error $\|A - A_r\|_2 = \sigma_{r+1}$ (the Eckart–Young theorem, [[thm:ch6-eckart-young]]).

The **Frobenius norm** $\|M\|_F = \big(\sum_{i,j}m_{ij}^2\big)^{1/2}$ treats a matrix as one long vector. Multiplying by an orthogonal matrix on either side changes neither $\|M\|_2$ nor $\|M\|_F$, so $\|A\|_2 = \sigma_1$ and $\|A\|_F = \big(\sum_i\sigma_i^2\big)^{1/2}$.

::: {.theorem #thm:ch6-eckart-young title="Eckart–Young: the best low-rank approximation"}
Let $A$ be a real $m \times n$ matrix with SVD [[eq:svd]], $p = \min(m, n)$ and $1 \le r < p$. Let $A_r = \sum_{i=1}^r\sigma_i\mathbf u_i\mathbf v_i^{\mathsf T}$. Then for every $m \times n$ matrix $B$ of rank at most $r$,
$$ \begin{aligned} \|A - B\|_2 &\ge \|A - A_r\|_2 = \sigma_{r+1}, \\ \|A - B\|_F &\ge \|A - A_r\|_F = \sqrt{\sigma_{r+1}^2 + \cdots + \sigma_p^2}. \end{aligned} $$
:::

<details class="proof"><summary>Proof (the 2-norm; the Frobenius norm is cited)</summary>

*The error of $A_r$.* $A - A_r = \sum_{i > r}\sigma_i\mathbf u_i\mathbf v_i^{\mathsf T} = U\Sigma'V^{\mathsf T}$, where $\Sigma'$ is $\Sigma$ with $\sigma_1, \ldots, \sigma_r$ replaced by zeros. The orthogonal factors do not change either norm, so $\|A - A_r\|_2 = \|\Sigma'\|_2 = \sigma_{r+1}$ and $\|A - A_r\|_F = \|\Sigma'\|_F = \big(\sum_{i>r}\sigma_i^2\big)^{1/2}$.

*No $B$ does better in the 2-norm.* $B$ has rank at most $r$, so its null space has dimension at least $n - r$. The span of $\mathbf v_1, \ldots, \mathbf v_{r+1}$ has dimension $r + 1$. Since $(n - r) + (r + 1) > n$, the two subspaces share a unit vector $\mathbf z = \sum_{i \le r+1}a_i\mathbf v_i$, with $\sum a_i^2 = 1$. Then $(A - B)\mathbf z = A\mathbf z = \sum_{i \le r+1}\sigma_ia_i\mathbf u_i$, so $\|(A - B)\mathbf z\|_2^2 = \sum_{i \le r+1}\sigma_i^2a_i^2 \ge \sigma_{r+1}^2$. Hence $\|A - B\|_2 \ge \sigma_{r+1}$.

*The Frobenius norm (not proved here).* This is the original theorem of Eckart and Young (1936). Mirsky (1960) extended it to every norm that orthogonal factors leave unchanged. See Golub and Van Loan, *Matrix Computations*, Chapter 2.

</details>

::: {.algorithm #alg:low-rank title="Low-rank approximation"}
Input: an $m \times n$ matrix $A$ and a tolerance $\delta$
Output: the approximation of lowest rank with $\|A - A_r\|_2 \le \delta$
compute $A = U\Sigma V^{\mathsf T}$ // a library routine; do not form $A^{\mathsf T}A$
$r \gets$ the number of singular values larger than $\delta$
return $A_r = \sum_{i=1}^r \sigma_i\,\mathbf u_i\mathbf v_i^{\mathsf T}$ // $r(m + n + 1)$ numbers instead of $mn$
:::

```{.python .live}
r = 3   #@ slider 1 30 1
# A small test image: a disk, a bar and a smooth background
yy, xx = np.mgrid[-1:1:120j, -1:1:160j]
img = 0.3 * np.exp(-(xx**2 + yy**2)) + 1.0 * ((xx + 0.4)**2 + yy**2 < 0.15) + 0.7 * ((np.abs(xx - 0.5) < 0.1) & (np.abs(yy) < 0.7))

U, sig, Vt = np.linalg.svd(img, full_matrices=False)
approx = (U[:, :r] * sig[:r]) @ Vt[:r]

fig, ax = plt.subplots(1, 3, figsize=(10, 3))
ax[0].imshow(img, cmap="gray"); ax[0].set_title("original")
ax[1].imshow(approx, cmap="gray"); ax[1].set_title(f"rank {r}")
ax[2].semilogy(np.arange(1, 41), np.maximum(sig[:40], 1e-16), "o", ms=3); ax[2].axvline(r, color="gray", lw=0.8)
ax[2].set_title("singular values"); ax[2].set_xlabel("index")
plt.tight_layout(); plt.show()
print(f"numbers stored: {r * (sum(img.shape) + 1):,} instead of {img.size:,}")
print(f"error {np.linalg.norm(img - approx, 2):.6f}, next singular value {sig[r]:.6f}")
```

The last line checks the Eckart–Young theorem.

## Data-driven: patterns in measurements {#pca}

Put data in a matrix with one row per observation and one column per variable, and subtract the mean of each column. The right singular vectors are then the **principal components**: perpendicular directions ordered by how much of the variance they explain. This is **principal component analysis**, or PCA.

**Why singular vectors?** Let $X$ be the centered data with $m$ rows. Along a unit vector $\mathbf v$, the data have the coordinates $X\mathbf v$, with variance

$$ \frac{\|X\mathbf v\|^2}{m-1} = \mathbf v^{\mathsf T}C\,\mathbf v, \qquad C = \frac{X^{\mathsf T}X}{m-1}. $$ {#eq:pca}

Write $\mathbf v = \sum a_i\mathbf v_i$ with $\sum a_i^2 = 1$. The variance is $\sum a_i^2\sigma_i^2/(m-1)$, a weighted average, and it is largest when all the weight is on the largest $\sigma_i$. So the direction of greatest variance is $\mathbf v_1$, with variance $\sigma_1^2/(m-1)$. Among directions perpendicular to $\mathbf v_1$, the best is $\mathbf v_2$, and so on.

![PCA in two dimensions, with simulated data. Left: the principal directions, drawn with length of two standard deviations. Right: keeping one component replaces each point by its projection onto the first direction.](fig:pca)

::: {.algorithm #alg:pca title="Principal component analysis"}
Input: a data matrix with $m$ observations in rows and $n$ variables in columns
Output: the first $r$ components, the scores, and the share of variance of each
subtract the mean from each column, which gives $X$
if the variables have different units then divide each column by its standard deviation
compute $X = U\Sigma V^{\mathsf T}$
$s_i \gets \sigma_i^2/\sum_j\sigma_j^2$ // share of variance
plot $s_i$ against $i$, and choose $r$ where the values reach a flat floor
return $\mathbf v_1, \ldots, \mathbf v_r$, the scores $X\mathbf v_i = \sigma_i\mathbf u_i$, and $s_1, \ldots, s_r$
:::


Forty sensors record a vibrating string 200 times, with noise. The data are simulated, but pretend that we do not know how many patterns are present:

```{.python .live}
rng = np.random.default_rng(6)
pos = np.linspace(0, 1, 40)
time = np.linspace(0, 10, 200)
patterns = np.array([np.sin(np.pi * pos), np.sin(2 * np.pi * pos)])
amounts = np.column_stack([3 * np.cos(2.0 * time), 1.2 * np.cos(4.1 * time)])
data = amounts @ patterns + rng.normal(0, 0.3, (200, 40))

X = data - data.mean(axis=0)
U, sig, Vt = np.linalg.svd(X, full_matrices=False)
explained = sig**2 / np.sum(sig**2)

fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
ax[0].semilogy(np.arange(1, 21), explained[:20], "o-")
ax[0].set_xlabel("component"); ax[0].set_ylabel("share of variance")
for j in range(3):
    ax[1].plot(pos, Vt[j], label=f"component {j + 1}")
ax[1].set_xlabel("position"); ax[1].legend(); plt.tight_layout(); plt.show()
print("share of variance:", np.round(explained[:4], 4))
for j in range(2):
    truth = patterns[j] / np.linalg.norm(patterns[j])
    print(f"component {j + 1} matches pattern {j + 1}: |cosine| = {abs(Vt[j] @ truth):.5f}")
```

Two singular values stand out from a flat floor of noise, so two patterns are real. Their shapes are the normal modes of a string: the data-driven method found the kind of pattern that the model-driven method of [the vibration section](#modes) predicts. Here we built the data from those shapes, so this is a test of the method. With real data, such agreement is evidence for the model.

::: {.callout .warning title="What PCA does not tell you"}
- The components are perpendicular by construction. Real causes need not be.
- The results depend on the units of each variable. If the units differ, divide each column by its standard deviation first.
- The sign of each component is arbitrary.
:::

::: {.callout .quiz title="Check yourself"}
1. A symmetric matrix has eigenvalues $3$ and $-5$. What are its singular values?
2. A matrix has singular values $10$, $1$ and $0.01$. What is the error of its best rank-1 approximation in the 2-norm, and in the Frobenius norm?
3. Why must each column be centered before PCA? What does the first right singular vector of uncentered data tend to point toward?

<details><summary>Answers</summary>

1. $5$ and $3$. For symmetric $A = V\Lambda V^{\mathsf T}$, move the signs of the eigenvalues into $U$: the singular values are the $|\lambda_i|$, in decreasing order.
2. By [[thm:ch6-eckart-young]], $\sigma_2 = 1$ in the 2-norm, and $\sqrt{1^2 + 0.01^2} \approx 1.00005$ in the Frobenius norm.
3. Variance is measured about the mean, and [[eq:pca]] holds only for centered $X$. Without centering, the first singular vector mostly points toward the mean of the data, which says nothing about how the data vary.

</details>
:::

::: {.callout .next title="Where this leads"}
The QR algorithm in this chapter is the basic form. Library codes first reduce the matrix to Hessenberg or tridiagonal form and use shifts. For very large sparse matrices they use Krylov methods such as Lanczos and Arnoldi, which, like the power method, need only products with $A$. The Perron–Frobenius theory of nonnegative matrices explains when a Markov chain or a Leslie model has a single positive steady state. Trefethen and Bau's *Numerical Linear Algebra* and Golub and Van Loan's *Matrix Computations* develop all of this. In this course, the eigenvalues of a Hessian classify critical points in [Chapter 7](07-optimization.html), and the eigenvalues of a Jacobian decide the stability of equilibria in [Chapter 9](09-dynamics.html).
:::

## Summary

| Question | Tool |
|:---|:---|
| Long-term behavior, vibration, stability | eigenvalues: `eigh`, `eig` |
| One dominant eigenvector of a huge matrix | power method |
| Least squares | QR, or the SVD if columns are nearly dependent |
| Compression, noise removal, patterns in data | SVD |

**References and further reading** (optional; full details in [Appendix C.5](L-references.html)): [Brown](L-references.html#brown), 15.6–15.7; [Stanescu and Lee](L-references.html#stanescu), 2.5; [Mitsotakis](L-references.html#mitsotakis), 10.4–10.5 and Ch. 12; [Smith](L-references.html#smith), 5.5–5.8; [Kutz](L-references.html#kutz), 2.4 and 15.1–15.4. Householder reflections ([Mitsotakis](L-references.html#mitsotakis), 10.4.3) are optional. Gershgorin disks ([[thm:ch6-gershgorin]]) are also in [Mitsotakis](L-references.html#mitsotakis), 12.1.4.

## Practice problems {#practice}

These problems are similar in scope to exam questions: about 10–15 minutes each, by hand with a calculator, without a computer. A solution is hidden under each one.

**Problem 1 (Physics: two coupled oscillators).** Two equal masses $m = 1$ kg are each held to a wall by a spring of stiffness $k = 16$ N/m. They are joined to each other by a weaker spring of stiffness $k_c = 4.5$ N/m. The displacements $x_1$ and $x_2$ are measured from rest. (Two pendulums joined by a weak spring behave the same way for small swings, with $g/\ell$ in place of $k/m$.)

(a) Use Newton's second law to show that $\ddot{\mathbf x} = -K\mathbf x$ with $K = \begin{pmatrix} 20.5 & -4.5\\ -4.5 & 20.5\end{pmatrix}\ \mathrm{s}^{-2}$.

(b) Show that $\mathbf x(t) = \mathbf v\cos(\omega t)$ is a solution of the system in (a) exactly when $K\mathbf v = \omega^2\mathbf v$.

(c) Find the eigenvalues and eigenvectors of $K$ by hand.

(d) Using (b) and (c), find the two angular frequencies.

(e) Describe each mode in words.

(f) Where do the eigenvalues lie relative to the Gershgorin disks of $K$?

(g) Mass 1 is pulled out by 1 cm and both masses are released from rest. Write $\mathbf x(t)$ as a combination of the modes.

(h) Show that $x_1(t) = \cos(4.5t)\cos(0.5t)$ cm and $x_2(t) = \sin(4.5t)\sin(0.5t)$ cm. *Hint:* $\cos a + \cos b = 2\cos\frac{a+b}{2}\cos\frac{a-b}{2}$ and $\cos a - \cos b = -2\sin\frac{a+b}{2}\sin\frac{a-b}{2}$.

(i) When does mass 1 first come to rest for a moment while mass 2 swings with the full amplitude?

<details><summary>Solution</summary>

(a) Mass 1 feels $-kx_1$ from its wall spring and $-k_c(x_1 - x_2)$ from the coupling spring, so $m\ddot x_1 = -(k + k_c)x_1 + k_cx_2$, and similarly for mass 2. Dividing by $m = 1$ gives $K$ with $k + k_c = 20.5$ on the diagonal and $-k_c = -4.5$ off it.

(b) If $\mathbf x = \mathbf v\cos(\omega t)$, then $\ddot{\mathbf x} = -\omega^2\mathbf v\cos(\omega t)$, and $\ddot{\mathbf x} = -K\mathbf x$ for all $t$ exactly when $K\mathbf v = \omega^2\mathbf v$.

(c) $\det(K - \lambda I) = (20.5 - \lambda)^2 - 4.5^2 = 0$ gives $\lambda = 16$ and $\lambda = 25$, with eigenvectors $(1, 1)$ and $(1, -1)$.

(d) Each eigenvalue is $\omega^2$, so $\omega = 4$ and $5$ rad/s.

(e) In the slow mode the masses move together and the coupling spring is never stretched, so $\omega^2 = k/m$. In the fast mode they move in opposite directions, and the coupling spring adds $2k_c$.

(f) Both Gershgorin disks are $|z - 20.5| \le 4.5$, the interval $[16, 25]$ for real $z$, and the eigenvalues are exactly its two ends.

(g) $\mathbf x(0) = (1, 0) = \tfrac12(1, 1) + \tfrac12(1, -1)$, and starting from rest means cosines only:
$$ \mathbf x(t) = \tfrac12\begin{pmatrix} 1\\ 1\end{pmatrix}\cos 4t + \tfrac12\begin{pmatrix} 1\\ -1\end{pmatrix}\cos 5t. $$

(h) With $\cos a + \cos b = 2\cos\frac{a+b}{2}\cos\frac{a-b}{2}$ and $\cos a - \cos b = -2\sin\frac{a+b}{2}\sin\frac{a-b}{2}$, $x_1 = \cos(4.5t)\cos(0.5t)$ and $x_2 = \sin(4.5t)\sin(0.5t)$.

(i) The slow factor $\cos(0.5t)$ is zero first at $t = \pi \approx 3.14$ s. Then $x_1(t) = 0$ and $x_2(t) = \sin(4.5\pi) = 1$ cm: the energy has moved completely to mass 2.

</details>

**Problem 2 (Ecology: a Leslie matrix).** A hypothetical insect population has two age classes. First-year females have on average 0.8 daughters each, and 60% of first-year females survive to a second year. Second-year females have 0.8 daughters each and then die. So $\mathbf x_{k+1} = L\mathbf x_k$ with

$$ L = \begin{pmatrix} 0.8 & 0.8\\ 0.6 & 0\end{pmatrix}. $$

(a) Find the eigenvalues of $L$.

(b) Find an eigenvector for the larger eigenvalue.

(c) What is the long-term growth rate?

(d) What is the stable age distribution?

(e) Show that $\mathbf w = (3, 2)$ satisfies $\mathbf w^{\mathsf T}L = 1.2\,\mathbf w^{\mathsf T}$.

(f) Show that $\mathbf w$ is perpendicular to the eigenvector of the other eigenvalue.

(g) Use (e) and (f) to show that $c_1 \ne 0$ in [[thm:ch6-power]] for every starting population that is nonnegative and not zero. *Hint:* multiply $\mathbf x_0 = c_1\mathbf v_1 + c_2\mathbf v_2$ on the left by $\mathbf w^{\mathsf T}$.

(h) This code runs the power method from $\mathbf x = (1, 0)$:

```python
import numpy as np

L = np.array([[0.8, 0.8], [0.6, 0.0]])
x = np.array([1.0, 0.0])
for k in range(1, 9):
    z = L @ x
    lam = x @ z / (x @ x)              # Rayleigh quotient
    x = z / np.linalg.norm(z)
    print(f"{k}   lam = {lam:.6f}   error = {lam - 1.2:+.2e}")
print("x =", x / x.sum())
```

It prints

```
1   lam = 0.800000   error = -4.00e-01
2   lam = 1.184000   error = -1.60e-02
3   lam = 1.182759   error = -1.72e-02
4   lam = 1.203332   error = +3.33e-03
5   lam = 1.198615   error = -1.38e-03
6   lam = 1.200431   error = +4.31e-04
7   lam = 1.199853   error = -1.47e-04
8   lam = 1.200049   error = +4.87e-05
x = [0.66671183 0.33328817]
```

From step 4 on, what is the ratio of successive errors?

(i) Explain the size and the sign of the ratio in (h) with [[thm:ch6-power]].

(j) Why is the rate in (h) not squared, as it was for the symmetric example in the chapter?

(k) About how many steps of the code in (h) give an error below $10^{-10}$?

<details><summary>Solution</summary>

(a) $\det(L - \lambda I) = \lambda^2 - 0.8\lambda - 0.48 = 0$, so $\lambda = (0.8 \pm \sqrt{0.64 + 1.92})/2 = (0.8 \pm 1.6)/2$: $\lambda_1 = 1.2$ and $\lambda_2 = -0.4$.

(b) From the second row of $(L - 1.2I)\mathbf v = \mathbf 0$, $0.6v_1 = 1.2v_2$, so $\mathbf v_1 = (2, 1)$.

(c) The population grows by 20% a year.

(d) In the long run two thirds of the females are in their first year.

(e) $\mathbf w^{\mathsf T}L = (3\cdot0.8 + 2\cdot0.6,\ 3\cdot0.8) = (3.6, 2.4) = 1.2\,(3, 2)$.

(f) For $\lambda_2 = -0.4$, the first row gives $1.2v_1 + 0.8v_2 = 0$, so $\mathbf v_2 = (-2, 3)$, and $\mathbf w^{\mathsf T}\mathbf v_2 = -6 + 6 = 0$. (In general, $1.2\,\mathbf w^{\mathsf T}\mathbf v_2 = \mathbf w^{\mathsf T}L\mathbf v_2 = -0.4\,\mathbf w^{\mathsf T}\mathbf v_2$ forces $\mathbf w^{\mathsf T}\mathbf v_2 = 0$.)

(g) If $\mathbf x_0 = c_1\mathbf v_1 + c_2\mathbf v_2$, then $\mathbf w^{\mathsf T}\mathbf x_0 = c_1\,\mathbf w^{\mathsf T}\mathbf v_1 = 8c_1$. Both entries of $\mathbf w$ are positive, so $\mathbf w^{\mathsf T}\mathbf x_0 > 0$ for any nonnegative, nonzero $\mathbf x_0$, and $c_1 > 0$.

(h) The ratios are about $-0.41$, $-0.31$, $-0.34$ and $-0.33$, approaching $\lambda_2/\lambda_1 = -0.4/1.2 = -1/3$. The last line is the stable age distribution of (d), $(2/3, 1/3)$.

(i) The size is $|\lambda_2/\lambda_1|$, and the sign alternates because $\lambda_2 < 0$, so the $\mathbf v_2$ part of the vector changes sign every step.

(j) A full answer can simply say that [[thm:ch6-power]] proves the squared rate only for a symmetric matrix, and $L$ is not symmetric. (For the curious: the squared rate needs the dominant right eigenvector to be a left eigenvector as well, as it is for a symmetric matrix. Here the left eigenvector is $\mathbf w = (3, 2)$ from (e), which is not parallel to $\mathbf v_1 = (2, 1)$.)

(k) From $4.87\times10^{-5}$ at step 8, another factor of about $2\times10^{-6}$ takes $\ln(4.9\times10^5)/\ln 3 \approx 12$ steps, so about 20 steps in all.

</details>

**Problem 3 (Neuroscience: principal components of two neurons).** Two neurons are recorded on five trials. Their firing rates, in spikes per second, are hypothetical:

| Trial | 1 | 2 | 3 | 4 | 5 |
|:--|:--|:--|:--|:--|:--|
| Neuron 1 | 23 | 19 | 17 | 21 | 20 |
| Neuron 2 | 12 | 8 | 10 | 10 | 10 |

(a) Center each neuron's rates, and compute the covariance matrix $C = X^{\mathsf T}X/(m - 1)$ of [[eq:pca]] by hand.

(b) Find the eigenvalues of $C$.

(c) Find the first principal component.

(d) What share of the variance does the first component explain?

(e) What is the score of trial 1 on the first component?

(f) A student runs

```python
import numpy as np

rates = np.array([[23, 12], [19, 8], [17, 10], [21, 10], [20, 10]], dtype=float)
X = rates - rates.mean(axis=0)
U, sig, Vt = np.linalg.svd(X, full_matrices=False)
explained = sig / np.sum(sig)
print("first component:", Vt[0])
print("share of variance:", explained)
```

and gets

```
first component: [-0.89442719 -0.4472136 ]
share of variance: [0.71010205 0.28989795]
```

The first component has the opposite sign to yours. Is that an error?

(g) The student's share of variance in (f) does not match your answer to (d). Find the bug, and correct the line.

<details><summary>Solution</summary>

(a) The means are 20 and 10. Centered, neuron 1 is $(3, -1, -3, 1, 0)$ and neuron 2 is $(2, -2, 0, 0, 0)$. The sums of squares are $20$ and $8$, and the sum of products is $3\cdot2 + (-1)(-2) = 8$. Dividing by $m - 1 = 4$ gives $C = \begin{pmatrix} 5 & 2\\ 2 & 2\end{pmatrix}$.

(b) $\lambda^2 - 7\lambda + 6 = 0$, so $\lambda = 6$ and $1$.

(c) For $\lambda = 6$, $-v_1 + 2v_2 = 0$, so the first component is $(2, 1)/\sqrt5 \approx (0.894, 0.447)$. The neurons rise and fall together, and along this component neuron 1 moves twice as far as neuron 2.

(d) It explains $6/7 \approx 86\%$ of the variance.

(e) The score of trial 1 is $(3, 2)\cdot(2, 1)/\sqrt5 = 8/\sqrt5 \approx 3.58$.

(f) The sign is not an error: if $\mathbf v$ is a principal component, so is $-\mathbf v$.

(g) The bug is in `explained`. The variance along component $i$ is $\sigma_i^2/(m - 1)$, so the line should be `explained = sig**2 / np.sum(sig**2)`. Here $\sigma_1 = \sqrt{4\cdot6} \approx 4.899$ and $\sigma_2 = \sqrt{4\cdot1} = 2$. The buggy line gives $4.899/6.899 \approx 0.710$; the correct one gives $24/28 \approx 0.857$.

</details>

**Problem 4 (Chemistry: a molecule with three shapes).** In a hypothetical model, a flexible molecule switches between three shapes A, B and C. It is observed once every nanosecond. From A it stays with probability 0.8 or moves to B. From B it stays with probability 0.8, or moves to A or to C with probability 0.1 each. From C it stays with probability 0.8 or moves to B. So $\mathbf p_{k+1} = P\mathbf p_k$ with

$$ P = \begin{pmatrix} 0.8 & 0.1 & 0\\ 0.2 & 0.8 & 0.2\\ 0 & 0.1 & 0.8\end{pmatrix}. $$

(a) Show that $\mathbf 1^{\mathsf T}\mathbf p_{k+1} = \mathbf 1^{\mathsf T}\mathbf p_k$ for any column-stochastic $P$, so the total probability stays 1.

(b) Find the steady state of this chain by hand.

(c) Use Gershgorin's theorem with column sums to give a second proof that every eigenvalue of a column-stochastic matrix has $|\lambda| \le 1$. *Hint:* column $j$ gives the disk $|z - P_{jj}| \le 1 - P_{jj}$. For $z$ in it, write $z = P_{jj} + (z - P_{jj})$ and use the triangle inequality $|a + b| \le |a| + |b|$ ([Appendix A.3](C-linear-algebra.html#complex)).

(d) For this $P$, what do the row-sum disks give?

(e) For this $P$, what do the column-sum disks give?

(f) Check that $(-1, 0, 1)$ is an eigenvector of $P$, and find its eigenvalue.

(g) For reference, the three eigenvalues of $P$ are $1$, $0.8$ and $0.6$. Starting in shape A, about how many nanoseconds pass before the distance to the steady state has shrunk by a factor of 1000?

<details><summary>Solution</summary>

(a) $\mathbf 1^{\mathsf T}P = \mathbf 1^{\mathsf T}$ because the columns add to 1, so $\mathbf 1^{\mathsf T}\mathbf p_{k+1} = \mathbf 1^{\mathsf T}P\mathbf p_k = \mathbf 1^{\mathsf T}\mathbf p_k$.

(b) For the steady state $(a, b, c)$, row 1 of $P\mathbf p = \mathbf p$ gives $0.8a + 0.1b = a$, so $b = 2a$. Row 3 gives $0.1b + 0.8c = c$, so $c = b/2 = a$. Then $a + 2a + a = 1$, and $\mathbf p = (0.25, 0.5, 0.25)$.

(c) Column $j$ gives the disk with center $P_{jj}$ and radius $\sum_{i\ne j}P_{ij} = 1 - P_{jj}$, using $P_{ij} \ge 0$. Every point of that disk has $|z| \le P_{jj} + (1 - P_{jj}) = 1$. So every eigenvalue, which lies in one of the disks, has $|\lambda| \le 1$.

(d) For this $P$, the row disks are $|z - 0.8| \le 0.1$, $\le 0.4$ and $\le 0.1$, which only give $|\lambda| \le 1.2$.

(e) The column disks are all $|z - 0.8| \le 0.2$. They give $|\lambda| \le 1$, and also $\operatorname{Re}\lambda \ge 0.6$, so no eigenvalue is near $-1$, and the chain cannot flip back and forth from step to step.

(f) $P(-1, 0, 1) = (-0.8,\ -0.2 + 0.2,\ 0.8) = 0.8\,(-1, 0, 1)$, so the eigenvalue is $0.8$.

(g) The slowest part of the distance to the steady state shrinks like $0.8^k$, and $0.8^k = 10^{-3}$ at $k = \ln 10^{-3}/\ln 0.8 \approx 31$ ns. (A simulation from $\mathbf p_0 = (1, 0, 0)$ is consistent with this: the sum of the absolute differences from the steady state falls from $1.5$ to about $0.001$ after 31 steps.)

</details>

**Problem 5 (Engineering: strain gauges and the SVD).** Three strain gauges on a beam record its response to two test loads. In hypothetical units, the readings form the matrix

$$ A = \begin{pmatrix} 3 & 3\\ 1 & 1\\ 1 & -1\end{pmatrix}, $$

with one row per gauge and one column per load.

(a) Compute $A^{\mathsf T}A$.

(b) Using (a), find the singular values of $A$ by hand.

(c) Find the singular vectors $\mathbf v_1$, $\mathbf v_2$, $\mathbf u_1$, $\mathbf u_2$ by hand.

(d) Find the best rank-1 approximation $A_1$.

(e) Check [[thm:ch6-eckart-young]] for $A_1$ in both norms.

(f) A colleague proposes the rank-1 matrix $B = \begin{pmatrix} 3 & 3\\ 1 & 1\\ 1 & 1\end{pmatrix}$, which matches five of the six readings exactly. Compute $\|A - B\|_2$ and compare it with the error of $A_1$.

(g) Find $\kappa_2(A)$.

(h) In a least-squares problem with this matrix, how many digits would the normal equations lose, compared with QR?

<details><summary>Solution</summary>

(a) $A^{\mathsf T}A = \begin{pmatrix} 11 & 9\\ 9 & 11\end{pmatrix}$.

(b) $A^{\mathsf T}A$ has eigenvalues $20$ and $2$. So $\sigma_1 = \sqrt{20} = 2\sqrt5 \approx 4.47$ and $\sigma_2 = \sqrt2 \approx 1.41$.

(c) The eigenvectors of $A^{\mathsf T}A$ are $\mathbf v_1 = (1, 1)/\sqrt2$ and $\mathbf v_2 = (1, -1)/\sqrt2$. Then $\mathbf u_1 = A\mathbf v_1/\sigma_1 = (6, 2, 0)/(\sqrt2\cdot2\sqrt5) = (3, 1, 0)/\sqrt{10}$ and $\mathbf u_2 = A\mathbf v_2/\sigma_2 = (0, 0, 2)/2 = (0, 0, 1)$. (Each pair $\mathbf u_i, \mathbf v_i$ may be multiplied by $-1$ together.)

(d) $A_1 = \sigma_1\mathbf u_1\mathbf v_1^{\mathsf T} = \frac{2\sqrt5}{\sqrt{10}\sqrt2}(3, 1, 0)^{\mathsf T}(1, 1) = \begin{pmatrix} 3 & 3\\ 1 & 1\\ 0 & 0\end{pmatrix}$.

(e) The error $A - A_1 = \begin{pmatrix} 0 & 0\\ 0 & 0\\ 1 & -1\end{pmatrix}$ is $\sigma_2\mathbf u_2\mathbf v_2^{\mathsf T}$. Its 2-norm is $\|(1, -1)\|_2 = \sqrt2 = \sigma_2$, and its Frobenius norm is $\sqrt{1 + 1} = \sqrt2$, which is $\sqrt{\sigma_2^2}$, since $\sigma_2$ is the only singular value left out.

(f) $A - B = \begin{pmatrix} 0 & 0\\ 0 & 0\\ 0 & -2\end{pmatrix}$, so $\|A - B\|_2 = 2 > \sqrt2$. Matching most entries is not the same as being close in norm, and the theorem guarantees that no rank-1 matrix beats $\sqrt2$.

(g) $\kappa_2(A) = \sigma_1/\sigma_2 = \sqrt{10} \approx 3.2$.

(h) The normal equations, with $\kappa_2(A^{\mathsf T}A) = 10$, lose about one digit in place of the half digit that QR loses. Both are harmless here.

</details>

**Problem 6 (Engineering: the lowest vibration frequency of a building).** A three-story frame, as in [Chapter 5, Problem 1](05-linear.html#practice), has the stiffness matrix

$$ K = \begin{pmatrix} 30 & -10 & 0\\ -10 & 20 & -10\\ 0 & -10 & 10\end{pmatrix} $$

in units of $10^7$ N/m, and each floor has mass $10^5$ kg. The vibration frequencies satisfy $\omega^2 = 100\lambda$ s$^{-2}$, where $\lambda$ is an eigenvalue of $K$. All numbers are hypothetical.

(a) Draw the Gershgorin disks of $K$.

(b) Using (a), what interval must contain the eigenvalues of $K$?

(c) Can Gershgorin's theorem alone show that $K$ is nonsingular?

(d) This code runs shifted inverse iteration ([[alg:inverse-iteration]]) with $\sigma = 0$:

```python
import numpy as np

K = np.array([[30.0, -10.0, 0.0], [-10.0, 20.0, -10.0], [0.0, -10.0, 10.0]])
sigma = 0.0
x = np.ones(3)
for k in range(1, 7):
    z = np.linalg.solve(K - sigma * np.eye(3), x)
    x = z / np.linalg.norm(z)
    lam = x @ K @ x
    print(f"{k}   lam = {lam:.8f}   residual = {np.linalg.norm(K @ x - lam * x):.1e}")
print("eigvalsh:", np.linalg.eigvalsh(K))
```

It prints

```
1   lam = 2.73381295   residual = 1.1e+00
2   lam = 2.68030558   residual = 1.2e-01
3   lam = 2.67950568   residual = 1.6e-02
4   lam = 2.67949217   residual = 2.1e-03
5   lam = 2.67949193   residual = 2.7e-04
6   lam = 2.67949192   residual = 3.7e-05
eigvalsh: [ 2.67949192 20.         37.32050808]
```

Which eigenvalue does it find, and why that one?

(e) Explain the factor by which the residual in (d) shrinks each step.

(f) What is the lowest frequency of the building in Hz?

(g) Which shift would you use to find the middle eigenvalue quickly?

(h) With the shift of (g), at what rate would the method converge?

(i) Another student writes `z = np.linalg.solve(K - sigma, x)`. With $\sigma = 0$ the output is the same. What does `K - sigma` compute when $\sigma = 2$?

(j) What is the correct line for the student in (i)?

<details><summary>Solution</summary>

(a) Row 1: $|z - 30| \le 10$, so $[20, 40]$ on the real line. Row 2: $|z - 20| \le 20$, so $[0, 40]$. Row 3: $|z - 10| \le 10$, so $[0, 20]$.

(b) $K$ is symmetric, so its eigenvalues are real ([[thm:ch6-spectral]]) and lie in $[0, 40]$.

(c) No. Gershgorin alone cannot exclude $\lambda = 0$, because two disks reach $0$. ($K$ is in fact positive definite, by the energy argument of Chapter 5, Problem 1.)

(d) It finds the smallest eigenvalue, $\lambda \approx 2.6795$, because with $\sigma = 0$ the eigenvalue of $K$ closest to the shift becomes the largest eigenvalue of $K^{-1}$.

(e) The power method on $K^{-1}$ converges at the rate $|\lambda_{\min} - \sigma|/|\lambda_{\text{next}} - \sigma| = 2.68/20 \approx 0.13$, and the residuals shrink by about that factor: $(1.6\times10^{-2})/(1.2\times10^{-1}) \approx 0.13$ and $(2.1\times10^{-3})/(1.6\times10^{-2}) \approx 0.13$.

(f) The lowest frequency is $\omega = 10\sqrt{2.6795} \approx 16.4$ rad/s, or $f = \omega/(2\pi) \approx 2.6$ Hz.

(g) For the middle eigenvalue $20$, take a shift near it, such as $\sigma = 19$.

(h) With $\sigma = 19$ the distances are $1$, $16.3$ and $18.3$, so the rate is about $1/16.3 \approx 0.06$ per step.

(i) `K - sigma` subtracts $\sigma$ from **every** entry, including the zeros, so for $\sigma = 2$ it is $\begin{pmatrix} 28 & -12 & -2\\ -12 & 18 & -12\\ -2 & -12 & 8\end{pmatrix}$, a different matrix.

(j) Only the diagonal should change: `z = np.linalg.solve(K - sigma * np.eye(3), x)`. With $\sigma = 0$ the two lines agree, so the test with $\sigma = 0$ cannot catch the bug.

</details>

**Problem 7 (Food science: a tasting panel).** A panel scored many fruit yogurts for sweetness and for fruit flavor. After the mean of each score was subtracted, the covariance matrix [[eq:pca]] of the two scores was (hypothetical data)
$$ C = \begin{pmatrix} 5 & 2 \\ 2 & 2 \end{pmatrix}. $$
Use $\sqrt5 = 2.236$.

(a) Find the eigenvalues of $C$.

(b) Find a unit eigenvector for the larger eigenvalue.

(c) What fraction of the total variance does the first principal component explain?

(d) A yogurt scored $1$ above the mean for sweetness and $3$ above the mean for fruit flavor. Find its score on the first principal component.

(e) Explain what the first principal component says about how the panel scored.

<details><summary>Solution</summary>

(a) $\det(C - \lambda I) = (5 - \lambda)(2 - \lambda) - 4 = \lambda^2 - 7\lambda + 6 = (\lambda - 6)(\lambda - 1)$, so the eigenvalues are $6$ and $1$.

(b) $(C - 6I)\mathbf v = \mathbf 0$ gives $-v_1 + 2v_2 = 0$, so $\mathbf v = (2, 1)/\sqrt5 \approx (0.894, 0.447)$. (Its negative is also correct.)

(c) $6/(6 + 1) = 6/7 \approx 86\%$.

(d) $(2 \times 1 + 1 \times 3)/\sqrt5 = 5/\sqrt5 = \sqrt5 \approx 2.24$.

(e) Both entries of $\mathbf v$ are positive, so along the main direction the two scores rise together: yogurts the panel found sweeter also tended to taste fruitier, and one number (about twice as much sweetness as fruit flavor) carries $86\%$ of the variation. The panel may be judging one overall impression more than two separate attributes. Part of the $86\%$ comes only from sweetness having the larger variance; with both scores standardized (the correlation matrix) the first component still explains $(1 + r)/2 \approx 82\%$ of the total, where $r = 2/\sqrt{5 \times 2} \approx 0.63$ is the correlation of the two scores.

</details>

## Assignments 5 and 6 {#assignment}

The assignments for this chapter are on their own pages. **[Assignment 5](assignment-5.html)** covers Chapters 5 and 6 in one notebook. **[Assignment 6](assignment-6.html)** returns to least squares from Chapter 3 and asks when the normal equations lose digits, and how QR or a change of variable avoids that.

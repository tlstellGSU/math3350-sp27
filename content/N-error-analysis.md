---
title: "Error Analysis and Conditioning"
---

::: {.callout .objectives title="After this appendix you can"}
- Model rounding with $\operatorname{fl}(x) = x(1+\delta)$, and carry the $\delta$'s through a short computation.
- Tell the forward error of an answer from its backward error, and compute both for a linear system.
- Compute the condition number of a function, a root and a linear system, and say what it predicts.
- Use "forward error $\lesssim$ condition number $\times$ backward error" to predict how many digits are correct.
- State what is and is not guaranteed about Gaussian elimination with partial pivoting.
- Choose a step size that balances truncation error against rounding error.
:::

The chapters meet rounding, conditioning and stability one at a time, where they are needed. This appendix puts the pieces in one place and adds the definitions and theorems that connect them. It refers back to the chapters rather than repeating them. Arguments are labeled **proof** when they are complete and **proof sketch** when a step is taken from a textbook. The standard reference for everything here is N. J. Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd edition (SIAM, 2002). L. N. Trefethen and D. Bau, *Numerical Linear Algebra* (SIAM, 1997), Lectures 12–15 and 20–22, is a shorter introduction.

Every computed answer has two separate sources of error:

- the **problem** may be sensitive, so that small changes in the data change the exact answer a lot. This is measured by a **condition number**, and no algorithm can remove it;
- the **algorithm** may add more error than the data deserve. An algorithm that does not is called **stable**.

The rest of the appendix makes these two ideas precise and shows how they combine.

```{.python .live .setup}
import numpy as np
import scipy.linalg as sla
```

## The floating-point model {#model}

[Chapter 1](01-foundations.html#floating-point) describes IEEE double precision. Its gap between 1 and the next number is the machine epsilon $\varepsilon = 2^{-52} \approx 2.2\times10^{-16}$, and rounding to nearest has relative error at most the **unit roundoff** $u = \varepsilon/2 = 2^{-53} \approx 1.1\times10^{-16}$. All of the analysis below uses only two facts, both stated in [[eq:rounding]]:

1. Storing a real number $x$ in the normal range gives $\operatorname{fl}(x) = x(1+\delta)$ with $\lvert\delta\rvert \le u$.
2. Each of $+$, $-$, $\times$, $\div$ (and `np.sqrt`) is correctly rounded: $\operatorname{fl}(x \circ y) = (x \circ y)(1+\delta)$, $\lvert\delta\rvert \le u$, with a different $\delta$ for every operation.

Functions such as `np.exp` and `np.sin` are not required by the IEEE standard to be correctly rounded, but in NumPy their relative error is a small multiple of $u$. The model ignores overflow and underflow; [Chapter 1](01-foundations.html#floating-point) shows where they begin.

**Carrying the $\delta$'s.** A computation of several steps collects one factor $(1+\delta_i)$ per rounding. For example, the computed value of $(a + b)\,c$ is

$$ \begin{gathered} \operatorname{fl}\big(\operatorname{fl}(a+b)\,c\big) = (a+b)(1+\delta_1)\,c\,(1+\delta_2) = (a+b)\,c\,(1+\theta), \\ \lvert\theta\rvert \le 2u + u^2. \end{gathered} $$

Products of many such factors appear in every error analysis. The bound used for them is

$$ \begin{gathered} \prod_{i=1}^{k}(1+\delta_i) = 1+\theta_k, \qquad \lvert\theta_k\rvert \le \gamma_k = \frac{ku}{1-ku}, \\ \text{if } \lvert\delta_i\rvert \le u \text{ and } ku < 1. \end{gathered} $$ {#eq:err-gamma}

<details class="proof"><summary>Proof</summary>

The product lies between $(1-u)^k \ge 1 - ku$ and $(1+u)^k \le e^{ku} \le 1/(1-ku)$. The last inequality is $e^{a}(1-a) \le 1$ for $0 \le a < 1$, which holds because $e^{a}(1-a)$ equals 1 at $a = 0$ and has derivative $-ae^{a} \le 0$. So $\lvert\theta_k\rvert \le \max\big(ku,\ \tfrac{1}{1-ku} - 1\big) = \gamma_k$.

</details>

For any practical $k$, $\gamma_k$ is $ku$ to many digits: even with $k = 10^9$, $ku \approx 1.1\times10^{-7}$.

## Forward and backward error {#backward}

Let an algorithm compute $\hat y$ as an approximation to $y = f(x)$.

- The **forward error** is the error in the answer: $\lvert\hat y - y\rvert$, or the relative forward error $\lvert\hat y - y\rvert/\lvert y\rvert$.
- The **backward error** is the smallest change in the data that would make $\hat y$ exactly right: the smallest $\lvert\Delta x\rvert/\lvert x\rvert$ with $\hat y = f(x + \Delta x)$.

The backward error asks "for which problem is this the exact answer?" If the answer is "a problem within rounding error of yours", the algorithm has done as well as the data allow. An algorithm is **backward stable** if, for every input, its backward error is at most a modest multiple of $u$.

**Example: one addition.** $\operatorname{fl}(a + b) = (a + b)(1+\delta) = a(1+\delta) + b(1+\delta)$. The computed sum is the exact sum of two numbers that differ from $a$ and $b$ by relative amounts at most $u$. Floating-point addition is backward stable. Its forward error is a different matter, as [[eq:cancellation]] showed: if $a \approx -b$, a relative change of $u$ in the data is a large relative change in $a + b$.

**Example: a linear system.** Let $\hat{\mathbf x}$ be any approximate solution of $A\mathbf x = \mathbf b$, with **residual** $\mathbf r = \mathbf b - A\hat{\mathbf x}$. If $(A + \Delta A)\hat{\mathbf x} = \mathbf b$, then $\Delta A\,\hat{\mathbf x} = \mathbf r$, so $\lVert\mathbf r\rVert \le \lVert\Delta A\rVert\,\lVert\hat{\mathbf x}\rVert$. The choice

$$ \Delta A = \frac{\mathbf r\,\hat{\mathbf x}^{\mathsf T}}{\hat{\mathbf x}^{\mathsf T}\hat{\mathbf x}} $$

satisfies $\Delta A\,\hat{\mathbf x} = \mathbf r$ and has $\lVert\Delta A\rVert_2 = \lVert\mathbf r\rVert_2/\lVert\hat{\mathbf x}\rVert_2$, so it is the smallest. (In the $\infty$-norm, take $\Delta A = \mathbf r\,\mathbf z^{\mathsf T}$, where $\mathbf z$ has a single nonzero entry, $1/\hat x_k$, at an index $k$ where $\lvert\hat x_k\rvert$ is largest. It gives $\lVert\Delta A\rVert_\infty = \lVert\mathbf r\rVert_\infty/\lVert\hat{\mathbf x}\rVert_\infty$.) Therefore the backward error of $\hat{\mathbf x}$, measured relative to $A$, is

$$ \eta(\hat{\mathbf x}) = \min\left\{\frac{\lVert\Delta A\rVert}{\lVert A\rVert} : (A + \Delta A)\hat{\mathbf x} = \mathbf b\right\} = \frac{\lVert\mathbf r\rVert}{\lVert A\rVert\,\lVert\hat{\mathbf x}\rVert}, $$ {#eq:err-backward-linear}

in the 2-norm and in the $\infty$-norm, for $\hat{\mathbf x} \ne \mathbf 0$. This is what a residual measures. A small *relative* residual says that the backward error is small. It says nothing by itself about the forward error, which is why [Chapter 5](05-linear.html#conditioning) found tiny residuals and wrong answers for the Hilbert matrix.

## Condition numbers of problems {#condition}

A condition number measures how much the exact answer can change when the data change. It belongs to the problem, not to any algorithm.

**Functions of one variable.** For $y = f(x)$ with $x \ne 0$ and $f(x) \ne 0$, Taylor's theorem gives $f(x + \Delta x) - f(x) \approx f'(x)\,\Delta x$. Dividing by $f(x)$ and writing $\Delta x$ relative to $x$:

$$ \begin{gathered} \frac{f(x+\Delta x) - f(x)}{f(x)} \approx \underbrace{\frac{x\,f'(x)}{f(x)}}_{\kappa_f(x)\ \text{with sign}}\cdot\frac{\Delta x}{x}, \\ \kappa_f(x) = \left\lvert\frac{x\,f'(x)}{f(x)}\right\rvert. \end{gathered} $$ {#eq:err-condition-function}

$\kappa_f(x)$ is the **relative condition number**. Some values:

| Problem | $\kappa_f(x)$ | Ill-conditioned when |
|:---|:---|:---|
| $\sqrt x$ | $\tfrac12$ | never |
| $e^x$ | $\lvert x\rvert$ | $\lvert x\rvert$ is large |
| $\ln x$ | $1/\lvert\ln x\rvert$ | $x \approx 1$ |
| $x - a$ | $\lvert x\rvert/\lvert x - a\rvert$ | $x \approx a$ (cancellation, [[eq:cancellation]]) |
| $\ln(1 + x)$ | $\dfrac{\lvert x\rvert}{(1+x)\lvert\ln(1+x)\rvert} \to 1$ as $x \to 0$ | $x$ near $-1$ |

The last row matters below: $\ln(1+x)$ is a well-conditioned problem for small $x$, even though the obvious way of computing it is not accurate.

**Roots.** If $f(r) = 0$ and $f$ is computed with an error of size $\eta$, the root moves by about $\eta/\lvert f'(r)\rvert$, which is [[eq:root-conditioning]]. The absolute condition number of a simple root is $1/\lvert f'(r)\rvert$. At a multiple root, $f'(r) = 0$, so the first-order formula breaks down, and the error grows like a root of $\eta$: for a double root, $f(x) \approx \tfrac12 f''(r)(x-r)^2$ gives $\lvert x - r\rvert \approx \sqrt{2\eta/\lvert f''(r)\rvert}$. Practice problem 5 shows the transition.

**Linear systems.** The condition number $\kappa(A) = \lVert A\rVert\,\lVert A^{-1}\rVert$ was introduced in [[eq:condition]] for errors in $\mathbf b$. Errors in $A$ matter too, because the backward error of a solver is an error in $A$ ([[eq:err-backward-linear]]). The same $\kappa(A)$ controls both:

::: {.theorem #thm:err-perturbation title="Perturbation of a linear system"}
Let $A$ be nonsingular, $\mathbf b \ne \mathbf 0$ and $A\mathbf x = \mathbf b$, and use any vector norm with its induced matrix norm. Suppose that $(A + \Delta A)(\mathbf x + \Delta\mathbf x) = \mathbf b + \Delta\mathbf b$, and write $\alpha = \lVert\Delta A\rVert/\lVert A\rVert$ and $\beta = \lVert\Delta\mathbf b\rVert/\lVert\mathbf b\rVert$. If $\kappa(A)\,\alpha < 1$, then $A + \Delta A$ is nonsingular and
$$ \frac{\lVert\Delta\mathbf x\rVert}{\lVert\mathbf x\rVert} \le \frac{\kappa(A)}{1 - \kappa(A)\,\alpha}\,\big(\alpha + \beta\big). $$
:::

<details class="proof"><summary>Proof</summary>

*Nonsingularity.* $A + \Delta A = A(I + A^{-1}\Delta A)$, and $\lVert A^{-1}\Delta A\rVert \le \lVert A^{-1}\rVert\,\lVert\Delta A\rVert = \kappa(A)\,\alpha < 1$. If $(I + A^{-1}\Delta A)\mathbf v = \mathbf 0$ with $\mathbf v \ne \mathbf 0$, then $\lVert\mathbf v\rVert = \lVert A^{-1}\Delta A\,\mathbf v\rVert < \lVert\mathbf v\rVert$, a contradiction. So $A + \Delta A$ is a product of two nonsingular matrices.

*The bound.* Subtract $A\mathbf x = \mathbf b$ from the perturbed equation:
$A\,\Delta\mathbf x = \Delta\mathbf b - \Delta A\,\mathbf x - \Delta A\,\Delta\mathbf x$. Multiply by $A^{-1}$ and take norms:

$$ \lVert\Delta\mathbf x\rVert \le \lVert A^{-1}\rVert\big(\lVert\Delta\mathbf b\rVert + \lVert\Delta A\rVert\,\lVert\mathbf x\rVert + \lVert\Delta A\rVert\,\lVert\Delta\mathbf x\rVert\big). $$

Divide by $\lVert\mathbf x\rVert$. Since $\lVert\mathbf b\rVert \le \lVert A\rVert\,\lVert\mathbf x\rVert$, the first term is at most $\lVert A^{-1}\rVert\,\lVert A\rVert\,\lVert\Delta\mathbf b\rVert/\lVert\mathbf b\rVert = \kappa(A)\,\beta$. The other two terms are $\kappa(A)\,\alpha$ and $\kappa(A)\,\alpha\,\lVert\Delta\mathbf x\rVert/\lVert\mathbf x\rVert$. So

$$ \frac{\lVert\Delta\mathbf x\rVert}{\lVert\mathbf x\rVert}\big(1 - \kappa(A)\,\alpha\big) \le \kappa(A)\,(\alpha + \beta), $$

and dividing by the positive number $1 - \kappa(A)\,\alpha$ gives the result.

</details>

With $\Delta A = 0$ this is [[eq:condition]]. In the 2-norm, $\kappa_2(A) = \sigma_1/\sigma_n$, the ratio of the largest to the smallest singular value ([Chapter 6](06-eigen.html#svd)).

**Other problems.** Two facts from the later chapters, stated here for reference:

- *Least squares.* Solving the normal equations works with $A^{\mathsf T}A$, and $\kappa_2(A^{\mathsf T}A) = \kappa_2(A)^2$, since the singular values of $A^{\mathsf T}A$ are $\sigma_i^2$. QR and the SVD avoid the extra squaring that the normal equations introduce, which is why library routines use them ([Chapter 6](06-eigen.html#qr-ls)). When the residual is small, the problem itself is only about as sensitive as $\kappa_2(A)$. When the residual is large, the problem's own sensitivity contains a $\kappa_2(A)^2$ term that no algorithm removes (Trefethen and Bau, Lecture 18; Higham, Chapter 20).
- *Eigenvalues.* For a symmetric matrix, each eigenvalue moves by at most $\lVert\Delta A\rVert_2$ when $A$ changes to a symmetric $A + \Delta A$ (Weyl's inequality), so symmetric eigenvalue problems are well conditioned in the absolute sense. Nonsymmetric ones need not be: the eigenvalues of $\begin{pmatrix} 0 & 1\\ s & 0\end{pmatrix}$ are $\pm\sqrt s$. At $s = 0$ both are $0$; changing $s$ to $10^{-16}$ moves them to $\pm10^{-8}$, a change $10^8$ times larger than the change in the matrix.

## Stability of algorithms {#stability}

### Forward error from backward error

The two kinds of error are connected by the condition number. For a scalar problem:

::: {.theorem #thm:err-rule title="Forward error, condition number and backward error"}
Let $x \ne 0$ and $f(x) \ne 0$, let $\eta \ge 0$, and suppose that $f$ is twice continuously differentiable on $I = [x - \eta\lvert x\rvert,\ x + \eta\lvert x\rvert]$, with $M = \max_I\lvert f''\rvert$. If $\hat y = f(x + \Delta x)$ with $\lvert\Delta x\rvert \le \eta\lvert x\rvert$, then
$$ \frac{\lvert\hat y - f(x)\rvert}{\lvert f(x)\rvert} \le \kappa_f(x)\,\eta + \frac{M x^2}{2\lvert f(x)\rvert}\,\eta^2. $$
:::

<details class="proof"><summary>Proof</summary>

By Taylor's theorem with the Lagrange remainder, $f(x + \Delta x) - f(x) = f'(x)\,\Delta x + \tfrac12 f''(\xi)\,\Delta x^2$ for some $\xi$ between $x$ and $x + \Delta x$, so $\xi \in I$. Divide by $\lvert f(x)\rvert$ and use $\lvert\Delta x\rvert \le \eta\lvert x\rvert$:

$$ \frac{\lvert\hat y - f(x)\rvert}{\lvert f(x)\rvert} \le \frac{\lvert f'(x)\rvert\,\lvert x\rvert}{\lvert f(x)\rvert}\,\eta + \frac{M\,x^2}{2\lvert f(x)\rvert}\,\eta^2 = \kappa_f(x)\,\eta + \frac{M x^2}{2\lvert f(x)\rvert}\,\eta^2. $$

</details>

To first order in $\eta$ this is the rule of thumb used throughout the course:

$$ \text{forward error} \;\lesssim\; \text{condition number} \times \text{backward error}. $$ {#eq:err-rule}

A backward stable algorithm has $\eta$ a small multiple of $u$, so it loses about $\log_{10}\kappa$ digits and no more. For a linear system, [[thm:err-perturbation]] with $\Delta\mathbf b = \mathbf 0$ and $\alpha = \eta(\hat{\mathbf x})$ from [[eq:err-backward-linear]] is the same statement, with no Taylor remainder: $\lVert\hat{\mathbf x} - \mathbf x\rVert/\lVert\mathbf x\rVert \le \kappa(A)\,\eta/(1 - \kappa(A)\,\eta)$.

**A well-conditioned problem, an unstable algorithm.** For small $x$, $\ln(1 + x)$ has condition number close to 1. Computing `np.log(1 + x)` first rounds $1 + x$, which changes $x$ by a relative amount up to $u/\lvert x\rvert$; that is a backward error of $u/\lvert x\rvert$, not of $u$. The library function `np.log1p` avoids forming $1 + x$. Such small arguments occur, for example, in radiometric dating, where the age is $t = \ln(1 + D/P)/\lambda$ and the daughter-to-parent ratio $D/P$ of a very young sample is tiny:

```{.python .live}
# ln(1 + x): exact for small x is x - x^2/2 + x^3/3 - ...
print("     x          log(1 + x) rel. error   log1p(x) rel. error")
for x in [1e-4, 1e-8, 1e-12, 1e-15]:
    exact = x - x**2 / 2 + x**3 / 3 - x**4 / 4 + x**5 / 5   # enough terms for these x
    print(f"{x:8.0e}   {abs(np.log(1 + x) - exact) / exact:16.1e}   {abs(np.log1p(x) - exact) / exact:16.1e}")
```

The error of the first column grows like $u/x$, as predicted. The problem never changed; only the algorithm did.

### Example: recursive summation

Adding $x_1, \ldots, x_n$ from left to right, as in the loops of [Chapter 1](01-foundations.html#floating-point), is the simplest algorithm with many roundings.

::: {.theorem #thm:err-sum title="Error of recursive summation"}
Let $\hat s$ be the result of $s \gets x_1$, then $s \gets \operatorname{fl}(s + x_i)$ for $i = 2, \ldots, n$, in arithmetic that satisfies [[eq:rounding]], and suppose that $(n-1)u < 1$. Then
$$ \hat s = \sum_{i=1}^n x_i\,(1 + \theta^{(i)}), \qquad \lvert\theta^{(i)}\rvert \le \gamma_{n-1}, $$
so the backward error is at most $\gamma_{n-1}$ in each $x_i$, and
$$ \Big\lvert\hat s - \sum_{i=1}^n x_i\Big\rvert \le \gamma_{n-1}\sum_{i=1}^n\lvert x_i\rvert. $$
:::

<details class="proof"><summary>Proof</summary>

Write $\hat s_1 = x_1$ and $\hat s_i = (\hat s_{i-1} + x_i)(1 + \delta_i)$ with $\lvert\delta_i\rvert \le u$, for $i = 2, \ldots, n$. Unrolling the recursion,

$$ \hat s = \hat s_n = x_1\prod_{k=2}^{n}(1 + \delta_k) + \sum_{i=2}^{n} x_i\prod_{k=i}^{n}(1 + \delta_k). $$

The term $x_1$ is multiplied by $n - 1$ factors, and $x_i$ for $i \ge 2$ by $n - i + 1 \le n - 1$ factors. By [[eq:err-gamma]], each product is $1 + \theta^{(i)}$ with $\lvert\theta^{(i)}\rvert \le \gamma_{n-i+1} \le \gamma_{n-1}$ (and $\le \gamma_{n-1}$ for $i = 1$), since $\gamma_k$ increases with $k$. This is the first claim. The second follows from $\hat s - \sum x_i = \sum x_i\,\theta^{(i)}$ and the triangle inequality.

</details>

So recursive summation is backward stable, with a backward error that grows like $nu$. Dividing the forward bound by $\lvert\sum x_i\rvert$ gives

$$ \frac{\lvert\hat s - s\rvert}{\lvert s\rvert} \le \gamma_{n-1}\,\frac{\sum\lvert x_i\rvert}{\lvert\sum x_i\rvert}, $$

which is backward error times the condition number of summation, $\sum\lvert x_i\rvert/\lvert\sum x_i\rvert$, as [[eq:err-rule]] predicts. For $n = 2$ the condition number is [[eq:cancellation]]'s factor. For positive numbers it equals 1, and the bound is the "about $nu$" of [Chapter 1](01-foundations.html#floating-point). Pairwise summation (used by `np.sum`) and compensated summation ([[alg:kahan]]) reduce the factor $\gamma_{n-1}$; neither can change the condition number.

### Gaussian elimination with partial pivoting

[Chapter 5](05-linear.html#pivoting) showed that elimination without pivoting can fail badly, and that partial pivoting ([[alg:lu]]) keeps every multiplier at most 1 in size. [[thm:ch5-backward]] stated the backward-error bound with an unspecified constant $c_n$ and the growth factor $\rho_n$; here is the version with explicit constants. (Chapter 5 writes the perturbation as $\delta A$; this appendix writes $\Delta A$.) What controls the backward error is how large the entries become *during* elimination. Let $a^{(k)}_{ij}$ be the entries of the computed matrix after step $k$ of elimination, with $a^{(1)}_{ij} = a_{ij}$. The **growth factor** is

$$ \rho_n = \frac{\max_{i,j,k}\lvert a^{(k)}_{ij}\rvert}{\max_{i,j}\lvert a_{ij}\rvert} \ge 1. $$ {#eq:err-growth}

::: {.theorem #thm:err-gepp title="Backward error of Gaussian elimination with partial pivoting"}
Let $A$ be an $n\times n$ nonsingular matrix, and suppose that elimination with partial pivoting ([[alg:lu]]), followed by forward and back substitution ([[alg:substitution]]), runs to completion in arithmetic that satisfies [[eq:rounding]], with $3nu < 1$. Then the computed solution $\hat{\mathbf x}$ of $A\mathbf x = \mathbf b$ satisfies $(A + \Delta A)\,\hat{\mathbf x} = \mathbf b$ with
$$ \lVert\Delta A\rVert_\infty \le n^2\,\gamma_{3n}\,\rho_n\,\lVert A\rVert_\infty \approx 3n^3\rho_n\,u\,\lVert A\rVert_\infty, $$
where $\rho_n$ is the growth factor [[eq:err-growth]]. In exact arithmetic partial pivoting gives $\rho_n \le 2^{n-1}$, and there are matrices for which $\rho_n = 2^{n-1}$.
:::

<details class="proof"><summary>Proof sketch</summary>

*The backward error.* The core is a componentwise result proved in Higham, Chapter 9: if elimination (on the row-exchanged matrix) produces computed factors $\hat L$ and $\hat U$, and substitution produces $\hat{\mathbf x}$, then $(A + \Delta A)\hat{\mathbf x} = \mathbf b$ with $\lvert\Delta A\rvert \le \gamma_{3n}\,\lvert\hat L\rvert\,\lvert\hat U\rvert$, entry by entry. Its proof applies [[eq:err-gamma]] to each inner product in elimination and substitution, and is too long for this appendix. Given that result, take $\infty$-norms. With partial pivoting every $\lvert\hat l_{ij}\rvert \le 1$, so $\lVert\hat L\rVert_\infty \le n$. Every entry of $\hat U$ is one of the $a^{(k)}_{ij}$, so it is at most $\rho_n\max\lvert a_{ij}\rvert \le \rho_n\lVert A\rVert_\infty$, and $\lVert\hat U\rVert_\infty \le n\rho_n\lVert A\rVert_\infty$. Multiplying gives the bound.

*The growth bound* (exact arithmetic). One step of elimination sets $a^{(k+1)}_{ij} = a^{(k)}_{ij} - l_{ik}\,a^{(k)}_{kj}$ with $\lvert l_{ik}\rvert \le 1$, so the largest entry at most doubles at each of the $n - 1$ steps. The matrix with 1 on the diagonal, $-1$ everywhere below it, and 1 in the last column attains $2^{n-1}$: if ties between pivot candidates are broken in favor of the first row (as LAPACK does), no row exchanges occur, and the last column doubles at each step.

</details>

**What this does and does not say.** The bound is a backward error of size $\rho_n u$ times a polynomial in $n$. Partial pivoting is therefore backward stable *for matrices whose growth factor is modest*, and it is not backward stable unconditionally: for the matrix in the proof, $\rho_n = 2^{n-1}$, and the backward error becomes large while $\kappa(A)$ stays small. Such matrices are very rare in practice, and experiments with random matrices give small growth factors (Trefethen and Bau, Lecture 22). That is why every library uses partial pivoting. The bound is a worst case, and observed backward errors are usually much smaller. Cholesky factorization of a symmetric positive definite matrix has no growth problem at all, and is backward stable without pivoting.

The next box measures the backward error [[eq:err-backward-linear]], the forward error and $\kappa_2$ for `np.linalg.solve`, which calls LAPACK's partial-pivoting routine. First the Hilbert matrix of [Chapter 5](05-linear.html#conditioning), which is ill-conditioned but causes no growth; then the matrix from the proof of [[thm:err-gepp]], which is well conditioned but has growth $2^{n-1}$:

```{.python .live}
def report(A, name):
    rng = np.random.default_rng(0)
    x_true = rng.standard_normal(len(A))
    b = A @ x_true
    x = np.linalg.solve(A, b)
    r = b - A @ x
    eta = np.linalg.norm(r, 2) / (np.linalg.norm(A, 2) * np.linalg.norm(x, 2))  # backward error
    fwd = np.linalg.norm(x - x_true, 2) / np.linalg.norm(x_true, 2)
    kappa = np.linalg.cond(A, 2)
    print(f"{name:14s} kappa {kappa:8.1e}   backward {eta:8.1e}   forward {fwd:8.1e}   kappa*backward {kappa * eta:8.1e}")

for n in [5, 8, 11]:
    report(sla.hilbert(n), f"Hilbert n={n}")
for n in [20, 35, 50]:
    W = np.eye(n) - np.tril(np.ones((n, n)), -1)
    W[:, -1] = 1.0
    report(W, f"growth n={n}")
```

For the Hilbert matrices the backward error stays at or below $u$, and the forward error is of the size of $\kappa \times$ backward error: the problem is to blame. For the growth matrices $\kappa$ is below 30, yet the backward error grows by more than 8 orders of magnitude from $n = 20$ to $n = 50$, along with $\rho_n = 2^{n-1}$: the algorithm is to blame. In every row the forward error is at most about $\kappa\eta$, as [[eq:err-rule]] predicts. This is a comparison of sizes, not an exact check of [[thm:err-perturbation]]: $\mathbf b$ = `A @ x_true` and the residual are themselves computed with rounding, so `x_true` is the exact solution only to within those errors. Change 50 to 60: the backward error reaches a few percent, $\kappa\eta$ exceeds 1, and the computed solution has no correct digits.

### Three meanings of "stable"

The word is used for three different things in this course, and they should not be confused.

| Term | Is a property of | Means | Where |
|:---|:---|:---|:---|
| backward stable | an algorithm, in floating point | the computed answer is the exact answer for slightly changed data | this appendix; [Chapter 5](05-linear.html#pivoting) |
| absolutely stable (step $h$) | an ODE method applied to $y' = \lambda y$ | $\lvert R(h\lambda)\rvert \le 1$, so errors do not grow from step to step | [[eq:amplification]], [Chapter 8](08-odes.html#stiff) |
| stable discretization | a family of discrete problems as $h \to 0$ | the inverses of the discrete operators stay bounded, so $O(h^p)$ errors in the equations give $O(h^p)$ errors in the solution | [Chapter 8](08-odes.html#bvp) |

The first is about rounding. The other two are about how errors of any kind, including truncation errors, propagate.

## Truncation versus rounding {#truncation}

Most methods replace a limit by a finite step $h$, which makes a **truncation error** that shrinks with $h$. Rounding error usually *grows* as $h$ shrinks. The total error is then a sum of the form

$$ E(h) \approx A\,h^p + \frac{B\,u}{h^q}, \qquad A, B > 0. $$ {#eq:err-balance}

Setting $E'(h) = pAh^{p-1} - qBu\,h^{-q-1} = 0$ gives the best step and the smallest error:

$$ \begin{aligned} h^* &= \left(\frac{qBu}{pA}\right)^{1/(p+q)} \propto u^{1/(p+q)}, \\ E(h^*) &= \left(1 + \frac pq\right)A\,(h^*)^p \propto u^{p/(p+q)}. \end{aligned} $$ {#eq:err-best-step}

(At $h^*$ the two terms are in the ratio $Ah^p : Bu h^{-q} = q : p$, which gives the formula for $E(h^*)$.) The exponent $p/(p+q)$ is the fraction of the 16 digits that the method can deliver. For finite differences of [Chapter 4](04-calculus.html#vcurve), with $\lvert f\rvert$ and the derivatives of order 1:

| Formula | $A$ | $Bu$ | $h^*$ | $E(h^*)$ | digits |
|:---|:---|:---|:---|:---|:---|
| forward difference, $p = 1$, $q = 1$ | $\tfrac12\lvert f''\rvert$ | $2u\lvert f\rvert$ | $2\sqrt{u} \approx 2\times10^{-8}$ | $2\sqrt{u} \approx 2\times10^{-8}$ | 1/2 |
| centered difference, $p = 2$, $q = 1$ | $\tfrac16\lvert f'''\rvert$ | $u\lvert f\rvert$ | $(3u)^{1/3} \approx 7\times10^{-6}$ | $\approx 2\times10^{-11}$ | 2/3 |
| second difference, $p = 2$, $q = 2$ | $\tfrac1{12}\lvert f^{(4)}\rvert$ | $4u\lvert f\rvert$ | $(48u)^{1/4} \approx 3\times10^{-4}$ | $\approx 1\times10^{-8}$ | 1/2 |
| centered + Richardson, $p = 4$, $q = 1$ | | | $\propto u^{1/5} \approx 6\times10^{-4}$ | $\propto u^{4/5}$ | 4/5 |

The first two rows are [[eq:total-error]] and [[eq:best-step]] and the sentence after them. The last row is why [[alg:differentiate]] chooses $h = u^{1/5}L$. For $\sin$, take the worst case of the observed V-curves of [Chapter 4](04-calculus.html#vcurve) over 1001 points $x$ in $[0.5, 1.5]$, with steps $h = 10^{-12}, 10^{-11.95}, \ldots, 10^{-3}$. The forward difference has its minimum near $h = 1.4\times10^{-8}$, with error $1.4\times10^{-8}$. The centered difference has its minimum near $h = 6\times10^{-6}$, with error $1\times10^{-11}$. Both are in line with the table. The model is an estimate, not a bound: it leaves out the rounding of the argument $x \pm h$ itself and the last-bit error of `sin`. Over these points the observed error is at most 1.4 times the model for the forward difference and 1.8 times for the centered one, and for most steps it is far below the model, because rounding errors partly cancel.

**For differential equations,** a method of order $p$ has global truncation error $O(h^p)$ and takes $T/h$ steps, each with a rounding error of order $u$. With $p = 4$ and $q = 1$, [[eq:err-best-step]] puts the balance for RK4 at an error of order $u^{4/5} \approx 10^{-13}$, more accuracy than most applications ask for. In double precision, rounding is therefore rarely what limits an ODE solver; cost and stability ([Chapter 8](08-odes.html#stiff)) are. In single precision ($u = 2^{-24} \approx 6\times10^{-8}$) the balance moves to much larger $h$, as practice problem 6 shows for difference quotients.

## Summary {#summary}

| Problem | Condition number | Stable algorithm | Backward error | Where |
|:---|:---|:---|:---|:---|
| storing $x$, one operation | 1 | correctly rounded arithmetic | $\le u$ | [[eq:rounding]] |
| $y = f(x)$ | $\lvert xf'(x)/f(x)\rvert$ | depends on $f$ (e.g. `log1p`, `expm1`) | | [[eq:err-condition-function]] |
| $a - b$ | $(\lvert a\rvert + \lvert b\rvert)/\lvert a - b\rvert$ | one subtraction | $\le u$ | [[eq:cancellation]] |
| $\sum x_i$ | $\sum\lvert x_i\rvert/\lvert\sum x_i\rvert$ | recursive, pairwise, compensated | $\le\gamma_{n-1}$ (recursive) | [[thm:err-sum]] |
| simple root $r$ (absolute) | $1/\lvert f'(r)\rvert$ | bisection, Newton, Brent | | [[eq:root-conditioning]] |
| $A\mathbf x = \mathbf b$ | $\kappa(A) = \lVert A\rVert\,\lVert A^{-1}\rVert$ | LU with partial pivoting; Cholesky (SPD) | $\lesssim c_n\rho_n u$ | [[thm:err-gepp]] |
| least squares | $\approx\kappa_2(A)$ for a small residual, up to $\kappa_2(A)^2$ for a large one (normal equations: always $\kappa_2(A)^2$) | QR, SVD | | [Chapter 6](06-eigen.html#qr-ls) |
| symmetric eigenvalues (absolute) | 1, in the 2-norm | `eigh` | | [Chapter 6](06-eigen.html) |
| derivative by differences | | best $h \propto u^{1/(p+q)}$ | | [[eq:err-best-step]] |

The three formulas to remember:

- forward error $\lesssim$ condition number $\times$ backward error ([[eq:err-rule]], [[thm:err-perturbation]]);
- backward error of an approximate solution $= \lVert\mathbf r\rVert/(\lVert A\rVert\,\lVert\hat{\mathbf x}\rVert)$ ([[eq:err-backward-linear]]);
- you lose about $\log_{10}\kappa$ digits with a stable algorithm, and more with an unstable one.

## Practice {#practice}

These are written at the scope of an exam question, to be done by hand. The numbers in problems 3–6 are made up.

**1. (Chemistry: an acid that is almost fully dissociated.)** An acid HA with dissociation constant $K_a = 1.0\times10^{-2}$ (about that of the hydrogen sulfate ion, HSO$_4^-$) is dissolved at $C = 1.0\times10^{-5}$ mol/L. Ignoring the ions from water itself, $x = [\mathrm H^+]$ satisfies $x^2/(C - x) = K_a$, that is,
$$ x^2 + K_a x - K_aC = 0, \qquad x = \frac{-K_a + \sqrt{K_a^2 + 4K_aC}}{2}. $$

(a) Here $\sqrt{K_a^2 + 4K_aC} \approx K_a + 2C$. Use [[eq:cancellation]] to estimate how much the subtraction in the formula can amplify rounding errors.

(b) Using the factor from (a), estimate the relative error to expect in single precision ($u = 2^{-24} \approx 6.0\times10^{-8}$).

(c) Show that the same root is $x = \dfrac{2K_aC}{K_a + \sqrt{K_a^2 + 4K_aC}}$.

(d) Explain why the form in (c) has no cancellation.

(e) The code below computes $x$ both ways in single precision. Read it; its output is printed under it.

```python
Ka, C = np.float32(1.0e-2), np.float32(1.0e-5)
print(f"standard formula: {(-Ka + np.sqrt(Ka*Ka + 4*Ka*C)) / 2:.7e}")
print(f"rewritten:        {2*Ka*C / (Ka + np.sqrt(Ka*Ka + 4*Ka*C)):.7e}")
```
```
standard formula: 9.9900682e-06
rewritten:        9.9900196e-06
```

Which line do you trust?

(f) How many digits of the line you did not trust in (e) are correct?

(g) Use $x \approx C(1 - C/K_a)$ to estimate the relative condition number of $x$ as a function of $C$.

(h) Using (g), decide whether the trouble is in the problem or in the method.

<details><summary>Solution</summary>

(a) The subtraction is $a - b$ with $a = \sqrt{K_a^2 + 4K_aC} \approx K_a + 2C$ and $b = K_a$. By [[eq:cancellation]] it amplifies relative errors by $(|a| + |b|)/|a - b| \approx 2K_a/(2C) = K_a/C = 1000$.

(b) The square root carries a rounding error of order $u$, so expect a relative error up to about $1000u \approx 6\times10^{-5}$: of the 7 or so digits single precision holds, only about 4 are guaranteed.

(c) Multiply top and bottom by $K_a + \sqrt{K_a^2 + 4K_aC}$: the numerator becomes $(K_a^2 + 4K_aC) - K_a^2 = 4K_aC$, and dividing by 2 gives the formula. (Equivalently, the product of the two roots is $-K_aC$, and the other root is $(-K_a - \sqrt{\cdots})/2$, which has no cancellation.)

(d) Every operation now adds or multiplies positive numbers, so each contributes a relative error of at most about $u$.

(e) Trust the rewritten line.

(f) The exact root is $9.99002\times10^{-6}$, so the standard formula has relative error $4.8\times10^{-6}$: 5 correct digits, within the estimate of (b).

(g) $x \approx C(1 - C/K_a)$ gives $\kappa = |C\,x'(C)/x| \approx 1$, so a small change in $C$ makes the same small relative change in $x$.

(h) By (g), the problem is well conditioned. The digits were lost by the method, not the problem. (The acid is $99.9\%$ dissociated, and the pH is $5.00$.)

</details>

**2. (Astronomy: relativistic correction.)** Earth moves around the Sun at about $v = 3.0\times10^4$ m/s. The relativistic kinetic energy is $mc^2(\gamma - 1)$ with $\gamma = 1/\sqrt{1 - \beta^2}$ and $\beta = v/c$. A student runs

```python
c = 299_792_458.0
v = 3.0e4
b2 = (v / c)**2
g = 1 / np.sqrt(1 - b2)
print(f"{g - 1:.12e}")
print(f"{b2 * g**2 / (1 + g):.12e}")
```

and gets

```
5.006925318796e-09
5.006925289845e-09
```

(a) Show that $\gamma - 1 = \beta^2\gamma^2/(1 + \gamma)$ in exact arithmetic.

(b) Use [[eq:cancellation]] to estimate the relative error of the first line.

(c) Using (b), say how many digits of the first line you can trust.

(d) Which line is more accurate?

(e) Explain why that line is more accurate.

(f) Check the answer against $\gamma - 1 \approx \beta^2/2$.

<details><summary>Solution</summary>

(a) $(\gamma - 1)(\gamma + 1) = \gamma^2 - 1 = \dfrac{1 - (1 - \beta^2)}{1 - \beta^2} = \beta^2\gamma^2$. Divide by $\gamma + 1$.

(b) $\gamma \approx 1$ carries a relative error of order $u$. With $a = \gamma$, $b = 1$, the factor in [[eq:cancellation]] is $(\lvert\gamma\rvert + 1)/(\gamma - 1) \approx 2/(5\times10^{-9}) = 4\times10^8$, so the relative error can be about $4\times10^8\times1.1\times10^{-16} \approx 4\times10^{-8}$.

(c) Only the first 7 or so digits can be trusted. The two printed lines indeed agree only to 7 digits.

(d) The second line.

(e) The second line has no subtraction of nearly equal numbers. Every step is a product, a quotient or a sum of positive numbers, so its relative error is a few $u$.

(f) $\beta = 1.0007\times10^{-4}$ and $\beta^2/2 = 5.0069\times10^{-9}$, which matches both lines to the digits that first-order theory can check. The next term, $\tfrac38\beta^4 \approx 3.8\times10^{-17}$, is a relative change of about $7.5\times10^{-9}$, so $\beta^2/2$ confirms only the first 7 or 8 digits. Confirming every printed digit of the second line needs $\gamma - 1$ to 12 digits, $5.00692528985\times10^{-9}$ (computed in extended precision), which is not expected by hand.

</details>

**3. (Geology: mixing of two sediment sources.)** A sample is a mixture of sediment from two sources, in fractions $f_1 + f_2 = 1$. A trace element has concentration 10 ppm in source 1 and 11 ppm in source 2, and 10.4 ppm in the sample, so

$$ \begin{pmatrix} 1 & 1\\ 10 & 11\end{pmatrix}\begin{pmatrix} f_1\\ f_2\end{pmatrix} = \begin{pmatrix} 1\\ 10.4\end{pmatrix}. $$

(a) Solve the system.

(b) Compute $\kappa_\infty(A)$.

(c) The sample concentration is uncertain by $\pm0.1$ ppm. Use [[eq:condition]] to bound the relative change in $\mathbf f$.

(d) Find the actual change in $\mathbf f$ when the concentration is 10.5 ppm.

(e) Write $c$ for the sample concentration. Show that $f_2 = (c - 10)/(11 - 10)$.

(f) Using (e), explain in one sentence what makes this problem ill-conditioned.

<details><summary>Solution</summary>

(a) $\det A = 11 - 10 = 1$, so $A^{-1} = \begin{pmatrix} 11 & -1\\ -10 & 1\end{pmatrix}$ and $\mathbf f = A^{-1}(1, 10.4)^{\mathsf T} = (0.6, 0.4)$.

(b) With $A^{-1}$ from (a), $\lVert A\rVert_\infty = 21$ (row 2), $\lVert A^{-1}\rVert_\infty = 12$ (row 1), so $\kappa_\infty = 252$.

(c) $\lVert\Delta\mathbf b\rVert_\infty/\lVert\mathbf b\rVert_\infty = 0.1/10.4 \approx 0.0096$, so the bound is $252\times0.0096 \approx 2.4$: the fractions could be entirely wrong.

(d) With $c = 10.5$, $\mathbf f = (0.5, 0.5)$, a change of $0.1/0.6 \approx 17\%$ in the $\infty$-norm. The bound is not attained, but a 1% error in the data has become a 17% error in the answer.

(e) Subtract 10 times the first equation from the second: $(11 - 10)f_2 = c - 10$.

(f) The error in $c$ is divided by the difference of the two source concentrations, which is small; the two columns of $A$ are nearly parallel.

</details>

**4. (Neuroscience: a two-compartment neuron.)** A current $\mathbf I = (5, 0)$ pA is injected into a neuron with two compartments, a soma and a dendrite. Their steady-state voltages $\mathbf V$ (in mV, relative to rest) satisfy $G\mathbf V = \mathbf I$ with conductance matrix $G = \begin{pmatrix} 3 & -1\\ -1 & 2\end{pmatrix}$ nS. A program returns $\hat{\mathbf V} = (2.01, 0.99)$.

(a) Compute the residual $\mathbf r = \mathbf I - G\hat{\mathbf V}$.

(b) Compute the backward error $\eta = \lVert\mathbf r\rVert_\infty/(\lVert G\rVert_\infty\lVert\hat{\mathbf V}\rVert_\infty)$.

(c) Compute $\kappa_\infty(G)$.

(d) Use [[thm:err-perturbation]] to bound the relative forward error.

(e) Solve the system exactly.

(f) Using (e), compare the actual forward error with the bound from (d).

<details><summary>Solution</summary>

(a) $G\hat{\mathbf V} = (6.03 - 0.99,\ -2.01 + 1.98) = (5.04, -0.03)$, so $\mathbf r = (-0.04, 0.03)$.

(b) $\lVert G\rVert_\infty = 4$, $\lVert\hat{\mathbf V}\rVert_\infty = 2.01$, so $\eta = 0.04/(4\times2.01) \approx 0.0050$.

(c) $\det G = 5$, $G^{-1} = \tfrac15\begin{pmatrix} 2 & 1\\ 1 & 3\end{pmatrix}$, $\lVert G^{-1}\rVert_\infty = 4/5$, $\kappa_\infty = 3.2$.

(d) With $\alpha = \eta$ and $\beta = 0$: relative error $\le 3.2\times0.0050/(1 - 3.2\times0.0050) \approx 0.016$.

(e) $\mathbf V = G^{-1}\mathbf I = (2, 1)$ mV.

(f) $\lVert\hat{\mathbf V} - \mathbf V\rVert_\infty/\lVert\mathbf V\rVert_\infty = 0.01/2 = 0.005$, below the bound of 0.016. The matrix is well conditioned, so a small backward error means a small forward error.

</details>

**5. (Biology: harvesting a population.)** A fish population with logistic growth (rate 1 per year, carrying capacity 100 thousand tonnes) is harvested at a constant $H$ thousand tonnes per year. Equilibria solve $f(x) = x(1 - x/100) - H = 0$.

(a) For $H = 24$, find both equilibria.

(b) Find $f'$ at the larger equilibrium from (a).

(c) $H$ is uncertain by $\pm0.5$. Use [[eq:root-conditioning]] to estimate how far the larger equilibrium can move.

(d) Compare the estimate from (c) with the exact root for $H = 24.5$.

(e) Show that the equilibria are $50 \pm 10\sqrt{25 - H}$.

(f) What is the condition number of the root at $H = 25$?

(g) Using (e), how far does the root move when $H$ changes from 25 to $24.99$?

<details><summary>Solution</summary>

(a) $x^2 - 100x + 2400 = 0$ gives $x = 40$ and $x = 60$.

(b) $f'(x) = 1 - x/50$, so $f'(60) = -0.2$.

(c) A change $\eta = 0.5$ in $H$ changes $f$ by 0.5, so the root moves by about $0.5/0.2 = 2.5$.

(d) Exactly, $H = 24.5$ gives $x = 50 + \sqrt{50} = 57.07$, a move of 2.93. The estimate is first order and is accurate when the change is small compared with the distance to the other root.

(e) $x^2 - 100x + 100H = 0$ gives $x = 50 \pm\sqrt{2500 - 100H} = 50 \pm 10\sqrt{25 - H}$.

(f) At $H = 25$ the root is double, $f'(50) = 0$, and the condition number $1/\lvert f'\rvert$ is infinite.

(g) A change of 0.01 in $H$ moves the roots to $50 \pm 1$: a hundred times the change in the data, and the error behaves like $10\sqrt{\eta}$, not like a multiple of $\eta$.

</details>

**6. (Engineering: single precision.)** A data logger stores the voltage on a discharging capacitor, $V(t) = 2e^{-t/2}$ V, in single precision, with $u = 2^{-24}$. It estimates $V'(0) = -1$ V/s by a difference quotient.

(a) Use [[eq:best-step]] to find the best step $h^*$ for the forward difference. Give it as a power of 2.

(b) Find the error of the forward difference at the step $h^*$ from (a). Give it as a power of 2.

(c) For the centered difference, use $E(h) = \tfrac{h^2}{6}\lvert V'''\rvert + u\lvert V\rvert/h$ to find the best step $h^*$.

(d) Find the error of the centered difference at the step $h^*$ from (c).

(e) What would the same forward difference give in double precision?

<details><summary>Solution</summary>

(a) $\lvert V\rvert = 2$, $\lvert V''\rvert = \tfrac12$ at $t = 0$. $h^* = 2\sqrt{u\cdot2/(1/2)} = 4\sqrt u = 4\cdot2^{-12} = 2^{-10} \approx 9.8\times10^{-4}$ s.

(b) $E(h^*) = 2\sqrt{u\,\lvert VV''\rvert} = 2\sqrt u = 2^{-11} \approx 4.9\times10^{-4}$ V/s: only about 3 correct digits.

(c) $\lvert V'''\rvert = \tfrac14$. Setting $E'(h) = \tfrac h3\lvert V'''\rvert - u\lvert V\rvert/h^2 = 0$ gives $h^* = (3u\lvert V\rvert/\lvert V'''\rvert)^{1/3} = (24u)^{1/3} = 3^{1/3}\cdot2^{-7} \approx 0.011$ s.

(d) $E(h^*) \approx 1.6\times10^{-5}$ V/s, about 5 digits. (A float32 computation over 200 values of $t$ between 0.05 and 0.5 has its smallest worst-case error, $1.6\times10^{-5}$, at $h \approx 0.011$, and for the forward difference $5.0\times10^{-4}$ at $h = 2^{-10}$.)

(e) With $u = 2^{-53}$, $E(h^*) = 2\sqrt u = 2^{-25.5} \approx 2.1\times10^{-8}$ V/s at $h^* = 4\sqrt u \approx 4.2\times10^{-8}$ s.

</details>

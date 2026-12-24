---
title: "Linear Systems"
---

::: {.callout .objectives title="Learning objectives"}
- Write a physical problem as $A\mathbf x = \mathbf b$.
- Solve it by Gaussian elimination and LU factorization, and explain why pivoting matters.
- Use the condition number to predict how many digits you can trust.
- Choose between direct and iterative methods, and use sparse matrices.
- Store a sparse matrix in CSR format, build one for a two-dimensional model, and explain how the ordering of the unknowns controls fill-in.
:::

::: {.callout .prereq title="What you need"}
- Matrix–vector and matrix–matrix products, the $2 \times 2$ inverse, and the equivalent conditions for a square matrix to be invertible ([Appendix A.3](C-linear-algebra.html#maps)).
- The gradient of a quadratic $\mathbf c^{\mathsf T}M\mathbf c$, for the ridge derivation ([Appendix A.2](B-multivariable.html#gradient)).
- Vector norms and the induced matrix norm, with $\|A\mathbf x\| \le \|A\|\,\|\mathbf x\|$ ([Appendix A.3](C-linear-algebra.html#norms)).
- The determinant of a triangular matrix is the product of its diagonal, and $\det(AB) = \det A\,\det B$ ([Appendix A.3](C-linear-algebra.html#determinants)).
- Eigenvalues, diagonalization, and the spectral radius $\rho(M)$ ([Appendix A.3](C-linear-algebra.html#eigen), [linear iterations](C-linear-algebra.html#iterations)).
- Positive definite matrices ([Appendix A.3](C-linear-algebra.html#definite)).
- The rounding model $\operatorname{fl}(x) = x(1 + \delta)$ with $|\delta| \le u$ ([Chapter 1](01-foundations.html#floating-point)).

If any of these is unfamiliar, read that section first. [Appendix C.1](M-readiness.html) has a short self-check.
:::

::: {.callout .frame title="The question: what are the currents in a circuit, and what can boundary measurements tell us about the inside?"}
| | |
|:--|:---------------|
| **Model-driven** | Conservation laws give one equation per unknown |
| **Data-driven** | Recover hidden causes from measured effects, where small errors can be amplified |
| **Verification** | Residual, condition number, and a problem with a known solution |
:::

::: {.callout .plan title="One week"}
1. Elimination, LU and pivoting
2. Conditioning, sparse matrices and iterative methods
:::

## Where linear systems come from

When quantities balance, such as currents at a junction, forces at a joint or heat in a rod, each balance gives a linear equation. Newton's method for systems ([Chapter 2](02-roots.html)), least squares and splines ([Chapter 3](03-fitting.html)), and boundary value problems ([Chapter 8](08-odes.html#bvp)) all end in a linear system too.

```{.python .live .setup}
import numpy as np
import matplotlib.pyplot as plt
import scipy.linalg as sla
import scipy.sparse as sp
import scipy.sparse.linalg as spla
```

### Model-driven: a circuit {#circuit}

A 10 V battery feeds a ladder of resistors. Call the unknown voltages at the three nodes $v_1, v_2, v_3$. At each node, the currents leaving add to zero (Kirchhoff's current law), and each current is a voltage difference times a conductance $G = 1/R$ (Ohm's law). For example, at node 1:

$$ G_a (v_1 - 10) + G_b v_1 + G_c (v_1 - v_2) = 0. $$

![The ladder circuit. Node voltages are unknown. Each resistor connects two nodes, or a node to ground.](fig:circuit)

Collect the unknowns on the left, and do the same at nodes 2 and 3:

$$ \begin{aligned} &\begin{pmatrix} G_a + G_b + G_c & -G_c & 0\\ -G_c & G_c + G_d + G_e & -G_e\\ 0 & -G_e & G_e + G_f \end{pmatrix} \begin{pmatrix} v_1\\ v_2\\ v_3\end{pmatrix} \\ &\qquad = \begin{pmatrix} 10\,G_a\\ 0\\ 0\end{pmatrix}. \end{aligned} $$ {#eq:circuit}

The pattern holds for any circuit: each diagonal entry adds the conductances that touch the node, and each off-diagonal entry is minus the conductance between two nodes. The matrix is symmetric because a resistor works the same in both directions.

```{.python .live}
R = dict(a=100, b=200, c=100, d=200, e=100, f=200)         # ohms
G = {k: 1 / r for k, r in R.items()}

A = np.array([[G["a"] + G["b"] + G["c"], -G["c"], 0],
              [-G["c"], G["c"] + G["d"] + G["e"], -G["e"]],
              [0, -G["e"], G["e"] + G["f"]]])
b = np.array([10 * G["a"], 0, 0])

v = np.linalg.solve(A, b)
print("voltages:", v)
print("residual:", np.linalg.norm(A @ v - b))

# Independent check: the power from the battery equals the power used by the resistors
supplied = 10 * G["a"] * (10 - v[0])
used = (G["a"] * (10 - v[0])**2 + G["b"] * v[0]**2 + G["c"] * (v[0] - v[1])**2
        + G["d"] * v[1]**2 + G["e"] * (v[1] - v[2])**2 + G["f"] * v[2]**2)
print(f"power supplied {1000 * supplied:.4f} mW, used {1000 * used:.4f} mW")
```

Conservation of energy was not one of our equations, so it is a real test of the answer.

## Gaussian elimination and LU {#lu}

Subtract multiples of one equation from the ones below it until the system is triangular, then solve from the bottom up. For

$$ \begin{pmatrix} 2 & 1 & 1\\ 4 & 3 & 3\\ 8 & 7 & 9 \end{pmatrix}, $$

subtract 2 times row 1 from row 2, and 4 times row 1 from row 3. Then subtract 3 times the new row 2 from the new row 3:

$$ \begin{pmatrix} 2 & 1 & 1\\ 4 & 3 & 3\\ 8 & 7 & 9 \end{pmatrix} \to \begin{pmatrix} 2 & 1 & 1\\ 0 & 1 & 1\\ 0 & 3 & 5 \end{pmatrix} \to \begin{pmatrix} 2 & 1 & 1\\ 0 & 1 & 1\\ 0 & 0 & 2 \end{pmatrix} = U, \qquad L = \begin{pmatrix} 1 & 0 & 0\\ 2 & 1 & 0\\ 4 & 3 & 1 \end{pmatrix}. $$

![Elimination on a $6 \times 6$ matrix. Each step clears one column below the diagonal and changes only the orange block.](fig:elimination)

Storing the multipliers in a lower-triangular matrix $L$ and the result in an upper-triangular $U$ gives the **factorization** $A = LU$:

```{.python .live .setup}
def lu_no_pivot(A):
    """A = L U, without row exchanges. For teaching only."""
    U = np.array(A, dtype=float)
    n = len(U)
    L = np.eye(n)
    for j in range(n - 1):
        for i in range(j + 1, n):
            L[i, j] = U[i, j] / U[j, j]
            U[i, j:] -= L[i, j] * U[j, j:]
            U[i, j] = 0.0
    return L, U
```

```{.python .live}
A = np.array([[2, 1, 1], [4, 3, 3], [8, 7, 9]])
L, U = lu_no_pivot(A)
print("L =\n", L); print("U =\n", U)
print("L U - A =\n", L @ U - A)
```

Then $A\mathbf x = LU\mathbf x = \mathbf b$ becomes two easy problems: $L\mathbf y = \mathbf b$ from the top down, and $U\mathbf x = \mathbf y$ from the bottom up. Each row has only one unknown that is not already known:

$$ y_i = b_i - \sum_{j<i} L_{ij}\,y_j, \qquad x_i = \frac{1}{U_{ii}}\Big(y_i - \sum_{j>i} U_{ij}\,x_j\Big). $$ {#eq:substitution}

::: {.algorithm #alg:substitution title="Forward and back substitution"}
Input: $L$ lower triangular, $U$ upper triangular with nonzero diagonal, and $\mathbf b$
Output: $\mathbf x$ with $LU\mathbf x = \mathbf b$
for $i = 1, \ldots, n$ do // top down
  $y_i \gets \big(b_i - \sum_{j=1}^{i-1} L_{ij}\,y_j\big)/L_{ii}$ // $L_{ii} = 1$ here
for $i = n$ down to $1$ do // bottom up
  $x_i \gets \big(y_i - \sum_{j=i+1}^{n} U_{ij}\,x_j\big)/U_{ii}$
return $\mathbf x$
:::

**By hand.** With $\mathbf b = (4, 10, 24)$: $y_1 = 4$, $y_2 = 10 - 2\cdot4 = 2$ and $y_3 = 24 - 4\cdot4 - 3\cdot2 = 2$. Then $x_3 = 2/2 = 1$, $x_2 = (2 - 1)/1 = 1$ and $x_1 = (4 - 1 - 1)/2 = 1$.

**Cost.** At step $j$, elimination updates an $(n-j)\times(n-j)$ block with one multiplication and one subtraction per entry. The total is

$$ \sum_{j=1}^{n-1} 2(n-j)^2 \approx 2\int_0^n s^2\,ds = \tfrac23n^3. $$ {#eq:lu-cost}

Each pair of triangular solves takes only about $2n^2$. If you have many right-hand sides, factor once and reuse it:

```{.python .live}
rng = np.random.default_rng(5)
n = 300
A = rng.normal(size=(n, n)) + n * np.eye(n)
factors = sla.lu_factor(A)                       # O(n^3), once
for k in range(3):
    b = rng.normal(size=n)
    x = sla.lu_solve(factors, b)                 # O(n^2), each time
    print("residual:", np.linalg.norm(A @ x - b))
```

Do not compute $A^{-1}$ to solve a system. It costs about three times as much as a factorization, and it is usually less accurate.

### Pivoting {#pivoting}

Elimination divides by $U_{jj}$, the **pivot**. A zero pivot stops it. A tiny pivot is worse, because it continues and gives a wrong answer:

```{.python .live}
A = np.array([[1e-20, 1.0], [1.0, 1.0]])
b = np.array([1.0, 2.0])                  # the solution is very close to (1, 1)
L, U = lu_no_pivot(A)
y = sla.solve_triangular(L, b, lower=True)
print("without pivoting:", sla.solve_triangular(U, y))
print("with pivoting:   ", np.linalg.solve(A, b))
```

The multiplier $10^{20}$ made the number 1 in the second row disappear, as in [Chapter 1](01-foundations.html#floating-point). **Partial pivoting** exchanges rows so that the pivot is the largest available entry, which keeps every multiplier at most 1 in size. It computes $PA = LU$, where $P$ records the exchanges. Every library routine does this.

::: {.algorithm #alg:lu title="LU factorization with partial pivoting"}
Input: an $n \times n$ matrix $A$
Output: a permutation $P$, a unit lower-triangular $L$ and an upper-triangular $U$ with $PA = LU$
$U \gets A$, $L \gets I$, $P \gets I$
for $j = 1, \ldots, n-1$ do
  $k \gets$ the row $\ge j$ with the largest $|U_{kj}|$ // the pivot
  if $U_{kj} = 0$ then fail: $A$ is singular
  exchange rows $j$ and $k$ of $U$, of $P$, and of the finished columns of $L$
  for $i = j+1, \ldots, n$ do
    $L_{ij} \gets U_{ij}/U_{jj}$ // at most 1 in size
    $U_{i,\,j:n} \gets U_{i,\,j:n} - L_{ij}\,U_{j,\,j:n}$
return $P, L, U$
:::

To solve $A\mathbf x = \mathbf b$, solve $L\mathbf y = P\mathbf b$ and then $U\mathbf x = \mathbf y$.

When can elimination run with no exchanges at all, and does partial pivoting always succeed? Write $A_k$ for the **leading** $k \times k$ submatrix of $A$: its first $k$ rows and first $k$ columns.

::: {.theorem #thm:ch5-lu title="Existence of LU factorizations"}
Let $A$ be an $n \times n$ nonsingular matrix.

(a) $A = LU$, with $L$ unit lower triangular and $U$ upper triangular, exactly when $\det A_k \ne 0$ for $k = 1, \ldots, n-1$. In that case the factorization is unique, and the pivots are $U_{11} = \det A_1$ and $U_{kk} = \det A_k/\det A_{k-1}$ for $k = 2, \ldots, n$.

(b) In exact arithmetic, [[alg:lu]] never fails. It returns a permutation matrix $P$, a unit lower-triangular $L$ with every $|L_{ij}| \le 1$, and an upper-triangular $U$ with nonzero diagonal, such that $PA = LU$.
:::

<details class="proof"><summary>Proof (one step of (b) is a sketch, as marked)</summary>

*Leading blocks.* If $L$ is lower triangular and $M$ is any $n \times n$ matrix, entry $(i, j)$ of $LM$ is $\sum_m L_{im}M_{mj}$, and only terms with $m \le i$ are nonzero. So for $i, j \le k$ it uses only the leading blocks: $(LM)_k = L_kM_k$.

*(a), only if.* If $A = LU$, then $0 \ne \det A = U_{11}U_{22}\cdots U_{nn}$, so every $U_{kk} \ne 0$. By the block fact, $\det A_k = \det L_k\,\det U_k = U_{11}\cdots U_{kk} \ne 0$.

*(a), if.* Run elimination without exchanges. Suppose that it has reached column $j$ with nonzero pivots $U_{11}, \ldots, U_{j-1,j-1}$. So far it has only subtracted multiples of rows from later rows, so the current matrix is $EA$ with $E$ unit lower triangular. By the block fact, $(EA)_j = E_jA_j$, and $\det E_j = 1$, so $\det (EA)_j = \det A_j$. The block $(EA)_j$ is upper triangular, with diagonal $U_{11}, \ldots, U_{j-1,j-1}$ and the next pivot. So the next pivot is $\det A_j/(U_{11}\cdots U_{j-1,j-1}) = \det A_j/\det A_{j-1}$, which is not zero. By induction, elimination never divides by zero, and it ends with $A = LU$.

*(a), unique.* If $L_1U_1 = L_2U_2$, all four nonsingular, then $L_2^{-1}L_1 = U_2U_1^{-1}$. The left side is unit lower triangular and the right side is upper triangular, so both equal $I$.

*(b), no zero pivot.* Before column $j$ is processed, the current matrix is $\tilde A = EA$, where $E$ is a product of row exchanges and row subtractions, so $E$ and $\tilde A$ are nonsingular. Below the diagonal, the first $j - 1$ columns of $\tilde A$ are zero. If the entries $\tilde a_{kj}$ with $k \ge j$ were all zero as well, then the first $j$ columns of $\tilde A$ would have nonzero entries only in rows $1, \ldots, j-1$. That is $j$ vectors in a space of dimension $j - 1$, so they would be dependent, and $\tilde A$ would be singular. So the largest $|\tilde a_{kj}|$ is not zero. Each multiplier is an entry of that column divided by the largest one, so it is at most 1 in size. At the end, $U = EA$ is nonsingular, so $U_{nn} \ne 0$ too.

*(b), the factorization (sketch).* A row exchange at column $j$ also reorders the multipliers already stored in columns $1, \ldots, j-1$ of $L$, which is why the algorithm exchanges them too. With this bookkeeping, an induction on $j$ shows that the final $L$ and $U$ satisfy $PA = LU$, where $P$ is the product of all the exchanges. For the details, see Trefethen and Bau, *Numerical Linear Algebra*, Lecture 21.

</details>

For the $3 \times 3$ matrix at the start of [this section](#lu), $\det A_1 = 2$, $\det A_2 = 2$ and $\det A = 4$, so the pivots are $2$, $1$ and $2$: the diagonal of $U$. The matrix $\begin{pmatrix} 0 & 1\\ 1 & 1\end{pmatrix}$ is nonsingular but has $\det A_1 = 0$, so it has no LU factorization at all. The matrix with $10^{-20}$ in that corner does have one. Its trouble is rounding, not existence, and that is what pivoting repairs.

Pivoting keeps the multipliers small. The entries of $U$ can still grow. The **growth factor** measures how much:

$$ \rho_n = \frac{\max_{i,j,k}\,\big|a^{(k)}_{ij}\big|}{\max_{i,j}\,|a_{ij}|}, $$

where $a^{(k)}_{ij}$ are the entries of the working matrix after $k$ steps of elimination. (This $\rho_n$ is not the spectral radius $\rho(M)$ used later in this chapter.)

::: {.theorem #thm:ch5-backward title="Backward error of elimination with partial pivoting (Wilkinson)"}
Suppose that every arithmetic operation is rounded as in [[eq:rounding]], with unit roundoff $u$, that no overflow or underflow occurs, that $nu$ is small, and that the elimination runs to completion (no computed pivot is exactly zero). Solve $A\mathbf x = \mathbf b$, with $A$ nonsingular of size $n$, by [[alg:lu]] followed by [[alg:substitution]] in floating point. The computed $\hat{\mathbf x}$ is the exact solution of a nearby system:
$$ (A + \delta A)\,\hat{\mathbf x} = \mathbf b, \qquad \frac{\|\delta A\|_\infty}{\|A\|_\infty} \le c_n\,\rho_n\,u, $$
where $c_n$ depends only on $n$ and grows like a low power of $n$, and $\rho_n$ is the growth factor of the elimination. With partial pivoting in exact arithmetic, $\rho_n \le 2^{n-1}$.
:::

<details class="proof"><summary>Idea of the proof</summary>

*The bound on $\rho_n$ (complete, in exact arithmetic).* One step of elimination replaces $a_{ij}$ by $a_{ij} - L_{ik}a_{kj}$ with $|L_{ik}| \le 1$, so the largest entry at most doubles. There are $n - 1$ steps.

*The backward error (sketch).* Each rounded operation is an exact operation on slightly changed numbers, by [[eq:rounding]]. Collecting these changes shows that the computed factors satisfy $\hat L\hat U = PA + E$, and that the triangular solves add similar terms. Each term is at most a modest multiple of $nu$ times the entries of $|\hat L|\,|\hat U|$. Partial pivoting keeps every $|\hat L_{ij}| \le 1$, and every entry of $\hat U$ is at most $\rho_n\max|a_{ij}|$, which gives the bound. The analysis is due to Wilkinson (1961). For a complete proof, with explicit constants, see Higham, *Accuracy and Stability of Numerical Algorithms*, Chapter 9, or Trefethen and Bau, *Numerical Linear Algebra*, Lecture 22.

</details>

So partial pivoting is backward stable **when $\rho_n$ is modest**. The bound $2^{n-1}$ is attained. Take the matrix with $1$ on the diagonal, $-1$ everywhere below it, and $1$ in the last column. Elimination doubles the last column at every step, so $\rho_{60} = 2^{59} \approx 5.8\times10^{17}$. With $n = 60$, `np.linalg.solve` returns a solution with an error of size 1 when every entry of the true solution is 1. Yet $\kappa_\infty(A) \approx 60$. Such matrices are very rare in practice. In 20 random $100 \times 100$ matrices with normally distributed entries, $\rho_{100}$ never exceeded 9. Trefethen and Bau, Lecture 22, discuss why.

If $A$ is symmetric and positive definite, as in our circuit, the **Cholesky** factorization $A = LL^{\mathsf T}$ does the job at half the cost, with no pivoting.

::: {.algorithm #alg:cholesky title="Cholesky factorization"}
Input: a symmetric matrix $A$
Output: a lower-triangular $L$ with $A = LL^{\mathsf T}$
for $j = 1, \ldots, n$ do
  $d \gets A_{jj} - \sum_{k<j} L_{jk}^2$
  if $d \le 0$ then fail: $A$ is not positive definite
  $L_{jj} \gets \sqrt d$
  for $i = j+1, \ldots, n$ do
    $L_{ij} \gets \big(A_{ij} - \sum_{k<j} L_{ik}L_{jk}\big)/L_{jj}$
return $L$
:::

Trying a Cholesky factorization is also the standard test of whether a symmetric matrix is positive definite. The next theorem says why.

::: {.theorem #thm:ch5-cholesky title="Cholesky factorization"}
Let $A$ be a real symmetric $n \times n$ matrix. Then $A = LL^{\mathsf T}$ with $L$ lower triangular and every $L_{jj} > 0$ exactly when $A$ is positive definite, and then $L$ is unique. In exact arithmetic, [[alg:cholesky]] finds $d > 0$ at every step exactly when $A$ is positive definite.
:::

<details class="proof"><summary>Proof</summary>

*Only if.* If $A = LL^{\mathsf T}$ with $L_{jj} > 0$, then $L$ is nonsingular, so for $\mathbf x \ne \mathbf 0$, $\mathbf x^{\mathsf T}A\mathbf x = \|L^{\mathsf T}\mathbf x\|^2 > 0$.

*If.* Suppose that every leading minor $\det A_k$ is positive. This holds when $A$ is positive definite: each $A_k$ is positive definite too (use vectors that are zero after entry $k$), so its eigenvalues are positive and so is their product. By [[thm:ch5-lu]](a), $A = \tilde LU$ with $\tilde L$ unit lower triangular and pivots $U_{kk} = \det A_k/\det A_{k-1} > 0$. Let $D = \operatorname{diag}(U_{11}, \ldots, U_{nn})$. Then $A = A^{\mathsf T} = (U^{\mathsf T}D^{-1})(D\tilde L^{\mathsf T})$ is another factorization of the same kind, so by uniqueness $U = D\tilde L^{\mathsf T}$, and $A = \tilde LD\tilde L^{\mathsf T}$. Take $L = \tilde LD^{1/2}$. This also proves that a symmetric matrix whose leading minors are all positive is positive definite.

*Unique.* If $A = LL^{\mathsf T}$ with $L_{jj} > 0$, then $A = (LS^{-1})(SL^{\mathsf T})$ with $S = \operatorname{diag}(L_{11}, \ldots, L_{nn})$ is the unique factorization of [[thm:ch5-lu]](a), so $S^2 = D$ and $L = \tilde LD^{1/2}$.

*The algorithm.* Suppose that steps $1, \ldots, j-1$ succeeded. The entries $L_{jk}$, $k < j$, already computed form a row $\mathbf w^{\mathsf T}$ that solves $L_{j-1}\mathbf w = (A_{j1}, \ldots, A_{j,j-1})$, and $d = A_{jj} - \mathbf w^{\mathsf T}\mathbf w$. Multiplying out,
$$ A_j = \begin{pmatrix} L_{j-1} & \mathbf 0\\ \mathbf w^{\mathsf T} & 1\end{pmatrix}\begin{pmatrix} I & \mathbf 0\\ \mathbf 0^{\mathsf T} & d\end{pmatrix}\begin{pmatrix} L_{j-1}^{\mathsf T} & \mathbf w\\ \mathbf 0^{\mathsf T} & 1\end{pmatrix}, $$
so $\det A_j = \det A_{j-1}\,d$ and $d = \det A_j/\det A_{j-1}$ (with $\det A_0 = 1$). If $A$ is positive definite, every $d$ is positive. If it is not, some leading minor is not positive (by the last sentence of *If*), and the algorithm stops at the first such $j$.

</details>

::: {.callout .quiz title="Check yourself"}
1. The matrix $\begin{pmatrix} 0 & 1\\ 1 & 0\end{pmatrix}$ is nonsingular. Does it have an LU factorization without row exchanges? What do $P$, $L$ and $U$ look like with partial pivoting?
2. Partial pivoting makes every multiplier at most 1 in size. Why is that not enough, on its own, to guarantee a small backward error?
3. A symmetric matrix has a negative number on its diagonal. Can it be positive definite? At which step, at the latest, does [[alg:cholesky]] stop?

<details><summary>Answers</summary>

1. No. $\det A_1 = 0$, so by [[thm:ch5-lu]](a) there is no factorization $A = LU$. Partial pivoting exchanges the two rows: $P = A$ itself, and $L = U = I$.
2. The bound of [[thm:ch5-backward]] also contains the growth factor $\rho_n$, which measures how large the entries of $U$ become. With multipliers at most 1 it can still reach $2^{n-1}$.
3. No. If $a_{ii} < 0$, then $\mathbf e_i^{\mathsf T}A\mathbf e_i = a_{ii} < 0$. The algorithm stops at step $i$ or earlier: if it reaches step $j = i$, it computes $d = A_{ii} - \sum_{k<i} L_{ik}^2 \le A_{ii} < 0$ and fails.

</details>
:::

## Conditioning {#conditioning}

Pivoting gives a good *method*. Some *problems* are sensitive whatever the method. Measure the size of a vector by its length $\|\mathbf x\|$, and the size of a matrix by the most it can stretch a vector, $\|A\| = \max_{\mathbf x\neq\mathbf 0}\|A\mathbf x\|/\|\mathbf x\|$.

Suppose that $\mathbf b$ has a small error $\delta\mathbf b$, which changes the solution by $\delta\mathbf x$. Then $A\,\delta\mathbf x = \delta\mathbf b$, so

$$ \|\delta\mathbf x\| \le \|A^{-1}\|\,\|\delta\mathbf b\| \qquad\text{and}\qquad \|\mathbf b\| \le \|A\|\,\|\mathbf x\|. $$

Multiply these two inequalities and rearrange:

$$ \frac{\|\delta \mathbf x\|}{\|\mathbf x\|} \le \kappa(A)\, \frac{\|\delta \mathbf b\|}{\|\mathbf b\|}, \qquad \kappa(A) = \|A\|\,\|A^{-1}\| \ge 1. $$ {#eq:condition}

The **condition number** $\kappa$ is the largest factor by which relative errors can grow. As a rule of thumb, you lose about $\log_{10}\kappa$ of your 16 digits.

::: {.theorem #thm:ch5-perturbation title="Sensitivity of a linear system"}
Let $A$ be nonsingular, $\mathbf b \ne \mathbf 0$, $A\mathbf x = \mathbf b$ and $A(\mathbf x + \delta\mathbf x) = \mathbf b + \delta\mathbf b$. For any vector norm and the matrix norm it induces,
$$ \frac{\|\delta \mathbf x\|}{\|\mathbf x\|} \le \kappa(A)\, \frac{\|\delta \mathbf b\|}{\|\mathbf b\|}. $$
The bound is sharp: for every nonsingular $A$ there are $\mathbf b \ne \mathbf 0$ and $\delta\mathbf b \ne \mathbf 0$ that make it an equality.
:::

<details class="proof"><summary>Proof</summary>

Since $\mathbf b \ne \mathbf 0$, also $\mathbf x \ne \mathbf 0$. Subtracting the two systems gives $A\,\delta\mathbf x = \delta\mathbf b$, so $\|\delta\mathbf x\| = \|A^{-1}\delta\mathbf b\| \le \|A^{-1}\|\,\|\delta\mathbf b\|$. From $\mathbf b = A\mathbf x$, $\|\mathbf b\| \le \|A\|\,\|\mathbf x\|$, so $1/\|\mathbf x\| \le \|A\|/\|\mathbf b\|$. Multiplying the two inequalities gives the bound.

*Sharp.* The maximum that defines a matrix norm is attained, because $\|A\mathbf x\|$ is continuous and the unit sphere is closed and bounded. Choose $\mathbf x$ with $\|A\mathbf x\| = \|A\|\,\|\mathbf x\|$ and set $\mathbf b = A\mathbf x$. Choose $\delta\mathbf b$ with $\|A^{-1}\delta\mathbf b\| = \|A^{-1}\|\,\|\delta\mathbf b\|$. Then both inequalities above are equalities.

</details>

The same argument handles rounding errors. If the computed $\hat{\mathbf x}$ solves $(A + \delta A)\hat{\mathbf x} = \mathbf b$, as in [[thm:ch5-backward]], then $\mathbf x - \hat{\mathbf x} = A^{-1}\delta A\,\hat{\mathbf x}$, so

$$ \frac{\|\mathbf x - \hat{\mathbf x}\|}{\|\hat{\mathbf x}\|} \le \kappa(A)\,\frac{\|\delta A\|}{\|A\|}. $$

Backward error times condition number bounds the forward error. With a modest growth factor, the backward error is a modest multiple of $u \approx 10^{-16}$, which is where the rule of thumb comes from.

![What two matrices do to the unit circle. The condition number is the ratio of the longest to the shortest radius of the ellipse. A thin ellipse means that some directions are nearly lost, and recovering them amplifies errors.](fig:conditioning)

In two dimensions, each equation is a line and the solution is where they cross. Nearly parallel lines are ill-conditioned:

```{.python .live}
gap = 0.05   #@ slider 0.01 1 0.01
A = np.array([[1.0, 1.0], [1.0, 1.0 + gap]])
b = np.array([2.0, 2.0 + gap])                     # solution (1, 1)
x1 = np.linalg.solve(A, b)
x2 = np.linalg.solve(A, b + [0, 0.02])             # change b by about 0.7%

s = np.linspace(-1, 3, 50)
plt.figure()
plt.plot(s, b[0] - s, label="equation 1")
plt.plot(s, (b[1] - s) / (1 + gap), label="equation 2")
plt.plot(*x1, "ko", label="solution"); plt.plot(*x2, "r^", label="after a small change in b")
plt.xlim(-1, 3); plt.ylim(-1, 3); plt.xlabel("$x_1$"); plt.ylabel("$x_2$")
plt.legend(); plt.tight_layout(); plt.show()
print(f"condition number {np.linalg.cond(A):.0f},  solution moved by {np.linalg.norm(x2 - x1):.3f}")
```

### A small residual does not prove a small error

The Hilbert matrix, $H_{ij} = 1/(i+j-1)$, is a famous example. We choose the solution $\mathbf x = (1, \ldots, 1)$ and build $\mathbf b$ from it, so that we know the truth:

```{.python .live}
print("  n    condition     residual      error")
for n in [4, 8, 12]:
    H = sla.hilbert(n)
    x = np.linalg.solve(H, H @ np.ones(n))
    print(f"{n:3d}   {np.linalg.cond(H):.1e}    {np.linalg.norm(H @ x - H @ np.ones(n)):.1e}    {np.linalg.norm(x - 1):.1e}")
```

The residual is tiny every time, and by $n = 12$ the answer has almost no correct digits. Always look at the condition number as well as the residual.

::: {.callout .quiz title="Check yourself"}
1. $\kappa(A) = 10^8$, and $\mathbf b$ is known to a relative accuracy of $10^{-12}$. How many correct digits does [[thm:ch5-perturbation]] guarantee in $\mathbf x$?
2. The residual is $\mathbf r = \mathbf b - A\hat{\mathbf x}$. Show that $\|\mathbf x - \hat{\mathbf x}\|/\|\mathbf x\| \le \kappa(A)\,\|\mathbf r\|/\|\mathbf b\|$. What does this say about the Hilbert matrix table?
3. Is the determinant a good measure of how close $A$ is to singular? Compare $\kappa(cA)$ and $\det(cA)$ for a number $c \ne 0$.

<details><summary>Answers</summary>

1. The relative error is at most $10^8 \times 10^{-12} = 10^{-4}$, so about 4 digits. Rounding in the solve adds roughly $\kappa u \approx 10^{-8}$, which is smaller.
2. $A(\mathbf x - \hat{\mathbf x}) = \mathbf r$, which is [[thm:ch5-perturbation]] with $\delta\mathbf b = \mathbf r$. With $\kappa(H_{12}) \approx 10^{16}$, a residual of $10^{-16}$ relative to $\|\mathbf b\|$ allows a relative error of order 1, which is consistent with the table.
3. No. $\kappa(cA) = |c|\,\|A\|\cdot|c|^{-1}\|A^{-1}\| = \kappa(A)$, but $\det(cA) = c^n\det A$. The matrix $10^{-3}I$ of size 10 has determinant $10^{-30}$ and condition number 1.

</details>
:::

## Data-driven: recovering a hidden cause {#inverse}

A blurred signal is a weighted average of the true one: $\mathbf b = A\mathbf x$. Given the blurred measurements, can we recover $\mathbf x$? Here we simulate the blur and the noise, so that we know the true signal. This **inverse problem** appears in medical imaging, astronomy and seismology.

```{.python .live}
noise = 0.001   #@ slider 0 0.01 0.0005
n = 60
s = np.linspace(0, 1, n)
A = np.exp(-((s[:, None] - s[None, :]) / 0.03)**2)
A /= A.sum(axis=1, keepdims=True)                             # each row averages nearby values
x_true = ((s > 0.2) & (s < 0.4)) + np.exp(-((s - 0.7) / 0.06)**2)
b = A @ x_true + noise * np.random.default_rng(0).normal(size=n)

naive = np.linalg.solve(A, b)
lam = 1e-3                                                    # penalize large solutions
regular = np.linalg.solve(A.T @ A + lam * np.eye(n), A.T @ b)

plt.figure()
plt.plot(s, x_true, "k--", label="true signal"); plt.plot(s, b, label="blurred data")
plt.plot(s, np.clip(naive, -3, 3), lw=0.7, label="direct solve (clipped)")
plt.plot(s, regular, label="regularized")
plt.ylim(-1.5, 2.5); plt.xlabel("position"); plt.legend(); plt.tight_layout(); plt.show()
print(f"condition number: {np.linalg.cond(A):.1e}")
print(f"error: direct {np.linalg.norm(naive - x_true):.3g}, regularized {np.linalg.norm(regular - x_true):.3g}")
```

Solving exactly amplifies the noise by up to the condition number. **Regularization** adds an assumption, here that the solution is not too large, by minimizing $\|A\mathbf x - \mathbf b\|^2 + \lambda\|\mathbf x\|^2$.

Setting its gradient to zero, as for the normal equations in [[eq:normal]], gives

$$ (A^{\mathsf T}A + \lambda I)\,\mathbf x = A^{\mathsf T}\mathbf b. $$ {#eq:ridge}

It accepts a small bias in exchange for much less noise. The data alone could not settle the question, and an assumption from outside the data made it solvable.

## Sparse matrices {#sparse}

In most large models, each unknown interacts with only a few others, so nearly all of $A$ is zero. The steady temperature $u$ in a rod with heat source $f$ satisfies $-u'' = f$. With the second-difference formula of [Chapter 4](04-calculus.html#derivatives), this becomes

$$ \frac{-u_{i-1} + 2u_i - u_{i+1}}{h^2} = f_i, $$

a **tridiagonal** matrix with only $3n - 2$ nonzero entries.

![Nonzero entries of three matrices. Left: a rod, with three diagonals. Middle: a square plate, where each point has four neighbors. Right: the factor $L$ of the plate matrix. Elimination fills in zeros.](fig:sparsity)

For a tridiagonal system, elimination has only one entry to clear in each column, so the whole solution takes two short loops. This is the **Thomas algorithm**:

::: {.algorithm #alg:thomas title="Tridiagonal solve (Thomas algorithm)"}
Input: a tridiagonal matrix that is strictly diagonally dominant or symmetric positive definite (so no pivoting is needed), given by its lower diagonal $l_2, \ldots, l_n$, diagonal $d_1, \ldots, d_n$, upper diagonal $u_1, \ldots, u_{n-1}$, and $b_1, \ldots, b_n$
Output: $\mathbf x$
for $i = 2, \ldots, n$ do // eliminate
  $w \gets l_i/d_{i-1}$
  $d_i \gets d_i - w\,u_{i-1}$
  $b_i \gets b_i - w\,b_{i-1}$
$x_n \gets b_n/d_n$
for $i = n-1$ down to $1$ do $x_i \gets (b_i - u_i\,x_{i+1})/d_i$ // back substitution
return $\mathbf x$ // about $8n$ operations
:::

```{.python .live .setup}
def rod(n):
    """Sparse matrix for -u'' on (0, 1) with u = 0 at both ends and n inner points."""
    h = 1 / (n + 1)
    return sp.diags([-np.ones(n - 1), 2 * np.ones(n), -np.ones(n - 1)],
                    offsets=[-1, 0, 1], format="csc") / h**2
```

```{.python .live}
n = 100_000
A = rod(n)
x = np.linspace(0, 1, n + 2)[1:-1]
u = spla.spsolve(A, np.pi**2 * np.sin(np.pi * x))            # exact solution: sin(pi x)
print("largest error:", np.max(np.abs(u - np.sin(np.pi * x))))
print(f"memory: sparse {(A.data.nbytes + A.indices.nbytes + A.indptr.nbytes) / 1e6:.1f} MB, dense {8 * n**2 / 1e9:.0f} GB")
```

A tridiagonal system takes $O(n)$ time. Using the structure turned an impossible problem into an instant one.

### Storing only the nonzeros {#sparse-storage}

A sparse format stores each nonzero entry together with its position, and nothing else. Take

$$ M = \begin{pmatrix} 4 & 0 & 0 & 1\\ 0 & 3 & -1 & 0\\ 2 & 0 & 5 & 0\\ 0 & 0 & 0 & 6 \end{pmatrix}, $$

which has 7 nonzero entries out of 16. In this section rows and columns are counted from 0, as Python counts them.

**Coordinate (COO) format** keeps three lists of the same length: the row, the column and the value of each nonzero.

| row | 0 | 0 | 1 | 1 | 2 | 2 | 3 |
|:--|--:|--:|--:|--:|--:|--:|--:|
| column | 0 | 3 | 1 | 2 | 0 | 2 | 3 |
| value | 4 | 1 | 3 | $-1$ | 2 | 5 | 6 |

COO is easy to build: to add an entry, append three numbers. It is wasteful for computing, because every entry repeats its row number.

**Compressed sparse row (CSR) format** lists the values row by row and replaces the row list by pointers to where each row starts:

- `data` $= [4, 1, 3, -1, 2, 5, 6]$, the values, row by row;
- `indices` $= [0, 3, 1, 2, 0, 2, 3]$, the column of each value;
- `indptr` $= [0, 2, 4, 6, 7]$, of length $n + 1$: row $i$ is stored in positions `indptr[i]` up to, but not including, `indptr[i+1]`.

So row 2 is in positions 4 and 5: the values $2$ and $5$, in columns $0$ and $2$. The last pointer is the number of nonzeros. With 8-byte values and 4-byte integers, CSR needs $12\,\mathrm{nnz} + 4(n + 1)$ bytes, where nnz is the number of nonzeros, against $8n^2$ bytes for the full array. **CSC** (compressed sparse column) is the same idea with the roles of rows and columns exchanged.

The product $M\mathbf x$ visits each stored entry once:

::: {.algorithm #alg:csr title="Matrix–vector product in CSR format"}
Input: `data`, `indices`, `indptr` of an $n \times n$ matrix $A$, and a vector $\mathbf x$, counting from 0
Output: $\mathbf y = A\mathbf x$
for $i = 0, \ldots, n-1$ do
  $y_i \gets 0$
  for $p = \texttt{indptr}[i], \ldots, \texttt{indptr}[i+1] - 1$ do $y_i \gets y_i + \texttt{data}[p]\,x_{\texttt{indices}[p]}$
return $\mathbf y$ // one multiplication and one addition per nonzero: $2\,\mathrm{nnz}$ operations
:::

For $\mathbf x = (1, 2, 3, 4)$: row 0 gives $4\cdot1 + 1\cdot4 = 8$, row 1 gives $3\cdot2 + (-1)\cdot3 = 3$, row 2 gives $2\cdot1 + 5\cdot3 = 17$, and row 3 gives $6\cdot4 = 24$. A full product would take $2n^2$ operations, most of them multiplications by zero. Jacobi's method and conjugate gradient, in [the next section](#iterative), touch $A$ only through this product, so each of their steps costs $O(\mathrm{nnz})$.

```{.python .live}
M = np.array([[4, 0, 0, 1], [0, 3, -1, 0], [2, 0, 5, 0], [0, 0, 0, 6]], dtype=float)
A = sp.csr_matrix(M)
print("data:   ", A.data)
print("indices:", A.indices)
print("indptr: ", A.indptr)

def csr_times(data, indices, indptr, x):
    """Matrix-vector product from the three CSR arrays."""
    y = np.zeros(len(indptr) - 1)
    for i in range(len(y)):
        for p in range(indptr[i], indptr[i + 1]):
            y[i] += data[p] * x[indices[p]]
    return y

x = np.array([1.0, 2.0, 3.0, 4.0])
print("by the loop:", csr_times(A.data, A.indices, A.indptr, x), "  by SciPy:", A @ x)
```

**Which format for which job.** Build a matrix in COO form, from lists of rows, columns and values, or with `sp.diags` when it has a few full diagonals. Convert it once with `.tocsr()` for products, or `.tocsc()` for `spsolve` and `splu`, whose factorizations work column by column. Two habits waste the savings. Building the full array first and converting it needs the $8n^2$ bytes that sparse storage was meant to avoid. Assigning entries one at a time to a CSR matrix, as in `A[i, j] = v`, shifts the arrays on every new entry, and SciPy warns: *Changing the sparsity structure of a csr_matrix is expensive. lil_matrix is more efficient.*

### Model-driven: heat in a square plate {#plate}

A thin square plate, $0 \le x, y \le 1$, is held at temperature $0$ on its edges and heated by a source $f(x, y)$. Its steady temperature satisfies $-(u_{xx} + u_{yy}) = f$. Put $m$ grid points in each direction inside the plate, with spacing $h = 1/(m+1)$, and write $u_{i,j}$ for the temperature at $(x_i, y_j)$. The second difference of [Chapter 4](04-calculus.html#derivatives) in each direction gives the **five-point formula**

$$ \frac{4u_{i,j} - u_{i-1,j} - u_{i+1,j} - u_{i,j-1} - u_{i,j+1}}{h^2} = f_{i,j}, $$ {#eq:plate}

one equation for each of the $n = m^2$ unknowns, with $u = 0$ wherever a neighbor lies on the edge. To build $A\mathbf u = \mathbf f$, number the unknowns row by row, $k = i + mj$ for $i, j = 0, \ldots, m-1$. The left and right neighbors of unknown $k$ are $k \mp 1$, and the neighbors below and above are $k \mp m$. Each row of $A$ has at most 5 nonzeros. A grid point next to the edge loses one entry for each of its neighbors that lies on the edge. Each of the four edges has $m$ grid points next to it, and a corner point is next to two edges, so it loses two entries. That removes $4m$ entries in all, so

$$ \mathrm{nnz}(A) = 5m^2 - 4m. $$

```{.python .live .setup}
def plate(m):
    """Sparse matrix of the five-point formula on an m-by-m grid, in CSC format."""
    h = 1 / (m + 1)
    rows, cols, vals = [], [], []
    for j in range(m):
        for i in range(m):
            k = i + m * j
            rows.append(k); cols.append(k); vals.append(4.0)
            for di, dj in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                if 0 <= i + di < m and 0 <= j + dj < m:      # a neighbor on the edge contributes 0
                    rows.append(k); cols.append((i + di) + m * (j + dj)); vals.append(-1.0)
    return sp.coo_matrix((vals, (rows, cols)), shape=(m * m, m * m)).tocsc() / h**2
```

To verify the code, choose the answer first. The function $u = \sin(\pi x)\sin(\pi y)$ is zero on the edges and satisfies $-(u_{xx} + u_{yy}) = 2\pi^2u$, so with $f = 2\pi^2u$ the computed temperatures should approach it. Each second difference is off by $O(h^2)$, and the system is stable, as [Chapter 8](08-odes.html#bvp) shows for the rod. So halving $h$ should divide the error by about 4.

```{.python .live}
for m in [50, 100, 200]:
    A = plate(m)
    g = np.linspace(0, 1, m + 2)[1:-1]
    X, Y = np.meshgrid(g, g)                       # row j of X, Y is the grid row y = g[j]
    exact = (np.sin(np.pi * X) * np.sin(np.pi * Y)).ravel()   # ravel numbers them k = i + m j
    u = spla.spsolve(A, 2 * np.pi**2 * exact)
    print(f"m = {m:3d}: {m*m:6d} unknowns, nnz = {A.nnz:6d} (5m^2 - 4m = {5*m*m - 4*m:6d}), "
          f"largest error {np.max(np.abs(u - exact)):.2e}")
```

With $m = 200$ there are $40\,000$ unknowns. The full matrix would take $8 \cdot 40\,000^2$ bytes, about 13 GB, while the sparse one has fewer than $200\,000$ nonzeros.

### Fill-in and ordering {#fill-in}

Elimination subtracts a multiple of the pivot row from each row below it that has a nonzero in the pivot column. If the pivot row has a nonzero in a column where such a row has a zero, that zero becomes nonzero. This is **fill-in**, and the right-hand panel of the figure above shows how much of it the plate produces.

**Worked example.** A hub connected to three outlying points gives the **arrowhead** matrix on the left; the same equations with the hub numbered last give the one on the right:

$$ A_1 = \begin{pmatrix} 4 & 1 & 1 & 1\\ 1 & 4 & 0 & 0\\ 1 & 0 & 4 & 0\\ 1 & 0 & 0 & 4 \end{pmatrix}, \qquad A_2 = \begin{pmatrix} 4 & 0 & 0 & 1\\ 0 & 4 & 0 & 1\\ 0 & 0 & 4 & 1\\ 1 & 1 & 1 & 4 \end{pmatrix}. $$

In $A_1$, eliminating the first column subtracts $\tfrac14$ of row 0 from each of rows 1–3. Each of them picks up $-\tfrac14$ in every column where row 0 is nonzero, and the lower-right $3 \times 3$ block becomes

$$ \begin{pmatrix} 3.75 & -0.25 & -0.25\\ -0.25 & 3.75 & -0.25\\ -0.25 & -0.25 & 3.75 \end{pmatrix}, $$

completely full. In $A_2$, the first three columns each have one entry below the diagonal, in the last row. Eliminating them changes only the last row, which was already full: its diagonal becomes $4 - 3\cdot\tfrac14 = 3.25$, and no zero is filled. The factors are

$$ L = \begin{pmatrix} 1 & & & \\ 0 & 1 & & \\ 0 & 0 & 1 & \\ \tfrac14 & \tfrac14 & \tfrac14 & 1 \end{pmatrix}, \qquad U = \begin{pmatrix} 4 & 0 & 0 & 1\\ & 4 & 0 & 1\\ & & 4 & 1\\ & & & 3.25 \end{pmatrix}, $$

with as many nonzeros as $A_2$ itself. Renumbering the unknowns reorders the equations and the unknowns, but it does not change the solution. It can still change the cost of elimination completely. The example suggests a rule: eliminate first the unknowns with the fewest neighbors. This is the **minimum degree** ordering, and sparse solvers use fast versions of it. No efficient method is known for finding the ordering with the least possible fill ([Yannakakis 1981](L-references.html#yannakakis)), so these orderings are good, not best.

For the plate numbered row by row, every nonzero lies within $m$ places of the diagonal, and elimination fills that whole band. The factors then have about $2mn = 2m^3$ nonzeros, against $5m^2$ in $A$. SciPy's `splu` lets us choose the ordering and count the result:

```{.python .live}
A = plate(100)
print(f"nonzeros in A: {A.nnz}")
for order in ["NATURAL", "COLAMD", "MMD_AT_PLUS_A"]:
    lu = spla.splu(A, permc_spec=order)
    print(f"{order:14s} nonzeros in L and U: {lu.L.nnz + lu.U.nnz:8d}")
```

`NATURAL` keeps the row-by-row numbering, `COLAMD` is the default of `splu` and `spsolve`, and `MMD_AT_PLUS_A` is a minimum degree ordering suited to symmetric matrices like this one. Row-by-row numbering gives about 40 times the nonzeros of $A$, and even the best of the three about 7 times. In three dimensions fill-in is far worse, and this is why very large problems use the iterative methods of the [next section](#iterative), which never change $A$.

### Data-driven: smoothing a long noisy record {#smoothing}

A sensor records $n$ values $y_1, \ldots, y_n$ of a slowly changing quantity, with noise. A smooth estimate $\mathbf z$ should stay close to the data and should not bend sharply. Measure the bending by the second differences $z_{i-1} - 2z_i + z_{i+1}$. Collect them as $D\mathbf z$, where $D$ is the $(n-2) \times n$ matrix whose rows are $(\ldots, 1, -2, 1, \ldots)$, and minimize

$$ \|\mathbf y - \mathbf z\|^2 + \lambda\,\|D\mathbf z\|^2. $$

Setting the gradient to zero, exactly as for [[eq:ridge]] but with a penalty on bending instead of on size, gives

$$ (I + \lambda D^{\mathsf T}D)\,\mathbf z = \mathbf y. $$ {#eq:smoother}

This is the **Whittaker smoother**. [Whittaker (1923)](L-references.html#whittaker) penalized third differences. Second differences, used here, are a common modern choice. [Eilers (2003)](L-references.html#eilers) made the method popular as a fast smoother for long records. Each value is linked only to the two on either side, so the matrix has five diagonals and $5n - 6$ nonzeros. It is symmetric positive definite, because $\mathbf v^{\mathsf T}(I + \lambda D^{\mathsf T}D)\mathbf v = \|\mathbf v\|^2 + \lambda\|D\mathbf v\|^2 > 0$ for $\mathbf v \ne \mathbf 0$. As for the deblurring example, we simulate the record, so that the true signal is known.

```{.python .live}
n = 20_000
t = np.linspace(0, 10, n)
true = np.sin(t) + 0.5 * np.sin(3 * t) * np.exp(-t / 5)
y = true + 0.3 * np.random.default_rng(1).normal(size=n)      # simulated measurements

D = sp.diags([np.ones(n - 2), -2 * np.ones(n - 2), np.ones(n - 2)], [0, 1, 2], shape=(n - 2, n))
p = 6   #@ slider 4 13 1
lam = 10.0**p                                                  # lambda = 10^p
S = (sp.eye(n) + lam * D.T @ D).tocsc()
z = spla.spsolve(S, y)

print(f"nonzeros: {S.nnz} (5n - 6 = {5 * n - 6}); a full matrix would need {8 * n**2 / 1e9:.1f} GB")
print(f"root-mean-square error: data {np.sqrt(np.mean((y - true)**2)):.3f}, smoothed {np.sqrt(np.mean((z - true)**2)):.3f}")
plt.figure()
plt.plot(t, y, ".", ms=1, alpha=0.3, label="simulated data")
plt.plot(t, true, "k--", label="true signal"); plt.plot(t, z, label="smoothed")
plt.xlabel("time"); plt.legend(markerscale=10); plt.tight_layout(); plt.show()
```

The second difference of a smooth curve sampled this finely is tiny: about $h^2$ times its second derivative, with $h = 5\times10^{-4}$. So $\lambda$ has to be large before the penalty matters. Move the slider. At $\lambda = 10^6$ the error is already about ten times smaller than in the data. It is smallest near $\lambda = 10^9$, about $0.013$. Beyond that the curve begins to flatten real features: the error is about $0.06$ at $10^{11}$ and $0.29$ at $10^{13}$, no better than the raw data. We can see this only because the data are simulated; with real data, choosing $\lambda$ is the same question as for the deblurring example. Large $\lambda$ also makes the matrix worse conditioned, with $\kappa \le 1 + 16\lambda$, but `spsolve` still returns an answer far more accurate than the noise.

::: {.callout .quiz title="Check yourself"}
1. A $3 \times 3$ matrix has CSR arrays `data` $= [2, 1, 5, 3]$, `indices` $= [0, 2, 1, 2]$, `indptr` $= [0, 2, 3, 4]$. Write the matrix and compute its product with $(1, 1, 1)$.
2. How many nonzeros does the plate matrix have when $m = 3$? Which unknown has all four neighbors inside the grid?
3. Why does numbering the hub of the arrowhead matrix last avoid fill-in?

<details><summary>Answers</summary>

1. $\begin{pmatrix} 2 & 0 & 1\\ 0 & 5 & 0\\ 0 & 0 & 3\end{pmatrix}$, and the product is $(3, 5, 3)$.
2. $5\cdot9 - 4\cdot3 = 33$: the $9$ diagonal entries, plus $2$ neighbors for each of the 4 corners, $3$ for each of the 4 edge midpoints, and $4$ for the center, $8 + 12 + 4 = 24$ in all. The center unknown, $k = 1 + 3\cdot1 = 4$, is the only one with all four neighbors inside.
3. Eliminating a column changes only the rows below the pivot that have a nonzero in the pivot column. With the hub last, the only such row, for each of the first three columns, is the hub's row, which is already full, so no zero can fill.

</details>
:::

## Iterative methods {#iterative}

For very large problems in two or three dimensions, even sparse factorization can fill in too many zeros. Iterative methods start from a guess and improve it, and need only products with $A$.

**Jacobi's method** solves equation $i$ for $x_i$, using the old values of all the others:

$$ x_i^{\text{new}} = \frac{1}{a_{ii}}\Big(b_i - \sum_{j\neq i} a_{ij}x_j^{\text{old}}\Big). $$ {#eq:jacobi}

**Gauss–Seidel** uses each new value as soon as it is available. 

::: {.algorithm #alg:jacobi title="Jacobi and Gauss–Seidel iteration"}
Input: $A$ with nonzero diagonal, $\mathbf b$, a starting guess $\mathbf x$, a tolerance $\delta$, and a limit $k_{\max}$
Output: an approximate solution of $A\mathbf x = \mathbf b$
for $k = 1, \ldots, k_{\max}$ do
  for $i = 1, \ldots, n$ do
    $z_i \gets \big(b_i - \sum_{j\ne i} a_{ij}\,x_j\big)/a_{ii}$
    Gauss–Seidel only: $x_i \gets z_i$ // use it immediately
  $\mathbf x \gets \mathbf z$
  if $\|\mathbf b - A\mathbf x\| < \delta\,\|\mathbf b\|$ then return $\mathbf x$
fail: no convergence after $k_{\max}$ sweeps
:::

![Jacobi and Gauss–Seidel on the small system $3x_1 + x_2 = 5$, $x_1 + 2x_2 = 5$, whose solution is $(1, 2)$. Step through the sweeps. Each equation is a line, and solving it for one unknown moves onto that line. Gauss–Seidel moves along one axis at a time, using each new value at once, and converges faster.](anim:jacobi-gs)

**When do they converge?** Split $A = D + R$ into its diagonal and the rest. Jacobi is $\mathbf x^{\text{new}} = D^{-1}(\mathbf b - R\mathbf x^{\text{old}})$. The true solution satisfies the same equation, so the error obeys

$$ \mathbf e^{\text{new}} = M\mathbf e^{\text{old}}, \qquad M = -D^{-1}R. $$ {#eq:jacobi-error}

This is the fixed-point iteration of [Chapter 2](02-roots.html) with a matrix in place of $g'(r)$. It converges from every start exactly when every eigenvalue of $M$ is smaller than 1 in size. A simple condition that guarantees it is **strict diagonal dominance**: in each row, $|a_{ii}| > \sum_{j\ne i}|a_{ij}|$. It is sufficient, not necessary. The inner rows of the rod matrix have $2 = 1 + 1$, so it is only *weakly* dominant. Yet Jacobi converges on it, because every eigenvalue of $M$ is at most $\cos\big(\pi/(n+1)\big) < 1$ in size. These eigenvalues are worked out in [[eq:rod-eigenvalues]] of Chapter 6.

Jacobi and Gauss–Seidel are both **stationary iterations** $\mathbf x_{k+1} = M\mathbf x_k + \mathbf c$, with a fixed matrix $M$. For Jacobi, $M = -D^{-1}R$ and $\mathbf c = D^{-1}\mathbf b$. The spectral radius $\rho(M)$ is the largest size $|\lambda|$ of an eigenvalue of $M$.

::: {.theorem #thm:ch5-stationary title="Convergence of a stationary iteration"}
Let $M$ be a real $n \times n$ matrix and $\mathbf c \in \mathbb R^n$, and suppose that $\mathbf x^* = M\mathbf x^* + \mathbf c$. The iteration $\mathbf x_{k+1} = M\mathbf x_k + \mathbf c$ converges to $\mathbf x^*$ from every starting vector $\mathbf x_0$ exactly when $\rho(M) < 1$. If $\|M\| < 1$ in some induced matrix norm, then $\rho(M) < 1$ and $\|\mathbf x_k - \mathbf x^*\| \le \|M\|^k\,\|\mathbf x_0 - \mathbf x^*\|$.
:::

<details class="proof"><summary>Proof (complete except for one case, marked)</summary>

The error $\mathbf e_k = \mathbf x_k - \mathbf x^*$ obeys $\mathbf e_{k+1} = M\mathbf e_k$, so $\mathbf e_k = M^k\mathbf e_0$, as in [[eq:jacobi-error]].

*Convergence needs $\rho(M) < 1$.* Suppose that $M\mathbf v = \lambda\mathbf v$ with $|\lambda| \ge 1$ and $\mathbf v \ne \mathbf 0$, possibly complex. Write $\mathbf v = \mathbf p + i\mathbf q$ with $\mathbf p$ and $\mathbf q$ real, and start from $\mathbf e_0 = \mathbf p$ and from $\mathbf e_0 = \mathbf q$. Since $M$ is real, $M^k\mathbf p + iM^k\mathbf q = M^k\mathbf v = \lambda^k\mathbf v$, and so $\|M^k\mathbf p\|_2^2 + \|M^k\mathbf q\|_2^2 = |\lambda|^{2k}\|\mathbf v\|_2^2 \ge \|\mathbf v\|_2^2 > 0$. The two errors cannot both tend to zero.

*If $\|M\| < 1$.* Then $\|\mathbf e_k\| \le \|M\|^k\|\mathbf e_0\| \to 0$ for every start, so $\rho(M) < 1$ by the previous paragraph.

*If $\rho(M) < 1$ and $M$ is diagonalizable.* Then $M^k = V\Lambda^kV^{-1}$ (complex if necessary), and $\Lambda^k \to 0$ because every $|\lambda_i| < 1$. So $\mathbf e_k \to \mathbf 0$.

*If $\rho(M) < 1$ and $M$ is defective (not proved here).* The entries of $M^k$ are then combinations of terms $k^j\lambda^k$ with $j < n$, from the Jordan form, as in [[eq:defective]]. Each tends to zero when $|\lambda| < 1$. See Horn and Johnson, *Matrix Analysis*, for the Jordan form.

</details>

For the rod, $M = I - \tfrac12K$, where $K$ is the matrix with $2$ on the diagonal and $-1$ beside it. It is symmetric, hence diagonalizable, with $\rho(M) = \cos\frac{\pi}{n+1} < 1$ by [[eq:rod-eigenvalues]], so the proved case of the theorem applies. Strict diagonal dominance gives a bound in a norm, with no eigenvalues needed:

::: {.theorem #thm:ch5-jacobi title="Jacobi converges for strictly diagonally dominant matrices"}
Suppose that $|a_{ii}| > \sum_{j \ne i}|a_{ij}|$ for every row $i$, and let $q = \max_i \sum_{j\ne i}|a_{ij}|/|a_{ii}|$, so that $q < 1$. Then $A$ is nonsingular, and for every $\mathbf b$ and every starting guess, Jacobi's iteration [[eq:jacobi]] converges to the solution of $A\mathbf x = \mathbf b$, with
$$ \|\mathbf e^{\text{new}}\|_\infty \le q\,\|\mathbf e^{\text{old}}\|_\infty. $$
:::

<details class="proof"><summary>Proof</summary>

The Jacobi matrix $M = -D^{-1}R$ has zeros on its diagonal and entries $-a_{ij}/a_{ii}$ elsewhere. Its $\infty$-norm is its largest absolute row sum ([Appendix A.3](C-linear-algebra.html#norms)), which is $q$.

*Nonsingular.* If $A\mathbf z = \mathbf 0$, then $D\mathbf z = -R\mathbf z$, so $\mathbf z = M\mathbf z$ and $\|\mathbf z\|_\infty \le q\|\mathbf z\|_\infty$. Since $q < 1$, $\mathbf z = \mathbf 0$.

*Convergence.* So $A\mathbf x = \mathbf b$ has a solution, and by [[eq:jacobi-error]], $\|\mathbf e^{\text{new}}\|_\infty = \|M\mathbf e^{\text{old}}\|_\infty \le q\|\mathbf e^{\text{old}}\|_\infty$.

</details>

![Relative residual against step for the rod with 30 points. Here Gauss–Seidel needs about half as many steps as Jacobi. The conjugate gradient method finishes in at most 30.](fig:iterative)

```{.python .live .setup}
def jacobi(A, b, steps):
    """Jacobi iteration from x = 0. Returns the solution and the residual norm at each step."""
    D = A.diagonal()
    x, history = np.zeros_like(b), []
    for _ in range(steps):
        r = b - A @ x
        history.append(np.linalg.norm(r))
        x = x + r / D
    return x, np.array(history)
```

```{.python .live}
plt.figure()
for n in [10, 20, 40]:
    _, hist = jacobi(rod(n), np.ones(n), 2000)
    plt.semilogy(hist / hist[0], label=f"n = {n}")
plt.xlabel("step"); plt.ylabel("relative residual"); plt.legend(); plt.tight_layout(); plt.show()
```

Doubling $n$ makes Jacobi about four times slower, because its error factor for this matrix is $\cos\frac{\pi}{n+1} \approx 1 - \frac{\pi^2}{2(n+1)^2}$. Better methods exist. For symmetric positive definite matrices, the **conjugate gradient** method is the standard choice. It minimizes the energy $\tfrac12\mathbf x^{\mathsf T}A\mathbf x - \mathbf b^{\mathsf T}\mathbf x$, whose gradient is $A\mathbf x - \mathbf b$, and it chooses each direction so that earlier progress is not undone:

::: {.algorithm #alg:cg title="Conjugate gradient method"}
Input: a symmetric positive definite $A$, $\mathbf b$, and a tolerance $\delta$
Output: an approximate solution of $A\mathbf x = \mathbf b$
$\mathbf x \gets \mathbf 0$, $\mathbf r \gets \mathbf b$, $\mathbf p \gets \mathbf r$
while $\|\mathbf r\| \ge \delta\,\|\mathbf b\|$ do
  $\mathbf q \gets A\mathbf p$ // the only product with $A$
  $\alpha \gets \mathbf r^{\mathsf T}\mathbf r/(\mathbf p^{\mathsf T}\mathbf q)$
  $\mathbf x \gets \mathbf x + \alpha\mathbf p$
  $\mathbf r_{\text{new}} \gets \mathbf r - \alpha\mathbf q$
  $\beta \gets \mathbf r_{\text{new}}^{\mathsf T}\mathbf r_{\text{new}}/(\mathbf r^{\mathsf T}\mathbf r)$
  $\mathbf p \gets \mathbf r_{\text{new}} + \beta\mathbf p$, $\mathbf r \gets \mathbf r_{\text{new}}$
return $\mathbf x$
:::

In exact arithmetic it finishes in at most $n$ steps. Its error bound shrinks by a factor of about $(\sqrt\kappa - 1)/(\sqrt\kappa + 1)$ per step, so a good condition number helps here as well. The rod below has $\kappa \approx 1.6\times10^4$, so that bound is slow, and conjugate gradient instead shows its other property: it stops after $n$ steps.

```{.python .live}
n = 200
A, b = rod(n), np.random.default_rng(0).normal(size=n)
steps = []
x, info = spla.cg(A, b, maxiter=5000, atol=0.0, callback=lambda xk: steps.append(1))
print("conjugate gradient:", len(steps), "steps, relative residual", np.linalg.norm(A @ x - b) / np.linalg.norm(b))
_, hist = jacobi(A, b, 5000)
print("Jacobi:            ", 5000, "steps, relative residual", hist[-1] / hist[0])
```

::: {.callout .quiz title="Check yourself"}
1. Apply Jacobi to $\begin{pmatrix} 1 & 2\\ 2 & 1\end{pmatrix}\mathbf x = \mathbf b$. What is $M$, what are its eigenvalues, and what happens to the error?
2. For the rod matrix, the inner rows of the Jacobi matrix have absolute row sum $\tfrac12 + \tfrac12 = 1$, so $\|M\|_\infty = 1$. Yet Jacobi converges. Which part of [[thm:ch5-stationary]] explains this?
3. What must be true of $A$ for the conjugate gradient method, and at most how many steps does it take in exact arithmetic?

<details><summary>Answers</summary>

1. $M = -D^{-1}R = \begin{pmatrix} 0 & -2\\ -2 & 0\end{pmatrix}$, with eigenvalues $\pm2$. Every nonzero error doubles in size at every step, so Jacobi diverges from every start except the exact solution.
2. A norm below 1 is sufficient, not necessary. The condition that decides is $\rho(M) < 1$, and here $\rho(M) = \cos\frac{\pi}{n+1} < 1$.
3. $A$ must be symmetric positive definite. In exact arithmetic it stops after at most $n$ steps.

</details>
:::

::: {.callout .next title="Where this leads"}
Jacobi and Gauss–Seidel are the simplest stationary methods. Large problems are solved with Krylov methods, such as conjugate gradient and GMRES, together with preconditioning and multigrid. Their convergence theory is built on the eigenvalues and condition numbers of this chapter. The rounding-error analysis of elimination, and the puzzle of why large growth factors are so rare, are treated in Higham's *Accuracy and Stability of Numerical Algorithms* and in Trefethen and Bau's *Numerical Linear Algebra*. In this course, each step of Newton's method in [Chapter 7](07-optimization.html) solves a linear system, and the finite differences of [Chapter 8](08-odes.html#bvp) produce the sparse systems of this chapter.
:::

## Summary

| Matrix | Method | Cost |
|:---|:---|:---|
| General, small or medium | LU with partial pivoting: `np.linalg.solve` | $\tfrac23 n^3$ |
| Symmetric positive definite | Cholesky: `scipy.linalg.cho_factor` | $\tfrac13 n^3$ |
| Tridiagonal or banded | sparse or banded solve | $O(n)$ |
| Large and sparse, two dimensions | `spsolve` or `splu`, with a fill-reducing ordering | depends on fill-in |
| Very large and sparse | conjugate gradient and relatives | products with $A$ |
| Ill-conditioned, noisy data | regularize, or use the SVD | see [Chapter 6](06-eigen.html) |

**References and further reading** (optional; full details in [Appendix C.5](L-references.html)): [Brown](L-references.html#brown), 15.1–15.5; [Stanescu and Lee](L-references.html#stanescu), 2.4, 2.6 and 5.1; [Mitsotakis](L-references.html#mitsotakis), Ch. 9; [Smith](L-references.html#smith), 5.4 and 5.7–5.10; [Kutz](L-references.html#kutz), 2.1–2.2. On sparse matrices, orderings and fill-in: [Davis](L-references.html#davis-sparse), Chapters 2 and 7.

## Practice problems {#practice}

These problems are similar in scope to exam questions: about 10–15 minutes each, by hand with a calculator, without a computer. A solution is hidden under each one.

**Problem 1 (Engineering: a three-story frame).** A three-story building is modeled as three floors joined by columns that resist sideways motion like springs. Story $i$ has stiffness $k_i$, and a sideways load $f_i$ acts on floor $i$. The floor displacements $\mathbf u$ satisfy $K\mathbf u = \mathbf f$ with

$$ K = \begin{pmatrix} k_1 + k_2 & -k_2 & 0\\ -k_2 & k_2 + k_3 & -k_3\\ 0 & -k_3 & k_3 \end{pmatrix}. $$

Use the hypothetical values $k_1 = 6$, $k_2 = 3$, $k_3 = 2$ (in kN/mm) and $\mathbf f = (6, 6, 6)$ kN.

(a) Show that $\mathbf u^{\mathsf T}K\mathbf u = k_1u_1^2 + k_2(u_2 - u_1)^2 + k_3(u_3 - u_2)^2$.

(b) Using (a), conclude that $K$ is positive definite whenever every $k_i > 0$.

(c) Compute the Cholesky factor $L$ of $K$ by hand, following [[alg:cholesky]].

(d) Use $L$ to find the displacements. Check your answer in one row of $K\mathbf u = \mathbf f$.

<details><summary>Solution</summary>

(a) Expand the right side: $k_1u_1^2 + k_2(u_1^2 - 2u_1u_2 + u_2^2) + k_3(u_2^2 - 2u_2u_3 + u_3^2)$. The coefficients of $u_1^2$, $u_2^2$ and $u_3^2$ are $k_1 + k_2$, $k_2 + k_3$ and $k_3$, the diagonal of $K$. The cross terms $-2k_2u_1u_2$ and $-2k_3u_2u_3$ match the off-diagonal entries $-k_2$ and $-k_3$, each counted twice.

(b) With every $k_i > 0$ the sum in (a) is $\ge 0$, and it is $0$ only if $u_1 = 0$, $u_2 = u_1$ and $u_3 = u_2$, that is, $\mathbf u = \mathbf 0$. (The quantity $\tfrac12\mathbf u^{\mathsf T}K\mathbf u$ is the stored elastic energy.)

(c) $K = \begin{pmatrix} 9 & -3 & 0\\ -3 & 5 & -2\\ 0 & -2 & 2\end{pmatrix}$. Column 1: $L_{11} = \sqrt9 = 3$, $L_{21} = -3/3 = -1$, $L_{31} = 0$. Column 2: $d = 5 - 1 = 4$, so $L_{22} = 2$, and $L_{32} = (-2 - 0)/2 = -1$. Column 3: $d = 2 - 0 - 1 = 1$, so $L_{33} = 1$:

$$ L = \begin{pmatrix} 3 & 0 & 0\\ -1 & 2 & 0\\ 0 & -1 & 1\end{pmatrix}. $$

(d) $L\mathbf y = \mathbf f$: $y_1 = 6/3 = 2$, $y_2 = (6 + 2)/2 = 4$, $y_3 = 6 + 4 = 10$. Then $L^{\mathsf T}\mathbf u = \mathbf y$: $u_3 = 10$, $u_2 = (4 + 10)/2 = 7$, $u_1 = (2 + 7)/3 = 3$. So $\mathbf u = (3, 7, 10)$ mm. Check, row 1: $9\cdot3 - 3\cdot7 = 6$.

</details>

**Problem 2 (Chemical engineering: reactors with recycle).** A feed of $3$ L/min with concentration $50$ mg/L enters tank 1 of three well-mixed tanks in series. A flow of $4$ L/min passes from tank 1 to tank 2 to tank 3. From tank 3, $1$ L/min is pumped back to tank 1 and the rest leaves. In each tank the substance decays at a rate of $(2\text{ L/min})\cdot c_i$, where $c_i$ is the concentration in that tank. All numbers are hypothetical.

(a) Write the steady-state mass balance (mass in = mass out + mass decayed) for each tank, and show that it is $A\mathbf c = \mathbf b$ with $A = \begin{pmatrix} 6 & 0 & -1\\ -4 & 6 & 0\\ 0 & -4 & 6\end{pmatrix}$ and $\mathbf b = (150, 0, 0)$.

(b) Is $A$ strictly diagonally dominant?

(c) What is $q$ in [[thm:ch5-jacobi]]?

(d) Do two Jacobi steps by hand from $\mathbf c = \mathbf 0$.

(e) Check that the exact solution is $(27, 18, 12)$.

(f) How many steps does [[thm:ch5-jacobi]] guarantee are enough to make every entry of the error smaller than $0.01$ mg/L?

(g) A student writes:

```python
def jacobi(A, b, x, steps):
    D = np.diag(A)
    for _ in range(steps):
        x = (b - A @ x) / D
    return x
```

After one step from `x = np.zeros(3)` it returns the same vector as your first step. After 30 steps the entries are in the thousands and growing. Find the bug and correct the line.

(h) Why is the first step of the student's code right anyway?

<details><summary>Solution</summary>

(a) Tank 1: in $3\cdot50 + 1\cdot c_3$, out $4c_1$, decay $2c_1$, so $6c_1 - c_3 = 150$. Tank 2: $4c_1 = 4c_2 + 2c_2$, so $-4c_1 + 6c_2 = 0$. Tank 3: $4c_2 = 4c_3 + 2c_3$, so $-4c_2 + 6c_3 = 0$.

(b) Yes. Each row has $6 > 1$ or $6 > 4$, so $A$ is strictly diagonally dominant.

(c) $q = \max(1/6, 4/6, 4/6) = 2/3$.

(d) Step 1: $c_1 = (150 + 0)/6 = 25$, $c_2 = 0$, $c_3 = 0$. Step 2: $c_1 = (150 + 0)/6 = 25$, $c_2 = 4\cdot25/6 \approx 16.67$, $c_3 = 0$.

(e) Check: $6\cdot27 - 12 = 150$, $-4\cdot27 + 6\cdot18 = 0$ and $-4\cdot18 + 6\cdot12 = 0$.

(f) The first error is $\|\mathbf e_0\|_\infty = 27$, and $27(2/3)^k < 0.01$ needs $k > \ln 2700/\ln 1.5 \approx 19.5$, so 20 steps are enough. (In fact 10 steps suffice here. The theorem gives a guarantee, not the exact count.)

(g) `A @ x` includes the diagonal term $a_{ii}x_i$, so the line must add the old value back: `x = x + (b - A @ x) / D`. The buggy line is $\mathbf x_{k+1} = (M - I)\mathbf x_k + D^{-1}\mathbf b$. Its fixed point solves $(A + D)\mathbf x = \mathbf b$, the wrong system, and here $\rho(M - I) \approx 1.26 > 1$, so it diverges by [[thm:ch5-stationary]].

(h) From $\mathbf x = \mathbf 0$ both versions give $\mathbf b/D$, so the first step cannot show the bug.

</details>

**Problem 3 (Geology: travel times through two layers).** A seismic wave that crosses two rock layers takes time $t = \ell_1s_1 + \ell_2s_2$, where $\ell_j$ is the length of its path in layer $j$ and $s_j$ is the **slowness** of layer $j$ (s/km, one over the speed). Two rays give the system $A\mathbf s = \mathbf t$ with

$$ A = \begin{pmatrix} 2 & 1\\ 2 & 1.1\end{pmatrix} \text{ km}. $$

Take the hypothetical true slownesses $\mathbf s = (0.25, 0.5)$ s/km, that is, speeds of 4 and 2 km/s.

(a) Compute $\mathbf t$.

(b) Compute $A^{-1}$.

(c) Compute $\kappa_\infty(A)$.

(d) The second travel time is measured $0.01$ s too long. Find the slownesses that the data now give, and the speeds.

(e) Compare the relative change in $\mathbf s$ from (d) with the bound of [[thm:ch5-perturbation]], in the $\infty$-norm.

(f) Explain in terms of the two rays why this system is ill-conditioned.

(g) What kind of third ray would help?

(h) With such a third ray, how would you solve the system?

<details><summary>Solution</summary>

(a) $\mathbf t = (2\cdot0.25 + 0.5,\ 2\cdot0.25 + 1.1\cdot0.5) = (1.0, 1.05)$ s.

(b) $\det A = 2.2 - 2 = 0.2$, so $A^{-1} = \frac{1}{0.2}\begin{pmatrix} 1.1 & -1\\ -2 & 2\end{pmatrix} = \begin{pmatrix} 5.5 & -5\\ -10 & 10\end{pmatrix}$.

(c) The largest row sums are $\|A\|_\infty = 3.1$ and $\|A^{-1}\|_\infty = 20$, so $\kappa_\infty(A) = 62$.

(d) $\delta\mathbf s = A^{-1}(0, 0.01) = (-0.05, 0.1)$, so the data give $\mathbf s = (0.20, 0.60)$ s/km: speeds of 5 and about 1.67 km/s instead of 4 and 2.

(e) The relative change is $\|\delta\mathbf s\|_\infty/\|\mathbf s\|_\infty = 0.1/0.5 = 0.2$, from a relative data error of $0.01/1.05 \approx 0.0095$: an amplification of 21. The bound allows $62 \times 0.0095 \approx 0.59$, so it holds.

(f) Both rays spend nearly the same fraction of their path in each layer, so the rows of $A$ are nearly parallel. The two times measure nearly the same combination $2s_1 + s_2$, and the difference between the layers is hidden in a small difference of two times.

(g) A ray with a very different split helps, for example one that travels only in layer 2, with row $(0, 3)$.

(h) With three equations and two unknowns, solve by least squares ([Chapter 3](03-fitting.html#least-squares)). For that $3 \times 2$ matrix, $\kappa_2 \approx 1.7$ instead of $51$ for the $2 \times 2$ system.

</details>

**Problem 4 (Physics: steady heat in a rod).** The steady temperature in a rod leads to the matrix with $2$ on the diagonal and $-1$ beside it, as in [the section on sparse matrices](#sparse) (the factor $1/h^2$ does not change Jacobi). This code counts the Jacobi steps needed to reduce the residual by a factor of $10^6$:

```python
import numpy as np

for n in [5, 10, 20, 40]:
    A = 2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
    b = np.ones(n)
    x, k = np.zeros(n), 0
    while np.linalg.norm(b - A @ x) > 1e-6 * np.linalg.norm(b):
        x = x + (b - A @ x) / 2
        k += 1
    print(f"n = {n:2d}   steps = {k:5d}   cos(pi/(n+1)) = {np.cos(np.pi / (n + 1)):.4f}")
```

It prints

```
n =  5   steps =    96   cos(pi/(n+1)) = 0.8660
n = 10   steps =   333   cos(pi/(n+1)) = 0.9595
n = 20   steps =  1223   cos(pi/(n+1)) = 0.9888
n = 40   steps =  4670   cos(pi/(n+1)) = 0.9971
```

(a) By what factor does the number of steps grow each time $n$ doubles?

(b) Explain the factor in (a) with $\rho(M) = \cos\frac{\pi}{n+1}$: estimate the number of steps $k$ from $\rho(M)^k = 10^{-6}$, and use $\ln\cos\theta \approx -\theta^2/2$.

(c) Predict the number of steps for $n = 80$.

(d) This matrix is not strictly diagonally dominant, so [[thm:ch5-jacobi]] does not apply. Which theorem does guarantee convergence?

(e) Why do the hypotheses of the theorem in (d) hold?

<details><summary>Solution</summary>

(a) $333/96 \approx 3.5$, $1223/333 \approx 3.7$ and $4670/1223 \approx 3.8$: close to 4, and approaching it.

(b) From $\rho^k = 10^{-6}$, $k = \ln 10^6/(-\ln\cos\frac{\pi}{n+1}) \approx 2(n+1)^2\ln 10^6/\pi^2 \approx 2.8\,(n+1)^2$. Doubling $n$ multiplies this by about 4. For $n = 10$ the formula gives $334$ (using the exact logarithm), against 333 observed.

(c) About $4 \times 4670 \approx 19\,000$. The formula gives $\ln 10^6/(-\ln\cos\frac{\pi}{81}) \approx 18\,400$. (Running the code gives $18\,233$.)

(d) [[thm:ch5-stationary]].

(e) Jacobi here is $\mathbf x_{k+1} = M\mathbf x_k + \mathbf b/2$ with $M = I - \tfrac12A$, which is symmetric, hence diagonalizable, and has $\rho(M) = \cos\frac{\pi}{n+1} < 1$. The proved case of the theorem covers it.

</details>

**Problem 5 (Biology: fish in two connected lakes).** In a hypothetical model, each year 50% of the fish in lake 1 survive and stay, and 30% survive and swim to lake 2. In lake 2, 60% survive and stay, and 20% swim to lake 1. The rest die. Each year, 100 fish are stocked in lake 1 and 80 in lake 2. So $\mathbf x_{k+1} = M\mathbf x_k + \mathbf c$ with

$$ M = \begin{pmatrix} 0.5 & 0.2\\ 0.3 & 0.6\end{pmatrix}, \qquad \mathbf c = \begin{pmatrix} 100\\ 80\end{pmatrix}. $$

(a) What does each column sum of $M$ mean?

(b) Compute $\|M\|_1$.

(c) Use (b) and [[thm:ch5-stationary]] to show that the populations settle down from any start.

(d) Find the steady state by hand.

(e) Find the eigenvalues of $M$.

(f) Using (e), estimate how many years it takes for the error to shrink by a factor of 1000.

(g) Suppose instead that no fish die, so that each column of $M$ sums to 1. Show that $I - M$ is singular.

(h) With the columns of (g), show that the total number of fish grows by 180 every year.

(i) In the case of (g), which hypothesis of [[thm:ch5-stationary]] fails?

<details><summary>Solution</summary>

(a) Column $j$ adds the fractions of the fish in lake $j$ that are alive somewhere next year: $0.8$ for both lakes.

(b) $\|M\|_1$ is the largest absolute column sum, $0.8$.

(c) $\|M\|_1 = 0.8 < 1$, so the iteration converges from every start, with $\|\mathbf x_k - \mathbf x^*\|_1 \le 0.8^k\,\|\mathbf x_0 - \mathbf x^*\|_1$.

(d) $(I - M)\mathbf x = \mathbf c$ is $\begin{pmatrix} 0.5 & -0.2\\ -0.3 & 0.4\end{pmatrix}\mathbf x = \begin{pmatrix} 100\\ 80\end{pmatrix}$, with determinant $0.2 - 0.06 = 0.14$. So $\mathbf x = \frac{1}{0.14}\begin{pmatrix} 0.4\cdot100 + 0.2\cdot80\\ 0.3\cdot100 + 0.5\cdot80\end{pmatrix} = \frac{1}{0.14}\begin{pmatrix} 56\\ 70\end{pmatrix} = \begin{pmatrix} 400\\ 500\end{pmatrix}$.

(e) The eigenvalues solve $\lambda^2 - 1.1\lambda + 0.24 = 0$, so $\lambda = (1.1 \pm 0.5)/2 = 0.8$ and $0.3$.

(f) The error shrinks like $0.8^k$, and $0.8^k = 10^{-3}$ at $k = \ln 10^{-3}/\ln 0.8 \approx 31$ years.

(g) With columns that sum to 1, $\mathbf 1^{\mathsf T}M = \mathbf 1^{\mathsf T}$, so $\mathbf 1^{\mathsf T}(I - M) = \mathbf 0^{\mathsf T}$: the rows of $I - M$ add to zero, and it is singular.

(h) The total $T_k = \mathbf 1^{\mathsf T}\mathbf x_k$ obeys $T_{k+1} = \mathbf 1^{\mathsf T}M\mathbf x_k + \mathbf 1^{\mathsf T}\mathbf c = T_k + 180$.

(i) The theorem assumes a fixed point $\mathbf x^*$, and there is none: $\mathbf 1^{\mathsf T}(I - M)\mathbf x^* = 0 \ne 180 = \mathbf 1^{\mathsf T}\mathbf c$. Also $\rho(M) \ge 1$, since $1$ is an eigenvalue of $M^{\mathsf T}$ and so of $M$.

</details>

**Problem 6 (Chemistry: balancing a reaction).** Copper reacts with dilute nitric acid:

$$ a\,\mathrm{Cu} + b\,\mathrm{HNO_3} \to c\,\mathrm{Cu(NO_3)_2} + d\,\mathrm{NO} + e\,\mathrm{H_2O}. $$

(a) Write one equation for each element (Cu, H, N, O).

(b) Set $c = 3$, and show that $(b, d, e)$ then solve

$$ \begin{pmatrix} 1 & 0 & -2\\ 1 & -1 & 0\\ 3 & -1 & -1\end{pmatrix}\begin{pmatrix} b\\ d\\ e\end{pmatrix} = \begin{pmatrix} 0\\ 6\\ 18\end{pmatrix}, $$

with the rows in the order H, N, O.

(c) Do Gaussian elimination with partial pivoting on the system above, by hand. Give $P$, $L$ and $U$.

(d) Using the factors $P$, $L$ and $U$, find the balanced equation.

(e) A classmate orders the unknowns as $(d, e, b)$, keeps the rows in the order H, N, O, and runs the chapter's `lu_no_pivot`:

```python
A = np.array([[0, -2, 1], [-1, 0, 1], [-1, -1, 3]])   # unknowns (d, e, b); rows H, N, O
L, U = lu_no_pivot(A)
print(U)
```

NumPy warns about division by zero and prints

```
[[  0.  -2.   1.]
 [  0. -inf  inf]
 [  0.   0.  nan]]
```

Explain this output with [[thm:ch5-lu]].

(f) Why does `np.linalg.solve(A, [0, 6, 18])`, with the classmate's matrix `A`, have no trouble?

<details><summary>Solution</summary>

(a) Cu: $a = c$. H: $b = 2e$. N: $b = 2c + d$. O: $3b = 6c + d + e$.

(b) With $c = 3$ (so $a = 3$): $b - 2e = 0$, $b - d = 6$ and $3b - d - e = 18$.

(c) Column 1: the largest entry is the 3 in the O row, so exchange it to the top, giving the order O, N, H. The multipliers are $1/3$ and $1/3$. The N row becomes $(0, -\tfrac23, \tfrac13 \mid 0)$ and the H row becomes $(0, \tfrac13, -\tfrac53 \mid -6)$. Column 2: $|-\tfrac23| > |\tfrac13|$, so no exchange, and the multiplier is $\tfrac13/(-\tfrac23) = -\tfrac12$. The H row becomes $(0, 0, -\tfrac32 \mid -6)$. So

$$ P = \begin{pmatrix} 0 & 0 & 1\\ 0 & 1 & 0\\ 1 & 0 & 0\end{pmatrix}, \quad L = \begin{pmatrix} 1 & 0 & 0\\ \tfrac13 & 1 & 0\\ \tfrac13 & -\tfrac12 & 1\end{pmatrix}, \quad U = \begin{pmatrix} 3 & -1 & -1\\ 0 & -\tfrac23 & \tfrac13\\ 0 & 0 & -\tfrac32\end{pmatrix}. $$

(d) Back substitution: $e = 4$, then $-\tfrac23d + \tfrac43 = 0$ gives $d = 2$, then $3b - 2 - 4 = 18$ gives $b = 8$. The balanced equation is $3\,\mathrm{Cu} + 8\,\mathrm{HNO_3} \to 3\,\mathrm{Cu(NO_3)_2} + 2\,\mathrm{NO} + 4\,\mathrm{H_2O}$. Check, oxygen: $24 = 18 + 2 + 4$.

(e) The H equation does not contain $d$, so $a_{11} = 0$ and $\det A_1 = 0$. By [[thm:ch5-lu]](a) this matrix has no LU factorization without exchanges. The code divides by the zero pivot: both multipliers in column 1 are $-1/0 = -\infty$, so rows 2 and 3 pick up $\pm\infty$ (the products $-\infty\cdot0$ in column 1 are `nan`, but the code then overwrites those entries with 0). In column 2 the next multiplier is $(-\infty)/(-\infty)$, which is `nan`, and it spreads through row 3.

(f) The matrix itself is nonsingular ($\det A = -3$), so by [[thm:ch5-lu]](b) partial pivoting always finds a nonzero pivot, and `np.linalg.solve`, which pivots, returns $(d, e, b) = (2, 4, 8)$.

</details>

**Problem 7 (Hydrology: groundwater under steady recharge).** A square aquifer is bounded on all four sides by rivers that hold the water table at height $0$, and rain recharges it evenly. A simple linear model, in suitable units, gives the same equation as for the plate: the height $u$ of the water table satisfies $-(u_{xx} + u_{yy}) = f$, with $f = 18$. Use the five-point formula [[eq:plate]] on the unit square with $m = 2$. Then $h = \tfrac13$ and $h^2 f = 2$, and there are four unknowns, numbered $k = i + 2j$.

(a) Multiply [[eq:plate]] by $h^2$ and write the $4 \times 4$ system $B\mathbf u = \mathbf c$, where $B = h^2A$.

(b) Give the CSR arrays `data`, `indices` and `indptr` of $B$, counting from 0. Check the number of nonzeros against $5m^2 - 4m$.

(c) Explain why all four heights are equal.

(d) Using (c), find the four heights. Then check your answer with the CSR product of [[alg:csr]].

(e) Eliminate the first column of $B$ without pivoting.

(f) Which zero entries of $B$ fill in during the step of (e)?

(g) After the step of (e), does any further fill occur?

<details><summary>Solution</summary>

(a) Unknown 0 is at $(i, j) = (0, 0)$, with neighbors 1 (to the right) and 2 (above); unknown 3 is opposite it. So
$$ B = \begin{pmatrix} 4 & -1 & -1 & 0\\ -1 & 4 & 0 & -1\\ -1 & 0 & 4 & -1\\ 0 & -1 & -1 & 4 \end{pmatrix}, \qquad \mathbf c = (2, 2, 2, 2). $$

(b) The three arrays are

```python
data    = [4, -1, -1, -1, 4, -1, -1, 4, -1, -1, -1, 4]
indices = [0, 1, 2, 0, 1, 3, 0, 2, 3, 1, 2, 3]
indptr  = [0, 3, 6, 9, 12]
```

 There are $12 = 5\cdot4 - 4\cdot2$ nonzeros.

(c) The square, the recharge and the edge values are unchanged by reflecting across either center line, and these reflections carry the four grid points onto one another. A reflected solution is again a solution. There is only one solution, because every row of $B$ has $4 > 1 + 1$, so $B$ is strictly diagonally dominant and therefore nonsingular by [[thm:ch5-jacobi]]. So the four heights are equal.

(d) With all four heights equal, each row reads $4u - u - u = 2$, so $u = 1$: all four heights are 1. Check: with $\mathbf x = (1, 1, 1, 1)$, the CSR loop adds the three stored values of each row, $4 - 1 - 1 = 2$, which is $\mathbf c$.

(e) The multiplier for rows 1 and 2 is $-\tfrac14$, so add $\tfrac14$ of row 0 to each of them. Row 1 becomes $(0, 3.75, -0.25, -1)$. Row 2 becomes $(0, -0.25, 3.75, -1)$. Row 3 has no entry in column 0 and is unchanged.

(f) In row 1 the zero in column 2 fills, and in row 2 the zero in column 1 fills. So two entries fill in, at positions $(1, 2)$ and $(2, 1)$.

(g) No. The remaining $3 \times 3$ block, rows and columns 1–3, is now full, so later steps cannot fill anything more.

</details>

**Problem 8 (Food science: blending a juice).** A juice maker blends apple, grape and lemon juice. Per liter they contain (hypothetical values):

| | apple | grape | lemon |
|:--|:--|:--|:--|
| sugar (g/L) | 100 | 160 | 20 |
| acid (g/L) | 6 | 5 | 50 |

The blend should have $116$ g/L of sugar and $10$ g/L of acid. Let $x_1, x_2, x_3$ be the fractions of apple, grape and lemon in one liter of blend.

(a) Write the three equations that $x_1, x_2, x_3$ must satisfy.

(b) Reduce the system to upper triangular form by Gaussian elimination.

(c) Solve it by back substitution.

(d) Check your answer in the acid equation.

(e) The maker now wants $150$ g/L of sugar, with the same acid. Solve again. Only the right-hand side changes, so reuse the multipliers from (b).

(f) Explain what your answer to (e) means for the recipe.

<details><summary>Solution</summary>

(a) $x_1 + x_2 + x_3 = 1$ (the fractions make up the whole liter), $100x_1 + 160x_2 + 20x_3 = 116$, and $6x_1 + 5x_2 + 50x_3 = 10$.

(b) Subtract $100$ times row 1 from row 2, and $6$ times row 1 from row 3: $60x_2 - 80x_3 = 16$ and $-x_2 + 44x_3 = 4$. Then add $\tfrac1{60}$ of the new row 2 to row 3: $(44 - \tfrac{80}{60})x_3 = 4 + \tfrac{16}{60}$, that is, $\tfrac{128}{3}x_3 = \tfrac{64}{15}$.

(c) $x_3 = \tfrac{64}{15}\cdot\tfrac{3}{128} = 0.1$. Then $x_2 = (16 + 80 \times 0.1)/60 = 0.4$, and $x_1 = 1 - 0.4 - 0.1 = 0.5$: half apple, $40\%$ grape and $10\%$ lemon.

(d) $6(0.5) + 5(0.4) + 50(0.1) = 3 + 2 + 5 = 10$ g/L.

(e) The right-hand sides become $1, 150, 10$. Row 2 becomes $60x_2 - 80x_3 = 50$, and row 3 becomes $\tfrac{128}{3}x_3 = 4 + \tfrac{50}{60} = \tfrac{29}{6}$. So $x_3 = \tfrac{29}{6}\cdot\tfrac{3}{128} \approx 0.113$, $x_2 = (50 + 80 \times 0.113)/60 \approx 0.984$, and $x_1 = 1 - 0.984 - 0.113 \approx -0.098$.

(f) The apple fraction is negative, so no blend of these three juices has $150$ g/L of sugar and $10$ g/L of acid. The equations have a solution, but it is not a recipe. A model can be solved correctly and still give an answer outside the range where it means anything; here the check is that every fraction is between $0$ and $1$.

</details>

## Assignments 5 and 6 {#assignment}

The assignments for this chapter are on their own pages. **[Assignment 5](assignment-5.html)** covers Chapters 5 and 6 in one notebook. **[Assignment 6](assignment-6.html)** returns to least squares from Chapter 3 and asks when the normal equations lose digits, and how QR or a change of variable avoids that.

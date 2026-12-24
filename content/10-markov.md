---
title: "Markov Chains and Probability"
---

::: {.callout .objectives title="Learning objectives"}
- Draw random numbers from a given distribution, and attach a standard error to every Monte Carlo answer.
- Simulate a Markov chain, and compute its steady state, how fast it gets there, and where it ends up, with linear algebra.
- Simulate a chain in continuous time with Gillespie's algorithm, and say when its average obeys the rate equations.
- Estimate a transition matrix from an observed sequence, with its uncertainty, and test it on data it was not fitted to.
:::

::: {.callout .prereq title="What you need"}
- Conditional probability and the law of total probability ([Appendix A.5](Q-probability.html#events)), and random variables with their distributions ([Appendix A.5](Q-probability.html#random-variables)).
- Expectation, variance and independence ([Appendix A.5](Q-probability.html#expectation)), and the variance of a mean and the central limit theorem ([Appendix A.5](Q-probability.html#mean)).
- The binomial, geometric and exponential distributions, and the minimum of independent exponentials ([Appendix A.5](Q-probability.html#distributions), [Appendix A.5](Q-probability.html#exponential)).
- The Monte Carlo standard error ([Chapter 4](04-calculus.html#monte-carlo)).
- Stationary iterations and the spectral radius ([Chapter 5](05-linear.html#iterative), [Appendix A.3](C-linear-algebra.html#iterations)).
- Column-stochastic matrices and the steady state of a Markov chain ([Chapter 6](06-eigen.html#markov)), and the power method ([Chapter 6](06-eigen.html#power)).
- Linear systems of differential equations and `solve_ivp` ([Chapter 8](08-odes.html#solve-ivp)), and the gates of the Hodgkin–Huxley model ([Chapter 9](09-dynamics.html#hh)).
- Lagrange multipliers, only for an optional proof ([Appendix A.2](B-multivariable.html#lagrange)).

If any of these is unfamiliar, read that section first. [Appendix C.1](M-readiness.html) has a short self-check.
:::

::: {.callout .frame title="The question: when does chance average out, and when does it decide the outcome?"}
| | |
|:--|:---------------|
| **Model-driven** | Rules of chance for molecules, genes and ion channels give a Markov chain |
| **Data-driven** | Estimate the chance of rain tomorrow from a record of wet and dry days |
| **Verification** | Exact distributions, linear algebra against simulation, and data held back from the fit |
:::

::: {.callout .plan title="One week"}
1. Random sampling; steady states and absorption in discrete time
2. Continuous time and Gillespie's algorithm; estimating a chain from data
:::

[Chapter 6](06-eigen.html#markov) met a Markov chain as a matrix, and found its steady state as an eigenvector. This chapter treats chains as random processes. We simulate them, and we compute what the simulations should give with the linear algebra of Chapters 5 and 6. Each answer is checked against the other.

## Random numbers and sampling {#sampling}

A computer makes **pseudo-random** numbers: a deterministic sequence that passes statistical tests for randomness. NumPy's generator is created once, with a **seed**:

```{.python .live .setup}
import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import expm
from scipy.integrate import solve_ivp
```

```{.python .live}
rng = np.random.default_rng(2027)     # the same seed gives the same numbers
u = rng.random(5)                     # uniform on [0, 1)
print(u)
print(rng.random(5))                  # the stream continues: different numbers
print(np.random.default_rng(2027).random(5))   # a fresh generator with the same seed repeats u
```

Use one generator for a whole program, and pass it to the functions that need it. The seed makes a run repeatable, which is what debugging needs. Different versions of NumPy may produce different streams from the same seed, so a result should never depend on the particular numbers drawn, only on their distribution.

### Inverse-transform sampling {#inverse-transform}

A generator gives uniform numbers. To get any other distribution, transform them. Let $F(x) = \Pr(X \le x)$ be the cumulative distribution function (cdf) we want ([Appendix A.5](Q-probability.html#random-variables)). For $0 < u < 1$, define the **generalized inverse**

$$ F^{-1}(u) = \min\{x : F(x) \ge u\}. $$ {#eq:generalized-inverse}

When $F$ is continuous and strictly increasing, this is the ordinary inverse. When $F$ jumps, as it does for a discrete distribution, it is the place where $F$ first reaches $u$.

::: {.theorem #thm:markov-inverse-transform title="Inverse-transform sampling"}
Let $F$ be a cdf: nondecreasing, continuous from the right, with $F(x) \to 0$ as $x \to -\infty$ and $F(x) \to 1$ as $x \to \infty$. If $U$ is uniformly distributed on $(0, 1)$, then $X = F^{-1}(U)$ has cdf $F$.
:::

<details class="proof"><summary>Proof</summary>

Fix $u \in (0, 1)$. The set $\{x : F(x) \ge u\}$ is not empty, because $F \to 1 > u$, and it is bounded below, because $F \to 0 < u$. Since $F$ is nondecreasing, the set is an interval that extends to $+\infty$. It contains its left end point $x_0$: there are points $x_k$ in the set that decrease to $x_0$, and right continuity gives $F(x_0) = \lim F(x_k) \ge u$. So the minimum in [[eq:generalized-inverse]] exists, and the set is $[F^{-1}(u), \infty)$. In other words, for every real $x$,
$$ F^{-1}(u) \le x \quad\Longleftrightarrow\quad u \le F(x). $$
Therefore $\Pr(X \le x) = \Pr\big(U \le F(x)\big) = F(x)$, since $U$ is uniform on $(0, 1)$ and $0 \le F(x) \le 1$.

</details>

::: {.algorithm #alg:inverse-transform title="Inverse-transform sampling"}
Input: a cdf $F$ with a computable generalized inverse, a generator, and a number $N$ of samples
Output: $N$ independent samples with cdf $F$
for $i = 1, \ldots, N$ do
  draw $u$ uniformly from $(0, 1)$
  $x_i \gets F^{-1}(u)$ // in a vectorized code, all at once
return $x_1, \ldots, x_N$
:::

![Inverse-transform sampling. Left: the exponential distribution with rate 2. A uniform $u$ on the vertical axis is carried across to the curve and down to $x = F^{-1}(u)$. Where $F$ is steep, many values of $u$ land in a short interval, so samples are dense there. Right: a discrete distribution on three states. Its cdf is a staircase, and $F^{-1}(u)$ is the first state whose cumulative probability reaches $u$.](fig:inverse-transform)

**Two cases used in this chapter.**

- *The exponential distribution* with rate $a > 0$ has $F(x) = 1 - e^{-ax}$ for $x \ge 0$ ([Appendix A.5](Q-probability.html#exponential)). Solving $u = 1 - e^{-ax}$ gives $x = -\ln(1 - u)/a$. Since `rng.random()` can return 0 but never 1, write `-np.log(1 - u) / a`: the version $-\ln(u)/a$ has the same distribution in exact arithmetic, but when $u = 0$ it gives an infinite wait.
- *A discrete distribution* $\mathbf p = (p_0, \ldots, p_{n-1})$ has cumulative sums $c_k = p_0 + \cdots + p_k$. Then $F^{-1}(u)$ is the first $k$ with $c_k \ge u$. With $u$ drawn from $[0, 1)$, `np.searchsorted(c, u, side="right")` returns the first $k$ with $c_k > u$. That differs from the theorem only when $u$ equals some $c_k$ exactly, which has probability zero, and it never picks a state with $p_k = 0$. Rounding can leave the last cumulative sum just below 1; set it to exactly 1, or a $u$ above it gets an index past the end.

```{.python .live}
rng = np.random.default_rng(1)
N = 100_000
x = -np.log(1 - rng.random(N)) / 2.0                  # exponential, rate 2
print(f"mean {x.mean():.4f} (exact 0.5),  standard error {x.std(ddof=1) / np.sqrt(N):.4f}")

p = np.array([0.2, 0.5, 0.3])
c = np.cumsum(p); c[-1] = 1.0
k = np.searchsorted(c, rng.random(N), side="right")
print("frequencies of the three states:", np.bincount(k, minlength=3) / N)

plt.figure()
plt.hist(x, bins=60, density=True, label="samples")
s = np.linspace(0, 4, 200)
plt.plot(s, 2 * np.exp(-2 * s), label="density $2e^{-2x}$")
plt.xlabel("x"); plt.legend(); plt.tight_layout(); plt.show()
```

### How accurate is a simulation? {#mc-error}

Every simulated answer in this chapter is an average of independent runs, so [[thm:quad-mc]] applies to it. If $Y_1, \ldots, Y_N$ are independent with mean $\mu$ and standard deviation $\sigma$, the average $\bar Y$ has mean $\mu$ and standard deviation $\sigma/\sqrt N$ ([Appendix A.5](Q-probability.html#mean)). Its **standard error** replaces $\sigma$ by the sample standard deviation $s$:

$$ \operatorname{se}(\bar Y) = \frac{s}{\sqrt N}. $$ {#eq:standard-error}

For large $N$, by the central limit theorem, $\bar Y$ is within two standard errors of $\mu$ about 95% of the time. A probability is the mean of an indicator, $Y_i = 1$ if the event happens in run $i$ and $0$ otherwise, so $\sigma = \sqrt{q(1-q)}$ for an event of probability $q$. Rare events are expensive. To estimate $q = 0.001$ to a relative error of 10%, we need $\sqrt{q/N} \approx 0.1q$, which takes about $N = 10^5$ runs.

**Independence matters.** The successive states of one long run of a chain are *not* independent: each depends on the last. Plugging them into [[eq:standard-error]] usually understates the error, often by a large factor. In this chapter, standard errors always come from independent runs.

```{.python .live .error}
# Chapter 6's chain: column j holds the probabilities of leaving place j.
P = np.array([[0.7, 0.3, 0.2],
              [0.2, 0.4, 0.2],
              [0.1, 0.3, 0.6]])
rng = np.random.default_rng(0)
state = 0                                         # the library
state = rng.choice(3, p=P[state])                 # where next?
```

::: {.callout .tip collapse="true" title="Hint"}
`P[state]` is a *row* of $P$. In this course's convention the probabilities of leaving a state are in a *column*, so the line should use `P[:, state]`. Here the row happens not to add to 1, so NumPy stops. For a matrix whose rows also add to 1, the wrong line would run without complaint and simulate a different chain.
:::

**Your turn.** Write `sample_discrete(p, u)`, which turns an array of uniform numbers `u` in $[0, 1)$ into states, using cumulative sums as above. It must return an integer array of the same length as `u`, and it must never return an index past the end, even when the entries of `p` add to slightly less than 1 because of rounding.

```{.python .live .exercise}
def sample_discrete(p, u):
    """Return the states F^{-1}(u) for the discrete distribution p."""
    # TODO
    raise NotImplementedError
```

```{.python .live .check}
p = [0.25, 0.0, 0.5, 0.25]
got = sample_discrete(p, np.array([0.0, 0.1, 0.25, 0.3, 0.74999, 0.75, 0.999]))
assert list(got) == [0, 0, 2, 2, 2, 3, 3], f"got {list(got)}"
tenths = [0.1] * 10                                   # adds to 1 - 2**-53 in floating point
assert sample_discrete(tenths, np.array([1 - 2**-53]))[0] == 9, "an index past the end"
k = sample_discrete([0.2, 0.5, 0.3], np.random.default_rng(5).random(200_000))
assert np.allclose(np.bincount(k, minlength=3) / k.size, [0.2, 0.5, 0.3], atol=0.005)
print("All checks passed.")
```

## Model-driven: the Ehrenfest model of diffusion {#ehrenfest}

A box is divided into two halves by a wall with a small hole, and it holds $N$ molecules of a gas. In Paul and Tatiana Ehrenfest's model, at each step one molecule, chosen at random, passes through the hole. The state is $i$, the number of molecules in the left half. From state $j$, the chosen molecule is on the left with probability $j/N$, so

$$ P_{j-1,\,j} = \frac{j}{N}, \qquad P_{j+1,\,j} = \frac{N - j}{N}, \qquad i, j = 0, 1, \ldots, N. $$ {#eq:ehrenfest}

As in [Chapter 6](06-eigen.html#markov), $P_{ij}$ is the probability of moving **to $i$ from $j$**, so each column of $P$ adds to 1, and the distribution $\mathbf p_k$ of the state after $k$ steps obeys

$$ \mathbf p_{k+1} = P\,\mathbf p_k. $$

This is the law of total probability ([Appendix A.5](Q-probability.html#events)): $\Pr(X_{k+1} = i) = \sum_j \Pr(X_{k+1} = i \mid X_k = j)\Pr(X_k = j)$. It uses the **Markov property**: given the present state, the next one does not depend on the earlier ones. Many probability books, including [Norris](L-references.html#norris), [Kemeny and Snell](L-references.html#kemeny-snell) and [Levin, Peres and Wilmer](L-references.html#levin-peres-wilmer), use the transpose: their matrix is our $P^{\mathsf T}$, its rows add to 1, and a distribution is a row vector that is multiplied from the right, $\mathbf p_{k+1}^{\mathsf T} = \mathbf p_k^{\mathsf T}P^{\mathsf T}$. Every formula here has a transposed twin there.

There are two ways to study a chain. **Simulate one path**: from state $j$, draw the next state from column $j$ of $P$. Or **evolve the distribution**: multiply by $P$. The first gives one possible history, the second the probabilities of all of them.

```{.python .live .setup}
def ehrenfest(N, lazy=False):
    """Transition matrix (columns add to 1) for N molecules; state = number on the left."""
    P = np.zeros((N + 1, N + 1))
    for j in range(N + 1):
        if j > 0:
            P[j - 1, j] = j / N
        if j < N:
            P[j + 1, j] = (N - j) / N
    return 0.5 * np.eye(N + 1) + 0.5 * P if lazy else P
```

```{.python .live}
N = 10
P = ehrenfest(N)
rng = np.random.default_rng(3)
path = [N]                                     # all molecules start on the left
for k in range(60):
    c = np.cumsum(P[:, path[-1]]); c[-1] = 1.0
    path.append(np.searchsorted(c, rng.random(), side="right"))

p = np.zeros(N + 1); p[N] = 1.0
history = [p]
for k in range(60):
    p = P @ p
    history.append(p)
mean = np.array(history) @ np.arange(N + 1)

plt.figure()
plt.step(range(61), path, where="post", label="one simulated path")
plt.plot(mean, "o-", ms=3, label="mean from the distribution")
plt.xlabel("step k"); plt.ylabel("molecules on the left"); plt.legend(); plt.tight_layout(); plt.show()
print("distribution after 59 and 60 steps:")
print(np.round(history[59], 3)); print(np.round(history[60], 3))
```

The mean settles at $N/2 = 5$. The distribution does not settle. The state changes by $\pm1$ at every step, so after an even number of steps it is even, and after an odd number it is odd: the chain is **periodic**, and $\mathbf p_k$ flips between two shapes forever. The eigenvalues of $P$ show it. They are $1 - 2k/N$ for $k = 0, \ldots, N$, and the last one is $-1$.

**The lazy chain.** Before each step, flip a coin, and move only on heads. The new matrix is $\tfrac12(I + P)$, with eigenvalues $\tfrac12(1 + 1 - 2k/N) = 1 - k/N$. Now every eigenvalue except $\lambda_1 = 1$ is less than 1 in size, and the next eigenvalue is $\lambda_2 = 1 - 1/N$.

**The steady state.** If each molecule is on the left with probability $\tfrac12$, independently of the others, the count is binomial ([Appendix A.5](Q-probability.html#distributions)): $p_i = \binom{N}{i}2^{-N}$. This is the steady state of both chains. The code in the next section checks this numerically for $N = 10$.

<details class="proof"><summary>Check by hand (optional)</summary>

By [[eq:ehrenfest]], row $i$ of $P\mathbf p$ is
$$ \begin{aligned} &\frac{i+1}{N}\binom{N}{i+1}2^{-N} + \frac{N-i+1}{N}\binom{N}{i-1}2^{-N} \\ &\qquad = \left[\binom{N-1}{i} + \binom{N-1}{i-1}\right]2^{-N} = \binom{N}{i}2^{-N}, \end{aligned} $$
using $\frac{i+1}{N}\binom{N}{i+1} = \binom{N-1}{i}$, $\frac{N-i+1}{N}\binom{N}{i-1} = \binom{N-1}{i-1}$, and Pascal's rule.

</details>

### Computing a steady state {#steady-state}

Chapter 6 found the steady state as the eigenvector for the eigenvalue 1. It is also the solution of a linear system ([Chapter 5](05-linear.html)). The equations $(P - I)\mathbf p = \mathbf 0$ are not enough on their own: each column of $P - I$ adds to 0, so its last row is minus the sum of the others. Replace that redundant row by the condition $\mathbf 1^{\mathsf T}\mathbf p = 1$:

$$ \begin{pmatrix} \text{rows } 1, \ldots, n-1 \text{ of } P - I\\ 1 \quad 1 \quad \cdots \quad 1 \end{pmatrix}\mathbf p = \begin{pmatrix} 0\\ \vdots\\ 0\\ 1\end{pmatrix}. $$ {#eq:steady-solve}

```{.python .live}
N = 10
P = ehrenfest(N, lazy=True)
n = N + 1
A = P - np.eye(n); A[-1, :] = 1.0
b = np.zeros(n); b[-1] = 1.0
p_solve = np.linalg.solve(A, b)

lam, V = np.linalg.eig(P)
k = np.argmax(lam.real)
p_eig = V[:, k].real / V[:, k].real.sum()

from math import comb
p_exact = np.array([comb(N, i) for i in range(n)]) / 2**N
print("largest difference, solve and exact:      ", np.max(np.abs(p_solve - p_exact)))
print("largest difference, eigenvector and exact:", np.max(np.abs(p_eig - p_exact)))
print("eigenvalues:", np.round(np.sort(lam.real)[::-1], 6))
```

Both are exact to rounding. The next theorem says when the steady state is unique, when the chain approaches it, and why the matrix in [[eq:steady-solve]] is nonsingular. A chain is **regular** if some power $P^m$ has all its entries positive: after $m$ steps, every state can be reached from every state. The lazy Ehrenfest chain is regular with $m = N$. The periodic one is not, since $P^m$ always has zeros.

::: {.theorem #thm:markov-regular title="Steady state of a regular chain"}
Let $P$ be an $n \times n$ column-stochastic matrix, and suppose that every entry of $P^m$ is positive for some $m \ge 1$. Let $\delta > 0$ be the smallest entry of $P^m$. Then:

1. $P$ has exactly one steady state $\mathbf p$ (a vector with $p_i \ge 0$, $\mathbf 1^{\mathsf T}\mathbf p = 1$ and $P\mathbf p = \mathbf p$), and every $p_i \ge \delta$.
2. For every starting distribution $\mathbf p_0$, the distributions $\mathbf p_k = P^k\mathbf p_0$ satisfy
$$ \|\mathbf p_k - \mathbf p\|_1 \le 2\,(1 - n\delta)^{\lfloor k/m\rfloor}. $$
3. The eigenvalue 1 of $P$ is simple, and every other eigenvalue $\lambda$ has $|\lambda| < 1$.
4. The matrix in [[eq:steady-solve]] is nonsingular, and the solution of [[eq:steady-solve]] is $\mathbf p$.
:::

<details class="proof"><summary>Proof</summary>

*Two facts.* First, $\|P\mathbf x\|_1 \le \|\mathbf x\|_1$ for every vector $\mathbf x$, real or complex, as in the proof of [[thm:ch6-stochastic]]. Second, the powers of $P$ are column-stochastic too, since $\mathbf 1^{\mathsf T}P^m = \mathbf 1^{\mathsf T}P^{m-1} = \cdots = \mathbf 1^{\mathsf T}$.

*The key estimate.* If $\mathbf 1^{\mathsf T}\mathbf x = 0$, then
$$ \|P^m\mathbf x\|_1 \le (1 - n\delta)\,\|\mathbf x\|_1. $$
Write $P^m = \delta\,\mathbf 1\mathbf 1^{\mathsf T} + S$. The entries of $S$ are $(P^m)_{ij} - \delta \ge 0$, and each column of $S$ adds to $1 - n\delta$. Then $P^m\mathbf x = \delta\,\mathbf 1(\mathbf 1^{\mathsf T}\mathbf x) + S\mathbf x = S\mathbf x$, and $\|S\mathbf x\|_1 \le \sum_i\sum_j S_{ij}|x_j| = (1 - n\delta)\|\mathbf x\|_1$. Note that $0 \le 1 - n\delta < 1$. Also, $P\mathbf x$ again has entries that add to 0.

*Part 1 and part 2.* By [[thm:ch6-stochastic]], 1 is an eigenvalue of $P$, so there is a real $\mathbf v \ne \mathbf 0$ with $P\mathbf v = \mathbf v$. If $\mathbf 1^{\mathsf T}\mathbf v = 0$, the key estimate gives $\|\mathbf v\|_1 = \|P^m\mathbf v\|_1 \le (1 - n\delta)\|\mathbf v\|_1 < \|\mathbf v\|_1$, which is impossible. So $\mathbf p = \mathbf v/(\mathbf 1^{\mathsf T}\mathbf v)$ satisfies $P\mathbf p = \mathbf p$ and $\mathbf 1^{\mathsf T}\mathbf p = 1$. For any probability vector $\mathbf p_0$, the difference $\mathbf p_0 - \mathbf p$ has entries that add to 0. Write $k = qm + r$ with $0 \le r < m$. Then
$$ \|\mathbf p_k - \mathbf p\|_1 = \|(P^m)^qP^r(\mathbf p_0 - \mathbf p)\|_1 \le (1 - n\delta)^q\,\|\mathbf p_0 - \mathbf p\|_1 \to 0. $$
Each $\mathbf p_k$ has nonnegative entries, so their limit $\mathbf p$ does too, and $\mathbf p$ is a probability vector. Then $\|\mathbf p_0 - \mathbf p\|_1 \le \|\mathbf p_0\|_1 + \|\mathbf p\|_1 = 2$, which proves part 2. Row $i$ of $\mathbf p = P^m\mathbf p$ gives $p_i = \sum_j(P^m)_{ij}p_j \ge \delta\sum_jp_j = \delta$. If $\mathbf q$ is another steady state, then $\mathbf p - \mathbf q$ has entries that add to 0 and is unchanged by $P^m$, so $\|\mathbf p - \mathbf q\|_1 \le (1 - n\delta)\|\mathbf p - \mathbf q\|_1$, and $\mathbf q = \mathbf p$.

*Part 3.* Let $P\mathbf v = \lambda\mathbf v$ with $\mathbf v \ne \mathbf 0$ and $\lambda \ne 1$. Then $\mathbf 1^{\mathsf T}\mathbf v = \mathbf 1^{\mathsf T}P\mathbf v = \lambda\,\mathbf 1^{\mathsf T}\mathbf v$, so $\mathbf 1^{\mathsf T}\mathbf v = 0$, and the key estimate (which holds for complex vectors too) gives $|\lambda|^m\|\mathbf v\|_1 \le (1 - n\delta)\|\mathbf v\|_1$. So $|\lambda| < 1$. If $P\mathbf v = \mathbf v$, then $\mathbf v - (\mathbf 1^{\mathsf T}\mathbf v)\mathbf p$ is unchanged by $P$ and has entries that add to 0, so it is zero by the same argument: the eigenvectors for 1 are the multiples of $\mathbf p$. If $(P - I)^2\mathbf w = \mathbf 0$, then $\mathbf u = (P - I)\mathbf w$ satisfies $P\mathbf u = \mathbf u$, so $\mathbf u = c\,\mathbf p$, and $c = \mathbf 1^{\mathsf T}\mathbf u = \mathbf 1^{\mathsf T}P\mathbf w - \mathbf 1^{\mathsf T}\mathbf w = 0$. So there is no Jordan block of size 2 or more for the eigenvalue 1, and it is simple.

*Part 4.* Call the matrix $B$. If $B\mathbf x = \mathbf 0$, the first $n - 1$ entries of $(P - I)\mathbf x$ are zero. The last entry is minus their sum, since the columns of $P - I$ add to 0, so $(P - I)\mathbf x = \mathbf 0$. By part 3, $\mathbf x = c\,\mathbf p$, and the last row of $B$ gives $c = \mathbf 1^{\mathsf T}\mathbf x = 0$. So $B$ is nonsingular. Since $(P - I)\mathbf p = \mathbf 0$ and $\mathbf 1^{\mathsf T}\mathbf p = 1$, $\mathbf p$ solves [[eq:steady-solve]].

</details>

The theorem is a special case of the Perron–Frobenius theory of nonnegative matrices (Horn and Johnson, *Matrix Analysis*, Chapter 8), and [Levin, Peres and Wilmer](L-references.html#levin-peres-wilmer), Chapter 4, prove convergence with a similar splitting of $P^m$. Part 2 guarantees convergence, but its rate can be very pessimistic. For the lazy Ehrenfest chain with $N = 10$, the first power with all entries positive is $m = 10$, and its smallest entry is $\delta \approx 3.5 \times 10^{-7}$. The bound shrinks by the factor $1 - 11\delta \approx 1 - 3.9 \times 10^{-6}$ every 10 steps. The actual distance shrinks by about $0.9$ every step. The eigenvalues explain this.

::: {.theorem #thm:markov-rate title="Rate of convergence to the steady state"}
Let $P$ be column-stochastic and diagonalizable. Suppose that 1 is a simple eigenvalue with steady state $\mathbf p$, and that every other eigenvalue satisfies $|\lambda_i| \le |\lambda_2| < 1$. Then for every starting distribution $\mathbf p_0$ there is a constant $C$, which depends on $\mathbf p_0$, such that
$$ \|\mathbf p_k - \mathbf p\| \le C\,|\lambda_2|^k \qquad\text{for all } k \ge 0. $$
:::

<details class="proof"><summary>Proof</summary>

Take eigenvectors $\mathbf v_1 = \mathbf p, \mathbf v_2, \ldots, \mathbf v_n$ that form a basis, possibly complex. As in the proof of part 3 above, $\mathbf 1^{\mathsf T}\mathbf v_i = 0$ for every $i \ge 2$, because $\lambda_i \ne 1$. Expand $\mathbf p_0 = c_1\mathbf p + \sum_{i\ge2}c_i\mathbf v_i$, and multiply by $\mathbf 1^{\mathsf T}$: since $\mathbf 1^{\mathsf T}\mathbf p_0 = \mathbf 1^{\mathsf T}\mathbf p = 1$, we get $c_1 = 1$. Then
$$ \mathbf p_k = P^k\mathbf p_0 = \mathbf p + \sum_{i\ge2}c_i\lambda_i^k\mathbf v_i, \qquad \|\mathbf p_k - \mathbf p\| \le \Big(\sum_{i\ge2}|c_i|\,\|\mathbf v_i\|\Big)|\lambda_2|^k. $$

</details>

This is the power method of [[thm:ch6-power]] with $\lambda_1 = 1$ known in advance. No rescaling is needed, because the coefficient $c_1 = 1$ is forced by the total probability. For a regular chain, part 3 of [[thm:markov-regular]] supplies the hypotheses on the eigenvalues. If $P$ is not diagonalizable, the bound becomes $Ck^{s-1}|\lambda_2|^k$, where $s$ is the size of the largest Jordan block for an eigenvalue of size $|\lambda_2|$, as in [[eq:defective]]; we do not prove this.

**A numerical check.** For the lazy chain with $N = 10$, started with every molecule on the left, the ratio $\|\mathbf p_k - \mathbf p\|_1/0.9^k$ is $2.555$ at $k = 20$ and $2.461$ at $k = 100$: it settles to a constant, as the theorem says. The ratio of successive distances is $0.89997$ at $k = 64$. To shrink the distance by a factor of 1000 takes about $\ln 1000/(-\ln 0.9) \approx 66$ steps.

![The lazy Ehrenfest chain with $N = 10$, from all molecules on the left. Step through it. The bars are $\mathbf p_k$, the outline is the binomial steady state, and the caption gives the distance $\|\mathbf p_k - \mathbf p\|_1$.](anim:ehrenfest)

![Distance to the steady state, $\|\mathbf p_k - \mathbf p\|_1$, for the Ehrenfest chain with $N = 10$. The periodic chain never gets closer than 1. The lazy chain follows the line $C(0.9)^k$ predicted by [[thm:markov-rate]], with $|\lambda_2| = 0.9$.](fig:ehrenfest-rate)

::: {.callout .quiz title="Check yourself"}
1. A $2 \times 2$ column-stochastic matrix is $P = \begin{pmatrix} 1 - a & b\\ a & 1 - b\end{pmatrix}$ with $0 < a, b < 1$. Find its steady state and its eigenvalues. How fast does $\mathbf p_k$ approach the steady state?
2. Is the chain with $P = \begin{pmatrix} 0 & 1\\ 1 & 0\end{pmatrix}$ regular? Does it have a steady state, and does $\mathbf p_k$ approach it from $\mathbf p_0 = (1, 0)$?
3. Why is the steady state found by [[eq:steady-solve]] rather than by solving $(P - I)\mathbf p = \mathbf 0$ with `np.linalg.solve`?

<details><summary>Answers</summary>

1. Row 1 of $P\mathbf p = \mathbf p$ gives $a\,p_1 = b\,p_2$, so $\mathbf p = \big(b/(a+b),\ a/(a+b)\big)$. The trace is $2 - a - b$ and one eigenvalue is 1, so the other is $1 - a - b$, with $|1 - a - b| < 1$. By [[thm:markov-rate]], the distance shrinks like $|1 - a - b|^k$.
2. No: every power is $I$ or $P$, and both have zero entries. The steady state $(\tfrac12, \tfrac12)$ exists and is unique, but $\mathbf p_k$ alternates between $(1, 0)$ and $(0, 1)$. The eigenvalues are $1$ and $-1$.
3. $P - I$ is singular, since $\mathbf p$ is a nonzero solution of $(P - I)\mathbf p = \mathbf 0$. A solver either fails or returns the useless solution $\mathbf 0$. Replacing the redundant last row by $\mathbf 1^{\mathsf T}\mathbf p = 1$ gives a nonsingular system, by part 4 of [[thm:markov-regular]].

</details>
:::

## Model-driven: genetic drift and fixation {#drift}

A population of $M$ individuals carries two versions of a gene, A and a. In the **Moran model**, at each step one individual is chosen to reproduce, with probability proportional to its fitness, and its offspring replaces one individual chosen uniformly at random. A has fitness $r$ and a has fitness 1, and the state $i$ is the number of A's. From state $i$,

$$ \begin{aligned} i \to i + 1 &\text{ with probability } b_i = \frac{ri}{ri + M - i}\cdot\frac{M - i}{M}, \\ i \to i - 1 &\text{ with probability } d_i = \frac{M - i}{ri + M - i}\cdot\frac iM, \end{aligned} $$ {#eq:moran}

and otherwise the count stays the same. States $0$ and $M$ are **absorbing**: once A is lost, or has replaced a everywhere (it is **fixed**), nothing changes. Chance, called **genetic drift**, decides which happens, and selection ($r \ne 1$) tilts the odds.

**Absorbing chains.** Order the states with the $\ell$ transient states first and the absorbing ones last. In the column convention,

$$ P = \begin{pmatrix} Q & 0\\ R & I\end{pmatrix}, $$ {#eq:absorbing-form}

where $Q_{ij}$ is the probability of moving from transient $j$ to transient $i$, and $R_{aj}$ the probability of moving from transient $j$ into absorbing state $a$. The zero block says that absorbing states are never left.

**First-step analysis.** Let $B_{aj}$ be the probability of ending in absorbing state $a$, starting from transient state $j$. Condition on the first step, with the law of total probability: either the chain is absorbed in $a$ at once, or it moves to some transient $i$ and starts again from there. So $B_{aj} = R_{aj} + \sum_i B_{ai}Q_{ij}$, that is, $B = R + BQ$. In the same way, the expected number of steps $t_j$ before absorption, starting from $j$, satisfies $t_j = 1 + \sum_i Q_{ij}t_i$. Both are **linear systems**:

$$ B\,(I - Q) = R, \qquad (I - Q^{\mathsf T})\,\mathbf t = \mathbf 1. $$ {#eq:first-step}

The transpose appears because $t_j$ looks *forward* from $j$, along column $j$ of $Q$. The next theorem says when these systems can be solved, and what the **fundamental matrix** $W = (I - Q)^{-1}$ means. ([Kemeny and Snell](L-references.html#kemeny-snell) and [Grinstead and Snell](L-references.html#grinstead-snell) call it $N$; here $N$ already counts molecules and gates, and $W_{ij}$ counts expected *visits*.)

::: {.theorem #thm:markov-absorbing title="Absorbing chains"}
Let $P$ be column-stochastic in the form [[eq:absorbing-form]], with $\ell$ transient states. Suppose that from every transient state some absorbing state can be reached: for each transient $j$ there is a sequence of moves, each of positive probability, from $j$ to an absorbing state. Then:

1. $\|Q^\ell\|_1 < 1$, and so $\rho(Q) < 1$.
2. $I - Q$ is nonsingular, and $W = (I - Q)^{-1} = I + Q + Q^2 + \cdots$, a convergent series.
3. $W_{ij}$ is the expected number of steps spent in transient state $i$, counting the start, by the chain started from transient state $j$. The expected number of steps before absorption from $j$ is $t_j = \sum_iW_{ij}$, so $\mathbf t^{\mathsf T} = \mathbf 1^{\mathsf T}W$, and $\mathbf t$ is the unique solution of $(I - Q^{\mathsf T})\mathbf t = \mathbf 1$.
4. $B = RW$ is the unique solution of $B(I - Q) = R$, its entry $B_{aj}$ is the probability of absorption in $a$ from $j$, and each column of $B$ adds to 1: absorption is certain.
:::

<details class="proof"><summary>Proof</summary>

*Part 1.* Start at transient $j$. Because the top right block of [[eq:absorbing-form]] is zero, the transient part of $\mathbf p_k$ is $Q^k\mathbf e_j$, and $\mathbf 1^{\mathsf T}Q^k\mathbf e_j$ is the probability of still being in a transient state after $k$ steps. A shortest sequence of moves from $j$ to an absorbing state visits each transient state at most once, so it has at most $\ell$ moves. With probability $\pi_j > 0$ the chain follows it, and since absorbing states are never left, it is then absorbed at step $\ell$. So $\mathbf 1^{\mathsf T}Q^\ell\mathbf e_j \le 1 - \pi_j < 1$. Since $Q^\ell$ has nonnegative entries, $\|Q^\ell\|_1$ is its largest column sum, so $c = \|Q^\ell\|_1 < 1$. Every eigenvalue of $Q^\ell$ is at most $\|Q^\ell\|_1$ in size ([Appendix A.3](C-linear-algebra.html#iterations)), and the eigenvalues of $Q^\ell$ are the $\ell$-th powers of those of $Q$, so $\rho(Q)^\ell \le c < 1$.

*Part 2.* The columns of $Q$ add to at most 1, so $\|Q\|_1 \le 1$, and $\|Q^k\|_1 \le c^{\lfloor k/\ell\rfloor}$. So each entry of the partial sums $S_K = I + Q + \cdots + Q^{K-1}$ converges, by comparison with a geometric series, to a limit $S$. Since $(I - Q)S_K = I - Q^K \to I$, we get $(I - Q)S = I$. So $I - Q$ is nonsingular and $S = W$.

*Part 3.* The number of visits to $i$ is $\sum_{k\ge0}\mathbf 1[X_k = i]$, and $\Pr(X_k = i) = (Q^k)_{ij}$ for transient $i$. The expected value of a sum of nonnegative terms is the sum of their expected values, even for infinitely many terms, so the expected number of visits is $\sum_k(Q^k)_{ij} = W_{ij}$. The steps before absorption are the visits to all transient states, so $t_j = \sum_iW_{ij}$. Then $\mathbf t^{\mathsf T}(I - Q) = \mathbf 1^{\mathsf T}W(I - Q) = \mathbf 1^{\mathsf T}$; transpose this. The solution is unique because $I - Q^{\mathsf T}$ is nonsingular.

*Part 4.* The chain is absorbed in $a$ at step $k + 1$ after being at transient $i$ at step $k$ with probability $R_{ai}(Q^k)_{ij}$. Summing over $i$ and $k$ gives $(RW)_{aj}$. The columns of $P$ add to 1, so $\mathbf 1^{\mathsf T}R = \mathbf 1^{\mathsf T} - \mathbf 1^{\mathsf T}Q$, and $\mathbf 1^{\mathsf T}B = \mathbf 1^{\mathsf T}(I - Q)W = \mathbf 1^{\mathsf T}$.

</details>

The partial sums $S_K$ are the iterates of the stationary iteration $X_{K+1} = QX_K + I$ from $X_0 = 0$, so part 2 is [[thm:ch5-stationary]] for this iteration, with a proof that needs no Jordan form because $\|Q^\ell\|_1 < 1$. The same holds for $\mathbf t \gets \mathbf 1 + Q^{\mathsf T}\mathbf t$, which converges to the expected times. In practice, solve [[eq:first-step]] directly. Kemeny and Snell's *Finite Markov Chains*, Chapter III, develops the fundamental matrix in their row convention, where it is the transpose of ours.

**The hypothesis matters.** Suppose that two transient states lead only to each other, $Q = \begin{pmatrix} 0 & 1\\ 1 & 0\end{pmatrix}$. A chain that starts there is never absorbed, $Q$ has the eigenvalue 1, and $I - Q$ is singular: no expected time exists to compute.

**The Moran model by hand.** For transient $i$, the first-step equation for the fixation probability $\phi_i = B_{M,i}$ is $\phi_i = b_i\phi_{i+1} + d_i\phi_{i-1} + (1 - b_i - d_i)\phi_i$, that is,
$$ b_i(\phi_{i+1} - \phi_i) = d_i(\phi_i - \phi_{i-1}), \qquad \phi_0 = 0, \quad \phi_M = 1. $$
By [[eq:moran]], $d_i/b_i = 1/r$, so the differences $\phi_{i+1} - \phi_i$ form a geometric sequence with ratio $1/r$. Adding them and using $\phi_M = 1$,
$$ \phi_i = \frac{1 - r^{-i}}{1 - r^{-M}} \quad (r \ne 1), \qquad \phi_i = \frac iM \quad (r = 1). $$ {#eq:fixation}
A single new copy of a neutral gene fixes with probability $1/M$. With $M = 10$ and a 10% advantage ($r = 1.1$), [[eq:fixation]] gives $0.148$ instead of $0.1$: an advantage helps, but loss is still the likely outcome.

```{.python .live .setup}
def moran(M, r):
    """Transition matrix of the Moran model, states 0..M, columns add to 1."""
    P = np.zeros((M + 1, M + 1))
    for i in range(1, M):
        b = r * i / (r * i + M - i) * (M - i) / M
        d = (M - i) / (r * i + M - i) * i / M
        P[i + 1, i], P[i - 1, i], P[i, i] = b, d, 1 - b - d
    P[0, 0] = P[M, M] = 1.0
    return P
```

```{.python .live}
M, r = 10, 1.1
P = moran(M, r)
T, A = np.arange(1, M), [0, M]                 # transient and absorbing states
Q, R = P[np.ix_(T, T)], P[np.ix_(A, T)]
B = np.linalg.solve((np.eye(M - 1) - Q).T, R.T).T      # B (I - Q) = R
tau = np.linalg.solve(np.eye(M - 1) - Q.T, np.ones(M - 1))
print("spectral radius of Q:", np.max(np.abs(np.linalg.eigvals(Q))))
print("fixation, linear algebra:", np.round(B[1], 4))
print("fixation, formula:       ", np.round((1 - r**-T) / (1 - r**-M), 4))
print("expected steps:", np.round(tau, 1))

# check by simulation: 4000 independent runs from i = 5, all at once
rng = np.random.default_rng(11)
runs, steps = np.full(4000, 5), np.zeros(4000)
while True:
    alive = (runs > 0) & (runs < M)
    if not alive.any():
        break
    i, u = runs[alive], rng.random(alive.sum())
    b = r * i / (r * i + M - i) * (M - i) / M
    d = (M - i) / (r * i + M - i) * i / M
    runs[alive] = i + (u < b) - ((u >= b) & (u < b + d))
    steps[alive] += 1
fixed = runs == M
print(f"simulated from 5: fixation {fixed.mean():.3f} ± {fixed.std(ddof=1) / 4000**0.5 * 2:.3f}, "
      f"steps {steps.mean():.1f} ± {steps.std(ddof=1) / 4000**0.5 * 2:.1f}   (± two standard errors)")
```

The simulation agrees with the linear algebra to within its standard error, as it should, and the linear algebra gives all starting states at once with no random error.

![The Moran model with $M = 10$. Left: the probability that A becomes fixed, against the number of copies at the start, for three fitnesses. The dots come from [[thm:markov-absorbing]] and the curves from [[eq:fixation]]. Right: the expected number of steps before one version is lost, from $(I - Q^{\mathsf T})\mathbf t = \mathbf 1$. Without selection it is largest when the two versions start equally common. With $r = 1.5$ the longest wait moves to fewer starting copies ($i = 4$). Beyond that, more copies of A shorten the wait, because A then usually takes over quickly.](fig:fixation)

**Your turn.** Write `absorb(Q, R)`, which returns the absorption probabilities $B$ and the expected steps $\mathbf t$ by solving [[eq:first-step]] with `np.linalg.solve`. Do not form an inverse. The check uses a fair random walk on $0, 1, \ldots, 6$ that stops at both ends, for which $t_i = i(6 - i)$ and the probability of ending at 6 is $i/6$.

```{.python .live .exercise}
def absorb(Q, R):
    """Absorption probabilities B (B (I - Q) = R) and expected steps tau ((I - Q^T) tau = 1)."""
    # TODO
    raise NotImplementedError
```

```{.python .live .check}
L = 6
Q = 0.5 * (np.eye(L - 1, k=1) + np.eye(L - 1, k=-1))     # transient states 1..5
R = np.zeros((2, L - 1)); R[0, 0] = 0.5; R[1, -1] = 0.5   # absorbed at 0 or at 6
B, tau = absorb(Q, R)
i = np.arange(1, L)
assert B.shape == (2, L - 1) and tau.shape == (L - 1,)
assert np.allclose(tau, i * (L - i)), f"tau = {tau}"
assert np.allclose(B[1], i / L) and np.allclose(B.sum(axis=0), 1)
B, tau = absorb(*(lambda P: (P[1:3, 1:3], P[[0, 3]][:, 1:3]))(moran(3, 2.0)))
assert np.allclose(B[1], [(1 - 2.0**-1) / (1 - 2.0**-3), (1 - 2.0**-2) / (1 - 2.0**-3)])
print("All checks passed.")
```

::: {.callout .quiz title="Check yourself"}
1. Starting from transient state $j$, what is the meaning of column $j$ of $W = (I - Q)^{-1}$, and of its sum?
2. In the Moran model, why do the columns of $Q$ for the states next to an absorbing state add to less than 1, while the other columns add to exactly 1? Why can absorption still be certain when $\|Q\|_1 = 1$? (*Hint:* within a few steps, every start has a positive chance of being absorbed.)
3. A student solves $(I - Q)\mathbf t = \mathbf 1$ instead of $(I - Q^{\mathsf T})\mathbf t = \mathbf 1$. Name a kind of $Q$ for which this gives the right answer.

<details><summary>Answers</summary>

1. $W_{ij}$ is the expected number of steps spent in transient state $i$ before absorption, counting the start. The column sum is the expected number of steps before absorption, $t_j$.
2. From $i = 1$ the chain can move to $0$, and from $i = M - 1$ to $M$, so part of those columns is in $R$. From the other transient states every move stays transient. $\|Q\|_1 = 1$ only gives $\rho(Q) \le 1$, but within a few steps, say $\ell$, every start has a positive chance of absorption. So every column of $Q^\ell$ adds to less than 1, $\|Q^\ell\|_1 < 1$, and the chance of still being transient shrinks geometrically.
3. When $Q$ is symmetric, as for the fair random walk in the exercise. The neutral Moran model is not an example, and the shortcut really fails there: the wrong system gives $t_i = 50$ for every start, while the correct values run from 28.3 to 64.6. There $Q_{i+1,i} = b_i = i(M - i)/M^2$ but $Q_{i,i+1} = d_{i+1} = (i + 1)(M - i - 1)/M^2$.

</details>
:::

## Continuous time {#continuous}

Molecules react and ion channels open at random *times*, not at fixed steps. In a **continuous-time chain**, each event $j$ that can happen in state $\mathbf x$ has a **propensity** $a_j(\mathbf x)$: in a short time $dt$, it happens with probability $a_j(\mathbf x)\,dt$, up to terms smaller than $dt$, and then the state jumps to $\mathbf x + \nu_j$. Two facts about exponential waiting times ([Appendix A.5](Q-probability.html#exponential)) turn this into an algorithm:

- If each event $j$ would occur after an independent exponential time with rate $a_j$, the first of them occurs after an exponential time with rate $a_0 = \sum_j a_j$.
- The first event is $j$ with probability $a_j/a_0$, and which event comes first is independent of when it comes. Indeed, with $T_j$ independent and exponential with rates $a_j$,
$$ \Pr\big(\text{event } j \text{ is first, and } T_j > t\big) = \int_t^\infty a_je^{-a_js}\prod_{q \ne j}e^{-a_qs}\,ds = \frac{a_j}{a_0}\,e^{-a_0t}, $$
which is the product of $\Pr(\text{event } j \text{ is first}) = a_j/a_0$ (set $t = 0$) and $\Pr(\min_q T_q > t) = e^{-a_0t}$.

Because the exponential distribution is memoryless, nothing is lost by drawing fresh times after each event. This is **Gillespie's algorithm**, described for chemical reactions in [Gillespie (1977)](L-references.html#gillespie-1977). It produces exact sample paths of the chain, with no time step and no discretization error; [Norris](L-references.html#norris), Chapter 2, constructs continuous-time chains in the same way.

::: {.algorithm #alg:gillespie title="Gillespie's algorithm (the direct method)"}
Input: a start $\mathbf x$, an end time $T$, change vectors $\nu_j$ and propensities $a_j(\mathbf x)$ for events $j = 1, \ldots, J$, and a generator
Output: the event times and the states after them
$t \gets 0$
loop
  $c_j \gets a_1(\mathbf x) + \cdots + a_j(\mathbf x)$ for each $j$, and $a_0 \gets c_J$ // cumulative sums
  if $a_0 = 0$ then stop // nothing can happen any more
  draw $u_1$ and $u_2$ uniformly from $[0, 1)$
  $t \gets t - \ln(1 - u_1)/a_0$ // exponential wait, by inverse transform
  if $t > T$ then stop // the state at $T$ is the current one
  $j \gets$ the first index with $c_j > u_2\,a_0$ // event $j$ with probability $a_j/a_0$
  $\mathbf x \gets \mathbf x + \nu_j$, and record $(t, \mathbf x)$
:::

**The distribution.** On a finite set of states, let $p_{\mathbf x}(t)$ be the probability of state $\mathbf x$ at time $t$. Probability flows into $\mathbf x$ from each $\mathbf x - \nu_j$, and out of $\mathbf x$ by each event:

$$ \frac{dp_{\mathbf x}}{dt} = \sum_j\Big[a_j(\mathbf x - \nu_j)\,p_{\mathbf x - \nu_j}(t) - a_j(\mathbf x)\,p_{\mathbf x}(t)\Big]. $$ {#eq:master}

This is the **master equation**. A term whose $\mathbf x - \nu_j$ is not a possible state is left out, and $a_j(\mathbf x) = 0$ whenever $\mathbf x + \nu_j$ is not a possible state. Collect the probabilities in a vector $\mathbf p(t)$. Then [[eq:master]] is a linear system $\mathbf p' = G\mathbf p$ ([Chapter 8](08-odes.html)), whose matrix $G$ has entry $a_j(\mathbf x)$ in row $\mathbf x + \nu_j$ and column $\mathbf x$, and $-\sum_j a_j(\mathbf x)$ on the diagonal. Each column of $G$ adds to 0, the continuous-time version of a column-stochastic matrix. The solution is $\mathbf p(t) = e^{tG}\mathbf p(0)$, which `scipy.linalg.expm` computes.

```{.python .live .setup}
def gillespie(x0, changes, propensities, t_end, rng):
    """One exact path of a continuous-time chain. Returns event times and states (one row per state)."""
    t, x = 0.0, np.array(x0, dtype=float)
    times, states = [0.0], [x.copy()]
    while True:
        c = np.cumsum(propensities(x))
        a0 = c[-1]
        if a0 <= 0:
            break
        t -= np.log(1 - rng.random()) / a0            # waiting time
        if t > t_end:
            break
        j = np.searchsorted(c, rng.random() * a0, side="right")   # which event
        x = x + changes[j]
        times.append(t); states.append(x.copy())
    return np.array(times), np.array(states)

def at_times(times, states, t_grid):
    """The state of a path at the times t_grid (the path is constant between events)."""
    return states[np.searchsorted(times, t_grid, side="right") - 1]
```

## Model-driven: ion channels and the Hodgkin–Huxley gate {#channels}

In the Hodgkin–Huxley model of [Chapter 9](09-dynamics.html#hh), the potassium conductance is $\bar g_{\text{K}}n^4$, and the gate variable $n$ obeys [[eq:gate]], $n' = \alpha_n(1 - n) - \beta_nn$. Now consider a patch of membrane with $N$ gates, each closed or open. A closed gate opens at rate $\alpha_n$, an open one closes at rate $\beta_n$, and the gates act independently. With $O$ open gates, the two events are

$$ \begin{aligned} O \to O + 1 &\text{ with propensity } \alpha_n(N - O), \\ O \to O - 1 &\text{ with propensity } \beta_nO. \end{aligned} $$

For a single gate ($N = 1$), the master equation for $p_{\text{open}}(t)$ is $p_{\text{open}}' = \alpha_n(1 - p_{\text{open}}) - \beta_np_{\text{open}}$. That is [[eq:gate]]: **$n(t)$ is the probability that one gate is open.** If a channel opens only when four independent gates are open, its probability of being open is $n^4$, which is one way to read Hodgkin and Huxley's fourth power. (As [Chapter 9](09-dynamics.html#fourth-power) explains, the fit does not prove that mechanism.)

Hold the voltage at $-25$ mV, as in a voltage clamp. There, the rates of Chapter 9 are $\alpha_n \approx 0.316$ and $\beta_n \approx 0.0758$ per ms. Start with 16 of $N = 50$ gates open, about the share $n_\infty(-65) \approx 0.318$ at rest:

```{.python .live}
N = 50
alpha, beta = 0.3157, 0.07582                 # per ms, at -25 mV
changes = [np.array([1.0]), np.array([-1.0])]
props = lambda x: np.array([alpha * (N - x[0]), beta * x[0]])

rng = np.random.default_rng(1952)
t_grid = np.linspace(0, 10, 101)
paths = np.array([at_times(*gillespie([16], changes, props, 10, rng), t_grid)[:, 0] for _ in range(300)])

n_inf, tau_n = alpha / (alpha + beta), 1 / (alpha + beta)
n = n_inf - (n_inf - 16 / N) * np.exp(-t_grid / tau_n)          # the gate equation, exactly solved

plt.figure()
for k in range(3):
    plt.step(t_grid, paths[k], where="post", lw=1)
plt.plot(t_grid, paths.mean(axis=0), "k", lw=2, label="mean of 300 paths")
plt.plot(t_grid, N * n, "--", color="C3", lw=2, label="N n(t)")
plt.xlabel("time (ms)"); plt.ylabel("open gates"); plt.legend(); plt.tight_layout(); plt.show()
late = paths[:, -1]
print(f"at 10 ms: mean {late.mean():.2f} ± {2 * late.std(ddof=1) / np.sqrt(late.size):.2f},  N n = {N * n[-1]:.2f}")
print(f"standard deviation {late.std(ddof=1):.2f};  in the long run, binomial: {np.sqrt(N * n_inf * (1 - n_inf)):.2f}")
```

Each path is noisy, but their mean follows the deterministic gate equation. That is no accident.

::: {.theorem #thm:markov-mean-field title="When the mean obeys the rate equation"}
Let $\mathbf X(t)$ be a continuous-time chain on a finite set $S$ of states in $\mathbb R^d$, with events $j = 1, \ldots, J$, change vectors $\nu_j$, and propensities $a_j \ge 0$ that vanish wherever the event would leave $S$. Let its distribution obey the master equation [[eq:master]], and let $\mathbf m(t) = \operatorname{E}[\mathbf X(t)]$. Then
$$ \frac{d\mathbf m}{dt} = \sum_j\nu_j\operatorname{E}\big[a_j(\mathbf X(t))\big]. $$
If, in addition, every propensity is affine on $S$, $a_j(\mathbf x) = k_j + \mathbf w_j^{\mathsf T}\mathbf x$, then $\mathbf m$ solves the rate equation exactly:
$$ \frac{d\mathbf m}{dt} = \sum_j\nu_j\,a_j(\mathbf m). $$
:::

<details class="proof"><summary>Proof</summary>

The sum $\mathbf m = \sum_{\mathbf x \in S}\mathbf x\,p_{\mathbf x}$ is finite, so it can be differentiated term by term. By [[eq:master]],
$$ \mathbf m' = \sum_j\Big[\sum_{\mathbf x}\mathbf x\,a_j(\mathbf x - \nu_j)\,p_{\mathbf x - \nu_j} - \sum_{\mathbf x}\mathbf x\,a_j(\mathbf x)\,p_{\mathbf x}\Big]. $$
In the first sum put $\mathbf y = \mathbf x - \nu_j$. It becomes $\sum_{\mathbf y}(\mathbf y + \nu_j)a_j(\mathbf y)p_{\mathbf y}$, over the $\mathbf y \in S$ with $\mathbf y + \nu_j \in S$, and the other $\mathbf y \in S$ may be added because $a_j(\mathbf y) = 0$ for them. So the bracket is $\sum_{\mathbf y}\nu_j\,a_j(\mathbf y)\,p_{\mathbf y} = \nu_j\operatorname{E}[a_j(\mathbf X)]$. If $a_j$ is affine, linearity of expectation ([Appendix A.5](Q-probability.html#expectation)) gives $\operatorname{E}[a_j(\mathbf X)] = k_j + \mathbf w_j^{\mathsf T}\mathbf m = a_j(\mathbf m)$.

</details>

For the gates, $a_1 = \alpha_n(N - O)$ and $a_2 = \beta_nO$ are affine, so $\operatorname{E}[O(t)]/N$ obeys [[eq:gate]] exactly, for every $N$: at a fixed voltage, the gate equation is the exact equation for the *mean* fraction of open gates in a finite patch. A numerical check: solving the master equation with `expm` for $N = 50$ gives $\operatorname{E}[O]$ equal to $Nn(t)$ to about $10^{-13}$ at $t = 0.5, 2, 5$ and $10$ ms. That is all the theorem guarantees. The conductance involves $(O/N)^4$, and $\operatorname{E}[(O/N)^4] \ne \operatorname{E}[O/N]^4$ for finite $N$. In a neuron that is not clamped, $V$ itself fluctuates with the channels, and so do the rates. Neither is covered. Nor does the gate equation show the noise around the mean. In the long run each gate is open with probability $n_\infty$, independently, so $O$ is binomial with standard deviation $\sqrt{Nn_\infty(1 - n_\infty)}$. Relative to the mean, that is proportional to $1/\sqrt N$: a large patch is nearly deterministic, and a small one is not.

![Gillespie's algorithm for $N = 6$ gates at $-25$ mV. Step through it. Each step draws an exponential waiting time with the total rate $a_0$, then chooses which event happens in proportion to its propensity. The captions give the numbers drawn.](anim:gillespie)

## Model-driven: a dimerization reaction {#dimer}

The theorem needs affine propensities. Most chemistry is not affine. In the reaction $\text{A} + \text{A} \rightleftharpoons \text{D}$, two molecules of A combine into a dimer D, which can split again. With $x$ molecules of A there are $x(x - 1)/2$ pairs, so the propensities are

$$ \begin{aligned} a_1 &= c_1\frac{x(x - 1)}{2} && (x \to x - 2,\ y \to y + 1), \\ a_2 &= c_2\,y && (x \to x + 2,\ y \to y - 1), \end{aligned} $$

where $y$ is the number of dimers. Since $x + 2y = X_0$ stays fixed, the states are finite. The rate equation of [[thm:markov-mean-field]], written for $x$, is $x' = -c_1x(x - 1) + c_2(X_0 - x)$, but the true mean obeys

$$ \begin{aligned} \frac{d}{dt}\operatorname{E}[X] &= -c_1\operatorname{E}[X(X - 1)] + c_2\big(X_0 - \operatorname{E}[X]\big) \\ &= -c_1\big(m(m - 1) + \operatorname{Var}X\big) + c_2(X_0 - m), \end{aligned} $$

with $m = \operatorname{E}[X]$. The variance pulls the mean below the rate equation.

**An exact counterexample.** Start with $X_0 = 2$ molecules of A and no back reaction ($c_2 = 0$). The only event turns both A's into one D, at rate $c_1$, so $\operatorname{E}[X(t)] = 2e^{-c_1t} \to 0$. The rate equation $x' = -c_1x(x - 1)$ with $x(0) = 2$ has the solution $x(t) = 1/(1 - \tfrac12e^{-c_1t})$, which tends to 1. It predicts half a dimer and one molecule of A left over forever, which is impossible.

With more molecules the gap shrinks but does not vanish. The box below uses $X_0 = 10$, $c_1 = 0.05$ and $c_2 = 0.1$ per second (hypothetical values). It computes the exact mean from the master equation, the rate equation with `solve_ivp`, and an average of Gillespie paths:

```{.python .live}
X0, c1, c2 = 10, 0.05, 0.1
ys = np.arange(X0 // 2 + 1)                    # number of dimers; x = X0 - 2y
xs = X0 - 2 * ys
G = np.zeros((ys.size, ys.size))
for j, (x, y) in enumerate(zip(xs, ys)):
    a1, a2 = c1 * x * (x - 1) / 2, c2 * y
    if j + 1 < ys.size: G[j + 1, j] += a1       # A + A -> D
    if j > 0: G[j - 1, j] += a2                 # D -> A + A
    G[j, j] = -(a1 + a2)
p0 = np.zeros(ys.size); p0[0] = 1.0
t_grid = np.linspace(0, 20, 81)
exact = np.array([xs @ expm(G * t) @ p0 for t in t_grid])

rate = solve_ivp(lambda t, x: [-c1 * x[0] * (x[0] - 1) + c2 * (X0 - x[0])], (0, 20), [X0],
                 t_eval=t_grid, rtol=1e-10, atol=1e-10).y[0]

rng = np.random.default_rng(7)
changes = [np.array([-2.0, 1.0]), np.array([2.0, -1.0])]
props = lambda s: np.array([c1 * s[0] * (s[0] - 1) / 2, c2 * s[1]])
sims = np.array([at_times(*gillespie([X0, 0], changes, props, 20, rng), t_grid)[:, 0] for _ in range(400)])

plt.figure()
plt.plot(t_grid, exact, label="exact mean (master equation)")
plt.plot(t_grid, rate, "--", label="rate equation")
plt.plot(t_grid[::4], sims.mean(axis=0)[::4], "o", ms=4, label="mean of 400 Gillespie paths")
plt.xlabel("time (s)"); plt.ylabel("molecules of A"); plt.legend(); plt.tight_layout(); plt.show()
se = sims[:, -1].std(ddof=1) / np.sqrt(len(sims))
print(f"at t = 20 s: exact {exact[-1]:.3f}, rate equation {rate[-1]:.3f}, simulation {sims[:, -1].mean():.2f} ± {2 * se:.2f}")
```

The exact mean settles near 3.67, while the rate equation settles at exactly 4, where $-0.05 \cdot 4 \cdot 3 + 0.1 \cdot 6 = 0$. The simulation agrees with the exact mean. For large numbers of molecules, the variance is small compared with $m^2$, and the rate equations of [Chapter 8](08-odes.html) are an excellent approximation. For a few molecules, as in a single cell, they can be wrong.

![The mean and the rate equation. Left: $N = 50$ gates at $-25$ mV. The exact mean from the master equation and the gate equation [[eq:gate]] coincide, as [[thm:markov-mean-field]] guarantees for affine propensities; three Gillespie paths show the noise around them. Right: dimerization with $X_0 = 10$. The propensity $c_1x(x-1)/2$ is quadratic, and the exact mean (solid) settles below the rate equation (dashed).](fig:mean-field)

::: {.callout .quiz title="Check yourself"}
1. In state $\mathbf x$, three events have propensities 2, 3 and 5 per second. What is the distribution of the time to the next event, and its mean? What is the probability that the next event is the second one?
2. Gillespie's algorithm draws $u_1 = 0.5$ for the waiting time when $a_0 = 4$ per second. How long is the wait?
3. Radioactive decay of $N_0$ atoms, each with rate $k$, has the single event $x \to x - 1$ with propensity $kx$. Does $\operatorname{E}[X(t)] = N_0e^{-kt}$ hold exactly, or only for large $N_0$?

<details><summary>Answers</summary>

1. Exponential with rate $a_0 = 10$ per second, so its mean is $0.1$ s. The second event comes first with probability $3/10$.
2. $-\ln(1 - 0.5)/4 = \ln 2/4 \approx 0.173$ s.
3. Exactly, for every $N_0$: the propensity is linear, so by [[thm:markov-mean-field]] the mean solves $m' = -km$ with $m(0) = N_0$. (Each atom decays independently with probability $1 - e^{-kt}$, which gives the same answer.)

</details>
:::

## Data-driven: wet and dry days {#weather}

Whether it rains tomorrow depends on whether it rained today. A simple model of daily rainfall at one place is a chain with two states, dry (0) and wet (1). The probabilities are not known: they must be estimated from a record. The records below are **simulated**, from a made-up chain, so that we can compare the estimates with the truth. Four years are generated. The first three are used to fit the model, and the fourth is held back to test it.

**The estimate.** Let $x_0, x_1, \ldots, x_K$ be an observed sequence of states $1, \ldots, n$. Let $n_{ij}$ be the number of moves to $i$ from $j$, that is, the number of steps $k$ with $x_k = j$ and $x_{k+1} = i$. Let $n_j = \sum_i n_{ij}$ be the number of moves out of $j$. Given $x_0$, the probability of the record is a product of one factor $P_{x_{k+1}x_k}$ per move, so the **likelihood** of a transition matrix $P$ is

$$ L(P) = \prod_{k=0}^{K-1}P_{x_{k+1}x_k} = \prod_{i,j}P_{ij}^{\,n_{ij}}. $$ {#eq:chain-likelihood}

The **maximum-likelihood estimate** is the column-stochastic matrix that makes the observed record most probable.

::: {.theorem #thm:markov-mle title="Maximum-likelihood estimate of a transition matrix"}
Suppose that $n_j > 0$ for every state $j$. Over all column-stochastic $n \times n$ matrices $P$, the likelihood [[eq:chain-likelihood]] has exactly one maximizer,
$$ \hat P_{ij} = \frac{n_{ij}}{n_j}. $$
:::

<details class="proof"><summary>Proof</summary>

*Separate the columns.* With the convention $0^0 = 1$, $L(P) = \prod_j\prod_iP_{ij}^{n_{ij}}$, and column $j$ of $P$ appears only in the factor $L_j = \prod_iP_{ij}^{n_{ij}}$. The constraints, $P_{ij} \ge 0$ and $\sum_iP_{ij} = 1$, also act on each column separately. So $P$ maximizes $L$ exactly when each column $\mathbf q = (P_{1j}, \ldots, P_{nj})$ maximizes $L_j$. Fix $j$, and write $c_i = n_{ij}$ and $c = n_j > 0$.

*Find the candidate with Lagrange multipliers.* Suppose first that every $c_i > 0$, and look for a maximizer with every $q_i > 0$. Maximize $f(\mathbf q) = \ln L_j = \sum_ic_i\ln q_i$ subject to $g(\mathbf q) = \sum_iq_i - 1 = 0$. Since $\nabla g = \mathbf 1 \ne \mathbf 0$, the Lagrange condition ([Appendix A.2](B-multivariable.html#lagrange), [[eq:lagrange-multiplier]]) at a maximizer is $c_i/q_i = \lambda$ for every $i$. So $q_i = c_i/\lambda$, and adding gives $\lambda = c$. The candidate is $\hat q_i = c_i/c$. When some $c_i = 0$ there is no interior critical point, but the same formula, which gives $\hat q_i = 0$ for those $i$, is still the candidate; the next step covers both cases.

*Prove that it is the maximum.* Lagrange's condition is only necessary, and it says nothing about maximizers with some $q_i = 0$. So compare $\hat{\mathbf q}$ with every other probability vector $\mathbf q$ directly. If $q_i = 0$ for some $i$ with $c_i > 0$, then $L_j(\mathbf q) = 0 < L_j(\hat{\mathbf q})$. Otherwise, let $I = \{i : c_i > 0\}$, and use $\ln y \le y - 1$, with equality only at $y = 1$:
$$ \begin{aligned} \ln\frac{L_j(\mathbf q)}{L_j(\hat{\mathbf q})} &= \sum_{i \in I}c_i\ln\frac{q_i}{\hat q_i} = c\sum_{i \in I}\hat q_i\ln\frac{q_i}{\hat q_i} \\ &\le c\sum_{i \in I}\hat q_i\Big(\frac{q_i}{\hat q_i} - 1\Big) = c\Big(\sum_{i \in I}q_i - 1\Big) \le 0. \end{aligned} $$
Equality needs $q_i = \hat q_i$ for every $i \in I$, and then $\sum_{i \in I}q_i = 1$ forces $q_i = 0 = \hat q_i$ for $i \notin I$. So $\hat{\mathbf q}$ is the only maximizer.

</details>

In words: estimate each probability by the fraction of observed moves out of $j$ that went to $i$. A state that was never left gives $n_j = 0$, and the data say nothing about its column. A move that was never seen gets the estimate 0, which is not the same as impossible.

```{.python .live}
P_true = np.array([[0.75, 0.45],                # made-up chain: column 0 = from dry, column 1 = from wet
                   [0.25, 0.55]])
rng = np.random.default_rng(42)
days = np.zeros(4 * 365, dtype=int)
for k in range(days.size - 1):
    days[k + 1] = rng.random() < P_true[1, days[k]]
fit, test = days[:3 * 365], days[3 * 365:]

counts = np.zeros((2, 2))
np.add.at(counts, (fit[1:], fit[:-1]), 1)       # counts[i, j] = moves to i from j
P_hat = counts / counts.sum(axis=0)
print("counts:\n", counts)
print("estimate:\n", np.round(P_hat, 3))

def wet_share(P):
    """Steady-state probability of a wet day: a P_10 = b P_01 with a + b = 1."""
    return P[1, 0] / (P[1, 0] + P[0, 1])

print(f"steady-state share of wet days: estimate {wet_share(P_hat):.3f}, truth {wet_share(P_true):.3f}")
```

**How uncertain is the estimate? A parametric bootstrap.** If the fitted chain were the truth, how much would the estimate vary from one three-year record to another? Simulate many records of the same length from $\hat P$, estimate each one, and look at the spread. The spread estimates the standard error.

```{.python .live}
def simulate(P, length, start, copies, rng):
    """`copies` independent records of a two-state chain, simulated side by side (one per row)."""
    x = np.zeros((copies, length), dtype=int); x[:, 0] = start
    for k in range(length - 1):
        x[:, k + 1] = rng.random(copies) < P[1, x[:, k]]
    return x

def estimate(x):
    c = np.zeros((2, 2)); np.add.at(c, (x[1:], x[:-1]), 1)
    return c / c.sum(axis=0)

rng = np.random.default_rng(1)
boot = [estimate(x) for x in simulate(P_hat, fit.size, fit[0], 500, rng)]
stay_dry = np.array([Pb[0, 0] for Pb in boot])
share = np.array([wet_share(Pb) for Pb in boot])
print(f"P(dry -> dry): {P_hat[0, 0]:.3f}, bootstrap standard error {stay_dry.std(ddof=1):.3f}")
print(f"wet share:     {wet_share(P_hat):.3f}, bootstrap standard error {share.std(ddof=1):.3f}")
print(f"binomial formula for P(dry -> dry): {np.sqrt(P_hat[0, 0] * (1 - P_hat[0, 0]) / counts[:, 0].sum()):.3f}")
```

For a single entry, the bootstrap agrees with the binomial formula $\sqrt{\hat P_{ij}(1 - \hat P_{ij})/n_j}$, because the moves out of $j$ behave like $n_j$ independent trials. The bootstrap needs no formula, so it also works for the share of wet days, which depends on two entries at once.

**Validate on the held-out year.** A model fitted to three years should predict the fourth. Two predictions:

- *The share of wet days* should be the steady-state share, within its uncertainty.
- *Dry spells.* By the Markov property, after the first dry day of a spell, each further day is dry with probability $P_{00}$, independently of the past. So the length of a dry spell is geometric ([Appendix A.5](Q-probability.html#distributions)): $\Pr(\text{length} = s) = P_{00}^{\,s-1}(1 - P_{00})$ for $s = 1, 2, \ldots$, with mean $1/(1 - P_{00})$.

```{.python .live}
def spells(x, state):
    """Lengths of the runs of `state` that start and end inside the record."""
    edges = np.flatnonzero(np.diff(np.r_[-1, x, -1]))      # where the value changes
    runs = np.diff(edges)
    values = np.r_[-1, x][edges[:-1] + 1]
    keep = values == state
    keep[0] = keep[-1] = False                              # runs cut off by the ends of the record
    return runs[keep]

dry = spells(test, 0)
s = np.arange(1, 16)
print(f"held-out year: wet share {test.mean():.3f}; predicted long-run share {wet_share(P_hat):.3f} ± {2 * share.std(ddof=1):.3f} (uncertainty of the estimate only)")
print(f"mean dry spell: held out {dry.mean():.2f} ± {2 * dry.std(ddof=1) / np.sqrt(dry.size):.2f} days ({dry.size} spells); "
      f"predicted {1 / (1 - P_hat[0, 0]):.2f}")
plt.figure()
plt.bar(s, [np.mean(dry == k) for k in s], color="lightgray", label="held-out year")
plt.plot(s, P_hat[0, 0]**(s - 1) * (1 - P_hat[0, 0]), "o-", label="geometric, from the fit")
plt.xlabel("length of dry spell (days)"); plt.ylabel("fraction of spells"); plt.legend(); plt.tight_layout(); plt.show()
```

Both predictions agree with the held-out year to within the uncertainties. With real data they might not, and a failure is informative. If long dry spells were more common than the geometric law allows, tomorrow would depend on more than today, and a chain on pairs of days, or with seasons, would be the next model to try.

![Dry spells in a fourth, held-out year of simulated record, against the geometric distribution predicted by the chain fitted to the first three years.](fig:dry-spells)

**Your turn.** Write `estimate_P(x, n)` for a record `x` of states $0, \ldots, n - 1$. It returns the maximum-likelihood estimate of [[thm:markov-mle]] as a column-stochastic array, and raises a `ValueError` if some state is never left.

```{.python .live .exercise}
def estimate_P(x, n):
    """Maximum-likelihood transition matrix (columns add to 1) from the record x."""
    # TODO
    raise NotImplementedError
```

```{.python .live .check}
x = [0, 0, 1, 2, 1, 0, 0, 2, 2, 1, 1, 0]
P = estimate_P(x, 3)
expected = np.array([[2/4, 2/4, 0], [1/4, 1/4, 2/3], [1/4, 1/4, 1/3]])
assert np.allclose(P, expected), f"got\n{P}"
assert np.allclose(P.sum(axis=0), 1)
try:
    estimate_P([0, 1, 0, 1, 2], 3)
except ValueError:
    pass
else:
    raise AssertionError("state 2 is never left: expected a ValueError")
print("All checks passed.")
```

::: {.callout .next title="Where this leads"}
Chains with infinitely many states, such as a random walk on the integers, can wander off forever. The theory of recurrence and transience decides when they come back, and the ergodic theorem says when the long-run fraction of time spent in a state equals its steady-state probability, which is what makes long single runs usable after all; [Norris](L-references.html#norris) is the standard introduction. How many steps a chain needs to get close to its steady state, its mixing time, is the subject of [Levin, Peres and Wilmer](L-references.html#levin-peres-wilmer). In statistical physics, the Metropolis method turns the question around: it builds a chain whose steady state is a given Boltzmann distribution, so that simulating the chain samples the distribution (N. Metropolis, A. W. Rosenbluth, M. N. Rosenbluth, A. H. Teller and E. Teller, *Journal of Chemical Physics* 21, 1087–1092, 1953). For reactions with many molecules, Gillespie's algorithm becomes slow, and approximations such as tau-leaping and stochastic differential equations take over, sitting between the exact chain and the rate equations.
:::

## Summary

| Task | Tool | Check |
|:---|:---|:---|
| Sample a distribution | inverse transform; cumulative sums for discrete | histogram against the density |
| Steady state | eigenvector, or the linear system [[eq:steady-solve]] | $P\mathbf p = \mathbf p$; the two methods agree |
| Speed of approach | $\lvert\lambda_2\rvert$ | ratio of successive distances |
| Absorption | $B(I - Q) = R$ and $(I - Q^{\mathsf T})\mathbf t = \mathbf 1$ | simulation, with standard errors |
| Continuous time | Gillespie's algorithm; the master equation with `expm` | mean against the master equation |
| A chain from data | counts divided by totals; parametric bootstrap | held-out data |

**References and further reading** (optional; full details in [Appendix C.5](L-references.html)): [Brown](L-references.html#brown), 8.3 (random numbers) and 14.7 (Monte Carlo integration); [Stanescu and Lee](L-references.html#stanescu), 9.5 (Monte Carlo integration); [Mitsotakis](L-references.html#mitsotakis), 12.2.5 (a Markov chain on a network). For the theory of Markov chains: [Norris](L-references.html#norris), Chapters 1–3; [Kemeny and Snell](L-references.html#kemeny-snell), Chapter III, for absorbing chains; [Levin, Peres and Wilmer](L-references.html#levin-peres-wilmer), Chapter 4, for convergence; and [Horn and Johnson](L-references.html#horn-johnson), Chapter 8, for nonnegative matrices. The original paper on the algorithm is [Gillespie (1977)](L-references.html#gillespie-1977), *Journal of Physical Chemistry* 81(25), 2340–2361.

## Practice problems {#practice}

These problems are similar in scope to exam questions: about 10–15 minutes each, by hand with a calculator, without a computer. A solution is hidden under each one. The printed code and its output are for reading, not running; in the code, `np` is NumPy.

**Problem 1 (Astronomy: drawing the masses of stars).** In a common model of a newborn star cluster, the Salpeter law, the number of stars per unit mass is proportional to $M^{-2.35}$, for masses $M$ from $a = 0.1$ to $b = 100$ solar masses. Write $s = 1.35$.

(a) Show that the cdf of a star's mass is $F(M) = (a^{-s} - M^{-s})/(a^{-s} - b^{-s})$ for $a \le M \le b$.

(b) Find $F^{-1}(u)$.

(c) Find the median mass. Use $0.1^{-1.35} \approx 22.39$, $100^{-1.35} \approx 0.0020$ and $11.19^{-1/1.35} \approx 0.167$.

(d) Stars above about 8 solar masses end as supernovae. What fraction $q$ of stars is that? Use $8^{-1.35} \approx 0.0604$.

(e) A student samples $10^4$ masses with the code below, which prints `median mass 5.958, fraction above 8: 0.2563`.

```python
rng = np.random.default_rng(1955)
a, b, s = 0.1, 100.0, 1.35
u = rng.random(10_000)
M = (a**-s - u * (a**-s - b**-s))**(1 / s)
print(f"median mass {np.median(M):.3f}, fraction above 8: {np.mean(M > 8):.4f}")
```

Find the bug and write the corrected line.

(f) After the correction, the code prints `median mass 0.168, fraction above 8: 0.0024`. About how large is the standard error of the fraction above 8?

(g) Is the corrected output consistent with (c) and (d)?

<details><summary>Solution</summary>

(a) The density is $f(M) = CM^{-(s+1)}$, and $\int_a^MCt^{-(s+1)}\,dt = \tfrac Cs(a^{-s} - M^{-s})$. Choosing $C$ so that $F(b) = 1$ gives the formula.

(b) $F$ is continuous and strictly increasing on $[a, b]$, so solve $u = F(M)$: $M^{-s} = a^{-s} - u(a^{-s} - b^{-s})$, and
$$ F^{-1}(u) = \big(a^{-s} - u\,(a^{-s} - b^{-s})\big)^{-1/s}. $$
By [[thm:markov-inverse-transform]], $F^{-1}(U)$ with $U$ uniform has the right distribution.

(c) The median is $F^{-1}(0.5) = (22.39 - 0.5 \times 22.39)^{-1/1.35} \approx 11.19^{-1/1.35} \approx 0.167$ solar masses: half of all stars are lighter than a sixth of the Sun.

(d) The fraction is
$$
q = 1 - F(8) = \frac{8^{-s} - b^{-s}}{a^{-s} - b^{-s}} \approx \frac{0.0604 - 0.0020}{22.39} \approx 0.0026.
$$

(e) The exponent should be $-1/s$: the line should be `M = (a**-s - u * (a**-s - b**-s))**(-1 / s)`. With $+1/s$, the median of the sampled distribution is $11.19^{1/1.35} \approx 5.98$, and the buggy code printed a sample median of $5.958$, close to it.

(f) After the correction, the fraction above 8 estimates $q$, and its standard error is $\sqrt{q(1-q)/N} \approx \sqrt{0.0026/10^4} \approx 0.0005$.

(g) The printed $0.0024$ is within one standard error of $0.0026$: consistent. But the relative error is about 20%, so a rare event needs many more samples than the median does.

</details>

**Problem 2 (Genetics: substitutions in DNA).** In a simple model of DNA evolution (the Jukes–Cantor model), each site of a sequence holds one of four bases. In each time step, a site changes with probability $a$, to each of the other three bases with probability $a/3$. Take $a = 0.0075$, a made-up value.

(a) Check that the $4 \times 4$ transition matrix is $P = (1 - \tfrac43a)I + \tfrac a3\mathbf 1\mathbf 1^{\mathsf T}$, where $\mathbf 1\mathbf 1^{\mathsf T}$ is the matrix of all ones.

(b) Use $\mathbf 1\mathbf 1^{\mathsf T}\mathbf 1 = 4\cdot\mathbf 1$ and $\mathbf 1\mathbf 1^{\mathsf T}\mathbf v = \mathbf 0$ when $\mathbf 1^{\mathsf T}\mathbf v = 0$ to find the eigenvalues of $P$.

(c) What is the steady state?

(d) Show that the probability that a site has its original base after $k$ steps is $\tfrac14 + \tfrac34(1 - \tfrac43a)^k$. *Hint:* write $\mathbf e_1 = \tfrac14\mathbf 1 + (\mathbf e_1 - \tfrac14\mathbf 1)$ and apply (b) to each piece.

(e) Evaluate the probability of (d) for $k = 100$, using $0.99^{100} \approx 0.366$.

(f) The simulation below follows 2000 sites for 100 steps and prints `fraction unchanged: 0.5235, standard error 0.0112`.

```python
rng = np.random.default_rng(7)
a, sites, generations = 0.0075, 2000, 100
start = rng.integers(0, 4, sites)
base = start.copy()
for g in range(generations):
    mutate = rng.random(sites) < a
    base[mutate] = (base[mutate] + rng.integers(1, 4, mutate.sum())) % 4
same = base == start
print(f"fraction unchanged: {same.mean():.4f}, standard error {same.std(ddof=1) / np.sqrt(sites):.4f}")
```

Is the output consistent with (e)?

(g) About how many sites would be needed to bring the standard error down to $0.001$?

<details><summary>Solution</summary>

(a) $P_{ii} = 1 - a$, and $P_{ij} = a/3$ for $i \ne j$, which is $(1 - \tfrac43a)I + \tfrac a3\mathbf 1\mathbf 1^{\mathsf T}$ since $\mathbf 1\mathbf 1^{\mathsf T}$ adds $\tfrac a3$ to every entry.

(b) $P\mathbf 1 = (1 - \tfrac43a + \tfrac43a)\mathbf 1 = \mathbf 1$, and $P\mathbf v = (1 - \tfrac43a)\mathbf v$ for each of the three independent vectors $\mathbf v$ with $\mathbf 1^{\mathsf T}\mathbf v = 0$. So the eigenvalues are $1$ and $1 - \tfrac43a = 0.99$ (three times).

(c) The steady state is $\mathbf p = \tfrac14\mathbf 1$: all bases equally likely.

(d) Start with base 1, $\mathbf p_0 = \mathbf e_1 = \tfrac14\mathbf 1 + (\mathbf e_1 - \tfrac14\mathbf 1)$, where the second vector has entries that add to 0. So $\mathbf p_k = \tfrac14\mathbf 1 + 0.99^k(\mathbf e_1 - \tfrac14\mathbf 1)$, whose first entry is $\tfrac14 + \tfrac34\cdot0.99^k$.

(e) For $k = 100$: $0.25 + 0.75 \times 0.366 \approx 0.525$.

(f) The output is $0.5235$, and $|0.5235 - 0.525| \approx 0.0015$ is far less than one standard error, $0.0112$: consistent.

(g) The standard error is $\sqrt{q(1-q)/N}$, which falls like $1/\sqrt N$. To bring it from $0.0112$ to $0.001$ needs $(0.0112/0.001)^2 \approx 125$ times as many sites, roughly $250{,}000$. (Equivalently, $N = q(1 - q)/0.001^2 \approx 0.25/10^{-6}$.)

</details>

**Problem 3 (Neuroscience: a channel that inactivates).** A hypothetical sodium channel has three states: closed (C), open (O) and inactivated (I). It moves C → O at rate $k_1 = 2$ per ms, O → C at rate $k_2 = 1$ per ms, and O → I at rate $k_3 = 0.5$ per ms, and it never leaves I.

(a) Once the channel is open, how long does it stay open, on average?

(b) Once the channel is open, with what probability does it inactivate rather than close?

(c) Starting closed, how many times does the channel open, on average, before it inactivates?

(d) Starting closed, what is the expected total time spent open? (You may use: expected total time = expected number of openings × mean length of one opening, [Appendix A.5](Q-probability.html#expectation).)

(e) Gillespie's algorithm is in state O, with the events ordered O → C, O → I. It draws $u_1 = 0.6$ for the waiting time and $u_2 = 0.7$ for the event. Find the waiting time and the event. Use $\ln 0.4 \approx -0.916$.

<details><summary>Solution</summary>

(a) Two events can end the open state, with total rate $a_0 = k_2 + k_3 = 1.5$ per ms, so the open time is exponential with mean $1/1.5 \approx 0.67$ ms.

(b) The channel inactivates with probability $k_3/a_0 = \tfrac13$.

(c) Each opening ends in inactivation with probability $\tfrac13$, independently of the earlier openings, and otherwise the channel closes and must open again. So the number of openings is geometric with mean $3$. (As an absorbing chain on the moves: from C the next state is O; from O it is C with probability $\tfrac23$ and I with $\tfrac13$.)

(d) Each opening lasts $\tfrac23$ ms on average, so the expected total open time is $3 \times \tfrac23 = 2$ ms, which is $1/k_3$.

(e) $\tau = -\ln(1 - 0.6)/1.5 = 0.916/1.5 \approx 0.61$ ms. The cumulative propensities are $c_1 = 1$ and $c_2 = 1.5$, and $u_2a_0 = 1.05$. The first $c_j$ above $1.05$ is $c_2$, so the channel inactivates.

</details>

**Problem 4 (Chemistry: when the rate equation fails).** Molecules A and B react, $\text{A} + \text{B} \to \text{C}$, with propensity $c\,x_{\text{A}}x_{\text{B}}$. Start with equal numbers, $x_{\text{A}} = x_{\text{B}} = n_0$, so that $x_{\text{A}} = x_{\text{B}}$ at all times.

(a) The rate equation for $x = x_{\text{A}}$ is $x' = -cx^2$. Solve it.

(b) Take $n_0 = 1$. Show that $\operatorname{E}[X(t)] = e^{-ct}$.

(c) Compare $\operatorname{E}[X(t)]$ from (b) with the solution of (a) at $ct = 1$.

(d) Which hypothesis of [[thm:markov-mean-field]] fails?

(e) The code below averages $10^4$ Gillespie paths (simplified, since there is only one event) and prints the fraction of A left at $t = 1$:

```python
def mean_A(nA, c, t_end, runs, rng):
    left = np.empty(runs)
    for k in range(runs):
        x, t = nA, 0.0
        while x > 0:
            t += rng.exponential(1 / (c * x * x))
            if t > t_end:
                break
            x -= 1
        left[k] = x
    return left.mean(), left.std(ddof=1) / np.sqrt(runs)

rng = np.random.default_rng(3)
for nA, c in [(1, 1.0), (100, 0.01)]:
    m, se = mean_A(nA, c, 1.0, 10000, rng)
    print(f"start {nA:3d} of each: mean fraction left {m / nA:.4f} (se {se / nA:.4f})")
```

It prints

```
start   1 of each: mean fraction left 0.3677 (se 0.0048)
start 100 of each: mean fraction left 0.4995 (se 0.0004)
```

Interpret the first line, using your answer to (c).

(f) Interpret the second line, using the rate equation of (a).

(g) Why does the rate equation do well in the second case?

<details><summary>Solution</summary>

(a) $-x'/x^2 = c$ integrates to $1/x = 1/n_0 + ct$, so $x(t) = n_0/(1 + n_0ct)$.

(b) With one A and one B, the single event has propensity $c$, so the waiting time is exponential with rate $c$ and $\Pr(X(t) = 1) = e^{-ct}$. Hence $\operatorname{E}[X(t)] = e^{-ct}$.

(c) At $ct = 1$, the truth is $e^{-1} \approx 0.368$, while the rate equation gives $1/(1 + 1) = 0.5$.

(d) The propensity $cx^2$ is not affine, so the theorem does not apply. Here $\operatorname{E}[X^2] = \operatorname{E}[X]$ (since $X$ is 0 or 1), not $\operatorname{E}[X]^2$.

(e) The first line agrees with $e^{-1} \approx 0.3679$ to well within one standard error, and is about 28 standard errors away from 0.5.

(f) In the second line, the rate equation predicts $100/(1 + 100 \times 0.01) = 50$ molecules, a fraction of 0.5, and the simulation agrees to within about one standard error.

(g) With 100 molecules, $\operatorname{Var}[X]$ is small compared with $\operatorname{E}[X]^2$, so $\operatorname{E}[X^2] \approx \operatorname{E}[X]^2$ and the rate equation is nearly exact.

</details>

**Problem 5 (Epidemiology: an outbreak in a household).** In the **Reed–Frost model**, infection spreads in generations. Each person infected in one generation is infectious for that generation only, and infects each susceptible member of the household independently with probability $p$. Take a household of three with one infected person, and $p = 0.4$. The transient states are (2 susceptible, 1 infectious) and (1 susceptible, 1 infectious). Once nobody is infectious, or nobody is left to infect, the outcome is settled. So the absorbing states are the **final sizes**, the total number ever infected: 1, 2 or 3. With the states in the order listed,
$$ Q = \begin{pmatrix} 0 & 0\\ 0.48 & 0\end{pmatrix}, \qquad R = \begin{pmatrix} 0.36 & 0\\ 0 & 0.6\\ 0.16 & 0.4\end{pmatrix}. $$

(a) Explain the entries $0.48$, $0.36$ and $0.16$ of the first column.

(b) Check that each column of $\begin{pmatrix} Q\\ R\end{pmatrix}$ adds to 1.

(c) Solve $B(I - Q) = R$ by hand for the probabilities of each final size, starting from one infected person.

(d) Using (c), what is the probability that the whole household is infected?

(e) Using (c), what is the expected final size?

(f) A student computes the expected number of generations before the outbreak is settled, using the line below. It prints `[1.   1.48]`.

```python
tau = np.linalg.solve(np.eye(2) - Q, np.ones(2))
```

Find the bug.

(g) Give the correct expected numbers of generations.

(h) Why would a symmetric example not catch the bug?

<details><summary>Solution</summary>

(a) From (2, 1), each susceptible escapes with probability $1 - p = 0.6$, independently. Exactly one is infected with probability $2 \times 0.4 \times 0.6 = 0.48$, which leads to (1, 1). Both escape with probability $0.36$: the outbreak ends with final size 1. Both are infected with probability $0.16$: everyone has been infected, final size 3.

(b) Column sums: $0 + 0.48 + 0.36 + 0 + 0.16 = 1$ and $0 + 0 + 0 + 0.6 + 0.4 = 1$.

(c) $I - Q = \begin{pmatrix} 1 & 0\\ -0.48 & 1\end{pmatrix}$, so $W = (I - Q)^{-1} = \begin{pmatrix} 1 & 0\\ 0.48 & 1\end{pmatrix}$ and $B = RW$. Its first column is $0.36$, $0.6 \times 0.48 = 0.288$ and $0.16 + 0.4 \times 0.48 = 0.352$. So from one case, the final size is 1, 2 or 3 with probabilities $0.36$, $0.288$ and $0.352$, which add to 1.

(d) The whole household is infected with probability $0.352$.

(e) The expected final size is $0.36 + 2(0.288) + 3(0.352) = 1.992$.

(f) The line uses $I - Q$ instead of $I - Q^{\mathsf T}$. The expected times look forward from each state, along its column of $Q$, which gives the transpose.

(g) The correct line, `tau = np.linalg.solve(np.eye(2) - Q.T, np.ones(2))`, prints `[1.48 1.  ]`. From the start there is always one generation, plus a second one with probability $0.48$; from (1, 1) there is exactly one. The buggy line swaps the two answers.

(h) For a symmetric $Q$ the two systems are the same, so a test on a symmetric example, such as a fair random walk, cannot catch this bug.

</details>

**Problem 6 (Geology: a sequence of rock layers).** A hypothetical core is logged every meter, giving 20 layers of sandstone (S), shale (H) and limestone (L), from the bottom up:
$$ \text{S S H H H L L H H S S H H H L L L H H S} $$

(a) Count the transitions, and find the maximum-likelihood transition matrix, with the states ordered (S, H, L) and columns adding to 1.

(b) Find the steady state of the fitted chain by hand.

(c) Compare the steady state of (b) with the fractions of the three rocks in the core.

(d) The fitted chain never goes from sandstone straight to limestone. Does that mean such a move is impossible?

(e) Is the fitted chain regular?

(f) Estimate the standard error of the estimated probability that limestone stays limestone.

<details><summary>Solution</summary>

(a) There are 19 moves. From S (4 moves): 2 to S, 2 to H. From H (10 moves): 2 to S, 6 to H, 2 to L. From L (5 moves): 2 to H, 3 to L. By [[thm:markov-mle]],
$$ \hat P = \begin{pmatrix} 0.5 & 0.2 & 0\\ 0.5 & 0.6 & 0.4\\ 0 & 0.2 & 0.6\end{pmatrix}. $$

(b) Row 1 of $\hat P\mathbf p = \mathbf p$: $0.5p_{\mathrm S} + 0.2p_{\mathrm H} = p_{\mathrm S}$, so $p_{\mathrm H} = 2.5p_{\mathrm S}$. Row 3: $0.2p_{\mathrm H} + 0.6p_{\mathrm L} = p_{\mathrm L}$, so $p_{\mathrm L} = 0.5p_{\mathrm H} = 1.25p_{\mathrm S}$. Then $p_{\mathrm S}(1 + 2.5 + 1.25) = 1$ gives $\mathbf p = (4/19, 10/19, 5/19) \approx (0.21, 0.53, 0.26)$.

(c) The core has $(5, 10, 5)/20 = (0.25, 0.50, 0.25)$: close, for a record this short.

(d) No. Only 4 moves out of sandstone were seen. Even if a move to limestone had probability $0.2$, the chance of seeing none in 4 moves would be $0.8^4 \approx 0.41$. The estimate 0 means "not observed".

(e) The fitted chain is regular: S reaches L in two steps through H, and L reaches S through H, so every entry of $\hat P^2$ is positive (for example $(\hat P^2)_{\mathrm{LS}} = 0.2 \times 0.5 = 0.1$).

(f) The moves out of L behave like $n_{\mathrm L} = 5$ independent trials, so the standard error of $\hat P_{\mathrm{LL}} = 0.6$ is about $\sqrt{0.6 \times 0.4/5} \approx 0.22$: the data barely constrain it.

</details>

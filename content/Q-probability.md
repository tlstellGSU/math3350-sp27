---
title: "Probability"
---

::: {.callout .objectives title="After this appendix you can"}
- Compute conditional probabilities, and split a probability into cases with the law of total probability.
- Describe a random variable by its pmf, pdf or cdf, and compute its mean and variance.
- Explain why the variance of a mean of $N$ independent samples is $\sigma^2/N$, and state what the law of large numbers and the central limit theorem add.
- Explain what a standard error and a 95% interval mean for a Monte Carlo estimate.
- Recognize the uniform, Bernoulli, binomial, geometric, Poisson, normal and exponential distributions in a scientific setting.
- Compute a covariance, and use the rule $\operatorname{Cov}(B\mathbf y) = B\operatorname{Cov}(\mathbf y)B^{\mathsf T}$.
- Use the memoryless property of the exponential distribution, and the fact that the first of several independent exponential events is again exponential.
:::

Monte Carlo integration ([Chapter 4](04-calculus.html#monte-carlo)) and Markov chains ([Chapter 10](10-markov.html)) both rest on a small amount of probability. This appendix collects it, with the hypotheses stated in full. Short proofs are in collapsible boxes; you can skip them on a first reading. No earlier course in probability is assumed. A free textbook for more is Grinstead and Snell's *Introduction to Probability* (American Mathematical Society).

```{.python .live .setup}
import numpy as np
import matplotlib.pyplot as plt
rng = np.random.default_rng(1)
```

## Events and conditional probability {#events}

An experiment with a random outcome has a **sample space** $\Omega$, the set of all possible outcomes. An **event** is a set of outcomes. A **probability** assigns a number $\Pr(A)$ to each event so that

1. $\Pr(A) \ge 0$ for every event $A$;
2. $\Pr(\Omega) = 1$;
3. if $A_1, A_2, \ldots$ are **disjoint** (no two share an outcome), then $\Pr(A_1 \cup A_2 \cup \cdots) = \Pr(A_1) + \Pr(A_2) + \cdots$.

Everything else follows from these three axioms. For example, $A$ and its complement $A^c$ are disjoint with union $\Omega$, so $\Pr(A^c) = 1 - \Pr(A)$. And $\Pr(A \cup B) = \Pr(A) + \Pr(B) - \Pr(A \cap B)$, since the overlap is otherwise counted twice. This page writes $\Pr$ rather than $P$, because $P$ is the transition matrix in Chapters 6 and 10.

**Conditional probability.** If $\Pr(B) > 0$, the probability of $A$ given that $B$ happened is

$$ \Pr(A \mid B) = \frac{\Pr(A \cap B)}{\Pr(B)}. $$ {#eq:prob-conditional}

It is the share of $B$ that also lies in $A$. Read backwards, it is the **multiplication rule** $\Pr(A \cap B) = \Pr(A \mid B)\Pr(B)$. Two carriers of a recessive allele ($Aa \times Aa$) have a child with genotype $aa$ with probability $1/4$. Given that the child is not $aa$, the probability that it is a carrier $Aa$ is $(1/2)/(3/4) = 2/3$, not $1/2$.

**Independence.** Events $A$ and $B$ are **independent** if $\Pr(A \cap B) = \Pr(A)\Pr(B)$. When $\Pr(B) > 0$, this says $\Pr(A \mid B) = \Pr(A)$: knowing $B$ does not change the chance of $A$. Several events are independent if this product rule holds for every subcollection of them. Independent is not the same as disjoint. Disjoint events with positive probabilities are never independent, since $\Pr(A \cap B) = 0 < \Pr(A)\Pr(B)$.

::: {.callout .note title="The law of total probability"}
Let $B_1, \ldots, B_n$ be disjoint events whose union is $\Omega$, with every $\Pr(B_i) > 0$. Then for every event $A$,
$$ \Pr(A) = \sum_{i=1}^n \Pr(A \mid B_i)\,\Pr(B_i). $$
:::

<details class="proof"><summary>Proof</summary>

The sets $A \cap B_i$ are disjoint, and their union is $A$. By axiom 3 and the multiplication rule, $\Pr(A) = \sum_i \Pr(A \cap B_i) = \sum_i \Pr(A \mid B_i)\Pr(B_i)$.

</details>

The law splits a hard probability into cases that are each easy. Combined with [[eq:prob-conditional]], it gives **Bayes' rule**, $\Pr(B_j \mid A) = \Pr(A \mid B_j)\Pr(B_j)\big/\sum_i \Pr(A \mid B_i)\Pr(B_i)$, which reverses a condition.

**This is one step of a Markov chain.** Let $X_k$ be the state of a chain at step $k$. Split on where the chain is now:
$$ \Pr(X_{k+1} = j) = \sum_i \Pr(X_{k+1} = j \mid X_k = i)\,\Pr(X_k = i). $$
With the column-stochastic matrix of [Chapter 6](06-eigen.html#markov), whose entry $P_{ji}$ is the probability of moving from state $i$ to state $j$, this sum is the $j$th entry of $P\mathbf p_k$. So $\mathbf p_{k+1} = P\mathbf p_k$ is the law of total probability, written as a matrix–vector product.

## Random variables {#random-variables}

A **random variable** $X$ is a number determined by the outcome of an experiment: the number of decays a detector counts in one second, or the time until a molecule reacts.

- $X$ is **discrete** if it takes finitely many or countably many values $x_1, x_2, \ldots$. Its **probability mass function** (pmf) is $p(x) = \Pr(X = x)$. It satisfies $p(x) \ge 0$ and $\sum_x p(x) = 1$.
- $X$ is **continuous** if it has a **probability density function** (pdf) $f \ge 0$ with $\int_{-\infty}^\infty f(x)\,dx = 1$ and
  $$ \Pr(a \le X \le b) = \int_a^b f(x)\,dx \quad \text{for all } a \le b. $$
  Then $\Pr(X = x) = 0$ for every single value $x$, and $f(x)$ is not a probability: it can exceed 1. For small $h$, $\Pr(x \le X \le x + h) \approx f(x)\,h$ wherever $f$ is continuous.

Both kinds have a **cumulative distribution function** (cdf) $F(x) = \Pr(X \le x)$. It is nondecreasing, continuous from the right, tends to $0$ as $x \to -\infty$ and to $1$ as $x \to \infty$, and gives $\Pr(a < X \le b) = F(b) - F(a)$. For a discrete variable, $F$ is a staircase that jumps by $p(x_i)$ at each $x_i$. For a continuous one, $F(x) = \int_{-\infty}^x f(t)\,dt$, so $F' = f$ wherever $f$ is continuous (the fundamental theorem of calculus, [Appendix A.1](A-calculus.html#integrals)).

::: {.callout .note title="Sampling with the inverse cdf"}
Let $F$ be a cdf that is continuous and strictly increasing on an interval $I$, with $F$ rising from $0$ to $1$ across $I$, and let $U$ be uniform on $(0, 1)$. Then $X = F^{-1}(U)$ has cdf $F$.
:::

<details class="proof"><summary>Proof</summary>

$F^{-1}$ is increasing, so $X \le x$ exactly when $U \le F(x)$. Hence $\Pr(X \le x) = \Pr(U \le F(x)) = F(x)$, since $\Pr(U \le u) = u$ for $0 \le u \le 1$.

</details>

This is how a program turns uniform random numbers into samples of another distribution. For the exponential cdf $F(t) = 1 - e^{-\lambda t}$ of the [last section](#exponential), $F^{-1}(u) = -\ln(1 - u)/\lambda$. [Chapter 10](10-markov.html) uses this method, and its discrete version with cumulative sums.

## Expectation and variance {#expectation}

The **expectation** (mean) of $X$ is its probability-weighted average,

$$ \operatorname{E}[X] = \sum_x x\,p(x) \quad \text{(discrete)}, \qquad \operatorname{E}[X] = \int_{-\infty}^\infty x\,f(x)\,dx \quad \text{(continuous)}, $$

provided the sum or integral converges absolutely. Otherwise $X$ has no mean. A function of $X$ has $\operatorname{E}[g(X)] = \sum_x g(x)\,p(x)$, or $\int g(x) f(x)\,dx$, under the same proviso. The mean is often written $\mu$. For an event $A$, the **indicator** $\mathbf 1_A$ is $1$ if $A$ happens and $0$ if not, and $\operatorname{E}[\mathbf 1_A] = \Pr(A)$.

::: {.callout .note title="Linearity of expectation"}
If $X$ and $Y$ have finite means and $a, b$ are constants, then
$$ \operatorname{E}[aX + bY] = a\operatorname{E}[X] + b\operatorname{E}[Y]. $$
This holds whether or not $X$ and $Y$ are independent.
:::

<details class="proof"><summary>Proof (discrete case)</summary>

Let $p(x, y) = \Pr(X = x, Y = y)$ be the joint pmf. Summing it over $y$ gives $\Pr(X = x)$, and summing over $x$ gives $\Pr(Y = y)$. The sums converge absolutely, so they may be rearranged:
$$ \begin{aligned} \operatorname{E}[aX + bY] &= \sum_{x, y}(ax + by)\,p(x, y) \\ &= a\sum_x x\sum_y p(x, y) + b\sum_y y\sum_x p(x, y) \\ &= a\operatorname{E}[X] + b\operatorname{E}[Y]. \end{aligned} $$
The continuous case is the same argument with integrals.

</details>

The **variance** measures spread about the mean $\mu$:

$$ \operatorname{Var}(X) = \operatorname{E}\big[(X - \mu)^2\big] = \operatorname{E}[X^2] - \mu^2. $$ {#eq:prob-variance}

The second form follows by expanding the square and using linearity. The **standard deviation** $\operatorname{sd}(X) = \sqrt{\operatorname{Var}(X)}$ has the units of $X$. By linearity, $\operatorname{E}[aX + b] = a\mu + b$ and $\operatorname{Var}(aX + b) = a^2\operatorname{Var}(X)$: a shift does not change the spread.

**Example (a pmf).** Let $X$ be the roll of a fair die, so $p(x) = 1/6$ for $x = 1, \ldots, 6$. Then
$$ \begin{aligned} \operatorname{E}[X] &= \frac{1 + 2 + \cdots + 6}{6} = \frac{21}{6} = 3.5, \\ \operatorname{E}[X^2] &= \frac{1 + 4 + 9 + 16 + 25 + 36}{6} = \frac{91}{6}, \end{aligned} $$
so by [[eq:prob-variance]], $\operatorname{Var}(X) = \tfrac{91}{6} - 3.5^2 = \tfrac{182 - 147}{12} = \tfrac{35}{12} \approx 2.92$, and $\operatorname{sd}(X) \approx 1.71$. The mean $3.5$ is not a value $X$ can take. It is the long-run average of many rolls.

**Example (a pdf).** Let $T$ have the exponential density $f(t) = \lambda e^{-\lambda t}$ for $t \ge 0$ (and $0$ for $t < 0$), with a rate $\lambda > 0$; it is the subject of the [last section](#exponential). Integrate by parts with $u = t$ and $dv = \lambda e^{-\lambda t}\,dt$, so $v = -e^{-\lambda t}$:
$$ \operatorname{E}[T] = \int_0^\infty t\,\lambda e^{-\lambda t}\,dt = \Big[-t e^{-\lambda t}\Big]_0^\infty + \int_0^\infty e^{-\lambda t}\,dt = 0 + \frac1\lambda = \frac1\lambda. $$
(The boundary term is $0$ because $te^{-\lambda t} \to 0$ as $t \to \infty$.) A second integration by parts gives $\operatorname{E}[T^2] = 2/\lambda^2$, so $\operatorname{Var}(T) = 2/\lambda^2 - 1/\lambda^2 = 1/\lambda^2$.

**Independent random variables.** $X$ and $Y$ are **independent** if every event about $X$ is independent of every event about $Y$: $\Pr(X \in A, Y \in B) = \Pr(X \in A)\Pr(Y \in B)$ for all sets $A$, $B$. For discrete variables it is enough that the joint pmf factors, $p(x, y) = p_X(x)\,p_Y(y)$. Several variables are independent if this holds for every subcollection, and then functions $g(X)$, $h(Y)$ of independent variables are again independent. Independent variables with finite means satisfy

$$ \operatorname{E}[XY] = \operatorname{E}[X]\,\operatorname{E}[Y]. $$

In the discrete case, $\sum_{x, y} xy\,p_X(x)p_Y(y) = \big(\sum_x x\,p_X(x)\big)\big(\sum_y y\,p_Y(y)\big)$. Without independence this fails: if $X$ is $\pm 1$ with probability $1/2$ each, then $\operatorname{E}[X\cdot X] = 1$ but $\operatorname{E}[X]^2 = 0$.

::: {.callout .note title="Variance of a sum of independent variables"}
If $X_1, \ldots, X_n$ are independent with finite variances, then
$$ \operatorname{Var}(X_1 + \cdots + X_n) = \operatorname{Var}(X_1) + \cdots + \operatorname{Var}(X_n). $$
:::

<details class="proof"><summary>Proof</summary>

Let $\mu_i = \operatorname{E}[X_i]$ and $Y_i = X_i - \mu_i$, so $\operatorname{E}[Y_i] = 0$. By linearity the sum has mean $\sum\mu_i$, so
$$ \operatorname{Var}\Big(\sum_i X_i\Big) = \operatorname{E}\Big[\Big(\sum_i Y_i\Big)^2\Big] = \sum_i \operatorname{E}[Y_i^2] + \sum_{i \ne j}\operatorname{E}[Y_iY_j]. $$
For $i \ne j$, $Y_i$ and $Y_j$ are independent, so $\operatorname{E}[Y_iY_j] = \operatorname{E}[Y_i]\operatorname{E}[Y_j] = 0$. (The products have finite means because $\lvert Y_iY_j\rvert \le \tfrac12(Y_i^2 + Y_j^2)$.) What is left is $\sum_i \operatorname{E}[Y_i^2] = \sum_i\operatorname{Var}(X_i)$.

</details>

The proof uses independence only through $\operatorname{E}[Y_iY_j] = 0$ for each pair, so pairwise independence is enough. Some independence is needed: $\operatorname{Var}(X + X) = \operatorname{Var}(2X) = 4\operatorname{Var}(X)$, not $2\operatorname{Var}(X)$. Standard deviations do **not** add. The standard deviation of a sum of $n$ independent copies of $X$ is $\sqrt n\,\operatorname{sd}(X)$, not $n\,\operatorname{sd}(X)$.

```{.python .live}
M = 1_000_000
X = rng.integers(1, 7, M)            # a fair die: mean 3.5
Y = X**2                             # depends on X completely
print("E[2X + 3Y] =", (2*X + 3*Y).mean(), "  linearity:", 2*3.5 + 3*91/6)

A = rng.exponential(1.0, M)          # variance 1
B = rng.uniform(0, 1, M)             # variance 1/12, independent of A
print("Var(A + B) =", (A + B).var(), "  sum of variances:", 1 + 1/12)
print("Var(A + A) =", (A + A).var(), "  four times Var(A), not twice")
```

**A random number of terms.** Let $T_1, T_2, \ldots$ be independent, each with the same distribution as $T$ and a finite mean, and let $N$ be a random count in $\{0, 1, 2, \ldots\}$ that has a finite mean and is independent of all the $T_i$. Then the total $S = T_1 + \cdots + T_N$ has
$$ \operatorname{E}[S] = \operatorname{E}[N]\,\operatorname{E}[T]. $$
The reason: given $N = n$, linearity gives the total the mean $n\operatorname{E}[T]$. Averaging over $n$ with the weights $\Pr(N = n)$ (the law of total probability, applied to means) gives $\sum_n n\operatorname{E}[T]\Pr(N = n) = \operatorname{E}[N]\operatorname{E}[T]$. For example, roll a fair die and then toss that many fair coins. The expected number of heads is $3.5 \times \tfrac12 = 1.75$. [Chapter 10](10-markov.html), Problem 3, uses this rule for the total time a channel spends open over a random number of openings. There the hypothesis holds: by part 3 of the theorem on [the first of several exponential events](#exponential), how long an opening lasts is independent of how it ends, so the number of openings is independent of their lengths. The independence of $N$ from the terms matters: if you stop as soon as a term is large, the stopping rule depends on the terms and the formula can fail.

### Covariance {#covariance}

Two random variables can vary together. Their **covariance** is
$$ \operatorname{Cov}(X, Y) = \operatorname{E}\big[(X - \operatorname{E}X)(Y - \operatorname{E}Y)\big] = \operatorname{E}[XY] - \operatorname{E}[X]\operatorname{E}[Y]. $$
The second form follows by expanding the product and using linearity. It is positive when $X$ and $Y$ tend to be above their means together, and negative when one tends to be above its mean while the other is below. $\operatorname{Cov}(X, X) = \operatorname{Var}(X)$. Independent variables have covariance $0$, since $\operatorname{E}[XY] = \operatorname{E}[X]\operatorname{E}[Y]$. In general, expanding the square $(X - \operatorname{E}X + Y - \operatorname{E}Y)^2$ gives $\operatorname{Var}(X + Y) = \operatorname{Var}(X) + \operatorname{Var}(Y) + 2\operatorname{Cov}(X, Y)$.

**The covariance matrix.** A **random vector** $\mathbf y = (y_1, \ldots, y_m)$ is a list of random variables, such as $m$ measurements. Its mean $\operatorname{E}[\mathbf y]$ is the vector of the means $\operatorname{E}[y_i]$. Its **covariance matrix** $\operatorname{Cov}(\mathbf y)$ is the $m \times m$ matrix whose $(i, j)$ entry is $\operatorname{Cov}(y_i, y_j)$. In matrix form,
$$ \operatorname{Cov}(\mathbf y) = \operatorname{E}\big[(\mathbf y - \operatorname{E}[\mathbf y])(\mathbf y - \operatorname{E}[\mathbf y])^{\mathsf T}\big], $$
where the expectation of a matrix is taken entry by entry. The matrix is symmetric, and its diagonal holds the variances. If the $y_i$ are independent, each with variance $\sigma^2$, then $\operatorname{Cov}(\mathbf y) = \sigma^2 I$.

::: {.callout .note title="Covariance of a linear function"}
If $B$ is a constant $p \times m$ matrix and $\mathbf y$ is a random vector with $m$ entries, then
$$ \begin{aligned} \operatorname{E}[B\mathbf y] &= B\operatorname{E}[\mathbf y], \\ \operatorname{Cov}(B\mathbf y) &= B\operatorname{Cov}(\mathbf y)B^{\mathsf T}. \end{aligned} $$ {#eq:prob-cov-linear}
:::

<details class="proof"><summary>Proof</summary>

Each entry of $B\mathbf y$ is a combination $\sum_j b_{ij}y_j$, so the first formula is linearity. Write $\mathbf v = \mathbf y - \operatorname{E}[\mathbf y]$. Then $B\mathbf y - \operatorname{E}[B\mathbf y] = B\mathbf v$, and $(B\mathbf v)(B\mathbf v)^{\mathsf T} = B\mathbf v\mathbf v^{\mathsf T}B^{\mathsf T}$. Each entry of $B\mathbf v\mathbf v^{\mathsf T}B^{\mathsf T}$ is a fixed combination of the entries of $\mathbf v\mathbf v^{\mathsf T}$, so by linearity the expectation can be moved inside: $\operatorname{E}\big[B\mathbf v\mathbf v^{\mathsf T}B^{\mathsf T}\big] = B\operatorname{E}\big[\mathbf v\mathbf v^{\mathsf T}\big]B^{\mathsf T} = B\operatorname{Cov}(\mathbf y)B^{\mathsf T}$.

</details>

**Example.** Let $y_1$ and $y_2$ be independent, with variances $1$ and $4$, so $\operatorname{Cov}(\mathbf y) = \begin{pmatrix} 1 & 0 \\ 0 & 4 \end{pmatrix}$. Their sum $u = y_1 + y_2$ and difference $v = y_1 - y_2$ are $B\mathbf y$ with $B = \begin{pmatrix} 1 & 1 \\ 1 & -1 \end{pmatrix}$. Then
$$ \operatorname{Cov}\begin{pmatrix} u \\ v \end{pmatrix} = \begin{pmatrix} 1 & 1 \\ 1 & -1 \end{pmatrix}\begin{pmatrix} 1 & 0 \\ 0 & 4 \end{pmatrix}\begin{pmatrix} 1 & 1 \\ 1 & -1 \end{pmatrix} = \begin{pmatrix} 5 & -3 \\ -3 & 5 \end{pmatrix}. $$
So $\operatorname{Var}(u) = \operatorname{Var}(v) = 5$, as the variance of a sum of independent variables says, but $\operatorname{Cov}(u, v) = 1 - 4 = -3$: the sum and the difference are not independent, even though $y_1$ and $y_2$ are. (Matrix products are reviewed in [Appendix A.3](C-linear-algebra.html#maps).)

In least squares the coefficients are $\mathbf c = B\mathbf y$ for a fixed matrix $B$, and [[eq:prob-cov-linear]] with $\operatorname{Cov}(\mathbf y) = \sigma^2 I$ gives their covariance matrix [[eq:covariance]] in [Chapter 3](03-fitting.html). The square roots of its diagonal entries are the standard errors of the coefficients.

```{.python .live}
M = 1_000_000
y = rng.normal(0, [1, 2], (M, 2))    # independent columns, variances 1 and 4
B = np.array([[1, 1], [1, -1]])
print(np.cov((y @ B.T).T))           # close to [[5, -3], [-3, 5]]
```

## Means of many samples {#mean}

Let $X_1, \ldots, X_N$ be independent, each with mean $\mu$ and variance $\sigma^2 < \infty$. A common case is $N$ independent repeats of one measurement, or $N$ independent samples from one distribution (**independent and identically distributed**, iid). Their **sample mean** is

$$ \bar X_N = \frac1N\sum_{i=1}^N X_i. $$

::: {.callout .note title="Mean and variance of a sample mean"}
Under these hypotheses,
$$ \operatorname{E}[\bar X_N] = \mu, \qquad \operatorname{Var}(\bar X_N) = \frac{\sigma^2}{N}, \qquad \operatorname{sd}(\bar X_N) = \frac{\sigma}{\sqrt N}. $$
:::

<details class="proof"><summary>Proof</summary>

By linearity, $\operatorname{E}[\bar X_N] = \tfrac1N\cdot N\mu = \mu$. By the variance of a sum of independent variables and $\operatorname{Var}(aX) = a^2\operatorname{Var}(X)$, $\operatorname{Var}(\bar X_N) = \tfrac{1}{N^2}\cdot N\sigma^2 = \sigma^2/N$.

</details>

The standard deviation of the mean shrinks like $1/\sqrt N$. This is the $1/\sqrt N$ of Monte Carlo: a hundred times more samples buy one more digit.

::: {.callout .note title="Chebyshev's inequality"}
If $X$ has mean $\mu$ and finite variance $\sigma^2$, then for every $\varepsilon > 0$,
$$ \Pr\big(\lvert X - \mu\rvert \ge \varepsilon\big) \le \frac{\sigma^2}{\varepsilon^2}. $$
:::

<details class="proof"><summary>Proof</summary>

Let $A$ be the event $\lvert X - \mu\rvert \ge \varepsilon$. At every outcome, $(X - \mu)^2 \ge \varepsilon^2\,\mathbf 1_A$: on $A$ the left side is at least $\varepsilon^2$, and off $A$ the right side is $0$. Take expectations of both sides: $\sigma^2 \ge \varepsilon^2\operatorname{E}[\mathbf 1_A] = \varepsilon^2\Pr(A)$.

</details>

If $\sigma > 0$, take $\varepsilon = k\sigma$: a variable is $k$ or more standard deviations from its mean with probability at most $1/k^2$, whatever its distribution. The bound is often far from sharp: for $k = 2$ it gives $1/4$, while for a normal variable the probability is about $0.046$.

::: {.callout .note title="The weak law of large numbers"}
Let $X_1, X_2, \ldots$ be independent, each with mean $\mu$ and variance $\sigma^2 < \infty$. Then for every $\varepsilon > 0$,
$$ \Pr\big(\lvert\bar X_N - \mu\rvert \ge \varepsilon\big) \le \frac{\sigma^2}{N\varepsilon^2} \longrightarrow 0 \quad \text{as } N \to \infty. $$
:::

<details class="proof"><summary>Proof</summary>

Apply Chebyshev's inequality to $\bar X_N$, which has mean $\mu$ and variance $\sigma^2/N$.

</details>

So the sample mean settles on the true mean. (For iid variables the law still holds if only the mean is finite, but that proof is longer.) The law of large numbers says the error goes to zero. It does not say how the error is distributed. The next theorem does.

::: {.callout .note title="The central limit theorem"}
Let $X_1, X_2, \ldots$ be iid with mean $\mu$ and variance $\sigma^2$, with $0 < \sigma^2 < \infty$. Then for every real $z$,
$$ \Pr\bigg(\frac{\bar X_N - \mu}{\sigma/\sqrt N} \le z\bigg) \longrightarrow \Phi(z) = \frac{1}{\sqrt{2\pi}}\int_{-\infty}^z e^{-t^2/2}\,dt \quad \text{as } N \to \infty, $$
where $\Phi$ is the cdf of the standard normal distribution.
:::

This is stated without proof. A proof is in Durrett, *Probability: Theory and Examples*, 5th edition (Cambridge University Press, 2019), Section 3.4, and Grinstead and Snell discuss it in their Chapter 9. Note the hypotheses: independence, identical distributions and a finite, nonzero variance. The theorem is a limit, and it does not say how large $N$ must be. For a skewed distribution, $N$ in the tens may not be enough.

**Standard error and 95% intervals.** The **standard error** of an estimate is its standard deviation as a random variable. For a sample mean it is $\sigma/\sqrt N$. In practice $\sigma$ is unknown, and the sample standard deviation $s$, with $s^2 = \tfrac{1}{N-1}\sum_i(X_i - \bar X_N)^2$, replaces it, so $\operatorname{se} = s/\sqrt N$. For the standard normal, $\Pr(\lvert Z\rvert \le 1.96) \approx 0.950$, so by the central limit theorem, for large $N$,
$$ \Pr\big(\lvert\bar X_N - \mu\rvert \le 1.96\,\operatorname{se}\big) \approx 0.95. $$
The interval $\bar X_N \pm 1.96\,\operatorname{se}$ is an approximate **95% interval**. Its meaning is about the procedure: if the experiment were repeated many times, about 95% of the intervals computed this way would contain $\mu$. The value $\mu$ is fixed, and any one interval either contains it or does not. "Within two standard errors" ($\Pr(\lvert Z\rvert \le 2) \approx 0.954$) is the usual rounded form.

**Monte Carlo integration is a sample mean.** In [[thm:quad-mc]], the points $\mathbf x_i$ are independent and uniform on $\Omega$, so the values $Y_i = f(\mathbf x_i)$ are iid with mean $\mu_f = I/V$ and variance $\sigma_f^2$, and the estimate is $\hat I = V\bar Y_N$. Each part of the theorem is a result of this section:

- $\operatorname{E}[\hat I] = I$ and $\operatorname{sd}(\hat I) = V\sigma_f/\sqrt N$ are the mean and variance of a sample mean, scaled by $V$.
- The law of large numbers says $\hat I \to I$: for every $\varepsilon > 0$, $\Pr(\lvert\hat I - I\rvert \ge \varepsilon) \to 0$.
- The central limit theorem gives the statement that $\hat I$ is within two standard errors of $I$ about 95% of the time, for large $N$.
- Chebyshev's inequality gives a guarantee for every $N$, with no limit: if $\sigma_f > 0$, then $\Pr(\lvert\hat I - I\rvert \ge 2\,V\sigma_f/\sqrt N) \le 1/4$. It is weaker, but it is not an approximation.

Run the box below. It computes the sample mean of $N$ exponential values (a skewed distribution with $\mu = \sigma = 1$), and repeats this many times. The spread matches $\sigma/\sqrt N$ for every $N$. The 95% intervals built from $s$ cover the true mean noticeably less often than 95% for small $N$ (about 87% of the time at $N = 10$), and close to 95% by $N = 200$. The central limit theorem is a statement about large $N$.

```{.python .live}
N = 10   #@ slider 2 200 2
reps = 20_000
X = rng.exponential(1.0, (reps, N))  # mu = 1, sigma = 1
xbar = X.mean(axis=1)
se = X.std(axis=1, ddof=1) / np.sqrt(N)
print(f"sd of the sample means {xbar.std():.4f},  sigma/sqrt(N) = {1/np.sqrt(N):.4f}")
print(f"intervals xbar +- 1.96 se that contain mu: {np.mean(np.abs(xbar - 1) <= 1.96*se):.3f}")

z = (xbar - 1) / (1 / np.sqrt(N))
t = np.linspace(-4, 4, 200)
plt.figure()
plt.hist(z, bins=80, range=(-4, 4), density=True, label="standardized sample means")
plt.plot(t, np.exp(-t**2 / 2) / np.sqrt(2*np.pi), label="standard normal pdf")
plt.xlabel("z"); plt.legend(); plt.tight_layout(); plt.show()
```

## Common distributions {#distributions}

| Distribution | Values | pmf or pdf | Mean | Variance | An example from science |
|:---|:---|:---|:---|:---|:---|
| Uniform$(a, b)$ | $a \le x \le b$ | $f(x) = \dfrac{1}{b - a}$ | $\dfrac{a + b}{2}$ | $\dfrac{(b - a)^2}{12}$ | The error of a reading rounded to the nearest unit is often modeled as uniform on $[-\tfrac12, \tfrac12]$. |
| Bernoulli$(p)$ | $0, 1$ | $p(1) = p$, $p(0) = 1 - p$ | $p$ | $p(1 - p)$ | Whether a child of two carriers of a recessive allele is affected, with $p = 1/4$. |
| Binomial$(n, p)$ | $0, 1, \ldots, n$ | $\dbinom nk p^k(1 - p)^{n-k}$ | $np$ | $np(1 - p)$ | The number of affected children among $n$ children of two carriers. |
| Geometric$(p)$ | $1, 2, 3, \ldots$ | $(1 - p)^{k-1}p$ | $\dfrac1p$ | $\dfrac{1 - p}{p^2}$ | The number of steps a Markov chain spends in a state that it leaves with probability $p$ at each step. |
| Poisson$(\lambda)$ | $0, 1, 2, \ldots$ | $e^{-\lambda}\dfrac{\lambda^k}{k!}$ | $\lambda$ | $\lambda$ | The number of decays a Geiger counter records in a fixed time. |
| Normal$(\mu, \sigma^2)$ | all real $x$ | $\dfrac{1}{\sigma\sqrt{2\pi}}e^{-(x - \mu)^2/(2\sigma^2)}$ | $\mu$ | $\sigma^2$ | Each velocity component of a molecule in a gas at temperature $T$, with $\mu = 0$ and $\sigma^2 = k_BT/m$. |

Some notes on the table:

- A **Bernoulli** variable is the indicator of one event that has probability $p$. Its mean is $p$, and since $X^2 = X$, its variance is $p - p^2$.
- A **binomial** variable counts the successes in $n$ independent Bernoulli$(p)$ trials. Any one order of $k$ successes and $n - k$ failures has probability $p^k(1 - p)^{n-k}$, by independence. The number of different orders is the **binomial coefficient**
  $$ \binom nk = \frac{n!}{k!\,(n - k)!}, $$
  read "$n$ choose $k$", the number of ways to choose which $k$ of the $n$ trials are the successes. For example, exactly one affected child among four can happen in $\binom41 = \tfrac{4!}{1!\,3!} = 4$ orders (the affected child is the first, second, third or fourth), so its probability is $4\cdot\tfrac14\cdot\big(\tfrac34\big)^3 = \tfrac{27}{64}$. Similarly $\binom42 = 6$. The binomial variable is a sum $X_1 + \cdots + X_n$ of independent Bernoulli variables. Linearity gives the mean $np$, and the variance of a sum of independent variables gives $np(1 - p)$, with no algebra on the pmf.
- A **geometric** variable counts the trials up to and including the first success: $k - 1$ failures and then a success. Some books count only the failures, $0, 1, 2, \ldots$, which lowers the mean by $1$ to $(1 - p)/p$ and leaves the variance unchanged. The mean follows from the series $\sum_{k \ge 1} k q^{k-1} = 1/(1 - q)^2$ for $\lvert q\rvert < 1$ ([Appendix A.1](A-calculus.html#series)), with $q = 1 - p$.
- A **Poisson** variable has mean $\sum_{k \ge 1} k e^{-\lambda}\lambda^k/k! = \lambda e^{-\lambda}\sum_{k \ge 1}\lambda^{k-1}/(k-1)! = \lambda$. It is the limit of the binomial for many trials with a small chance each: if $n \to \infty$ with $np = \lambda$ fixed, the Binomial$(n, p)$ pmf tends to the Poisson$(\lambda)$ pmf at each $k$. That is why counts of rare independent events are modeled as Poisson. Examples are decays among a huge number of nuclei, photons from a faint star, and spikes from a neuron modeled as firing at a constant rate. Its standard deviation is $\sqrt\lambda$, so a count of about $\lambda$ has a relative uncertainty of about $1/\sqrt\lambda$. For large $\lambda$, a Poisson count is approximately normal with mean $\lambda$ and variance $\lambda$. The reason is the central limit theorem: for a whole number $\lambda$, split the time into $\lambda$ windows, each with mean count $1$; the count is then a sum of $\lambda$ independent Poisson$(1)$ counts, and the number of terms grows with $\lambda$. Practice 6(c) uses this.
- The **normal** distribution is the limit in the central limit theorem. If $X$ is Normal$(\mu, \sigma^2)$, then $Z = (X - \mu)/\sigma$ is standard normal. About 68% of its probability lies within one standard deviation of the mean, 95% within $1.96$, and 99.7% within three.

The box below checks the means and variances in the table by simulation.

```{.python .live}
M = 1_000_000
p, n, lam, mu, sigma = 0.25, 10, 3.7, 2.0, 3.0
samples = {
    "uniform(-1/2, 1/2)": (rng.uniform(-0.5, 0.5, M), 0.0, 1/12),
    "Bernoulli(p)":       (rng.random(M) < p, p, p*(1 - p)),
    "binomial(n, p)":     (rng.binomial(n, p, M), n*p, n*p*(1 - p)),
    "geometric(p)":       (rng.geometric(p, M), 1/p, (1 - p)/p**2),   # counts trials, 1, 2, ...
    "Poisson(lam)":       (rng.poisson(lam, M), lam, lam),
    "normal(mu, sigma^2)": (rng.normal(mu, sigma, M), mu, sigma**2),
}
print(f"{'':22s}{'mean':>9s}{'table':>9s}{'variance':>10s}{'table':>9s}")
for name, (x, m, v) in samples.items():
    print(f"{name:22s}{x.mean():9.4f}{m:9.4f}{x.var():10.4f}{v:9.4f}")
```

## The exponential distribution {#exponential}

A continuous waiting time $T \ge 0$ is **exponential** with rate $\lambda > 0$ if

$$ f(t) = \lambda e^{-\lambda t}, \qquad \Pr(T > t) = e^{-\lambda t} \qquad (t \ge 0). $$ {#eq:prob-exponential}

Its mean is $1/\lambda$, its variance is $1/\lambda^2$, and its median is $\ln 2/\lambda$. The lifetime of a radioactive nucleus is exponential with the decay constant as its rate, and its median is the half-life. If events happen at random at a constant rate $\lambda$ (a **Poisson process**), the waiting times between events are independent and exponential with rate $\lambda$, and the number of events in a time $t$ is Poisson with mean $\lambda t$. The geometric distribution is the discrete analog of the exponential.

::: {.callout .note title="Memorylessness"}
If $T$ is exponential with rate $\lambda$, then for all $s, t \ge 0$,
$$ \Pr(T > s + t \mid T > s) = \Pr(T > t). $$
:::

<details class="proof"><summary>Proof</summary>

The event $T > s + t$ lies inside $T > s$, so by [[eq:prob-conditional]],
$$ \Pr(T > s + t \mid T > s) = \frac{\Pr(T > s + t)}{\Pr(T > s)} = \frac{e^{-\lambda(s + t)}}{e^{-\lambda s}} = e^{-\lambda t} = \Pr(T > t). $$

</details>

A nucleus that has survived for a million years is no more likely to decay in the next second than a new one. Conversely, one can show that the exponential is the only continuous distribution on $[0, \infty)$ with this property. Memorylessness is what makes a continuous-time Markov chain Markov: the time already spent in a state says nothing about how much longer the chain stays there.

::: {.callout .note title="The first of several exponential events"}
Let $T_1, \ldots, T_n$ be independent, with $T_i$ exponential with rate $\lambda_i > 0$, and let $\Lambda = \lambda_1 + \cdots + \lambda_n$. Let $T = \min(T_1, \ldots, T_n)$ be the time of the first event. Then

1. $T$ is exponential with rate $\Lambda$;
2. the probability that the first event is event $i$, that is, $T = T_i$, is $\lambda_i/\Lambda$;
3. which event comes first is independent of when it comes: $\Pr(T = T_i \text{ and } T > t) = \dfrac{\lambda_i}{\Lambda}\,e^{-\Lambda t}$ for all $t \ge 0$.
:::

<details class="proof"><summary>Proof</summary>

(1) $T > t$ exactly when every $T_j > t$. By independence,
$$ \Pr(T > t) = \prod_j \Pr(T_j > t) = \prod_j e^{-\lambda_jt} = e^{-\Lambda t}, $$
which is [[eq:prob-exponential]] with rate $\Lambda$.

(3) Fix $i$, and split on the value $s$ of $T_i$, which has density $\lambda_ie^{-\lambda_is}$. This is the law of total probability with an integral in place of the sum. Given $T_i = s$, event $i$ is first exactly when every other $T_j > s$, and by independence that has probability $\prod_{j \ne i}e^{-\lambda_js} = e^{-(\Lambda - \lambda_i)s}$. So
$$ \begin{aligned} \Pr(T = T_i \text{ and } T > t) &= \int_t^\infty \lambda_ie^{-\lambda_is}\,e^{-(\Lambda - \lambda_i)s}\,ds \\ &= \lambda_i\int_t^\infty e^{-\Lambda s}\,ds = \frac{\lambda_i}{\Lambda}\,e^{-\Lambda t}. \end{aligned} $$
Two of the $T_j$ are equal with probability $0$, so ties do not matter.

(2) Setting $t = 0$ in the last display gives $\Pr(T = T_i) = \lambda_i/\Lambda$. With (1), the display then reads $\Pr(T = T_i \text{ and } T > t) = \Pr(T = T_i)\Pr(T > t)$, which is the independence claimed in (3).

</details>

**This is Gillespie's algorithm.** In a chemical system, suppose each possible reaction $i$ fires at rate $a_i$, given the current numbers of molecules. Then the waiting time to the next reaction is exponential with rate $a_1 + \cdots + a_m$, the next reaction is reaction $i$ with probability $a_i/(a_1 + \cdots + a_m)$, and the two can be drawn independently. Draw both, update the molecule counts, recompute the rates, and repeat. [Chapter 10](10-markov.html) develops the algorithm, and these three facts are what make it exact. The same reasoning describes a system with several independent failure modes, or a nucleus with several decay channels.

```{.python .live}
M = 1_000_000
rates = np.array([1.0, 2.0, 3.0])
T = rng.exponential(1 / rates, (M, 3))     # column i has rate rates[i]
first, which = T.min(axis=1), T.argmin(axis=1)
print(f"mean of the minimum {first.mean():.4f},  1/sum(rates) = {1/rates.sum():.4f}")
print("how often each is first:", np.bincount(which) / M, "  rates/sum:", rates / rates.sum())
late = first > 0.3
print("the same, among late firsts:", np.bincount(which[late]) / late.sum())

S = rng.exponential(2.0, M)                # rate 1/2
print(f"P(S > 3 | S > 1) = {np.mean(S[S > 1] > 3):.4f},  P(S > 2) = {np.mean(S > 2):.4f},  exact {np.exp(-1):.4f}")
```

## Practice problems {#practice}

**1. (Genetics.)** Two parents are both carriers ($Aa$) of a recessive allele $a$. Each child independently receives one allele from each parent, each allele with probability $1/2$, and is affected if it is $aa$.

(a) A child is not affected. What is the probability that it is a carrier?

(b) The parents have four children. What is the probability that at least one is affected?

(c) What is the probability that exactly one of the four is affected?

(d) What is the mean of the number of affected children among the four?

(e) What is the variance of the number of affected children among the four?

<details><summary>Answer</summary>

(a) The genotypes $AA$, $Aa$, $aa$ have probabilities $1/4$, $1/2$, $1/4$. By [[eq:prob-conditional]], $\Pr(Aa \mid \text{not } aa) = (1/2)/(3/4) = 2/3$.

(b) The number affected is Binomial$(4, 1/4)$. $\Pr(\text{none}) = (3/4)^4 = 81/256$, so $\Pr(\text{at least one}) = 175/256 \approx 0.684$.

(c) With the binomial model of (b), $\Pr(\text{exactly one}) = 4\cdot\tfrac14\cdot(3/4)^3 = 108/256 \approx 0.422$.

(d) Mean $np = 1$.

(e) Variance $np(1 - p) = 4\cdot\tfrac14\cdot\tfrac34 = 0.75$.
</details>

**2. (Physics.)** A Geiger counter near a weak source records decays at an average of $2$ per $10$ seconds. Model the counts as Poisson. (The numbers are hypothetical. Use $e^{-2} \approx 0.135$ and $\sqrt{20} \approx 4.47$.)

(a) What is the probability of no counts in a 10-second window?

(b) What is the probability of at least $3$ counts in a 10-second window?

(c) In a 100-second window the counter records $30$ decays. How many standard deviations is that above the mean?

(d) Is a count of $30$ in 100 seconds surprising?

<details><summary>Answer</summary>

(a) With $\lambda = 2$, $\Pr(0) = e^{-2} \approx 0.135$.

(b) $\Pr(\ge 3) = 1 - e^{-2}(1 + 2 + 2^2/2) = 1 - 5e^{-2} \approx 0.32$.

(c) In 100 s the count is Poisson with mean $20$ and standard deviation $\sqrt{20} \approx 4.47$. The excess $10$ is $10/4.47 \approx 2.2$ standard deviations.

(d) The exact Poisson probability of $30$ or more is about $0.022$, so it is unusual but not impossible: in about 1 window in 46 it happens by chance. Record more windows before concluding that the rate changed.
</details>

**3. (Neuroscience.)** A neuron is modeled as firing at random at a constant rate of $20$ spikes per second, so that its spikes form a Poisson process (a common simplification; the rate is hypothetical). Use $e^{-1} \approx 0.368$ and $\sqrt{0.8} \approx 0.894$.

(a) What is the probability that there is no spike in a 50 ms window?

(b) There has been no spike for 50 ms. What is the probability that there is none in the next 50 ms either?

(c) The spike count in 1 s is recorded on $25$ independent trials. What is the mean of one trial's count?

(d) What is the variance of one trial's count?

(e) What is the standard error of the average count over the 25 trials?

<details><summary>Answer</summary>

(a) The wait for the first spike is exponential with rate $20$/s, so $\Pr(T > 0.05) = e^{-20\cdot 0.05} = e^{-1} \approx 0.368$.

(b) The same, $e^{-1} \approx 0.368$, by memorylessness. The neuron in this model does not "build up" to a spike.

(c) The count is Poisson with mean $20$.

(d) A Poisson count has variance equal to its mean, so the variance is $20$.

(e) The average of 25 independent counts has standard error $\sqrt{20/25} \approx 0.894$ spikes. (A real neuron's count variance often differs from its mean, which is one way to test the Poisson model.)
</details>

**4. (Chemistry.)** A molecule A can react by two independent first-order channels, $\mathrm A \to \mathrm B$ with rate constant $k_1 = 0.3$ s⁻¹ and $\mathrm A \to \mathrm C$ with $k_2 = 0.1$ s⁻¹. Treat the time to each reaction as exponential. (The rate constants are hypothetical. Use $\ln 2 \approx 0.693$.)

(a) What is the distribution of the lifetime of one molecule of A?

(b) Find the mean lifetime.

(c) Find the half-life.

(d) What fraction of the molecules become B?

(e) Does a molecule that has lasted 5 s have a different chance of becoming B than a new one?

<details><summary>Answer</summary>

(a) The lifetime is the minimum of the two channel times, so it is exponential with rate $k_1 + k_2 = 0.4$ s⁻¹.

(b) The mean is $1/0.4 = 2.5$ s.

(c) The half-life is $\ln 2/0.4 \approx 1.73$ s.

(d) $k_1/(k_1 + k_2) = 0.3/0.4 = 0.75$.

(e) No. By part 3 of the theorem on the first of several exponential events, which channel fires is independent of when it fires, so the probability is $0.75$ at every age.
</details>

**5. (Engineering reliability.)** Two identical pumps fail independently, each after an exponential time with rate $\lambda = 10^{-3}$ per hour. (Use $e^{-1/2} \approx 0.607$ and $e^{-1} \approx 0.368$.)

(a) A system that needs **both** pumps (in series) fails at the first failure. What is the distribution of its lifetime?

(b) What is the mean lifetime of the series system?

(c) What is the probability that the series system runs for more than 500 hours?

(d) A system that needs **either** pump (in parallel) fails at the second failure. What is the probability that it runs for more than 500 hours?

(e) Use memorylessness to find the mean lifetime of the parallel system.

<details><summary>Answer</summary>

(a) Exponential with rate $2\lambda = 2\times10^{-3}$ per hour.

(b) With the rate from (a), the mean is $500$ hours.

(c) $\Pr(T > 500) = e^{-1} \approx 0.368$.

(d) One pump survives 500 h with probability $R = e^{-0.5} \approx 0.607$. Both fail with probability $(1 - R)^2$, by independence, so the system survives with probability $1 - (1 - R)^2 \approx 0.845$.

(e) The first failure comes after a mean of $1/(2\lambda) = 500$ h. At that moment the other pump is, by memorylessness, as good as new, so it lasts a further $1/\lambda = 1000$ h on average. By linearity the mean lifetime is $1500$ h.
</details>

**6. (Astronomy.)** A camera collects photons from a faint star. In one exposure the count is Poisson with mean $400$.

(a) What is the standard deviation of one count?

(b) What is the relative uncertainty of one count?

(c) Give an approximate 95% range for one count.

(d) How many independent exposures must be averaged for a relative standard error of 1%?

<details><summary>Answer</summary>

(a) $\sqrt{400} = 20$ photons.

(b) $20/400 = 5\%$.

(c) A Poisson count with a large mean is close to normal (it is a sum of many independent counts, so the central limit theorem applies). So $400 \pm 1.96\cdot 20$, about $361$ to $439$; with "two standard errors", $360$ to $440$. The exact Poisson probability of $360$ to $440$ is about $0.957$.

(d) The average of $N$ exposures has standard error $20/\sqrt N$, so the relative standard error is $0.05/\sqrt N = 0.01$ when $\sqrt N = 5$, that is, $N = 25$. This is the same as one exposure 25 times as long, with mean $10^4$ and relative uncertainty $1/\sqrt{10^4} = 1\%$.
</details>

**7. (Monte Carlo.)** Estimate $I = \int_0^1 x^2\,dx$ by Monte Carlo with $N = 1125$ uniform points, as in [[thm:quad-mc]].

(a) Find $\sigma_f^2$ for $f(x) = x^2$ on $[0, 1]$.

(b) Find the standard error of the estimate.

(c) Use Chebyshev's inequality to bound the probability that the estimate is off by $0.05$ or more.

(d) How many points give a standard error of $0.001$?

<details><summary>Answer</summary>

(a) $V = 1$ and $\mu_f = 1/3$. By [[eq:prob-variance]], $\sigma_f^2 = \int_0^1 x^4\,dx - (1/3)^2 = 1/5 - 1/9 = 4/45 \approx 0.0889$.

(b) With $\sigma_f^2$ from (a), the standard error is $\sqrt{4/(45\cdot 1125)} = 2/225 \approx 0.0089$, since $45\cdot 1125 = 225^2$.

(c) $\Pr(\lvert\hat I - I\rvert \ge 0.05) \le \sigma_f^2/(N\cdot 0.05^2) = \dfrac{4/45}{1125/400} = \dfrac{1600}{50625} \approx 0.032$. That is a guarantee. The central limit theorem suggests far less: $0.05$ is $5.6$ standard errors, and a normal variable is that far out with probability about $2\times10^{-8}$.

(d) $\sigma_f/\sqrt N = 0.001$ gives $N = \sigma_f^2/10^{-6} \approx 8.9\times10^4$.
</details>

**8. (Ecology.)** In a study area, $60\%$ of a bird species' nests are in forest and $40\%$ in grassland. A nest succeeds if it fledges at least one chick. A forest nest succeeds with probability $0.5$, and a grassland nest with probability $0.3$. (The numbers are hypothetical.)

(a) What fraction of nests succeed?

(b) A nest succeeded. What is the probability that it was in forest?

<details><summary>Answer</summary>

(a) By the law of total probability, $0.5\cdot 0.6 + 0.3\cdot 0.4 = 0.30 + 0.12 = 0.42$.

(b) By Bayes' rule, $0.30/0.42 = 5/7 \approx 0.714$. Forest nests are 60% of all nests but about 71% of successful ones.
</details>

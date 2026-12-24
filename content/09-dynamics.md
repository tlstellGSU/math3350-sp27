---
title: "Oscillations, Chaos and Neurons"
---

::: {.callout .objectives title="Learning objectives"}
- Read phase portraits, Poincaré sections and bifurcation diagrams.
- Explain what can and cannot be predicted in a chaotic system, and measure how fast errors grow.
- Simulate the Hodgkin–Huxley and FitzHugh–Nagumo models of a nerve cell.
- Find where a system starts to oscillate, using fixed points and eigenvalues.
:::

::: {.callout .prereq title="What you need"}
- The Jacobian matrix of a vector field and the linear approximation it gives ([Appendix A.2](B-multivariable.html#jacobian)).
- The eigenvalues and eigenvectors of a $2 \times 2$ matrix, and the trace and determinant ([Appendix A.3](C-linear-algebra.html#eigen)).
- Complex numbers: modulus, real part, and Euler's formula $e^{i\theta} = \cos\theta + i\sin\theta$ ([Appendix A.3](C-linear-algebra.html#complex)).
- Partial derivatives, and the second-derivative test with the Hessian ([Appendix A.2](B-multivariable.html#gradient), [critical points](B-multivariable.html#critical)).
- Equilibria, their stability, and the trace–determinant table ([Appendix A.4](D-odes.html#stability)). This chapter reviews what it needs, so a first look is enough.
- Conserved quantities of a differential equation ([Appendix A.4](D-odes.html#conserved)), and how fast nearby solutions can separate ([Appendix A.4](D-odes.html#gronwall)).
- Solving an initial value problem with `solve_ivp` ([Chapter 8](08-odes.html#solve-ivp)), and finding a root with `brentq` ([Chapter 2](02-roots.html#bisection)).

If any of these is unfamiliar, read that section first. [Appendix C.1](M-readiness.html) has a short self-check.
:::

::: {.callout .frame title="The question: when does a simple rule produce complicated behavior?"}
| | |
|:--|:---------------|
| **Model-driven** | The pendulum from Newton's law; the neuron from currents across a membrane |
| **Data-driven** | Infer the exponent in the neuron's equations from recordings |
| **Verification** | Energy, tolerance studies, eigenvalues against simulation, error growth rates that do not depend on the run |
:::

::: {.callout .plan title="One week"}
1. The driven pendulum and chaos
2. Hodgkin–Huxley and FitzHugh–Nagumo
:::

This chapter uses almost everything so far: differential equations, root-finding, eigenvalues and fitting. No course in dynamical systems is assumed. The chapter introduces the few ideas it needs: the phase plane, fixed points and their stability. It states the deeper theorems in words, with references for their proofs.

## Model-driven: the driven pendulum {#pendulum}

A pendulum of length $\ell$ and mass $m$ feels gravity, friction proportional to its speed, and a periodic push. The torques about the pivot give

$$ m\ell^2\,\frac{d^2\theta}{ds^2} = -mg\ell\sin\theta - c\,\frac{d\theta}{ds} + \tau\cos(\omega_d s), $$

where $s$ is time in seconds. Measure time in units of $\sqrt{\ell/g}$, by setting $t = s\sqrt{g/\ell}$, and divide by $mg\ell$. The six constants $m$, $\ell$, $g$, $c$, $\tau$ and $\omega_d$ collapse into three:

$$ \begin{gathered} \theta'' = -\sin\theta - q\,\theta' + F\cos(\Omega t), \\ q = \frac{c}{m\sqrt{g\ell^3}}, \qquad F = \frac{\tau}{mg\ell}, \qquad \Omega = \omega_d\sqrt{\ell/g}. \end{gathered} $$ {#eq:pendulum}

![The pendulum. Gravity pulls the bob down, and its component along the path, $-mg\sin\theta$, turns it back toward the bottom.](fig:pendulum)

Here $\theta$ is the angle, $q$ measures friction, and $F$ and $\Omega$ are the strength and frequency of the push. As a first-order system, $\theta' = \omega$ and $\omega' = -\sin\theta - q\omega + F\cos(\Omega t)$.

### The phase plane {#phase-plane}

The state of the pendulum at any moment is the pair $(\theta, \omega)$: where it is and how fast it moves. The plane of these pairs is the **phase plane**. At each point, the equations give a velocity $(\theta', \omega')$, an arrow that says where the state goes next, and a solution is a curve that follows the arrows. Without the push ($F = 0$) the arrows do not change with time, and the system is **autonomous**. Because the solution through each point is unique ([Appendix A.4](D-odes.html#existence)), two solution curves of an autonomous system never cross. Three features organize the picture:

- **Fixed points** (equilibria), where both derivatives are zero: states that never change.
- **Nullclines**, the curves where one of the derivatives is zero. Fixed points are where they cross.
- **Closed curves**, which are motions that repeat forever.

The figure of the frictionless pendulum below shows all three. The rest of this section asks which fixed points attract nearby motions and which repel them.

**Fixed points without a push.** With $F = 0$, the pendulum rests where $\omega = 0$ and $\sin\theta = 0$: at the bottom, $\theta = 0$, and at the top, $\theta = \pi$. Near a fixed point, the Jacobian of the system decides what happens:

$$ J = \begin{pmatrix} 0 & 1\\ -\cos\theta & -q \end{pmatrix}, \qquad \mu^2 + q\mu + \cos\theta = 0. $$ {#eq:pendulum-jacobian}

At the bottom, $\mu = \tfrac12\big(-q \pm \sqrt{q^2 - 4}\big)$. For $q = 0.5$ the eigenvalues are complex with real part $-0.25$, so the pendulum spirals in. At the top, $\mu^2 + q\mu - 1 = 0$ has one positive and one negative root. That is a **saddle**: almost every motion near the top falls away from it.

### Why eigenvalues decide stability {#stability}

Near a fixed point $\mathbf x^*$ of an autonomous system $\mathbf x' = \mathbf f(\mathbf x)$, write $\mathbf u = \mathbf x - \mathbf x^*$. The linear approximation ([Appendix A.2](B-multivariable.html#jacobian)) gives $\mathbf u' \approx J\mathbf u$, where $J$ is the Jacobian at $\mathbf x^*$. For a linear system everything can be solved exactly, and the eigenvalues tell the whole story.

::: {.theorem #thm:dyn-linear-stability title="Stability from eigenvalues"}
1. *Linear systems.* Let $J$ be a real $n \times n$ matrix with $n$ linearly independent eigenvectors $\mathbf v_j$, with eigenvalues $\mu_j$, and let $\sigma = \max_j \operatorname{Re}\mu_j$. Every solution of $\mathbf u' = J\mathbf u$ is $\mathbf u(t) = \sum_j c_je^{\mu_jt}\mathbf v_j$ for some constants $c_j$, and $\|\mathbf u(t)\| \le Ce^{\sigma t}$ for $t \ge 0$, with $C = \sum_j|c_j|\,\|\mathbf v_j\|$. So if $\sigma < 0$, every solution tends to $\mathbf 0$. If $\sigma > 0$, there are solutions that start as close to $\mathbf 0$ as we like and grow without bound.
2. *Nonlinear systems (stated without proof).* Let $\mathbf f$ have continuous first derivatives near an equilibrium $\mathbf x^*$, with Jacobian $J$ there. If every eigenvalue of $J$ has negative real part, $\mathbf x^*$ is **asymptotically stable**: every solution that starts close enough to $\mathbf x^*$ stays close and tends to $\mathbf x^*$. If some eigenvalue has positive real part, $\mathbf x^*$ is **unstable**. If the largest real part is zero, the eigenvalues do not decide.
:::

<details class="proof"><summary>Proof of part 1</summary>

If $J\mathbf v = \mu\mathbf v$, then $\mathbf u(t) = e^{\mu t}\mathbf v$ solves the system, since $\mathbf u' = \mu e^{\mu t}\mathbf v = e^{\mu t}J\mathbf v = J\mathbf u$. So does any sum $\sum_j c_je^{\mu_jt}\mathbf v_j$. The eigenvectors form a basis, so the constants can be chosen to match any starting value $\mathbf u(0) = \sum_j c_j\mathbf v_j$, and by uniqueness ([Appendix A.4](D-odes.html#existence)) that sum is the solution. Since $|e^{\mu t}| = e^{t\operatorname{Re}\mu} \le e^{\sigma t}$ for $t \ge 0$ (by Euler's formula $e^{i\beta t} = \cos\beta t + i\sin\beta t$, which has modulus 1), the triangle inequality gives the bound.

If $\operatorname{Re}\mu_j > 0$ and $\mu_j$ is real, $\varepsilon e^{\mu_jt}\mathbf v_j$ starts at distance $\varepsilon\|\mathbf v_j\|$ and grows like $e^{t\operatorname{Re}\mu_j}$. If $\mu_j = \alpha + i\beta$ is complex, with $\mathbf v_j = \mathbf a + i\mathbf b$, the real part of $\varepsilon e^{\mu_jt}\mathbf v_j$ is a real solution, $\varepsilon e^{\alpha t}(\mathbf a\cos\beta t - \mathbf b\sin\beta t)$. Here $\mathbf a$ and $\mathbf b$ are linearly independent (otherwise $\mathbf v_j$ would be a complex multiple of a real vector, and $\mu_j$ would be real), so $m = \min_\phi\|\mathbf a\cos\phi - \mathbf b\sin\phi\| > 0$, and the solution has length at least $\varepsilon m e^{\alpha t}$, which grows without bound.

</details>

If $J$ has fewer than $n$ independent eigenvectors, terms $t^ke^{\mu t}$ appear in the solution. The conclusions are the same, except that the bound becomes $Ce^{(\sigma + \epsilon)t}$ for any $\epsilon > 0$. Part 2 says that the nonlinear terms, which are small near $\mathbf x^*$, cannot overturn a decision made by the linear part. When the largest real part is zero, they can, and something else, such as an energy, must decide.

**For a $2 \times 2$ system** the eigenvalues solve $\mu^2 - (\operatorname{tr}J)\,\mu + \det J = 0$, so the trace and the determinant decide ([Appendix A.4](D-odes.html#stability)):

| Trace and determinant | Eigenvalues | Fixed point |
|:---|:---|:---|
| $\det J < 0$ | real, one positive and one negative | **saddle**: unstable |
| $\det J = 0$ | one eigenvalue is zero | undecided by the eigenvalues if the other is negative; unstable if it is positive |
| $\det J > 0$, $\operatorname{tr}J < 0$ | both with negative real part | stable: a **spiral** if $(\operatorname{tr}J)^2 < 4\det J$, otherwise a **node** |
| $\det J > 0$, $\operatorname{tr}J > 0$ | both with positive real part | unstable spiral or node |
| $\det J > 0$, $\operatorname{tr}J = 0$ | $\pm i\sqrt{\det J}$ | undecided by the eigenvalues |

For the pendulum with $q = 0.5$, the bottom has $\operatorname{tr}J = -0.5$ and $\det J = 1$: a stable spiral, and a solution that starts at $\theta = 0.01$ shrinks like $e^{-0.25t}$, the real part of the eigenvalues. The top has $\det J = -1$: a saddle. Without friction ($q = 0$), the bottom has eigenvalues $\pm i$, and the eigenvalues do not decide. The energy, in the theorem below, does: its level curves are the closed curves of the next figure, so the frictionless pendulum swings forever.

![The phase plane without friction or a push. Each curve is a level of the energy. Inside the separatrix (orange) the pendulum swings back and forth. Outside, it goes over the top.](fig:phase-portrait)

```{.python .live .setup}
import numpy as np
import matplotlib.pyplot as plt
from math import sin, cos, exp
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

def pendulum(t, y, q, F, Omega):
    theta, omega = y
    return [omega, -sin(theta) - q * omega + F * cos(Omega * t)]

def solve(rhs, t_end, y0, args=(), t_eval=None, rtol=1e-8, atol=1e-8):
    """Solve from 0 to t_end and check for success."""
    sol = solve_ivp(rhs, (0, t_end), y0, args=args, t_eval=t_eval, rtol=rtol, atol=atol, method="DOP853")
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol

q, Omega = 0.5, 2 / 3              # friction and frequency of the push, used throughout
period = 2 * np.pi / Omega

def wrap(angle):
    """Move an angle into [-pi, pi)."""
    return (np.asarray(angle) + np.pi) % (2 * np.pi) - np.pi
```

### Verify first

Without friction or a push, the energy $E = \tfrac12\omega^2 + (1 - \cos\theta)$ must stay constant, since $E' = \omega\omega' + \sin\theta\,\theta' = \omega(-\sin\theta) + \omega\sin\theta = 0$. That tests the solver on the full nonlinear equation:

```{.python .live}
t = np.linspace(0, 200, 2001)
for rtol in [1e-3, 1e-6, 1e-9]:
    y = solve(pendulum, 200, [2.0, 0.0], args=(0, 0, 1), t_eval=t, rtol=rtol, atol=rtol).y
    E = 0.5 * y[1]**2 + 1 - np.cos(y[0])
    print(f"rtol = {rtol:.0e}: largest change in energy {np.max(np.abs(E - E[0])):.1e}")
```

The same computation with friction gives a theorem.

::: {.theorem #thm:dyn-pendulum-energy title="Energy of the pendulum without a push"}
Let $\theta$ solve [[eq:pendulum]] with $F = 0$ and $q \ge 0$, let $\omega = \theta'$, and let $E = \tfrac12\omega^2 + (1 - \cos\theta)$. Then
$$ \frac{dE}{dt} = -q\,\omega^2. $$
So without friction ($q = 0$), $E$ is constant. With friction ($q > 0$), $E$ never increases, and it is strictly decreasing on every time interval unless the solution is an equilibrium.
:::

<details class="proof"><summary>Proof</summary>

By the chain rule, $E' = \omega\omega' + \sin\theta\,\theta' = \omega(-\sin\theta - q\omega) + \omega\sin\theta = -q\omega^2$. For $q = 0$ this is zero. For $q > 0$ it is $\le 0$, so $E$ never increases.

Suppose $q > 0$ and $E(t_1) = E(t_2)$ for some $t_1 < t_2$. Then $0 = E(t_2) - E(t_1) = -q\int_{t_1}^{t_2}\omega^2\,dt$. Since $\omega^2$ is continuous and nonnegative, $\omega = 0$ on $[t_1, t_2]$. Then $\theta$ is constant there, so $\theta'' = 0$, and the equation gives $\sin\theta = 0$. The solution therefore sits at an equilibrium on $[t_1, t_2]$, and by uniqueness of solutions ([Appendix A.4](D-odes.html#existence)) it is that equilibrium for all $t$.

</details>

With the push, the same computation gives $E' = -q\omega^2 + F\omega\cos(\Omega t)$, which can have either sign: the push can feed energy in. A numerical check of the theorem: for $q = 0.5$, starting at $\theta = 2$ at rest, the energy lost by $t = 20$ agrees with $q\int_0^{20}\omega^2\,dt = 1.41607$ to about 12 digits.

### From regular to chaotic {#chaos}

Fix $q = 0.5$ and $\Omega = 2/3$, and change only the push. We plot the motion in the **phase plane**, $\omega$ against $\theta$, after the start has died away:

```{.python .live}
F = 1.2   #@ slider 0.9 1.5 0.05
t = np.linspace(0, 80 * period, 80 * 100 + 1)
theta, omega = solve(pendulum, t[-1], [0.2, 0.0], args=(q, F, Omega), t_eval=t).y
late = t >= 40 * period

fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
ax[0].plot(t[late] / period, wrap(theta[late]), ".", ms=1.5)
ax[0].set_xlabel("time (periods of the push)"); ax[0].set_ylabel("angle")
ax[1].plot(wrap(theta[late]), omega[late], ".", ms=1.5)
ax[1].set_xlabel("angle"); ax[1].set_ylabel("angular velocity"); ax[1].set_title(f"F = {F}")
plt.tight_layout(); plt.show()
```

At $F = 0.9$ the motion repeats with the push. At $F = 1.2$ it never repeats, although the equation contains nothing random.

### Poincaré sections

Record the state once per period of the push, like a strobe light. A motion that repeats every period gives one point, one that repeats every second period gives two, and a chaotic motion gives a complicated set.

![The strobe idea. The angular velocity is sampled once per period of the push (dots). At $F = 1.35$ the samples settle to one value. At $F = 1.2$ they never repeat.](fig:strobe)

::: {.algorithm #alg:poincare title="Poincaré section of a periodically driven system"}
Input: a system $y' = f(t, y)$ whose time dependence has period $T$, a start $y_0$, a number $K_0$ of periods to skip, and a number $K$ to record
Output: the points $y(kT)$ after the transient
$y \gets y_0$
for $k = 1, \ldots, K_0 + K$ do
  $y \gets$ the solution at time $kT$, started from $y$ at time $(k-1)T$ // tight tolerances
  if $k > K_0$ then record $y$ // wrap angles into $[-\pi, \pi)$
return the recorded points
:::

For a bifurcation diagram, repeat this for each parameter value, and plot one coordinate of the recorded points above it.

```{.python .live .setup}
def poincare(F, n=100, skip=60, y0=(0.2, 0.0)):
    """State once per period of the push, after skipping a transient."""
    t = np.arange(n + skip + 1) * period
    y = solve(pendulum, t[-1], y0, args=(q, F, Omega), t_eval=t, rtol=1e-7, atol=1e-7).y
    return wrap(y[0, skip:]), y[1, skip:]
```

```{.python .live}
fig, ax = plt.subplots(1, 3, figsize=(10, 3.4), sharex=True, sharey=True)
for a, F, n in zip(ax, [1.35, 1.44, 1.2], [60, 60, 600]):
    a.plot(*poincare(F, n), ".", ms=4 if n < 100 else 2)
    a.set_title(f"F = {F}"); a.set_xlabel("angle"); a.set_xlim(-np.pi, np.pi)
ax[0].set_ylabel("angular velocity"); plt.tight_layout(); plt.show()
```

A **bifurcation diagram** repeats this for many values of $F$. Solving them all together as one large system replaces a slow loop with array operations, as in [Chapter 1](01-foundations.html#complexity):

```{.python .live}
Fs = np.linspace(1.34, 1.50, 81)

def many(t, y):
    theta, omega = y[:Fs.size], y[Fs.size:]
    return np.concatenate([omega, -np.sin(theta) - q * omega + Fs * np.cos(Omega * t)])

t = np.arange(121) * period
y = solve(many, t[-1], np.repeat([0.2, 0.0], Fs.size), t_eval=t, rtol=1e-6, atol=1e-6).y
w = y[Fs.size:, 80:]                                     # skip 80 periods, keep 41

plt.figure(figsize=(8, 4))
plt.plot(Fs, w, "k.", ms=1.2)
plt.xlabel("strength of the push, F"); plt.ylabel("angular velocity, once per period")
plt.tight_layout(); plt.show()
```

From left to right, one branch splits into two, then four, and then the pattern breaks up. This **period doubling** is a common route to chaos.

::: {.callout .quiz title="Check yourself"}
1. With $F = 0$, what does [[thm:dyn-linear-stability]] say about the top of the pendulum with $q = 0.5$, and about the bottom of a frictionless pendulum ($q = 0$)?
2. A student computes $E = \tfrac12\omega^2 + 1 - \cos\theta$ along a solution of the driven pendulum and finds that it rises at some times. Does that contradict [[thm:dyn-pendulum-energy]]?
3. A motion repeats every second period of the push. How many points does its Poincaré section have?

<details><summary>Answers</summary>

1. At the top $\det J = -\cos\pi = -1 < 0$, so the eigenvalues are real with opposite signs: a saddle, unstable by part 2. At the bottom with $q = 0$ they are $\pm i$, with largest real part zero, so the eigenvalues do not decide; the energy theorem shows that the motion stays on closed curves.
2. No. The theorem assumes $F = 0$. With a push, $E' = -q\omega^2 + F\omega\cos(\Omega t)$, which can be positive.
3. Two: the strobe sees the state at two alternating places.

</details>
:::

## How fast do errors grow? {#lyapunov}

Start two pendulums with almost the same angle, and measure the distance between them. In a chaotic system it grows like $e^{\lambda t}$ on average. The rate

$$ \lambda = \lim_{t\to\infty}\ \lim_{\delta\to0}\ \frac1t\ln\frac{d(t)}{\delta} $$ {#eq:lyapunov}

is the **Lyapunov exponent**, where $d(t)$ is the distance between two solutions that start $\delta$ apart.

![Two solutions at $F = 1.2$ that start $10^{-8}$ apart. They agree to the eye until about $t = 110$, while their distance grows exponentially. The growth stops when the distance reaches the size of the attractor.](fig:divergence)

The distance cannot grow beyond the size of the attractor, so for long runs we keep it small by rescaling:

::: {.algorithm #alg:lyapunov title="Largest Lyapunov exponent by renormalization"}
Input: a system $y' = f(t, y)$, a point $y$ on the attractor, a small $\delta$, a time step $\Delta t$, and a number of steps $K$
Output: an estimate of the largest Lyapunov exponent
$z \gets y + \delta\,\mathbf e$ for a unit vector $\mathbf e$, $s \gets 0$
for $k = 1, \ldots, K$ do
  advance $y$ and $z$ by $\Delta t$ // same solver, tight tolerances
  $d \gets \|z - y\|$
  $s \gets s + \ln(d/\delta)$
  $z \gets y + \delta\,(z - y)/d$ // back to distance $\delta$, same direction
return $s/(K\,\Delta t)$
:::

The direction of $z - y$ turns toward the direction of fastest growth by itself, just as the power method turns toward the dominant eigenvector. The code below estimates the exponent by fitting a line to the logarithm of the distance, averaged over many starting points:

```{.python .live}
def separation(F, y0, delta=1e-8, t_end=60):
    """Distance over time between two solutions that start delta apart."""
    t = np.linspace(0, t_end, 241)
    a = solve(pendulum, t_end, y0, args=(q, F, Omega), t_eval=t, rtol=1e-11, atol=1e-12).y
    b = solve(pendulum, t_end, [y0[0] + delta, y0[1]], args=(q, F, Omega), t_eval=t, rtol=1e-11, atol=1e-12).y
    return t, np.hypot(wrap(a[0] - b[0]), a[1] - b[1])

plt.figure()
for F in [0.9, 1.2]:
    starts = np.column_stack(poincare(F, n=8))
    logs = np.array([np.log(separation(F, y0)[1] + 1e-300) for y0 in starts])
    t = np.linspace(0, 60, 241)
    mean_log = logs.mean(axis=0)
    use = (t > 5) & (t < 45)
    lam = np.polyfit(t[use], mean_log[use], 1)[0]
    plt.plot(t, mean_log / np.log(10), label=f"F = {F}: rate {lam:.2f}")
plt.xlabel("time"); plt.ylabel("average log10 of the distance"); plt.legend(); plt.tight_layout(); plt.show()
```

A positive rate means chaos. It also sets a **prediction horizon**. An error $\delta$ reaches size $\Delta$ when $\delta e^{\lambda t} = \Delta$, after a time of about

$$ t_{\text{predict}} \approx \frac1\lambda\ln\frac\Delta\delta, $$ {#eq:horizon}

 so measuring the start 1000 times more accurately buys only $\ln(1000)/\lambda$ more time.

<details class="proof"><summary>Why it works (optional)</summary>

Why does the direction turn toward the fastest growth? For a *linear* system $\mathbf y' = A\mathbf y$, the difference of two solutions is again a solution, so each step multiplies $\mathbf z - \mathbf y$ by the matrix $e^{A\Delta t}$, and the rescaling changes only its length. [[alg:lyapunov]] is then the power method of [Chapter 6](06-eigen.html#power) applied to $e^{A\Delta t}$, and it returns exactly $\frac1T\ln\|e^{AT}\mathbf e\|$ with $T = K\Delta t$. By the eigenvector expansion of [[thm:dyn-linear-stability]], for a diagonalizable $A$ and a start vector $\mathbf e$ with a component along the fastest-growing eigenvectors, this tends to the largest real part of the eigenvalues of $A$. As a check, for $A = \begin{pmatrix} 0.3 & 1\\ 0 & -1\end{pmatrix}$, $\mathbf e = (0, 1)^{\mathsf T}$, $\Delta t = 0.5$ and $K = 200$, the algorithm and $\frac1T\ln\|e^{AT}\mathbf e\|$ both give $0.2974$, approaching the largest real part $0.3$ slowly.

</details>

For a nonlinear system the algorithm applies the same idea along the solution, with the Jacobian changing from step to step. A deep theorem of Oseledets settles, under conditions, whether the limit [[eq:lyapunov]] exists and is the same for almost every start (see Eckmann and Ruelle, *Reviews of Modern Physics* 57, 617–656, 1985). This course uses the exponent as a measurement, and checks that the estimate does not change with $\delta$, $\Delta t$, the start or the length of the run.

::: {.callout .note title="What can we trust in a chaotic simulation?"}
A computed long trajectory is not the true one. Change the tolerance, and it ends somewhere else. But statistical properties, such as the shape of the Poincaré section and the average growth rate, are stable. Verify those instead: check that they do not depend on the tolerance, the starting point or the length of the run.
:::

::: {.callout .quiz title="Check yourself"}
1. The Lyapunov exponent of a system is $\lambda = 0.5$. How much longer can you predict if you measure the start 100 times more accurately?
2. In [[alg:lyapunov]], what goes wrong if you leave out the rescaling step and run for a long time?
3. For $\mathbf y' = A\mathbf y$ with eigenvalues $-1$ and $-3$, what does [[alg:lyapunov]] return for large $K$? Is the system chaotic?

<details><summary>Answers</summary>

1. About $\ln(100)/0.5 \approx 9.2$ time units more, by [[eq:horizon]].
2. The distance stops growing once it reaches the size $D$ of the attractor. After that, every step adds about $\ln(D/\delta)$ to the sum, so the estimate tends to $\ln(D/\delta)/\Delta t$, a number that depends on $\delta$ and $\Delta t$ and has nothing to do with the growth rate.
3. It returns about $-1$, the largest real part, by the linear case above (for a generic $\mathbf e$). The largest exponent is negative, so nearby solutions approach each other: not chaotic.

</details>
:::

## Model-driven: the Hodgkin–Huxley neuron {#hh}

In 1952, Alan Hodgkin and Andrew Huxley explained how a nerve cell fires. The cell membrane stores charge, like a capacitor, and ions cross it through channels that open and close with the voltage $V$.

![The membrane as an electric circuit. The capacitor is the membrane. Each ion has its own path with a conductance $g$ and a battery $E$, its reversal potential. The arrows mark the conductances that change with voltage.](fig:membrane)

Each path obeys Ohm's law, $I_{\text{ion}} = g\,(V - E)$. The battery $E$ is the voltage at which that ion's current stops, because the electrical push balances the difference in concentration. The **Nernst equation** gives it:

$$ E = \frac{RT}{z\mathcal F}\ln\frac{[\text{outside}]}{[\text{inside}]}, $$ {#eq:nernst}

where $R$ is the gas constant, $T$ the absolute temperature, $z$ the charge of the ion and $\mathcal F$ Faraday's constant (not the push $F$ of the pendulum). At 6.3 °C, $RT/\mathcal F \approx 24.1$ mV. Potassium is more concentrated inside the cell than outside. A ratio of 25 to 1 gives $E_{\text{K}} \approx 24.1 \ln(1/25) \approx -78$ mV, close to the $-77$ mV used below. Sodium is more concentrated outside, so $E_{\text{Na}}$ is positive.

The current into the capacitor is $C\,dV/dt$. Conservation of charge says that it equals the applied current minus the ionic currents:

$$ \begin{aligned} C\frac{dV}{dt} = I &- \bar g_{\text{Na}}\, m^3 h\,(V - E_{\text{Na}}) \\ &- \bar g_{\text{K}}\, n^4\,(V - E_{\text{K}}) - \bar g_{\text{L}}\,(V - E_{\text{L}}). \end{aligned} $$ {#eq:hh}

The **gates** $m$, $h$ and $n$ lie between 0 and 1, and each follows

$$ \begin{gathered} \frac{dx}{dt} = \alpha_x(V)(1 - x) - \beta_x(V)\,x = \frac{x_\infty(V) - x}{\tau_x(V)}, \\ x_\infty = \frac{\alpha_x}{\alpha_x + \beta_x}, \qquad \tau_x = \frac{1}{\alpha_x + \beta_x}. \end{gathered} $$ {#eq:gate}

Think of $x$ as the share of gates that are open. Closed gates open at rate $\alpha_x$, and open ones close at rate $\beta_x$. At a fixed voltage, the gate approaches its steady value $x_\infty$ exponentially, with time constant $\tau_x$:

$$ x(t) = x_\infty - (x_\infty - x_0)\,e^{-t/\tau_x}. $$ {#eq:gate-solution}

![Steady values and time constants of the three gates. The sodium gate $m$ is about ten times faster than $h$ and $n$. That difference in speed is what makes a spike.](fig:gates)

We measure $V$ in mV, time in ms, and current in µA/cm². This is the modern convention, where the resting voltage is about −65 mV:

```{.python .live .setup}
C, g_Na, g_K, g_L = 1.0, 120.0, 36.0, 0.3         # uF/cm^2, then mS/cm^2
E_Na, E_K, E_L = 50.0, -77.0, -54.387             # mV

def ratio(x, k):
    """x / (1 - exp(-x / k)), with its limit k at x = 0."""
    return k if abs(x) < 1e-7 else x / (1 - exp(-x / k))

def rates(V):
    """alpha and beta for the gates m, h and n."""
    return ((0.1 * ratio(V + 40, 10), 4 * exp(-(V + 65) / 18)),
            (0.07 * exp(-(V + 65) / 20), 1 / (1 + exp(-(V + 35) / 10))),
            (0.01 * ratio(V + 55, 10), 0.125 * exp(-(V + 65) / 80)))

def hh(t, y, I):
    V, m, h, n = y
    (am, bm), (ah, bh), (an, bn) = rates(V)
    current = g_Na * m**3 * h * (V - E_Na) + g_K * n**4 * (V - E_K) + g_L * (V - E_L)
    return [(I - current) / C, am * (1 - m) - bm * m, ah * (1 - h) - bh * h, an * (1 - n) - bn * n]

def gates_at(V):
    """Steady values of m, h and n at a fixed voltage."""
    return [a / (a + b) for a, b in rates(V)]
```

The function `ratio` handles a cancellation: at $V = -40$ the formula for $\alpha_m$ is $0/0$, although its limit is 1.

**Units.** With $C$ in µF/cm² and $dV/dt$ in mV/ms, the left side of [[eq:hh]] is in µA/cm², since $1\ \mu\text{F}\cdot\text{mV}/\text{ms} = 1\ \mu\text{A}$. On the right, mS/cm² times mV is also µA/cm².

**The resting voltage.** At rest each gate sits at its steady value. The rest state is the root of $dV/dt = 0$ with $m = m_\infty(V)$, $h = h_\infty(V)$ and $n = n_\infty(V)$, which one call to `brentq` finds below.

```{.python .live}
I = 10.0   #@ slider 0 20 1
rest = brentq(lambda V: hh(0, [V, *gates_at(V)], 0.0)[0], -80, -50)
print(f"resting voltage: {rest:.2f} mV")

t = np.linspace(0, 60, 3001)
V, m, h, n = solve(hh, 60, [rest, *gates_at(rest)], args=(I,), t_eval=t).y
fig, ax = plt.subplots(2, 1, figsize=(7, 5), sharex=True)
ax[0].plot(t, V); ax[0].set_ylabel("V (mV)"); ax[0].set_title(f"I = {I} µA/cm²")
for g, name in [(m, "m"), (h, "h"), (n, "n")]:
    ax[1].plot(t, g, label=name)
ax[1].set_ylabel("gates"); ax[1].set_xlabel("time (ms)"); ax[1].legend(loc="upper right")
plt.tight_layout(); plt.show()
```

The voltage rises, the fast gate $m$ opens and lets sodium in, and the voltage shoots up. Then $h$ closes and $n$ opens, which brings it down. Starting from rest, find the smallest current that gives repeated spikes. The response is nearly all or nothing. (The end of the FitzHugh–Nagumo section explains why the answer depends on the starting state.)

![A steady current $I = 10$ µA/cm² makes the neuron fire repeatedly; these are the first two spikes of the train. The fast gate $m$ opens first and sodium rushes in. The slower gates then shut sodium off ($h$) and let potassium out ($n$), which brings the voltage back down, about 10 mV below rest.](fig:spike)

## Data-driven: where does the fourth power come from? {#fourth-power}

Nothing in physics forced $n^4$. Hodgkin and Huxley held the voltage fixed, measured the potassium conductance over time, and looked for a formula that matched the recordings. If the gate starts closed, $x_0 = 0$, then [[eq:gate-solution]] gives $n(t) = n_\infty(1 - e^{-t/\tau})$. The conductance is $\bar g_{\text{K}} n^4$, so at a fixed voltage

$$ g(t) = g_\infty\left[1 - e^{-t/\tau}\right]^p, \qquad g_\infty = \bar g_{\text{K}}\,n_\infty^p, $$ {#eq:conductance-rise}

with $p = 4$. Near $t = 0$, $g \approx g_\infty(t/\tau)^p$, so a larger power gives a flatter start. That is the feature of the recordings that decides $p$. Here are *simulated* recordings with noise. Which whole number $p$ fits best?

```{.python .live}
from scipy.optimize import least_squares
rng = np.random.default_rng(1952)
t = np.linspace(0.1, 12, 60)
truth = 20 * (1 - np.exp(-t / 2.0))**4
g_obs = truth + rng.normal(0, 0.4, t.size)

plt.figure()
plt.plot(t, g_obs, "o", ms=3, color="gray", label="simulated recording")
for p in range(1, 7):
    model = lambda x: x[0] * (1 - np.exp(-t / x[1]))**p
    fit = least_squares(lambda x: model(x) - g_obs, [15, 3], bounds=([0, 0.1], [100, 50]))
    print(f"p = {p}: g = {fit.x[0]:5.2f}, tau = {fit.x[1]:.2f} ms, RMS residual = {np.sqrt(np.mean(fit.fun**2)):.3f}")
    if p in (1, 4):
        plt.plot(t, model(fit.x), label=f"p = {p}")
plt.xlabel("time (ms)"); plt.ylabel("conductance (mS/cm²)"); plt.legend(); plt.tight_layout(); plt.show()
```

$p = 1$ fails clearly, because the recording starts flat. The powers from 3 to 5 all come close. Hodgkin and Huxley met the same question with real recordings. They wrote that a fifth or sixth power might have fit better, but that the improvement was not worth the additional complication (1952, p. 509). Much later, the potassium channel was found to have four subunits, which is consistent with a fourth power but does not prove it. Data suggested the form of a model, and the model gave later experiments something to test. That is the cycle this course is about.

## A simpler neuron: FitzHugh–Nagumo {#fhn}

Four variables are hard to picture. FitzHugh and Nagumo kept the essential behavior with two variables: a fast voltage $v$ and a slow recovery $w$:

$$ v' = v(a - v)(v - 1) - w + I, \qquad w' = bv - \gamma w. $$ {#eq:fhn}

The **nullclines** are the curves where $v' = 0$ and $w' = 0$. They cross at a **fixed point**, where nothing changes:

```{.python .live .setup}
a, b, gam = 0.1, 0.01, 0.02

def fhn(t, y, I):
    v, w = y
    return [v * (a - v) * (v - 1) - w + I, b * v - gam * w]

def fixed_point(I):
    """The fixed point: w = b v / gam, and v solves a cubic equation."""
    v = brentq(lambda v: v * (a - v) * (v - 1) - b * v / gam + I, -2, 2)
    return v, b * v / gam

def growth(I):
    """Largest real part of the eigenvalues of the Jacobian at the fixed point."""
    v, _ = fixed_point(I)
    J = np.array([[-3 * v**2 + 2 * (1 + a) * v - a, -1.0], [b, -gam]])
    return np.max(np.linalg.eigvals(J).real)
```

```{.python .live}
I = 0.1   #@ slider 0 0.25 0.01
t = np.linspace(0, 1500, 6001)
v, w = solve(fhn, 1500, [0.0, 0.0], args=(I,), t_eval=t).y
vs = np.linspace(-0.4, 1.2, 300)

fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
ax[0].plot(t, v); ax[0].set_xlabel("time"); ax[0].set_ylabel("v")
ax[1].plot(v, w, lw=0.8, label="solution")
ax[1].plot(vs, vs * (a - vs) * (vs - 1) + I, "--", label="v' = 0"); ax[1].plot(vs, b * vs / gam, "--", label="w' = 0")
ax[1].plot(*fixed_point(I), "ko"); ax[1].set_ylim(-0.1, 0.5)
ax[1].set_xlabel("v"); ax[1].set_ylabel("w"); ax[1].legend(); plt.tight_layout(); plt.show()
print(f"largest real part of the eigenvalues: {growth(I):+.4f}")
```

### Predict the start of firing {#hopf}

Near a fixed point, small disturbances behave like $e^{\mu t}$, where $\mu$ is an eigenvalue of the Jacobian. If every real part is negative, the cell returns to rest. When the real part of a complex pair crosses zero, the rest state becomes unstable and, typically, an oscillation is born. This is a **Hopf bifurcation**.

::: {.theorem #thm:dyn-hopf title="Hopf bifurcation (stated without proof)"}
Let $\mathbf x' = \mathbf f(\mathbf x; I)$, where $\mathbf f$ is smooth in $\mathbf x$ and in a parameter $I$, have a family of equilibria $\mathbf x^*(I)$. Suppose that at $I = I^*$ the Jacobian has a pair of eigenvalues $\pm i\omega_0$ with $\omega_0 > 0$, and no other eigenvalue with real part zero. Suppose also that the real part of this pair changes sign as $I$ passes $I^*$, with nonzero speed: if $\alpha(I)$ is the real part of the pair, $d\alpha/dI \ne 0$ at $I^*$. Then, except in a degenerate case that a further computation rules out, small periodic orbits appear at $I^*$: for each $I$ close to $I^*$ on one side there is exactly one periodic orbit near $\mathbf x^*(I)$, and on the other side there is none. Its period is close to $2\pi/\omega_0$, and its size grows like $\sqrt{|I - I^*|}$.
:::

Two cases occur. In the **supercritical** case the small orbit is stable, and it exists on the side where the equilibrium is unstable: the oscillation grows smoothly from zero size. In the **subcritical** case the small orbit is unstable, and once the equilibrium loses stability, solutions leave its neighborhood. The theorem does not say where they go. Often it is a large oscillation far away, and only simulation can show it. Which case occurs, and whether the degenerate case does, depends on a number computed from the second and third derivatives of $\mathbf f$; see Strogatz, *Nonlinear Dynamics and Chaos*, Chapter 8, or Kuznetsov, *Elements of Applied Bifurcation Theory*, Chapter 3. The theorem is local: it describes small orbits for $I$ close to $I^*$, and it says nothing about large oscillations.

**By hand.** Write $g(v) = v(a - v)(v - 1)$. The Jacobian at the fixed point $(v^*, w^*)$ is

$$ J = \begin{pmatrix} g'(v^*) & -1\\ b & -\gamma \end{pmatrix}, \qquad \mu = \frac{\operatorname{tr}J \pm \sqrt{(\operatorname{tr}J)^2 - 4\det J}}{2}. $$ {#eq:fhn-jacobian}

Here $\det J = b - \gamma\,g'(v^*)$. The real part of a complex pair is $\tfrac12\operatorname{tr}J$, so it crosses zero where $g'(v^*) = \gamma$. With $g'(v) = -3v^2 + 2(1 + a)v - a$, this is $3v^2 - 2.2v + 0.12 = 0$, so $v^* = 0.0593$ or $0.6740$. Then $\det J = 0.01 - 0.02^2 > 0$, so the eigenvalues there are indeed a complex pair, $\pm i\sqrt{\det J} \approx \pm 0.098i$. Each fixed point satisfies $I = bv^*/\gamma - g(v^*)$, which gives

$$ I_{\text{on}} \approx 0.0319, \qquad I_{\text{off}} \approx 0.2109. $$

Small disturbances of the rest state at the Hopf point therefore oscillate with period $2\pi/0.098 \approx 64$ time units. The full spikes that appear just past $I_{\text{on}}$ are slower: simulation at $I = 0.035$ gives a period of about 120, because the solution spends most of its time creeping along the slow branches of the cubic.

<details class="proof"><summary>What has been checked here? (optional)</summary>

The pair at each crossing is $\pm 0.098i$. Since $b/\gamma - g'(v) = 3v^2 - 2.2v + 0.6 > 0$ for every $v$ (its discriminant is negative), the right side of $I = bv/\gamma - g(v)$ is increasing in $v$, and the equation for the fixed point has exactly one root, so the family of equilibria is well defined. The real part changes sign with speed about $1.92$ per unit of $I$ at $I_{\text{on}}$, and about $-1.92$ at $I_{\text{off}}$. The degenerate case was not ruled out, so the theorem's small orbits are expected but not proved here, and the large oscillation seen below is outside its reach in any case.

</details>

![Left: nullclines at $I = 0.1$. The fixed point sits on the middle branch of the cubic, where it is unstable, and the solution circles it. Right: the real parts of the eigenvalues at the fixed point. The rest state is unstable where the real part is positive; for this model, simulation confirms that the neuron fires there, but the two need not coincide in general.](fig:fhn)

::: {.algorithm #alg:hopf title="Locating a Hopf bifurcation"}
Input: a system $y' = f(y; I)$ with a parameter $I$, and an interval $[I_0, I_1]$ where the stability changes
Output: the value of $I$ where a fixed point loses stability
define $y^*(I)$ as the root of $f(y; I) = 0$ near the rest state // Newton or brentq
define $\sigma(I)$ as the largest real part of the eigenvalues of $J\big(y^*(I); I\big)$
check that $\sigma(I_0)$ and $\sigma(I_1)$ have opposite signs
$I^* \gets$ the root of $\sigma$ in $[I_0, I_1]$ // bisection or brentq
check that the crossing eigenvalues have nonzero imaginary part // otherwise it is not a Hopf point
return $I^*$
:::

Root-finding locates the Hopf points without any simulation:

```{.python .live}
I_on, I_off = brentq(growth, 0.0, 0.1), brentq(growth, 0.1, 0.3)
print(f"eigenvalues predict an unstable rest state for {I_on:.4f} < I < {I_off:.4f}")

currents = np.linspace(0, 0.25, 26)
size = []
for I in currents:
    v0, w0 = fixed_point(I)
    late = solve(fhn, 4000, [v0 + 0.001, w0], args=(I,), t_eval=np.linspace(3000, 4000, 1001), rtol=1e-7).y[0]
    size.append(np.ptp(late))
plt.figure()
plt.plot(currents, size, "o-"); plt.axvline(I_on, ls="--", color="gray"); plt.axvline(I_off, ls="--", color="gray")
plt.xlabel("current I"); plt.ylabel("size of the oscillation in v"); plt.tight_layout(); plt.show()
```

Two independent methods, eigenvalues and simulation, agree about where firing starts and stops. The oscillation appears at almost full size rather than growing slowly from zero, which the eigenvalues alone did not tell us.

The two methods need not agree in every model. In the Hodgkin–Huxley model above, repeated firing starts near $I \approx 6.3$ µA/cm². At that current, the least stable pair of eigenvalues of the rest state is still $-0.07 \pm 0.54i$ (the other two are real and negative). The real part of this pair crosses zero only near $I \approx 9.8$. In between, rest and repeated firing are both stable, and which one the cell settles into depends on where it starts. Eigenvalues find where rest *stops being stable*; only simulation finds where firing *becomes possible*.

::: {.callout .quiz title="Check yourself"}
1. At a fixed point, the Jacobian has trace $0.3$ and determinant $0.5$. Is the rest state stable? Will small disturbances oscillate?
2. [[thm:dyn-hopf]] predicts orbits whose size grows like $\sqrt{|I - I^*|}$. Why does the plot above, where the oscillation appears at almost full size, not contradict it?
3. Why does [[alg:hopf]] check that the crossing eigenvalues have nonzero imaginary part?

<details><summary>Answers</summary>

1. Unstable, since the trace is positive. $(\operatorname{tr}J)^2 - 4\det J = 0.09 - 2 < 0$, so the eigenvalues are complex: disturbances grow while they oscillate.
2. The theorem is local. It describes orbits near the fixed point for $I$ close enough to $I^*$, without saying how close, and it does not rule out a large orbit as well. The plot samples $I$ in steps of $0.01$, so it can miss a narrow range of $I$ where the orbit is still small.
3. If a real eigenvalue crosses zero instead, the fixed point changes stability without a pair $\pm i\omega_0$, and [[thm:dyn-hopf]] does not apply; no oscillation is predicted.

</details>
:::

::: {.callout .next title="Where this leads"}
This chapter used the local theory of dynamical systems in its simplest form: linearization at a fixed point, and the Hopf bifurcation stated in words. A course in dynamical systems proves what was stated here. The Hartman–Grobman theorem says that near a fixed point with no eigenvalue on the imaginary axis, the nonlinear system looks like its linearization (Perko, *Differential Equations and Dynamical Systems*, Chapter 2). The center manifold theorem and normal forms handle the undecided cases and compute the number that separates supercritical from subcritical. Global bifurcations are those where orbits appear or vanish far from any equilibrium. Chaos has its own theory of strange attractors and Lyapunov exponents. S. H. Strogatz, *Nonlinear Dynamics and Chaos*, is the standard first text, and Guckenheimer and Holmes is the classical second one.
:::

## Summary

| Tool | What it answers |
|:---|:---|
| Phase portrait | what motions are possible? |
| Poincaré section | does the motion repeat? |
| Bifurcation diagram | how does the behavior change with a parameter? |
| Lyapunov exponent | how far ahead can we predict? |
| Eigenvalues at a fixed point | is a steady state stable? |

**References and further reading** (optional; full details in [Appendix C.5](L-references.html)): [Brown](L-references.html#brown), Ch. 19; [Small](L-references.html#small), Ch. 6. The original paper is [Hodgkin and Huxley (1952)](L-references.html#hodgkin-huxley), *Journal of Physiology* 117(4), 500–544.

## Practice problems {#practice}

These problems are similar in scope to the exam questions of earlier chapters (no exam covers Chapter 9): about 10–15 minutes each, by hand with a calculator, without a computer. A solution is hidden under each one. The printed code and its output are for reading, not running; in the code, `np` and `solve_ivp` are imported as in the chapter.

**Problem 1 (Physics: a spring with two rest positions).** A thin steel strip that has buckled can rest bent to the left or to the right. A simple model of its tip is $x'' + c\,x' - x + x^3 = 0$, with $v = x'$ and friction $c \ge 0$.

(a) Show that $E = \tfrac12v^2 - \tfrac12x^2 + \tfrac14x^4$ satisfies $dE/dt = -c\,v^2$.

(b) Find the three equilibria.

(c) Take $c = 0.4$. Find the eigenvalues of the Jacobian at each equilibrium. You may use $\sqrt{4.16} \approx 2.04$.

(d) Using (c), classify each equilibrium.

(e) A student checks a frictionless run ($c = 0$) with the code below. It prints `change in energy: 2.1e-01`, but $E$ should be constant. Find the bug and write the corrected line.

```python
def duffing(t, y, c):
    x, v = y
    return [v, -c * v + x - x**3]

sol = solve_ivp(duffing, (0, 50), [0.5, 0.0], args=(0.0,), rtol=1e-9, atol=1e-9)
x, v = sol.y
E = 0.5 * v**2 - 0.5 * x**2 + 0.25 * x**3
print(f"change in energy: {np.ptp(E):.1e}")
```

<details><summary>Solution</summary>

(a) By the chain rule, $E' = v\,v' - x\,x' + x^3x' = v(-cv + x - x^3) - xv + x^3v = -cv^2$.

(b) Equilibria have $v = 0$ and $x - x^3 = 0$: $x = 0$ and $x = \pm1$.

(c) The Jacobian is $J = \begin{pmatrix} 0 & 1\\ 1 - 3x^2 & -c\end{pmatrix}$.

- At $x = 0$: $\operatorname{tr}J = -0.4$ and $\det J = -1 < 0$. The eigenvalues solve $\mu^2 + 0.4\mu - 1 = 0$: $\mu = \tfrac12(-0.4 \pm 2.04) \approx 0.82$ and $-1.22$.
- At $x = \pm1$: $J = \begin{pmatrix} 0 & 1\\ -2 & -0.4\end{pmatrix}$, so $\operatorname{tr}J = -0.4$ and $\det J = 2$. Since $0.16 - 8 < 0$, the eigenvalues are complex: $\mu = -0.2 \pm 1.4i$.

(d) At $x = 0$, $\det J < 0$, so it is a **saddle**. At $x = \pm1$, the eigenvalues are complex with negative real part, so each is a **stable spiral**. By part 2 of [[thm:dyn-linear-stability]], the points $x = \pm1$ are asymptotically stable, and the saddle at $0$ is unstable.

(e) The energy uses $x^3$ instead of $x^4$. The corrected line is `E = 0.5 * v**2 - 0.5 * x**2 + 0.25 * x**4`. With it, the code prints `change in energy: 7.9e-09`, the size of the solver's tolerance.

</details>

**Problem 2 (Chemistry: the Brusselator).** The Brusselator is a model of an oscillating chemical reaction. With one constant set to 1, the concentrations obey
$$ x' = 1 - (B + 1)\,x + x^2y, \qquad y' = Bx - x^2y, $$
where $B > 0$ is the supply of one reactant.

(a) Show that the only equilibrium is $(x^*, y^*) = (1, B)$.

(b) Find the Jacobian at the equilibrium, and its trace and determinant.

(c) For which $B$ is the equilibrium stable?

(d) Show that at $B = 2$ a pair of eigenvalues $\pm i\omega_0$ crosses the imaginary axis with nonzero speed, as [[thm:dyn-hopf]] requires.

(e) Predict the period of small oscillations at $B = 2$.

(f) The code below starts near the equilibrium and prints the range of $x$ late in the run.

```python
def brusselator(t, u, A, B):
    x, y = u
    return [A - (B + 1) * x + x**2 * y, B * x - x**2 * y]

for B in [1.8, 1.9, 2.1, 2.2, 2.4]:
    sol = solve_ivp(brusselator, (0, 600), [1.1, B], args=(1.0, B),
                    t_eval=np.linspace(500, 600, 2001), rtol=1e-9, atol=1e-9)
    print(f"B = {B}: late range of x = {np.ptp(sol.y[0]):.4f}")
```
```
B = 1.8: late range of x = 0.0000
B = 1.9: late range of x = 0.0000
B = 2.1: late range of x = 0.7637
B = 2.2: late range of x = 1.1284
B = 2.4: late range of x = 1.7355
```

Is the output consistent with your answer to (c)?

(g) Using the same output, does the oscillation grow from zero size (supercritical) or appear at full size (subcritical)?

<details><summary>Solution</summary>

(a) Adding the two equations at an equilibrium gives $1 - x = 0$, so $x^* = 1$. Then $y' = 0$ gives $B - y = 0$, so $y^* = B$.

(b) The partial derivatives are $\partial x'/\partial x = -(B + 1) + 2xy$, $\partial x'/\partial y = x^2$, $\partial y'/\partial x = B - 2xy$ and $\partial y'/\partial y = -x^2$. At $(1, B)$:
$$ J = \begin{pmatrix} B - 1 & 1\\ -B & -1\end{pmatrix}, \qquad \operatorname{tr}J = B - 2, \qquad \det J = -(B - 1) + B = 1. $$

(c) Since $\det J > 0$, the equilibrium is stable for $B < 2$ and unstable for $B > 2$.

(d) At $B = 2$ the eigenvalues solve $\mu^2 + 1 = 0$, so they are $\pm i$, with $\omega_0 = 1$, and there is no other eigenvalue. For $B$ near 2, $(\operatorname{tr}J)^2 < 4\det J$, so the pair is complex with real part $\alpha(B) = (B - 2)/2$, and $\alpha'(2) = \tfrac12 \ne 0$.

(e) The predicted period of small oscillations is $2\pi/\omega_0 = 2\pi \approx 6.3$.

(f) For $B < 2$ the solution settles at the equilibrium (range 0). For $B > 2$ it oscillates, so the change happens at $B = 2$, as predicted.

(g) The size grows from zero: from $B = 2.1$ to $2.2$, the distance to $B = 2$ doubles and the range grows by a factor of $1.1284/0.7637 \approx 1.48$, close to $\sqrt2 \approx 1.41$, as the $\sqrt{|B - 2|}$ law predicts. The orbits exist on the side where the equilibrium is unstable, and the solution approaches them, so they are stable. That is the supercritical case. The output suggests this but does not prove it; the computation from the third derivatives mentioned after [[thm:dyn-hopf]] would.

</details>

**Problem 3 (Ecology: predators and prey).** In a lake, prey $x$ and predators $y$ (both in thousands) follow the Lotka–Volterra model
$$ x' = ax - bxy, \qquad y' = cxy - dy, $$
with made-up rates $a = 0.8$ and $d = 0.5$ per year, and $b = 0.04$ and $c = 0.01$ per thousand animals per year.

(a) Show that $V(x, y) = cx - d\ln x + by - a\ln y$ is constant along every solution with $x, y > 0$.

(b) Find the equilibrium with $x, y > 0$.

(c) Find the eigenvalues of the Jacobian at that equilibrium.

(d) Can [[thm:dyn-linear-stability]] decide what happens near the equilibrium?

(e) Use (a) to decide what happens near the equilibrium. *Hint:* check with its Hessian that $V$ has a strict minimum at the equilibrium ([Appendix A.2](B-multivariable.html#critical)). Near a strict minimum the level curves of $V$ are small closed loops, and solutions stay on them.

(f) Estimate the period of small oscillations, using $\sqrt{0.4} \approx 0.632$.

(g) The code below integrates the model with Euler's method and prints $V$.

```python
a, b, c, d = 0.8, 0.04, 0.01, 0.5          # per year (hypothetical)

def V(x, y):
    return c * x - d * np.log(x) + b * y - a * np.log(y)

x, y, h = 70.0, 20.0, 0.05                  # Euler's method, step 0.05 years
print(f"t =   0.0 years: V = {V(x, y):.4f}")
for step in range(1, 2001):
    x, y = x + h * (a * x - b * x * y), y + h * (c * x * y - d * y)
    if step % 500 == 0:
        print(f"t = {step * h:5.1f} years: V = {V(x, y):.4f}")
```
```
t =   0.0 years: V = -3.0208
t =  25.0 years: V = -2.9999
t =  50.0 years: V = -2.9675
t =  75.0 years: V = -2.9099
t = 100.0 years: V = -2.8268
```

What does the output show about the computed solution?

(h) Does the population really drift away from the equilibrium?

<details><summary>Solution</summary>

(a) By the chain rule,
$$
\begin{aligned}
V' &= (c - d/x)\,x' + (b - a/y)\,y'\\
&= (c - d/x)\,x(a - by) + (b - a/y)\,y(cx - d)\\
&= (cx - d)(a - by) + (by - a)(cx - d) = 0.
\end{aligned}
$$

(b) $x' = 0$ with $x > 0$ needs $y = a/b = 20$, and $y' = 0$ with $y > 0$ needs $x = d/c = 50$.

(c) The Jacobian at $(50, 20)$ is
$$ J = \begin{pmatrix} a - by & -bx\\ cy & cx - d\end{pmatrix} = \begin{pmatrix} 0 & -2\\ 0.2 & 0\end{pmatrix}, $$
with trace 0 and determinant $0.4$, so the eigenvalues are $\pm i\sqrt{0.4} \approx \pm0.632i$.

(d) No. The real part of the eigenvalues in (c) is zero, so the eigenvalues do not decide (part 2 of [[thm:dyn-linear-stability]]).

(e) $V$ has a strict minimum at $(50, 20)$: its gradient is zero there, and its Hessian is $\operatorname{diag}(d/x^2, a/y^2)$, which is positive definite. Its level curves near the minimum are closed curves, and solutions stay on them, so the populations oscillate forever.

(f) Small oscillations have period about $2\pi/0.632 \approx 9.9$ years.

(g) $V$ increases steadily, so the computed solution moves outward to larger and larger level curves: the oscillations grow.

(h) No. This is an error of Euler's method, not a property of the model, since by (a) $V$ is constant along true solutions. For the linearization, Euler multiplies each mode by $1 + h\mu$, and $|1 \pm 0.632ih| > 1$, so a center becomes an outward spiral ([Chapter 8](08-odes.html#stiff)).

</details>

**Problem 4 (Neuroscience: a potassium gate under voltage clamp).** A Hodgkin–Huxley neuron rests at $-65$ mV, where its potassium gate is at $n = 0.318$. At $t = 0$ the voltage is clamped at $-25$ mV. There, the rates of [[eq:gate]] are $\alpha_n \approx 0.316$ and $\beta_n \approx 0.076$ per ms.

(a) Find $n_\infty$ and $\tau_n$ at $-25$ mV.

(b) How long does $n$ take to get halfway from $0.318$ to $n_\infty$? Use $\ln 2 \approx 0.693$.

(c) At the moment found in (b), what is the potassium conductance $\bar g_{\text{K}}n^4$ (with $\bar g_{\text{K}} = 36$ mS/cm²), compared with its final value? Use $0.562^4 \approx 0.0998$ and $0.806^4 \approx 0.422$.

(d) In a student's simulation, the rate of change of $n$ is computed by the line below instead of the formula in `hh`.
```python
dn = an * n - bn * (1 - n)
```
After a few milliseconds of the clamp, $n$ exceeds 1. Explain why, using the equation the line actually solves.

<details><summary>Solution</summary>

(a) $\alpha_n + \beta_n = 0.392$ per ms, so $n_\infty = 0.316/0.392 \approx 0.806$ and $\tau_n = 1/0.392 \approx 2.55$ ms.

(b) By [[eq:gate-solution]], $n_\infty - n(t) = (n_\infty - n_0)e^{-t/\tau_n}$, which halves when $t = \tau_n\ln 2 \approx 2.55 \times 0.693 \approx 1.77$ ms.

(c) At that moment $n = (0.318 + 0.806)/2 = 0.562$, and the conductance is $36 \times 0.0998 \approx 3.6$ mS/cm², against $36 \times 0.422 \approx 15.2$ mS/cm² at the end. The gate is halfway, but the conductance is only about 24% of its final value: the fourth power delays the rise, as in [[eq:conductance-rise]].

(d) The line solves $n' = (\alpha_n + \beta_n)\,n - \beta_n$. Its equilibrium is $n = \beta_n/(\alpha_n + \beta_n) \approx 0.194$, and the derivative of the right side with respect to $n$ is $\alpha_n + \beta_n > 0$, so the equilibrium is unstable. Starting from $0.318 > 0.194$, $n - 0.194$ grows like $e^{0.392t}$ and reaches $n = 1$ after about $\ln(0.806/0.124)/0.392 \approx 4.8$ ms. The correct line is `dn = an * (1 - n) - bn * n`, whose equilibrium $n_\infty$ is stable, with rate $-(\alpha_n + \beta_n)$.

</details>

**Problem 5 (Geophysics: the limits of weather prediction).** Lorenz's system $x' = 10(y - x)$, $y' = x(28 - z) - y$, $z' = xy - \tfrac83z$ came from a model of convection in a layer of air heated from below. Its Lyapunov exponent is about $0.9$.

(a) A forecast starts with an error of $10^{-6}$ and is useful while the error is below $1$. Estimate how long it is useful. Use $\ln 10 \approx 2.30$.

(b) How much longer is the forecast useful if the error at the start is $1000$ times smaller?

(c) The function below implements [[alg:lyapunov]], where `rk4(y, dt)` takes one RK4 step of the Lorenz system. The loop after it prints the output shown.

```python
def estimate(K, renormalize=True, dt=0.01, delta=1e-8):
    y = np.array([1.0, 1.0, 1.0])
    for _ in range(2000):                     # reach the attractor first
        y = rk4(y, dt)
    z = y + delta * np.array([1.0, 0.0, 0.0])
    s = 0.0
    for _ in range(K):
        y, z = rk4(y, dt), rk4(z, dt)
        d = np.linalg.norm(z - y)
        s += np.log(d / delta)
        if renormalize:
            z = y + delta * (z - y) / d
        else:
            delta = d
    return s / (K * dt)

for K in [1000, 10000, 100000]:
    print(f"K = {K:6d}:  with rescaling {estimate(K):.3f},  without {estimate(K, False):.3f}")
```
```
K =   1000:  with rescaling 0.947,  without 0.947
K =  10000:  with rescaling 0.892,  without 0.210
K = 100000:  with rescaling 0.905,  without 0.021
```

Show that when `renormalize` is `False`, the function returns $\frac{1}{K\Delta t}\ln(d_K/\delta)$, where $d_K$ is the final distance and $\delta = 10^{-8}$ is the first one. (This differs from simply deleting the rescaling line, as in the Check-yourself question: here $\delta$ is updated too.)

(d) Which column of the printed output estimates the Lyapunov exponent?

(e) Why does the other column shrink?

(f) What does the other column tell you about the size of the attractor? Use $e^{21} \approx 1.3 \times 10^9$.

<details><summary>Solution</summary>

(a) By [[eq:horizon]], $t \approx \ln(1/10^{-6})/0.9 = 6\ln 10/0.9 \approx 13.8/0.9 \approx 15$ time units.

(b) A start 1000 times more accurate adds $\ln 1000/0.9 = 3\ln10/0.9 \approx 7.7$ time units: half as much again, not 1000 times as much.

(c) Without rescaling, `delta` is set to the current distance after each step, so the $k$-th term is $\ln(d_k/d_{k-1})$ with $d_0 = \delta = 10^{-8}$. The sum telescopes: $s = \ln d_K - \ln d_0$. The function returns $s/(K\Delta t) = \ln(d_K/d_0)/T$ with $T = K\Delta t$, the definition [[eq:lyapunov]] at a finite $t$ and a fixed $\delta$.

(d) The rescaled column settles near $0.9$: it estimates the exponent.

(e) The other column agrees with it at $K = 1000$ ($T = 10$), when the distance has grown only to about $10^{-8}e^{9.5} \approx 10^{-4}$. Later the distance cannot exceed the size of the attractor, so $\ln(d_K/d_0)$ stops growing while $T$ does.

(f) Indeed $0.210 \times 100 = 21.0$ and $0.021 \times 1000 = 21$, so $\ln(d_K/10^{-8}) \approx 21$ and $d_K \approx 10^{-8}e^{21} \approx 13$, the size of the attractor. This is why the limit $\delta \to 0$ comes before $t \to \infty$ in [[eq:lyapunov]], and why [[alg:lyapunov]] rescales.

</details>

**Problem 6 (Engineering: the van der Pol oscillator).** Van der Pol studied electrical circuits with vacuum tubes that oscillate on their own. His equation is
$$ x'' - \mu(1 - x^2)\,x' + x = 0, $$
with $v = x'$ and a parameter $\mu$.

(a) Classify the equilibrium at the origin for $\mu = -0.5$, $0.5$ and $3$.

(b) Show that a pair of eigenvalues crosses the imaginary axis at $\mu = 0$ with nonzero speed.

(c) Let $E = \tfrac12(x^2 + v^2)$. Show that $E' = \mu(1 - x^2)v^2$.

(d) For $\mu > 0$, where does the circuit gain energy, and where does it lose it?

(e) The code below prints the largest $|x|$ on the oscillation for several $\mu > 0$.

```python
def vdp(t, y, mu):
    x, v = y
    return [v, mu * (1 - x**2) * v - x]

for mu in [0.01, 0.1, 0.5, 1.0]:
    t_end = 30 / mu + 100                     # long enough to settle on the cycle
    sol = solve_ivp(vdp, (0, t_end), [0.1, 0.0], args=(mu,), rtol=1e-9, atol=1e-9,
                    t_eval=np.linspace(t_end - 50, t_end, 5001))
    print(f"mu = {mu:4}: largest |x| on the cycle = {np.max(np.abs(sol.y[0])):.3f}")
```
```
mu = 0.01: largest |x| on the cycle = 2.000
mu =  0.1: largest |x| on the cycle = 2.000
mu =  0.5: largest |x| on the cycle = 2.002
mu =  1.0: largest |x| on the cycle = 2.009
```

A supercritical Hopf bifurcation would give a size that starts at zero and grows like $\sqrt{\mu}$, but the output does not. The reason is that at $\mu = 0$ the equation is $x'' + x = 0$, whose solutions are all periodic, with every possible size. So the theorem's single small orbit does not exist: this is the degenerate case of [[thm:dyn-hopf]]. Explain the value 2 by an energy balance. Suppose that for small $\mu$ the orbit is close to $x = A\cos t$, $v = -A\sin t$. Require that the energy gained and lost over one period, $\int_0^{2\pi}E'\,dt$, add to zero. You may use $\int_0^{2\pi}\sin^2 t\,dt = \pi$ and $\int_0^{2\pi}\cos^2 t\,\sin^2 t\,dt = \pi/4$.

<details><summary>Solution</summary>

(a) $J = \begin{pmatrix} 0 & 1\\ -1 & \mu\end{pmatrix}$, so $\operatorname{tr}J = \mu$ and $\det J = 1$.

- $\mu = -0.5$: $\mu^2 - 4 < 0$ and the trace is negative, so it is a stable spiral.
- $\mu = 0.5$: an unstable spiral.
- $\mu = 3$: $9 - 4 > 0$ and the trace is positive, so it is an unstable node, with eigenvalues $(3 \pm \sqrt5)/2 \approx 2.62$ and $0.38$.

(b) For $|\mu| < 2$ the eigenvalues of $J$ are $\tfrac12\mu \pm i\sqrt{1 - \mu^2/4}$, so the real part is $\alpha(\mu) = \mu/2$, which crosses zero at $\mu = 0$ with speed $\alpha'(0) = \tfrac12 \ne 0$. At $\mu = 0$ they are $\pm i$.

(c) $E' = xx' + vv' = xv + v\big(\mu(1 - x^2)v - x\big) = \mu(1 - x^2)v^2$.

(d) For $\mu > 0$, the circuit gains energy while $|x| < 1$ and loses it while $|x| > 1$. Small oscillations grow and large ones shrink, which is why an oscillation of a definite size appears.

(e) As the question says, $\mu = 0$ is the degenerate case (every nonlinear term carries the factor $\mu$). Which size survives for small $\mu > 0$ is decided by the energy balance. On $x = A\cos t$, $v = -A\sin t$,
$$ \int_0^{2\pi} E'\,dt = \mu\int_0^{2\pi}(1 - A^2\cos^2 t)\,A^2\sin^2 t\,dt = \mu A^2\Big(\pi - \frac{\pi A^2}{4}\Big), $$
which is zero for $A > 0$ only when $A = 2$. This matches the output for small $\mu$.

</details>

## Assignment 8 {#assignment}

The assignment for this chapter is on its own page: **[Assignment 8](assignment-8.html)**.

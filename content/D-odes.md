---
title: "Differential Equations"
---

::: {.callout .objectives title="After this appendix you can"}
- Write any ODE as a first-order system, and solve separable, linear first-order and linear constant-coefficient equations by hand.
- State the existence and uniqueness theorem with its Lipschitz hypothesis, and recognize when a solution blows up or is not unique.
- Bound how fast nearby solutions separate, using Grönwall's inequality.
- Classify an equilibrium from the eigenvalues of its Jacobian, and say when the linearization is not enough.
- Decide whether a linear boundary value problem has no solution, one, or many.
:::

[Chapters 8](08-odes.html) and [9](09-dynamics.html) solve differential equations numerically. A numerical method can only be trusted when the problem has a solution, the solution is unique, and it depends continuously on the data. This appendix states when that is so, and how to read the qualitative behavior from the equation before computing anything. A free textbook for more is William Trench's *Elementary Differential Equations*.

```{.python .live .setup}
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
```

## Vocabulary {#vocabulary}

An **ordinary differential equation** (ODE) relates an unknown function of one variable to its derivatives. Its **order** is the highest derivative. An **initial value problem** (IVP) adds the state at one time,

$$ \mathbf y'(t) = \mathbf f(t, \mathbf y), \qquad \mathbf y(t_0) = \mathbf y_0, $$ {#eq:ivp-general}

and is **autonomous** if $\mathbf f$ does not depend on $t$. A **boundary value problem** (BVP) gives conditions at two or more points instead.

**Every ODE is a first-order system.** Introduce the lower derivatives as new unknowns. The damped, driven pendulum $\theta'' + q\theta' + \sin\theta = F\cos\Omega t$ becomes $\theta' = \omega$, $\omega' = -\sin\theta - q\omega + F\cos\Omega t$ ([Chapter 9](09-dynamics.html)). An equation of order $k$ in $n$ unknowns becomes a first-order system of size $kn$, and it needs $kn$ initial values. Numerical solvers such as `solve_ivp` accept only first-order systems.

## Equations you can solve by hand {#exact}

Exact solutions are the test cases for numerical methods ([Chapter 8](08-odes.html)).

**Separable equations**, $y' = g(t)\,h(y)$. Divide and integrate: $\int dy/h(y) = \int g(t)\,dt$. The logistic equation is separable, and partial fractions give its solution [[eq:logistic]]. Any root of $h$ is also a constant solution, which dividing by $h$ loses.

**Linear first-order equations**, $y' + p(t)\,y = q(t)$. Multiply by the **integrating factor** $\mu(t) = e^{\int p\,dt}$, so that the left side becomes $(\mu y)'$, and integrate:

$$ y(t) = \frac{1}{\mu(t)}\left(\int \mu(t)\,q(t)\,dt + C\right). $$ {#eq:integrating-factor}

Newton's law of cooling [[eq:cooling]] is linear, with $p = k$ and $q = kT_r$.

**Linear systems with constant coefficients**, $\mathbf x' = A\mathbf x$. Try $\mathbf x = e^{\lambda t}\mathbf v$: it is a solution exactly when $A\mathbf v = \lambda\mathbf v$. If $A$ has $n$ independent eigenvectors ([Appendix A.3](C-linear-algebra.html#eigen)), every solution is a combination

$$ \mathbf x(t) = c_1 e^{\lambda_1 t}\mathbf v_1 + \cdots + c_n e^{\lambda_n t}\mathbf v_n, $$ {#eq:linear-system}

with the $c_i$ fixed by $\mathbf x(0)$. A complex pair $\lambda = \alpha \pm i\beta$, with eigenvector $\mathbf v$, gives the real solutions $\operatorname{Re}(e^{\lambda t}\mathbf v)$ and $\operatorname{Im}(e^{\lambda t}\mathbf v)$, whose components combine $e^{\alpha t}\cos\beta t$ and $e^{\alpha t}\sin\beta t$: oscillations that grow if $\alpha > 0$ and decay if $\alpha < 0$. A defective $A$ adds solutions such as $te^{\lambda t}$.

**Second-order linear equations**, $my'' + cy' + ky = 0$, are the special case of a $2 \times 2$ system. The roots of $m\lambda^2 + c\lambda + k = 0$ decide the behavior: two real roots (overdamped), one double root (critically damped, $y = (c_1 + c_2 t)e^{\lambda t}$), or a complex pair (underdamped, a decaying oscillation).

```{.python .live}
# Check an exact solution against solve_ivp: the underdamped oscillator y'' + 0.4 y' + 4 y = 0
c, k = 0.4, 4.0
alpha, beta = -c / 2, np.sqrt(k - c**2 / 4)           # roots alpha ± i beta of l^2 + c l + k = 0
exact = lambda t: np.exp(alpha * t) * (np.cos(beta * t) - alpha / beta * np.sin(beta * t))   # y(0)=1, y'(0)=0

sol = solve_ivp(lambda t, u: [u[1], -c * u[1] - k * u[0]], (0, 15), [1.0, 0.0],
                rtol=1e-10, atol=1e-12, dense_output=True)
t = np.linspace(0, 15, 400)
print("largest difference from the exact solution:", np.abs(sol.sol(t)[0] - exact(t)).max())
plt.plot(t, exact(t), label="exact"); plt.plot(t, np.exp(alpha * t), "--", label=r"envelope $e^{\alpha t}$")
plt.xlabel("t"); plt.ylabel("y"); plt.legend(); plt.show()
```

## Existence and uniqueness {#existence}

A function $\mathbf f(t, \mathbf y)$ is **Lipschitz in $\mathbf y$** on a region if there is a constant $L$ with $\|\mathbf f(t, \mathbf y) - \mathbf f(t, \mathbf z)\| \le L\,\|\mathbf y - \mathbf z\|$ for all $(t, \mathbf y)$ and $(t, \mathbf z)$ in it. By the mean value theorem, this holds with $L = \max|\partial f/\partial y|$ when that partial derivative is continuous on a convex region (for a system, use the largest norm of the Jacobian $\partial\mathbf f/\partial\mathbf y$).

::: {.callout .note title="Picard–Lindelöf theorem"}
Suppose $\mathbf f$ is continuous in $t$ and $\mathbf y$, and Lipschitz in $\mathbf y$, on a region around $(t_0, \mathbf y_0)$. Then the IVP [[eq:ivp-general]] has exactly one solution on some interval $t_0 - a < t < t_0 + a$ with $a > 0$.
:::

**Proof sketch.** Write the IVP as the integral equation $\mathbf y(t) = \mathbf y_0 + \int_{t_0}^t \mathbf f(s, \mathbf y(s))\,ds$ ([Appendix A.1](A-calculus.html#integrals)), and iterate the right side starting from the constant $\mathbf y_0$. For a short enough interval, the Lipschitz condition makes each iteration a contraction, as in the contraction mapping theorem ([Appendix A.1](A-calculus.html#contraction)), so the iterates converge to a unique fixed point.

The theorem promises a solution only for a short time, and its hypothesis matters. Two examples show what can go wrong:

- **Blow-up.** $y' = y^2$, $y(0) = 1$ has the solution $y = 1/(1 - t)$, which is infinite at $t = 1$. The right side is Lipschitz on every bounded region, so the solution is unique, but it leaves every bounded region in finite time. A numerical solver approaching $t = 1$ takes smaller and smaller steps, then fails or returns huge numbers.
- **Non-uniqueness.** $y' = 3y^{2/3}$, $y(0) = 0$ has the two solutions $y = 0$ and $y = t^3$, and infinitely many more that stay at $0$ for a while and then leave. The function $3y^{2/3}$ is continuous but not Lipschitz at $y = 0$, because its derivative $2y^{-1/3}$ is unbounded there. A numerical method cannot know which solution you meant.

If $\mathbf f$ is Lipschitz on all of $\mathbb R^n$ with one constant $L$, as for linear systems, the solution exists for all time.

## Continuous dependence: Grönwall's inequality {#gronwall}

::: {.callout .note title="Grönwall's inequality"}
If $u$ is continuous and nonnegative on $[t_0, T]$ and $u(t) \le C + L\int_{t_0}^t u(s)\,ds$ there, with constants $C \ge 0$ and $L \ge 0$, then $u(t) \le C\,e^{L(t - t_0)}$.
:::

**Consequence.** Let $\mathbf y$ and $\mathbf z$ solve the same ODE with Lipschitz constant $L$, starting from $\mathbf y_0$ and $\mathbf z_0$. Subtracting their integral equations and taking norms gives $\|\mathbf y(t) - \mathbf z(t)\| \le \|\mathbf y_0 - \mathbf z_0\| + L\int_{t_0}^t \|\mathbf y - \mathbf z\|\,ds$, so

$$ \|\mathbf y(t) - \mathbf z(t)\| \le \|\mathbf y_0 - \mathbf z_0\|\,e^{L(t - t_0)}. $$ {#eq:gronwall}

Solutions depend continuously on the initial value, but the bound can grow exponentially. This one inequality appears three times in the course:

| Where | What it says |
|:---|:---|
| Euler's global error [[eq:euler-global]] | A discrete version: each step's local error is amplified by at most $(1 + hL) \le e^{hL}$ per step afterwards. |
| Chaos and the prediction horizon [[eq:horizon]] | For a chaotic system, separation really does grow like $e^{\lambda t}$, with the Lyapunov exponent $\lambda \le L$. |
| Fitting ODE models ([Chapter 8](08-odes.html)) | Small changes in parameters change the solution by a bounded amount over a bounded time, so the solution depends continuously on the parameters. That does not mean the data determine them: [Assignment 6](assignment-6.html#chapter-8) shows two rates that early data cannot separate. |

The bound is often pessimistic. For $y' = -100y$, $L = 100$, but nearby solutions *approach* each other like $e^{-100t}$. The Lipschitz constant measures how fast solutions *can* separate. The eigenvalues of the Jacobian, below, say whether they actually do.

## Equilibria and their stability {#stability}

An **equilibrium** (fixed point) of an autonomous system $\mathbf x' = \mathbf F(\mathbf x)$ is a point $\mathbf x^*$ with $\mathbf F(\mathbf x^*) = \mathbf 0$. It is **stable** if solutions that start close stay close, and **asymptotically stable** if, in addition, they approach it. Near $\mathbf x^*$, write $\mathbf x = \mathbf x^* + \mathbf u$. By Taylor's theorem ([Appendix A.2](B-multivariable.html#jacobian)),

$$ \mathbf u' = J\,\mathbf u + o(\|\mathbf u\|), \qquad J = \frac{\partial\mathbf F}{\partial\mathbf x}(\mathbf x^*). $$ {#eq:linearization}

Dropping the small term gives the linear system $\mathbf u' = J\mathbf u$, solved by [[eq:linear-system]]. Call $\mathbf x^*$ **hyperbolic** if no eigenvalue of $J$ has real part exactly zero.

::: {.callout .note title="Linearized stability"}
Let $\mathbf F$ have continuous first derivatives.

1. If every eigenvalue of $J$ has negative real part, $\mathbf x^*$ is asymptotically stable.
2. If some eigenvalue of $J$ has positive real part, $\mathbf x^*$ is unstable.
3. If $\mathbf x^*$ is hyperbolic, then near $\mathbf x^*$ the solutions have the same qualitative picture as those of the linearization (Hartman–Grobman theorem).
4. If some eigenvalue has real part zero and none has positive real part, the linearization is **inconclusive**: the neglected terms decide.
:::

Case 4 is not rare. $x' = -x^3$ and $x' = x^3$ both have $J = 0$ at the origin. In the first, solutions approach $0$; in the second, they leave. A **Hopf bifurcation** ([Chapter 9](09-dynamics.html)) requires a complex pair of eigenvalues to cross the imaginary axis. At the crossing itself the linearization says nothing. On the stable side it predicts a decaying oscillation; on the unstable side, a growing one, but not whether a limit cycle forms or how large it is.

### Two dimensions: trace and determinant

For a $2 \times 2$ Jacobian, the eigenvalues are $\tfrac12\big(\tau \pm \sqrt{\tau^2 - 4\delta}\big)$ with $\tau = \operatorname{tr}J$ and $\delta = \det J$ ([[eq:eig-2x2]]). So the two numbers $\tau$ and $\delta$ decide the type:

| Condition | Eigenvalues | Type |
|:---|:---|:---|
| $\delta < 0$ | real, opposite signs | saddle (unstable) |
| $\delta > 0$, $\tau < 0$, $\tau^2 \ge 4\delta$ | real, both negative | stable node |
| $\delta > 0$, $\tau < 0$, $\tau^2 < 4\delta$ | complex, negative real part | stable spiral |
| $\delta > 0$, $\tau > 0$ | positive real parts | unstable node or spiral |
| $\delta > 0$, $\tau = 0$ | purely imaginary | center for the linear system; **inconclusive** for a nonlinear one |
| $\delta = 0$ | a zero eigenvalue | not hyperbolic; **inconclusive** |

![Phase portraits of four linear systems $\mathbf x' = J\mathbf x$, one for each common type. Gray curves are solutions; the arrows show the direction of motion. The trace $\tau$ and determinant $\delta$ of each $J$ are given above its panel.](fig:phase-types)

**Example: the pendulum.** For $\theta'' + q\theta' + \sin\theta = 0$, the Jacobian [[eq:pendulum-jacobian]] at the bottom ($\theta = 0$) has $\tau = -q$ and $\delta = 1$. With friction, $q > 0$, the bottom is a stable spiral when $q < 2$ and a stable node when $q \ge 2$. Without friction, $q = 0$, it is a center of the linearization, and the test is inconclusive. Here a conserved quantity settles it: the energy $E = \tfrac12\omega^2 - \cos\theta$ is constant along solutions, its level curves near the bottom are closed, and the true pendulum oscillates forever. At the top ($\theta = \pi$), $\delta = -1 < 0$: a saddle, for every $q$.

```{.python .live}
q = 0.5   #@ slider 0 3 0.25
for name, theta in [("bottom", 0.0), ("top", np.pi)]:
    J = np.array([[0.0, 1.0], [-np.cos(theta), -q]])
    tau, delta = np.trace(J), np.linalg.det(J)
    mu = np.linalg.eigvals(J)
    if delta < 0:                   kind = "saddle"
    elif abs(delta) < 1e-12:        kind = "not hyperbolic: inconclusive"
    elif abs(tau) < 1e-12:          kind = "center of the linearization: inconclusive"
    else:
        kind = ("stable" if tau < 0 else "unstable") + (" spiral" if tau**2 < 4 * delta else " node")
    print(f"{name:6s}: tau = {tau:+.2f}, delta = {delta:+.2f}, eigenvalues {np.round(mu, 3)} -> {kind}")
```

## Conserved quantities {#conserved}

A function $E(\mathbf x)$ is **conserved** if it is constant along every solution, that is, $\nabla E(\mathbf x)^{\mathsf T}\mathbf F(\mathbf x) = 0$ everywhere. Each conserved quantity confines solutions to its level sets. Examples from the course:

- The frictionless pendulum conserves $E = \tfrac12\omega^2 - \cos\theta$.
- The SIR model [[eq:sir]] conserves $S + I + R = N$: add the three equations.

A linear invariant such as $S + I + R$ is kept exactly, up to rounding, by Euler's method and every Runge–Kutta method. A nonlinear one such as the pendulum's $E$ usually drifts. Checking how much $E$ drifts is a cheap test of a computed solution. A small drift does not prove that the solution is accurate, though. Part 5 of [Assignment 6](assignment-6.html#chapter-8) asks you to find out why.

## Boundary value problems {#bvp}

The existence theorem above is for initial values. With conditions at two ends, even a linear problem may have no solution, exactly one, or infinitely many. Consider

$$ y'' + y = 0, \qquad y(0) = 0, \qquad y(b) = B. $$ {#eq:bvp-example}

Every solution of the equation with $y(0) = 0$ is $y = c\sin t$. The second condition asks for $c\sin b = B$.

- If $\sin b \ne 0$, for example $b = \pi/2$, there is exactly one solution, $c = B/\sin b$.
- If $b = \pi$ and $B \ne 0$, there is **no** solution.
- If $b = \pi$ and $B = 0$, **every** $c$ works: infinitely many solutions.

This is the same alternative as for a square linear system, and for the same reason: after discretization by finite differences ([Chapter 8](08-odes.html#bvp) does this; the heated rod of [Chapter 5](05-linear.html#sparse) is an example), the BVP becomes a linear system whose matrix is nearly singular in the bad cases, and more nearly so as $h \to 0$. The values of $\lambda$ for which $y'' + \lambda y = 0$, $y(0) = y(1) = 0$ has a nonzero solution are the **eigenvalues** $\lambda_k = (k\pi)^2$. Their discrete versions are the eigenvalues [[eq:rod-eigenvalues]] of the rod matrix: with spacing $h = 1/(n+1)$, the smallest is $\mu_1 = 2 - 2\cos\pi h$, and $\mu_1/h^2 \to \pi^2 = \lambda_1$.

**Shooting** turns a BVP into a root-finding problem ([Chapter 2](02-roots.html)) for the missing initial value: guess it, solve the initial value problem, and adjust the guess until the far condition holds. It inherits all of this. When no solution exists, the root finder cannot converge. When infinitely many exist, the root is not isolated, and the answer depends on the initial guess.

## Practice {#practice}

**1.** Solve $y' = -2ty$, $y(0) = 3$, and check your answer with `solve_ivp` at $t = 1$.

<details><summary>Answer</summary>

Separable: $\ln|y| = -t^2 + C$, so $y = 3e^{-t^2}$, and $y(1) = 3/e \approx 1.10364$.
</details>

**2.** For which initial values does $y' = y^2$, $y(0) = y_0$ have a solution for all $t \ge 0$?

<details><summary>Answer</summary>

The solution is $y = y_0/(1 - y_0t)$ (and $y = 0$ for $y_0 = 0$). It blows up at $t = 1/y_0$ when $y_0 > 0$. For $y_0 \le 0$ it exists for all $t \ge 0$ and tends to $0$.
</details>

**3.** Find and classify the equilibria of the competition model $x' = x(3 - x - 2y)$, $y' = y(2 - x - y)$.

<details><summary>Answer</summary>

$J = \begin{pmatrix} 3 - 2x - 2y & -2x\\ -y & 2 - x - 2y\end{pmatrix}$. At $(0, 0)$: $\operatorname{diag}(3, 2)$, an unstable node. At $(3, 0)$: $\begin{pmatrix} -3 & -6\\ 0 & -1\end{pmatrix}$, eigenvalues $-3, -1$, a stable node. At $(0, 2)$: $\begin{pmatrix} -1 & 0\\ -2 & -2\end{pmatrix}$, eigenvalues $-1, -2$, a stable node. At $(1, 1)$: $\begin{pmatrix} -1 & -2\\ -1 & -1\end{pmatrix}$, $\delta = 1 - 2 = -1 < 0$, a saddle. One species always wins; which one depends on the start.
</details>

**4.** Verify that $x' = -x + y^2$, $y' = -y$ has an asymptotically stable equilibrium at the origin, and solve it exactly to confirm.

<details><summary>Answer</summary>

$J = \begin{pmatrix} -1 & 0\\ 0 & -1\end{pmatrix}$ at the origin, both eigenvalues $-1$: asymptotically stable. Exactly, $y = y_0e^{-t}$, then $x' + x = y_0^2e^{-2t}$ gives $x = (x_0 + y_0^2)e^{-t} - y_0^2e^{-2t}$. Both tend to $0$.
</details>

**5. (Engineering.)** The charge $q(t)$ on the capacitor of a series circuit with inductance $L$, resistance $R$ and capacitance $C$, and no source, obeys $Lq'' + Rq' + q/C = 0$. Take $L = 0.5$ H and $C = 0.02$ F.

(a) Write the equation as a first-order system for $(q, i)$ with $i = q'$, and find its matrix $J$.

(b) For $R = 4\ \Omega$, find $\tau$, $\delta$ and the eigenvalues, and classify the equilibrium $(0, 0)$.

(c) For which $R$ is the circuit critically damped? What happens above that value?

(d) For $R = 4\ \Omega$, by what factor does the amplitude of the oscillation shrink in one period? (Use $\sqrt{84} \approx 9.17$ and $e^{-2.744} \approx 0.064$.)

<details><summary>Answer</summary>

(a) $q' = i$ and $i' = -\dfrac{q}{LC} - \dfrac RL\,i$, so $J = \begin{pmatrix} 0 & 1\\ -1/(LC) & -R/L\end{pmatrix} = \begin{pmatrix} 0 & 1\\ -100 & -2R\end{pmatrix}$.

(b) $\tau = -8$, $\delta = 100$, and $\tau^2 - 4\delta = 64 - 400 < 0$. The eigenvalues are $-4 \pm i\sqrt{84} \approx -4 \pm 9.17i$: a stable spiral. The charge oscillates and decays.

(c) Critical damping is $\tau^2 = 4\delta$, that is, $4R^2 = 400$, so $R = 10\ \Omega$ (in general $R = 2\sqrt{L/C}$). For $R > 10\ \Omega$ both eigenvalues are real and negative: a stable node, and the charge decays without oscillating (overdamped).

(d) The solutions combine $e^{-4t}\cos\beta t$ and $e^{-4t}\sin\beta t$ with $\beta = \sqrt{84}$. One period is $2\pi/\beta \approx 0.686$ s, and the envelope shrinks by $e^{-4\cdot 0.686} \approx 0.064$ in that time.
</details>

**6. (Chemistry.)** In the consecutive first-order reactions $\mathrm A \to \mathrm B \to \mathrm C$, with rate constants $k_1$ and $k_2$, the concentrations obey $a' = -k_1a$ and $b' = k_1a - k_2b$, with $a(0) = a_0$ and $b(0) = 0$.

(a) Solve for $a$, then solve for $b$ with an integrating factor, assuming $k_1 \ne k_2$.

(b) Find the time at which the intermediate $\mathrm B$ peaks.

(c) For $k_1 = 0.3$ per minute, $k_2 = 0.1$ per minute and $a_0 = 1$ mol/L, find the peak time and the peak concentration of $\mathrm B$. (Use $\ln 3 \approx 1.099$.)

<details><summary>Answer</summary>

(a) $a = a_0e^{-k_1t}$. Then $b' + k_2b = k_1a_0e^{-k_1t}$ is linear, with $\mu = e^{k_2t}$: $(e^{k_2t}b)' = k_1a_0e^{(k_2 - k_1)t}$, so $e^{k_2t}b = \dfrac{k_1a_0}{k_2 - k_1}e^{(k_2 - k_1)t} + C$. The condition $b(0) = 0$ gives $C = -\dfrac{k_1a_0}{k_2 - k_1}$, and
$$ b(t) = \frac{k_1a_0}{k_2 - k_1}\big(e^{-k_1t} - e^{-k_2t}\big). $$

(b) $b'(t) = 0$ gives $k_1e^{-k_1t} = k_2e^{-k_2t}$, so $t^* = \dfrac{\ln(k_1/k_2)}{k_1 - k_2}$.

(c) $t^* = \ln 3/0.2 \approx 5.49$ min. There $e^{-k_1t^*} = 3^{-3/2}$ and $e^{-k_2t^*} = 3^{-1/2}$, so $b(t^*) = \dfrac{0.3}{-0.2}\big(3^{-3/2} - 3^{-1/2}\big) = 1.5\cdot 3^{-1/2}\cdot\tfrac23 = 3^{-1/2} \approx 0.577$ mol/L.
</details>

**7. (Biology.)** A fish population $x(t)$ (in tonnes) grows logistically and is harvested at a constant rate $H$: $x' = rx(1 - x/K) - H$. Take $r = 0.5$ per year and $K = 1000$ tonnes.

(a) For $H = 60$ tonnes per year, find the equilibria and decide whether each is stable. (Use $\sqrt{130\,000} \approx 360.6$.)

(b) Describe what happens to a population that starts below the smaller equilibrium.

(c) What is the largest constant harvest for which an equilibrium exists? What happens if $H$ is larger?

<details><summary>Answer</summary>

(a) $F(x) = 0.5x - 0.0005x^2 - 60 = 0$ gives $x^2 - 1000x + 120\,000 = 0$, so $x = 500 \pm \sqrt{130\,000} \approx 139.4$ and $860.6$. With $F'(x) = r(1 - 2x/K) = 0.5 - 0.001x$: $F'(139.4) \approx 0.361 > 0$, unstable; $F'(860.6) \approx -0.361 < 0$, asymptotically stable.

(b) Below $139.4$, $F(x) < 0$, so $x$ decreases, and it keeps decreasing because $F$ stays negative. The population reaches $0$ in finite time (the model then stops making sense): harvesting at a fixed rate from a small stock causes collapse.

(c) The largest value of $rx(1 - x/K)$ is $rK/4 = 125$ tonnes per year, at $x = K/2$. If $H < 125$ there are two equilibria; at $H = 125$ they merge into one non-hyperbolic equilibrium ($F' = 0$); if $H > 125$, $F(x) < 0$ for every $x$ and the population collapses from any start. This is a saddle-node bifurcation.
</details>

**8. (Physics.)** An ideal tank with vertical sides and cross-section area $A_t$ drains through a small hole of area $a$ at the bottom. By Torricelli's law, the water depth obeys $h' = -k\sqrt h$ with $k = (a/A_t)\sqrt{2g}$.

(a) Solve with $h(0) = h_0 > 0$. When is the tank empty?

(b) For $A_t = 1$ m², $a = 1$ cm², $g = 9.81$ m/s² and $h_0 = 1$ m, find the emptying time. (Use $\sqrt{19.62} \approx 4.43$.)

(c) Is $f(h) = -k\sqrt h$ Lipschitz near $h = 0$? Show that the problem $h' = -k\sqrt h$, $h(T) = 0$ has infinitely many solutions on $t \le T$. What does this mean for running the solver backward in time?

<details><summary>Answer</summary>

(a) Separable: $dh/\sqrt h = -k\,dt$ gives $2\sqrt h = 2\sqrt{h_0} - kt$, so $h(t) = \big(\sqrt{h_0} - kt/2\big)^2$ for $0 \le t \le T = 2\sqrt{h_0}/k$, and $h = 0$ afterwards.

(b) $k = 10^{-4}\sqrt{19.62} \approx 4.43\times10^{-4}$ m$^{1/2}$/s, so $T = 2/k \approx 4515$ s, about $75$ minutes. (Half the depth drains in only $1 - 1/\sqrt2 \approx 29\%$ of that time.)

(c) No. $\lvert f(h) - f(0)\rvert/h = k/\sqrt h$ is unbounded as $h \to 0^+$, so Picard–Lindelöf does not apply at $h = 0$. For every $s \le T$, the function equal to $(k/2)^2(s - t)^2$ for $t \le s$ and to $0$ for $s \le t \le T$ solves the equation and has $h(T) = 0$: a tank that emptied at any time $s$. Run backward from an empty tank, the equation cannot tell when the tank emptied or how full it was, and a solver started from $h(T) = 0$ and run backward simply returns $h = 0$ at every earlier time.
</details>

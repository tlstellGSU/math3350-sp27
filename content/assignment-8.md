---
title: "Assignment 8: Fixed Points, Switches and Rhythms"
---

This assignment goes with Chapter 9, *Oscillations, Chaos and Neurons*. Do it in a **new notebook of your own**, not in the chapter notebook. [Appendix B.3](I-colab.html#own-notebook) shows how to set it up and name it. Start your notebook with the cell below. It loads the libraries and the parts of [Chapter 9](09-dynamics.html) that the assignment uses, so your notebook runs on its own.

```{.python .live .start}
# Start of the notebook: libraries and code from Chapter 9
import numpy as np
import matplotlib.pyplot as plt
from math import sin, cos
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, least_squares

def solve(rhs, t_end, y0, args=(), t_eval=None, rtol=1e-8, atol=1e-8):
    """Solve from 0 to t_end and check for success."""
    sol = solve_ivp(rhs, (0, t_end), y0, args=args, t_eval=t_eval, rtol=rtol, atol=atol, method="DOP853")
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol

def pendulum(t, y, q, F, Omega):
    theta, omega = y
    return [omega, -sin(theta) - q * omega + F * cos(Omega * t)]

q, Omega = 0.5, 2 / 3              # friction and frequency of the push, as in the chapter
period = 2 * np.pi / Omega
```

For each part, add a heading, copy any starter code and check cell shown with it, and write your answer. Submit your `.ipynb` file in iCollege.

**Part 1. A stability toolkit.**

Every later part uses two functions. `jacobian(f, x, h)` approximates the Jacobian matrix of a vector field $\mathbf f$ at the point $\mathbf x$ one column at a time, with the centered difference of [Chapter 4](04-calculus.html): column $k$ is
$$ \frac{\mathbf f(\mathbf x + h\mathbf e_k) - \mathbf f(\mathbf x - h\mathbf e_k)}{2h}, $$
where $\mathbf e_k$ is the $k$-th unit vector. `classify(J)` names a fixed point of a $2 \times 2$ system from the trace and determinant of its Jacobian, using the table in [Chapter 9](09-dynamics.html#stability). It returns `"undecided"` exactly when the eigenvalues cannot decide the stability. That happens when $\det J = 0$ and $\operatorname{tr}J \le 0$ (eigenvalues $0$ and $\operatorname{tr}J$), or when $\det J > 0$ and $\operatorname{tr}J = 0$. If $\det J = 0$ and $\operatorname{tr}J > 0$, one eigenvalue is positive, and the rules in the `# TODO` comments below already give "unstable node". (In floating point an exact zero is rare; Part 2 shows what happens near one.)

(a) *Code.* Complete `jacobian` and `classify` in the cell below. The check cell after it tests both.

```{.python .live .exercise}
# Part 1(a): your code
def jacobian(f, x, h=1e-6):
    """Centered-difference Jacobian of f (which returns a list or array) at the point x."""
    x = np.asarray(x, float)
    n = x.size
    J = np.zeros((n, n))
    for k in range(n):
        e = np.zeros(n)
        e[k] = h
        # TODO: set column k of J to the centered difference above (wrap each f(...) in np.array)
    return J

def classify(J):
    """Kind of fixed point of a 2 x 2 system, from the trace and determinant of J."""
    tr, det = np.trace(J), np.linalg.det(J)
    # TODO: return "saddle" if det < 0, and "undecided" if det == 0 and tr <= 0
    # TODO: otherwise, if tr < 0 return "stable spiral" or "stable node"; if tr > 0 return
    #       "unstable spiral" or "unstable node" (a spiral when tr**2 < 4*det); if tr == 0 return "undecided"
    raise NotImplementedError
```

```{.python .live .check}
f = lambda y: pendulum(0, y, 0.5, 0.0, 1.0)            # the pendulum without a push
J0 = jacobian(f, [0.0, 0.0])
assert np.allclose(J0, [[0, 1], [-1, -0.5]], atol=1e-8), J0
assert classify(J0) == "stable spiral"
assert classify(jacobian(f, [np.pi, 0.0])) == "saddle"
assert classify(np.array([[-3.0, 0.0], [0.0, -1.0]])) == "stable node"
assert classify(np.array([[1.0, 2.0], [-2.0, 1.0]])) == "unstable spiral"
assert classify(np.array([[0.0, 1.0], [-1.0, 0.0]])) == "undecided"
assert classify(np.array([[-1.0, 0.0], [0.0, 0.0]])) == "undecided"
print("All checks passed.")
```

**Part 2. Model-driven: a genetic toggle switch.**

Two genes each make a protein that blocks the other gene. In units where both proteins break down at rate 1, a standard model of the concentrations $u$ and $v$ is
$$ u' = \frac{\alpha}{1 + v^2} - u, \qquad v' = \frac{\alpha}{1 + u^2} - v, $$
where $\alpha > 0$ measures how strongly each gene is switched on. (This is a symmetric version of the model for the switch that Gardner, Cantor and Collins built in the bacterium *E. coli*; see [Appendix C.5](L-references.html#gardner-toggle). Their model allows different rates and powers for the two genes.) At a fixed point, $u = \alpha/(1 + v^2)$ and $v = \alpha/(1 + u^2)$. Substituting the second into the first leaves one equation for $u$:
$$ u = \frac{\alpha}{1 + \big(\alpha/(1 + u^2)\big)^2}. $$

The first cell below defines the model.

```{.python .live}
def toggle(t, y, alpha):
    u, v = y
    return [alpha / (1 + v**2) - u, alpha / (1 + u**2) - v]
```

(a) *Code.* For $\alpha = 3$, complete the cell below, which finds every fixed point and classifies each one with Part 1. You should find three: a saddle at $u = v \approx 1.2134$, and two stable nodes at about $(0.382, 2.618)$ and $(2.618, 0.382)$.

```{.python .live .exercise}
# Part 2(a): your code
alpha = 3.0
# TODO: g(u) = u minus the right side of the one equation for u above (use alpha)
g = lambda u: ...
grid = np.linspace(0, alpha, 3001)               # every fixed point has 0 < u < alpha
signs = np.sign(g(grid))
for i in np.where(signs[:-1] != signs[1:])[0]:
    u = brentq(g, grid[i], grid[i + 1])
    v = alpha / (1 + u**2)
    # TODO: J = the Jacobian of toggle at (u, v), from your jacobian (use lambda y: toggle(0, y, alpha))
    print(f"u = {u:.4f}, v = {v:.4f}: eigenvalues {np.round(np.linalg.eigvals(J), 4)}, {classify(J)}")
```

(b) *Code.* The symmetric fixed point $u = v$ solves $u(1 + u^2) = \alpha$. Complete the cell below, which finds the value $\alpha^*$ of $\alpha$ where the determinant of its Jacobian changes sign. You should find $\alpha^* \approx 2$.

```{.python .live .exercise}
# Part 2(b): your code
def det_symmetric(alpha):
    """Determinant of the Jacobian at the symmetric fixed point u = v."""
    u = brentq(lambda u: u * (1 + u**2) - alpha, 0, alpha + 1)
    # TODO: return the determinant of the Jacobian of toggle at (u, u), for this alpha
    ...

for al in [1.5, 2.5]:
    print(f"alpha = {al}: det = {det_symmetric(al):+.4f}")
# TODO: alpha_star = the root of det_symmetric between 1.5 and 2.5 (use brentq)
print(f"alpha* = {alpha_star:.6f}")
```

(c) *Explain.* The cell below starts the switch at two nearby states. Run it, and explain the result using (a).

```{.python .live}
t = np.linspace(0, 50, 501)
plt.figure()
for y0 in ([1.3, 1.2], [1.2, 1.3]):
    u, v = solve(toggle, 50, y0, args=(3.0,), t_eval=t).y
    plt.plot(t, u, label=f"u, start {y0}")
    print(f"start {y0}: after 50 time units u = {u[-1]:.4f}, v = {v[-1]:.4f}")
plt.xlabel("time"); plt.ylabel("concentration u"); plt.legend(); plt.tight_layout(); plt.show()
```

(d) *Explain.* Why is this system called a *switch*?

(e) *Explain.* Why is this system a memory?

**Part 3. Data-driven: a neuron that rings.**

Near rest, many neurons respond to a brief pulse of current with a decaying oscillation of the voltage, as if the rest state were a stable spiral. If the deviation from rest obeys a linear $2 \times 2$ system whose eigenvalues are $\mu = -\sigma \pm i\omega$, then the deviation has the form
$$ v(t) = A\,e^{-\sigma t}\cos(\omega t + \phi). $$
The cell below makes a *simulated* recording, in mV, sampled every millisecond for 300 ms.

(a) *Code.* Complete the cell below. It fits the four parameters with `least_squares` ([Chapter 7](07-optimization.html)), and turns the fit into the eigenvalues, the trace and the determinant of the linear system. You should find $\sigma \approx 0.0098$ and $\omega \approx 0.0601$ per ms. Then $\operatorname{tr}J \approx -0.0196$ and $\det J \approx 0.0037$, the ringing frequency is about $9.6$ Hz, and the decay time $1/\sigma$ is about 100 ms.

```{.python .live .exercise}
# Part 3(a): your code
rng = np.random.default_rng(7)
t = np.arange(0, 301.0)                                          # ms
v_obs = 2.0 * np.exp(-0.01 * t) * np.cos(0.06 * t + 0.3) + rng.normal(0, 0.1, t.size)

def ringing(x, t):
    A, sigma, omega, phi = x
    # TODO: return the model A e^(-sigma t) cos(omega t + phi)
    ...

fit = least_squares(lambda x: ringing(x, t) - v_obs, [1.0, 0.02, 0.05, 0.0])
A, sigma, omega, phi = fit.x
print(f"sigma = {sigma:.5f} per ms, omega = {omega:.5f} rad per ms")
# TODO: mu = complex(-sigma, omega), the eigenvalue (Appendix A.3, complex numbers);
#       tr = mu + mu.conjugate() and det = mu * mu.conjugate() (trace = sum, det = product
#       of the eigenvalues); take .real of each
print(f"eigenvalues {mu:.4f} and its conjugate; trace {tr:.5f}, determinant {det:.6f}")
print(f"frequency {omega / (2 * np.pi) * 1000:.2f} Hz, decay time {1 / sigma:.0f} ms")

plt.figure()
plt.plot(t, v_obs, ".", ms=3, color="gray", label="simulated recording")
plt.plot(t, ringing(fit.x, t), label="fit")
plt.xlabel("time (ms)"); plt.ylabel("deviation from rest (mV)"); plt.legend(); plt.tight_layout(); plt.show()
```

(b) *Explain.* How does this recording show that the rest state is stable?

(c) *Explain.* If a steady current brought the neuron closer to a Hopf bifurcation, how would the recording change?

(d) *Explain.* What would $\sigma$ be at the Hopf bifurcation?

**Part 4. Counting the period.**

A Poincaré section of the driven pendulum ([Chapter 9](09-dynamics.html#chaos)) records the angular velocity once per period of the push. If the motion repeats every $k$ periods, the recorded list satisfies $w_{j+k} = w_j$ for every $j$.

(a) *Code.* Complete `period_of(w, tol, kmax)` in the cell below. It returns the smallest $k \le$ `kmax` with $|w_{j+k} - w_j| < $ `tol` for every $j$, or `None` if there is none. Then run the cell. You should find periods 1, 2 and 4 at $F = 1.35$, $1.44$ and $1.47$, and `None` at $F = 1.2$.

```{.python .live .exercise}
# Part 4(a): your code
def period_of(w, tol=1e-3, kmax=16):
    """Smallest k <= kmax with |w[j+k] - w[j]| < tol for all j, or None."""
    w = np.asarray(w, float)
    for k in range(1, kmax + 1):
        # TODO: if every |w[k:] - w[:-k]| is below tol, return k
        pass
    return None

assert period_of([1.0, 2.0, 1.0, 2.0, 1.0, 2.0]) == 2 and period_of([1.0, 2.0, 3.0, 4.0], kmax=2) is None

def strobe(F, n=32, skip=80):
    """Angular velocity once per period of the push, after a transient."""
    t = np.arange(n + skip + 1) * period
    y = solve(pendulum, t[-1], [0.2, 0.0], args=(q, F, Omega), t_eval=t, rtol=1e-7, atol=1e-7).y
    return y[1, skip:]

for F in [1.35, 1.44, 1.47, 1.2]:
    print(f"F = {F}: period {period_of(strobe(F))}")
```

(b) *Explain.* What does `None` mean here?

(c) *Explain.* Why can a computer test never *prove* that a motion is chaotic?

**Part 5. Theory: the threshold of the toggle switch.**

This part explains the threshold $\alpha^* = 2$ of Part 2 by hand. Let $\psi(u) = u + u^3$, so a symmetric fixed point solves $\psi(u) = \alpha$. Parts (a) and (b) show that this equation has exactly one positive root $u^*$.

Write your answers in a Markdown cell of your notebook; math works between `$` signs.

(a) *Proof.* Compute $\psi(0)$ and $\psi(\alpha)$, and use the intermediate value theorem to show that $\psi(u) = \alpha$ has a root between $0$ and $\alpha$.

(b) *Proof.* Show that the root is unique: compute $\psi'(u)$, and explain why a function whose derivative is always positive cannot take the same value twice.

(c) *By hand.* At the symmetric fixed point $(u^*, u^*)$, show that the Jacobian is
$$ J = \begin{pmatrix} -1 & -s\\ -s & -1\end{pmatrix}, \qquad s = \frac{2\alpha u^*}{\big(1 + (u^*)^2\big)^2} = \frac{2(u^*)^3}{\alpha}, $$
using $1 + (u^*)^2 = \alpha/u^*$ for the second form.

(d) *By hand.* Check by multiplying that $(1, 1)^{\mathsf T}$ and $(1, -1)^{\mathsf T}$ are eigenvectors of $J$, and read off their eigenvalues ([Appendix A.3](C-linear-algebra.html#eigen)).

(e) *By hand.* For $\alpha = 3$, where $u^* \approx 1.2134$, check your eigenvalues from (d) against Part 2(a).

(f) *Fill in the missing step.* The argument that the symmetric point turns into a saddle exactly at $\alpha = 2$ reads:

1. By (c), $\det J = 1 - s^2$, so the determinant changes sign where $s = 1$, that is, where $2(u^*)^3 = \alpha$.
2. *(missing step)*
3. Therefore $u^* = 1$ and $\alpha^* = 2$.

Write step 2.

(g) *Explain.* Why is this change of stability *not* a Hopf bifurcation?

(h) *Explain.* One eigenvalue crosses zero at $\alpha^* = 2$. What does its eigenvector say about the direction in which the switch leaves the symmetric state?

**Part 6. AI Acknowledgement.**

State which AI tools you used, what they assisted with, and how you verified the result. If you used none, write "AI Acknowledgement: none."

---
title: "Assignment 7: Oscillations, Chaos and Neurons"
---

This assignment goes with Chapter 9, *Oscillations, Chaos and Neurons*. Do it in a **new notebook of your own**, not in the chapter notebook. [Appendix B.3](I-colab.html#own-notebook) shows how to set it up and name it. Start your notebook with the cell below. It loads the libraries and the parts of [Chapter 9](09-dynamics.html) that the assignment uses, so your notebook runs on its own.

```{.python .live .start}
# Start of the notebook: libraries and code from Chapter 9
import numpy as np
import matplotlib.pyplot as plt
from math import sin, cos, exp
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.optimize import least_squares

def solve(rhs, t_end, y0, args=(), t_eval=None, rtol=1e-8, atol=1e-8):
    """Solve from 0 to t_end and check for success."""
    sol = solve_ivp(rhs, (0, t_end), y0, args=args, t_eval=t_eval, rtol=rtol, atol=atol, method="DOP853")
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol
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
rest = brentq(lambda V: hh(0, [V, *gates_at(V)], 0.0)[0], -80, -50)
a, b, gam = 0.1, 0.01, 0.02
def fhn(t, y, I):
    v, w = y
    return [v * (a - v) * (v - 1) - w + I, b * v - gam * w]
```

For each part, add a heading, copy any starter code and check cell shown with it, and write your answer. Submit your `.ipynb` file in iCollege.

**Part 1. Count spikes.** Write `spike_times(t, V, threshold)`, which returns the times at which $V$ crosses the threshold from below. Shift the signal to $u = V - \text{threshold}$. A crossing lies between samples $k$ and $k+1$ when $u_k < 0 \le u_{k+1}$, and the straight line through the two samples crosses zero at
$$ t_k - u_k\,\frac{t_{k+1} - t_k}{u_{k+1} - u_k}. $$

```{.python .live .exercise}
def spike_times(t, V, threshold=0.0):
    """Times of upward threshold crossings, by linear interpolation."""
    t = np.asarray(t, float)
    u = np.asarray(V, float) - threshold
    # TODO: k = the indices where u[k] < 0 and u[k+1] >= 0 (use np.where on u[:-1] and u[1:])
    # TODO: return the crossing times from the formula above, for all k at once
    raise NotImplementedError
```

```{.python .live .check}
ts = np.linspace(0, 10, 1001)
found = spike_times(ts, np.sin(2 * np.pi * (ts - 0.303)))
assert np.allclose(found, np.arange(10) + 0.303, atol=1e-4), found
assert len(spike_times(ts, -np.ones_like(ts))) == 0
assert np.allclose(spike_times(np.array([0.0, 1.0, 2.0]), np.array([-1.0, 3.0, -1.0])), [0.25])
print("All checks passed.")
```

**Part 2. Model-driven: the firing rate.** The code below simulates the Hodgkin–Huxley model from rest for 300 ms at each current from 0 to 20 µA/cm². Fill in the firing rate: count the spikes after the first 100 ms, which leaves 200 ms $= 0.2$ s, and divide by 0.2 s. You should find no repeated firing up to 6 µA/cm², and about 60 spikes per second at 7 µA/cm². (The curve is jagged because it counts whole spikes in 0.2 s, so the rate moves in steps of 5 per second.) Does the rate start near zero when repeated firing begins?

```{.python .live .exercise}
t = np.linspace(0, 300, 6001)
currents = np.arange(0, 21, 1.0)
rate = []
for I in currents:
    V = solve(hh, 300, [rest, *gates_at(rest)], args=(I,), t_eval=t, rtol=1e-7, atol=1e-7).y[0]
    # TODO: s = the spike times of V, from your spike_times with threshold 0
    # TODO: append to rate the number of spikes later than 100 ms, divided by 0.2
print(rate)
plt.figure()
plt.plot(currents, rate, "o-")
plt.xlabel("current I (µA/cm²)"); plt.ylabel("firing rate (spikes per second)"); plt.tight_layout(); plt.show()
```

**Part 3. Data-driven: recover the parameters.** The code below records a FitzHugh–Nagumo neuron with noise. Integrating $w' = bv - \gamma w$ from 0 to $t$ gives

$$ w(t) = b\int_0^t v\,ds - \gamma\int_0^t w\,ds + c, $$

where the constant $c = w(0)$ is treated as a third unknown, because the measured $w(0)$ is noisy too. The equation is *linear* in $b$, $\gamma$ and $c$. The starter code computes the running integrals with `cumulative_trapezoid` (Chapter 4) and builds the matrix. Solve the least-squares problem. You should find $b \approx 0.0100$ and $\gamma \approx 0.0201$, close to the true values 0.01 and 0.02. Why is it an advantage that the integrated equation is linear in the unknowns?

```{.python .live .exercise}
from scipy.integrate import cumulative_trapezoid
t_rec = np.linspace(0, 600, 1201)
v_rec, w_rec = solve(fhn, 600, [0.0, 0.0], args=(0.1,), t_eval=t_rec).y
noise = np.random.default_rng(9)
v_rec = v_rec + noise.normal(0, 0.02, t_rec.size)
w_rec = w_rec + noise.normal(0, 0.005, t_rec.size)

int_v = cumulative_trapezoid(v_rec, t_rec, initial=0)
int_w = cumulative_trapezoid(w_rec, t_rec, initial=0)
A = np.column_stack([int_v, -int_w, np.ones(t_rec.size)])   # unknowns b, gamma, c
# TODO: solve A x = w_rec by least squares (np.linalg.lstsq), and set b_est, gam_est = x[0], x[1]
print(f"b = {b_est:.5f}, gamma = {gam_est:.5f}")
```

```{.python .live .check}
assert abs(b_est - 0.01) < 5e-4 and abs(gam_est - 0.02) < 1e-3, (b_est, gam_est)
print("All checks passed.")
```

**Part 4. The limits of prediction.** The Lorenz system is $x' = 10(y - x)$, $y' = x(28 - z) - y$, $z' = xy - \tfrac83 z$. The code below solves it from $(1, 1, 1)$ to $t = 40$ with tolerances from $10^{-5}$ to $10^{-10}$, and compares each run with a reference run at $10^{-12}$. Fill in the time at which each run first separates from the reference by more than 1. The fit then gives how much later that happens for each factor of 10 in the tolerance. You should find separation times from about 17 to 29, about 2.6 time units more for each factor of 10, and $\lambda \approx 0.9$. Why does a 10 times smaller tolerance buy only a fixed amount of extra time, and not 10 times as much? Use [[eq:horizon]].

```{.python .live .exercise}
def lorenz(t, s):
    x, y, z = s
    return [10 * (y - x), x * (28 - z) - y, x * y - 8 / 3 * z]

t = np.linspace(0, 40, 4001)
ref = solve(lorenz, 40, [1.0, 1.0, 1.0], t_eval=t, rtol=1e-12, atol=1e-12).y
tols = [1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10]
T = []
for tol in tols:
    y = solve(lorenz, 40, [1.0, 1.0, 1.0], t_eval=t, rtol=tol, atol=tol).y
    # TODO: dist = the distance between y and ref at each time (np.linalg.norm with axis=0)
    # TODO: append to T the first time at which dist > 1 (np.argmax of a True/False array finds the first True)
gain = -np.polyfit(np.log10(tols), T, 1)[0]
# TODO: lam = the Lyapunov exponent: each factor of 10 in the tolerance adds ln(10) / lam
print("separation times:", T)
print(f"extra time per factor of 10: {gain:.2f}, lambda = {lam:.2f}")
plt.figure()
plt.semilogx(tols, T, "o-")
plt.xlabel("tolerance"); plt.ylabel("time of separation"); plt.tight_layout(); plt.show()
```

**Part 5. Theory.** This part checks hypotheses 1 and 2 of the Hopf theorem ([[thm:dyn-hopf]]) for the FitzHugh–Nagumo model [[eq:fhn]] with the chapter's values $a = 0.1$, $b = 0.01$ and $\gamma = 0.02$. Write $g(v) = v(a - v)(v - 1)$, so that $g'(v) = -3v^2 + 2.2v - 0.1$ and $g''(v) = 2.2 - 6v$. You may use $\sqrt{3.4} \approx 1.844$.

(a) *Computation.* The Jacobian at a fixed point $(v^*, w^*)$ is [[eq:fhn-jacobian]]. Write $\operatorname{tr}J$ and $\det J$ in terms of $g'(v^*)$. Show that $\operatorname{tr}J = 0$ exactly when $3(v^*)^2 - 2.2v^* + 0.12 = 0$, and find the two roots. At those points, find $\det J$ and the eigenvalues $\pm i\omega_0$.

(b) *Short proof.* Prove that for every current $I$ there is exactly one fixed point. *Hint for the first step:* $w' = 0$ gives $w = bv/\gamma = 0.5\,v$, and then $v' = 0$ becomes $I = \Psi(v)$ with $\Psi(v) = 0.5\,v - g(v)$. Show that $\Psi'(v) = 3v^2 - 2.2v + 0.6$ is positive for every $v$. (You may then use the inverse-function rule of calculus: $v^*(I)$ is differentiable, with $dv^*/dI = 1/\Psi'(v^*)$.)

(c) *Fill in the missing step.* For $I$ near a Hopf point $I^*$, the real part of the eigenvalue pair is $\alpha(I) = \tfrac12\operatorname{tr}J = \tfrac12\big(g'(v^*(I)) - \gamma\big)$. The argument for the speed of the crossing reads:

1. By the chain rule, $\alpha'(I) = \tfrac12\,g''(v^*)\,\dfrac{dv^*}{dI}$.
2. *(missing step)*
3. Therefore $\alpha'(I^*) = \dfrac{\gamma\,g''(v^*)}{2\,(b - \gamma^2)}$.

Write step 2, using (b) and the fact that $g'(v^*) = \gamma$ at $I^*$. Then evaluate $\alpha'(I^*)$ at the two roots of (a). At which one does the rest state lose stability as $I$ increases?

Write your answer in a Markdown cell of your notebook; math works between `$` signs.

**Part 6. AI Acknowledgement.** State which AI tools you used, what they assisted with, and how you verified the result. If you used none, write "AI Acknowledgement: none."

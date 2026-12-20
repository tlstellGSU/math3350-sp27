---
title: "Assignment 4: Numerical Differentiation and Integration"
---

This assignment goes with Chapter 4, *Numerical Differentiation and Integration*. Do it in a **new notebook of your own**, not in the chapter notebook. [Appendix B.3](I-colab.html#own-notebook) shows how to set it up and name it. Start your notebook with the cell below. It loads the libraries and the parts of [Chapter 4](04-calculus.html) that the assignment uses, so your notebook runs on its own.

```{.python .live .start}
# Start of the notebook: libraries and code from Chapter 4
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import quad
from scipy.special import i0           # the exact integral is 2 pi I_0(1)
from scipy.integrate import trapezoid, cumulative_trapezoid
from scipy.special import gamma

def centered(f, x, h):
    return (f(x + h) - f(x - h)) / (2 * h)
rng = np.random.default_rng(4)
t = np.arange(0, 20.05, 0.1)
speed = lambda t: 6 + 2 * np.sin(0.6 * t)                              # m/s, the truth
position = lambda t: 6 * t + (2 / 0.6) * (1 - np.cos(0.6 * t))         # its integral
x_obs = position(t) + rng.normal(0, 0.02, t.size)
```

For each part, add a heading, copy any starter code and check cell shown with it, and write your answer. Submit your `.ipynb` file in iCollege.

**Part 1. Two rules.** Complete `trapezoid_rule` and `simpson_rule` from [[eq:trapezoid]] and [[eq:simpson]]. The starter code computes the points and the values of $f$. Fill in the `# TODO` lines. Simpson's rule must raise a `ValueError` if `n` is odd.

```{.python .live .exercise}
def trapezoid_rule(f, a, b, n):
    """Composite trapezoid rule with n intervals."""
    h = (b - a) / n
    y = f(np.linspace(a, b, n + 1))             # y[0], ..., y[n]
    # TODO: return h * (half of the two end values + all the inner values)
    raise NotImplementedError

def simpson_rule(f, a, b, n):
    """Composite Simpson rule with n intervals, n even."""
    # TODO: raise a ValueError if n is odd
    h = (b - a) / n
    y = f(np.linspace(a, b, n + 1))
    # TODO: return h/3 * (ends + 4 * odd-numbered values + 2 * inner even-numbered values)
    #       hint: y[1:-1:2] are the odd-numbered values, y[2:-1:2] the inner even-numbered ones
    raise NotImplementedError
```

```{.python .live .check}
for rule, p in [(trapezoid_rule, 2), (simpson_rule, 4)]:
    e1, e2 = [abs(rule(np.exp, 0, 1, n) - (np.e - 1)) for n in (16, 32)]
    assert abs(np.log2(e1 / e2) - p) < 0.05, f"{rule.__name__}: observed order {np.log2(e1 / e2):.2f}, expected {p}"
assert abs(simpson_rule(lambda x: x**3, 0, 2, 2) - 4) < 1e-12, "Simpson should be exact for cubics"
try:
    simpson_rule(np.exp, 0, 1, 5)
except ValueError:
    pass
else:
    raise AssertionError("expected a ValueError for odd n")
print("All checks passed.")
```

**Part 2. A better derivative by Richardson extrapolation.** The centered difference has error $Ch^2 + O(h^4)$. Applying [[eq:richardson]] with $p = 2$ to the steps $2h$ and $h$ gives the better estimate
$$ \frac{4\,C(h) - C(2h)}{3}, $$
where $C(h)$ is `centered(f, x, h)`. Fill in the `# TODO` line, and run the loop for $f = \sin$ at $x = 1$. You should find observed orders close to 4.00 for every pair of rows, and an error near $1.8\times10^{-6}$ at $h = 0.1$, against $9.0\times10^{-4}$ for `centered`.

Which term of the error of the centered difference does the extrapolation remove?

```{.python .live .exercise}
def richardson_centered(f, x, h):
    """Centered difference improved by one step of Richardson extrapolation."""
    # TODO: return (4 C(h) - C(2h)) / 3, using centered from the start cell
    raise NotImplementedError

hs = 0.1 / 2.0 ** np.arange(6)                  # 0.1, 0.05, ..., 0.003125
errors = np.array([abs(richardson_centered(np.sin, 1.0, h) - np.cos(1.0)) for h in hs])
print("     h         error    observed order")
for i, h in enumerate(hs):
    order = "" if i == 0 else f"{np.log2(errors[i - 1] / errors[i]):8.2f}"
    print(f"{h:9.6f}  {errors[i]:10.3e}   {order}")
```

**Part 3. Model-driven: the period of a pendulum.** A pendulum made of a point mass on a light rigid rod of length $L$, released from rest at angle $\theta_0$, has period (a full swing out and back)
$$ T = 4\sqrt{\frac Lg} \int_0^{\pi/2} \frac{d\phi}{\sqrt{1 - k^2\sin^2\phi}}, \qquad k = \sin\frac{\theta_0}{2}. $$
For small swings, $T \approx T_0 = 2\pi\sqrt{L/g}$. Take $L = 1$ m and $g = 9.81$ m/s². Fill in the two `# TODO` lines: compute $T$ with your `simpson_rule` and 200 intervals, and the relative error $(T - T_0)/T$ of the small-angle formula. The code also prints the difference from SciPy's `quad`, which should be below $10^{-14}$. That is far better than Simpson's $O(h^4)$ error estimate suggests: like the periodic functions in [Chapter 4](04-calculus.html#integration), this integrand is smooth and symmetric about both ends of the interval, so the error terms that set the order cancel. You should find $T \approx 2.010$ s at $10^\circ$ and $T \approx 3.535$ s at $150^\circ$, with small-angle errors of about 0.2%, 3.8%, 15% and 43%.

Why does the small-angle formula get worse as $\theta_0$ grows? (Look at the integrand when $k$ is small.)

```{.python .live .exercise}
L, g = 1.0, 9.81
T0 = 2 * np.pi * np.sqrt(L / g)
print("angle      T (s)    differs from quad by   small-angle error")
for degrees in [10, 45, 90, 150]:
    k = np.sin(np.radians(degrees) / 2)
    integrand = lambda phi: 1 / np.sqrt(1 - k**2 * np.sin(phi)**2)
    T = None            # TODO: 4 sqrt(L/g) times simpson_rule of the integrand on [0, pi/2], n = 200
    rel_error = None    # TODO: (T - T0) / T
    T_quad = 4 * np.sqrt(L / g) * quad(integrand, 0, np.pi / 2)[0]
    print(f"{degrees:5d}   {T:8.4f}   {abs(T - T_quad):12.1e}   {100 * rel_error:14.1f}%")
```

**Part 4. Data-driven: the skier's speed.** The start cell loads the skier's simulated noisy positions `x_obs`, one every 0.1 s, and the true `speed`. The centered difference with step $h = 0.1k$ s uses the points $k$ places to the left and right. Fill in the two `# TODO` lines for $k = 1, \ldots, 20$. The code then plots the RMS error against $h$. You should find an RMS error of about 0.14 m/s at $h = 0.1$ s, falling to a smallest value of about 0.035 m/s at $h = 0.5$ s, and rising again for larger $h$.

Why does the RMS error rise both when $h$ is small and when $h$ is large?

```{.python .live .exercise}
ks = np.arange(1, 21)
rms_errors = []
for k in ks:
    v = None            # TODO: (x_obs[2k:] - x_obs[:-2k]) / (t[2k:] - t[:-2k])
    true = speed(t[k:-k])                       # true speed at the same times
    rms_errors.append(None)                     # TODO: the RMS of v - true
print(f"h = 0.1 s: RMS error {rms_errors[0]:.3f} m/s")
print(f"smallest:  RMS error {min(rms_errors):.3f} m/s at h = {0.1 * ks[np.argmin(rms_errors)]:.1f} s")

plt.figure()
plt.plot(0.1 * ks, rms_errors, "o-"); plt.xlabel("step h (s)"); plt.ylabel("RMS error in speed (m/s)")
plt.tight_layout(); plt.show()
```

**Part 5. Theory.** [[thm:quad-composite]] proves the trapezoid row of the table of rules. This part proves the midpoint row in the same way. Let $f$ be twice continuously differentiable on $[\alpha, \beta]$, with $h = \beta - \alpha$ and midpoint $m$, and let

$$ K(x) = \begin{cases} \tfrac12(x - \alpha)^2, & \alpha \le x \le m, \\ \tfrac12(x - \beta)^2, & m \le x \le \beta. \end{cases} $$

(a) On the left half, two integrations by parts (with $K(\alpha) = 0$, $K(m) = h^2/8$ and $K' = x - \alpha$) give
$$ \int_\alpha^m K f''\,dx = \frac{h^2}{8}f'(m) - \frac h2 f(m) + \int_\alpha^m f\,dx. $$
Do the same on the right half $[m, \beta]$, where $K' = x - \beta$. Add the two results to show that $\int_\alpha^\beta K f''\,dx = \int_\alpha^\beta f\,dx - h f(m)$.

(b) Prove that $\int_\alpha^\beta f\,dx - hf(m) = \tfrac{h^3}{24}f''(\zeta)$ for some $\zeta$ in $[\alpha, \beta]$.
*Hint.* $K \ge 0$ on $[\alpha, \beta]$, so the mean value theorem for integrals gives $\int_\alpha^\beta K f''\,dx = f''(\zeta)\int_\alpha^\beta K\,dx$. It remains to compute $\int_\alpha^\beta K\,dx$.

(c) Adding (b) over $n$ intervals of width $h = (b - a)/n$, as in the proof of [[thm:quad-composite]], gives the error of the composite midpoint rule $M_n$:
$$ \int_a^b f\,dx - M_n = \frac{b-a}{24}h^2 f''(\xi) \quad \text{for some } \xi \text{ in } [a, b]. $$
For $\int_0^1 x^2\,dx$ with $n = 2$, compute $M_2$ by hand, and check that the actual error equals what this formula gives.

Write your answer in a Markdown cell of your notebook; math works between `$` signs.

**Part 6. AI Acknowledgement.** State which AI tools you used, what they assisted with, and how you verified the result. If you used none, write "AI Acknowledgement: none."

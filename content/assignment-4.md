---
title: "Assignment 4: Numerical Differentiation and Integration"
---

This assignment goes with Chapter 4, *Numerical Differentiation and Integration*. Do it in a **new notebook of your own**, not in the chapter notebook. [Appendix B.3](I-colab.html#own-notebook) shows how to set it up and name it. Start your notebook with the cell below. It loads the libraries and the parts of [Chapter 4](04-calculus.html) that the assignment uses, so your notebook runs on its own.

```{.python .live .start}
# Start of the notebook: libraries and code from Chapter 4
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import quad

def centered(f, x, h):
    return (f(x + h) - f(x - h)) / (2 * h)
rng = np.random.default_rng(4)
t = np.arange(0, 20.05, 0.1)
speed = lambda t: 6 + 2 * np.sin(0.6 * t)                              # m/s, the truth
position = lambda t: 6 * t + (2 / 0.6) * (1 - np.cos(0.6 * t))         # its integral
x_obs = position(t) + rng.normal(0, 0.02, t.size)
```

For each part, add a heading, copy any starter code and check cell shown with it, and write your answer. Submit your `.ipynb` file in iCollege.

**Part 1. Two rules.**

The functions `trapezoid_rule` and `simpson_rule` below implement [[eq:trapezoid]] and [[eq:simpson]]. The starter code computes the points and the values of $f$.

(a) *Code.* Complete `trapezoid_rule` and `simpson_rule` by filling in the `# TODO` lines. Simpson's rule must raise a `ValueError` if `n` is odd.

```{.python .live .exercise}
# Part 1(a): your code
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

**Part 2. A better derivative by Richardson extrapolation.**

The centered difference has error $c\,h^2 + O(h^4)$ for some constant $c$. Applying [[eq:richardson]] with $p = 2$ to the steps $2h$ and $h$ gives the better estimate
$$ \frac{4\,C(h) - C(2h)}{3}, $$
where $C(h)$ is `centered(f, x, h)`.

(a) *Code.* Fill in the `# TODO` line, and run the loop for $f = \sin$ at $x = 1$. You should find observed orders close to 4.00 for every pair of rows, and an error near $1.8\times10^{-6}$ at $h = 0.1$, against $9.0\times10^{-4}$ for `centered`.

```{.python .live .exercise}
# Part 2(a): your code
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

(b) *Explain.* Which term of the error of the centered difference does the extrapolation remove?

**Part 3. Model-driven: the period of a pendulum.**

A pendulum made of a point mass on a light rigid rod of length $L$, released from rest at angle $\theta_0$, has period (a full swing out and back)
$$ T = 4\sqrt{\frac Lg} \int_0^{\pi/2} \frac{d\phi}{\sqrt{1 - k^2\sin^2\phi}}, \qquad k = \sin\frac{\theta_0}{2}. $$
For small swings, $T \approx T_0 = 2\pi\sqrt{L/g}$. Take $L = 1$ m and $g = 9.81$ m/s².

(a) *Code.* Fill in the two `# TODO` lines: compute $T$ with your `simpson_rule` and 200 intervals, and the relative error $(T - T_0)/T$ of the small-angle formula. The code also prints the difference from SciPy's `quad`, which should be below $10^{-14}$. That is far better than Simpson's $O(h^4)$ error estimate suggests. Like the periodic functions in [Chapter 4](04-calculus.html#integration), this integrand is smooth and symmetric about both ends of the interval, so the error terms that set the order cancel. You should find $T \approx 2.010$ s at $10^\circ$ and $T \approx 3.535$ s at $150^\circ$. The small-angle errors at the four angles should be about 0.2%, 3.8%, 15% and 43%.

```{.python .live .exercise}
# Part 3(a): your code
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

(b) *Explain.* Why does the small-angle formula get worse as $\theta_0$ grows? (Look at the integrand when $k$ is small.)

**Part 4. Data-driven: the skier's speed.**

The start cell creates the skier's simulated noisy positions `x_obs`, one every 0.1 s, and the true `speed`. The centered difference with step $h = 0.1k$ s uses the points $k$ places to the left and right. The code below plots the RMS error of the estimated speed against $h$.

(a) *Code.* Fill in the two `# TODO` lines for $k = 1, \ldots, 20$. You should find an RMS error of about 0.14 m/s at $h = 0.1$ s, falling to a smallest value of about 0.035 m/s at $h = 0.5$ s, and rising again for larger $h$.

```{.python .live .exercise}
# Part 4(a): your code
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

(b) *Explain.* Why does the RMS error rise when $h$ is small?

(c) *Explain.* Why does the RMS error rise when $h$ is large?

**Part 5. Theory: correcting the small-angle period.**

In Part 3 the small-angle formula $T_0 = 2\pi\sqrt{L/g}$ was off by 0.2% at $10^\circ$, but by 43% at $150^\circ$. This part finds the correction by hand, with the binomial series of Calculus II:
$$ \frac{1}{\sqrt{1 - u}} = 1 + \frac12u + \frac38u^2 + \cdots, \qquad |u| < 1. $$
You may use, without computing it, $\int_0^{\pi/2}\sin^4\phi\,d\phi = \dfrac{3\pi}{16}$.

Write your answers in a Markdown cell of your notebook; math works between `$` signs.

(a) *By hand.* Use the identity $\sin^2\phi = \tfrac12(1 - \cos 2\phi)$ to show that $\int_0^{\pi/2}\sin^2\phi\,d\phi = \dfrac\pi4$.

(b) *Fill in the missing step.* The argument for the corrected period reads:

1. Put $u = k^2\sin^2\phi$, which is less than 1 because $k < 1$. The binomial series gives
$$ \frac{1}{\sqrt{1 - k^2\sin^2\phi}} = 1 + \frac12k^2\sin^2\phi + \frac38k^4\sin^4\phi + \cdots. $$
2. *(missing step)*
3. Therefore, since $4\sqrt{L/g}\cdot\frac\pi2 = T_0$,
$$ T = T_0\Big(1 + \frac14k^2 + \frac{9}{64}k^4 + \cdots\Big). $$

Write step 2: integrate each term from $0$ to $\pi/2$ using (a) and the integral of $\sin^4\phi$ given above, and multiply by $4\sqrt{L/g}$. (Integrating the series term by term is allowed here; you may take that on trust.)

(c) *By hand.* Using the two correction terms of step 3, compute $T/T_0$ and the relative error $(T - T_0)/T$ of the small-angle formula for $\theta_0 = 45^\circ$ and $\theta_0 = 150^\circ$, with $k = \sin(\theta_0/2)$.

(d) *Explain.* Part 3 printed small-angle errors of about 3.8% at $45^\circ$ and 43% at $150^\circ$. Where is the two-term formula of (c) good?

(e) *Explain.* Why does the two-term formula fall short at $150^\circ$? (Look at the size of $k^2$ and of the terms you dropped.)

**Part 6. AI Acknowledgement.**

State which AI tools you used, what they assisted with, and how you verified the result. If you used none, write "AI Acknowledgement: none."

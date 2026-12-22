---
title: "Assignment 3: Polynomial Interpolation and Its Uses"
---

This assignment goes with Chapter 3, *Interpolation and Least Squares*. It is about interpolation: how to compute it, and two ways science uses it. One is replacing an expensive function by a cheap one. The other is reading between measurements. Do it in a **new notebook of your own**, not in the chapter notebook. [Appendix B.3](I-colab.html#own-notebook) shows how to set it up and name it. Start your notebook with the cell below. It loads the libraries the assignment uses, including `brentq` from [Chapter 2](02-roots.html), so your notebook runs on its own.

```{.python .live .start}
# Start of the notebook: libraries used in this assignment
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
```

For each part, add a heading, copy any starter code and check cell shown with it, and write your answer. Submit your `.ipynb` file in iCollege.

**Part 1. Newton's form.**

This part builds the two functions of [[alg:divided-differences]]. `newton_coefficients` turns the data into the divided differences $c_k = f[x_0, \ldots, x_k]$, one column of the table at a time. `newton_evaluate` evaluates [[eq:newton-form]] by Horner's rule.

(a) *Code.* Complete the two functions by filling in the two `# TODO` lines. The check uses the chapter's by-hand example, whose coefficients are $1$, $2$ and $-\tfrac32$.

```{.python .live .exercise}
# Part 1(a): your code
def newton_coefficients(x, y):
    """Divided differences c_k = f[x_0, ..., x_k] of the data (x, y)."""
    x = np.asarray(x, dtype=float)
    c = np.array(y, dtype=float)
    for k in range(1, len(x)):
        c[k:] = None      # TODO: (c[k:] - c[k-1:-1]) divided by the node differences x[k:] - x[:-k]
    return c

def newton_evaluate(x_nodes, c, x):
    """Evaluate the Newton form with coefficients c at the points x, by Horner's rule."""
    s = np.full(np.shape(x), c[-1], dtype=float)
    for k in range(len(c) - 2, -1, -1):
        s = None          # TODO: one Horner step, s (x - x_k) + c_k
    return s
```

```{.python .live .check}
assert np.allclose(newton_coefficients([0, 1, 2], [1, 3, 2]), [1, 2, -1.5])
nodes = np.array([0.0, 1.0, 2.0, 3.0])
cubic = lambda x: 2 * x**3 - x + 5
xx = np.linspace(-1, 4, 11)
assert np.allclose(newton_evaluate(nodes, newton_coefficients(nodes, cubic(nodes)), xx), cubic(xx)), "4 points must reproduce a cubic"
more = np.array([0.0, 1.0, 2.0, 3.0, 0.5])
assert np.allclose(newton_coefficients(more, np.exp(more))[:4], newton_coefficients(nodes, np.exp(nodes))), "adding a point keeps the old coefficients"
print("All checks passed.")
```

(b) *Explain.* Why does the last check pass?

(c) *Explain.* Say in one sentence what the last check means for a scientist who measures one more point.

**Part 2. Spline error.**

Interpolate $f(x) = \sin x$ on $[0, \pi]$ with a cubic spline on $n + 1$ equally spaced points, for $n = 4, 8, \ldots, 256$, so $h = \pi/n$. The code below prints the observed order from each pair of neighboring rows.

(a) *Code.* Fill in the `# TODO` line, which computes the largest error of the spline on the fine grid `xf`. You should find orders between 4 and 5 for the larger $h$, settling at 4.00 for the smallest ones.

```{.python .live .exercise}
# Part 2(a): your code
xf = np.linspace(0, np.pi, 100001)                  # fine grid for measuring the error
ns = [4, 8, 16, 32, 64, 128, 256]
errors = []
for n in ns:
    nodes = np.linspace(0, np.pi, n + 1)
    spline = CubicSpline(nodes, np.sin(nodes))
    err = None      # TODO: the largest |spline(xf) - sin(xf)|
    errors.append(err)

errors = np.array(errors)
print("   h          error    observed order")
for i, n in enumerate(ns):
    order = "" if i == 0 else f"{np.log2(errors[i - 1] / errors[i]):8.2f}"
    print(f"pi/{n:<4d} {errors[i]:12.3e}   {order}")
```

(b) *Explain.* Once the order has settled at 4, by about what factor does the error shrink each time $h$ is halved?

**Part 3. Model-driven: replacing an expensive function.**

Finding the position of a planet or comet in its orbit requires the eccentric anomaly $E$, the solution of Kepler's equation $E - e\sin E = M$ (see Problem 1 of [Chapter 2](02-roots.html#practice)). Each value costs a root-finding loop. A program that needs millions of values can instead solve the equation at a few nodes once, and evaluate the interpolating polynomial afterward. The code below does this on $[0, \pi]$ with $e = 0.2$, for degrees $n = 4, 8, \ldots, 40$. It compares two kinds of nodes: Chebyshev nodes [[eq:chebyshev]] moved from $[-1, 1]$ to $[0, \pi]$, and equally spaced nodes.

(a) *Code.* Fill in the two `# TODO` lines. You should find that the Chebyshev error falls to about $10^{-15}$ by $n = 32$, while the error with equal spacing is never below about $10^{-10}$ and grows again for the highest degrees.

```{.python .live .exercise}
# Part 3(a): your code
ecc = 0.2                                        # eccentricity of the orbit

def eccentric_anomaly(M):
    """Solve Kepler's equation E - ecc sin E = M by Newton's method (Chapter 2), for an array of M."""
    E = np.array(M, dtype=float)
    for _ in range(50):
        E = E - (E - ecc * np.sin(E) - M) / (1 - ecc * np.cos(E))
    return E

M_fine = np.linspace(0, np.pi, 20001)
E_fine = eccentric_anomaly(M_fine)

print("  n    Chebyshev     equally spaced")
for n in [4, 8, 12, 16, 20, 24, 28, 32, 36, 40]:
    i = np.arange(n + 1)
    cheb = None      # TODO: the n + 1 Chebyshev points, moved from [-1, 1] to [0, pi] by x -> pi/2 + (pi/2) x
    equal = np.linspace(0, np.pi, n + 1)
    row = []
    for nodes in [cheb, equal]:
        c = newton_coefficients(nodes, eccentric_anomaly(nodes))
        row.append(None)   # TODO: the largest |p(M) - E(M)| on M_fine, using newton_evaluate
    print(f"{n:3d}   {row[0]:10.2e}   {row[1]:10.2e}")
```

(b) *Run.* What is the smallest degree in the table that gives 9 correct digits with each kind of node?

(c) *Explain.* Why do the equally spaced nodes stop improving?

**Part 4. Data-driven: reading between measurements.**

A chromatograph records a detector signal as a compound passes through it, and the width of the peak at half its height measures how well the instrument separates compounds. The code below simulates readings every minute for 12 minutes. It also simulates 12 readings at the half minutes, which are kept back to check the interpolants. (The data are simulated; in practice the true curve is unknown.)

(a) *Code.* Fill in the four `# TODO` lines. They compute the polynomial of degree 12 through all 13 readings, the cubic spline through them, and the two times where the spline crosses half the maximum, $0.5$. Find the two times with `brentq` on the brackets given. You should find an RMS error on the kept-back readings of about 0.78 for the polynomial (its largest miss is about 1.9) and only about 0.01 for the spline. The width should be about 2.13 minutes; the simulation's true width is 2.12.

```{.python .live .exercise}
# Part 4(a): your code
rng = np.random.default_rng(3)
peak = lambda t: np.exp(-0.5 * ((t - 6) / 0.9)**2)                  # the true signal (unknown in practice)
t = np.arange(0, 12.5, 1.0)                                          # readings every minute
s = peak(t) + rng.normal(0, 0.002, t.size)
t_check = np.arange(0.5, 12, 1.0)                                    # readings kept back for checking
s_check = peak(t_check) + rng.normal(0, 0.002, t_check.size)

c = newton_coefficients(t, s)
global_poly = None      # TODO: the degree-12 polynomial at t_check, using newton_evaluate
spline = None           # TODO: the cubic spline through (t, s)
rms = lambda e: np.sqrt(np.mean(e**2))
print(f"one polynomial of degree 12: RMS error {rms(global_poly - s_check):.3f}, largest {np.max(np.abs(global_poly - s_check)):.3f}")
print(f"cubic spline:                RMS error {rms(spline(t_check) - s_check):.4f}")

left = None             # TODO: where spline = 0.5, by brentq on [3, 6]
right = None            # TODO: where spline = 0.5, by brentq on [6, 9]
print(f"half maximum at {left:.3f} and {right:.3f} min: width {right - left:.3f} min")

tt = np.linspace(0, 12, 1201)
plt.figure()
plt.plot(tt, newton_evaluate(t, c, tt), label="one polynomial, degree 12")
plt.plot(tt, spline(tt), label="cubic spline")
plt.plot(t, s, "ko", label="readings used"); plt.plot(t_check, s_check, "rx", label="readings kept back")
plt.ylim(-0.6, 1.4); plt.xlabel("time (min)"); plt.ylabel("detector signal"); plt.legend(); plt.tight_layout(); plt.show()
```

(b) *Explain.* Look at the plot. Where does the polynomial go wrong?

(c) *Explain.* Which theorem or figure in Chapter 3 predicts what you found in (b)?

**Part 5. Theory: divided differences and derivatives.**

This part links divided differences to derivatives. Take the nodes $0$, $0.5$ and $1$, and $f(x) = e^x$, with $e^{0.5} \approx 1.64872$ and $e \approx 2.71828$.

Write your answers in a Markdown cell of your notebook; math works between `$` signs.

(a) *By hand.* Compute the divided-difference table [[eq:divided-differences]]: $f[0, 0.5]$, $f[0.5, 1]$ and $f[0, 0.5, 1]$.

(b) *Fill in the missing step.* Let $x_0 < x_1 < x_2$, let $f$ be twice continuously differentiable on $[x_0, x_2]$, and let $p$ be the polynomial of degree at most 2 that interpolates $f$ at the three nodes. Its Newton form [[eq:newton-form]] is $p(x) = c_0 + c_1(x - x_0) + c_2(x - x_0)(x - x_1)$ with $c_2 = f[x_0, x_1, x_2]$. The argument that $f[x_0, x_1, x_2] = f''(\xi)/2$ for some $\xi$ in $[x_0, x_2]$ reads:

1. Differentiating twice, $p''(x) = 2c_2 = 2f[x_0, x_1, x_2]$ for every $x$.
2. Let $g = f - p$. Then $g$ is zero at $x_0$, $x_1$ and $x_2$. By Rolle's theorem on $[x_0, x_1]$ and on $[x_1, x_2]$, there are points $\eta_1 < x_1 < \eta_2$ with $g'(\eta_1) = g'(\eta_2) = 0$.
3. *(missing step)*
4. Therefore $f''(\xi) = p''(\xi) = 2f[x_0, x_1, x_2]$, which is the claim.

Write step 3: apply Rolle's theorem once more, and say to which function and on which interval.

(c) *By hand.* For the example in (a), solve $f''(\xi)/2 = f[0, 0.5, 1]$ for $\xi$.

(d) *Explain.* Is the $\xi$ from (c) in the interval that (b) promises?

**Part 6. AI Acknowledgement.**

State which AI tools you used, what they assisted with, and how you verified the result. If you used none, write "AI Acknowledgement: none."

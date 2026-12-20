---
title: "Assignment 3: Interpolation and Least Squares"
---

This assignment goes with Chapter 3, *Interpolation and Least Squares*. Do it in a **new notebook of your own**, not in the chapter notebook. [Appendix B.3](I-colab.html#own-notebook) shows how to set it up and name it. Start your notebook with the cell below. It loads the libraries and the parts of [Chapter 3](03-fitting.html) that the assignment uses, so your notebook runs on its own.

```{.python .live .start}
# Start of the notebook: libraries and code from Chapter 3
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline, BarycentricInterpolator
```

For each part, add a heading, copy any starter code and check cell shown with it, and write your answer. Submit your `.ipynb` file in iCollege.

**Part 1. General least squares.** Complete `fit(x, y, basis)`, where `basis` is a list of functions. The starter code builds the matrix $A$ whose columns are `basis[j](x)`. Fill in the two `# TODO` lines: solve the least-squares problem with `np.linalg.lstsq`, then compute the residuals $\mathbf r = \mathbf y - A\mathbf c$.

```{.python .live .exercise}
def fit(x, y, basis):
    """Least-squares fit of y by a combination of basis functions. Returns (coefficients, residuals)."""
    A = np.column_stack([b(x) for b in basis])      # one column per basis function
    c = None      # TODO: solve min ||y - A c|| with np.linalg.lstsq(A, y, rcond=None)[0]
    r = None      # TODO: the residuals y - A c
    return c, r
```

```{.python .live .check}
xt = np.linspace(0, 4, 40)
cf, rs = fit(xt, 3 * np.sin(xt) - 2 * xt + 1, [np.ones_like, lambda x: x, np.sin])
assert np.allclose(cf, [1, -2, 3]), cf
assert np.max(np.abs(rs)) < 1e-12
yt = xt**2 + np.cos(5 * xt)
cf, rs = fit(xt, yt, [np.ones_like, lambda x: x])
assert abs(rs.sum()) < 1e-10 and abs(rs @ xt) < 1e-10, "residuals should be orthogonal to the basis"
print("All checks passed.")
```

**Part 2. Spline error.** Interpolate $f(x) = \sin x$ on $[0, \pi]$ with a cubic spline on $n + 1$ equally spaced points, for $n = 4, 8, \ldots, 256$, so $h = \pi/n$. Fill in the `# TODO` line, which computes the largest error of the spline on the fine grid `xf`. The code then prints the observed order from each pair of neighboring rows. You should find orders between 4 and 5 for the larger $h$, settling at 4.00 for the smallest ones.

Once the order has settled at 4, by about what factor does the error shrink each time $h$ is halved?

```{.python .live .exercise}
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

**Part 3. Model-driven: seasonal data.** The code below simulates four years of monthly temperatures. The model is a mean, a linear trend, and a yearly cycle:
$$ T(t) \approx c_0 + c_1 t + c_2\sin(2\pi t) + c_3\cos(2\pi t), \qquad t \text{ in years}. $$
Fill in the `# TODO` lines: the two missing basis functions, and the call to your `fit`. The code then prints the trend and the size of the cycle, $\sqrt{c_2^2 + c_3^2}$, and plots the residuals. You should find a trend near 0.34 °C per year and a cycle of size near 7.7 °C. (The simulation used 0.3 and 8, plus noise. A trend of 0.3 °C per year is about 15 times real warming, exaggerated so that four years of data can show it.)

Look at the residual plot. Do the residuals look like pure noise, or is a pattern left?

```{.python .live .exercise}
t = np.arange(48) / 12                          # years
temp = 15 + 0.3 * t + 8 * np.sin(2 * np.pi * (t - 0.3)) + np.random.default_rng(7).normal(0, 1, 48)

basis = [np.ones_like,
         lambda x: x,
         None,      # TODO: sin(2 pi x)
         None]      # TODO: cos(2 pi x)
c, r = None, None   # TODO: fit the model to (t, temp) with your fit

print(f"mean at t = 0: {c[0]:.2f} C,  trend: {c[1]:.3f} C per year,  cycle size: {np.hypot(c[2], c[3]):.2f} C")
plt.figure()
plt.stem(t, r); plt.xlabel("t (years)"); plt.ylabel("residual (C)"); plt.tight_layout(); plt.show()
```

**Part 4. Data-driven: predict the fourth year.** Use only the first three years of Part 3 to build each model, and measure its RMS error on the fourth year, which it has not seen. Fill in the two `# TODO` lines for the polynomials of degree 1 to 8. The last lines do the same for the seasonal model of Part 3. You should find that the best polynomial (degree 1) has an RMS error near 5.6 °C, that high degrees are far worse, and that the seasonal model's error is near 1.2 °C.

Why does the seasonal model predict the fourth year so much better than every polynomial?

```{.python .live .exercise}
train = t < 3                                   # first three years; ~train is the fourth year
rms = lambda e: np.sqrt(np.mean(e**2))

print("degree   RMS error on year 4")
for degree in range(1, 9):
    coeffs = None       # TODO: np.polyfit on the training years only
    pred = None         # TODO: np.polyval of coeffs at t[~train]
    print(f"{degree:4d}   {rms(pred - temp[~train]):10.2f}")

c3, _ = fit(t[train], temp[train], basis)
pred = np.column_stack([b(t[~train]) for b in basis]) @ c3
print(f"seasonal model: {rms(pred - temp[~train]):.2f}")
```

**Part 5. Theory.** This part links divided differences to derivatives. Take the nodes $0$, $0.5$ and $1$, and $f(x) = e^x$, with $e^{0.5} \approx 1.64872$ and $e \approx 2.71828$.

(a) Compute the divided-difference table [[eq:divided-differences]] by hand: $f[0, 0.5]$, $f[0.5, 1]$ and $f[0, 0.5, 1]$.

(b) Let $x_0 < x_1 < x_2$, and let $f$ be twice continuously differentiable on $[x_0, x_2]$. Prove that
$$ f[x_0, x_1, x_2] = \frac{f''(\xi)}{2} \quad \text{for some } \xi \text{ in } [x_0, x_2]. $$
*Hint.* Let $p$ be the polynomial of degree at most 2 that interpolates $f$ at the three nodes. Its Newton form [[eq:newton-form]] is $p(x) = c_0 + c_1(x - x_0) + c_2(x - x_0)(x - x_1)$ with $c_2 = f[x_0, x_1, x_2]$, so $p''(x) = 2f[x_0, x_1, x_2]$ for every $x$. Now apply Rolle's theorem to $g = f - p$, which is zero at the three nodes.

(c) For the example in (a), solve $f''(\xi)/2 = f[0, 0.5, 1]$ for $\xi$. Is it in the interval that (b) promises?

Write your answer in a Markdown cell of your notebook; math works between `$` signs.

**Part 6. AI Acknowledgement.** State which AI tools you used, what they assisted with, and how you verified the result. If you used none, write "AI Acknowledgement: none."

from common import *
from math import factorial
# Mean value theorem picture
f = lambda x: x**3 - x
fig, ax = panels(1, w=5.6, h=3.4)
x = np.linspace(-0.2, 2.15, 300); xi = 2 / np.sqrt(3)
ax.plot(x, f(x), color=BLUE, lw=2, label="$f(x) = x^3 - x$")
ax.plot([0, 2], [f(0), f(2)], "--", color=INK, lw=1.6, label="chord, slope 3")
tt = np.linspace(xi - 0.75, xi + 0.75, 2)
ax.plot(tt, f(xi) + 3 * (tt - xi), color=ORANGE, lw=2, label=r"tangent at $\xi$, slope 3")
ax.plot([0, 2], [f(0), f(2)], "o", color=INK, ms=7, mec="white", mew=1.5, zorder=5)
ax.plot([xi], [f(xi)], "o", color=ORANGE, ms=8, mec="white", mew=1.5, zorder=5)
ax.annotate(r"$\xi \approx 1.155$", (xi, f(xi)), (xi + 0.15, f(xi) - 1.4), color=INK, fontsize=10,
            arrowprops=dict(arrowstyle="-", color=MUTED, lw=1))
ax.set_xlabel("$x$"); ax.set_ylabel("$f(x)$"); ax.legend(loc="upper left", frameon=False)
save("mvt")

# Taylor polynomials of cos, animated
fig, ax = panels(1, w=6.2, h=3.6)
x = np.linspace(-3 * np.pi, 3 * np.pi, 600)
ax.plot(x, np.cos(x), color=INK, lw=2.4, label=r"$\cos x$")
ax.set_ylim(-2.2, 2.2); ax.set_xlim(x[0], x[-1]); ax.axhline(0, color=LINE, lw=1)
ax.set_xticks(np.arange(-3, 4) * np.pi); ax.set_xticklabels([r"$-3\pi$", r"$-2\pi$", r"$-\pi$", "0", r"$\pi$", r"$2\pi$", r"$3\pi$"])
ax.set_xlabel("$x$")
A = Anim("taylor", fig)
for n in range(0, 13, 2):
    p = sum((-1)**k * x**(2*k) / factorial(2*k) for k in range(n // 2 + 1))
    good = np.abs(p - np.cos(x)) < 0.01
    w = x[good & (np.abs(x) < 10)]
    k = A.step(f"Degree {n}: the polynomial is within 0.01 of $\\cos x$ in the shaded band, $|x| < {w.max():.2f}$." if n else
               "Degree 0: the constant $1$ matches $\\cos x$ only at $x = 0$.")
    line, = ax.plot(x, np.clip(p, -5, 5), color=BLUE, lw=2)
    A.show(line)
    if n:
        band = ax.axvspan(-w.max(), w.max(), color=BLUE, alpha=0.08, lw=0)
        A.show(band)
    lab = ax.text(0.02, 0.95, f"degree {n}", transform=ax.transAxes, color=INK, fontsize=11, va="top")
    A.show(lab)
from matplotlib.lines import Line2D
ax.legend(handles=[Line2D([], [], color=INK, lw=2.4, label=r"$\cos x$"), Line2D([], [], color=BLUE, lw=2, label="Taylor polynomial about 0")], loc="lower left", frameon=False)
A.save()

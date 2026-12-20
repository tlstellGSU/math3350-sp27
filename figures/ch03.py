from common import *
from scipy.interpolate import CubicSpline, lagrange as L
rng = np.random.default_rng(5)
fig, ax = panels(2, h=2.7, sharey=True); x = np.linspace(0, 8, 9); y = 1 + .5 * x + rng.normal(0, .5, 9); xx = np.linspace(0, 8, 400)
ax[0].plot(xx, CubicSpline(x, y)(xx), color=BLUE); ax[1].plot(xx, np.polyval(np.polyfit(x, y, 1), xx), color=BLUE)
for A, t in zip(ax, ("interpolation", "fitting")): A.plot(x, y, "o", color=INK); A.set_title(t, fontsize=10); A.set_xlabel("$x$")
save("interp-vs-fit")

fig, ax = panels(2, h=3); xn = np.arange(4.); yn = np.array([1, 3, 2, 2.5]); xx = np.linspace(-.1, 3.1, 300); tot = 0
for i, col in enumerate((BLUE, ORANGE, AQUA, VIOLET)):
    l = np.prod([(xx - xn[j]) / (xn[i] - xn[j]) for j in range(4) if j != i], axis=0); ax[0].plot(xx, l, color=col, label=f"$\\ell_{i}$"); ax[0].plot(i, 1, "o", color=col, ms=7, mec="w"); ax[1].plot(xx, yn[i] * l, color=col, lw=1, alpha=.8); tot = tot + yn[i] * l
ax[0].plot(xn, 0 * xn, "o", color=INK, ms=4); ax[0].axhline(0, color=MUTED, lw=.8); ax[0].legend(ncol=4, loc="lower center", fontsize=9, bbox_to_anchor=(.5, 1)); ax[1].plot(xx, tot, color=INK, lw=2.4, label="$p(x)=\\sum y_i\\,\\ell_i(x)$"); ax[1].plot(xn, yn, "o", color=INK, ms=7); ax[1].axhline(0, color=MUTED, lw=.8); ax[1].legend(loc="lower center", bbox_to_anchor=(.5, 1))
for A in ax: A.set_xlabel("$x$")
save("lagrange")

fig, ax = panels(1, w=6.6, h=2.8); xx = np.linspace(-1, 1, 2000)
for pts, n, col in ((np.linspace(-1, 1, 11), "equally spaced", ORANGE), (np.cos((2 * np.arange(11) + 1) * np.pi / 22), "Chebyshev", BLUE)): ax.plot(xx, np.prod([xx - q for q in pts], axis=0), color=col, label=n); ax.plot(pts, 0 * pts, "o", color=col, ms=5, mec="w")
ax.set_xlabel("$x$"); ax.set_ylabel("$\\prod_i (x - x_i)$"); ax.legend(loc="lower center"); save("node-polynomial")

fig, ax = panels(2, h=3); xs = np.array([0, 1, 2.5, 3.5, 5.]); ys = np.array([0, 2, 1, 1.6, 3.]); s = CubicSpline(xs, ys, bc_type="natural"); xx = np.linspace(0, 5, 400)
ax[0].plot(xs, ys, color=MUTED, lw=1.4, label="straight lines"); ax[0].plot(xx, s(xx), color=BLUE, label="cubic spline"); ax[0].plot(xs, ys, "o", color=INK); ax[0].legend()
for i, col in enumerate((BLUE, ORANGE, AQUA, VIOLET)):
    f = lambda z: np.polyval(s.c[:, i], z - xs[i]); o = np.linspace(xs[i] - .9, xs[i + 1] + .9, 100); ax[1].plot(o, f(o), "--", color=col, lw=1, alpha=.7); o = np.linspace(xs[i], xs[i + 1], 60); ax[1].plot(o, f(o), color=col, lw=2.6)
ax[1].plot(xs, ys, "o", color=INK); ax[1].set_ylim(-1, 4); ax[1].set_xlim(-.3, 5.3)
for A in ax: A.set_xlabel("$x$")
save("spline")

fig, ax = panels(2, w=8, h=3.4); x = np.array([.5, 1.4, 2.6, 3.6, 4.6]); y = np.array([1.1, 2.4, 1.9, 3.7, 3.3]); c = np.polyfit(x, y, 1); A = ax[0]
for a, b in zip(x, y): r = b - np.polyval(c, a); A.add_patch(plt.Rectangle((a, min(b, b - r)), abs(r), abs(r), fc=ORANGE, alpha=.25)); A.plot([a, a], [b, b - r], color=ORANGE)
A.plot([0, 5.3], np.polyval(c, [0, 5.3]), color=BLUE); A.plot(x, y, "o", color=INK); A.set_aspect("equal"); A.set_xlim(0, 5.6); A.set_ylim(0, 4.6); A.set_xlabel("$x$"); A.set_ylabel("$y$")
A = ax[1]; clean(A); A.add_patch(plt.Polygon([[0, 0], [5, .3], [6.6, 2.2], [1.6, 1.9]], fc=BLUE, alpha=.13)); o, pr, yy = (1.6, .8), (4.6, 1.3), (4.6, 3.8)
arrow(A, o, pr, BLUE, 2.2); arrow(A, o, yy, INK, 2.2); arrow(A, pr, yy, ORANGE, 2.2); A.plot([4.3, 4.3, 4.6], [1.25, 1.6, 1.65], color=MUTED, lw=1); A.text(2.7, 2.6, "$\\mathbf{y}$", fontsize=14); A.text(3.2, .65, "$A\\mathbf{c}$", fontsize=13); A.text(4.75, 2.6, "$\\mathbf{r} = \\mathbf{y} - A\\mathbf{c}$", fontsize=12); A.text(5.1, .6, "columns of $A$", fontsize=9.5); A.set_xlim(0, 7.2); A.set_ylim(-.2, 4.2); save("least-squares")

fig, ax = panels(1); f = lambda x: np.sin(2 * x); x = np.linspace(-1, 1, 15); z = np.linspace(-.95, .95, 60); D = range(0, 12); tr = np.zeros(12); te = np.zeros(12)
for _ in range(400):
    y = f(x) + rng.normal(0, .25, 15); w = f(z) + rng.normal(0, .25, 60)
    for d in D: p = np.polynomial.Polynomial.fit(x, y, d); tr[d] += np.mean((p(x) - y)**2); te[d] += np.mean((p(z) - w)**2)
ax.semilogy(D, np.sqrt(tr / 400), "o-", color=BLUE, label="points used in the fit"); ax.semilogy(D, np.sqrt(te / 400), "o-", color=ORANGE, label="new points"); ax.axhline(.25, ls="--", color=MUTED, lw=1.3); ax.text(11.1, .262, "noise level", ha="right", fontsize=9)
ax.set_xlabel("degree"); ax.set_ylabel("RMS error (simulated)"); ax.legend(); save("overfitting")

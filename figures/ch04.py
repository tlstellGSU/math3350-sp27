from common import *
from scipy.integrate import quad, trapezoid
fig, ax = panels(1, w=5.8, h=3.4); f = lambda x: np.sin(x) + .15 * x; x = np.linspace(.2, 2.6, 200); a, h = 1.3, .8; ax.plot(x, f(x), color=INK, lw=2.4)
for p, q, col, l in ((a, a + h, ORANGE, "forward"), (a - h, a, AQUA, "backward"), (a - h, a + h, BLUE, "centered")):
    s = (f(q) - f(p)) / (q - p); t = np.array([p - .25, q + .25]); ax.plot(t, f(p) + s * (t - p), color=col, lw=1.7, label=l)
d = np.cos(a) + .15; t = np.array([a - .9, a + .9]); ax.plot(t, f(a) + d * (t - a), "--", color=MUTED, lw=1.4, label="true tangent"); ax.plot([a - h, a, a + h], f(np.array([a - h, a, a + h])), "o", color=INK, ms=7, mec="w"); ax.set_xticks([a - h, a, a + h]); ax.set_xticklabels(["$x-h$", "$x$", "$x+h$"]); ax.set_yticks([]); ax.legend(fontsize=9, loc="lower right"); save("differences")

fig, ax = panels(1); h = np.logspace(-11, 0, 200); u = 1.1e-16; T = h**2 / 6 * np.cos(1); R = u * np.sin(1) / h; hs = np.logspace(-11, 0, 70)
ax.loglog(hs, np.maximum(abs((np.sin(1 + hs) - np.sin(1 - hs)) / (2 * hs) - np.cos(1)), 1e-16), ".", color=MUTED, label="measured"); ax.loglog(h, T, color=BLUE, label="truncation $\\frac{h^2}{6}|f'''|$"); ax.loglog(h, R, color=ORANGE, label="rounding $u|f|/h$"); ax.loglog(h, T + R, color=INK, lw=1.4, label="sum"); ax.set_ylim(1e-14, 1e0); ax.set_xlabel("$h$"); ax.set_ylabel("error"); ax.legend(fontsize=9, loc="upper center"); save("step-tradeoff")

fig, ax = panels(4, w=8.8, h=2.5, sharey=True); f = lambda x: 1 + x + .8 * np.sin(2.4 * x); xx = np.linspace(0, 2, 300)
for k, (A, t) in enumerate(zip(ax, ("left endpoint", "midpoint", "trapezoid", "Simpson"))):
    for i in range(2):
        a = float(i)
        if k < 2: v = f(a + .5 * k); A.fill([a, a, a + 1, a + 1], [0, v, v, 0], fc=BLUE, alpha=.2, ec=BLUE); A.plot(a + .5 * k, v, "o", color=ORANGE, ms=7, mec="w")
        if k == 2: A.fill([a, a, a + 1, a + 1], [0, f(a), f(a + 1), 0], fc=BLUE, alpha=.2, ec=BLUE)
    n = np.arange(3.)
    if k == 3: A.fill_between(xx, np.polyval(np.polyfit(n, f(n), 2), xx), color=BLUE, alpha=.2); A.plot(xx, np.polyval(np.polyfit(n, f(n), 2), xx), color=BLUE, lw=1.3)
    if k > 1: A.plot(n, f(n), "o", color=ORANGE, ms=7, mec="w")
    A.plot(xx, f(xx), color=INK); A.set_title(t, fontsize=10); A.set_ylim(0, 3.6); A.set_xticks([0, 1, 2]); A.set_xlabel("$x$")
save("rules")

fig, ax = panels(1); K = 7; R = np.zeros((K, K)); g = np.sin
for k in range(K):
    n = 2**k; z = np.linspace(0, np.pi, n + 1); R[k, 0] = np.pi / n * (g(z).sum() - (g(0) + g(np.pi)) / 2)
    for j in range(1, k + 1): R[k, j] = R[k, j-1] + (R[k, j-1] - R[k-1, j-1]) / (4**j - 1)
for j, col in zip(range(4), (BLUE, ORANGE, AQUA, VIOLET)): k = np.arange(j, K); ax.loglog(2.0**k, np.maximum(abs(R[k, j] - 2), 1e-16), "o-", color=col, label=["trapezoid, order 2", "Simpson, order 4", "$j=2$, order 6", "$j=3$, order 8"][j])
ax.set_xlabel("intervals"); ax.set_ylabel("error"); ax.set_xscale("log", base=2); ax.legend(fontsize=9); save("romberg")

fig, ax = panels(1, w=6, h=2.5)
for n in range(2, 7): x, w = np.polynomial.legendre.leggauss(n); ax.scatter(x, 0 * x + n, s=260 * w, color=BLUE, ec="w")
ax.set_yticks(range(2, 7)); ax.set_ylabel("points"); ax.set_xlabel("$x$"); ax.set_xlim(-1.08, 1.08); ax.set_ylim(1.4, 6.6); ax.invert_yaxis(); save("gauss")

fig, ax = panels(1, w=6.6, h=3.2); f = lambda x: 1 / (1e-3 + (x - .35)**2) / 400 + np.sin(3 * x); P = set(); LOG = []
def S(a, b): P.update((a, b, (a + b) / 2)); return (b - a) / 6 * (f(a) + 4 * f((a + b) / 2) + f(b))
def Q(a, b, d, depth=0):
    m = (a + b) / 2; s1, s2 = S(a, b), S(a, m) + S(m, b); ok = abs(s2 - s1) < 15 * d; LOG.append((a, b, depth, ok, len(P)))
    return s2 + (s2 - s1) / 15 if ok else Q(a, m, d / 2, depth + 1) + Q(m, b, d / 2, depth + 1)
v = Q(0., 2., 1e-4); assert abs(v - quad(f, 0, 2, points=[.35])[0]) < 1e-4
x = np.linspace(0, 2, 2000); ax.plot(x, f(x), color=BLUE); ax.set_ylim(-2.75, 3.6); ax.set_xlim(-.02, 2.02); ax.set_xlabel("$x$"); ax.set_yticks([-1, 0, 1, 2, 3])
A = Anim("adaptive", fig); D = max(L[2] for L in LOG)
for k in range(D + 1):
    here = [L for L in LOG if L[2] == k]; acc = sum(L[3] for L in here); done = sum(1 for L in LOG if L[2] <= k and L[3])
    A.step(f"Level {k}: {len(here)} interval{'s' if len(here) > 1 else ''} of width {2 / 2**k:g} tested. {acc} pass{'es' if acc == 1 else ''} the error test and {'are' if acc != 1 else 'is'} accepted; {len(here) - acc} fail{'s' if len(here) - acc == 1 else ''} and {'are' if len(here) - acc != 1 else 'is'} split in half." if k < D else
           f"Level {k}: the last {len(here)} intervals pass. In all, {len(P)} function evaluations, crowded around the peak at $x = 0.35$, give the integral to within $10^{{-4}}$.")
    for (a_, b_, d_, ok, _) in here:
        A.show(ax.plot([a_, b_], [-2.1, -2.1], color=AQUA if ok else ORANGE, lw=7, solid_capstyle="butt"), keep=False)
        if ok: A.show(ax.plot([a_, b_], [-1.6, -1.6], color=AQUA, lw=7, solid_capstyle="butt"), keep=True)
        A.show(ax.plot([a_, a_], [-2.3, -1.45], color=MUTED, lw=.7), ax.plot([b_, b_], [-2.3, -1.45], color=MUTED, lw=.7), keep=False)
A.show(ax.plot(sorted(P), [-2.55] * len(P), "|", color=INK, ms=8, mew=1), ax.text(2.02, -2.45, "evaluations", ha="right", va="bottom", fontsize=8.5, color=INK))
ax.text(2.02, -1.5, "accepted", ha="right", va="bottom", fontsize=8.5, color=INK); ax.text(2.02, -2.0, "tested at this level", ha="right", va="bottom", fontsize=8.5, color=INK)
ax.plot([], [], color=AQUA, lw=7, label="passes the test"); ax.plot([], [], color=ORANGE, lw=7, label="fails: split"); ax.legend(loc="upper right", fontsize=8.5, frameon=False)
A.save()
print("adaptive levels", D, "evaluations", len(P), [(k, sum(1 for L in LOG if L[2] == k), sum(1 for L in LOG if L[2] == k and L[3])) for k in range(D + 1)])

# Trapezoid refinement on sin over [0, pi]: the first column of the Romberg table
fig, ax = panels(1, w=6.2, h=3.4); A = Anim("trapezoid-refine", fig)
x = np.linspace(0, np.pi, 300); ax.plot(x, np.sin(x), color=BLUE, lw=2, label=r"$\sin x$", zorder=4)
ax.set_xlim(-.05, np.pi + .05); ax.set_ylim(0, 1.15); ax.set_xlabel("$x$"); ax.legend(loc="upper right", fontsize=9, frameon=False)
prev = None
for k in range(5):
    n = 2**k; t = np.linspace(0, np.pi, n + 1); T = np.pi / n * (np.sin(t).sum() - (np.sin(t[0]) + np.sin(t[-1])) / 2); err = 2 - T
    cap = f"$n = {n}$: $T_{{{n}}} = {T:.6f}$, error {err:.1e}" + ("." if prev is None or prev == 0 else f", which is {prev / err:.2f} times smaller than before." if k > 1 else ".")
    if k == 0: cap = "$n = 1$: one trapezoid through $(0, 0)$ and $(\\pi, 0)$ has area $0$, an error of $2$. Both ends of $\\sin x$ are zero."
    if k == 1: cap = f"$n = 2$: $T_2 = \\pi/2 \\approx {T:.6f}$, error {err:.3f}. Halving $h$ reuses the old points and adds the new midpoints."
    if k == 4: cap += " Since the error shrinks by 4 when $h$ halves, Richardson extrapolation can remove it, which is Romberg's idea."
    A.step(cap)
    A.show(ax.fill_between(t, np.sin(t), color=ORANGE, alpha=.18, lw=0), ax.plot(t, np.sin(t), "-o", color=ORANGE, lw=1.4, ms=5, mec="w"),
           *[ax.plot([ti, ti], [0, np.sin(ti)], color=ORANGE, lw=.8, alpha=.6) for ti in t[1:-1]])
    prev = err
A.save()

fig, ax = panels(1, w=6.2, h=2.8); t = np.array([0, 2, 5, 7, 11, 15, 18, 24, 30]); w = np.array([120, 180, 210, 260, 240, 300, 220, 190, 110]); ax.fill_between(t, w, color=BLUE, alpha=.18); ax.vlines(t, 0, w, color="w", lw=1.5); ax.plot(t, w, "o-", color=BLUE)
m = trapezoid(w, t) / 30; ax.axhline(m, ls="--", color=MUTED, lw=1.5); ax.text(29.8, m + 6, f"average over time: {m:.0f} W", ha="right", fontsize=9); ax.set_ylim(0, 330); ax.set_xlabel("time (min)"); ax.set_ylabel("power (W)"); save("energy")

fig, ax = panels(2, w=8, h=3.4); r = np.random.default_rng(3); p = r.random((800, 2)); i = (p**2).sum(1) < 1; ax[0].plot(*p[i].T, ".", color=BLUE, ms=4); ax[0].plot(*p[~i].T, ".", color=ORANGE, ms=4); t = np.linspace(0, np.pi / 2, 100); ax[0].plot(np.cos(t), np.sin(t), color=INK); ax[0].set_aspect("equal"); ax[0].set_title(f"{i.sum()} of 800 inside: $\\pi \\approx {4*i.mean():.3f}$", fontsize=10)
N = np.unique(np.logspace(1, 5, 60).astype(int))
for k in range(10): c = np.cumsum((r.random((10**5, 2))**2).sum(1) < 1); ax[1].loglog(N, np.maximum(abs(4 * c[N - 1] / N - np.pi), 1e-6), color=BLUE, lw=.8, alpha=.6, label="ten runs" if k == 0 else None)
ax[1].loglog(N, 4 * np.sqrt(np.pi / 4 * (1 - np.pi / 4) / N), "--", color=INK, label="standard error"); ax[1].set_ylim(1e-5, 3); ax[1].set_xlabel("$N$"); ax[1].set_ylabel("error"); ax[1].legend(fontsize=9, loc="lower left"); save("monte-carlo")

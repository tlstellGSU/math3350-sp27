from common import *
from scipy.optimize import least_squares
fig, ax = panels(3, w=8.6, h=2.8); g = np.linspace(-1.5, 1.5, 150); X, Y = np.meshgrid(g, g)
for A, Z, t in zip(ax, (X**2 + .5 * Y**2, -X**2 - .5 * Y**2, X**2 - .7 * Y**2), ("minimum: $\\lambda$ = 2, 1", "maximum: $\\lambda$ = −2, −1", "saddle: $\\lambda$ = 2, −1.4")): A.contourf(X, Y, Z, 14, cmap="viridis"); A.plot(0, 0, "o", color=ORANGE, ms=8, mec="w"); A.set_aspect("equal"); A.set_xticks([]); A.set_yticks([]); A.set_title(t, fontsize=10)
save("critical-points")

f = lambda x: (x - 2)**2; w = (5**.5 - 1) / 2; a, b = 0., 5.; c, d = b - w * (b - a), a + w * (b - a); new = (c, d)
fig, (tx, ax) = plt.subplots(2, 1, figsize=(6.4, 4.6), sharex=True, gridspec_kw={"height_ratios": [1.3, 1.6]}); An = Anim("golden", fig)
xx = np.linspace(-.1, 5.1, 300); tx.plot(xx, f(xx), color=BLUE, label="$f(x) = (x - 2)^2$"); tx.set_ylim(-.4, 9.5); tx.set_ylabel("$f(x)$"); tx.legend(loc="upper right", fontsize=9, frameon=False)
ax.axvline(2, ls="--", color=MUTED, lw=1.2); ax.text(2.04, -.62, "minimum", fontsize=9, va="center"); ax.set_ylim(5.6, -.95); ax.set_xlabel("$x$"); ax.set_ylabel("step"); ax.set_yticks(range(6)); ax.set_yticklabels(range(1, 7))
for k in range(6):
    print(f"golden {a:.3f} {b:.3f} {c:.3f} {d:.3f} {f(c):.3f} {f(d):.3f}")
    keep_left = f(c) < f(d)
    cap = (f"Step {k + 1}: the bracket is $[{a:.3f}, {b:.3f}]$. " + ("Two interior points are evaluated: " if k == 0 else "One new point is evaluated (orange). ")
           + f"$f({c:.3f}) = {f(c):.3f}$ and $f({d:.3f}) = {f(d):.3f}$, so " + (f"the minimum is left of {d:.3f}: drop $({d:.3f}, {b:.3f}]$." if keep_left else f"the minimum is right of {c:.3f}: drop $[{a:.3f}, {c:.3f})$."))
    An.step(cap)
    An.show(ax.plot([a, b], [k, k], color=BLUE, lw=5, alpha=.3, solid_capstyle="butt"), ax.plot([c, d], [k, k], "o", color=BLUE, ms=8, mec="w"), ax.plot(new, [k] * len(new), "o", color=ORANGE, ms=8, mec="w"), keep=True)
    An.show(tx.axvspan(a, b, color=BLUE, alpha=.1, lw=0), tx.plot([c, d], [f(c), f(d)], "o", color=BLUE, ms=8, mec="w"), tx.plot(new, [f(z) for z in new], "o", color=ORANGE, ms=8, mec="w"))
    if keep_left: b, d = d, c; c = b - w * (b - a); new = (c,)
    else: a, c = c, d; d = a + w * (b - a); new = (d,)
An.step(f"After six steps the bracket is $[{a:.3f}, {b:.3f}]$, of width {b - a:.3f} = $5 \\times 0.618^6$, and it still contains the minimum at 2. Seven function evaluations were used.")
An.show(tx.axvspan(a, b, color=BLUE, alpha=.1, lw=0))
An.save()

fig, ax = panels(3, w=8.8, h=2.6, sharey=True); G1, G2 = np.meshgrid(np.linspace(-9, 9, 200), np.linspace(-3.2, 3.2, 200)); An = Anim("gd-steps", fig)
ALS = (.03, 2 / 11, .205); paths = []
for A_, al in zip(ax, ALS):
    x = np.array([8., 1.5]); pth = [x]
    for _ in range(25): x = x - al * np.array([1, 10]) * x; pth.append(x)
    paths.append(np.array(pth)); A_.contour(G1, G2, .5 * (G1**2 + 10 * G2**2), levels=np.geomspace(.2, 80, 9), colors=LINE, linewidths=1); A_.plot(0, 0, "x", color=ORANGE, ms=8, mew=2); A_.set_ylim(-3.2, 3.2); A_.set_xlim(-9, 9); A_.set_xlabel("$x_1$")
    A_.set_title(f"$\\alpha$ = {al:.3f}", fontsize=10)
ax[0].set_ylabel("$x_2$")
shown = 0
for K in (1, 2, 3, 5, 10, 25):
    errs = ", ".join(f"{np.linalg.norm(P[K]):.2g}" for P in paths)
    cap = {1: "Step 1 from $(8, 1.5)$. Each step goes along $-\\nabla f$, which points mostly across the narrow valley.",
           2: "Step 2. The middle step size, the best fixed one, already zigzags across the valley.",
           3: "Step 3. With $\\alpha = 0.205$, just above $2/L = 0.2$, each step overshoots further: the $x_2$ error grows by $|1 - 10\\alpha| = 1.05$ per step.",
           5: "Step 5.", 10: "Step 10.", 25: "Step 25."}[K]
    An.step(cap + f" Distances from the minimum: {errs}.")
    for A_, P in zip(ax, paths):
        An.show(A_.plot(*P[shown:K + 1].T, ".-", color=BLUE, lw=1, ms=6), keep=True)
        An.show(A_.plot(*P[K], "o", color=ORANGE, ms=7, mec="w"))
    shown = K
An.save()

fig, ax = panels(1, w=6, h=3.2); h = lambda a: 2.2 - 3 * a + 6.2 * a**2 - 3.4 * a**3 + .9 * a**4; a = np.linspace(0, 1.12, 200); ax.plot(a, h(a), color=BLUE, label="$f(\\mathbf{x} - \\alpha\\nabla f)$"); ax.plot(a, 2.2 - 3 * a, ":", color=MUTED, lw=1.4, label="tangent"); ax.plot(a, 2.2 - 1.5 * a, "--", color=MUTED, lw=1.4, label="half the slope, $c = 1/2$")
for q in (1, .5, .25, .125):
    ok = h(q) <= 2.2 - 1.5 * q; ax.plot(q, h(q), "o", color=GREEN if ok else ORANGE, ms=9, mec="w"); ax.text(q, h(q) + .22, "accept" if ok else "reject", ha="center", fontsize=9)
    if ok: break
ax.set_ylim(.4, 3.4); ax.set_xlabel("step size $\\alpha$"); ax.set_xticks([0, .25, .5, 1]); ax.legend(fontsize=9, loc="upper center"); save("backtracking")

F = lambda x: (1 - x[0])**2 + 100 * (x[1] - x[0]**2)**2; g = lambda x: np.array([-2 * (1 - x[0]) - 400 * x[0] * (x[1] - x[0]**2), 200 * (x[1] - x[0]**2)]); H = lambda x: np.array([[2 + 1200 * x[0]**2 - 400 * x[1], -400 * x[0]], [-400 * x[0], 200.]])
def run(nt, K):
    x = np.array([-1.2, 1.]); p = [x]
    for _ in range(K):
        q = g(x)
        if np.linalg.norm(q) < 1e-10: break
        s = np.linalg.solve(H(x), -q) if nt else -q; c = 1e-4 if nt else .5; t = 1.
        while F(x + t * s) > F(x) + c * t * (q @ s): t /= 2
        x = x + t * s; p.append(x)
    return np.array(p)
fig, ax = panels(2, w=8.4, h=3.2); G1, G2 = np.meshgrid(np.linspace(-1.5, 1.5, 250), np.linspace(-.5, 1.7, 250)); gd, nt = run(0, 100), run(1, 100); print("newton steps", len(nt) - 1, "gd err", np.linalg.norm(gd[-1] - 1)); ax[0].contour(G1, G2, F([G1, G2]), levels=np.geomspace(.1, 900, 10), colors=LINE, linewidths=1)
for p, l, c in ((gd, "gradient descent", BLUE), (nt, "Newton", ORANGE)): ax[0].plot(*p.T, ".-", color=c, lw=1.2, ms=6, label=l); ax[1].semilogy(np.maximum(np.linalg.norm(p - 1, axis=1), 1e-16), color=c, label=l)
ax[0].plot(1, 1, "*", color=INK, ms=12); ax[0].set_xlabel("$x_1$"); ax[0].set_ylabel("$x_2$"); ax[1].set_xlabel("step"); ax[1].set_ylabel("distance from the minimum"); ax[1].legend(fontsize=9); save("descent-paths")

r = np.random.default_rng(7); S = np.array([.5, 1, 2, 4, 8, 16, 32, 64.]); m = lambda p, S: p[0] * S / (p[1] + S); v = m((10, 5), S) + r.normal(0, .3, 8); p, l = np.array([5., 1.]), 1e-2; path = [p]
for _ in range(60):
    R = m(p, S) - v; J = np.column_stack([S / (p[1] + S), -p[0] * S / (p[1] + S)**2]); s = np.linalg.solve(J.T @ J + l * np.eye(2), -J.T @ R); n = m(p + s, S) - v
    if n @ n < R @ R: p = p + s; l /= 10; path.append(p)
    else: l *= 10
path = np.array(path); fig, ax = panels(2, w=8.4, h=3.2); z = np.linspace(0, 68, 300)
for k, c in zip(range(4), plt.cm.Blues([.35, .5, .7, 1.])): ax[0].plot(z, m(path[k], z), color=c, label="start" if k == 0 else f"step {k}")
ax[0].plot(S, v, "o", color=ORANGE, ms=7, mec="w", label="data"); ax[0].legend(fontsize=9, loc="lower right"); ax[0].set_xlabel("prey density $S$"); ax[0].set_ylabel("feeding rate $v$")
VV, KK = np.meshgrid(np.linspace(4, 12, 150), np.linspace(0, 8, 150)); Z = sum((VV * s / (KK + s) - q)**2 for s, q in zip(S, v)); ax[1].contour(VV, KK, Z, levels=np.geomspace(.5, 300, 12), colors=LINE, linewidths=1); ax[1].plot(*path.T, "o-", color=BLUE, lw=1.2, ms=6, mec="w"); ax[1].plot(*path[-1], "*", color=ORANGE, ms=14); ax[1].set_xlabel("$V$"); ax[1].set_ylabel("$K$"); save("lm"); print("LM", path[:6])

t = np.linspace(0, 10, 60); y = np.sin(3 * t) + np.random.default_rng(1).normal(0, .2, 60); cost = lambda w: np.sum((np.sin(w * t) - y)**2); ww = np.linspace(.2, 6.2, 900); fig, ax = panels(1, w=7.2, h=3.2); ax.plot(ww, [cost(w) for w in ww], color=BLUE, lw=1.6); n = 0; st = np.linspace(.5, 6, 60)
for q in st: e = least_squares(lambda w: np.sin(w[0] * t) - y, [q]).x[0]; good = abs(e - 3) < .05; n += good; ax.plot([q, e], [-8, cost(e)], color=LINE, lw=.8, zorder=0); ax.plot(q, -8, "|", color=MUTED, ms=8); ax.plot(e, cost(e), "o", color=GREEN if good else ORANGE, ms=8 if good else 6, mec="w")
print("good starts", n, [q for q in st if 0]); ax.plot([], [], "o", color=GREEN, label=f"best fit ({n} of 60 starts)"); ax.plot([], [], "o", color=ORANGE, label="other finishes"); ax.set_xlim(.2, 6.2); ax.set_xlabel("frequency"); ax.set_ylabel("sum of squares"); ax.legend(fontsize=9, loc="center right"); save("multistart")

fig, ax = panels(1, w=5.6, h=3.6); X, Y = np.meshgrid(np.linspace(0, 52, 200), np.linspace(0, 100, 200)); cs = ax.contour(X, Y, X * Y, levels=[300, 700, 1250, 2000, 3000], colors=[LINE, LINE, BLUE, LINE, LINE], linewidths=[1, 1, 2, 1, 1]); ax.clabel(cs, fmt="%d", fontsize=8.5, manual=[(8, 38), (12, 58), (17, 73), (27, 75), (36, 83)]); ax.plot([0, 50], [100, 0], color=ORANGE, label="$2x + y = 100$"); ax.plot(25, 50, "o", color=INK, ms=8, mec="w"); arrow(ax, (25, 50), (35, 55), BLUE, 2.2); ax.text(36, 54, "$\\nabla f$, $\\nabla g$", fontsize=12); ax.set_xlabel("$x$ (m)"); ax.set_ylabel("$y$ (m)"); ax.legend(fontsize=9, loc="upper right"); save("lagrange-multiplier")

from common import *
from matplotlib.patches import FancyArrowPatch, Rectangle
fig, ax = panels(1, w=7.2, h=1.7); clean(ax); ax.set_xlim(-.5, 8.5); ax.set_ylim(-1.2, 1); ax.set_aspect("equal")
for k in range(4):
    a, b = 2 * k + (.3 if k else 0), 2 * k + 2 - (.3 if k < 3 else 0); u = np.linspace(0, 1, 300); z = np.where((u > .12) & (u < .88), .16 * np.sin((u - .12) / .76 * 2 * np.pi * 6), 0); ax.plot(a + u * (b - a), z, color=MUTED, lw=1.3); ax.text((a + b) / 2, .38, "$k$", ha="center", fontsize=11)
for x in (0, 8):
    ax.plot([x, x], [-.6, .6], color=INK, lw=2.5); s = -1 if x == 0 else 1
    for y in np.linspace(-.5, .5, 5): ax.plot([x, x + .2 * s], [y, y - .14], color=MUTED, lw=1)
for k in range(1, 4): ax.add_patch(Rectangle((2 * k - .3, -.3), .6, .6, fc=BLUE, ec="w")); ax.text(2 * k, 0, "$m$", color="w", ha="center", va="center", fontsize=12); ax.plot([2 * k] * 2, [-.4, -.75], color=MUTED, lw=1); arrow(ax, (2 * k, -.65), (2 * k + .65, -.65), ORANGE); ax.text(2 * k + .8, -.67, f"$x_{k}$", va="center", fontsize=12)
save("springs")

A = np.array([[2., 1], [1, 3]]); lam, V = np.linalg.eigh(A); v1 = V[:, 1] * np.sign(V[0, 1]); fig, ax = panels(2, w=8, h=3.4)
An = Anim("power", fig)
ax[0].plot([-.25 * v1[0], 1.2 * v1[0]], [-.25 * v1[1], 1.2 * v1[1]], "--", color=MUTED, lw=1.4); ax[0].text(*(1.27 * v1), "$\\mathbf{v}_1$", fontsize=13, ha="center", va="center")
ax[0].set_aspect("equal"); ax[0].set_xlim(-.2, 1.2); ax[0].set_ylim(-.2, 1.2); ax[0].set_xlabel("$x_1$"); ax[0].set_ylabel("$x_2$")
q = lam[0] / lam[1]; kk = np.arange(12)
ax[1].semilogy(kk, 1.5 * q**kk, "--", color=MUTED, lw=1.2, label="slope $|\\lambda_2/\\lambda_1|^k$")
ax[1].set_xlim(-.5, 11.5); ax[1].set_ylim(1e-9, 3); ax[1].set_xlabel("step $k$")
ax[1].plot([], [], "o-", color=BLUE, label="sine of angle to $\\mathbf{v}_1$"); ax[1].plot([], [], "o-", color=ORANGE, label="error in $\\rho$"); ax[1].legend(fontsize=8.5, loc="lower left")
y = np.array([1., 0.]); raw = np.array([1., 0.]); prev = None
for k in range(12):
    rho = y @ A @ y; sn = abs(y @ V[:, 0]); er = abs(rho - lam[1])
    if k <= 4:
        cap = f"Step {k}: $\\mathbf x = ({raw[0]:g}, {raw[1]:g})$ " + ("" if k == 0 else "after rescaling, ") + f"and $\\rho(\\mathbf x) = {rho:.5g}$, an error of {er:.2g}."
        if k == 0: cap += " Each step multiplies by $A$; the arrow turns toward $\\mathbf v_1$."
    elif k == 5: cap = f"Step 5: $\\rho = {rho:.6f}$. From here the arrow is indistinguishable from $\\mathbf v_1$. Each step shrinks the angle by $|\\lambda_2/\\lambda_1| = {q:.3f}$."
    else: cap = f"Step {k}: $\\rho = {rho:.8f}$, error {er:.1e}. The eigenvalue error shrinks twice as fast on this log scale, by ${q:.3f}^2 = {q*q:.3f}$ per step."
    if k in (5, 6, 7, 8, 9, 10, 11) and k not in (5, 11): cap = f"Step {k}: $\\rho = {rho:.8f}$, error {er:.1e}."
    An.step(cap)
    An.show(arrow(ax[0], (0, 0), y, ORANGE, 2.4))
    if k: An.show(arrow(ax[0], (0, 0), prev, plt.cm.Blues(.35 + .05 * min(k, 8)), 1.4), keep=True)
    An.show(ax[1].semilogy(k, sn, "o", color=BLUE, ms=6, mec="w"), ax[1].semilogy(k, max(er, 1e-16), "o", color=ORANGE, ms=6, mec="w"), keep=True)
    prev = y.copy(); raw = A @ raw; g = np.gcd.reduce(raw.astype(int)) if np.all(raw == np.round(raw)) and raw.max() < 1e6 else 1; raw = raw / g; y = A @ y; y /= np.linalg.norm(y)
An.save()

fig, ax = panels(1, w=5.8, h=3.5); clean(ax); ax.set_xlim(-2.9, 2.9); ax.set_ylim(-1.35, 2.5); ax.set_aspect("equal"); N = {"library": (-1.6, 0), "café": (1.6, 0), "home": (0, 1.75)}; P_ = {("library", "café"): .2, ("library", "home"): .1, ("café", "library"): .3, ("café", "home"): .3, ("home", "library"): .2, ("home", "café"): .2}
for (a, b), w in P_.items():
    p, q = np.array(N[a]), np.array(N[b]); ax.add_patch(FancyArrowPatch(p, q, connectionstyle="arc3,rad=.16", arrowstyle="-|>", mutation_scale=12, color=MUTED, lw=1.3, shrinkA=24, shrinkB=25)); d = q - p; m = (p + q) / 2 + np.array([d[1], -d[0]]) * .145; ax.text(*m, w, ha="center", va="center", fontsize=10)
for n, (x, y), s, o in (("library", N["library"], .7, (-1, -.3)), ("café", N["café"], .4, (1, -.3)), ("home", N["home"], .6, (.95, .3))):
    sx = np.sign(o[0]); ax.add_patch(FancyArrowPatch((x + sx * .3, y + .28), (x + sx * .3, y - .28), connectionstyle=f"arc3,rad={-1.5*sx}", arrowstyle="-|>", mutation_scale=12, color=MUTED, lw=1.3)); ax.text(x + sx * 1.0, y, s, ha="center", va="center", fontsize=10)
    ax.add_patch(plt.Circle((x, y), .42, fc="#dceafb", ec=BLUE, lw=1.3, zorder=3)); ax.text(x, y, n, ha="center", va="center", fontsize=9.5, zorder=4)
save("markov")

fig, ax = panels(1, w=5.6, h=3); clean(ax); ax.set_aspect("equal"); a1, a2 = np.array([3., .6]), np.array([1.7, 2.]); q = a1 / np.linalg.norm(a1); pr = (a2 @ q) * q; w = a2 - pr; arrow(ax, (0, 0), a1, MUTED, 2); arrow(ax, (0, 0), a2, INK, 2.2); arrow(ax, (0, 0), pr, BLUE, 2.4); arrow(ax, pr, a2, ORANGE, 2.2)
s = .16; c = np.array([pr - s * q, pr - s * q + s * w / np.linalg.norm(w), pr + s * w / np.linalg.norm(w)]); ax.plot(*c.T, color=MUTED, lw=1); ax.text(3.1, .62, "$\\mathbf{a}_1$", fontsize=13, va="center"); ax.text(1.6, 2.15, "$\\mathbf{a}_2$", fontsize=13); ax.text(1.15, -.12, "$(\\mathbf{q}_1^\\mathsf{T}\\mathbf{a}_2)\\,\\mathbf{q}_1$", fontsize=12, ha="center"); ax.text(2.02, 1.3, "$\\mathbf{w}$, perpendicular to $\\mathbf{q}_1$", fontsize=12); ax.set_xlim(-.1, 4.3); ax.set_ylim(-.35, 2.4); save("gram-schmidt")

r = np.random.default_rng(1); Q, _ = np.linalg.qr(r.normal(size=(6, 6))); M = Q @ np.diag([10, 6, 3.5, 2, 1, .4]) @ Q.T; fig, ax = panels(4, w=8.8, h=2.5); k = 0
for A_, stop in zip(ax, (0, 3, 10, 40)):
    while k < stop: Q, R = np.linalg.qr(M); M = R @ Q; k += 1
    im = A_.imshow(np.log10(np.maximum(abs(M), 1e-8)), cmap="Blues", vmin=-8, vmax=1); A_.set_xticks([]); A_.set_yticks([]); A_.set_title("start" if stop == 0 else f"step {stop}", fontsize=10)
print("QR diag", np.round(np.diag(M), 6)); cb = fig.colorbar(im, ax=ax.tolist(), ticks=[-8, -4, 0], shrink=.8, pad=.02); cb.ax.set_yticklabels(["$\\leq 10^{-8}$", "$10^{-4}$", "1"]); fig.savefig(OUT / "qr-iteration.svg", metadata={"Date": None}, bbox_inches="tight"); fig.savefig(OUT / "qr-iteration.png", dpi=110, bbox_inches="tight"); plt.close(fig)

fig, ax = panels(4, w=8.8, h=2.6, sharex=True, sharey=True); A = np.array([[1.3, .9], [.2, 1.1]]); U, s, Vt = np.linalg.svd(A); U[:, 0] *= -1; Vt[0] *= -1   # same A; now det U = det V = +1, true rotations
assert np.allclose(U @ np.diag(s) @ Vt, A) and np.linalg.det(U) > 0 and np.linalg.det(Vt) > 0
t = np.linspace(0, 2 * np.pi, 200); C = np.array([np.cos(t), np.sin(t)]); T = np.eye(2)
for A_, M, l in zip(ax, (np.eye(2), Vt, np.diag(s) @ Vt, A), ("unit circle", "rotate: $V^\\mathsf{T}$", "stretch: $\\Sigma$", "rotate: $U$")):
    A_.plot(*(M @ C), color=MUTED, lw=1.6); [arrow(A_, (0, 0), M @ Vt[i], c, 2.2) for i, c in enumerate((BLUE, ORANGE))]; A_.set_aspect("equal"); A_.set_title(l, fontsize=10); A_.set_xlim(-1.9, 1.9); A_.set_ylim(-1.9, 1.9)
save("svd")

r = np.random.default_rng(4); X = r.multivariate_normal([0, 0], [[2.2, 1.2], [1.2, 1.]], 90); X -= X.mean(0); U, s, Vt = np.linalg.svd(X, full_matrices=False); Vt *= np.sign(Vt[:, :1]); sd = s / np.sqrt(89); fig, ax = panels(2, w=8, h=3.2, sharex=True, sharey=True)
ax[0].plot(*X.T, ".", color=MUTED, ms=6, alpha=.7); [arrow(ax[0], (0, 0), 2 * sd[i] * Vt[i], c, 2.6) for i, c in enumerate((BLUE, ORANGE))]; ax[0].text(*(2 * sd[0] * Vt[0] + [.15, .15]), "$\\mathbf{v}_1$", fontsize=13); ax[0].text(*(2 * sd[1] * Vt[1] + [.1, -.45]), "$\\mathbf{v}_2$", fontsize=13)
Pj = np.outer(X @ Vt[0], Vt[0]); ax[1].plot([X[:, 0], Pj[:, 0]], [X[:, 1], Pj[:, 1]], color=LINE, lw=.9); ax[1].plot(*X.T, ".", color=MUTED, ms=5, alpha=.6, label="data"); ax[1].plot(*Pj.T, ".", color=BLUE, ms=6, label=f"first component: {100*s[0]**2/(s@s):.0f}% of variance"); ax[1].legend(fontsize=9, loc="lower right")
for A_ in ax: A_.set_aspect("equal"); A_.set_xlabel("variable 1")
ax[0].set_ylabel("variable 2"); save("pca")

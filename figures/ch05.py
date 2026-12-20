from common import *
import scipy.sparse as sp, scipy.sparse.linalg as sl, scipy.linalg as la
fig, ax = panels(1, w=7.4, h=3.0); clean(ax); ax.set_xlim(-1.1, 8.0); ax.set_ylim(-.85, 2.95); ax.set_aspect("equal")
def res(a, b, l, off):
    a, b = np.array(a, float), np.array(b, float); d = b - a; n = np.array([-d[1], d[0]]) / np.hypot(*d); s = [.2] + [.2 + .6 * k / 8 for k in range(9)] + [.8]; amp = [0, 0] + [(-1)**k * .17 for k in range(7)] + [0, 0]
    P = np.array([a] + [a + u * d + v * n for u, v in zip(s, amp)] + [b]); ax.plot(P[:, 0], P[:, 1], color=INK, lw=1.6, solid_joinstyle="miter"); m = (a + b) / 2 + np.array(off); ax.text(*m, l, ha="center", va="center", fontsize=16)
X = [2.2, 4.7, 7.2]; res((0, 2.2), (X[0], 2.2), "$R_a$", (0, .42)); res((X[0], 2.2), (X[1], 2.2), "$R_c$", (0, .42)); res((X[1], 2.2), (X[2], 2.2), "$R_e$", (0, .42))
for x, l, k in zip(X, "bdf", (1, 2, 3)): res((x, 2.2), (x, 0), f"$R_{l}$", (.5, 0)); ax.plot(x, 2.2, "o", color=BLUE, ms=11, mec="w", mew=1.5, zorder=3); ax.text(x + .12, 2.42, f"$v_{k}$", ha="left", va="bottom", fontsize=16)
ax.plot([0, X[2]], [0, 0], color=INK, lw=1.6); ax.plot([0, 0], [2.2, 1.25], color=INK, lw=1.6); ax.plot([0, 0], [.95, 0], color=INK, lw=1.6); ax.plot([-.4, .4], [1.25, 1.25], color=INK, lw=1.6); ax.plot([-.2, .2], [.95, .95], color=INK, lw=4); ax.text(-.55, 1.1, "$10\\,\\mathrm{V}$", ha="right", va="center", fontsize=15)
for k, w in enumerate((.4, .26, .12)): ax.plot([3.45 - w, 3.45 + w], [-.3 - .14 * k] * 2, color=INK, lw=1.6)
ax.plot([3.45, 3.45], [0, -.3], color=INK, lw=1.6); ax.text(3.95, -.45, "ground, $0\\,\\mathrm{V}$", ha="left", va="center", fontsize=13, color=MUTED); save("circuit")

fig, ax = panels(4, w=8.6, h=2.5); n = 6
for k, A in zip((0, 1, 2, 5), ax):
    clean(A); A.set_aspect("equal"); A.set_xlim(-.1, 6.1); A.set_ylim(6.1, -.1); A.set_title("start" if k == 0 else f"after column {k}", fontsize=10)
    for i in range(n):
        for j in range(n): z = j < k and i > j; A.add_patch(plt.Rectangle((j, i), 1, 1, fc="#f4f6f8" if z else ORANGE if (k and i >= k and j >= k and k < 5) else BLUE, alpha=1 if z else .6, ec="w", lw=2)); A.text(j + .5, i + .52, "0" if z else "", ha="center", va="center", fontsize=8, color=MUTED)
save("elimination")

fig, ax = panels(2, w=8, h=3.2); t = np.linspace(0, 2 * np.pi, 200); C = np.array([np.cos(t), np.sin(t)])
for A, M in zip(ax, (np.array([[1.5, .3], [.3, 1.1]]), np.array([[1., 1.], [1., 1.25]]))):
    U, s, V = np.linalg.svd(M); A.plot(*C, color=MUTED, lw=1.3, label="unit circle"); A.plot(*(M @ C), color=BLUE, label="after $A$")
    for k, c in enumerate((ORANGE, AQUA)): arrow(A, (0, 0), U[:, k] * s[k], c, 2)
    A.set_aspect("equal"); A.set_title(f"$\\kappa$ = {s[0]/s[1]:.1f}", fontsize=10)
ax[0].legend(fontsize=9, loc="lower right"); save("conditioning")

def lap(n): return sp.diags([-np.ones(n - 1), 2 * np.ones(n), -np.ones(n - 1)], [-1, 0, 1], format="csc")
m = 7; T = lap(m); P = sp.kron(sp.eye(m), T) + sp.kron(T, sp.eye(m)); L = la.cholesky(P.toarray(), lower=True); fig, ax = panels(3, h=3.6)
for A, M, t in zip(ax, (lap(49).toarray(), P.toarray(), L), ("rod", "plate", "factor $L$ of the plate")): A.spy(abs(M) > 1e-12, markersize=1.9, color=BLUE); A.set_xticks([]); A.set_yticks([]); A.set_title(f"{t}\n{(abs(M) > 1e-12).sum()} of {M.size} nonzero", fontsize=10); A.spines[:].set_visible(True)
save("sparsity")

fig, ax = panels(1); n = 30; A = lap(n).toarray(); b = np.random.default_rng(0).normal(size=n); nb = np.linalg.norm(b)
x = np.zeros(n); J = []; y = np.zeros(n); G = []; Lo = np.tril(A)
for _ in range(1500): J.append(np.linalg.norm(b - A @ x) / nb); x = x + (b - A @ x) / 2; G.append(np.linalg.norm(b - A @ y) / nb); y = y + la.solve_triangular(Lo, b - A @ y, lower=True)
x = np.zeros(n); r = b.copy(); p = r.copy(); CG = [1.]
while CG[-1] > 1e-11 and len(CG) < 60: q = A @ p; a = r @ r / (p @ q); x += a * p; w = r - a * q; p = w + (w @ w) / (r @ r) * p; r = w; CG.append(np.linalg.norm(r) / nb)
for h, l, c in ((J, "Jacobi", BLUE), (G, "Gauss–Seidel", ORANGE), (CG, "conjugate gradient", AQUA)): ax.semilogy(np.maximum(h, 1e-11), color=c, label=l)
ax.set_ylim(1e-10, 5); ax.set_xlabel("step"); ax.set_ylabel("relative residual"); ax.legend(fontsize=9); save("iterative"); print("CG steps", len(CG) - 1, "J", next(i for i, v in enumerate(J) if v < 1e-3), "GS", next(i for i, v in enumerate(G) if v < 1e-3))

# Jacobi against Gauss-Seidel on a 2x2 system, drawn in the plane
A2 = np.array([[3., 1.], [1., 2.]]); b2 = np.array([5., 5.]); xs = np.linalg.solve(A2, b2)
fig, ax = panels(2, w=6.6, h=4.0, sharey=True); An = Anim("jacobi-gs", fig)
g = np.linspace(-.3, 2.3, 2)
for a_, t_ in zip(ax, ("Jacobi", "Gauss–Seidel")):
    a_.plot(g, 5 - 3 * g, color=BLUE, lw=1.6, label="equation 1: $3x_1 + x_2 = 5$"); a_.plot(g, (5 - g) / 2, color=VIOLET, lw=1.6, label="equation 2: $x_1 + 2x_2 = 5$")
    a_.plot(*xs, "*", color=INK, ms=13, zorder=5); a_.set_xlim(-.3, 2.3); a_.set_ylim(-.3, 2.9); a_.set_aspect("equal"); a_.set_xlabel("$x_1$"); a_.set_title(t_, fontsize=10)
ax[0].set_ylabel("$x_2$"); ax[0].legend(fontsize=8.5, loc="upper left", bbox_to_anchor=(0.0, -0.2), ncol=2, frameon=False)
xj = np.zeros(2); xg = np.zeros(2)
An.step("Both start at $(0, 0)$. The solution $(1, 2)$ is where the two lines cross. Solving equation 1 for $x_1$ moves horizontally onto its line; solving equation 2 for $x_2$ moves vertically onto its line.")
An.show(ax[0].plot(*xj, "o", color=ORANGE, ms=8, mec="w"), ax[1].plot(*xg, "o", color=ORANGE, ms=8, mec="w"))
for k in range(1, 7):
    nj = np.array([(5 - xj[1]) / 3, (5 - xj[0]) / 2])
    g1 = (5 - xg[1]) / 3; g2 = (5 - g1) / 2; ng = np.array([g1, g2])
    An.step(f"Sweep {k}: Jacobi updates both from the old values, to $({nj[0]:.4f}, {nj[1]:.4f})$, error {np.linalg.norm(nj - xs):.1e}. "
            f"Gauss–Seidel uses the new $x_1 = {g1:.4f}$ at once, to $({g1:.4f}, {g2:.4f})$, error {np.linalg.norm(ng - xs):.1e}."
            + (" The errors shrink by about $1/\\sqrt6 \\approx 0.41$ and $1/6 \\approx 0.17$ per sweep, the spectral radii of the two iteration matrices." if k == 6 else ""))
    An.show(ax[0].plot([xj[0], nj[0]], [xj[1], nj[1]], color=ORANGE, lw=1.4), ax[1].plot([xg[0], g1, g1], [xg[1], xg[1], g2], color=ORANGE, lw=1.4), keep=True)
    An.show(ax[0].plot(*nj, "o", color=ORANGE, ms=8, mec="w"), ax[1].plot(*ng, "o", color=ORANGE, ms=8, mec="w"))
    xj, xg = nj, ng
An.save()
print("jacobi-gs", xj, xg, np.abs(np.linalg.eigvals(np.eye(2) - np.diag(1 / np.diag(A2)) @ A2)).max(), np.abs(np.linalg.eigvals(-np.linalg.solve(np.tril(A2), np.triu(A2, 1)))).max())

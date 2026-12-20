from common import *
from scipy.integrate import solve_ivp
cases = [("saddle", [[1, 0.5], [0.5, -1]]), ("stable node", [[-2, 0.5], [0.3, -1]]),
         ("stable spiral", [[-0.3, 1.2], [-1.2, -0.3]]), ("center", [[0, 1.2], [-1.2, 0]])]
fig, axs = plt.subplots(1, 4, figsize=(10.5, 3.0))
rng = np.linspace(0, 2 * np.pi, 13)[:-1]
for ax, (name, J) in zip(axs, cases):
    J = np.array(J, float); tau, det = np.trace(J), np.linalg.det(J)
    starts = [1.45 * np.array([np.cos(a), np.sin(a)]) for a in rng] if name != "center" else [np.array([r, 0]) for r in (0.35, 0.7, 1.05, 1.4)]
    if name == "saddle":
        starts += [0.05 * np.array([np.cos(a), np.sin(a)]) for a in rng]
    for x0 in starts:
        T = 6 if name != "center" else 2 * np.pi / 1.2
        for sgn in ([1] if name != "saddle" else [1, -1]):
            sol = solve_ivp(lambda t, x: sgn * J @ x, (0, T), x0, max_step=0.02)
            xs = sol.y; keep = np.all(np.abs(xs) < 1.6, axis=0)
            xs = xs[:, keep]
            if xs.shape[1] < 5: continue
            ax.plot(*xs, color=MUTED, lw=1)
            arc = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(xs, axis=1)))])
            i = min(int(np.searchsorted(arc, 0.45 * arc[-1])), len(arc) - 2)
            a0, a1 = (xs[:, i], xs[:, i + 1]) if sgn == 1 else (xs[:, i + 1], xs[:, i])
            ax.annotate("", a1, a0, arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1.2, mutation_scale=10))
    ax.plot(0, 0, "o", color=INK, ms=5)
    ax.set_xlim(-1.5, 1.5); ax.set_ylim(-1.5, 1.5); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for s_ in ax.spines.values(): s_.set_color(LINE)
    ax.set_title(f"{name}\n$\\tau = {tau:+.1f},\\ \\delta = {det:+.2f}$".replace("+0.0", "0").replace("-0.0", "0"), color=INK, fontsize=10)
save("phase-types")
for name, J in cases: print(name, np.linalg.eigvals(np.array(J, float)))

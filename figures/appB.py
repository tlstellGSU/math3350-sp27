from common import *
fig, ax = panels(1, w=6.2, h=3.7)
x = np.linspace(-3.2, 3.2, 300); y = np.linspace(-1.7, 1.7, 200)
X, Y = np.meshgrid(x, y); Z = X**2 + 4 * Y**2
ax.contour(X, Y, Z, levels=[0.5, 1.5, 3, 5, 7.5, 10.5], colors=LINE, linewidths=1.3)
pts = [(2.5, 0), (0, 1.3), (2, 1), (-1.5, 0.9), (-2.2, -0.8), (1, -1.2), (0.6, 0.5)]
for (px, py) in pts:
    g = np.array([2 * px, 8 * py]); d = -0.09 * g
    ax.annotate("", (px + d[0], py + d[1]), (px, py), arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=1.8, mutation_scale=12))
    ax.plot(px, py, "o", color=ORANGE, ms=6, mec="white", mew=1.2, zorder=5)
ax.plot(0, 0, "*", color=INK, ms=12, mec="white", zorder=5)
ax.text(0.12, -0.22, "minimum", color=INK, fontsize=9.5)
ax.set_aspect("equal"); ax.set_xlabel("$x$"); ax.set_ylabel("$y$")
ax.plot([], [], color=ORANGE, lw=1.8, label=r"$-\nabla f$, scaled by 0.09")
ax.plot([], [], color=LINE, lw=1.3, label="contours of $f$")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=9.5)
save("gradient-field")

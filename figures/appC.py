from common import *
A = np.array([[3.0, 0.0], [4.0, 5.0]])
U, s, Vt = np.linalg.svd(A)
t = np.linspace(0, 2 * np.pi, 400); C = np.vstack([np.cos(t), np.sin(t)]); E = A @ C
fig, ax = panels(2, w=8.6, h=4.0)
v1, v2 = Vt[0], Vt[1]
if v1[0] < 0: v1 = -v1
if v2[1] < 0: v2 = -v2
u1, u2 = A @ v1 / s[0], A @ v2 / s[1]
def arrow(a, p, col, lab, off):
    a.annotate("", p, (0, 0), arrowprops=dict(arrowstyle="-|>", color=col, lw=2, mutation_scale=14))
    a.text(p[0] + off[0], p[1] + off[1], lab, color=INK, fontsize=11)
ax[0].plot(*C, color=BLUE, lw=2); ax[1].plot(*E, color=BLUE, lw=2)
arrow(ax[0], v1, ORANGE, r"$\mathbf{v}_1$", (0.06, 0.04)); arrow(ax[0], v2, VIOLET, r"$\mathbf{v}_2$", (-0.3, 0.08))
arrow(ax[1], s[0] * u1, ORANGE, r"$\sigma_1\mathbf{u}_1$", (0.2, -0.3)); arrow(ax[1], s[1] * u2, VIOLET, r"$\sigma_2\mathbf{u}_2$", (0.2, 0.2))
ax[0].set_xlim(-1.4, 1.4); ax[0].set_ylim(-1.4, 1.4)
ax[1].set_xlim(-7, 7); ax[1].set_ylim(-7, 7)
for a, ttl in zip(ax, ["unit circle", r"its image under $A$"]):
    a.set_aspect("equal"); a.axhline(0, color=LINE, lw=1); a.axvline(0, color=LINE, lw=1); a.set_title(ttl, color=INK, fontsize=11)
save("svd-ellipse")
print(s, v1, v2, u1, u2)

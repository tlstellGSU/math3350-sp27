from common import *
from scipy.integrate import solve_ivp
f = lambda t, x: x * (1 - x / 10); ex = lambda t: 10 / (1 + 9 * np.exp(-t))
fig, ax = panels(1, w=6.2, h=3.4); T, X = np.meshgrid(np.linspace(0, 5, 21), np.linspace(.3, 11, 17)); D = f(T, X); n = np.hypot(1, D); ax.quiver(T, X, 1 / n, D / n, color=LINE, angles="xy", headwidth=0, headlength=0, headaxislength=0, pivot="mid", scale=28, width=.004)
tt = np.linspace(0, 5, 200); ax.plot(tt, ex(tt), color=INK, label="exact solution"); ax.set_xlabel("$t$"); ax.set_ylabel("$x$"); ax.set_ylim(0, 11.5); ax.set_xlim(-.1, 5.2)
ax.plot([], [], "o-", color=ORANGE, ms=7, mec="w", label="Euler, $h = 1$"); ax.legend(loc="lower right")
An = Anim("euler", fig); t, x = 0., 1.
An.step("Start at $t = 0$ with $x_0 = 1$, on the exact solution. The short gray segments show the slope $f(t, x)$ at each point.")
An.show(ax.plot(t, x, "o", color=ORANGE, ms=7, mec="w"), keep=True)
for k in range(1, 6):
    sl = f(0, x); xn = x + sl
    An.step(f"Step {k}: the slope at $x_{{{k-1}}} = {x:.4g}$ is ${x:.4g}(1 - {x:.4g}/10) = {sl:.4g}$, so $x_{{{k}}} = {xn:.4g}$. The exact value is {ex(t + 1):.4g}, an error of {xn - ex(t + 1):+.3f}.")
    An.show(ax.plot([t, t + 1], [x, xn], "-", color=ORANGE, lw=2), ax.plot(t + 1, xn, "o", color=ORANGE, ms=7, mec="w"), keep=True)
    An.show(ax.plot([t + 1, t + 1], [xn, ex(t + 1)], ":", color=ORANGE, lw=1.2))
    t, x = t + 1, xn
An.save()

fig, ax = panels(2, w=8.6, h=3.4, sharey=True); g = lambda t, y: 1.2 * np.cos(1.2 * t) - .3 * y; t0, y0, h = 0., 1., 1.
sol = solve_ivp(g, (0, 1.15), [1.], rtol=1e-10, dense_output=True); tt = np.linspace(-.05, 1.15, 200); Y1 = sol.sol(1)[0]
def seg(A, t, y, k, c): return [A.plot([t - .09, t + .09], [y - .09 * k, y + .09 * k], color=c, lw=3, solid_capstyle="round"), A.plot(t, y, "o", color=c, ms=6, mec="w")]
for A in ax: A.plot(tt, sol.sol(tt)[0], color=MUTED, lw=1.3); A.plot(1, Y1, "*", color=INK, ms=11); A.set_xticks([0, .5, 1]); A.set_xticklabels(["$t_n$", "$t_n + h/2$", "$t_n + h$"])
ax[0].set_title("Heun", fontsize=10); ax[1].set_title("RK4", fontsize=10); ax[0].set_ylabel("$y$")
for c_, l_ in ((BLUE, "$k_1$"), (ORANGE, "$k_2$"), (VIOLET, "$k_3$"), (YELLOW, "$k_4$")): ax[0].plot([], [], "o-", color=c_, lw=3, ms=6, mec="w", label=l_)
ax[0].plot([], [], "D", color=AQUA, ms=8, mec="w", label="$y_{n+1}$"); ax[0].plot([], [], "*", color=INK, ms=11, label="exact"); ax[0].legend(fontsize=8.5, loc="lower right", ncol=2, frameon=False)
An = Anim("stages", fig)
k1 = g(0, 1); k2 = g(1, 1 + k1); yH = 1 + (k1 + k2) / 2
An.step(f"Heun, stage 1: the slope at the start is $k_1 = f(t_n, y_n) = {k1:.4f}$.")
An.show(*seg(ax[0], 0, 1, k1, BLUE), keep=True)
An.step(f"Heun, stage 2: an Euler step to $t_n + h$ lands at $y_n + hk_1 = {1 + k1:.4f}$, where the slope is $k_2 = {k2:.4f}$.")
An.show(*seg(ax[0], 1, 1 + k1, k2, ORANGE), ax[0].plot([0, 1], [1, 1 + k1], ":", color=BLUE, lw=1.2), keep=True)
An.step(f"Heun's step uses the average slope: $y_{{n+1}} = y_n + \\tfrac h2(k_1 + k_2) = {yH:.4f}$. The exact value is {Y1:.4f}, an error of {abs(yH - Y1):.2f}.")
An.show(ax[0].plot(1, yH, "D", color=AQUA, ms=8, mec="w"), keep=True)
k1 = g(0, 1); k2 = g(.5, 1 + .5 * k1); k3 = g(.5, 1 + .5 * k2); k4 = g(1, 1 + k3); yR = 1 + (k1 + 2 * k2 + 2 * k3 + k4) / 6
An.step(f"RK4, stage 1: the same starting slope, $k_1 = {k1:.4f}$.")
An.show(*seg(ax[1], 0, 1, k1, BLUE), keep=True)
An.step(f"RK4, stage 2: half an Euler step with $k_1$ reaches $y = {1 + .5 * k1:.4f}$ at the midpoint, where the slope is $k_2 = {k2:.4f}$.")
An.show(*seg(ax[1], .5, 1 + .5 * k1, k2, ORANGE), ax[1].plot([0, .5], [1, 1 + .5 * k1], ":", color=BLUE, lw=1.2), keep=True)
An.step(f"RK4, stage 3: half a step with $k_2$ instead reaches $y = {1 + .5 * k2:.4f}$, where the slope is $k_3 = {k3:.4f}$.")
An.show(*seg(ax[1], .5, 1 + .5 * k2, k3, VIOLET), ax[1].plot([0, .5], [1, 1 + .5 * k2], ":", color=ORANGE, lw=1.2), keep=True)
An.step(f"RK4, stage 4: a full step with $k_3$ reaches $y = {1 + k3:.4f}$ at $t_n + h$, where the slope is $k_4 = {k4:.4f}$.")
An.show(*seg(ax[1], 1, 1 + k3, k4, YELLOW), ax[1].plot([0, 1], [1, 1 + k3], ":", color=VIOLET, lw=1.2), keep=True)
An.step(f"RK4 combines the four: $y_{{n+1}} = y_n + \\tfrac h6(k_1 + 2k_2 + 2k_3 + k_4) = {yR:.4f}$. The error is {abs(yR - Y1):.1e}, against {abs(yH - Y1):.2f} for Heun.")
An.show(ax[1].plot(1, yR, "D", color=AQUA, ms=8, mec="w"), keep=True)
An.save()

def step(m, x, h):
    if m == 0: return x + h * f(0, x)
    if m == 1: k = f(0, x); return x + h / 2 * (k + f(0, x + h * k))
    a = f(0, x); b = f(0, x + h / 2 * a); c = f(0, x + h / 2 * b); d = f(0, x + h * c); return x + h / 6 * (a + 2 * b + 2 * c + d)
fig, ax = panels(1, w=5.8); H = 10 / 2.0**np.arange(2, 15)
for m, (l, c, p) in enumerate((("Euler", BLUE, 1), ("Heun", ORANGE, 2), ("RK4", AQUA, 4))):
    E = []
    for h in H:
        x = 1.; e = 0
        for k in range(1, round(10 / h) + 1): x = step(m, x, h); e = max(e, abs(x - ex(k * h)))
        E.append(e)
    ax.loglog(H, E, "o-", color=c, label=f"{l}: slope {p}", ms=6, mec="w")
ax.set_xlabel("step $h$"); ax.set_ylabel("largest error"); ax.legend(fontsize=9); save("ode-order")

def sir(t, y): S, I, R = y; return [-.35 * S * I / 1e6, .35 * S * I / 1e6 - .1 * I, .1 * I]
s = solve_ivp(sir, (0, 200), [1e6 - 100, 100, 0]); fig, ax = panels(2, w=8.4, h=3, sharex=True); ax[0].plot(s.t, s.y[1] / 1e3, ".-", color=BLUE, ms=6, lw=1.2); ax[0].set_ylabel("infected (thousands)"); ax[1].semilogy(s.t[1:], np.diff(s.t), "o", color=ORANGE, ms=5); ax[1].set_ylabel("step size (days)")
for A in ax: A.set_xlabel("time (days)")
ax[0].set_title(f"{len(s.t) - 1} steps", fontsize=10); save("adaptive-steps")

fig, ax = panels(1, w=6, h=4); X, Y = np.meshgrid(np.linspace(-4.2, 2.2, 500), np.linspace(-3.4, 3.4, 500)); Z = X + 1j * Y
ax.contourf(X, Y, abs(1 / (1 - Z)), [0, 1], colors=["#fde6d9"], alpha=.0); ax.contourf(X, Y, abs(1 / (1 - Z)), [1, 1e9], colors=[ORANGE], alpha=.15)
for R, c, l in ((1 + Z, BLUE, "Euler"), (1 + Z + Z**2 / 2, AQUA, "Heun"), (1 + Z + Z**2 / 2 + Z**3 / 6 + Z**4 / 24, VIOLET, "RK4")): ax.contour(X, Y, abs(R), [1], colors=[c], linewidths=2); ax.plot([], [], color=c, label=l)
ax.contour(X, Y, abs(1 / (1 - Z)), [1], colors=[ORANGE], linewidths=2); ax.plot([], [], color=ORANGE, label="backward Euler (outside)"); ax.axhline(0, color=MUTED, lw=.8); ax.axvline(0, color=MUTED, lw=.8); ax.set_aspect("equal"); ax.set_xlabel("Re $h\\lambda$"); ax.set_ylabel("Im $h\\lambda$"); ax.legend(fontsize=8.5, loc="upper right"); ax.set_ylim(-3.4, 4.6); save("stability")

fig, ax = panels(1, w=6.4, h=1.6); clean(ax); ax.set_xlim(0, 10); ax.set_ylim(0, 1.6)
for x, l, c in ((1.3, "$S$\nsusceptible", "#dceafb"), (5, "$I$\ninfected", "#fde6d9"), (8.7, "$R$\nrecovered", "#d9f4ee")): box(ax, x, .8, l, 2, 1.1, fc=c)
arrow(ax, (2.35, .8), (3.95, .8), INK, 1.8); arrow(ax, (6.05, .8), (7.65, .8), INK, 1.8); ax.text(3.15, 1.05, "$\\beta SI/N$", ha="center", fontsize=12); ax.text(6.85, 1.05, "$\\gamma I$", ha="center", fontsize=12); save("sir-flow")

fig, ax = panels(1, w=6, h=3.4); N = 1.
for R0, c in zip((1.5, 2, 3, 5), (BLUE, ORANGE, AQUA, VIOLET)):
    s = solve_ivp(lambda t, y: [-R0 * y[0] * y[1], R0 * y[0] * y[1] - y[1]], (0, 200), [.999, .001], rtol=1e-9, atol=1e-12, dense_output=True); t = np.linspace(0, 200, 4000); S, I = s.sol(t); ax.plot(S, I, color=c, label=f"$R_0$ = {R0}"); ax.plot(1 / R0, I[np.argmax(I)], "o", color=c, ms=7, mec="w")
ax.set_xlabel("$S/N$"); ax.set_ylabel("$I/N$"); ax.legend(fontsize=9); ax.set_xlim(0, 1.02); save("sir-phase")

# Boundary value problems (moved from the old Chapter 10): the stencil and the cooling fin
fig, ax = panels(1, w=6.6, h=1.5); clean(ax); ax.set_xlim(-.6, 8.6); ax.set_ylim(-.7, .9); ax.plot([0, 8], [0, 0], color=MUTED, lw=1)
for i in range(9): k = i in (0, 8); act = i in (3, 4, 5); ax.plot(i, 0, "s" if k else "o", color=INK if k else (BLUE if act else "w"), mec=INK if k else BLUE, ms=11, mew=1.5)
for i, w in ((3, "$-1$"), (4, "$2$"), (5, "$-1$")): ax.text(i, .42, w, ha="center", fontsize=12)
ax.text(0, -.48, "$u_0$ known", ha="center", fontsize=9); ax.text(8, -.48, "$u_{n+1}$ known", ha="center", fontsize=9); ax.text(4, -.48, "$u_i$", ha="center", fontsize=11); ax.text(6.6, .42, "$\\times\\,1/h^2$", fontsize=11); save("stencil")
fig, ax = panels(1, w=6.4, h=2.4); clean(ax); ax.set_xlim(-1.4, 7.2); ax.set_ylim(-1.4, 1.5); ax.add_patch(plt.Rectangle((-1.2, -1.2), 1.2, 2.4, fc="#fde6d9", ec=ORANGE)); ax.text(-.6, 0, "engine\n$T_b$", ha="center", va="center", fontsize=10)
xs = np.linspace(0, 6, 120); th = np.cosh(1.5 * (1 - xs / 6)) / np.cosh(1.5); ax.imshow(th[None, :], extent=(0, 6, -.25, .25), cmap="Oranges", vmin=0, vmax=1.15, aspect="auto"); ax.add_patch(plt.Rectangle((0, -.25), 6, .5, fc="none", ec=INK))
for x in np.linspace(.5, 5.5, 6): a = .25 + .45 * np.cosh(1.5 * (1 - x / 6)) / np.cosh(1.5); arrow(ax, (x, .3), (x, .3 + a), BLUE, 1.3); arrow(ax, (x, -.3), (x, -.3 - a), BLUE, 1.3)
arrow(ax, (.15, 0), (1.3, 0), INK, 2); ax.text(6.2, 0, "tip:\n$\\theta' = 0$", va="center", fontsize=9.5); ax.text(3, 1.25, "loss to air at $T_a$", ha="center", fontsize=9.5); ax.text(0, -.55, "$x = 0$", ha="center", fontsize=9); ax.text(6, -.55, "$x = \\ell$", ha="center", fontsize=9); ax.set_xlim(-1.4, 7.3); save("fin")

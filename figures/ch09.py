from common import *
from scipy.integrate import solve_ivp
from math import exp
from matplotlib.patches import Arc
fig, ax = panels(1, w=4.2, h=3.6); clean(ax); ax.set_aspect("equal"); th = .6; L = 2.4; b = np.array([L * np.sin(th), -L * np.cos(th)])
ax.plot([-.8, .8], [0, 0], color=INK, lw=2.5); [ax.plot([x, x - .15], [0, .15], color=MUTED, lw=1) for x in np.linspace(-.7, .8, 8)]; ax.plot([0, 0], [0, -L - .3], "--", color=MUTED, lw=1); ax.plot([0, b[0]], [0, b[1]], color=INK, lw=1.8); ax.add_patch(plt.Circle(b, .16, color=BLUE, zorder=3))
ax.add_patch(Arc((0, 0), 1.6, 1.6, theta1=-90, theta2=-90 + np.degrees(th), color=ORANGE, lw=1.6)); ax.text(.28, -.95, "$\\theta$", fontsize=13); ax.text(b[0] / 2 + .14, b[1] / 2 + .08, "$\\ell$", fontsize=13)
arrow(ax, b, b + [0, -1], INK, 1.8); ax.text(b[0] + .1, b[1] - 1, "$mg$", fontsize=12, va="center"); t = np.array([np.cos(th), np.sin(th)]); arrow(ax, b, b - .9 * np.sin(th) * t * 1.6, ORANGE, 2); ax.text(*(b - .9 * np.sin(th) * t * 1.6 + [-.15, .18]), "$-mg\\sin\\theta$", fontsize=11, ha="right", color=INK)
ax.set_xlim(-1.6, 2.4); ax.set_ylim(-3.6, .4); save("pendulum")

fig, ax = panels(1, w=6.6, h=3.4); T, W = np.meshgrid(np.linspace(-2 * np.pi, 2 * np.pi, 400), np.linspace(-3.2, 3.2, 300)); E = .5 * W**2 + 1 - np.cos(T)
ax.contour(T, W, E, levels=[.2, .6, 1.2, 1.7, 2.6, 3.6, 4.8], colors=BLUE, linewidths=1.3); ax.contour(T, W, E, levels=[2], colors=ORANGE, linewidths=2.2); ax.plot([-2 * np.pi, 0, 2 * np.pi], [0, 0, 0], "o", color=INK, ms=7); ax.plot([-np.pi, np.pi], [0, 0], "o", color="w", mec=INK, ms=7, mew=1.6)
ax.set_xticks(np.arange(-2, 3) * np.pi); ax.set_xticklabels(["$-2\\pi$", "$-\\pi$", "0", "$\\pi$", "$2\\pi$"]); ax.set_xlabel("angle $\\theta$"); ax.set_ylabel("angular velocity $\\omega$"); save("phase-portrait")

q, Om = .5, 2 / 3; P = 2 * np.pi / Om; pend = lambda t, y, F: [y[1], -np.sin(y[0]) - q * y[1] + F * np.cos(Om * t)]; fig, ax = panels(2, w=8.6, h=2.9, sharey=True)
for A, F in zip(ax, (1.35, 1.2)):
    t = np.linspace(60 * P, 72 * P, 3000); y = solve_ivp(pend, (0, t[-1]), [.2, 0], args=(F,), t_eval=t, rtol=1e-9, atol=1e-9, method="DOP853").y; ts = np.arange(60, 73) * P; ys = solve_ivp(pend, (0, ts[-1]), [.2, 0], args=(F,), t_eval=ts, rtol=1e-9, atol=1e-9, method="DOP853").y
    A.plot(t / P, y[1], color=BLUE, lw=1.2); [A.axvline(k, color=LINE, lw=.8, zorder=0) for k in range(60, 73)]; A.plot(ts / P, ys[1], "o", color=ORANGE, ms=7, mec="w"); A.set_title(f"$F$ = {F}", fontsize=10); A.set_xlabel("time (periods of the push)")
ax[0].set_ylabel("$\\omega$"); save("strobe")

fig, ax = panels(2, w=8.6, h=3.1); t = np.linspace(0, 150, 3001); a = solve_ivp(pend, (0, 150), [.2, 0], args=(1.2,), t_eval=t, rtol=1e-12, atol=1e-12, method="DOP853").y; b_ = solve_ivp(pend, (0, 150), [.2 + 1e-8, 0], args=(1.2,), t_eval=t, rtol=1e-12, atol=1e-12, method="DOP853").y
ax[0].plot(t, a[0], color=BLUE, label="start at 0.2"); ax[0].plot(t, b_[0], "--", color=ORANGE, label="start at 0.2 + $10^{-8}$"); ax[0].set_xlabel("time"); ax[0].set_ylabel("angle (not wrapped)"); ax[0].legend(fontsize=9, loc="lower left")
d = np.hypot(a[0] - b_[0], a[1] - b_[1]); ax[1].semilogy(t, d, color=INK, lw=1.2); ax[1].set_xlabel("time"); ax[1].set_ylabel("distance"); save("divergence"); print("diverge", t[np.argmax(d > .1)])

fig, ax = panels(1, w=7, h=2.9); clean(ax); ax.set_xlim(-.4, 9.4); ax.set_ylim(-.5, 3.6); ax.plot([0, 9], [3.2, 3.2], color=INK, lw=1.4); ax.plot([0, 9], [0, 0], color=INK, lw=1.4); ax.text(4.5, 3.4, "outside", ha="center", fontsize=10); ax.text(4.5, -.35, "inside", ha="center", fontsize=10)
def resistor(x, y0, y1, var):
    u = np.linspace(0, 1, 13); z = np.r_[0, .1, .1 + .8 * u, .9, 1]; xs = np.r_[0, 0, .16 * np.where(np.arange(13) % 2, 1, -1) * (np.arange(13) % 12 != 0), 0, 0]; ax.plot(x + xs, y0 + (y1 - y0) * z, color=INK, lw=1.3)
    if var: arrow(ax, (x - .35, y0 + .1 * (y1 - y0)), (x + .35, y0 + .9 * (y1 - y0)), ORANGE, 1.5)
def battery(x, y): ax.plot([x - .28, x + .28], [y + .08, y + .08], color=INK, lw=1.4); ax.plot([x - .15, x + .15], [y - .08, y - .08], color=INK, lw=3)
ax.plot([1, 1], [0, 1.25], color=INK, lw=1.4); ax.plot([1, 1], [1.95, 3.2], color=INK, lw=1.4); ax.plot([.65, 1.35], [1.25, 1.25], color=INK, lw=2); ax.plot([.65, 1.35], [1.95, 1.95], color=INK, lw=2); ax.text(1.5, 1.6, "$C$", fontsize=12, va="center")
for x, g, e, var in ((3.2, "$g_{Na}$", "$E_{Na}$", 1), (5.2, "$g_K$", "$E_K$", 1), (7.2, "$g_L$", "$E_L$", 0)): resistor(x, 3.2, 1.7, var); ax.plot([x, x], [1.7, 1.08], color=INK, lw=1.3); battery(x, 1.0); ax.plot([x, x], [.92, 0], color=INK, lw=1.3); ax.text(x + .45, 2.45, g, fontsize=12, va="center"); ax.text(x + .45, 1.0, e, fontsize=12, va="center")
arrow(ax, (8.6, 3.75), (8.6, 3.2), BLUE, 1.8); ax.text(8.75, 3.55, "$I$", fontsize=12); save("membrane")

def ratio(x, k): return k if abs(x) < 1e-7 else x / (1 - exp(-x / k))
def rates(V): return ((.1 * ratio(V + 40, 10), 4 * exp(-(V + 65) / 18)), (.07 * exp(-(V + 65) / 20), 1 / (1 + exp(-(V + 35) / 10))), (.01 * ratio(V + 55, 10), .125 * exp(-(V + 65) / 80)))
Vs = np.linspace(-100, 40, 300); R = np.array([[[a, b] for a, b in rates(V)] for V in Vs]); fig, ax = panels(2, w=8.4, h=3.1)
for i, (n, c) in enumerate(zip("mhn", (BLUE, ORANGE, AQUA))): a, b = R[:, i, 0], R[:, i, 1]; ax[0].plot(Vs, a / (a + b), color=c, label=f"${n}_\\infty$"); ax[1].semilogy(Vs, 1 / (a + b), color=c, label=f"$\\tau_{n}$")
ax[0].set_xlabel("$V$ (mV)"); ax[1].set_xlabel("$V$ (mV)"); ax[0].set_ylabel("steady value"); ax[1].set_ylabel("time constant (ms)"); ax[0].legend(fontsize=9); ax[1].legend(fontsize=9); save("gates")

C, gNa, gK, gL, ENa, EK, EL = 1, 120, 36, .3, 50, -77, -54.387
def hh(t, y, I):
    V, m, h, n = y; (am, bm), (ah, bh), (an, bn) = rates(V); return [(I - gNa * m**3 * h * (V - ENa) - gK * n**4 * (V - EK) - gL * (V - EL)) / C, am * (1 - m) - bm * m, ah * (1 - h) - bh * h, an * (1 - n) - bn * n]
from scipy.optimize import brentq
gi = lambda V: [a / (a + b) for a, b in rates(V)]; rest = brentq(lambda V: hh(0, [V, *gi(V)], 0)[0], -80, -50); t = np.linspace(0, 22, 2000); y = solve_ivp(hh, (0, 22), [rest, *gi(rest)], args=(10.,), t_eval=t, rtol=1e-9, atol=1e-9).y
fig, ax = plt.subplots(2, 1, figsize=(6.4, 4.4), sharex=True, gridspec_kw={"height_ratios": [1.3, 1]}); ax[0].plot(t, y[0], color=INK); ax[0].axhline(rest, ls=":", color=MUTED, lw=1); ax[0].text(21.8, rest + 3, "rest", ha="right", fontsize=9); ax[0].set_ylabel("$V$ (mV)")
for k, (n, c) in enumerate(zip("mhn", (BLUE, ORANGE, AQUA))): ax[1].plot(t, y[k + 1], color=c, label=n)
ax[1].legend(fontsize=9, ncol=3, loc="upper right"); ax[1].set_ylabel("gates"); ax[1].set_xlabel("time (ms)"); k = np.argmax(y[0]); ax[0].annotate("sodium in: $m$ opens", (t[k] - .35, 0), (t[k] + 1.4, 25), fontsize=9, arrowprops=dict(arrowstyle="->", color=MUTED)); j = k + np.argmin(y[0][k:k + 700]); ax[0].annotate("potassium out:\n$n$ open, $h$ closed", (t[j], y[0][j]), (t[j] + 1.8, -40), fontsize=9, arrowprops=dict(arrowstyle="->", color=MUTED)); save("spike")

a_, b, gm = .1, .01, .02; fh = lambda t, y, I: [y[0] * (a_ - y[0]) * (y[0] - 1) - y[1] + I, b * y[0] - gm * y[1]]
def fp(I): v = brentq(lambda v: v * (a_ - v) * (v - 1) - b * v / gm + I, -2, 2); return v, b * v / gm
fig, ax = panels(2, w=8.6, h=3.3); I = .1; vs = np.linspace(-.4, 1.15, 300); V_, W_ = np.meshgrid(np.linspace(-.4, 1.15, 20), np.linspace(-.1, .5, 16)); dv, dw = fh(0, [V_, W_], I); n = np.hypot(dv, dw * 10) + 1e-12
ax[0].quiver(V_, W_, dv / n, dw * 10 / n, color=LINE, angles="xy", scale=30, width=.004); s = solve_ivp(fh, (0, 1500), [0, 0], args=(I,), t_eval=np.linspace(600, 1500, 3000), rtol=1e-8).y; ax[0].plot(*s, color=INK, lw=1.4, label="solution"); ax[0].plot(vs, vs * (a_ - vs) * (vs - 1) + I, color=BLUE, label="$v' = 0$"); ax[0].plot(vs, b * vs / gm, color=ORANGE, label="$w' = 0$"); ax[0].plot(*fp(I), "o", color="w", mec=INK, ms=8, mew=1.6); ax[0].set_ylim(-.1, .5); ax[0].set_xlabel("$v$"); ax[0].set_ylabel("$w$"); ax[0].legend(fontsize=8.5, loc="upper left")
Is = np.linspace(0, .25, 300); re = []
for I in Is: v, _ = fp(I); re.append(np.linalg.eigvals(np.array([[-3 * v**2 + 2 * (1 + a_) * v - a_, -1], [b, -gm]])).real)
re = np.array(re); ax[1].plot(Is, re.max(1), color=BLUE); ax[1].axhline(0, color=MUTED, lw=.9); on, off = brentq(lambda I: np.linalg.eigvals(np.array([[-3 * fp(I)[0]**2 + 2.2 * fp(I)[0] - .1, -1], [b, -gm]])).real.max(), 0, .1), brentq(lambda I: np.linalg.eigvals(np.array([[-3 * fp(I)[0]**2 + 2.2 * fp(I)[0] - .1, -1], [b, -gm]])).real.max(), .1, .3)
ax[1].axvspan(on, off, color=ORANGE, alpha=.1); ax[1].text((on + off) / 2, .05, "unstable rest:\nfiring", ha="center", fontsize=9); ax[1].set_xlabel("current $I$"); ax[1].set_ylabel("largest real part"); save("fhn"); print("hopf", on, off)

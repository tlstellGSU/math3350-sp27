from common import *
from math import comb
from scipy.linalg import expm
from scipy.integrate import solve_ivp

# inverse-transform: a continuous cdf and a staircase
fig, ax = panels(2, w=8.6, h=3.2); x = np.linspace(0, 2.5, 300); F = 1 - np.exp(-2 * x); ax[0].plot(x, F, color=BLUE); us = (.25, .55, .85)
for u in us: xs = -np.log(1 - u) / 2; ax[0].plot([0, xs], [u, u], color=ORANGE, lw=1.2); ax[0].annotate("", (xs, 0), (xs, u), arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.2)); ax[0].plot(0, u, "o", color=ORANGE, ms=5)
ax[0].set_xlabel("$x$"); ax[0].set_ylabel("$F(x) = 1 - e^{-2x}$"); ax[0].set_xlim(0, 2.5); ax[0].set_ylim(0, 1.02); ax[0].text(1.3, .45, "$x = -\\ln(1 - u)/2$", fontsize=10, color=INK)
p = [.2, .5, .3]; c = np.cumsum(p); ax[1].step([-.5, 0, 1, 2, 2.5], [0, c[0], c[1], c[2], 1], where="post", color=BLUE)
for k in range(3): ax[1].plot(k, c[k], "o", color=BLUE, ms=6); ax[1].plot(k, c[k] - p[k], "o", color="w", mec=BLUE, ms=6)
for u in (.1, .45, .8): k = int(np.searchsorted(c, u, side="right")); ax[1].plot([-.5, k], [u, u], color=ORANGE, lw=1.2); ax[1].annotate("", (k, -.0), (k, u), arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.2))
ax[1].set_xticks([0, 1, 2]); ax[1].set_xlabel("state $k$"); ax[1].set_ylabel("$F(k) = p_0 + \\cdots + p_k$"); ax[1].set_xlim(-.5, 2.5); ax[1].set_ylim(0, 1.02); save("inverse-transform")

# the Ehrenfest chain
def ehrenfest(N, lazy=False):
    P = np.zeros((N + 1, N + 1))
    for j in range(N + 1):
        if j > 0: P[j - 1, j] = j / N
        if j < N: P[j + 1, j] = (N - j) / N
    return .5 * np.eye(N + 1) + .5 * P if lazy else P
N = 10; st = np.array([comb(N, i) for i in range(N + 1)]) / 2**N; PL, P0 = ehrenfest(N, True), ehrenfest(N)
fig, ax = panels(1, w=6, h=3.3); ax.bar(range(N + 1), st, width=.8, fill=False, edgecolor=INK, lw=1.2, label="steady state (binomial)"); ax.set_xlabel("molecules on the left, $i$"); ax.set_ylabel("probability"); ax.set_ylim(0, 1.02); ax.set_xticks(range(0, N + 1, 2)); ax.legend(fontsize=9, loc="upper left")
An = Anim("ehrenfest", fig); p = np.zeros(N + 1); p[N] = 1; k = 0
for s_ in (0, 1, 2, 3, 5, 10, 20, 40, 80):
    while k < s_: p = PL @ p; k += 1
    d = np.abs(p - st).sum()
    An.step(f"After {s_} step{'s' if s_ != 1 else ''}: distance to the steady state {d:.3g}." + {0: " Every molecule starts on the left.", 1: " With probability 1/2 nothing happens; otherwise one molecule moves right.", 10: " The distance now shrinks by about $|\\lambda_2| = 0.9$ per step.", 80: " $0.9^{80} \\approx 2\\times10^{-4}$: the chain has forgotten its start."}.get(s_, ""))
    An.show(ax.bar(range(N + 1), p, width=.6, color=BLUE, alpha=.85))
An.save()

fig, ax = panels(1, w=5.8, h=3.2); K = 80; dl, dp = [], []; pl = np.zeros(N + 1); pl[N] = 1; pp = pl.copy()
for k in range(K + 1): dl.append(np.abs(pl - st).sum()); dp.append(np.abs(pp - st).sum()); pl, pp = PL @ pl, P0 @ pp
ks = np.arange(K + 1); ax.semilogy(ks, dp, color=ORANGE, label="periodic chain"); ax.semilogy(ks, dl, "o", color=BLUE, ms=3.5, label="lazy chain"); C = dl[60] / .9**60; ax.semilogy(ks, C * .9**ks, "--", color=MUTED, lw=1.2, label=f"${C:.2f}\\,(0.9)^k$")
ax.set_xlabel("step $k$"); ax.set_ylabel("$\\|\\mathbf{p}_k - \\mathbf{p}\\|_1$"); ax.legend(fontsize=9); save("ehrenfest-rate"); print("ehrenfest C", C, dl[20] / .9**20)

# Moran fixation and absorption times
def moran(M, r):
    P = np.zeros((M + 1, M + 1))
    for i in range(1, M):
        b = r * i / (r * i + M - i) * (M - i) / M; d = (M - i) / (r * i + M - i) * i / M; P[i + 1, i], P[i - 1, i], P[i, i] = b, d, 1 - b - d
    P[0, 0] = P[M, M] = 1; return P
M = 10; fig, ax = panels(2, w=8.6, h=3.2); T = np.arange(1, M); ii = np.linspace(0, M, 200)
for r, col in ((1.0, INK), (1.1, BLUE), (1.5, ORANGE)):
    P = moran(M, r); Q, R = P[np.ix_(T, T)], P[np.ix_([0, M], T)]; B = np.linalg.solve((np.eye(M - 1) - Q).T, R.T).T; tau = np.linalg.solve(np.eye(M - 1) - Q.T, np.ones(M - 1))
    ax[0].plot(T, B[1], "o", color=col, ms=5); ax[0].plot(ii, ii / M if r == 1 else (1 - r**-ii) / (1 - r**-M), color=col, lw=1.3, label=f"$r = {r}$"); ax[1].plot(T, tau, "o-", color=col, ms=5, lw=1.3, label=f"$r = {r}$")
ax[0].set_xlabel("copies of A at the start, $i$"); ax[0].set_ylabel("probability that A fixes"); ax[0].legend(fontsize=9); ax[1].set_xlabel("copies of A at the start, $i$"); ax[1].set_ylabel("expected steps to absorption"); ax[1].legend(fontsize=9); save("fixation")

# Gillespie, step by step, for N = 6 gates
al, be, Ng = .3157, .07582, 6; rng = np.random.default_rng(6); x, t = 1, 0.0; ev = []
while len(ev) < 8:
    a = np.array([al * (Ng - x), be * x]); c = np.cumsum(a); u1, u2 = rng.random(2); tau = -np.log(1 - u1) / c[-1]; r = int(np.searchsorted(c, u2 * c[-1], side="right")); ev.append((t, x, a, u1, tau, u2, r)); t += tau; x += 1 if r == 0 else -1
fig, ax = panels(1, w=6.4, h=3.3); ax.set_xlim(0, t * 1.04); ax.set_ylim(-.3, Ng + .3); ax.set_xlabel("time (ms)"); ax.set_ylabel("open gates $O$"); ax.set_yticks(range(Ng + 1)); An = Anim("gillespie", fig)
An.step(f"Start: $O = 1$ of {Ng} gates open, at $-25$ mV, where $\\alpha_n = 0.316$ and $\\beta_n = 0.0758$ per ms."); An.show(ax.plot(0, 1, "o", color=INK, ms=6), keep=True)
for k, (t0, x0, a, u1, tau, u2, r) in enumerate(ev):
    a0 = a.sum(); x1 = x0 + (1 if r == 0 else -1)
    An.step(f"Event {k + 1}. In state $O = {x0}$: opening has propensity ${a[0]:.3f}$, closing ${a[1]:.3f}$, total $a_0 = {a0:.3f}$ per ms. "
            f"$u_1 = {u1:.3f}$ gives the wait $-\\ln(1 - u_1)/a_0 = {tau:.3f}$ ms. $u_2 a_0 = {u2 * a0:.3f}$ is " + (f"below {a[0]:.3f}, so a gate opens." if r == 0 else f"above {a[0]:.3f}, so a gate closes."))
    An.show(ax.plot([t0, t0 + tau], [x0, x0], color=BLUE, lw=2), ax.plot([t0 + tau, t0 + tau], [x0, x1], color=BLUE, lw=2), ax.plot(t0 + tau, x1, "o", color=BLUE, ms=6), keep=True)
    An.show(ax.annotate(f"wait {tau:.2f} ms", (t0 + tau / 2, x0), (t0 + tau / 2, x0 + (.55 if x1 > x0 else -.55)), ha="center", fontsize=9, color=ORANGE))
An.save(); print("gillespie events", [(round(e[0], 3), e[1], e[6]) for e in ev], t)

# mean field: gates (affine) and dimerization (quadratic)
fig, ax = panels(2, w=8.6, h=3.3); Nc, O0 = 50, 16; G = np.zeros((Nc + 1, Nc + 1))
for o in range(Nc + 1):
    if o < Nc: G[o + 1, o] += al * (Nc - o)
    if o > 0: G[o - 1, o] += be * o
    G[o, o] = -(al * (Nc - o) + be * o)
tg = np.linspace(0, 10, 101); q0 = np.zeros(Nc + 1); q0[O0] = 1; Em = np.array([np.arange(Nc + 1) @ expm(G * s) @ q0 for s in tg]); ninf, tn = al / (al + be), 1 / (al + be); ode = Nc * (ninf - (ninf - O0 / Nc) * np.exp(-tg / tn))
rng = np.random.default_rng(3)
for k in range(3):
    x, s, ts, xs = O0, 0.0, [0.0], [O0]
    while True:
        a = np.array([al * (Nc - x), be * x]); s += -np.log(1 - rng.random()) / a.sum()
        if s > 10: break
        x += 1 if rng.random() * a.sum() < a[0] else -1; ts.append(s); xs.append(x)
    ts.append(10); xs.append(x); ax[0].step(ts, xs, where="post", color=LINE, lw=1)
ax[0].plot(tg, Em, color=BLUE, lw=2.5, label="exact mean"); ax[0].plot(tg, ode, "--", color=ORANGE, lw=2, label="$N\\,n(t)$, gate equation"); ax[0].set_xlabel("time (ms)"); ax[0].set_ylabel("open gates"); ax[0].legend(fontsize=9, loc="lower right"); print("gates max diff", np.abs(Em - ode).max())
X0, c1, c2 = 10, .05, .1; ys = np.arange(X0 // 2 + 1); xs_ = X0 - 2 * ys; Gd = np.zeros((ys.size, ys.size))
for j, (x, y) in enumerate(zip(xs_, ys)):
    a1, a2 = c1 * x * (x - 1) / 2, c2 * y
    if j + 1 < ys.size: Gd[j + 1, j] += a1
    if j > 0: Gd[j - 1, j] += a2
    Gd[j, j] = -(a1 + a2)
td = np.linspace(0, 20, 201); q0 = np.zeros(ys.size); q0[0] = 1; Ed = np.array([xs_ @ expm(Gd * s) @ q0 for s in td]); od = solve_ivp(lambda s, x: [-c1 * x[0] * (x[0] - 1) + c2 * (X0 - x[0])], (0, 20), [X0], t_eval=td, rtol=1e-10, atol=1e-10).y[0]
ax[1].plot(td, Ed, color=BLUE, lw=2.5, label="exact mean"); ax[1].plot(td, od, "--", color=ORANGE, lw=2, label="rate equation"); ax[1].set_xlabel("time (s)"); ax[1].set_ylabel("molecules of A"); ax[1].legend(fontsize=9); save("mean-field"); print("dimer at 20", Ed[-1], od[-1])
w, V = np.linalg.eig(Gd); k = np.argmin(abs(w)); sd = V[:, k].real / V[:, k].real.sum(); print("dimer stationary mean", xs_ @ sd)

# wet and dry days: the same simulated record as the example box in the chapter
P_true = np.array([[.75, .45], [.25, .55]]); rng = np.random.default_rng(42); days = np.zeros(4 * 365, dtype=int)
for k in range(days.size - 1): days[k + 1] = rng.random() < P_true[1, days[k]]
fit, test = days[:3 * 365], days[3 * 365:]; cnt = np.zeros((2, 2)); np.add.at(cnt, (fit[1:], fit[:-1]), 1); Ph = cnt / cnt.sum(0)
edges = np.flatnonzero(np.diff(np.r_[-1, test, -1])); runs = np.diff(edges); vals = np.r_[-1, test][edges[:-1] + 1]; keep = vals == 0; keep[0] = keep[-1] = False; dry = runs[keep]
fig, ax = panels(1, w=5.8, h=3.2); s_ = np.arange(1, 16); ax.bar(s_, [np.mean(dry == k) for k in s_], color=LINE, label=f"held-out year ({dry.size} spells)"); ax.plot(s_, Ph[0, 0]**(s_ - 1) * (1 - Ph[0, 0]), "o-", color=BLUE, ms=5, label=f"geometric, $\\hat P_{{00}} = {Ph[0, 0]:.3f}$")
ax.set_xlabel("length of dry spell (days)"); ax.set_ylabel("fraction of spells"); ax.legend(fontsize=9); save("dry-spells"); print("weather", Ph, dry.mean(), dry.size)

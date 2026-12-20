from common import *
from scipy.optimize import brentq
f = lambda x: x - np.cos(x); r = brentq(f, 0, 1)

fig, (ax, bx) = plt.subplots(2, 1, figsize=(6.4, 4.6), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]}); A = Anim("bisection", fig)
x = np.linspace(-0.05, 1.05, 300); ax.axhline(0, color=MUTED, lw=.8); ax.plot(x, f(x), color=BLUE, label="$f(x) = x - \\cos x$"); ax.set_ylabel("$f(x)$"); ax.legend(loc="upper left", fontsize=9)
bx.set_ylim(7.6, -.6); bx.set_yticks(range(7)); bx.set_ylabel("step"); bx.set_xlabel("$x$"); bx.set_xlim(-.05, 1.05)
a, b = 0.0, 1.0
A.step(f"Start: $f(0) = {f(0):.4f}$ and $f(1) = {f(1):.4f}$ have opposite signs, so a root lies in $[0, 1]$.")
A.show(ax.axvspan(a, b, color=BLUE, alpha=.12, lw=0), ax.plot([a, b], [f(a), f(b)], "o", color=INK, ms=6))
A.show(bx.plot([a, b], [0, 0], color=BLUE, lw=6, alpha=.45, solid_capstyle="butt"), keep=True)
for k in range(1, 7):
    m = (a + b) / 2; fm = f(m); right = f(a) * fm > 0
    A.step(f"Step {k}: $m = {m:g}$ and $f(m) = {fm:+.4f}$. " + (f"$f(m)$ has the sign of $f(a)$, so the root is in the right half: keep $[{m:g}, {b:g}]$." if right else f"$f(m)$ has the sign of $f(b)$, so the root is in the left half: keep $[{a:g}, {m:g}]$."))
    A.show(ax.axvspan(a, b, color=BLUE, alpha=.12, lw=0), ax.plot([a, b], [f(a), f(b)], "o", color=INK, ms=6), ax.plot(m, fm, "o", color=ORANGE, ms=9, mec="w"), ax.plot([m, m], [0, fm], ":", color=ORANGE, lw=1.4))
    a, b = (m, b) if right else (a, m)
    A.show(bx.plot([a, b], [k, k], color=BLUE, lw=6, alpha=.45, solid_capstyle="butt"), keep=True); A.show(bx.plot(m, k - 1, "|", color=ORANGE, ms=12, mew=2), keep=True)
A.step(f"After 6 steps the root is trapped in $[{a:g}, {b:g}]$, an interval of width $2^{{-6}} = {b - a:g}$. The root is $r = {r:.6f}$.")
A.show(ax.axvspan(a, b, color=BLUE, alpha=.12, lw=0), ax.plot(r, 0, "*", color=INK, ms=13), ax.plot([a, b], [f(a), f(b)], "o", color=INK, ms=6))
A.save()

fig, ax = panels(4, w=8.8, h=2.7)
for A, s in zip(ax, (.6, -.6, 1.3, -1.25)):
    g = lambda x: 1 + s * (x - 1) + .12 * np.sign(s) * (x - 1)**2 * (abs(s) < 1); xs = np.linspace(-.4, 2.4, 100)
    A.plot(xs, g(xs), color=BLUE); A.plot(xs, xs, color=MUTED, lw=1); z = .0 if abs(s) < 1 else .85; path = [(z, z)]
    for _ in range(9): w = g(z); path += [(z, w), (w, w)]; z = w
    P = np.array(path); A.plot(P[:, 0], P[:, 1], color=ORANGE, lw=1.3); A.plot(*P[0], "o", color=ORANGE, ms=7, mec="w")
    A.set_xlim(-.4, 2.4); A.set_ylim(-.4, 2.4); A.set_aspect("equal"); A.set_xlabel("$x_n$")
    A.set_title(f"$g'(r) = {s}$\n" + ("converges" if abs(s) < 1 else "diverges"), fontsize=10)
ax[0].set_ylabel("$x_{n+1}$"); save("cobweb")

# Newton's method on x^2 - 2 from x0 = 1: the worked example (table) in the chapter
F = lambda x: x * x - 2; r2 = 2**.5
fig, (ax, bx) = plt.subplots(2, 1, figsize=(6.4, 4.8), gridspec_kw={"height_ratios": [2.2, 1.3]}); A = Anim("newton", fig)
x = np.linspace(.9, 1.65, 300); ax.axhline(0, color=MUTED, lw=.8); ax.plot(x, F(x), color=BLUE, label="$f(x) = x^2 - 2$")
ax.set_xlim(.9, 1.65); ax.set_ylim(-1.3, 0.8); ax.set_xlabel("$x$"); ax.set_ylabel("$f(x)$"); ax.legend(loc="upper left", fontsize=9)
bx.set_yscale("log"); bx.set_xlim(-.5, 4.5); bx.set_ylim(1e-13, 1); bx.set_xticks(range(5)); bx.set_xlabel("step $n$"); bx.set_ylabel("error $|e_n|$")
z = 1.0; errs = []
A.step(f"Start at $x_0 = 1$, where $f(x_0) = -1$. The error is $|x_0 - \\sqrt2| = {abs(1 - r2):.1e}$.")
A.show(ax.plot(z, F(z), "o", color=ORANGE, ms=8, mec="w"), ax.plot([z, z], [0, F(z)], ":", color=MUTED, lw=1))
A.show(bx.plot(0, abs(z - r2), "o", color=ORANGE, ms=7, mec="w"), keep=True)
for n in range(1, 5):
    w = z - F(z) / (2 * z); e = abs(w - r2)
    cap = {1: f"Step 1: the tangent at $x_0$ has slope $f'(1) = 2$ and crosses zero at $x_1 = {w:g}$. Error {e:.1e}.",
           2: f"Step 2: the tangent at $x_1 = 1.5$ crosses zero at $x_2 = {w:.7f}$. Error {e:.1e}: the number of correct digits roughly doubles.",
           3: f"Step 3: $x_3 = {w:.7f}$, error {e:.1e}. The tangent and the curve now look the same at this scale.",
           4: f"Step 4: $x_4 = {w:.7f}$, error {e:.1e}. The error is about $0.354\\,e_3^2$, as the theory predicts."}[n]
    A.step(cap)
    xs = np.array([min(z, w) - .03, max(z, w) + .03])
    A.show(ax.plot(xs, F(z) + 2 * z * (xs - z), color=ORANGE, lw=1.6), ax.plot(z, F(z), "o", color=ORANGE, ms=8, mec="w"),
           ax.plot(w, 0, "o", color=INK, ms=6), ax.plot([w, w], [0, F(w)], ":", color=MUTED, lw=1))
    A.show(ax.plot(z, F(z), "o", color=MUTED, ms=4), ax.plot(xs, F(z) + 2 * z * (xs - z), color=ORANGE, lw=1, alpha=.35), keep=True)
    A.show(bx.plot(n, e, "o", color=ORANGE, ms=7, mec="w"), bx.plot([n - 1, n], [max(abs(z - r2), 1e-13), max(e, 1e-13)], color=ORANGE, lw=1.2), keep=True)
    z = w
A.save()

fig, ax = panels(3, h=2.9)
def steps(A, F, D, z, n, lo, hi, yl):
    x = np.linspace(lo, hi, 400); A.axhline(0, color=MUTED, lw=.8); A.plot(x, F(x), color=BLUE)
    for k in range(n):
        w = z - F(z) / D(z); A.plot([z, w], [F(z), 0], color=ORANGE, lw=1.3); A.plot([z, z], [0, F(z)], ":", color=MUTED, lw=1); A.plot(z, F(z), "o", color=ORANGE, ms=6, mec="w"); z = w
    A.set_xlim(lo, hi); A.set_ylim(*yl); A.set_xlabel("$x$")
steps(ax[0], np.arctan, lambda x: 1 / (1 + x * x), 1.5, 3, -3.4, 5.5, (-1.8, 1.8)); ax[0].set_title("jumps away", fontsize=10)
steps(ax[1], lambda x: x**3 - 3 * x + 3, lambda x: 3 * x * x - 3, 1.12, 1, -3, 2.2, (-5, 7)); ax[1].set_title("flat tangent", fontsize=10)
steps(ax[2], lambda x: x**3 - 2 * x + 2, lambda x: 3 * x * x - 2, 0., 4, -2, 1.6, (-2, 4)); ax[2].set_title("cycles", fontsize=10); save("newton-fails")

# Secant method on x - cos x from x0 = 0, x1 = 1
fig, ax = panels(1, w=6.2, h=3.8); A = Anim("secant", fig)
x = np.linspace(-.05, 1.1, 200); ax.axhline(0, color=MUTED, lw=.8); ax.plot(x, f(x), color=BLUE, label="$f(x) = x - \\cos x$")
ax.set_xlim(-.05, 1.1); ax.set_ylim(-1.15, .6); ax.set_xlabel("$x$"); ax.set_ylabel("$f(x)$"); ax.legend(loc="upper left", fontsize=9)
a, b = 0., 1.
A.step(f"Start with two guesses: $x_0 = 0$, $f(x_0) = {f(0):.4f}$, and $x_1 = 1$, $f(x_1) = {f(1):.4f}$.")
A.show(ax.plot([a, b], [f(a), f(b)], "o", color=INK, ms=7, mec="w"))
for k in range(2, 6):
    w = b - f(b) * (b - a) / (f(b) - f(a)); sl = (f(b) - f(a)) / (b - a); lo, hi = min(a, b, w) - .05, max(a, b, w) + .05
    A.step(f"Step {k - 1}: the line through $x_{{{k-2}}}$ and $x_{{{k-1}}}$ crosses zero at $x_{{{k}}} = {w:.7f}$, error {abs(w - r):.1e}.")
    A.show(ax.plot([lo, hi], [f(a) + sl * (lo - a), f(a) + sl * (hi - a)], color=ORANGE, lw=1.5),
           ax.plot([a, b], [f(a), f(b)], "o", color=INK, ms=7, mec="w"), ax.plot(w, 0, "o", color=ORANGE, ms=8, mec="w"),
           ax.plot([w, w], [0, f(w)], ":", color=MUTED, lw=1))
    A.show(ax.plot([lo, hi], [f(a) + sl * (lo - a), f(a) + sl * (hi - a)], color=ORANGE, lw=1, alpha=.35), keep=True)
    a, b = b, w
A.save()

# Fixed-point iteration x = cos x from x0 = -1 (the default of the example box)
fig, ax = panels(1, w=5.2, h=4.6); A = Anim("cobweb-cos", fig)
g = np.linspace(-1.2, 1.2, 200); ax.plot(g, np.cos(g), color=BLUE, label="$y = \\cos x$"); ax.plot(g, g, color=MUTED, lw=1, label="$y = x$")
ax.set_xlim(-1.2, 1.2); ax.set_ylim(-1.2, 1.2); ax.set_aspect("equal"); ax.set_xlabel("$x_n$"); ax.set_ylabel("$x_{n+1}$"); ax.legend(loc="lower right", fontsize=9)
z = -1.0
A.step("Start at $x_0 = -1$, on the line $y = x$.")
A.show(ax.plot(z, z, "o", color=ORANGE, ms=8, mec="w"))
for n in range(1, 9):
    w = np.cos(z)
    A.step(f"Step {n}: up (or down) to the curve gives $x_{{{n}}} = \\cos x_{{{n-1}}} = {w:.4f}$, then across to the line. Error {abs(w - r):.1e}" + (". The iterates now lie on both sides of the root, so the path spirals." if n == 2 else "."))
    A.show(ax.plot([z, z, w], [z, w, w], color=ORANGE, lw=1.4), keep=True)
    A.show(ax.plot(w, w, "o", color=ORANGE, ms=8, mec="w"))
    z = w
A.step(f"The iterates spiral in to $r = {r:.6f}$. The slope there is $g'(r) = -\\sin r \\approx {-np.sin(r):.3f}$: negative, so the path spirals, and less than 1 in size, so it converges.")
A.show(ax.plot(r, r, "*", color=INK, ms=13))
A.save()

fig, ax = panels(2, h=2.7, sharey=True); x = np.linspace(-1, 1, 100)
for A, s in zip(ax, (1.6, .25)):
    A.fill_between(x, s * x - .12, s * x + .12, color=BLUE, alpha=.18, lw=0); A.plot(x, s * x, color=BLUE); A.axhline(0, color=MUTED, lw=.8)
    A.plot([-.12 / s, .12 / s], [0, 0], color=ORANGE, lw=5, solid_capstyle="round"); A.set_ylim(-.8, .8); A.set_title("steep: well-conditioned" if s > 1 else "shallow: ill-conditioned", fontsize=10); A.set_xlabel("$x$")
note(ax[1], "possible roots", (.3, .02), (.45, .55)); save("root-conditioning")

e, E = .6, 1.1; fig, ax = panels(2, w=8.4, h=3.6); t = np.linspace(0, 2 * np.pi, 300); A = ax[0]; clean(A); A.set_aspect("equal")
A.plot(np.cos(t), np.sin(t), color=LINE, lw=1.2); A.plot(np.cos(t), .8 * np.sin(t), color=BLUE)
P, Q = (np.cos(E), .8 * np.sin(E)), (np.cos(E), np.sin(E)); A.plot([0, Q[0]], [0, Q[1]], color=MUTED, lw=1.2); A.plot([Q[0]] * 2, [0, Q[1]], ":", color=MUTED, lw=1.2); A.plot([0, 1], [0, 0], color=MUTED, lw=1)
A.plot([e, P[0]], [0, P[1]], color=ORANGE, lw=1.3); s = np.linspace(0, E, 40); A.plot(.2 * np.cos(s), .2 * np.sin(s), color=INK, lw=1.2); A.text(.27, .13, "$E$", fontsize=13)
A.plot(*P, "o", color=ORANGE, ms=9, mec="w"); A.plot(e, 0, "*", color=INK, ms=12); A.text(e + .03, -.16, "planet", ha="center", fontsize=9.5); A.text(P[0] - .06, P[1] - .04, "satellite", ha="right", fontsize=9.5); A.text(0, -.14, "center", ha="center", fontsize=9.5); A.plot(0, 0, ".", color=INK)
for q, col in ((0, MUTED), (.3, AQUA), (.6, BLUE), (.9, ORANGE)): ax[1].plot(t, t - q * np.sin(t), color=col, label=f"$e = {q}$", lw=1.2 if q == 0 else 2)
ax[1].set_xlabel("$E$"); ax[1].set_ylabel("$M = E - e\\,\\sin E$"); ax[1].legend(); save("kepler")

fig, ax = panels(1, w=5.4, h=4.4); t = np.linspace(0, 2 * np.pi, 300); ax.plot(2 * np.cos(t), 2 * np.sin(t), color=BLUE, label="$x^2 + y^2 = 4$"); x = np.linspace(-2.4, 1.25, 200); ax.plot(x, np.exp(x) - 1, color=AQUA, label="$y = e^x - 1$")
for z, lab in (((1., 1.), "Newton iterates"), ((-1., -1.), None)):
    z = np.array(z); pts = [z]
    for _ in range(6): z = z + np.linalg.solve([[2 * z[0], 2 * z[1]], [-np.exp(z[0]), 1]], [4 - z @ z, np.exp(z[0]) - 1 - z[1]]); pts.append(z)
    P = np.array(pts); ax.plot(P[:, 0], P[:, 1], "o-", color=ORANGE, lw=1.3, ms=6, mec="w", label=lab); ax.text(P[0, 0] + .1, P[0, 1] - .12, "start", fontsize=9.5)
ax.set_aspect("equal"); ax.set_xlabel("$x$"); ax.set_ylabel("$y$"); ax.legend(loc="lower right", fontsize=9); save("newton-2d")

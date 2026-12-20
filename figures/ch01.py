from common import *
import matplotlib.patches as mp
fig, ax = panels(1, w=7, h=3.3); clean(ax); ax.set_xlim(0, 10); ax.set_ylim(0, 4.6)
box(ax, 5, 4.1, "Scientific question", 2.8); box(ax, 1.9, 2.5, "Model-driven\nequations, mechanism", 3, 1, fc="#dceafb"); box(ax, 8.1, 2.5, "Data-driven\nmeasurements, patterns", 3, 1, fc="#fde6d9")
box(ax, 5, 1.25, "Compute", 1.8); box(ax, 5, .3, "Verify and validate", 2.8, .55, fc="#d9f4ee")
arrow(ax, (3.7, 3.9), (2.3, 3.1)); arrow(ax, (6.3, 3.9), (7.7, 3.1)); arrow(ax, (2.6, 1.95), (4.0, 1.35)); arrow(ax, (7.4, 1.95), (6.0, 1.35)); arrow(ax, (5, .88), (5, .6))
arrow(ax, (3.45, 2.6), (6.55, 2.6)); arrow(ax, (6.55, 2.4), (3.45, 2.4)); ax.text(5, 2.78, "predictions", ha="center", fontsize=9); ax.text(5, 2.08, "parameters", ha="center", fontsize=9)
ax.plot([6.45, 10.3, 10.3], [.3, .3, 4.1], color=MUTED, lw=1.5); arrow(ax, (10.3, 4.1), (6.45, 4.1)); ax.set_xlim(0, 10.6); ax.text(8.4, .5, "revise the question or the model", fontsize=9, ha="center"); save("framework")

fig, ax = panels(1, w=6.4, h=1.7); clean(ax); ax.set_xlim(-.4, 6.2); ax.set_ylim(-.9, 1.7)
for k in range(6):
    ax.add_patch(mp.Rectangle((k, 0), 1, .7, fc="#dceafb" if 1 <= k < 4 else "#f4f6f8", ec=MUTED)); ax.text(k + .5, .35, f"{k/5:.1f}", ha="center", va="center"); ax.text(k + .5, .95, k, ha="center", fontsize=9); ax.text(k + .5, -.3, k - 6, ha="center", fontsize=9, color=MUTED)
ax.annotate("", (1, 1.25), (4, 1.25), arrowprops=dict(arrowstyle="|-|,widthA=.25,widthB=.25", color=BLUE)); ax.text(2.5, 1.45, "x[1:4]", ha="center", family="monospace"); save("indexing")

fig, ax = panels(1, w=6.4, h=2.1); clean(ax); ax.set_xlim(-2.4, 6); ax.set_ylim(-1.5, 2.3); ax.set_aspect("equal")
for i in range(2):
    for j in range(3): ax.add_patch(mp.Rectangle((j, 1 - i), 1, 1, fc="#f4f6f8", ec=MUTED)); ax.text(j + .5, 1.5 - i, 3 * i + j + 1, ha="center", va="center")
for j, v in enumerate((5, 7, 9)): ax.add_patch(mp.Rectangle((j, -1.4), 1, .8, fc="#dceafb", ec=BLUE)); ax.text(j + .5, -1, v, ha="center", va="center")
for i, v in enumerate((6, 15)): ax.add_patch(mp.Rectangle((3.6, 1 - i), 1, 1, fc="#fde6d9", ec=ORANGE)); ax.text(4.1, 1.5 - i, v, ha="center", va="center")
arrow(ax, (-.3, 1.9), (-.3, .1)); ax.text(-.5, 1, "axis 0", ha="right", va="center"); arrow(ax, (0.1, 2.15), (2.9, 2.15)); ax.text(3.05, 2.2, "axis 1", va="center"); ax.text(-.5, -1, "sum(axis=0)", ha="right", va="center", family="monospace", fontsize=9); ax.text(4.8, 1, "sum(axis=1)", va="center", family="monospace", fontsize=9); ax.set_xlim(-2.8, 7.2); save("axes")

import struct
bits = f"{struct.unpack('>Q', struct.pack('>d', .1))[0]:064b}"
fig, ax = panels(1, w=8.6, h=1.6); clean(ax); ax.set_xlim(-.5, 64.5); ax.set_ylim(-2.2, 3.4)
for k, ch in enumerate(bits):
    col = "#e3d9fb" if k == 0 else "#fde6d9" if k < 12 else "#dceafb"
    ax.add_patch(mp.Rectangle((k, 0), 1, 1.8, fc=col, ec="w", lw=1)); ax.text(k + .5, .85, ch, ha="center", va="center", fontsize=8.5, family="monospace")
ax.text(.5, 2.2, "sign", ha="center", fontsize=9); ax.text(6.5, 2.2, "exponent (11)", ha="center", fontsize=9); ax.text(38, 2.2, "fraction (52)", ha="center", fontsize=9)
ax.text(6.5, -1.1, f"{int(bits[1:12], 2)} = 1023 − 4", ha="center", fontsize=9); ax.text(38, -1.1, "1001 repeats, then rounds up at the last place", ha="center", fontsize=9); save("bits")

fig, ax = panels(1, w=8.2, h=1.35); v = sorted((1 + k / 8) * 2.0**e for e in range(-2, 3) for k in range(8)); ax.vlines(v, 0, 1, color=BLUE, lw=1.4); ax.axhline(0, color=MUTED, lw=1)
for e in range(-2, 4): ax.axvline(2.0**e, 0, 1, color=ORANGE, lw=2) if e < 3 else None
ax.set_yticks([]); ax.spines["left"].set_visible(False); ax.set_xticks([.25, .5, 1, 2, 4, 7.5]); ax.set_xticklabels(["¼", "½", "1", "2", "4", "7.5"]); ax.set_xlim(0, 7.8); save("spacing")

fig, ax = panels(1); x = np.logspace(-8, 0, 400); ex = 2 * (np.sin(x / 2) / x)**2; d = (1 - np.cos(x)) / x**2
import math
from fractions import Fraction
true = np.array([float(sum(Fraction((-1)**(k + 1), math.factorial(2 * k)) * Fraction(z)**(2 * k - 2) for k in range(1, 10))) for z in x])
ax.loglog(x, np.maximum(abs(d / true - 1), 1e-17), ".", color=ORANGE, ms=4, label="direct: $(1-\\cos x)/x^2$"); ax.loglog(x, np.maximum(abs(ex / true - 1), 1e-17), ".", color=BLUE, ms=4, label="rewritten: $2\\,\\sin^2(x/2)/x^2$"); ax.loglog(x, np.minimum(4 * 1.1e-16 / x**2, 1), "--", color=MUTED, lw=1.3, label="prediction $4u/x^2$")
ax.set_xlabel("$x$"); ax.set_ylabel("relative error"); ax.legend(fontsize=9); ax.set_ylim(1e-18, 10); save("cancellation")

fig, ax = panels(1, w=6, h=3.6); n = np.logspace(.3, 6, 200)
for y, l, col, yy in ((np.log2(n), "$\\log n$", GREEN, 0), (n, "$n$", AQUA, 0), (n * np.log2(n), "$n\\,\\log n$", VIOLET, 0), (n**2, "$n^2$", ORANGE, 0), (n**3, "$n^3$", BLUE, 0)):
    ax.loglog(n, y, color=col); ax.text(1.25e6, y[-1] * (.4 if l == "$n$" else 1.6 if "log n" in l and "n\\," in l else 1), l, va="center", fontsize=11)
ax.axhline(1e9, ls="--", color=MUTED, lw=1.3); ax.text(2.2, 2.2e9, "one second at $10^9$ per second", fontsize=9); ax.set_xlabel("problem size $n$"); ax.set_ylabel("operations"); ax.set_xlim(2, 2e7); save("growth")

fig, ax = panels(1, w=6.4, h=2.1); clean(ax); ax.set_xlim(-2.2, 7); ax.set_ylim(-2.1, 1.2)
for k in range(6): ax.add_patch(mp.Rectangle((k, 0), 1, .8, fc="#dceafb" if k < 3 else "#f4f6f8", ec=MUTED)); ax.text(k + .5, .4, k, ha="center", va="center")
for k in range(3): ax.add_patch(mp.Rectangle((k + 3.6, -1.9), 1, .8, fc="#fde6d9", ec=ORANGE)); ax.text(k + 4.1, -1.5, k, ha="center", va="center")
ax.text(-.2, .4, "x", ha="right", va="center", family="monospace"); ax.text(1.2, -1.5, "x[:3]\na view", ha="center", va="center", fontsize=9.5); arrow(ax, (1.2, -1.0), (1.4, -.05)); ax.text(3.4, -1.5, "copy", ha="right", va="center", fontsize=9.5); save("views")

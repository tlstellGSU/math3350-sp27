from common import *
fig, ax = panels(1, w=6.2, h=3.0); clean(ax); ax.set_xlim(0, 10); ax.set_ylim(0, 7.2)
rows = [(0, "C:\\Users\\ada   or   /Users/ada", "home folder, ~", MUTED), (1, "math3350", "working directory, .", BLUE), (2, "ch01", "", INK), (3, "cooling.py", "ch01/cooling.py", ORANGE), (3, "data.csv", "ch01/data.csv", INK), (2, "ch02", "", INK), (3, "roots.py", "ch02/roots.py", INK), (1, "Downloads", "../Downloads", INK)]
for k, (lv, name, note, col) in enumerate(rows):
    y = 6.7 - .85 * k; x = .3 + 1.1 * lv
    if lv: ax.plot([x - .75, x - .75, x - .15], [y + .55, y, y], color=LINE, lw=1.3)
    folder = "." not in name or name.startswith("C:")
    ax.text(x, y, ("▸ " if folder else "") + name, va="center", fontsize=10.5, color=col, family="monospace", fontweight="bold" if col in (BLUE, ORANGE) else "normal")
    if note: ax.text(6.4, y, note, va="center", fontsize=9.5, color=col if col != INK else MUTED, family="monospace" if "/" in note else None)
save("folder-tree")

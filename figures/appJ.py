from common import *
fig, ax = panels(1, w=6.4, h=2.4); clean(ax); ax.set_xlim(-.4, 7.6); ax.set_ylim(-1.55, .9)
main_x = [0, 1, 2, 5.5, 6.5]; br_x = [3, 4]
ax.plot([0, 6.5], [0, 0], color=BLUE, lw=2.4, zorder=1)
ax.plot([2, 2.6, 3, 4, 4.9, 5.5], [0, -1, -1, -1, -1, 0], color=ORANGE, lw=2.4, zorder=1)
for x in main_x: ax.plot(x, 0, "o", color=BLUE, ms=13, mec="w", mew=2, zorder=3)
for x in br_x: ax.plot(x, -1, "o", color=ORANGE, ms=13, mec="w", mew=2, zorder=3)
ax.text(-.35, .38, "main", color=INK, fontsize=10.5, family="monospace")
ax.text(3, -1.45, "add-function", color=INK, fontsize=10.5, family="monospace", ha="left")
ax.annotate("branch", (2.35, -.5), (1.2, -.85), fontsize=9.5, color=INK, arrowprops=dict(arrowstyle="-", color=MUTED, lw=1))
ax.annotate("pull request,\nreviewed and merged", (5.2, -.5), (5.7, -1.2), fontsize=9.5, color=INK, arrowprops=dict(arrowstyle="-", color=MUTED, lw=1))
ax.text(5.5, .38, "merge commit", fontsize=9.5, color=INK, ha="center")
ax.text(3.5, -.62, "two commits", fontsize=9.5, color=INK, ha="center")
save("git-branches")

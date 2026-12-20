"""Shared style for the method figures. The style is the one the live boxes use (static/worker.js)."""
import re
import sys
from pathlib import Path

import matplotlib
if "ipykernel" not in sys.modules:     # a script: draw to files only; in a notebook, keep the inline display
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("out")
_web = Path(__file__).resolve().parent.parent / "static/worker.js"
if _web.exists():      # in the course repository: use the style of the example boxes on the website
    exec(re.search(r"^_STYLE = \{.*?^ +\"image.cmap\".*?\}$", _web.read_text(encoding="utf-8"), re.S | re.M)[0])
else:                  # anywhere else: the same style, copied here
    _STYLE = {"axes.prop_cycle": "cycler('color', ['#257de0', '#f47230', '#00b894', '#6a4ce2', '#f2a600', '#008a17'])",
              "lines.linewidth": 2, "lines.markersize": 5, "axes.grid": True, "grid.color": "#e6e9ec", "grid.linewidth": 0.8,
              "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#9aa5b0",
              "axes.titlesize": "medium", "xtick.color": "#4a5560", "ytick.color": "#4a5560", "legend.frameon": False,
              "image.cmap": "Blues"}
plt.rcParams.update(_STYLE)
plt.rcParams.update({"font.size": 10.5, "mathtext.fontset": "cm", "svg.hashsalt": "math3350", "axes.grid": False})
BLUE, ORANGE, AQUA, VIOLET, YELLOW, GREEN = "#257de0", "#f47230", "#00b894", "#6a4ce2", "#f2a600", "#008a17"
INK, MUTED, LINE = "#24303c", "#5b6875", "#c8d1d9"


def panels(n=1, w=None, h=3.1, **kw):
    """n panels side by side."""
    return plt.subplots(1, n, figsize=(w or {1: 5.6, 2: 8}.get(n, 8.6), h), **kw)


def clean(ax):
    """A bare canvas for diagrams."""
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_facecolor("none")


def note(ax, text, xy, xytext, **kw):
    kw = {"color": INK, "fontsize": 10, "ha": "center", "va": "center", **kw}
    ax.annotate(text, xy, xytext, arrowprops=dict(arrowstyle="->", color=MUTED, lw=1), **kw)


def box(ax, x, y, text, w=1.6, h=0.7, fc="#eef3f8", ec=LINE, **kw):
    ax.add_patch(matplotlib.patches.FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=1.2))
    ax.text(x, y, text, ha="center", va="center", **{"fontsize": 10, "color": INK, **kw})


def arrow(ax, a, b, color=MUTED, lw=1.5, style="->", **kw):
    return ax.annotate("", b, a, arrowprops=dict(arrowstyle=style, color=color, lw=lw, shrinkA=0, shrinkB=0, **kw))


def save(name, fig=None):
    fig = fig or plt.gcf()
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.svg", metadata={"Date": None})
    fig.savefig(OUT / f"{name}.png", dpi=110)
    plt.close(fig)


def _flat(items):
    for a in items:
        if isinstance(a, (list, tuple)) or type(a).__name__.endswith("Container"):
            yield from _flat(list(a))
        elif a is not None:
            yield a


class Anim:
    """A step-through animation: one figure whose artists are tagged with the steps in which they are visible.

    Usage: k = A.step("caption"); A.show(artists) shows them in step k only,
    A.show(artists, keep=True) from step k on, A.show(artists, until=j) in steps k..j.
    Artists never passed to show() form the background, visible in every step.
    save() writes NAME.svg and NAME.png (the last step, for notebooks and the no-script view),
    NAME.anim.svg (every artist, tagged) and NAME.json (the captions).
    """

    def __init__(self, name, fig=None):
        self.name, self.fig, self.caps, self.tagged = name, fig or plt.gcf(), [], []

    def step(self, caption):
        self.caps.append(caption)
        return len(self.caps) - 1

    def show(self, *artists, keep=False, until=None):
        k = len(self.caps) - 1
        assert k >= 0, "call step() before show()"
        end = 10**6 if keep else (k if until is None else until)
        self.tagged += [(a, k, end) for a in _flat(artists)]

    def save(self):
        import json
        n, fig = len(self.caps), self.fig
        last = n - 1
        for i, (a, k0, k1) in enumerate(self.tagged):
            gid = f"anim-{k0}-{min(k1, last)}-{i}"
            a.set_gid(gid)
            if getattr(a, "arrow_patch", None) is not None:
                a.arrow_patch.set_gid(gid + "a")
        fig.tight_layout()
        for a, k0, k1 in self.tagged:
            a.set_visible(k0 <= last <= k1)
        fig.savefig(OUT / f"{self.name}.svg", metadata={"Date": None})
        fig.savefig(OUT / f"{self.name}.png", dpi=110)
        for a, k0, k1 in self.tagged:
            a.set_visible(True)
        fig.savefig(OUT / f"{self.name}.anim.svg", metadata={"Date": None})
        (OUT / f"{self.name}.json").write_text(json.dumps(self.caps, ensure_ascii=False), encoding="utf-8")
        plt.close(fig)

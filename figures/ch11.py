from common import *

# Flow charts for Chapter 11. Blue boxes are steps, orange boxes are questions, green boxes are checks.
KIND = {"step": "#dceafb", "ask": "#fde6d9", "check": "#d9f4ee"}


def edge_point(c, size, toward):
    """Where the line from the center c toward the point `toward` leaves a box of the given size."""
    (x, y), (w, h) = c, size
    dx, dy = toward[0] - x, toward[1] - y
    t = min(w / 2 / abs(dx) if dx else np.inf, h / 2 / abs(dy) if dy else np.inf)
    return x + t * dx, y + t * dy


def chart(name, nodes, edges, width=7.4, xlim=(0, 10), ylim=(0, 10), scale=0.42):
    """nodes: key -> (x, y, text, kind, w, h[, section]); edges: (from, to, label[, via points, or "down", x])."""
    size, S = {}, 1.35            # S stretches the layout vertically to make room for the section references
    nodes = {k: (v[0], v[1] * S, *v[2:]) for k, v in nodes.items()}
    edges = [(*e[:3], [(x, y * S) for x, y in e[3]]) if len(e) > 3 and e[3] != "down" else e for e in edges]
    ylim = (ylim[0] * S, ylim[1] * S)
    fig, ax = panels(1, w=width, h=(ylim[1] - ylim[0]) * scale); clean(ax); ax.set_xlim(*xlim); ax.set_ylim(*ylim)
    for k, (x, y, text, kind, w, h, *ref) in nodes.items():
        if ref:
            h += 0.42
            box(ax, x, y, "", w, h, fc=KIND[kind])
            ax.text(x, y + 0.2, text, ha="center", va="center", fontsize=9.5, color=INK)
            ax.text(x, y - h / 2 + 0.2, ref[0], ha="center", va="center", fontsize=8, color=MUTED, style="italic")
        else:
            box(ax, x, y, text, w, h, fc=KIND[kind], fontsize=9.5)
        size[k] = (w, h)
    for a, b, label, *via in edges:
        pa, pb = nodes[a][:2], nodes[b][:2]
        if via and via[0] == "down":       # straight down at x = via[1], from the bottom of a to the top of b
            x = via[1]
            path = [(x, pa[1] - size[a][1] / 2), (x, pb[1] + size[b][1] / 2)]
        else:
            pts = via[0] if via else []
            start = edge_point(pa, size[a], pts[0] if pts else pb)
            end = edge_point(pb, size[b], pts[-1] if pts else pa)
            path = [start, *pts, end]
        for p, q in zip(path[:-2], path[1:-1]):
            ax.plot([p[0], q[0]], [p[1], q[1]], color=MUTED, lw=1.5)
        arrow(ax, path[-2], path[-1])
        if label:
            p, q = path[0], path[1]
            left = q[0] < p[0] - 0.05
            if abs(q[1] - p[1]) < 0.05:     # a horizontal arrow: the label goes above it
                ax.text((p[0] + q[0]) / 2, p[1] + 0.12, label, fontsize=9, color=INK, style="italic", ha="center", va="bottom")
                continue
            ax.text((p[0] + q[0]) / 2 + (-0.15 if left else 0.15), (p[1] + q[1]) / 2 + 0.05, label, fontsize=9, color=INK,
                    style="italic", ha="right" if left else "left", va="center")
    save(name)


# 1. From a question to an answer
chart("approach", {
    "q": (5, 9.3, "A scientific question", "step", 3.0, 0.7),
    "kind": (5, 8.1, "Is it model-driven, data-driven, or both?", "ask", 4.6, 0.7),
    "model": (2.4, 6.8, "Write the equations\nof the mechanism", "step", 3.4, 0.9, "Ch. 1: the coffee example"),
    "data": (7.6, 6.8, "Plot the data first;\nhold some back", "step", 3.4, 0.9, "Ch. 3: filling in the census"),
    "method": (5, 5.4, "Choose a method; test it on a\nproblem with a known answer", "step", 4.6, 0.9, "Ch. 7: test the method before trusting it"),
    "run": (5, 4.1, "Run it; vary the step, the tolerance\nand the data used", "step", 4.6, 0.9, "Ch. 8: verify: measure the order"),
    "conv": (5, 2.8, "Does it converge, and match\nthe data held back?", "ask", 4.6, 0.9, "Ch. 8: validate a prediction"),
    "report": (5, 1.4, "Report the answer with its uncertainty", "check", 4.8, 0.7, "Ch. 3: is the trend real?"),
}, [("q", "kind", ""), ("kind", "model", "model"), ("kind", "data", "data"), ("model", "method", ""), ("data", "method", ""),
    ("method", "run", ""), ("run", "conv", ""), ("conv", "report", "yes"),
    ("conv", "method", "no", [(7.3, 2.8), (9.0, 2.8), (9.0, 5.4)])], ylim=(0.8, 9.8))

# 2. Solving f(x) = 0
chart("roots-chart", {
    "start": (5, 9.2, "Solve $f(x) = 0$", "step", 2.8, 0.7),
    "sys": (5, 8.0, "One equation, or a system?", "ask", 4.0, 0.7),
    "newton-sys": (8.0, 6.6, "Newton's method for systems:\nthe Jacobian, a good start", "step", 3.6, 0.9, "Ch. 2: systems of equations"),
    "bracket": (3.2, 6.6, "Can you find a sign change?", "ask", 3.9, 0.7),
    "brent": (1.8, 5.0, "Bracket it:\nbisection or brentq", "step", 3.0, 0.9, "Ch. 2: bisection; Brent"),
    "newton": (5.6, 5.0, "Newton or secant from a\ngood guess; limit the steps", "step", 3.6, 0.9, "Ch. 2: Newton; secant"),
    "check": (5, 3.3, "Check: the residual is small AND the steps shrink\nat the expected order; the root's condition is $1/|f'|$", "check", 7.6, 0.9, "Ch. 2: verify: how fast does it converge?"),
}, [("start", "sys", ""), ("sys", "newton-sys", "system"), ("sys", "bracket", "one"), ("bracket", "brent", "yes"),
    ("bracket", "newton", "no"), ("brent", "check", ""), ("newton", "check", ""), ("newton-sys", "check", "", "down", 8.0)], ylim=(2.6, 9.7))

# 3. Linear systems and least squares
chart("linear-chart", {
    "start": (5, 9.2, "Solve $A\\mathbf{x} = \\mathbf{b}$", "step", 2.8, 0.7),
    "over": (5, 8.0, "More equations than unknowns?", "ask", 4.4, 0.7),
    "ls": (8.1, 6.6, "Least squares by QR (lstsq),\nnot the normal equations", "step", 3.6, 0.9, "Ch. 6: least squares with QR"),
    "sparse": (3.0, 6.6, "Large, and mostly zeros?", "ask", 3.7, 0.7),
    "sp": (1.6, 5.0, "Sparse storage; spsolve\nor an iterative method", "step", 3.0, 0.9, "Ch. 5: sparse; iterative"),
    "lu": (5.2, 5.0, "LU with pivoting:\nnp.linalg.solve", "step", 3.0, 0.9, "Ch. 5: LU; pivoting"),
    "check": (5, 3.3, "Check: residual, and condition number $\\kappa$; expect to lose\nabout $\\log_{10}\\kappa$ digits; if $\\kappa$ is huge, regularize or use the SVD", "check", 8.4, 0.9, "Ch. 5: conditioning; Ch. 6: the SVD"),
}, [("start", "over", ""), ("over", "ls", "yes"), ("over", "sparse", "no"), ("sparse", "sp", "yes"), ("sparse", "lu", "no"),
    ("sp", "check", ""), ("lu", "check", ""), ("ls", "check", "", "down", 8.1)], ylim=(2.6, 9.7))

# 4. Integrals and derivatives
chart("calculus-chart", {
    "int": (2.6, 9.3, "Integrate", "step", 2.4, 0.7),
    "dim": (2.6, 8.2, "Several dimensions?", "ask", 3.0, 0.7),
    "mc": (1.2, 6.8, "Monte Carlo, with\na standard error", "step", 2.3, 0.9, "Ch. 4: Monte Carlo"),
    "form": (3.8, 6.8, "A formula you\ncan evaluate?", "ask", 2.4, 0.9),
    "quad": (1.8, 5.3, "quad, Gauss\nor Romberg", "step", 2.2, 0.9, "Ch. 4: Gauss; Romberg"),
    "samp": (4.1, 5.3, "Trapezoid or\nSimpson on samples", "step", 2.2, 0.9, "Ch. 4: measurements"),
    "check1": (2.6, 3.8, "Check: halve $h$, or double the samples;\nthe change shrinks at the expected rate", "check", 4.9, 0.9, "Ch. 4: Richardson extrapolation"),
    "der": (7.6, 9.3, "Differentiate", "step", 2.4, 0.7),
    "derq": (7.6, 8.2, "A formula, or noisy data?", "ask", 3.6, 0.7),
    "fd": (6.45, 6.5, "Formula: central\ndifference near the\nbest $h$, or SymPy", "step", 2.25, 1.2, "Ch. 4: Taylor; SymPy"),
    "noisy": (8.8, 6.5, "Noisy data: fit or\nsmooth first, then\ndifferentiate", "step", 2.25, 1.2, "Ch. 4: measurements"),
    "check2": (7.6, 4.6, "Check: halve $h$; too small\nan $h$ amplifies rounding", "check", 4.0, 0.9, "Ch. 4: smaller is not always better"),
}, [("int", "dim", ""), ("dim", "mc", "yes"), ("dim", "form", "no"), ("form", "quad", "yes"), ("form", "samp", "no: data"),
    ("quad", "check1", ""), ("samp", "check1", ""), ("mc", "check1", "", "down", 0.5),
    ("der", "derq", ""), ("derq", "fd", "formula"), ("derq", "noisy", "data"), ("fd", "check2", ""), ("noisy", "check2", "")],
    xlim=(0, 10), ylim=(3.2, 9.8))

# 5. Differential equations
chart("odes-chart", {
    "start": (5, 9.2, "A differential equation", "step", 3.4, 0.7),
    "when": (5, 8.0, "Conditions at one time, or at two ends?", "ask", 5.2, 0.7),
    "bvp": (8.1, 6.4, "Boundary values:\nfinite differences,\na linear system", "step", 3.0, 1.2, "Ch. 8: boundary value problems"),
    "stiff": (3.3, 6.5, "Stiff? (fast decay, tiny\nsteps, a slow solver)", "ask", 3.6, 0.9),
    "rk": (1.8, 4.9, "solve_ivp (RK45),\nrtol and atol set", "step", 3.0, 0.9, "Ch. 8: using solve_ivp"),
    "implicit": (5.2, 4.9, "solve_ivp with\nRadau or BDF", "step", 2.8, 0.9, "Ch. 8: stiff problems"),
    "check": (5, 3.3, "Check: tighten the tolerance or halve the step; does the answer\nchange? Is what should be conserved conserved?", "check", 8.4, 0.9, "Ch. 8: verify: measure the order"),
}, [("start", "when", ""), ("when", "bvp", "two ends"), ("when", "stiff", "one time"), ("stiff", "rk", "no"), ("stiff", "implicit", "yes"),
    ("rk", "check", ""), ("implicit", "check", ""), ("bvp", "check", "", "down", 8.1)], ylim=(2.6, 9.7))

# 6. When the answer looks wrong
chart("wrong-chart", {
    "runs": (3.4, 9.2, "Does the code run?", "ask", 3.4, 0.7),
    "err": (8.0, 9.2, "Read the last line\nof the error first", "step", 3.2, 0.9, "Ch. 1: three kinds of errors"),
    "test": (3.4, 7.7, "Does it pass a test with\na known answer?", "ask", 4.0, 0.9),
    "bug": (8.0, 7.7, "A bug: print shapes, types\nand intermediate values", "step", 3.6, 0.9, "App. B.7: debugging"),
    "order": (3.4, 6.1, "Does the error shrink with $h$\nor the tolerance, at the right order?", "ask", 5.0, 0.9),
    "method": (8.0, 6.1, "The method: rounding\n(the V-curve) or stiffness", "step", 3.4, 0.9, "Ch. 4: V-curve; Ch. 8: stiff"),
    "cond": (3.4, 4.5, "Is the problem ill-conditioned?\nAre the units and the data right?", "ask", 5.0, 0.9, "Ch. 5: conditioning"),
    "model": (3.4, 3.0, "Question the model and the data,\nnot only the code", "check", 5.0, 0.9, "Ch. 8: validate a prediction"),
}, [("runs", "err", "no"), ("runs", "test", "yes"), ("test", "bug", "no"), ("test", "order", "yes"), ("order", "method", "no"),
    ("order", "cond", "yes"), ("cond", "model", "")], ylim=(2.4, 9.8))

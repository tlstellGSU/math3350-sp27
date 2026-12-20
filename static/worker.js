let ready = null;
const say = text => postMessage({type: 'status', text});

const PRELUDE = `
import sys, io, base64, traceback, ast, os
os.environ["MPLBACKEND"] = "AGG"
_items, _ns = [], {"__name__": "__main__"}
_STYLE = {"axes.prop_cycle": "cycler('color', ['#257de0', '#f47230', '#00b894', '#6a4ce2', '#f2a600', '#008a17'])",
          "lines.linewidth": 2, "lines.markersize": 5, "axes.grid": True, "grid.color": "#e6e9ec", "grid.linewidth": 0.8,
          "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#9aa5b0",
          "axes.titlesize": "medium", "xtick.color": "#4a5560", "ytick.color": "#4a5560", "legend.frameon": False,
          "image.cmap": "Blues"}

class _Out(io.TextIOBase):
    def write(self, s):
        if _items and _items[-1]["kind"] == "text":
            _items[-1]["data"] += s
        else:
            _items.append({"kind": "text", "data": s})
        return len(s)

def _flush(*args, **kwargs):
    plt = sys.modules.get("matplotlib.pyplot")
    if plt is None:
        return
    for n in plt.get_fignums():
        b = io.BytesIO()
        plt.figure(n).savefig(b, format="png", dpi=110)
        _items.append({"kind": "image", "data": base64.b64encode(b.getvalue()).decode()})
    plt.close("all")

def _run(code):
    import json
    _items.clear()
    err, old = None, (sys.stdout, sys.stderr)
    sys.stdout = sys.stderr = _Out()
    try:
        if "matplotlib" in code:
            import matplotlib.pyplot as plt
            if plt.show is not _flush:
                plt.rcParams.update(_STYLE)
                plt.show = _flush
            import warnings, matplotlib
            warnings.filterwarnings("ignore", category=matplotlib.MatplotlibDeprecationWarning)
        tree = ast.parse(code, "<your code>")
        last = tree.body.pop() if tree.body and isinstance(tree.body[-1], ast.Expr) else None
        exec(compile(tree, "<your code>", "exec"), _ns)
        if last is not None:
            v = eval(compile(ast.Expression(last.value), "<your code>", "eval"), _ns)
            if v is not None:
                print(repr(v))
        _flush()
    except BaseException as e:
        plt = sys.modules.get("matplotlib.pyplot")
        if plt: plt.close("all")
        tb = e.__traceback__
        while tb is not None and tb.tb_frame.f_code.co_filename != "<your code>":
            tb = tb.tb_next
        err = "".join(traceback.format_exception(type(e), e, tb))
    finally:
        sys.stdout, sys.stderr = old
    return json.dumps({"items": _items, "error": err})
`;

async function boot(version) {
  say('Downloading Python (first time only)…');
  const {loadPyodide} = await import(`https://cdn.jsdelivr.net/pyodide/v${version}/full/pyodide.mjs`);
  const py = await loadPyodide();
  await py.runPythonAsync(PRELUDE);
  return py;
}

onmessage = async ({data}) => {
  try {
    ready = ready || boot(data.version);
    const py = await ready;
    say('Loading packages…');
    try { await py.loadPackagesFromImports(data.code, {messageCallback: () => {}}); } catch (e) { /* reported by _run */ }
    say('Running…');
    const run = py.globals.get('_run');
    const r = JSON.parse(run(data.code));
    postMessage({type: 'done', ...r});
  } catch (e) {
    ready = null;
    postMessage({type: 'done', items: [], error: 'Python could not start: ' + e.message});
  }
};

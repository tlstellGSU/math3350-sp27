---
title: "Setting Up Python and VS Code"
---

::: {.callout .objectives title="After this appendix you can"}
- Choose where to run your code: in the browser, in Google Colab, or on your own computer.
- Install Python and Visual Studio Code, with the extensions this course uses.
- Create a virtual environment for the course, and make VS Code and Jupyter both use it.
- Run a script, run a notebook, and fix the five most common setup problems.
:::

## Three places to run code {#where}

| Where | Install anything? | Best for | Limits |
|:---|:---|:---|:---|
| **This website** | No | Reading, experimenting with the examples | Work is lost when you leave the page; slower; a few packages missing |
| **Google Colab** | No, needs a Google account | Assignments, from any computer | Needs the internet; sessions time out; files must be saved to Drive or downloaded |
| **Your computer, with VS Code** | Yes, about 30 minutes once | Assignments and the project | You maintain the installation |

All three run the same examples, and Colab and your computer run the same notebooks. You may switch at any time. The project is much easier on your own computer, so try the local setup in the first two weeks, while the stakes are low. The [Setup Check](notebooks/00-setup.ipynb) is a notebook that you run in Colab or on your own computer, and submit with its output. Do not use this website for it, because the website cannot save output.

Bring your laptop to office hours if something below does not work. Setup problems are normal, and nobody is graded on them.

## 1. Install Python {#install}

Use Python 3.12 or newer. The examples on this site run Python 3.14 in the browser, so 3.14 is the closest match.

### Windows 10 and 11

1. Install the **Python install manager**, either from [python.org/downloads](https://www.python.org/downloads/) or from the Microsoft Store app (search for "Python Install Manager"). This is the route python.org recommends. Python.org will not produce its older ".exe" installer for Python 3.16 and later.
2. Open a **new** PowerShell window (see [Appendix B.1](E-terminal.html#open)) and run:

   ```text
   > py install 3.14
   > py list
   > python --version
   ```

   The first command installs Python 3.14, the second lists the versions you have, and the third should print `Python 3.14.x`.
3. If the installer or the first run asks to add a folder to your PATH, accept. Then close and reopen the terminal.

If `python` opens the Microsoft Store instead of Python, the install has not finished, or the terminal was opened before the install finished. Open a new terminal and try again. `py` works even when `python` does not.

### macOS

1. Download the macOS installer from [python.org/downloads](https://www.python.org/downloads/), open it, and follow the steps. It works on Intel and Apple-silicon Macs.
2. In a new Terminal window, check: `python3 --version`.

If you already use [Homebrew](https://brew.sh), `brew install python` works too. Either way the command is `python3`, not `python`, until you activate a virtual environment.

### Linux

Python 3 is already installed. On Ubuntu and Debian, add the pieces for virtual environments: `sudo apt install python3-venv python3-pip`. Check with `python3 --version`.

## 2. Install VS Code and two extensions {#vscode}

1. Download Visual Studio Code from [code.visualstudio.com](https://code.visualstudio.com) and install it. On Windows, keep the option **Add to PATH** checked. On macOS, drag it into Applications.
2. Open VS Code, click the **Extensions** icon in the left bar (four squares), and install:
   - **Python**, by Microsoft (identifier `ms-python.python`). It installs its companions, including the **Python Debugger**.
   - **Jupyter**, by Microsoft (identifier `ms-toolsai.jupyter`), for notebooks.

Do not install other Python extensions for now. Several of them do the same jobs, and they can conflict.

The **Command Palette** reaches every command in VS Code: press Ctrl+Shift+P (⌘⇧P on macOS) and start typing a name. This appendix writes Command Palette commands like this: **Python: Select Interpreter**.

## 3. Open the course folder {#folder}

1. Download the [starter kit](files/starter-kit.zip) and unzip it somewhere sensible, such as `Documents/math3350`. Do not work inside the zip file, or inside `Downloads`.
2. In VS Code choose **File → Open Folder…** and pick the unzipped `math3350-starter` folder. If VS Code asks whether you trust the authors, choose **Yes**.

VS Code works on one folder at a time, the **workspace**. Open the folder, not single files, so that VS Code finds the virtual environment and relative paths work.

## 4. Create the course environment {#environment}

A virtual environment keeps the course's packages in a `.venv` folder inside the workspace ([Appendix B.1](E-terminal.html#venv) explains why). Create it in either of two ways.

**From VS Code.** Run **Python: Create Environment**, choose **Venv**, choose the Python you installed (3.14 if you have it), and tick `requirements.txt` when VS Code offers to install from it. VS Code creates `.venv`, installs the packages and selects the environment. Wait for the notification that it has finished, which takes a few minutes.

**From the terminal.** Open **Terminal → New Terminal** in VS Code. It opens in the workspace folder. Then:

```text
> python -m venv .venv                        # macOS and Linux: python3 -m venv .venv
> .venv\Scripts\Activate.ps1                  # macOS and Linux: source .venv/bin/activate
(.venv) > python -m pip install -r requirements.txt
```

If PowerShell refuses to activate with "running scripts is disabled", see [the fix in Appendix B.1](E-terminal.html#venv).

Check the environment:

```text
(.venv) > python -c "import numpy, scipy, matplotlib, sys; print(sys.version); print(numpy.__version__, scipy.__version__)"
```

## 5. Point VS Code at the environment {#interpreter}

Two things in VS Code choose a Python, and both must point at `.venv`:

| What | Used by | How to choose |
|:---|:---|:---|
| **Interpreter** | `.py` files, the terminal, the debugger | **Python: Select Interpreter**, then the entry with `.venv`. The status bar at the bottom right shows the choice. |
| **Kernel** | notebooks (`.ipynb`) | The **Select Kernel** button at the top right of the notebook, then **Python Environments**, then `.venv` |

If a package imports in the terminal but not in a notebook, the kernel is pointing somewhere else. This is the most common setup problem of all.

New terminals in VS Code activate the selected interpreter's environment for you, so the prompt starts with `(.venv)`.

## 6. Run code {#run}

**A script.** Open a `.py` file and click the **Run Python File** button (a triangle) at the top right of the editor. VS Code runs it in the terminal, as if you had typed `python file.py`. To run part of a file, select lines and press Shift+Enter.

**A notebook.** Open `setup_check.ipynb`, select the kernel as above, and click **Run All**. Run a single cell with Ctrl+Enter, or Shift+Enter to run it and move to the next. Save with Ctrl+S (⌘S), and submit the saved `.ipynb` file, which keeps its output.

**Cells in a script.** A line `# %%` in a `.py` file starts a cell, and **Run Cell** appears above it. The output opens in an interactive window. This mixes the clean files of scripts with the quick feedback of notebooks, and it suits a project well.

::: {.callout .tip title="Restart before you submit"}
A notebook remembers everything you ran, in the order you ran it, even cells you have since deleted or edited. Before you submit, choose **Restart** and then **Run All**. If it works from top to bottom on a fresh kernel, it will work for the grader.
:::

## 7. Settings worth changing {#settings}

Open **File → Preferences → Settings** (on macOS, **Code → Settings → Settings**) and search for each:

- **Auto Save**: `afterDelay`. Files save themselves, so you never run an old version by accident.
- **Render Whitespace**: `boundary`. Makes stray spaces visible, which helps with indentation errors.
- **Notebook: Line Numbers**: `on`. Tracebacks refer to line numbers inside cells, so it helps to see them.

The debugger is described in [Appendix B.7](H-debugging.html#vscode), and Git in VS Code [below](#git).

## 8. Google Colab instead {#colab}

1. Go to [colab.research.google.com](https://colab.research.google.com) and sign in.
2. To read and run a chapter, choose **File → Upload notebook** and upload the chapter notebook from this site. Colab already has NumPy, SciPy and Matplotlib.
3. For an assignment, start a new notebook of your own ([Appendix B.3](I-colab.html#own-notebook)), and submit it with **File → Download → Download .ipynb**.

[Appendix B.3](I-colab.html) covers Colab fully: saving, data files, packages, session limits, opening notebooks from GitHub and sharing with a team.

## 9. Git in VS Code {#git}

The **Source Control** panel in VS Code (the branching icon in the left bar) commits, pulls and pushes without the terminal. [Appendix B.4](J-github.html#local) explains it, together with GitHub.

## 10. When something goes wrong {#troubleshooting}

| Symptom | Likely cause | Fix |
|:---|:---|:---|
| `ModuleNotFoundError` in a notebook, but the import works in the terminal | The kernel is not `.venv` | Select the `.venv` kernel ([step 5](#interpreter)) |
| VS Code asks to install `ipykernel` | The selected environment lacks it | Accept, or run `python -m pip install ipykernel` in the activated environment |
| The `.venv` environment is not in the list | VS Code has not found it, or it was created elsewhere | Run **Python: Select Interpreter**, then **Enter interpreter path…**, and pick `.venv\Scripts\python.exe` (Windows) or `.venv/bin/python` (macOS, Linux) |
| PowerShell: "running scripts is disabled" | Windows' script policy | [Appendix B.1](E-terminal.html#venv) |
| `python` is not recognized, or opens the Store | Python is not installed, or the terminal is older than the installation | Finish [step 1](#install), then open a new terminal |
| Installing packages fails on a university computer | No permission to install | Use a virtual environment in your own folder, or use Colab |
| A plot does not appear when running a `.py` file | No `plt.show()` | End the script with `plt.show()`, or save with `plt.savefig("figure.png", dpi=200)` |
| Everything worked yesterday | An update changed the interpreter or kernel | Check the status bar and the kernel picker first |

If you are stuck for more than 20 minutes, stop, and write down the exact command and the exact error message. Bring both to office hours, or send them by email. A screenshot of the whole window is even better.

## Practice {#practice}

**1.** In the activated environment, print the versions of Python, NumPy, SciPy and Matplotlib. Compare them with the website's versions: edit any example box on this site to run `import sys, numpy; print(sys.version, numpy.__version__)`.

<details><summary>Answer</summary>

`python -c "import sys, numpy, scipy, matplotlib; print(sys.version, numpy.__version__, scipy.__version__, matplotlib.__version__)"`. The versions need not match exactly. The browser has a recent NumPy. An older local NumPy may lack a function that the browser has. A newer one may have dropped a function that an older one had, such as `np.trapz`, now `np.trapezoid`. The course code avoids those functions.
</details>

**2.** Create a file `cooling.py` that plots $T(t) = 20 + 70e^{-0.1t}$ for $0 \le t \le 60$ and saves the figure as `cooling.png`. Run it with the **Run Python File** button, then from the terminal.

<details><summary>Answer</summary>

```python
import numpy as np
import matplotlib.pyplot as plt

t = np.linspace(0, 60, 200)
plt.plot(t, 20 + 70 * np.exp(-0.1 * t))
plt.xlabel("time (min)"); plt.ylabel("temperature (°C)")
plt.savefig("cooling.png", dpi=200)
```

The figure is saved in the working directory. If it is not where you expect, see [Appendix B.1](E-terminal.html#python).
</details>

**3.** Make a notebook fail on purpose: select a kernel that is *not* `.venv`, and import `scipy`. Then fix it.

<details><summary>Answer</summary>

Depending on what that other Python has installed, the import may fail with `ModuleNotFoundError`. Choosing the `.venv` kernel fixes it. The lesson: when an import fails, check the kernel before reinstalling anything.
</details>

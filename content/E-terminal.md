---
title: "The Terminal"
---

::: {.callout .objectives title="After this appendix you can"}
- Open a terminal on your computer, and tell which shell it runs.
- Move between folders, and create, copy, rename and delete files from the command line.
- Run a Python script, and install packages into a virtual environment.
- Read the most common error messages, and fix them.
:::

A **terminal** is a window where you type commands instead of clicking. The program inside it that reads your commands is the **shell**. Scientific software is built, installed and run from the terminal, so a handful of commands will save you many hours this semester. Nothing here is graded, but [Appendix B.2](F-vscode.html) uses all of it.

## Opening a terminal {#open}

| System | Terminal | Shell |
|:---|:---|:---|
| Windows 10 and 11 | **Windows Terminal**, or **PowerShell** from the Start menu | PowerShell |
| macOS | **Terminal**, in Applications → Utilities | zsh |
| Linux | **Terminal** (Ctrl+Alt+T on Ubuntu) | bash |
| Any of them, inside VS Code | **Terminal → New Terminal**, or Ctrl+\` | the system's default |

On Windows, use PowerShell, not the older Command Prompt (`cmd`). The commands below are given for PowerShell, and for zsh and bash, which behave the same for everything here.

When the terminal is ready, it shows a **prompt** and waits:

```text
PS C:\Users\ada>            # PowerShell on Windows
ada@laptop ~ %              # zsh on macOS
ada@laptop:~$               # bash on Linux
```

The prompt shows the folder you are in. In this appendix, lines that start with `>` are commands for you to type, without the `>`. Press Enter to run each one.

## The anatomy of a command {#anatomy}

A command is a program name followed by **arguments**, separated by spaces:

```text
> python -m pip install numpy
```

Here `python` is the program, and `-m pip install numpy` are four arguments that it interprets. Arguments that start with `-` or `--` are usually **options**. Almost every program explains its options if you ask: `python --help`, `pip --help`, `git --help`.

Spaces separate arguments, so a name that contains spaces must be in quotes: `cd "My Documents"`. Avoid spaces in the names of folders and files that you work with. Use `math3350` or `chapter_2_notes` instead.

## Where am I? Paths {#paths}

Files live in a tree of folders. A **path** names a place in that tree.

![A small folder tree. The path of `cooling.py` is written relative to the folder you are in. Here the working folder is `math3350`, so the relative path is `ch01/cooling.py`.](fig:folder-tree)

- An **absolute path** starts at the top of the tree: `C:\Users\ada\math3350\ch01\cooling.py` on Windows, or `/Users/ada/math3350/ch01/cooling.py` on macOS.
- A **relative path** starts at the folder you are in, the **working directory**: `ch01/cooling.py`.
- Three short names are always available. `.` is the working directory, `..` is the folder above it, and `~` is your home folder.

Windows writes paths with `\` and macOS and Linux with `/`. PowerShell accepts both, so `ch01/cooling.py` works everywhere. Python accepts both too, but in a Python string a backslash starts an escape such as `\n`. Use forward slashes in Python code, or better, `pathlib` ([below](#python-paths)).

## Commands {#commands}

| Task | macOS and Linux | Windows PowerShell |
|:---|:---|:---|
| Where am I? | `pwd` | `pwd` |
| What is here? | `ls` (add `-la` for details and hidden files) | `ls` (add `-Force` for hidden files) |
| Go into a folder | `cd ch01` | `cd ch01` |
| Go up one level | `cd ..` | `cd ..` |
| Go home | `cd ~` | `cd ~` |
| Make a folder | `mkdir results` | `mkdir results` |
| Copy a file | `cp notes.md backup.md` | `cp notes.md backup.md` |
| Rename or move | `mv old.py new.py` | `mv old.py new.py` |
| Show a text file | `cat data.csv` | `cat data.csv` |
| Delete a file | `rm scratch.txt` | `rm scratch.txt` |
| Delete a folder and its contents | `rm -r scratch` | `Remove-Item -Recurse scratch` |
| Make an empty file | `touch notes.md` | `New-Item notes.md` |
| Which program runs? | `which python` | `Get-Command python` |
| Open the folder in the file browser | `open .` (macOS), `xdg-open .` (Linux) | `explorer .` |
| Clear the screen | `clear` | `clear` |

PowerShell understands `ls`, `cp`, `mv`, `rm` and `cat` because they are built-in **aliases** for its own commands, such as `Get-ChildItem` for `ls`. The aliases accept PowerShell's options, not the Unix ones. Some Unix habits still work by luck: `rm -r` matches PowerShell's `-Recurse`. Others fail, such as `ls -la`. That is why the two columns of the table differ.

::: {.callout .warning title="Deleting is permanent"}
`rm` does not use the recycle bin or the trash. There is no undo. Before you delete, run `ls` on the same name to see exactly what would go, and never delete with a wildcard such as `*` until you have checked what it matches.
:::

### Four habits that save time

- **Tab completion.** Type the first few letters of a file or folder name and press Tab. The shell completes it, and adds quotes if the name has spaces. Press Tab twice in zsh or bash to list the choices.
- **History.** The up arrow brings back earlier commands. Edit one and press Enter to run it again.
- **Stop a program.** Ctrl+C stops the program that is running, for example a loop that never ends. It does not copy text in a terminal. To copy, select the text and use Ctrl+Shift+C on Linux, ⌘C on macOS, or Ctrl+C with text selected in Windows Terminal.
- **Read the last line first.** When a command fails, the useful part of the message is usually at the end.

## Running Python {#python}

| Task | macOS and Linux | Windows |
|:---|:---|:---|
| Which version? | `python3 --version` | `python --version` or `py --version` |
| Run a script | `python3 cooling.py` | `python cooling.py` |
| Run a module | `python3 -m pip --version` | `python -m pip --version` |
| One line of code | `python3 -c "print(2**10)"` | `python -c "print(2**10)"` |
| Interactive Python | `python3`, then `exit()` to leave | `python`, then `exit()` to leave |

On macOS and most Linux systems the command is `python3`, because `python` once meant Python 2 and may be missing. Inside an activated virtual environment ([next section](#venv)), plain `python` works on every system and always means the environment's Python. That is one more reason to use one.

A script runs in the working directory, so relative paths in it are relative to *where you ran it from*, not to where the script is. If `cooling.py` reads `data.csv`, run it from the folder that contains `data.csv`, or build the path from the script's own location ([below](#python-paths)).

## Virtual environments {#venv}

A **virtual environment** is a private folder of Python packages for one project. It keeps this course's packages separate from everything else on your computer, so an upgrade elsewhere cannot break your work, and it lets you install packages without administrator rights.

Do this once, in the folder of the starter kit (or of your project):

```text
> python -m venv .venv                 # macOS and Linux: python3 -m venv .venv
```

Then, in every new terminal, **activate** it:

| Shell | Command |
|:---|:---|
| Windows PowerShell | `.venv\Scripts\Activate.ps1` |
| Windows Command Prompt | `.venv\Scripts\activate.bat` |
| macOS and Linux | `source .venv/bin/activate` |

The prompt now starts with `(.venv)`. Install the course packages into it, and check them:

```text
(.venv) > python -m pip install -r requirements.txt
(.venv) > python -c "import numpy, scipy, matplotlib; print(numpy.__version__)"
```

`deactivate` leaves the environment. The `.venv` folder belongs to one computer: do not email it, copy it to another machine or put it in a shared drive. To rebuild it anywhere, keep `requirements.txt` and repeat the two commands above.

Why `python -m pip` and not just `pip`? The `-m` form runs the pip that belongs to *this* `python`, so the packages go where this Python will look for them. A bare `pip` can belong to a different Python on the same computer, which is the most common cause of "I installed it, but Python says it is missing".

### When something goes wrong

| Message | Cause | Fix |
|:---|:---|:---|
| `running scripts is disabled on this system` (PowerShell, when activating) | Windows blocks scripts by default | Run once: `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`, then activate again |
| `error: externally-managed-environment` | You ran pip outside a virtual environment, on a system that protects its own Python (Homebrew, recent Ubuntu) | Create and activate a virtual environment, then install there |
| `The virtual environment was not created successfully because ensurepip is not available` (Ubuntu) | The `venv` module is packaged separately | `sudo apt install python3-venv`, then try again |
| `ModuleNotFoundError: No module named 'numpy'` | This Python is not the one you installed numpy into | Activate the environment. In VS Code, select the `.venv` interpreter ([Appendix B.2](F-vscode.html#interpreter)). |
| `python` opens the Microsoft Store, or `'python' is not recognized` | Python is not installed, or not on the PATH | Install it as in [Appendix B.2](F-vscode.html#install), then open a **new** terminal |
| `command not found: python` (macOS, Linux) | The command is `python3` | Use `python3`, or activate the environment |

## Environment variables and the PATH {#path}

When you type `python`, the shell searches a list of folders for a program with that name. The list is the **PATH** environment variable:

```text
> echo $PATH          # macOS and Linux: folders separated by :
> $env:Path           # PowerShell: folders separated by ;
```

The first match wins. Activating a virtual environment works by putting `.venv/bin` (or `.venv\Scripts`) at the front of the PATH, which is why `which python` or `Get-Command python` then shows the environment's Python. If a command runs the wrong program, these two commands tell you which one it found.

Installers change the PATH, but only for terminals opened *afterwards*. After installing anything, close the terminal and open a new one.

## Saving output {#redirect}

A program's printed output can go to a file instead of the screen:

```text
> python run_experiment.py > results.txt          # replace the file
> python run_experiment.py >> results.txt         # add to the end of it
> python run_experiment.py > log.txt 2>&1         # error messages too
```

In Windows PowerShell 5.1 (the version built into Windows), `>` writes the file in UTF-16, which `np.loadtxt` cannot read, and `2>&1` wraps error messages in PowerShell's own records. PowerShell 7 writes UTF-8. For data files, it is simplest to have Python write the file itself, with `np.savetxt` or `open(..., "w")`.

Error messages travel on a separate channel, so a plain `>` leaves them on the screen. The `2>&1` sends them to the same place. This is useful for a long computation: you keep a record of what it printed.

## The same operations from Python {#python-paths}

Python's `pathlib` does the same things as the commands above, and works the same on every system. This box runs in your browser, in a small private file system:

```{.python .live}
from pathlib import Path

base = Path("math3350")
(base / "ch01").mkdir(parents=True, exist_ok=True)          # mkdir
(base / "ch01" / "data.csv").write_text("t,T\n0,90\n5,79\n")  # make a file
print("working directory:", Path.cwd())                     # pwd
print("contents:", sorted(p.name for p in base.iterdir()))  # ls
print((base / "ch01" / "data.csv").read_text())             # cat
(base / "ch01" / "data.csv").replace(base / "ch01" / "cooling.csv")  # mv (replace overwrites, on every system)
print("after renaming:", [p.name for p in (base / "ch01").iterdir()])
print("absolute path:", (base / "ch01" / "cooling.csv").resolve())
```

In a script, build paths from the script's own folder, so that it works no matter where it is run from:

```python
from pathlib import Path
HERE = Path(__file__).resolve().parent
data = HERE / "data" / "cooling.csv"
```

(`__file__` exists in scripts, but not in notebooks or in the boxes on this site.)

## Optional: Git in five commands {#git}

Git records versions of a folder, and GitHub shares them. Your team will use them for the project, and [Assignment 0](assignment-0.html#part-b) introduces them in a web browser. [Appendix B.4](J-github.html#local) explains these commands fully. [Install Git](https://git-scm.com/downloads), then:

```text
> git clone https://github.com/USER/REPOSITORY.git     # copy a project to your computer
> git status                                           # what has changed?
> git add analysis.py                                  # choose what to record
> git commit -m "Fit the SIR model to the school data" # record it, with a message
> git push                                             # share it
```

Pull the others' work with `git pull` before you start each session. Do not commit `.venv`, data you are not allowed to share, or passwords. List what to skip in a file named `.gitignore`.

## Practice {#practice}

Each of these takes a few minutes. Answers are below each one.

**1.** Open a terminal. Find out where you are, make a folder named `math3350_practice` in your home folder, go into it, and confirm with `pwd`.

<details><summary>Answer</summary>

```text
> pwd
> cd ~
> mkdir math3350_practice
> cd math3350_practice
> pwd
```
</details>

**2.** Create a file `hello.py` that prints the Python version, run it, and save its output in `version.txt`.

<details><summary>Answer</summary>

Write `import sys; print(sys.version)` into `hello.py` with any editor, then run `python hello.py > version.txt` (`python3` on macOS and Linux) and `cat version.txt`.
</details>

**3.** In that folder, create a virtual environment, activate it, install `numpy`, and show which Python runs.

<details><summary>Answer</summary>

```text
> python -m venv .venv
> .venv\Scripts\Activate.ps1                 # macOS and Linux: source .venv/bin/activate
(.venv) > python -m pip install numpy
(.venv) > Get-Command python                 # macOS and Linux: which python
```

The last command should print a path inside `.venv`.
</details>

**4.** You run `python analysis.py` and get `FileNotFoundError: [Errno 2] No such file or directory: 'data.csv'`, although `data.csv` is in the same folder as `analysis.py`. What happened, and what are two fixes?

<details><summary>Answer</summary>

The terminal's working directory is a different folder, and relative paths start from there. Either `cd` into the folder first, or build the path from `Path(__file__).resolve().parent` inside the script.
</details>

**5.** Delete the practice folder, after checking what it contains.

<details><summary>Answer</summary>

Leave the folder first with `cd ..`. Then check its contents with `ls math3350_practice`, and delete it with `rm -r math3350_practice` (PowerShell: `Remove-Item -Recurse math3350_practice`).
</details>

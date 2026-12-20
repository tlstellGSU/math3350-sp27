# MATH 3350 starter kit

The full instructions, step by step and with fixes for common problems, are in
**Appendix B.2, "Setting Up Python and VS Code"**, on the course website. The short version:

## Recommended: a virtual environment

Install Python 3.12 or newer (3.14 matches the course website) and VS Code. Then open a terminal in this folder:

```text
python -m venv .venv                        # macOS and Linux: python3 -m venv .venv
.venv\Scripts\Activate.ps1                  # Windows PowerShell
source .venv/bin/activate                   # macOS and Linux
python -m pip install -r requirements.txt
```

In VS Code, run **Python: Select Interpreter** and choose `.venv`, and pick the same `.venv` as the
kernel for notebooks.

If PowerShell says "running scripts is disabled", run this once and try again:

```text
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

## If you already use conda

```text
conda env create -f environment.yml
conda activate scicomp-python
```

## Then

Open `setup_check.ipynb`, run it from top to bottom, save it, and upload it to "Assignment 0, Part A" in iCollege.
You can also do everything in Google Colab, with nothing to install.

## Contents

- `common/`: small helper functions for checks, metrics and plots
- `style_guide.md` and `verification_checklist.md`: what good work looks like in this course
- `AI_ACKNOWLEDGEMENT.md`: the acknowledgement to append to your work
- `PROJECT_README_template.md`: a starting point for your team project

Adapted with permission from MATH 3350 materials by Dr. Yi Jiang, Georgia State University (Spring 2026).

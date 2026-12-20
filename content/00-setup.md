This notebook is Part A of Assignment 0, the Setup Check. It checks that your Python setup works. It is ungraded, but it is part of roll verification. Unlike the assignments, you run this notebook itself: you do not need a notebook of your own.

**What to submit:** run every cell from top to bottom, save the notebook with its output showing, and upload this `.ipynb` file to "Assignment 0, Part A" in iCollege by the deadline in the syllabus. It works in Google Colab and in a local installation. To install Python and VS Code on your own computer, follow [Appendix B.2](F-vscode.html).

## 1. Versions

```{.python .live}
import sys
import numpy, scipy, matplotlib, pandas, sympy

print("Python", sys.version.split()[0])
for package in [numpy, scipy, matplotlib, pandas, sympy]:
    print(package.__name__, package.__version__)
```

## 2. A plot

You should see one labelled curve.

```{.python .live}
import numpy as np
import matplotlib.pyplot as plt

x = np.linspace(0, 2 * np.pi, 200)
plt.figure()
plt.plot(x, np.sin(x), label="sin(x)")
plt.xlabel("x"); plt.ylabel("y"); plt.legend(); plt.tight_layout()
plt.show()
```

## 3. A differential equation solver

The error should be well below 0.01.

```{.python .live}
from scipy.integrate import solve_ivp

sol = solve_ivp(lambda t, y: -0.5 * y, (0, 10), [1.0], t_eval=np.linspace(0, 10, 101))
error = np.max(np.abs(sol.y[0] - np.exp(-0.5 * sol.t)))
assert sol.success and error < 0.01
print("largest error:", error)
print("Setup complete.")
```

## 4. About you

Double-click this cell and answer in a sentence each: What programming have you done before, if any? What would you like to be able to compute by the end of the course?

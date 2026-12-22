---
title: "How the Figures Are Made"
---

::: {.callout .objectives title="After this appendix you can"}
- Explain how the figures and animations on this site are produced.
- Reproduce any figure, and change it.
- Use the same techniques for the figures in your project report.
:::

Every figure and animation on this site is made by a short Python program using Matplotlib and NumPy, and sometimes SciPy. Nothing is drawn by hand: each number in a figure, and each number in an animation's captions, is computed by the program that draws it. This is the same rule as for the rest of the course: if a picture claims something, you can rerun the code that makes the claim.

This page shows the programs **exactly as they are run** to build the site. The page itself is assembled from those files each time the site is built, so the code below can never be out of date.

## How it works {#how}

- **One program per chapter.** `ch02.py` makes all of the figures in Chapter 2, `appA.py` those in Appendix A.1, and so on. Each one starts with `from common import *`.
- **A shared style.** `common.py` sets the colors and fonts. The basic plot style is the dictionary `_STYLE` in the site's file `static/worker.js`. It also styles the plots made by the example boxes, so the figures and your own plots share colors, line widths and fonts. The figures leave out the grid. `common.py` reads that dictionary when it runs inside the course files, and otherwise uses a copy of it.
- **Saving.** `save("name")` writes `name.svg` for the website and `name.png` for the notebooks. The text of a chapter places a figure with the line `![caption](fig:name)`.
- **Animations.** An animation is a single Matplotlib figure. The class `Anim` records, for each line, point or label, the steps in which it is visible: `A.step("caption")` starts a step, and `A.show(artists)` shows those artists in that step only. With `keep=True`, they also stay visible in every later step. `A.save()` writes the full drawing with each piece tagged, the captions, and a still picture of the last step for the notebooks and for printing. In the browser, a small script shows and hides the tagged pieces as you step. Nothing moves that the program did not compute.
- **When they run.** The build runs a program again only when it, or `common.py`, has changed.

## Running one yourself {#run}

**As a script.** Copy `common.py` and, for example, `ch02.py` from this page into two files of those names, in one folder. Then, in a terminal in that folder ([Appendix B.1](E-terminal.html)):

~~~~ {.text}
> mkdir out
> python ch02.py out
~~~~

The figures of Chapter 2 appear in the folder `out`. With the versions that this site was built with, they are identical to the ones here; with newer versions of Matplotlib they may differ slightly in detail. (Inside the course's own files, `common.py` reads the plot style from the website's code; anywhere else it uses the same style, written out in the file.)

**In a notebook.** Save `common.py` in the same folder as the notebook, and run `from common import *` in the first cell. Then copy the lines of one figure into a cell, together with any definitions near the top of the script that they use (if you miss one, the `NameError` names it), and replace the final `save("name")` or `A.save()` by `plt.show()`. An animation then shows all of its steps at once.

## Making figures for your report {#yours}

The same habits make good figures for the project:

- **Generate every figure from a script** that loads the data and computes what is plotted. When the data or the model changes, rerun it; never edit an image by hand.
- **Label the axes with units**, and keep text large enough to read when the figure is printed at the width of a column.
- **Put the numbers that matter on the figure**, such as an error, a rate or a fitted parameter, and compute them in the same script, so that the figure and the text cannot disagree.
- **Use color for identity, not decoration**, and keep the same color for the same thing in every figure. Do not rely on color alone: vary line style or label lines directly, for readers who print in black and white or see colors differently.
- **Save as SVG or PDF** for a report, which stay sharp at any size, and PNG for slides if needed.

## Sources {#sources}

**Software.** Every figure is drawn with Matplotlib and computed with NumPy, and some with SciPy. The site was built with Matplotlib 3.6.3, NumPy 1.26.4 and SciPy 1.11.4. If you use these libraries in your report, cite them:

- J. D. Hunter, "Matplotlib: A 2D Graphics Environment," *Computing in Science & Engineering* 9(3), 90–95 (2007). [doi:10.1109/MCSE.2007.55](https://doi.org/10.1109/MCSE.2007.55)
- C. R. Harris, K. J. Millman, S. J. van der Walt et al., "Array programming with NumPy," *Nature* 585(7825), 357–362 (2020). [doi:10.1038/s41586-020-2649-2](https://doi.org/10.1038/s41586-020-2649-2)
- P. Virtanen et al., "SciPy 1.0: Fundamental Algorithms for Scientific Computing in Python," *Nature Methods* 17(3), 261–272 (2020). [doi:10.1038/s41592-019-0686-2](https://doi.org/10.1038/s41592-019-0686-2)

**Designs.** The figures were drawn for this course. None is copied or traced from a book or another website. The *kinds* of diagram are standard in numerical analysis and appear in many textbooks: cobweb diagrams for fixed-point iteration, tangent and secant lines for Newton's and the secant method, phase portraits, Gershgorin discs, the unit circle mapped to an ellipse for the SVD, and so on. Each chapter's **Further reading** list names the books, listed in the [syllabus](syllabus.html#textbooks), that treat the same methods.

**Style.** The plot settings are Matplotlib's defaults with a few changes, in `_STYLE` and `common.py`: no top or right axis lines, no grid, no legend frames, lines 2 points wide, and math in the Computer Modern font so that labels match the equations on the page. The six colors are blue `#257de0`, orange `#f47230`, aqua `#00b894`, violet `#6a4ce2`, yellow `#f2a600` and green `#008a17`. They are six of the eight colors of the default categorical palette in the data-visualization guidelines that come with Claude Code, Anthropic's AI coding assistant, which helped prepare these materials. Here they are in a different order. The palette was chosen because neighboring colors stay distinguishable for the common forms of color blindness; the guidelines' checking script confirms this for the order used here. Orange, aqua and yellow have low contrast against a white background, so in your own figures do not let these colors carry meaning alone: label the lines, or vary their style as well. The same guidelines supply the habits listed [above](#yours): color for identity, one color per quantity across figures, a single vertical scale per panel, and labels on the lines where possible. A published account of these practices is N. P. Rougier, M. Droettboom and P. E. Bourne, "Ten Simple Rules for Better Figures," *PLoS Computational Biology* 10(9), e1003833 (2014), [doi:10.1371/journal.pcbi.1003833](https://doi.org/10.1371/journal.pcbi.1003833). It is free to read, and a good guide for the figures in your project report.

**Data.** No figure uses real measurements. Each figure shows one of three kinds of numbers:

| Kind | Figures |
|:---|:---|
| Computed from a formula or a model, exactly as the text describes | all figures not listed below, and all animations |
| Invented values, chosen to illustrate a method | [[fig:energy]] (the text says the numbers are invented), and the few data points in [[fig:least-squares]], [[fig:lagrange]] and [[fig:spline]] |
| Simulated with a fixed random seed, so that every build gives the same picture | [[fig:interp-vs-fit]], [[fig:overfitting]], [[fig:monte-carlo]], [[fig:iterative]] (a random right-hand side), [[fig:qr-iteration]] (a random symmetric matrix), [[fig:pca]], [[fig:lm]] (the simulated Holling measurements of Chapter 7) and [[fig:multistart]] (a simulated noisy sine) |

Real data sets, such as the U.S. census in Chapter 3, appear in the example boxes and assignments, where the source is given next to the data.

## The programs {#programs}

<!--FIGURE-CODE-->

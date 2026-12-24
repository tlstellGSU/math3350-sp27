---
title: "Conclusions"
---

::: {.callout .objectives title="Learning objectives"}
- State the big ideas that run through the course, and say where each one was met.
- Given a new problem, decide what kind of problem it is and choose a method for it.
- Plan the checks that would make you trust the answer before you compute it.
:::

::: {.callout .prereq title="What you need"}
- Chapters 1–10. This chapter adds no new methods. It links back to where each idea was taught, so that you can review it there.
:::

::: {.callout .frame title="The question: faced with a new problem, where do you start?"}
| | |
|:--|:---------------|
| **Model-driven** | Write the equations of a mechanism, then decide what kind of mathematical problem they pose |
| **Data-driven** | Look at the measurements first, then decide what to fit and what to hold back |
| **Verification** | Plan the checks before you trust a number: a known answer, convergence, and data the fit never saw |
:::

::: {.callout .plan title="Reading"}
This chapter has no class meeting of its own. Read it before the team presentations, and use it to review for the exams and to plan your project.
:::

Ten chapters taught about thirty methods. Most of them will be replaced in your working life by a better library function, but the ideas behind them will not. This chapter collects those ideas, summarizes each chapter in one line, and gives flow charts for the decisions that come before any computation.

## The big ideas {#big-ideas}

### 1. Model, data and verification {#idea-framework}

Every computation in this course answered a question in one of two ways. A **model-driven** task starts from equations for a mechanism, such as Newton's law of cooling or the SIR equations. A **data-driven** task starts from measurements, such as the census or an influenza outbreak. Most real work does both: a model with parameters fitted to data. In both cases the answer is worth only as much as its **verification**: a check against a known answer, against a smaller step, or against data held back from the fit. The framework was set up in [Chapter 1](01-foundations.html#framework) and used in every chapter since.

### 2. Is it the problem or the method? {#idea-conditioning}

When an answer is inaccurate, there are two possible causes. A problem is **ill-conditioned** when small changes in its data cause large changes in its answer; no method can repair that. A method is **unstable** when it adds more error than the problem forces. The condition number measures the first: roughly, you lose $\log_{10}\kappa$ of your 16 digits ([Chapter 5](05-linear.html#conditioning)). Examples of each kind run through the course: a multiple root ([Chapter 2](02-roots.html#order)), polynomial interpolation at many equally spaced points, a poor choice of method that Chebyshev points repair ([Chapter 3](03-fitting.html#polynomial)), the normal equations, which square the condition number ([Chapter 6](06-eigen.html#qr-ls)), and chaos, where the problem itself amplifies every error ([Chapter 9](09-dynamics.html#lyapunov)). The question was first asked in [Chapter 1](01-foundations.html#floating-point).

### 3. Two kinds of error, and a best step {#idea-two-errors}

A method that replaces a limit by a finite step makes a **truncation error**, which shrinks as the step $h$ shrinks. Floating-point arithmetic makes a **rounding error**, which can grow as $h$ shrinks. Their sum is smallest at a best step, so smaller is not always better. The V-shaped error curve of [Chapter 4](04-calculus.html#vcurve) is the clearest example; [Chapter 1](01-foundations.html#floating-point) explains the rounding side.

### 4. Order of accuracy, and measuring it {#idea-order}

If the error behaves like $Ch^p$, the method has **order** $p$: halving $h$ divides the error by $2^p$. The order is a promise you can test. Measure the error at several steps and read $p$ from the slope on a log–log plot, or from the ratio of successive errors ([Chapter 2](02-roots.html#order), [Chapter 8](08-odes.html#order)). A measured order that disagrees with the theory is one of the best bug detectors there is. Knowing the order also lets you improve an answer for free: Richardson extrapolation and Romberg integration ([Chapter 4](04-calculus.html#richardson)).

### 5. Cost grows with size; structure saves it {#idea-cost}

Count operations before you run. Gaussian elimination costs about $\tfrac23n^3$ operations, so doubling $n$ multiplies the time by 8 ([Chapter 5](05-linear.html#lu)). A matrix that is mostly zeros needs far less: sparse storage and sparse solvers turn hopeless problems into quick ones ([Chapter 5](05-linear.html#sparse)). Memory is a cost too: $8n^2$ bytes for a dense matrix ([Chapter 1](01-foundations.html#memory)). The slope of a log–log plot of time against size measures the exponent, just as it measures the order of a method ([Chapter 1](01-foundations.html#complexity)).

### 6. Linear algebra is underneath almost everything {#idea-linear-algebra}

Newton's method for a system solves a linear system at each step ([Chapter 2](02-roots.html#systems)). Least squares is a linear system, best solved with QR ([Chapter 3](03-fitting.html#least-squares), [Chapter 6](06-eigen.html#qr-ls)). Finite differences turn a boundary value problem into a linear system ([Chapter 8](08-odes.html#bvp)). Stability is decided by eigenvalues ([Chapter 9](09-dynamics.html#stability)), and so are the steady state of a Markov chain and how fast it is reached ([Chapter 6](06-eigen.html#markov), [Chapter 10](10-markov.html#steady-state)). When a method is slow or inaccurate, look first at the linear algebra inside it.

### 7. A small step, or a small residual, is not a small error {#idea-stopping}

A loop that stops when the last term or the last step is small can still be far from the answer: the series in [Chapter 1](01-foundations.html#loops) stopped with an error 1000 times its last term. A small residual $\|A\mathbf x - \mathbf b\|$ can hide a large error when the matrix is ill-conditioned ([Chapter 5](05-linear.html#conditioning)). Stopping rules need a reason, such as a bracket that is known to contain the root ([Chapter 2](02-roots.html#bisection)) or the error estimate that an embedded pair of methods gives at every step ([Chapter 8](08-odes.html#solve-ivp)).

### 8. Every answer from data carries an uncertainty {#idea-uncertainty}

A parameter fitted to noisy data is a random quantity, and it should be reported with a standard error or an interval ([Chapter 3](03-fitting.html#inference)). A Monte Carlo answer has a standard error that shrinks like $1/\sqrt N$ ([Chapter 4](04-calculus.html#monte-carlo), [Chapter 10](10-markov.html#mc-error)). Computing far more precisely than the data justify wastes effort ([Chapter 7](07-optimization.html#sgd)). And a model that fits well can still predict badly: only data held back from the fit can show that ([Chapter 3](03-fitting.html#forecast), [Chapter 8](08-odes.html#validate)).

## The chapters in one line each {#summaries}

| Chapter | The question | Main tools | The check |
|:--|:--|:--|:--|
| [1](01-foundations.html) | What can a computer compute, and how well? | Python, NumPy, plots; floating point; operation counts | known answers; the slope of a log–log plot |
| [2](02-roots.html) | Where is $f(x) = 0$? | bisection, Newton, secant, Brent; Newton for systems | the residual and the measured order |
| [3](03-fitting.html) | What function passes near these points? | interpolation, splines, least squares, $t$ intervals | residuals; held-out data; a permutation test |
| [4](04-calculus.html) | What is this derivative or integral? | finite differences, SymPy, trapezoid, Simpson, Gauss, Monte Carlo | halve $h$; Richardson; the V-curve |
| [5](05-linear.html) | Solve $A\mathbf x = \mathbf b$ | LU with pivoting, sparse storage, iterative methods | residual and condition number |
| [6](06-eigen.html) | What are the natural modes and patterns? | power method, QR, SVD, principal components | $A\mathbf v = \lambda\mathbf v$; variance explained |
| [7](07-optimization.html) | Where is the minimum? | golden section, gradient descent, Newton, Gauss–Newton, SGD | recover known parameters; several starting points |
| [8](08-odes.html) | How does the system evolve? | Euler, Heun, RK4, `solve_ivp`; finite differences | the measured order; a prediction that was not fitted |
| [9](09-dynamics.html) | Will it settle, oscillate, or never repeat? | phase planes, eigenvalues of the Jacobian, Lyapunov exponents | the linearization against the simulation |
| [10](10-markov.html) | When does chance average out? | sampling, Markov chains, Gillespie's algorithm | linear algebra against simulation, with standard errors |

## Flow charts: how to approach a problem {#flowcharts}

These charts are starting points, not rules. Blue boxes are steps, orange boxes are questions, and green boxes are checks. The small italic line in each box names the section of the course that teaches it. The table under each chart has the same content, with a link to each section.

### From a question to an answer {#flow-approach}

![How a computational project goes, from a question to a reported answer. The loop back is the normal case: most first attempts fail a check.](fig:approach)

| If | Do | Then check | Read |
|:--|:--|:--|:--|
| the question comes with a mechanism | write its equations | that they have the right units and limits | [Ch. 1: the coffee example](01-foundations.html#coffee) |
| the question comes with data | plot the data first, and set some aside | that the plot shows what you expect | [Ch. 3: filling in the census](03-fitting.html#census) |
| you have chosen a method | run it on a problem whose answer you know | that it gets that answer | [Ch. 7: test the method before trusting it](07-optimization.html#recovery) |
| you have a first answer | change the step, the tolerance and the data used | that the answer converges at the expected order | [Ch. 8: verify: measure the order](08-odes.html#order) |
| it converges | compare it with the data held back | that it predicts what it was not fitted to | [Ch. 8: validate a prediction](08-odes.html#validate) |
| it passes both checks | report it | with its uncertainty | [Ch. 3: is the trend real?](03-fitting.html#inference) |

### Solving equations {#flow-roots}

![Choosing a method for $f(x) = 0$.](fig:roots-chart)

| If | Use | Check | Read |
|:--|:--|:--|:--|
| one equation with a sign change | bisection, or `brentq` | the bracket shrinks to the root | [Ch. 2: bisection](02-roots.html#bisection), [Brent's method](02-roots.html#brent) |
| one equation, no bracket, a good guess | Newton (or secant without $f'$), with a step limit | the steps shrink quadratically (or at order $1.6$) | [Ch. 2: Newton's method](02-roots.html#newton) |
| a system of equations | Newton's method with the Jacobian | the residual and the steps both shrink | [Ch. 2: systems of equations](02-roots.html#systems) |
| any of these | | the measured order; the condition $1/\lvert f'\rvert$ | [Ch. 2: how fast does it converge?](02-roots.html#order) |

### Linear systems and least squares {#flow-linear}

![Choosing a method for $A\mathbf x = \mathbf b$.](fig:linear-chart)

| If | Use | Check | Read |
|:--|:--|:--|:--|
| square and dense | LU with partial pivoting (`np.linalg.solve`) | the residual | [Ch. 5: LU](05-linear.html#lu), [pivoting](05-linear.html#pivoting) |
| large and mostly zeros | sparse storage and `spsolve`, or an iterative method | the residual; the number of iterations | [Ch. 5: sparse matrices](05-linear.html#sparse), [iterative methods](05-linear.html#iterative) |
| more equations than unknowns | least squares with QR (`np.linalg.lstsq`), not the normal equations | the residuals look like noise | [Ch. 6: least squares with QR](06-eigen.html#qr-ls) |
| the condition number is huge | regularization or the SVD | how much the answer changes with the data | [Ch. 5: conditioning](05-linear.html#conditioning), [Ch. 6: the SVD](06-eigen.html#svd) |

### Integrals and derivatives {#flow-calculus}

![Choosing a method for an integral or a derivative.](fig:calculus-chart)

| If | Use | Check | Read |
|:--|:--|:--|:--|
| an integral of a smooth formula | `quad`, Gaussian quadrature, or Romberg | the error estimate; a second method | [Ch. 4: Gaussian quadrature](04-calculus.html#gaussian-quadrature-and-adaptive-methods), [Romberg](04-calculus.html#romberg) |
| an integral of measured samples | the trapezoid rule or Simpson's rule on the samples | halve the data and compare | [Ch. 4: integrating measurements](04-calculus.html#sampled) |
| an integral in many dimensions | Monte Carlo | its standard error | [Ch. 4: Monte Carlo](04-calculus.html#monte-carlo) |
| a derivative of a formula | a central difference near the best $h$, or SymPy | halve $h$; the V-curve | [Ch. 4: derivatives from Taylor series](04-calculus.html#derivatives), [SymPy](04-calculus.html#symbolic) |
| a derivative of noisy data | fit or smooth first, then differentiate | the result does not depend on the amount of smoothing | [Ch. 4: differentiating measurements](04-calculus.html#noisy) |
| any of these | | the change shrinks at the expected rate as $h$ shrinks | [Ch. 4: Richardson extrapolation](04-calculus.html#richardson), [smaller is not always better](04-calculus.html#vcurve) |

### Differential equations {#flow-odes}

![Choosing a method for a differential equation.](fig:odes-chart)

| If | Use | Check | Read |
|:--|:--|:--|:--|
| all conditions at one time, not stiff | `solve_ivp` (RK45) with `rtol` and `atol` set | tighten the tolerances; the answer should not change | [Ch. 8: using `solve_ivp`](08-odes.html#solve-ivp) |
| all conditions at one time, stiff | `solve_ivp` with `method="Radau"` or `"BDF"` | the same, and far fewer steps than RK45 | [Ch. 8: stiff problems](08-odes.html#stiff) |
| conditions at both ends | finite differences, which give a linear system | halve $h$; the change falls by 4 for a second-order scheme | [Ch. 8: boundary value problems](08-odes.html#bvp) |
| any of these | | the measured order; quantities that should be conserved | [Ch. 8: measure the order](08-odes.html#order) |

### When the answer looks wrong {#flow-wrong}

![Finding out why an answer is wrong. Work down the chart in order: each question assumes the ones above it have been answered.](fig:wrong-chart)

| Symptom | Likely cause | What to do | Read |
|:--|:--|:--|:--|
| the code stops with an error | a bug that Python found | read the last line of the message first | [Ch. 1: three kinds of errors](01-foundations.html#three-kinds-of-errors) |
| it fails a test with a known answer | a bug that Python did not find | print shapes, types and intermediate values | [Appendix B.7: debugging](H-debugging.html) |
| the error does not shrink at the expected order | the method: rounding, stiffness, or a step that is too large | look for the V-curve; try an implicit method | [Ch. 4: smaller is not always better](04-calculus.html#vcurve), [Ch. 8: stiff problems](08-odes.html#stiff) |
| everything converges, but the answer is still wrong | the problem or the model | check the conditioning, the units, and the data | [Ch. 5: conditioning](05-linear.html#conditioning), [Ch. 8: validate a prediction](08-odes.html#validate) |

## What comes next {#next}

The methods in this course are the core of larger fields. Partial differential equations extend [Chapter 8](08-odes.html#bvp) to space and time; numerical linear algebra extends Chapters 5 and 6 to the large problems of engineering and data science; statistics extends [Chapter 3](03-fitting.html#inference) to models with many parameters; and machine learning is, at its core, least squares, regularization and stochastic gradient descent ([Chapter 7](07-optimization.html#sgd)) applied to models with very many parameters. The questions stay the same: is the problem well-conditioned, is the method accurate and fast enough, and how do you know the answer is right?

## Summary

| Idea | Remember |
|:---|:---|
| Framework | model + data + verification |
| Conditioning | a bad problem cannot be fixed by a good method; $\log_{10}\kappa$ digits are lost |
| Two errors | truncation falls with $h$, rounding grows; there is a best step |
| Order | error $\approx Ch^p$; measure $p$ on a log–log plot |
| Cost | count operations; use the structure |
| Uncertainty | report fitted values with standard errors; validate on held-out data |

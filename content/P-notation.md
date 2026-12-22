---
title: "Notation and Symbols"
---

Scientific computing borrows its symbols from linear algebra, calculus, statistics and physics at once, so some letters mean different things in different chapters. This appendix lists the conventions that hold throughout the course, then the symbols that carry more than one meaning across chapters, with the chapters where each meaning is used. A letter used only inside one proof or one practice problem, such as a constant $K$ chosen to make an argument work, is defined where it appears and may not be listed here. Upright letters are not variables: $\mathsf T$ is the transpose and $\mathrm m$ in $\tau_{\mathrm m}$ is a label.

## Conventions used throughout {#conventions}

| Notation | Meaning |
|:--|:--|
| $a, \alpha, x$ (italic) | scalars |
| $\mathbf x, \mathbf b$ (bold lower case) | vectors, as columns; $x_i$ is the $i$th entry, counted from 1 |
| $A, L, U$ (capitals) | matrices; $a_{ij}$ or $A_{ij}$ is the entry in row $i$, column $j$, counted from 1 |
| $A^{\mathsf T}$ | transpose |
| $I$ | identity matrix (in Chapter 8 also the number of infected people; see below) |
| $\|\mathbf x\|_2, \|\mathbf x\|_\infty, \|A\|_2$ | vector and matrix norms ([Appendix A.3](C-linear-algebra.html#norms)); $\|A\|_F$ is the Frobenius norm |
| $\varepsilon$ | machine epsilon, $2^{-52} \approx 2.2\times10^{-16}$, the gap between 1 and the next double ([Chapter 1](01-foundations.html)) |
| $u$ | unit roundoff, $u = \varepsilon/2 \approx 1.1\times10^{-16}$: $\operatorname{fl}(x) = x(1 + \delta)$ with $\lvert\delta\rvert \le u$ ([[eq:rounding]]) |
| $\operatorname{fl}(x)$ | the floating-point number nearest to $x$ |
| $\kappa$ | a condition number: $\kappa_f(x)$ for a function, $\kappa(A) = \|A\|\,\|A^{-1}\|$ for a matrix |
| $\delta$ | a tolerance in an algorithm box; in Chapter 1 and [A.6](N-error-analysis.html), a relative rounding error |
| $k_{\max}$ | the most iterations an algorithm may take before it reports failure ($n_{\max}$ in Chapter 2, whose loops count with $n$) |
| $h$ | a step size: the spacing in a difference formula, a quadrature rule, an ODE method or a grid |
| $O(h^p)$ | bounded by a constant times $h^p$ as $h \to 0$; $O(n^3)$ for cost, as $n \to \infty$ ([Appendix A.1](A-calculus.html#big-o)) |
| $o(h^p)$ | negligible compared with $h^p$: the ratio tends to 0 as $h \to 0$; $o(n^3)$ as $n \to \infty$ ([Appendix A.1](A-calculus.html#big-o)) |
| $f \sim g$ | asymptotically equal: $f = g\,(1 + o(1))$ |
| $\xi$ | an unknown point, between two others, given by the mean value or Taylor theorem |
| $\hat{\ }$ (hat) | a computed or estimated value: $\hat{\mathbf x}$, $\hat\sigma$, $\hat I$ |
| $x^*$, $\mathbf x^*$ | an exact solution: a fixed point, a minimizer, an equilibrium |
| $\nabla f$, $H$, $J$ | gradient, Hessian and Jacobian ([Appendix A.2](B-multivariable.html)) |

**Indices start at 1 on paper and at 0 in Python.** The entry $a_{ij}$ is `A[i-1, j-1]`, and $\sum_{i=1}^{n}$ is `for i in range(n)`. [Appendix B.6](O-numpy.html#indices) shows how to translate.

## Errors and their signs {#errors}

The word "error" is used with two sign conventions. Where the sign matters, the chapter states it; the size $\lvert e\rvert$ is the same either way. Where no sign is stated (Chapters 7 and 10), only the size is used.

| Where | Definition | Sign |
|:--|:--|:--|
| Chapter 2 (roots) | $e_n = x_n - r$ | computed minus exact |
| Chapter 4, differences | the error of a difference formula | estimate minus exact |
| Chapter 4, integration | the error of a quadrature rule | exact minus rule |
| Chapter 8 (ODEs) | $e_n = y(t_n) - y_n$ | exact minus computed |

## Symbols with more than one meaning {#overloaded}

| Symbol | Meaning | Chapters |
|:--|:--|:--|
| $\lambda$ | an eigenvalue | 5, 6, 7, 9, 10, [A.3](C-linear-algebra.html) |
| | the coefficient in the test equation $y' = \lambda y$ (and the rate in the stiff example, with the opposite sign) | 8 |
| | a damping factor for a step, $x_n + \lambda s$ | 2 |
| | the regularization weight in $\|A\mathbf x - \mathbf b\|^2 + \lambda\|\mathbf x\|^2$, and the Levenberg–Marquardt parameter | 5, 7 |
| | a Lagrange multiplier | 7, [A.2](B-multivariable.html) |
| | the largest Lyapunov exponent | 9 |
| | a decay constant, as in $\lambda_P$ | 8 |
| $\mu$ | an eigenvalue, when $\lambda$ is already in use: of $A^{\mathsf T}A$ in the SVD, of a Jacobian | 6, 9 |
| | the smallest eigenvalue of a Hessian, with $L$ the largest | 7 |
| $\sigma$ | a singular value, $\sigma_1 \ge \sigma_2 \ge \cdots$ | 6, [A.3](C-linear-algebra.html) |
| | the standard deviation of noise, and $\hat\sigma$ its estimate | 3, 4, 7, 8 |
| | a shift in inverse iteration | 6 |
| | the Stefan–Boltzmann constant | 1 |
| $\rho$ | the spectral radius $\rho(M)$ = the largest $\lvert\lambda\rvert$ | 5, 10, [A.3](C-linear-algebra.html) |
| | the growth factor of Gaussian elimination, $\rho_n$ | 5, [A.6](N-error-analysis.html) |
| | the Rayleigh quotient $\rho(\mathbf x)$ | 6 |
| | the radius of an interval around a point | 1, 2 |
| $\tau$ | the local truncation error $\tau_{n+1}$ of an ODE method | 8 |
| | a time constant: of a gate, or of a membrane ($\tau_{\mathrm m}$) | 8, 9 |
| | a tolerance on $\lvert f(x)\rvert$ | 2 |
| $L$ | a Lipschitz constant, or a contraction constant $\lvert g'\rvert \le L < 1$ | 2, 8, [A.1](A-calculus.html) |
| | a length: of a sequence or a pendulum; the scale of $x$ in the step $h = u^{1/5}L$ | 1, 4, [A.6](N-error-analysis.html) |
| | the largest eigenvalue of a Hessian | 7 |
| | the lower triangular factor in $A = LU$ | 5 |
| | a Leslie matrix | 6 |
| $\ell$ | a length: of a pendulum, a fin, a cable or a layer of crust | 8, 9 |
| | the number of transient states of an absorbing chain | 10 |
| | the loss on one data point, $\ell_i(\mathbf c)$ | 7 |
| $u_a, u_b$ | the boundary values $u(a) = u_a$, $u(b) = u_b$ | 8 |
| $W$ | the fundamental matrix $(I - Q)^{-1}$ of an absorbing chain; $W_{ij}$ is the expected number of visits to $i$ from $j$ | 10 |
| $K$ | the second-difference matrix, with 2 on the diagonal and $-1$ beside it | 5, 6 |
| | Holling's half-saturation constant, $v = VS/(K + S)$ | 7 |
| | a carrying capacity in the logistic equation | 8 |
| | the number of steps in the Lyapunov-exponent algorithm | 9 |
| $S$ | a cubic spline | 3 |
| | the sum of squares in a linear fit | 3 |
| | prey density | 7 |
| | the number of susceptible people | 8 |
| $\Phi$ | the least-squares objective $\tfrac12\|\mathbf r(\mathbf p)\|^2$ | 7 |
| $\Psi$ | the increment function of a one-step ODE method | 8 |
| $R$ | the upper triangular factor in $A = QR$ | 6 |
| | the number of recovered people; $R_0$ the basic reproduction number | 8 |
| | a resistance, and the gas constant | 5, 9 |
| | the block of moves from transient to absorbing states in an absorbing chain | 10 |
| $R^2$ | the coefficient of determination of a fit, [[eq:r-squared]] | 3 |
| $R(z)$ | the amplification factor of an ODE method | 8 |
| $I$ | the identity matrix | all |
| | the number of infected people | 8 |
| | an injected or membrane current | 8, 9 |
| $\hat I$ | a Monte Carlo estimate of an integral | 4 |
| $N$ | a number of steps, points or starts | 4, 7, 8 |
| | the size of a population | 8 |
| | the number of molecules in the Ehrenfest model, or of gates in a patch of membrane | 10 |
| $P$ | a permutation matrix, in $PA = LU$ | 5, 6 |
| | a transition (Markov) matrix: $P_{ij}$ is the probability of moving to $i$ from $j$, so its columns add to 1 | 6, 10 |
| | a pressure, a perimeter, or a period | 2, 7, 8 |
| $Q$ | the orthogonal factor in $A = QR$ | 6 |
| | the block of moves among transient states in an absorbing chain | 10 |
| $G$ | a conductance, $G = 1/R$ | 5 |
| | the generator of a continuous-time chain, $\mathbf p' = G\mathbf p$ (its columns add to 0) | 10 |
| $E$ | an energy | 9 |
| | an error as a function of the step, $E(h)$ | 4, 8 |
| | the eccentric anomaly in Kepler's equation | 2 |
| | a reversal potential, as in $E_{\text{K}}$ | 8, 9 |
| $F$ | a system of equations $\mathbf F(\mathbf x) = \mathbf 0$ | 2 |
| | Faraday's constant, in $RT/F$ | 2 |
| | a bound $\max\|f\|$ in the existence theorem | 8 |
| | the forcing amplitude of the pendulum | 9 |
| | the average loss over the data, $F(\mathbf c) = \tfrac1m\sum_i\ell_i(\mathbf c)$ | 7 |
| $\mathcal F$ | Faraday's constant (written $\mathcal F$ where $F$ is already the forcing) | 9 |
| $g$ | the function in a fixed-point iteration $x = g(x)$ | 2, [A.1](A-calculus.html) |
| | the gradient vector in an algorithm box, $\mathbf g = \nabla f$, and a constraint $g(\mathbf x) = 0$ | 7 |
| | the right-hand side of a finite-difference system | 8 |
| | the acceleration of gravity | 9 |
| | a conductance, as in $\bar g_{\text{Na}}$ | 9 |
| $w$ | the share kept by golden-section search, $(\sqrt5 - 1)/2$ | 7 |
| | the slow variable of the FitzHugh–Nagumo model | 9 |
| $h$ | a step size (see above); also a height, and the inactivation gate of Hodgkin–Huxley | 7, 9 |
| $r$ | a root | 2 |
| | a residual vector, $\mathbf r = \mathbf b - A\hat{\mathbf x}$ | 3, 5, 7 |
| | a rank | 6 |
| | the coefficient in $-u'' + r(x)u = f$ | 8 |
| | the correlation coefficient of $x$ and $y$ | 3 |
| $q$ | the friction coefficient of the pendulum | 9 |
| | the share of starting points that find the global minimum | 7 |
| $\theta$ | an angle | 2, 9 |
| | the temperature above the air, $T - T_a$, in the cooling fin | 8 |
| $\omega$ | an angular frequency or angular velocity | 6, 9 |
| | the node polynomial $\omega(x) = \prod(x - x_i)$ | 3 |
| $M$ | an iteration matrix, $\mathbf x_{k+1} = M\mathbf x_k + \mathbf c$; $M_{\text J}$, $M_{\text{GS}}$ | 5, [A.3](C-linear-algebra.html#iterations) |
| | a bound on a derivative, as in $\lvert f''\rvert \le M$; $M_2, M_3, M_4$ bound $f'', f''', u''''$ | 2, 3, 4, 8, [A.1](A-calculus.html), [A.6](N-error-analysis.html) |
| | the second derivatives $M_i = S''(x_i)$ of a spline | 3 |
| | the composite midpoint sum $M_n$ | [Assignment 4](assignment-4.html) |
| | the mean anomaly in Kepler's equation | 2, [A.1](A-calculus.html) |
| | a mass $M(R)$ | [A.2](B-multivariable.html) |
| | the size of the population in the Moran model | 10 |
| $T$ | a temperature | 1, 2, 8, [A.1](A-calculus.html) |
| | the end time of a solution, or a period | 8, 9, 10, [A.4](D-odes.html) |
| | the trapezoid sum | 4, [B.6](O-numpy.html) |
| | a tension | 8 |
| $t$ | time | 1, 4, 8, 9, 10 |
| | the $t$ statistic $c_1/\mathrm{se}_1$, and $t^*$, the 97.5th percentile of the $t$ distribution | 3 |
| $b$ | the right-hand side $\mathbf b$ of $A\mathbf x = \mathbf b$ | 5, 6 |
| | the batch size in stochastic gradient descent | 7 |
| $V$ | a volume | 4, 7 |
| | a membrane voltage | 2, 8, 9 |
| | Holling's maximum feeding rate | 7 |
| | the matrix whose columns are eigenvectors, $A = V\Lambda V^{-1}$ | 5, 6, [A.3](C-linear-algebra.html) |
| | a Lyapunov function | 9 |
| $A$ | a matrix (see above) | all |
| | an area | 7, 8 |
| | the Arrhenius factor, in $\ln A$ | 3 |
| $\alpha, \beta$ | a step length and an update weight (steepest descent, conjugate gradients) | 5, 7 |
| | rates in a model: logistic growth $\alpha$, transmission $\beta$; gate rates $\alpha_n, \beta_n$ | 8, 9 |
| | $\beta = v/c$ in relativity | 1 |
| | bounds or constants in a theorem | 2, 9 |
| | the relative sizes of perturbations of $A$ and $\mathbf b$ | [A.6](N-error-analysis.html) |
| $\gamma$ | $\gamma_k = ku/(1 - ku)$, the bound on $k$ rounding errors | 1, [A.6](N-error-analysis.html) |
| | the Lorentz factor | 1 |
| | a Lipschitz constant of the Jacobian | 2 |
| | the recovery rate in the SIR model | 8 |
| | the recovery parameter of FitzHugh–Nagumo | 9 |
| $C$ | the rate in the definition of the order of convergence | 2 |
| | the constant in an error bound, as in $\lvert\tau\rvert \le Ch^{p+1}$ | 6, 8, 9, [A.4](D-odes.html) |
| | a heat capacity $C_p$ | [A.1](A-calculus.html) |
| $n$ | a size: the number of unknowns, points or nodes | all |
| | the number of fit parameters | 7 |
| | the potassium gate of Hodgkin–Huxley | 9 |
| $m$ | the number of measurements or equations | 3, 5, 7 |
| | a mass; the sodium gate of Hodgkin–Huxley; the multiplicity of a root | 9, 2 |

If you meet a symbol that is not defined near where it is used, and not listed here, please tell me: it is a gap in the notes.

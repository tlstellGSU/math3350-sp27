---
title: "References"
---

The books, papers, data and software used in these notes. Each chapter ends with a list of the matching sections, under **References and further reading**, with links to the entries here. All of the course material is written for this course: no text, figure or code is copied from these books. The free books are the main texts; the others are optional references, and you do not need to buy them.

## Main texts (free online) {#free}

- []{#nelson}Nelson, B. *Scientific Computing with Python*. Online book. <https://caam37830.github.io/book/00_python/using_python.html>
- []{#severance}Severance, C. R. *Python for Everybody*. Online book. <https://www.py4e.com/>
- []{#wentworth}Wentworth, P., Elkner, J., Downey, A. B. and Meyers, C. *How to Think Like a Computer Scientist: Learning with Python 3*, 3rd edition (documentation release of April 17, 2020). <https://openbookproject.net/thinkcs/python/english3e/>

## Textbooks (optional references) {#books}

- []{#brown}Brown, J. D. *Introduction to Scientific Computation: A First Course for Physics, Mathematics and Engineering Majors*. Hackensack, NJ: World Scientific, 2026. ISBN 9789819815487 (hardcover), 9789819816644 (paperback).
- []{#kutz}Kutz, J. N. *Data-Driven Modeling & Scientific Computation: Methods for Complex Systems & Big Data*, 2nd edition. Oxford: Oxford University Press, 2026. ISBN 9780198929093, 9780198929086 (paperback).
- []{#mitsotakis}Mitsotakis, D. *Computational Mathematics: An Introduction to Numerical Analysis and Scientific Computing with Python*. Boca Raton, FL: CRC Press, 2023. ISBN 9781032262390 (hardback), 9781032262406 (paperback).
- []{#small}Small, M. *Dynamics of Biological Systems*. Boca Raton, FL: CRC Press, 2012. ISBN 9781439897065 (ebook).
- []{#smith}Smith, J. *Scientific Computing with Python: Mastering NumPy and SciPy*. HiTeX Press, 2024.
- []{#stanescu}Stanescu, D. and Lee, L. *A Gentle Introduction to Scientific Computing*. Numerical Analysis and Scientific Computing Series. Boca Raton, FL: CRC Press, 2022. ISBN 9780367206840 (hardback), 9781032261317 (paperback).

## Papers and data used in the chapters {#papers}

- []{#hodgkin-huxley}Hodgkin, A. L. and Huxley, A. F. "A quantitative description of membrane current and its application to conduction and excitation in nerve." *Journal of Physiology* 117(4), 500–544 (1952). [doi:10.1113/jphysiol.1952.sp004764](https://doi.org/10.1113/jphysiol.1952.sp004764). The model of [Chapter 9](09-dynamics.html).
- []{#bmj1978}"Influenza in a boarding school." *British Medical Journal* 1(6112), News and Notes, March 4, 1978. The data of [Chapter 8](08-odes.html#influenza), as transcribed in the `outbreaks` R package: <https://www.reconverse.org/outbreaks/reference/influenza_england_1978_school.html>
- []{#marko-siggia}Marko, J. F. and Siggia, E. D. "Stretching DNA." *Macromolecules* 28(26), 8759–8770 (1995). [doi:10.1021/ma00130a008](https://doi.org/10.1021/ma00130a008). The worm-like-chain force formula of [Chapter 4](04-calculus.html#practice), Problem 2.
- []{#kittel}Kittel, C. *Introduction to Solid State Physics*, 7th edition. New York: Wiley, 1996. The Debye temperature of copper, 343 K (the low-temperature value), used in [Chapter 4](04-calculus.html#debye).
- []{#gardner-toggle}Gardner, T. S., Cantor, C. R. and Collins, J. J. "Construction of a genetic toggle switch in *Escherichia coli*." *Nature* 403(6767), 339–342 (2000). [doi:10.1038/35002131](https://doi.org/10.1038/35002131). The toggle-switch model of [Assignment 8](assignment-8.html), Part 2.
- []{#census}U.S. Census Bureau. Resident population of the United States at each census. <https://www.census.gov/data/tables/time-series/dec/popchange-data-text.html>. The data of [Chapter 3](03-fitting.html).
- []{#lauchli}Läuchli, P. "Jordan-Elimination und Ausgleichung nach kleinsten Quadraten." *Numerische Mathematik* 3, 226–240 (1961). [doi:10.1007/BF01386022](https://doi.org/10.1007/BF01386022). The source usually cited for the $3 \times 2$ matrix of [Assignment 6](assignment-6.html), Part 4.
- []{#whittaker}Whittaker, E. T. "On a new method of graduation." *Proceedings of the Edinburgh Mathematical Society* 41, 63–75 (1923). [doi:10.1017/S0013091500077853](https://doi.org/10.1017/S0013091500077853). The smoother of [Chapter 5](05-linear.html#smoothing); Whittaker penalizes third differences (p. 64).
- []{#yannakakis}Yannakakis, M. "Computing the minimum fill-in is NP-complete." *SIAM Journal on Algebraic and Discrete Methods* 2(1), 77–79 (1981). [doi:10.1137/0602010](https://doi.org/10.1137/0602010). The fill-in remark of [Chapter 5](05-linear.html#fill-in).
- []{#eilers}Eilers, P. H. C. "A perfect smoother." *Analytical Chemistry* 75(14), 3631–3636 (2003). [doi:10.1021/ac034173t](https://doi.org/10.1021/ac034173t). The modern, sparse-matrix form of the smoother of [Chapter 5](05-linear.html#smoothing).
- []{#student}Student [W. S. Gosset]. "The probable error of a mean." *Biometrika* 6(1), 1–25 (1908). [doi:10.2307/2331554](https://doi.org/10.2307/2331554). The $t$ distribution of [Chapter 3](03-fitting.html#inference).
- []{#robbins-monro}Robbins, H. and Monro, S. "A stochastic approximation method." *The Annals of Mathematical Statistics* 22(3), 400–407 (1951). [doi:10.1214/aoms/1177729586](https://doi.org/10.1214/aoms/1177729586). The origin of the stochastic gradient method of [Chapter 7](07-optimization.html#sgd).

## Further reading cited in the theorems {#further}

The theorem boxes state some results without a full proof and point to one of these for it. None of them is required for the course.

**Numerical linear algebra**

- []{#higham}Higham, N. J. *Accuracy and Stability of Numerical Algorithms*, 2nd edition. Philadelphia: SIAM, 2002.
- []{#trefethen-bau}Trefethen, L. N. and Bau, D. *Numerical Linear Algebra*. Philadelphia: SIAM, 1997.
- []{#golub-van-loan}Golub, G. H. and Van Loan, C. F. *Matrix Computations*, 4th edition. Baltimore: Johns Hopkins University Press, 2013.
- []{#davis-sparse}Davis, T. A. *Direct Methods for Sparse Linear Systems*. Philadelphia: SIAM, 2006. Sparse storage and fill-reducing orderings, for [Chapter 5](05-linear.html#sparse).
- []{#horn-johnson}Horn, R. A. and Johnson, C. R. *Matrix Analysis*, 2nd edition. Cambridge: Cambridge University Press, 2013.
- []{#wilkinson}Wilkinson, J. H. "Error analysis of direct methods of matrix inversion." *Journal of the ACM* 8(3), 281–330 (1961).
- []{#eckart-young}Eckart, C. and Young, G. "The approximation of one matrix by another of lower rank." *Psychometrika* 1(3), 211–218 (1936).
- []{#mirsky}Mirsky, L. "Symmetric gauge functions and unitarily invariant norms." *Quarterly Journal of Mathematics* 11(1), 50–59 (1960).

**Approximation, quadrature and analysis**

- []{#trefethen-atap}Trefethen, L. N. *Approximation Theory and Approximation Practice*. Philadelphia: SIAM, 2013.
- []{#de-boor}de Boor, C. *A Practical Guide to Splines*, revised edition. New York: Springer, 2001.
- []{#davis-rabinowitz}Davis, P. J. and Rabinowitz, P. *Methods of Numerical Integration*, 2nd edition. Orlando: Academic Press, 1984.
- []{#stoer-bulirsch}Stoer, J. and Bulirsch, R. *Introduction to Numerical Analysis*, 3rd edition. New York: Springer, 2002.

**Nonlinear equations and optimization**

- []{#dennis-schnabel}Dennis, J. E. and Schnabel, R. B. *Numerical Methods for Unconstrained Optimization and Nonlinear Equations*. Philadelphia: SIAM, 1996.
- []{#nocedal-wright}Nocedal, J. and Wright, S. J. *Numerical Optimization*, 2nd edition. New York: Springer, 2006.
- []{#boyd-vandenberghe}Boyd, S. and Vandenberghe, L. *Convex Optimization*. Cambridge: Cambridge University Press, 2004.

**Differential equations and dynamical systems**

- []{#coddington-levinson}Coddington, E. A. and Levinson, N. *Theory of Ordinary Differential Equations*. New York: McGraw-Hill, 1955.
- []{#hairer-1}Hairer, E., Nørsett, S. P. and Wanner, G. *Solving Ordinary Differential Equations I: Nonstiff Problems*, 2nd edition. Berlin: Springer, 1993.
- []{#hairer-2}Hairer, E. and Wanner, G. *Solving Ordinary Differential Equations II: Stiff and Differential-Algebraic Problems*, 2nd edition. Berlin: Springer, 1996.
- []{#hairer-lubich-wanner}Hairer, E., Lubich, C. and Wanner, G. *Geometric Numerical Integration*, 2nd edition. Berlin: Springer, 2006.
- []{#perko}Perko, L. *Differential Equations and Dynamical Systems*, 3rd edition. New York: Springer, 2001.
- []{#strogatz}Strogatz, S. H. *Nonlinear Dynamics and Chaos*, 2nd edition. Boulder: Westview Press, 2015.
- []{#guckenheimer-holmes}Guckenheimer, J. and Holmes, P. *Nonlinear Oscillations, Dynamical Systems, and Bifurcations of Vector Fields*. New York: Springer, 1983.
- []{#kuznetsov}Kuznetsov, Y. A. *Elements of Applied Bifurcation Theory*, 3rd edition. New York: Springer, 2004.
- []{#eckmann-ruelle}Eckmann, J.-P. and Ruelle, D. "Ergodic theory of chaos and strange attractors." *Reviews of Modern Physics* 57(3), 617–656 (1985).
- []{#leveque}LeVeque, R. J. *Finite Difference Methods for Ordinary and Partial Differential Equations*. Philadelphia: SIAM, 2007.
- []{#grinstead-snell}Grinstead, C. M. and Snell, J. L. *Introduction to Probability*, 2nd revised edition. Providence: American Mathematical Society, 1997. Free online.
- []{#durrett}Durrett, R. *Probability: Theory and Examples*, 5th edition. Cambridge: Cambridge University Press, 2019.
- []{#kemeny-snell}Kemeny, J. G. and Snell, J. L. *Finite Markov Chains*. Princeton: Van Nostrand, 1960. Reprinted by Springer, 1976.
- []{#norris}Norris, J. R. *Markov Chains*. Cambridge: Cambridge University Press, 1997.
- []{#levin-peres-wilmer}Levin, D. A., Peres, Y. and Wilmer, E. L. *Markov Chains and Mixing Times*, 2nd edition. Providence: American Mathematical Society, 2017.
- []{#gillespie-1977}Gillespie, D. T. "Exact stochastic simulation of coupled chemical reactions." *The Journal of Physical Chemistry* 81(25), 2340–2361 (1977).
- []{#metropolis-1953}Metropolis, N., Rosenbluth, A. W., Rosenbluth, M. N., Teller, A. H. and Teller, E. "Equation of state calculations by fast computing machines." *The Journal of Chemical Physics* 21(6), 1087–1092 (1953).

## Software {#software}

- []{#matplotlib}Hunter, J. D. "Matplotlib: A 2D Graphics Environment." *Computing in Science & Engineering* 9(3), 90–95 (2007). [doi:10.1109/MCSE.2007.55](https://doi.org/10.1109/MCSE.2007.55)
- []{#numpy}Harris, C. R., Millman, K. J., van der Walt, S. J. et al. "Array programming with NumPy." *Nature* 585(7825), 357–362 (2020). [doi:10.1038/s41586-020-2649-2](https://doi.org/10.1038/s41586-020-2649-2)
- []{#scipy}Virtanen, P. et al. "SciPy 1.0: Fundamental Algorithms for Scientific Computing in Python." *Nature Methods* 17(3), 261–272 (2020). [doi:10.1038/s41592-019-0686-2](https://doi.org/10.1038/s41592-019-0686-2)
- []{#sympy}Meurer, A., Smith, C. P., Paprocki, M. et al. "SymPy: symbolic computing in Python." *PeerJ Computer Science* 3, e103 (2017). [doi:10.7717/peerj-cs.103](https://doi.org/10.7717/peerj-cs.103)
- []{#pandas}McKinney, W. "Data structures for statistical computing in Python." *Proceedings of the 9th Python in Science Conference*, 56–61 (2010). [doi:10.25080/Majora-92bf1922-00a](https://doi.org/10.25080/Majora-92bf1922-00a)
- []{#pyodide}Pyodide, Python in the web browser, which runs the example boxes on this site. <https://pyodide.org>

## Figures {#figures}

- []{#rougier}Rougier, N. P., Droettboom, M. and Bourne, P. E. "Ten Simple Rules for Better Figures." *PLoS Computational Biology* 10(9), e1003833 (2014). [doi:10.1371/journal.pcbi.1003833](https://doi.org/10.1371/journal.pcbi.1003833). See [Appendix C.4](K-figures.html#sources).

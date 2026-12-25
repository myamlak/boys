# References

The methods of this library, those it is compared with, and further reading. [CITATION.bib](../CITATION.bib) has the
entries for BibTeX, and an entry for the library itself.

## The function and the integrals

- S. F. Boys, *Electronic wave functions. I. A general method of calculation for the stationary states of any molecular system*, Proceedings of the Royal Society of London, Series A 200, 542–554 (1950), [doi:10.1098/rspa.1950.0036](https://doi.org/10.1098/rspa.1950.0036): Gaussian basis functions, and the integral that carries the name of the author.
- I. Shavitt, *The Gaussian function in calculations of statistical mechanics and quantum mechanics*, Methods in Computational Physics 2, 1–45 (1963): the Taylor series and the recursions of F_n.
- L. E. McMurchie, E. R. Davidson, *One- and two-electron integrals over cartesian gaussian functions*, Journal of Computational Physics 26, 218–231 (1978), [doi:10.1016/0021-9991(78)90092-X](https://doi.org/10.1016/0021-9991%2878%2990092-X): Hermite integrals, and a table with a Taylor series.
- S. Obara, A. Saika, *Efficient recursive computation of molecular integrals over Cartesian Gaussian functions*, The Journal of Chemical Physics 84, 3963–3974 (1986), [doi:10.1063/1.450106](https://doi.org/10.1063/1.450106): recursion over Cartesian functions.
- M. Head-Gordon, J. A. Pople, *A method for two-electron Gaussian integral and integral derivative evaluation using recurrence relations*, The Journal of Chemical Physics 89, 5777–5786 (1988), [doi:10.1063/1.455553](https://doi.org/10.1063/1.455553): recursion with fewer steps for contracted functions.
- M. Dupuis, J. Rys, H. F. King, *Evaluation of molecular integrals over Gaussian basis functions*, The Journal of Chemical Physics 65, 111–116 (1976), [doi:10.1063/1.432807](https://doi.org/10.1063/1.432807): Rys quadrature.
- S. Reine, T. Helgaker, R. Lindh, *Multi-electron integrals*, WIREs Computational Molecular Science 2, 290–303 (2012), [doi:10.1002/wcms.78](https://doi.org/10.1002/wcms.78): review of integrals over many electrons.
- T. Helgaker, P. Jørgensen, J. Olsen, *Molecular electronic-structure theory*, Wiley (2000), [doi:10.1002/9781119019572](https://doi.org/10.1002/9781119019572): textbook.

## Methods for F_n(x)

- L. J. Schaad, G. O. Morrell, *Approximations for the functions F_m(z) occurring in molecular calculations with a Gaussian basis*, The Journal of Chemical Physics 54, 1965–1967 (1971), [doi:10.1063/1.1675126](https://doi.org/10.1063/1.1675126): rational approximations.
- W. Gautschi, *A computational procedure for incomplete gamma functions*, ACM Transactions on Mathematical Software 5, 466–481 (1979), [doi:10.1145/355853.355863](https://doi.org/10.1145/355853.355863): the incomplete gamma function, of which F_n is a special case.
- F. E. Harris, *Evaluation of GTO molecular integrals*, International Journal of Quantum Chemistry 23, 1469–1478 (1983), [doi:10.1002/qua.560230429](https://doi.org/10.1002/qua.560230429).
- P. M. W. Gill, B. G. Johnson, J. A. Pople, *Two-electron repulsion integrals over Gaussian s functions*, International Journal of Quantum Chemistry 40, 745–752 (1991), [doi:10.1002/qua.560400604](https://doi.org/10.1002/qua.560400604): table with a cubic Chebyshev interpolation.
- H. Früchtl, P. Otto, *A new algorithm for the evaluation of the incomplete gamma function on vector computers*, ACM Transactions on Mathematical Software 20, 436–446 (1994), [doi:10.1145/198429.198432](https://doi.org/10.1145/198429.198432): vector computers.
- K. Ishida, *ACE algorithm for the rapid evaluation of the electron-repulsion integral over Gaussian-type orbitals*, International Journal of Quantum Chemistry 59, 209–218 (1996), [doi:10.1002/(SICI)1097-461X(1996)59:3&lt;209::AID-QUA4&gt;3.0.CO;2-1](https://doi.org/10.1002/%28SICI%291097-461X%281996%2959:3%3C209::AID-QUA4%3E3.0.CO;2-1).
- B. A. Mamedov, *On the evaluation of Boys functions using downward recursion relation*, Journal of Mathematical Chemistry 36, 301–306 (2004), [doi:10.1023/b:jomc.0000044226.49921.f5](https://doi.org/10.1023/b:jomc.0000044226.49921.f5): downward recursion.
- I. I. Guseinov, B. A. Mamedov, *Evaluation of the Boys function using analytical relations*, Journal of Mathematical Chemistry 40, 179–183 (2006), [doi:10.1007/s10910-005-9023-3](https://doi.org/10.1007/s10910-005-9023-3): analytical relations.
- A. K. H. Weiss, C. Ochsenfeld, *A rigorous and optimized strategy for the evaluation of the Boys function kernel in molecular electronic structure theory*, Journal of Computational Chemistry 36, 1390–1398 (2015), [doi:10.1002/jcc.23935](https://doi.org/10.1002/jcc.23935): error bounds, and the choice of method they allow.
- G. Beylkin, S. Sharma, *A fast algorithm for computing the Boys function*, The Journal of Chemical Physics 155, 174117 (2021), [doi:10.1063/5.0062444](https://doi.org/10.1063/5.0062444): sums of exponentials.
- D. N. Laikov, *Global approximation to the Boys functions for vectorized computation*, The Journal of Chemical Physics 163, 024104 (2025), [doi:10.1063/5.0275063](https://doi.org/10.1063/5.0275063): one approximation for all x.
- R. Vikhamar-Sandberg, M. Repisky, *Efficient Boys function evaluation using minimax approximation*, The Journal of Chemical Physics 164, 154111 (2026), [doi:10.1063/5.0316073](https://doi.org/10.1063/5.0316073): minimax quotients in intervals.
- L. Yan, W. Wu, P. Su, *Fast and accurate Boys function evaluation using nonuniform gridded Taylor expansions*, [arXiv:2611.32943](https://arxiv.org/abs/2611.32943) (2026): Taylor series on a grid with intervals of different widths.

## Graphics processors

- I. S. Ufimtsev, T. J. Martínez, *Quantum chemistry on graphical processing units. 1. Strategies for two-electron integral evaluation*, Journal of Chemical Theory and Computation 4, 222–231 (2008), [doi:10.1021/ct700268q](https://doi.org/10.1021/ct700268q): integrals on graphics processors.
- G. Mazur, M. Makowski, R. Łazarski, *Boys function evaluation on graphical processing units*, Journal of Mathematical Chemistry 54, 2022–2047 (2016), [doi:10.1007/s10910-016-0668-x](https://doi.org/10.1007/s10910-016-0668-x): Boys function on graphics processors.
- S. Tsuji, Y. Ito, K. Nakano, A. Kasagi, *Efficient GPU-accelerated bulk evaluation of the Boys function for quantum chemistry*, 2023 Eleventh International Symposium on Computing and Networking (CANDAR), 49–58 (2023), [doi:10.1109/candar60563.2023.00014](https://doi.org/10.1109/candar60563.2023.00014).
- S. Tsuji, Y. Ito, K. Nakano, A. Kasagi, *GPU acceleration of the Boys function evaluation in computational quantum chemistry*, Concurrency and Computation: Practice and Experience 37, e8328 (2025), [doi:10.1002/cpe.8328](https://doi.org/10.1002/cpe.8328).

## Integral libraries in the comparison

- E. F. Valeev, *Libint: a library for the evaluation of molecular integrals of many-body operators over Gaussian functions*, version 2.14.1, <https://github.com/evaleev/libint>.
- Q. Sun, *Libcint: An efficient general integral library for Gaussian basis functions*, Journal of Computational Chemistry 36, 1664–1671 (2015), [doi:10.1002/jcc.23981](https://doi.org/10.1002/jcc.23981).
- A. Asadchev, E. F. Valeev, *3-center and 4-center 2-particle Gaussian AO integrals on modern accelerated processors*, The Journal of Chemical Physics 160, 244109 (2024), [doi:10.1063/5.0217001](https://doi.org/10.1063/5.0217001): LibintX, on graphics processors.
- A. Asadchev, E. F. Valeev, *Implementation of McMurchie–Davidson algorithm for Gaussian AO integrals suited for SIMD processors*, The Journal of Physical Chemistry A 129, 9788–9797 (2025), [doi:10.1021/acs.jpca.5c04136](https://doi.org/10.1021/acs.jpca.5c04136): integrals in vector registers.

## Numerical methods

- C. W. Clenshaw, *A note on the summation of Chebyshev series*, Mathematics of Computation 9, 118–120 (1955), [doi:10.1090/s0025-5718-1955-0071856-0](https://doi.org/10.1090/s0025-5718-1955-0071856-0): the sum of a Chebyshev series, used by `Scheme::kSplitClenshaw`.
- L. N. Trefethen, *Approximation theory and approximation practice, extended edition*, SIAM (2019), [doi:10.1137/1.9781611975949](https://doi.org/10.1137/1.9781611975949): interpolation at Chebyshev points, used for the fits.
- W. Gautschi, *Computational aspects of three-term recurrence relations*, SIAM Review 9, 24–82 (1967), [doi:10.1137/1009002](https://doi.org/10.1137/1009002): why a recursion is stable in one direction only.
- T. J. Dekker, *A floating-point technique for extending the available precision*, Numerische Mathematik 18, 224–242 (1971), [doi:10.1007/BF01397083](https://doi.org/10.1007/BF01397083): products and sums with their rounding errors, used by `Digits::kMost`.
- T. Ogita, S. M. Rump, S. Oishi, *Accurate sum and dot product*, SIAM Journal on Scientific Computing 26, 1955–1988 (2005), [doi:10.1137/030601818](https://doi.org/10.1137/030601818): sums that carry their rounding errors along.
- N. J. Higham, *Accuracy and stability of numerical algorithms*, SIAM (2002), [doi:10.1137/1.9780898718027](https://doi.org/10.1137/1.9780898718027): rounding errors and how to bound them.
- F. Johansson, *Arb: Efficient arbitrary-precision midpoint-radius interval arithmetic*, IEEE Transactions on Computers 66, 1281–1292 (2017), [doi:10.1109/TC.2017.2690633](https://doi.org/10.1109/TC.2017.2690633): interval arithmetic, used by the proofs through python-flint.

## Accuracy of integrals

- G. Knizia, W. Li, S. Simon, H.-J. Werner, *Determining the numerical stability of quantum chemistry algorithms*, Journal of Chemical Theory and Computation 7, 2387–2398 (2011), [doi:10.1021/ct200239p](https://doi.org/10.1021/ct200239p): errors of integral programs, found by changing the rounding.
- P. P. Janes, A. P. Rendell, *Including rigorous numerical bounds in quantum chemistry calculations: Gaussian integral evaluation*, 11th IEEE International Conference on Computational Science and Engineering, 75–82 (2008), [doi:10.1109/CSE.2008.14](https://doi.org/10.1109/CSE.2008.14): bounds for the rounding errors of integrals.
- P. P. Janes, A. P. Rendell, *Placing rigorous bounds on numerical errors in Hartree-Fock energy computations*, Journal of Chemical Theory and Computation 7, 1631–1639 (2011), [doi:10.1021/ct200026t](https://doi.org/10.1021/ct200026t): the same for Hartree-Fock energies.

## Test data

- T. H. Dunning, *Gaussian basis sets for use in correlated molecular calculations. I. The atoms boron through neon and hydrogen*, The Journal of Chemical Physics 90, 1007–1023 (1989), [doi:10.1063/1.456153](https://doi.org/10.1063/1.456153): the basis sets cc-pVXZ, used by the molecule benchmark.
- B. P. Pritchard, D. Altarawy, B. Didier, T. D. Gibson, T. L. Windus, *New basis set exchange: An open, up-to-date resource for the molecular sciences community*, Journal of Chemical Information and Modeling 59, 4814–4820 (2019), [doi:10.1021/acs.jcim.9b00725](https://doi.org/10.1021/acs.jcim.9b00725): the source of the exponents.

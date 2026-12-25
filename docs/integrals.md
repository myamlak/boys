# Molecular integrals

Each recipe is a complete piece of code. All of them are compiled and run whenever the library changes.
Lengths are in bohr, energies in hartree, and the Gaussians have no norm.

## Common principle

The product of two Gaussians with the exponents a and b at the points A and B is one Gaussian:

- its exponent is p = a + b,
- its centre is P = (a A + b B) / p,
- its factor is exp(−a b / p · |A − B|²).

After that every Coulomb integral has the form *factor* · F_n(α R²):

| Integral | α | R is the distance from |
| --- | --- | --- |
| attraction to a nucleus at C | p | P to C |
| repulsion of two products with exponents p and q | p q / (p + q) | P to Q |
| attraction to a nucleus of finite size with exponent z | p z / (p + z) | P to C |

The nucleus of finite size is a Gaussian charge of total 1. Its factor is that of the point nucleus times
√(z / (p + z)).

## Nuclear attraction

(a| 1/r_C |b) = 2π/p · exp(−a b/p · |A−B|²) · F_0(p |P−C|²)

```cpp
#include <boys/boys.hpp>
#include <cmath>
#include <cstdio>

const double pi = 3.14159265358979323846;
const double a = 0.8, b = 1.1;                 // two s functions on the z axis
const double A = 0.0, B = 1.4, C = 0.5;        // and the nucleus
const double p = a + b;
const double P = (a * A + b * B) / p;
const double value = 2.0 * pi / p * std::exp(-a * b / p * (A - B) * (A - B))
                     * boys::Single<0>(p * (P - C) * (P - C));
std::printf("%.12f\n", value);
```

[hydrogen_molecule.cpp](../examples/hydrogen_molecule.cpp) uses this and the next recipe for a complete
Hartree-Fock energy.

## Electron repulsion

(ab|cd) = 2π^(5/2) / (p q √(p+q)) · factors · F_0(p q/(p+q) |P−Q|²)

```cpp
#include <boys/boys.hpp>
#include <cmath>
#include <cstdio>

const double pi = 3.14159265358979323846;
const double p = 1.9, q = 0.7;                 // the exponents of the two products
const double square = 1.2 * 1.2;               // |P - Q|^2
const double alpha = p * q / (p + q);
const double value = 2.0 * std::pow(pi, 2.5) / (p * q * std::sqrt(p + q))
                     * boys::Single<0>(alpha * square);
std::printf("%.12f\n", value);
```

## Potential and field of a Gaussian charge

A charge q spread out as q (p/π)^(3/2) exp(−p r²) has at the distance r the potential
2 q √(p/π) F_0(p r²). Because F_n′(x) = −F_(n+1)(x), each derivative needs one order more:

```cpp
#include <boys/boys.hpp>
#include <cmath>
#include <cstdio>

const double pi = 3.14159265358979323846;
const double p = 0.8, r = 1.7;
double f[2];
boys::AllOrders<1>(p * r * r, f);
const double factor = 2.0 * std::sqrt(p / pi);
const double potential = factor * f[0];
const double field = factor * 2.0 * p * r * f[1];     // minus the derivative along r
if (std::fabs(potential - std::erf(std::sqrt(p) * r) / r) > 1e-15) return 1;
std::printf("%.12f %.12f\n", potential, field);
```

[potential_and_field.cpp](../examples/potential_and_field.cpp) does it for many charges and a grid, and
[potential_on_a_device.cu](../examples/potential_on_a_device.cu) on a GPU.

## Higher angular momenta

An integral with the total angular momentum L needs F_0 to F_L at one x. The recipe has three steps:

1. Collect the x of all primitives.
2. Compute all orders in one call: `boys::AllN<L>(x, f, count, ...)`.
3. Multiply F_n by (−2α)^n and go on with the recursion of your method: [McMurchie and
   Davidson](https://doi.org/10.1016/0021-9991%2878%2990092-X), [Obara and Saika](https://doi.org/10.1063/1.450106), or [Head-Gordon and
   Pople](https://doi.org/10.1063/1.455553).

[electron_repulsion.cpp](../examples/electron_repulsion.cpp) is a complete contracted shell quartet for any
angular momenta. Gradients and Hessians need L + 1 and L + 2.

These recursions subtract numbers of similar size at high L, and the rounding of F_n is amplified. In double precision this rarely
matters. In single precision it does: [Accuracy of integrals](accuracy.md#accuracy-of-integrals).

## Range-separated Coulomb interaction

Range-separated functionals replace 1/r by erf(ωr)/r. Only α and the factor change:
α_ω = α ω²/(α + ω²), and the integral gets the factor √(ω²/(α + ω²)). The short range is the full integral
minus the long-range one.

```cpp
#include <boys/boys.hpp>
#include <cmath>
#include <cstdio>

const double alpha = 0.9, omega = 0.33, square = 2.5;
const double scale = omega * omega / (alpha + omega * omega);
const double x[2] = {alpha * square, scale * alpha * square};
double f[2 * 5];
boys::AllN<4>(x, f, 2, boys::ByOrder{});              // f[2 n] full, f[2 n + 1] long range
double longRange[5];
double power = std::sqrt(scale);

for (int n = 0; n <= 4; ++n)
{
    longRange[n] = power * f[2 * n + 1];              // instead of F_n(alpha square)
    power *= scale;                                   // from (-2 alpha)^n to (-2 alpha_omega)^n
}

const double shortRange = f[0] - longRange[0];

// For n = 0 there is a formula to compare with.
const double root = std::sqrt(3.14159265358979323846 / x[0]) / 2.0;
const double exact = root * (std::erf(std::sqrt(x[0])) - std::erf(std::sqrt(x[1])));
if (std::fabs(shortRange - exact) > 1e-15) return 1;
std::printf("%.12f\n", shortRange);
```

When ω is small and the distance is short, the difference in the last step loses digits. Compute the short
range directly then, if you need it to full accuracy.

## Other applications

The same function gives the error function: F_0(x) = ½ √(π/x) erf(√x). So `boys::FixedN<0>` computes erf for
an array of numbers in vector registers.

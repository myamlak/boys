// The Hartree-Fock energy of the hydrogen molecule from nothing but this library: all integrals of
// two STO-3G functions, 1.4 bohr apart, where the textbook value is -1.1167 hartree (A. Szabo and
// N. S. Ostlund, Modern Quantum Chemistry). With s functions only F_0 is needed.

#include <boys/boys.hpp>
#include <cmath>
#include <cstdio>
#include <numbers>

namespace {

constexpr double kPi = std::numbers::pi;

// Three Gaussians, c exp(-a r^2), for an exponent of 1.24 of the Slater function.
constexpr double kExponent[3] = {3.42525091, 0.62391373, 0.16885540};
constexpr double kCoefficient[3] = {0.15432897, 0.53532814, 0.44463454};

// The product of two Gaussians on the axis of the molecule: another one, at another place.
struct Pair {
    double p; // the exponent
    double at; // the centre
    double factor;
};

Pair PairOf(int i, double a, int j, double b) {
    const double p = kExponent[i] + kExponent[j];
    const double norm = std::pow(4.0 * kExponent[i] * kExponent[j] / (kPi * kPi), 0.75);
    const double apart = kExponent[i] * kExponent[j] / p * (a - b) * (a - b);
    return {p,
            (kExponent[i] * a + kExponent[j] * b) / p,
            kCoefficient[i] * kCoefficient[j] * norm * std::exp(-apart)};
}

// Calls use(i, j, pair) for the nine products of the functions at a and b.
template <typename Use> void ForEachPair(double a, double b, const Use& use) {
    for (int i = 0; i < 3; ++i)
    {
        for (int j = 0; j < 3; ++j)
        {
            use(i, j, PairOf(i, a, j, b));
        }
    }
}

double Overlap(double a, double b) {
    double sum = 0.0;
    ForEachPair(a, b, [&](int, int, const Pair& p) { sum += p.factor * std::pow(kPi / p.p, 1.5); });
    return sum;
}

double Kinetic(double a, double b) {
    double sum = 0.0;
    ForEachPair(a, b, [&](int i, int j, const Pair& p) {
        const double mu = kExponent[i] * kExponent[j] / p.p;
        sum += p.factor * mu * (3.0 - 2.0 * mu * (a - b) * (a - b)) * std::pow(kPi / p.p, 1.5);
    });
    return sum;
}

// The attraction by a nucleus of charge 1 at c: -(2 pi / p) F_0(p (P - c)^2) for each product.
double Nuclear(double a, double b, double c) {
    double sum = 0.0;
    ForEachPair(a, b, [&](int, int, const Pair& p) {
        const double x = p.p * (p.at - c) * (p.at - c);
        sum -= p.factor * 2.0 * kPi / p.p * boys::Single<0>(x);
    });
    return sum;
}

// The repulsion (ab|cd): 2 pi^(5/2) / (p q sqrt(p + q)) F_0(p q / (p + q) (P - Q)^2).
double Repulsion(double a, double b, double c, double d) {
    double sum = 0.0;
    ForEachPair(a, b, [&](int, int, const Pair& p) {
        ForEachPair(c, d, [&](int, int, const Pair& q) {
            const double x = p.p * q.p / (p.p + q.p) * (p.at - q.at) * (p.at - q.at);
            sum += p.factor * q.factor * 2.0 * std::pow(kPi, 2.5) /
                   (p.p * q.p * std::sqrt(p.p + q.p)) * boys::Single<0>(x);
        });
    });
    return sum;
}

} // namespace

int main() {
    const double a = 0.0;
    const double b = 1.4;

    // Both electrons are in the orbital (A + B) / sqrt(2 + 2 S), by symmetry.
    const double square = 1.0 / (2.0 + 2.0 * Overlap(a, b));
    const auto core = [&](double i, double j) {
        return Kinetic(i, j) + Nuclear(i, j, a) + Nuclear(i, j, b);
    };
    const double one = 2.0 * square * (core(a, a) + core(a, b));
    const double two = 2.0 * square * square *
                       (Repulsion(a, a, a, a) + Repulsion(a, a, b, b) +
                        4.0 * Repulsion(a, a, a, b) + 2.0 * Repulsion(a, b, a, b));
    const double energy = 2.0 * one + two + 1.0 / (b - a);
    std::printf("The energy of H2 is %.6f hartree.\n", energy);
    return std::fabs(energy + 1.1167) < 1e-4 ? 0 : 1;
}

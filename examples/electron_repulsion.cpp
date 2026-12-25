// The electron repulsion integrals of one contracted shell quartet, for any angular momenta, by the
// method of McMurchie and Davidson. It shows where the library belongs in an integral program:
//
//   1. collect the argument x of every primitive quartet,
//   2. compute F_0 to F_L for all of them in one call,
//   3. use them.
//
// The order L, the sum of the four angular momenta, is known when compiling.

#include <array>
#include <boys/boys.hpp>
#include <cmath>
#include <cstdio>
#include <numbers>
#include <vector>

namespace {

using Vector = std::array<double, 3>;

struct Shell {
    Vector at;
    std::vector<double> exponents;
    std::vector<double> coefficients; // of Gaussians without a norm: c x^i y^j z^k exp(-a r^2)
};

// The Cartesian functions x^i y^j z^k of a shell, i + j + k = kL.
template <int kL> constexpr auto Powers() {
    std::array<std::array<int, 3>, (kL + 1) * (kL + 2) / 2> all{};
    std::size_t next = 0;

    for (int i = kL; i >= 0; --i)
    {
        for (int j = kL - i; j >= 0; --j)
        {
            all[next++] = {i, j, kL - i - j};
        }
    }

    return all;
}

// The product of two primitive Gaussians, written in Hermite Gaussians: in each direction d,
// x_A^i x_B^j exp(...) = sum_t e[d][i][j][t] H_t.
template <int kA, int kB> struct Pair {
    double p;
    Vector at;
    double factor;
    double e[3][kA + 1][kB + 1][kA + kB + 2];
};

template <int kA, int kB>
Pair<kA, kB> PairOf(const Shell& a, std::size_t i, const Shell& b, std::size_t j) {
    Pair<kA, kB> pair{};
    const double ea = a.exponents[i];
    const double eb = b.exponents[j];
    pair.p = ea + eb;
    pair.factor = a.coefficients[i] * b.coefficients[j];

    for (std::size_t d = 0; d < 3; ++d)
    {
        const double apart = a.at[d] - b.at[d];
        pair.at[d] = (ea * a.at[d] + eb * b.at[d]) / pair.p;
        pair.factor *= std::exp(-ea * eb / pair.p * apart * apart);
        auto& e = pair.e[d];
        e[0][0][0] = 1.0;

        // From one power to the next: H_t (x - A) = H_(t+1) / (2p) + (P - A) H_t + t H_(t-1).
        const auto raise = [&](const double* from, double* to, double shift) {
            for (int t = 0; t <= kA + kB; ++t)
            {
                to[t] = (t > 0 ? from[t - 1] / (2.0 * pair.p) : 0.0) + shift * from[t] +
                        (t + 1) * from[t + 1];
            }
        };

        for (int m = 0; m <= kA; ++m)
        {
            if (m > 0)
            {
                raise(e[m - 1][0], e[m][0], pair.at[d] - a.at[d]);
            }

            for (int n = 1; n <= kB; ++n)
            {
                raise(e[m][n - 1], e[m][n], pair.at[d] - b.at[d]);
            }
        }
    }

    return pair;
}

template <int kA, int kB> std::vector<Pair<kA, kB>> PairsOf(const Shell& a, const Shell& b) {
    std::vector<Pair<kA, kB>> pairs;

    for (std::size_t i = 0; i < a.exponents.size(); ++i)
    {
        for (std::size_t j = 0; j < b.exponents.size(); ++j)
        {
            pairs.push_back(PairOf<kA, kB>(a, i, b, j));
        }
    }

    return pairs;
}

// The Hermite integrals r[t][u][v] for t + u + v <= kL from f[n] = (-2 alpha)^n F_n(x).
template <int kL> using Hermite = double[kL + 1][kL + 1][kL + 1];

template <int kL> void HermiteIntegrals(const double* f, const Vector& r, Hermite<kL>& out) {
    Hermite<kL> above{};

    for (int n = kL; n >= 0; --n)
    {
        // Those of order n from those of order n + 1.
        for (int t = 0; t <= kL - n; ++t)
        {
            for (int u = 0; u <= kL - n - t; ++u)
            {
                for (int v = 0; v <= kL - n - t - u; ++v)
                {
                    double value = 0.0;

                    if (t > 0)
                    {
                        value = r[0] * above[t - 1][u][v] +
                                (t > 1 ? (t - 1) * above[t - 2][u][v] : 0.0);
                    } else if (u > 0)
                    {
                        value = r[1] * above[t][u - 1][v] +
                                (u > 1 ? (u - 1) * above[t][u - 2][v] : 0.0);
                    } else if (v > 0)
                    {
                        value = r[2] * above[t][u][v - 1] +
                                (v > 1 ? (v - 1) * above[t][u][v - 2] : 0.0);
                    } else
                    {
                        value = f[n];
                    }

                    out[t][u][v] = value;
                }
            }
        }

        if (n > 0)
        {
            for (int t = 0; t <= kL; ++t)
            {
                for (int u = 0; u <= kL; ++u)
                {
                    for (int v = 0; v <= kL; ++v)
                    {
                        above[t][u][v] = out[t][u][v];
                    }
                }
            }
        }
    }
}

// All integrals (ab|cd) of four shells; the function of the last shell changes fastest.
template <int kA, int kB, int kC, int kD>
std::vector<double> Repulsion(const Shell& a, const Shell& b, const Shell& c, const Shell& d) {
    constexpr int kL = kA + kB + kC + kD;
    const auto bras = PairsOf<kA, kB>(a, b);
    const auto kets = PairsOf<kC, kD>(c, d);
    const std::size_t count = bras.size() * kets.size();

    // 1. The arguments.
    std::vector<double> x;
    x.reserve(count);

    for (const auto& bra : bras)
    {
        for (const auto& ket : kets)
        {
            double square = 0.0;

            for (std::size_t i = 0; i < 3; ++i)
            {
                square += (bra.at[i] - ket.at[i]) * (bra.at[i] - ket.at[i]);
            }

            x.push_back(bra.p * ket.p / (bra.p + ket.p) * square);
        }
    }

    // 2. The Boys function. The values of one quartet stand together, as step 3 wants them.
    std::vector<double> f(count * (kL + 1));
    boys::AllN<kL>(x.data(), f.data(), count, boys::ByArgument{});

    // 3. The integrals.
    constexpr auto kPowersA = Powers<kA>();
    constexpr auto kPowersB = Powers<kB>();
    constexpr auto kPowersC = Powers<kC>();
    constexpr auto kPowersD = Powers<kD>();
    std::vector<double> out(kPowersA.size() * kPowersB.size() * kPowersC.size() * kPowersD.size());
    const double* values = f.data();

    for (const auto& bra : bras)
    {
        for (const auto& ket : kets)
        {
            const double alpha = bra.p * ket.p / (bra.p + ket.p);
            const double factor = bra.factor * ket.factor * 2.0 * std::pow(std::numbers::pi, 2.5) /
                                  (bra.p * ket.p * std::sqrt(bra.p + ket.p));
            double scaled[kL + 1];
            double power = factor;

            for (int n = 0; n <= kL; ++n)
            {
                scaled[n] = power * values[n];
                power *= -2.0 * alpha;
            }

            values += kL + 1;
            Hermite<kL> r;
            HermiteIntegrals<kL>(
                scaled, {bra.at[0] - ket.at[0], bra.at[1] - ket.at[1], bra.at[2] - ket.at[2]}, r);
            std::size_t next = 0;

            for (const auto& i : kPowersA)
            {
                for (const auto& j : kPowersB)
                {
                    for (const auto& k : kPowersC)
                    {
                        for (const auto& l : kPowersD)
                        {
                            double sum = 0.0;

                            for (int t = 0; t <= i[0] + j[0]; ++t)
                            {
                                for (int u = 0; u <= i[1] + j[1]; ++u)
                                {
                                    for (int v = 0; v <= i[2] + j[2]; ++v)
                                    {
                                        const double left = bra.e[0][i[0]][j[0]][t] *
                                                            bra.e[1][i[1]][j[1]][u] *
                                                            bra.e[2][i[2]][j[2]][v];

                                        for (int o = 0; o <= k[0] + l[0]; ++o)
                                        {
                                            for (int p = 0; p <= k[1] + l[1]; ++p)
                                            {
                                                for (int q = 0; q <= k[2] + l[2]; ++q)
                                                {
                                                    const double right = ket.e[0][k[0]][l[0]][o] *
                                                                         ket.e[1][k[1]][l[1]][p] *
                                                                         ket.e[2][k[2]][l[2]][q];
                                                    const double sign =
                                                        (o + p + q) % 2 == 0 ? 1.0 : -1.0;
                                                    sum += sign * left * right *
                                                           r[t + o][u + p][v + q];
                                                }
                                            }
                                        }
                                    }
                                }
                            }

                            out[next++] += sum;
                        }
                    }
                }
            }
        }
    }

    return out;
}

} // namespace

int main() {
    const Shell d{{0.0, 0.0, 0.0}, {4.0, 1.1}, {0.6, 0.5}};
    const Shell p{{0.0, 1.2, 0.4}, {2.5, 0.7}, {0.4, 0.7}};
    const Shell s{{1.5, 0.3, -0.8}, {3.0, 0.9, 0.3}, {0.2, 0.5, 0.4}};
    const std::vector<double> integrals = Repulsion<2, 1, 1, 0>(d, p, p, s);
    std::printf(
        "%zu integrals of the class (dp|ps); the first is %.15e\n", integrals.size(), integrals[0]);
    std::printf("the last is %.15e\n", integrals.back());
    // The values of an independent integral program for the same shells.
    const bool good = std::fabs(integrals[0] / 1.604424060544967e-02 - 1.0) < 1e-11 &&
                      std::fabs(integrals.back() / 9.882067710358402e-03 - 1.0) < 1e-11;
    return good ? 0 : 1;
}

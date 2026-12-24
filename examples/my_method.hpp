#pragma once

// A method of the program's own, which my_method.cpp uses in the place of an option: the oldest one
// there is. F_nmax comes from its power series around the middle of an interval of width 1/8, whose
// terms are tabulated values of higher orders, and the lower orders from the recursion.
//
// It includes boys/own_method.hpp and not boys/boys.hpp, so that a file of default options could
// name it, too.

#include <boys/own_method.hpp>
#include <boys/reference.hpp>
#include <cmath>
#include <vector>

struct MyMethod {
    static constexpr const char* kName = "MyMethod"; // its name in C++, for the option probe
    static constexpr double kEnd = 32.0; // the library takes over here
    static constexpr int kTerms = 9;
    static constexpr int kRow = boys::kMaxOrder + 1 + kTerms;
    static constexpr std::size_t kTableBytes = 256 * kRow * sizeof(double);

    // F_n at the middle of each interval, computed once.
    static const std::vector<double>& Table() {
        static const std::vector<double> table = [] {
            std::vector<double> values(256 * kRow);

            for (int i = 0; i < 256; ++i)
            {
                const double x = (i + 0.5) / 8.0;
                boys::reference::Pair f[boys::kMaxOrder + 1];
                boys::reference::AllOrders(x, f);

                for (int n = 0; n < kRow; ++n)
                {
                    values[i * kRow + n] = n <= boys::kMaxOrder ? f[n].high : AboveTheHighest(n, x);
                }
            }

            return values;
        }();
        return table;
    }

    static void AllOrders(int nmax, double x, double* out) noexcept {
        static const double* const table = Table().data();
        const int i = static_cast<int>(8.0 * x);
        const double* const f = table + i * kRow + nmax;
        const double t = (i + 0.5) / 8.0 - x;

        // F_n(c - t) = sum_k t^k / k! F_(n+k)(c).
        constexpr double kInverse[kTerms] = {
            1.0, 1.0, 1.0 / 2, 1.0 / 3, 1.0 / 4, 1.0 / 5, 1.0 / 6, 1.0 / 7, 1.0 / 8};
        double sum = f[kTerms - 1];

        for (int k = kTerms - 1; k > 0; --k)
        {
            sum = sum * t * kInverse[k] + f[k - 1];
        }

        out[nmax] = sum;

        if (nmax > 0)
        {
            boys::parts::Downwards(nmax, x, boys::parts::ExpMinus(x), out);
        }
    }

private:
    // The series of F_n, for the few orders the reference does not have.
    static double AboveTheHighest(int n, double x) {
        double term = 0.5 / (n + 0.5);
        double sum = term;

        for (int k = 1; k < 400; ++k)
        {
            term *= x / (n + 0.5 + k);
            sum += term;
        }

        return sum * std::exp(-x);
    }
};

// What the option probe measures besides the library's options.
using BoysProbeMethods = boys::Methods<MyMethod>;

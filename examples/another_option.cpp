// The same call with an option that the program names. Every option has the same guarantee; they
// differ in speed and in the memory their tables take.

#include <boys/boys.hpp>
#include <boys/fit_tables/fp64_narrow_powers.hpp> // the coefficients of the option below
#include <cstdio>

using Mine = boys::Option<boys::Route::kChebyshev,
                          boys::Partition::kNarrow,
                          boys::Scheme::kHorner,
                          boys::Pack::kArguments>;

int main() {
    const double x[4] = {0.25, 1.5, 9.0, 27.0};
    double f[4 * 9];
    double g[4 * 9];
    boys::AllN<8>(x, f, 4, boys::ByOrder{});
    boys::AllN<8, Mine>(x, g, 4, boys::ByOrder{});
    std::printf("F_8(9) = %.16e with the default option\n", f[8 * 4 + 2]);
    std::printf("F_8(9) = %.16e with my option\n", g[8 * 4 + 2]);
    return 0;
}

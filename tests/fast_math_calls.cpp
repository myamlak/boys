/// \file
/// The calls of tests/fast_math.cpp, compiled with -ffast-math or /fp:fast.

#include <boys/all_options.hpp>
#include <boys/boys.hpp>
#include <cstddef>

namespace {

using namespace boys;
using Narrow = Option<Route::kChebyshev, Partition::kNarrow, Scheme::kHorner, Pack::kArguments>;

template <typename Choice, typename T>
void Each(const T* x, T* out, std::size_t count, bool many) noexcept {
    if (many)
    {
        AllN<kMaxOrder, Choice>(x, out, count, ByOrder{});
        return;
    }

    for (std::size_t i = 0; i < count; ++i)
    {
        T f[kMaxOrder + 1];
        AllOrders<kMaxOrder, Choice>(x[i], f);

        for (std::size_t n = 0; n <= kMaxOrder; ++n)
        {
            out[n * count + i] = f[n];
        }
    }
}

template <typename T>
void One(int option, const T* x, T* out, std::size_t count, bool many) noexcept {
    switch (option)
    {
    case 0:
        return Each<FunctionTable>(x, out, count, many);
    case 1:
        return Each<Option<Route::kChebyshev>>(x, out, count, many);
    case 2:
        return Each<Narrow>(x, out, count, many);
    case 3:
        return Each<WithScheme<Scheme::kSplitClenshaw, Narrow>>(x, out, count, many);
    case 4:
        return Each<WithRoute<Route::kRational, Narrow>>(x, out, count, many);
    case 5:
        return Each<WithDivision<Division::kRefinedReciprocal, Narrow>>(x, out, count, many);
    case 6:
        return Each<WithPartition<Partition::kCoarsest, Narrow>>(x, out, count, many);
    default:
        return Each<WithExponential<Exponential::kLibrary, Narrow>>(x, out, count, many);
    }
}

} // namespace

void FastMath(int option, const double* x, double* out, std::size_t count, bool many) noexcept {
    One(option, x, out, count, many);
}

void FastMath(int option, const float* x, float* out, std::size_t count, bool many) noexcept {
    One(option, x, out, count, many);
}

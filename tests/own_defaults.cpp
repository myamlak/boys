/// \file
/// A program built with its own file of defaults, tests/boys_own_defaults.hpp: the call that
/// the file names takes the file's option, and the others stay as they are.

#include "support.hpp"

#include <boys/boys.hpp>
#include <concepts>

int main() {
    using namespace boys;
    using Named = DefaultOption<Target::kCpu, double, Call::kAllN>::Type;
    static_assert(Named::kPartition == Partition::kNarrow && Named::kPack == Pack::kArguments);
    static_assert(
        std::same_as<DefaultOption<Target::kCpu, float, Call::kAllN>::Type, FunctionTable>);
    static_assert(
        std::same_as<DefaultOption<Target::kCpu, double, Call::kSingle>::Type, FunctionTable>);
    static_assert(
        std::same_as<DefaultOption<Target::kCuda, float, Call::kAllN>::Type, FunctionTable>);
    using CudaFixedN = DefaultOption<Target::kCuda, float, Call::kFixedN>::Type;
    static_assert(CudaFixedN::kPartition == Partition::kNarrow &&
                  CudaFixedN::kPack == Pack::kOrders);

    support::Checks checks;
    double x[8];
    double byDefault[8 * 5];
    double byName[8 * 5];

    for (int i = 0; i < 8; ++i)
    {
        x[i] = 1.3 * i;
    }

    AllN<4>(x, byDefault, 8, ByOrder{});
    AllN<4, Named>(x, byName, 8, ByOrder{});

    for (int i = 0; i < 8 * 5; ++i)
    {
        checks.That(byDefault[i] == byName[i], "the call takes the option of the file");
    }

    // The other precision, at one argument.
    using Single32 = DefaultOption<Target::kCpu, float, Call::kSingle>::Type;
    static_assert(Single32::kRoute == Route::kRational);

    for (const double each : x)
    {
        const float f = static_cast<float>(each);
        checks.That(Single<3>(f) == Single<3, Single32>(f), "single precision");
    }

    return checks.Report();
}

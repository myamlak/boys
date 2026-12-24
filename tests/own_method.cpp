/// \file
/// Methods of a user's own in every call: one with the least a method must have, and one that
/// brings its own version of every call and must then be asked for it.

#include "own_method.hpp"

#include "support.hpp"

#include <boys/accuracy.hpp>
#include <boys/boys.hpp>
#include <boys/checked.hpp>
#include <boys/device.hpp>
#include <boys/every_option.hpp>
#include <cstdio>
#include <limits>
#include <vector>

namespace {

using namespace boys;

int g_single = 0;
int g_fixedN = 0;
int g_byOrder = 0;
int g_byArgument = 0;

// Every call, in both precisions, for every x. The library itself computes the values.
struct Most {
    static constexpr const char* kName = "Most";

    template <typename T> static void AllOrders(int nmax, T x, T* out) noexcept {
        boys::AllOrders<FunctionTable>(nmax, x, out);
    }

    template <typename T> static T Single(int n, T x) noexcept {
        ++g_single;
        return boys::Single<FunctionTable>(n, x);
    }

    template <typename T>
    static void FixedN(int n, const T* x, T* out, std::size_t count, std::size_t stride) noexcept {
        ++g_fixedN;
        boys::FixedN<FunctionTable>(n, x, out, count, stride);
    }

    template <typename T>
    static void AllN(int nmax, const T* x, T* out, std::size_t count, ByOrder layout) noexcept {
        ++g_byOrder;
        boys::AllN<FunctionTable>(nmax, x, out, count, layout);
    }

    template <typename T>
    static void AllN(int nmax, const T* x, T* out, std::size_t count, ByArgument layout) noexcept {
        ++g_byArgument;
        boys::AllN<FunctionTable>(nmax, x, out, count, layout);
    }
};

static_assert(OwnMethod<own::Least, double> && !OwnMethod<own::Least, float>);
static_assert(OwnMethod<Most, double> && OwnMethod<Most, float>);
static_assert(OwnDeviceMethod<own::Least, double> && !OwnDeviceMethod<Most, double>);
static_assert(!OwnMethod<FunctionTable, double> && !OwnMethod<Default, double>);

} // namespace

int main() {
    if (!support::CanRun())
    {
        return support::kSkipped;
    }

    support::Checks checks;
    const accuracy::Settings few{.count = 512};
    const accuracy::Report least = accuracy::Of<own::Least, double>(few);
    std::fputs(least.Text().c_str(), stdout);
    checks.That(least.parts.size() == 6 && least.Worst() > 0.0 && least.Worst() < 2e-15,
                "the least a method must have");
    checks.That(accuracy::Of<Most, double>(few).Worst() <= kFunctionTableBound, "fp64");
    checks.That(accuracy::Of<Most, float>(few).Worst() <= kFunctionTableBoundF32, "fp32");
    checks.That(g_single > 0 && g_fixedN > 0 && g_byOrder > 0 && g_byArgument > 0,
                "a method's own versions of the calls are used");
    checks.That(accuracy::Of<Default, double>(few).Worst() <= kRelativeBound, "the default");

    // A wrong function is found, and one that returns no number.
    const auto wrong = accuracy::OfFunction<double>(
        [](int nmax, double x, double* out) {
            AllOrders(nmax, x, out);
            out[nmax] *= nmax == 7 ? 1.0 + 1e-9 : 1.0;
        },
        few);
    checks.That(wrong.Worst() > 9e-10 && wrong.Worst() < 1.1e-9 && wrong.parts[0].order == 7,
                "an error is found");
    const auto none = accuracy::OfFunction<double>(
        [](int nmax, double, double* out) {
            for (int n = 0; n <= nmax; ++n)
            {
                out[n] = std::numeric_limits<double>::quiet_NaN();
            }
        },
        few);
    checks.That(none.Worst() == std::numeric_limits<double>::infinity(), "a NaN is found");

    // The rules of the calls are the same.
    const double x[3] = {0.5, 40.0, 2000.0};
    const int n[3] = {2, 0, 1};
    std::vector<double> out(9, -7.0);
    AllNAtOrders<own::Least>(n, x, out.data(), 3, ByArgument{3});
    checks.That(out[4] == -7.0 && out[8] == -7.0 && out[7] > 0.0, "AllNAtOrders");
    checks.That(checked::Single<own::Least>(33, 1.0, out.data()) == checked::Status::kBadOrder,
                "a checked call");
    checks.That(NameOf<FunctionTable>() == "function table" && NameOf<Most>() == "Most", "names");

    // In a kernel, here on the processor.
    const std::vector<double> values = own::Least::DeviceValues<double>();
    device::Tables<double, own::Least> tables;
    tables.function = kSeriesTable;
    tables.fits = values.data();
    const accuracy::Report inKernel = accuracy::OfFunction<double>(
        [&](int nmax, double at, double* to) {
            device::AllOrders(tables, nmax, at, to);
            to[nmax] = device::Single(tables, nmax, at);
        },
        few);
    checks.That(inKernel.Worst() > 0.0 && inKernel.Worst() < 2e-15, "in a kernel");
    return checks.Report();
}

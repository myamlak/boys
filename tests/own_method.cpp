/// \file
/// User-defined methods in every call: one with the least a method must have, and one that
/// brings its own version of every call and must then be asked for it.

#include "own_method.hpp"

#include "support.hpp"

#include <algorithm>
#include <boys/accuracy.hpp>
#include <boys/boys.hpp>
#include <boys/checked.hpp>
#include <boys/device.hpp>
#include <boys/every_option.hpp>
#include <cmath>
#include <cstdio>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

using namespace boys;

int g_single = 0;
int g_fixedN = 0;
int g_byOrder = 0;
int g_byArgument = 0;
int g_atOrdersByOrder = 0;
int g_atOrdersByArgument = 0;
int g_deviceSingle = 0;
bool g_noValues = true;
bool g_belowEnd = true;
std::size_t g_wholeArray = 0;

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

    template <typename T>
    static void AllNAtOrders(
        const int* n, const T* x, T* out, std::size_t count, ByOrder layout) noexcept {
        ++g_atOrdersByOrder;
        boys::AllNAtOrders<FunctionTable>(n, x, out, count, layout);
    }

    template <typename T>
    static void AllNAtOrders(
        const int* n, const T* x, T* out, std::size_t count, ByArgument layout) noexcept {
        ++g_atOrdersByArgument;
        boys::AllNAtOrders<FunctionTable>(n, x, out, count, layout);
    }
};

// A device method without a table, with a version for one order.
struct OnDevice {
    static constexpr double kEnd = 32.0;

    template <typename T>
    static void DeviceAllOrders(
        const T* values, int nmax, T x, T* out, std::size_t stride) noexcept {
        g_noValues = g_noValues && values == nullptr;

        for (int n = 0; n <= nmax; ++n)
        {
            out[static_cast<std::size_t>(n) * stride] = boys::Single<FunctionTable>(n, x);
        }
    }

    template <typename T> static T DeviceSingle(const T* values, int n, T x) noexcept {
        ++g_deviceSingle;
        g_noValues = g_noValues && values == nullptr;
        return boys::Single<FunctionTable>(n, x);
    }
};

// A method that ends at a number that no float is equal to. It returns -1 to be recognized.
template <typename End> struct Marked {
    static constexpr double kEnd = End::kValue;

    static void AllOrders(int nmax, float, float* out) noexcept {
        std::fill(out, out + nmax + 1, -1.0f);
    }

    static void DeviceAllOrders(
        const float*, int nmax, float, float* out, std::size_t stride) noexcept {
        for (int n = 0; n <= nmax; ++n)
        {
            out[static_cast<std::size_t>(n) * stride] = -1.0f;
        }
    }
};

struct Tenth {
    static constexpr double kValue = 0.1;
};

struct SevenTenths {
    static constexpr double kValue = 0.7;
};

struct Tiny {
    static constexpr double kValue = 1e-300;
};

struct Huge {
    static constexpr double kValue = 1e300;
};

// Whether the processor and a device end a method at the same float, next to its end, at zero and
// at the largest one.
template <typename End> bool EndsAlike(const float* functionTable) {
    using Method = Marked<End>;
    device::Tables<float, Method> tables;
    tables.function = functionTable;
    constexpr float kLargest = std::numeric_limits<float>::max();
    const float end = static_cast<float>(std::min(End::kValue, static_cast<double>(kLargest)));
    const float above = std::nextafter(end, std::numeric_limits<float>::infinity());
    bool alike = true;

    for (const float x : {0.0f, std::nextafter(end, 0.0f), end, above, kLargest})
    {
        const bool own = static_cast<double>(x) < End::kValue;
        alike = alike && (Single<Method>(0, x) == -1.0f) == own &&
                (device::Single(tables, 0, x) == -1.0f) == own;
    }

    return alike;
}

// A method for every x. It returns -1 to be recognized.
struct Everywhere {
    static void AllOrders(int nmax, double, double* out) noexcept {
        std::fill(out, out + nmax + 1, -1.0);
    }
};

// One version for many x and an end: it gets the x beyond the end, too.
struct WholeArrays {
    static constexpr double kEnd = 1.0;

    static void AllOrders(int nmax, double x, double* out) noexcept {
        g_belowEnd = g_belowEnd && x < kEnd;
        boys::AllOrders<FunctionTable>(nmax, x, out);
    }

    static void FixedN(
        int n, const double* x, double* out, std::size_t count, std::size_t stride) noexcept {
        g_wholeArray = count;
        boys::FixedN<FunctionTable>(n, x, out, count, stride);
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
    checks.That(least.parts.size() == 6 && least.Worst() > 0.0 &&
                    least.Worst() < kLargeArgumentBound,
                "the least a method must have");
    checks.That(accuracy::Of<Most, double>(few).Worst() <= kLargeArgumentBound, "fp64");
    checks.That(accuracy::Of<Most, float>(few).Worst() <= kFunctionTableBoundF32, "fp32");
    checks.That(g_single > 0 && g_fixedN > 0 && g_byOrder > 0 && g_byArgument > 0 &&
                    g_atOrdersByOrder > 0 && g_atOrdersByArgument > 0,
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

    // A method without an end computes every x in every call.
    const std::vector<double> all = {
        0.0, 5.0, 31.0, 33.0, 40.0, 105.0, 107.0, 1e4, 1e10, 3.0, 200.0};
    std::vector<double> minus(all.size() * 3);
    AllN<2, Everywhere>(all.data(), minus.data(), all.size(), ByOrder{});
    bool everywhere = std::count(minus.begin(), minus.end(), -1.0) == 33;
    AllN<2, Everywhere>(all.data(), minus.data(), all.size(), ByArgument{});
    everywhere = everywhere && std::count(minus.begin(), minus.end(), -1.0) == 33;
    FixedN<2, Everywhere>(all.data(), minus.data(), all.size());
    everywhere = everywhere && std::count(minus.begin(), minus.begin() + 11, -1.0) == 11;
    checks.That(everywhere, "a method without an end");

    // The rules of the calls are the same.
    const double x[3] = {0.5, 40.0, 2000.0};
    const int n[3] = {2, 0, 1};
    std::vector<double> out(9, -7.0);
    AllNAtOrders<own::Least>(n, x, out.data(), 3, ByArgument{3});
    checks.That(out[4] == -7.0 && out[8] == -7.0 && out[7] > 0.0, "AllNAtOrders");
    checks.That(checked::Single<own::Least>(33, 1.0, out.data()) == checked::Status::kBadOrder,
                "a checked call");
    checks.That(NameOf<FunctionTable>() == "function table" && NameOf<Most>() == "Most" &&
                    NameOf<MostDigits>() == "function table, most digits",
                "names");

    // In a kernel, here on the processor.
    const std::vector<double> values = own::Least::DeviceValues<double>();
    device::Tables<double, own::Least> tables;
    tables.function = kSeriesTable;
    tables.fits = values.data();
    const accuracy::Report inKernel = accuracy::OfFunction<double>(
        [&](int nmax, double at, double* to) { device::AllOrders(tables, nmax, at, to); }, few);
    checks.That(inKernel.Worst() > 0.0 && inKernel.Worst() < kLargeArgumentBound, "in a kernel");
    const accuracy::Report one = accuracy::OfFunction<double>(
        [&](int nmax, double at, double* to) {
            for (int order = 0; order <= nmax; ++order)
            {
                to[order] = device::Single(tables, order, at);
            }
        },
        few);
    checks.That(one.Worst() > 0.0 && one.Worst() < kLargeArgumentBound, "one order in a kernel");
    const accuracy::Report spread = accuracy::OfFunction<double>(
        [&](int nmax, double at, double* to) {
            double wide[3 * (kMaxOrder + 1)];
            std::fill(std::begin(wide), std::end(wide), -7.0);
            device::AllOrders(tables, nmax, at, wide, 3);

            for (int order = 0; order <= nmax; ++order)
            {
                const std::size_t place = 3 * static_cast<std::size_t>(order);
                checks.That(wide[place + 1] == -7.0 && wide[place + 2] == -7.0, "a gap");
                to[order] = wide[place];
            }
        },
        few);
    checks.That(spread.Worst() > 0.0 && spread.Worst() < kLargeArgumentBound,
                "with a stride in a kernel");

    // Without values, and with a version for one order.
    device::Tables<double, OnDevice> bare;
    bare.function = kSeriesTable;
    const accuracy::Report without = accuracy::OfFunction<double>(
        [&](int nmax, double at, double* to) {
            device::AllOrders(bare, nmax, at, to);
            const double single = device::Single(bare, nmax, at);
            const bool alike = std::fabs(single - to[nmax]) <= 2.0 * kLargeArgumentBound * single;
            to[nmax] = alike ? single : -1.0;
        },
        few);
    checks.That(without.Worst() <= kLargeArgumentBound, "a device method without values");
    checks.That(g_deviceSingle > 0 && g_noValues, "its version for one order is used");

    // A float next to an end that is no float: the processor and a device decide alike.
    std::vector<float> table;
    table.reserve(std::size(kSeriesTable));

    for (const double value : kSeriesTable)
    {
        table.push_back(static_cast<float>(value));
    }

    // The float nearest to 0.1 is above it, and the one nearest to 0.7 below it.
    checks.That(EndsAlike<Tenth>(table.data()), "an end below its nearest float");
    checks.That(EndsAlike<SevenTenths>(table.data()), "an end above its nearest float");
    checks.That(EndsAlike<Tiny>(table.data()), "an end below every float but zero");
    checks.That(EndsAlike<Huge>(table.data()), "an end above every float");

    checks.That(accuracy::Of<WholeArrays, double>(few).Worst() <= kLargeArgumentBound, "arrays");
    checks.That(g_belowEnd && g_wholeArray == 512, "what a method gets");

    // Settings that make no sense, and fewer arguments than orders.
    for (const accuracy::Settings& bad : {accuracy::Settings{.highest = -1},
                                          accuracy::Settings{.highest = 33},
                                          accuracy::Settings{.count = 0},
                                          accuracy::Settings{.ranges = {}},
                                          accuracy::Settings{.ranges = {{2.0, 1.0}}},
                                          accuracy::Settings{.ranges = {{-1.0, 1.0}}}})
    {
        bool refused = false;

        try
        { accuracy::Of<Default, double>(bad); } catch (const std::invalid_argument&)
        { refused = true; }

        checks.That(refused, "settings that make no sense");
    }

    int highest = 0;
    accuracy::OfFunction<double>(
        [&](int nmax, double at, double* to) {
            highest = std::max(highest, nmax);
            AllOrders(nmax, at, to);
        },
        {.count = 3});
    checks.That(highest == kMaxOrder, "every order takes part");
    return checks.Report();
}

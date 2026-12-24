/// \file
/// The other tests compare with boys/reference.hpp. This one compares boys/reference.hpp with
/// values from another formula and another program.

#include "reference_values.hpp"
#include "support.hpp"

#include <algorithm>
#include <boys/reference.hpp>
#include <cmath>

int main() {
    support::Checks checks;
    double largest = 0.0;

    for (const Value& value : kValues)
    {
        boys::reference::Pair f[boys::reference::kTop + 1];
        boys::reference::AllOrders(value.x, f);
        const boys::reference::Pair got = f[value.n];
        const double error =
            std::abs(((got.high - value.high) + (got.low - value.low)) / value.high);
        largest = std::max(largest, error);
        checks.That(error <= 1e-28, "28 digits");
    }

    std::printf("largest relative error %.1e\n", largest);
    return checks.Report();
}

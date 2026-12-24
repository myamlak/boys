// A method of the program's own in the calls of the library (my_method.hpp), and how accurate it
// is. To compare its speed with every option of the library, build the option probe with
//
//     cmake -DBOYS_PROBE_METHODS=<path of my_method.hpp>

#include "my_method.hpp"

#include <boys/accuracy.hpp>
#include <boys/boys.hpp>
#include <cstdio>

int main() {
    // In a call it is like an option.
    const double x[4] = {0.3, 4.5, 28.0, 300.0};
    double f[4 * 5];
    boys::AllN<4, MyMethod>(x, f, 4, boys::ByOrder{});
    std::printf("F_4(4.5) = %.16f with my method\n", f[4 * 4 + 1]);
    std::printf("F_4(4.5) = %.16f with the library's\n\n", boys::Single<4>(4.5));

    // Its errors, in all calls.
    const boys::accuracy::Report report = boys::accuracy::Of<MyMethod, double>();
    std::fputs(report.Text().c_str(), stdout);
    return report.Worst() < 1e-13 ? 0 : 1;
}

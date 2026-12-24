// All orders at many arguments, in the two layouts.

#include <boys/boys.hpp>
#include <cstdio>
#include <vector>

int main() {
    constexpr int kOrder = 3;
    const std::vector<double> x = {0.0, 0.5, 4.0, 40.0};
    std::vector<double> out(x.size() * (kOrder + 1));

    // The values of one order together, which is what a loop over the arguments wants.
    boys::AllN<kOrder>(x.data(), out.data(), x.size(), boys::ByOrder{});

    for (std::size_t i = 0; i < x.size(); ++i)
    {
        std::printf("F_2(%4.1f) = %.16f\n", x[i], out[2 * x.size() + i]);
    }

    // The values of one argument together.
    boys::AllN<kOrder>(x.data(), out.data(), x.size(), boys::ByArgument{});
    std::printf("F_2(%4.1f) = %.16f\n", x[1], out[1 * (kOrder + 1) + 2]);
    return 0;
}

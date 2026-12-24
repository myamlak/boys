// The values F_0(x) to F_4(x) at one x.

#include <boys/boys.hpp>
#include <cstdio>

int main() {
    const double x = 1.5;
    double f[5];
    boys::AllOrders<4>(x, f);

    for (int n = 0; n <= 4; ++n)
    {
        std::printf("F_%d(%.1f) = %.16f\n", n, x, f[n]);
    }

    return 0;
}

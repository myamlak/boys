// The electrostatic potential and field that Gaussian charges make at the points of a grid, as in
// charge fitting or in a program that combines quantum and classical mechanics. Far points and near
// ones are in the same array: the library sorts that out.

#include <array>
#include <boys/boys.hpp>
#include <cmath>
#include <cstdio>
#include <numbers>
#include <vector>

namespace {

// q (p / pi)^(3/2) exp(-p |r - at|^2), a charge q spread out.
struct Cloud {
    double q;
    double p;
    std::array<double, 3> at;
};

// One value for each point.
struct Result {
    std::vector<double> potential;
    std::array<std::vector<double>, 3> field;
};

Result PotentialAndField(const std::vector<Cloud>& clouds,
                         const std::array<std::vector<double>, 3>& points) {
    const std::size_t count = points[0].size();
    Result result;
    result.potential.resize(count);
    std::vector<double> x(count);
    std::vector<double> f(2 * count);

    for (std::vector<double>& each : result.field)
    {
        each.resize(count);
    }

    for (const Cloud& cloud : clouds)
    {
        for (std::size_t i = 0; i < count; ++i)
        {
            const double dx = points[0][i] - cloud.at[0];
            const double dy = points[1][i] - cloud.at[1];
            const double dz = points[2][i] - cloud.at[2];
            x[i] = cloud.p * (dx * dx + dy * dy + dz * dz);
        }

        // F_0 is in f[0] to f[count - 1], and F_1 after it, so the next loop runs over arrays.
        boys::AllN<1>(x.data(), f.data(), count, boys::ByOrder{});
        const double factor = 2.0 * cloud.q * std::sqrt(cloud.p / std::numbers::pi);

        for (std::size_t i = 0; i < count; ++i)
        {
            result.potential[i] += factor * f[i];

            for (std::size_t d = 0; d < 3; ++d)
            {
                // dF_0/dx = -F_1, and the field is minus the gradient.
                result.field[d][i] +=
                    factor * 2.0 * cloud.p * (points[d][i] - cloud.at[d]) * f[count + i];
            }
        }
    }

    return result;
}

} // namespace

int main() {
    // A dipole of two clouds, and points on a line that leaves it.
    const std::vector<Cloud> clouds = {{1.0, 0.8, {0.0, 0.0, 0.5}}, {-1.0, 1.3, {0.0, 0.0, -0.5}}};
    std::array<std::vector<double>, 3> points;

    for (int i = 0; i <= 200; ++i)
    {
        points[0].push_back(0.0);
        points[1].push_back(0.0);
        points[2].push_back(0.5 * i);
    }

    const Result result = PotentialAndField(clouds, points);

    for (const std::size_t i : {std::size_t{0}, std::size_t{4}, std::size_t{200}})
    {
        std::printf("z = %5.1f  potential %.12e  field %.12e\n",
                    points[2][i],
                    result.potential[i],
                    result.field[2][i]);
    }

    // Far away it is the potential of two point charges.
    const double far = 1.0 / 99.5 - 1.0 / 100.5;
    return std::fabs(result.potential[200] / far - 1.0) < 1e-10 ? 0 : 1;
}

// The electrostatic potential of many Gaussian charges at many points, on a CUDA device: each
// thread takes one point and adds up all charges. The processor computes some of the points again,
// with the same library, and compares.

#include <algorithm>
#include <boys/cuda.hpp>
#include <cmath>
#include <cstdio>
#include <vector>

namespace {

// q (p / pi)^(3/2) exp(-p |r - at|^2), a charge q spread out; factor is 2 q sqrt(p / pi).
struct Cloud {
    double x, y, z;
    double p;
    double factor;
};

struct Point {
    double x, y, z;
};

// The argument of the Boys function for one point and one charge.
__host__ __device__ double Argument(const Point& r, const Cloud& c) {
    const double dx = r.x - c.x;
    const double dy = r.y - c.y;
    const double dz = r.z - c.z;
    return c.p * (dx * dx + dy * dy + dz * dz);
}

template <typename Tables>
__global__ void PotentialKernel(Tables tables,
                                const Cloud* clouds,
                                int cloudCount,
                                const Point* points,
                                double* out,
                                int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < count)
    {
        double sum = 0.0;

        for (int k = 0; k < cloudCount; ++k)
        {
            sum +=
                clouds[k].factor * boys::device::Single<0>(tables, Argument(points[i], clouds[k]));
        }

        out[i] = sum;
    }
}

template <typename T> T* ToDevice(const std::vector<T>& from) {
    T* data = nullptr;
    cudaMalloc(&data, from.size() * sizeof(T));
    cudaMemcpy(data, from.data(), from.size() * sizeof(T), cudaMemcpyHostToDevice);
    return data;
}

} // namespace

int main() {
    std::vector<Cloud> clouds;
    std::vector<Point> points;

    for (int k = 0; k < 500; ++k)
    {
        const double p = 0.3 + 0.01 * (k % 100);
        const double q = k % 2 == 0 ? 1.0 : -0.9;
        clouds.push_back({8.0 * std::sin(k),
                          8.0 * std::cos(1.3 * k),
                          8.0 * std::sin(2.1 * k),
                          p,
                          2.0 * q * std::sqrt(p / 3.14159265358979323846)});
    }

    for (int i = 0; i < 100000; ++i)
    {
        points.push_back({0.2 * (i % 50) - 5.0, 0.2 * (i / 50 % 50) - 5.0, 0.2 * (i / 2500) - 4.0});
    }

    const boys::cuda::MemoryFor<double, boys::Call::kSingle> memory; // the tables on the device
    const int count = static_cast<int>(points.size());
    Cloud* const cloudsThere = ToDevice(clouds);
    Point* const pointsThere = ToDevice(points);
    std::vector<double> potential(points.size());
    double* const potentialThere = ToDevice(potential);
    PotentialKernel<<<(count + 255) / 256, 256>>>(memory.Tables(),
                                                  cloudsThere,
                                                  static_cast<int>(clouds.size()),
                                                  pointsThere,
                                                  potentialThere,
                                                  count);
    const cudaError_t error = cudaMemcpy(
        potential.data(), potentialThere, count * sizeof(double), cudaMemcpyDeviceToHost);
    cudaFree(cloudsThere);
    cudaFree(pointsThere);
    cudaFree(potentialThere);

    if (error != cudaSuccess)
    {
        std::printf("%s\n", cudaGetErrorString(error));
        return 1;
    }

    double worst = 0.0;

    for (int i = 0; i < count; i += 997)
    {
        double sum = 0.0;

        for (const Cloud& cloud : clouds)
        {
            sum += cloud.factor * boys::Single<0>(Argument(points[i], cloud));
        }

        worst = std::max(worst, std::fabs(potential[i] - sum));
    }

    std::printf("%d points, %zu charges; the device and the processor differ by at most %.1e\n",
                count,
                clouds.size(),
                worst);
    return worst < 1e-11 ? 0 : 1;
}

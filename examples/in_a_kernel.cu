// The library in the program's own kernel: F_0(x) + F_1(x) + ... + F_4(x) at many x.

#include <boys/cuda.hpp>
#include <cstdio>
#include <vector>

template <typename Tables>
__global__ void SumKernel(Tables tables, const double* x, double* out, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < count)
    {
        double f[5];
        boys::device::AllOrders<4>(tables, x[i], f);
        out[i] = f[0] + f[1] + f[2] + f[3] + f[4];
    }
}

int main() {
    constexpr int kCount = 1000;
    std::vector<double> x(kCount);

    for (int i = 0; i < kCount; ++i)
    {
        x[i] = 0.05 * i;
    }

    // The tables, once for each device.
    const boys::cuda::MemoryFor<double, boys::Call::kAllOrders> memory;
    double* onDevice = nullptr;
    cudaMalloc(&onDevice, 2 * kCount * sizeof(double));
    cudaMemcpy(onDevice, x.data(), kCount * sizeof(double), cudaMemcpyHostToDevice);
    SumKernel<<<(kCount + 255) / 256, 256>>>(memory.Tables(), onDevice, onDevice + kCount, kCount);
    std::vector<double> sum(kCount);
    const cudaError_t error =
        cudaMemcpy(sum.data(), onDevice + kCount, kCount * sizeof(double), cudaMemcpyDeviceToHost);
    cudaFree(onDevice);

    if (error != cudaSuccess)
    {
        std::printf("%s\n", cudaGetErrorString(error));
        return 1;
    }

    std::printf("the sum at x = 1 is %.16f\n", sum[20]);
    return 0;
}

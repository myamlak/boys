/// \file
/// The CUDA device's part of the probe, apart from the measured kernels (cuda_options.cu).

#include "cuda.hpp"

#include <algorithm>
#include <chrono>

namespace probe {

const char* const kTarget = "kCuda";

std::string Machine() {
    int count = 0;

    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0)
    {
        throw std::runtime_error("There is no CUDA device.");
    }

    int device = 0;
    cudaDeviceProp properties{};
    Require(cudaGetDevice(&device));
    Require(cudaGetDeviceProperties(&properties, device));
    return properties.name;
}

std::string Warning() {
    return "";
}

std::vector<Candidate> Candidates(const Work& work) {
    std::vector<Candidate> all;

    for (const Register part : {RegisterFp64Family0,
                                RegisterFp64Family1,
                                RegisterFp64Family2,
                                RegisterFp32Family0,
                                RegisterFp32Family1,
                                RegisterFp32Family2})
    {
        part(work, all);
    }

    return all;
}

namespace {

template <typename Real>
__global__ void EmptyKernel(OtherData other, const Real* x, Real* out, std::size_t count) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    if (i < count)
    {
        out[i] = x[i] + static_cast<Real>(ReadOtherData(other, i));
    }
}

template <typename Real>
double NsOfEmptyKernels(const Work& work, const Arrays<Real>& arrays, OtherData other) {
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();

    for (const Block& block : work.blocks)
    {
        EmptyKernel<Real>
            <<<boys::cuda::detail::BlocksFor(block.count), boys::cuda::detail::kBlock>>>(
                other, arrays.x.Data() + block.begin, arrays.out.Data(), block.count);
    }

    Require(cudaDeviceSynchronize());
    const std::chrono::duration<double, std::nano> took = Clock::now() - start;
    return took.count() / static_cast<double>(work.x.size());
}

// What reading the other data adds to a kernel.
template <typename Real> double NsOfTheOtherData(const Work& work) {
    static const Arrays<Real> arrays(work);
    static double with = 1e300;
    static double without = 1e300;
    with = std::min(with, NsOfEmptyKernels(work, arrays, arrays.Other()));
    without = std::min(without, NsOfEmptyKernels(work, arrays, OtherData{nullptr, 0}));
    return std::max(0.0, with - without);
}

} // namespace

double NsOfTheRest(const Work& work, boys::Call call, bool fp64) {
    // Only the kernels of the probe read other data. The start of a kernel and its reading of x and
    // writing of the results count for every call: a program has them, too.
    if (work.otherData == 0 || (call != boys::Call::kSingle && call != boys::Call::kAllOrders))
    {
        return 0.0;
    }

    return fp64 ? NsOfTheOtherData<double>(work) : NsOfTheOtherData<float>(work);
}

} // namespace probe

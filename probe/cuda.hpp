#pragma once

/// \file
/// The probe's parts for a CUDA device.

#include "probe.hpp"

#include <boys/cuda.hpp>
#include <memory>

/// One function for each precision and family of options (cuda_options.cu).
void RegisterFp64Family0(const probe::Work& work, std::vector<probe::Candidate>& candidates);
void RegisterFp64Family1(const probe::Work& work, std::vector<probe::Candidate>& candidates);
void RegisterFp64Family2(const probe::Work& work, std::vector<probe::Candidate>& candidates);
void RegisterFp32Family0(const probe::Work& work, std::vector<probe::Candidate>& candidates);
void RegisterFp32Family1(const probe::Work& work, std::vector<probe::Candidate>& candidates);
void RegisterFp32Family2(const probe::Work& work, std::vector<probe::Candidate>& candidates);

namespace probe {

/// Throws for a CUDA error.
inline void Require(cudaError_t error) {
    boys::cuda::detail::Require(error, "the probe");
}

/// An array in device memory.
template <typename T> class DeviceArray {
public:
    explicit DeviceArray(std::size_t count) {
        Require(cudaMalloc(&data_, count * sizeof(T)));
    }

    explicit DeviceArray(const std::vector<T>& from) : DeviceArray(from.size()) {
        Require(cudaMemcpy(data_, from.data(), from.size() * sizeof(T), cudaMemcpyHostToDevice));
    }

    DeviceArray(const DeviceArray&) = delete;
    DeviceArray& operator=(const DeviceArray&) = delete;

    ~DeviceArray() {
        cudaFree(data_);
    }

    T* Data() const {
        return data_;
    }

private:
    T* data_ = nullptr;
};

/// The other data that a kernel reads.
struct OtherData {
    const double* values;
    std::size_t count; ///< a power of two, or 0
};

/// Reads a few values in places all over the data, as a kernel does before it calls the library.
__device__ inline double ReadOtherData(OtherData data, std::size_t thread) {
    double sum = 0.0;

    if (data.count > 0)
    {
        std::size_t at = thread * 0x9E3779B97F4A7C15u;

        for (int k = 0; k < 4; ++k)
        {
            at = at * 0x5851F42D4C957F2Du + 0x14057B7EF767814Fu;
            sum += data.values[(at >> 24) & (data.count - 1)];
        }
    }

    return sum;
}

/// The arrays on the device that the options share.
template <typename Real> struct Arrays {
    explicit Arrays(const Work& work);
    OtherData Other() const;

    DeviceArray<Real> x;
    DeviceArray<int> mixedOrders;
    DeviceArray<Real> out;
    std::size_t otherBytes;
};

/// The largest number of arguments in one block.
inline std::size_t Largest(const Work& work) {
    std::size_t largest = 0;

    for (const Block& block : work.blocks)
    {
        largest = block.count > largest ? block.count : largest;
    }

    return largest;
}

/// So many ones that a power of two of them fills the memory the user asked for. All kernels read
/// the same ones.
inline OtherData Ones(std::size_t bytes) {
    if (bytes == 0)
    {
        return {nullptr, 0};
    }

    static std::size_t count = 1;
    static const DeviceArray<double> ones = [&] {
        while (count * sizeof(double) < bytes)
        {
            count *= 2;
        }

        return DeviceArray<double>(std::vector<double>(count, 1.0));
    }();
    return {ones.Data(), count};
}

template <typename Real>
Arrays<Real>::Arrays(const Work& work) :
    x(work.Arguments<Real>()), mixedOrders(work.mixedOrders), out(Largest(work) * kOrders),
    otherBytes(work.otherData) {}

template <typename Real> OtherData Arrays<Real>::Other() const {
    return Ones(otherBytes);
}

} // namespace probe

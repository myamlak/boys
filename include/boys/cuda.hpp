#pragma once

/// \file
/// The library on a CUDA device, for programs compiled with nvcc: the tables in device memory, and
/// calls that start a kernel for an array of arguments.
/// \code
/// boys::cuda::Memory<double> memory;  // once for each device
/// boys::cuda::AllN<8>(memory, x, out, count, boys::ByOrder{});  // x, out: device pointers
/// \endcode
/// Your own kernel calls the functions of boys/device.hpp with `memory.Tables()`.
///
/// The array calls return as soon as the kernel is started, like any CUDA launch, and take a stream
/// as their last parameter.
///
/// An order, a stride or a device that does not fit throws \c std::invalid_argument, also in a
/// release build and for no arguments at all: beside starting a kernel the check takes no time. The
/// orders in an array on the device cannot be checked, and neither can a stride that is too small
/// for them. An error of CUDA while copying the tables or starting a kernel throws
/// \c std::runtime_error. An error while the kernel runs, such as a wrong pointer, is reported by
/// CUDA itself, to the next call that waits for the device.

#include "boys/boys.hpp"
#include "boys/device.hpp"

#include <concepts>
#include <cstddef>
#include <cuda_runtime.h>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

/// The tables on a CUDA device, and functions for whole device arrays.
namespace boys::cuda {

/// \cond
namespace detail {

inline void Require(cudaError_t error, const char* what) {
    if (error != cudaSuccess)
    {
        throw std::runtime_error(std::string("boys: ") + what + ": " + cudaGetErrorString(error));
    }
}

inline void Fits(bool good, const char* what) {
    if (!good)
    {
        throw std::invalid_argument(std::string("boys: ") + what);
    }
}

// Device memory that is freed with the object.
class Buffer {
public:
    Buffer() = default;

    Buffer(const void* from, std::size_t bytes) : bytes_(bytes) {
        Require(cudaMalloc(&data_, bytes), "no device memory for the tables");
        const cudaError_t copied = cudaMemcpy(data_, from, bytes, cudaMemcpyHostToDevice);

        if (copied != cudaSuccess)
        {
            cudaFree(data_);
            Require(copied, "the tables could not be copied");
        }
    }

    Buffer(Buffer&& other) noexcept :
        data_(std::exchange(other.data_, nullptr)), bytes_(std::exchange(other.bytes_, 0)) {}

    Buffer& operator=(Buffer&& other) noexcept {
        std::swap(data_, other.data_);
        std::swap(bytes_, other.bytes_);
        return *this;
    }

    ~Buffer() {
        if (data_ != nullptr)
        {
            cudaFree(data_);
        }
    }

    template <typename T> const T* As() const noexcept {
        return static_cast<const T*>(data_);
    }

    std::size_t Bytes() const noexcept {
        return bytes_;
    }

private:
    void* data_ = nullptr;
    std::size_t bytes_ = 0;
};

// The function table in device memory, in the precision of the calls.
template <typename Real> Buffer FunctionTableOnDevice() {
    if constexpr (std::same_as<Real, double>)
    {
        return Buffer(kSeriesTable, sizeof(kSeriesTable));
    } else
    {
        const auto values = std::make_unique<float[]>(std::size(kSeriesTable));

        for (std::size_t i = 0; i < std::size(kSeriesTable); ++i)
        {
            values[i] = static_cast<float>(kSeriesTable[i]);
        }

        return Buffer(values.get(), std::size(kSeriesTable) * sizeof(float));
    }
}

inline int CurrentDevice() {
    int device = 0;
    Require(cudaGetDevice(&device), "no current device");
    return device;
}

} // namespace detail

/// \endcond

/// The tables of one option in the memory of the device that is current when the object is made. It
/// must live as long as a kernel uses it. It can be moved but not copied. A program with several
/// devices makes one for each and uses it while that device is current.
///
/// The type names the option of every call that gets the object. Without one it is the default for
/// all orders at many arguments; \c MemoryFor names the default of another kind of call.
///
/// \tparam Real   \c double or \c float
/// \tparam Option an option, with its header of boys/fit_tables/ or boys/device_tables/
///                included, or your own method
template <typename Real,
          typename Option = typename DefaultOption<Target::kCuda, Real, Call::kAllN>::Type>
class Memory {
public:
    /// Copies the tables. Throws \c std::runtime_error if the device has no room for them.
    Memory() : device_(detail::CurrentDevice()), function_(detail::FunctionTableOnDevice<Real>()) {
        static_assert(
            OptionLike<Option> || OwnDeviceMethod<Option, Real>,
            "name a boys::Option, or a type with a function DeviceAllOrders(const T*, int, "
            "T, T*, std::size_t) for this precision (boys/own_method.hpp)");

        if constexpr (OwnDeviceMethod<Option, Real>)
        {
            if constexpr (requires { Option::template DeviceValues<Real>(); })
            {
                const auto values = Option::template DeviceValues<Real>();
                fits_ = detail::Buffer(values.data(), values.size() * sizeof(Real));
            }
        } else if constexpr (device::detail::IsFitted<Option>())
        {
            static_assert(
                fit_tables::Included<Real, Option>,
                "include the coefficients of this option: its header in boys/fit_tables/, or "
                "boys/all_options.hpp");
            using Table = fit_tables::For<Real, Option>;
            fits_ = detail::Buffer(Table::kValues, sizeof(Table::kValues));
            firstScaled_ = detail::Buffer(Table::kFirstScaled, sizeof(Table::kFirstScaled));
        } else if constexpr (device_tables::Needed<Real, Option>())
        {
            static_assert(
                device_tables::Included<Option>,
                "include the tables of this option: its header in boys/device_tables/, or "
                "boys/all_options.hpp");
            const auto values = device_tables::Values<Option>();
            fits_ = detail::Buffer(values.data(), values.size() * sizeof(double));
        }
    }

    /// What a kernel takes as a parameter, by value.
    device::Tables<Real, Option> Tables() const noexcept {
        return {function_.template As<Real>(),
                fits_.template As<Real>(),
                firstScaled_.template As<int>()};
    }

    /// The number of the device the tables are on.
    int Device() const noexcept {
        return device_;
    }

    /// The device memory the tables take, in bytes.
    std::size_t Bytes() const noexcept {
        return function_.Bytes() + fits_.Bytes() + firstScaled_.Bytes();
    }

private:
    int device_;
    detail::Buffer function_;
    detail::Buffer fits_;
    detail::Buffer firstScaled_;
};

/// The tables of the default option for one kind of call.
template <typename Real, Call kCall>
using MemoryFor = Memory<Real, typename DefaultOption<Target::kCuda, Real, kCall>::Type>;

/// \cond
namespace detail {

inline constexpr int kBlock = 256;

inline dim3 BlocksFor(std::size_t count) {
    return dim3(static_cast<unsigned>((count + kBlock - 1) / kBlock));
}

inline __device__ std::size_t Index() {
    return static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
}

// kOrder is -1 for an order known only at run time.
template <int kOrder, typename Real, typename Option>
__global__ void AllNKernel(device::Tables<Real, Option> tables,
                           int nmax,
                           const Real* x,
                           Real* out,
                           std::size_t count,
                           std::size_t perArgument,
                           std::size_t perOrder) {
    const std::size_t i = Index();

    if (i < count)
    {
        if constexpr (kOrder >= 0)
        {
            device::AllOrders<kOrder>(tables, x[i], out + i * perArgument, perOrder);
        } else
        {
            device::AllOrders(tables, nmax, x[i], out + i * perArgument, perOrder);
        }
    }
}

template <int kOrder, typename Real, typename Option>
__global__ void FixedNKernel(device::Tables<Real, Option> tables,
                             int n,
                             const Real* x,
                             Real* out,
                             std::size_t count,
                             std::size_t stride) {
    const std::size_t i = Index();

    if (i < count)
    {
        if constexpr (kOrder >= 0)
        {
            out[i * stride] = device::Single<kOrder>(tables, x[i]);
        } else
        {
            out[i * stride] = device::Single(tables, n, x[i]);
        }
    }
}

template <typename Real, typename Option>
__global__ void AllNAtOrdersKernel(device::Tables<Real, Option> tables,
                                   const int* n,
                                   const Real* x,
                                   Real* out,
                                   std::size_t count,
                                   std::size_t perArgument,
                                   std::size_t perOrder) {
    const std::size_t i = Index();

    if (i < count)
    {
        device::AllOrders(tables, n[i], x[i], out + i * perArgument, perOrder);
    }
}

inline void CheckOrder(int n) {
    Fits(n >= 0 && n <= kMaxOrder, "the order is from 0 to kMaxOrder");
}

inline void CheckDevice(int device) {
    Fits(device == CurrentDevice(), "the tables are on another device than the current one");
}

template <int kOrder, typename Real, typename Option>
void StartAllN(const Memory<Real, Option>& memory,
               int nmax,
               const Real* x,
               Real* out,
               std::size_t count,
               std::size_t perArgument,
               std::size_t perOrder,
               cudaStream_t stream) {
    CheckOrder(nmax);
    CheckDevice(memory.Device());

    if (count > 0)
    {
        AllNKernel<kOrder, Real, Option><<<BlocksFor(count), kBlock, 0, stream>>>(
            memory.Tables(), nmax, x, out, count, perArgument, perOrder);
        Require(cudaGetLastError(), "the kernel did not start");
    }
}

template <int kOrder, typename Real, typename Option>
void StartFixedN(const Memory<Real, Option>& memory,
                 int n,
                 const Real* x,
                 Real* out,
                 std::size_t count,
                 std::size_t stride,
                 cudaStream_t stream) {
    CheckOrder(n);
    CheckDevice(memory.Device());
    Fits(stride > 0, "the stride of FixedN is at least 1");

    if (count > 0)
    {
        FixedNKernel<kOrder, Real, Option>
            <<<BlocksFor(count), kBlock, 0, stream>>>(memory.Tables(), n, x, out, count, stride);
        Require(cudaGetLastError(), "the kernel did not start");
    }
}

template <typename Real, typename Option>
void StartAllNAtOrders(const Memory<Real, Option>& memory,
                       const int* n,
                       const Real* x,
                       Real* out,
                       std::size_t count,
                       std::size_t perArgument,
                       std::size_t perOrder,
                       cudaStream_t stream) {
    CheckDevice(memory.Device());
    Fits(perArgument > 0, "AllNAtOrders needs a stride of at least the largest order plus one");

    if (count > 0)
    {
        AllNAtOrdersKernel<Real, Option><<<BlocksFor(count), kBlock, 0, stream>>>(
            memory.Tables(), n, x, out, count, perArgument, perOrder);
        Require(cudaGetLastError(), "the kernel did not start");
    }
}

inline std::size_t Stride(ByArgument layout, int nmax) {
    CheckOrder(nmax);
    const std::size_t row = static_cast<std::size_t>(nmax) + 1;
    Fits(layout.stride == 0 || layout.stride >= row,
         "the stride is at least the highest order plus one");
    return layout.stride == 0 ? row : layout.stride;
}

} // namespace detail

/// \endcond

/// All orders 0 to \p kOrder at many arguments, `out[n * count + i] = F_n(x[i])`.
///
/// \param memory the tables
/// \param x      \p count arguments in device memory
/// \param out    room for `(kOrder + 1) * count` values in device memory
/// \param count  the number of arguments
/// \param stream the stream the kernel goes to
template <int kOrder, typename Real, typename Option>
void AllN(const Memory<Real, Option>& memory,
          const Real* x,
          Real* out,
          std::size_t count,
          ByOrder,
          cudaStream_t stream = nullptr) {
    static_assert(kOrder >= 0 && kOrder <= kMaxOrder, "the order is from 0 to kMaxOrder");
    detail::StartAllN<kOrder>(memory, kOrder, x, out, count, 1, count, stream);
}

/// The same with the values of one argument together, `out[i * stride + n] = F_n(x[i])`.
template <int kOrder, typename Real, typename Option>
void AllN(const Memory<Real, Option>& memory,
          const Real* x,
          Real* out,
          std::size_t count,
          ByArgument layout,
          cudaStream_t stream = nullptr) {
    static_assert(kOrder >= 0 && kOrder <= kMaxOrder, "the order is from 0 to kMaxOrder");
    detail::StartAllN<kOrder>(
        memory, kOrder, x, out, count, detail::Stride(layout, kOrder), 1, stream);
}

/// All orders at many arguments, with a highest order known only at run time.
template <typename Real, typename Option>
void AllN(const Memory<Real, Option>& memory,
          int nmax,
          const Real* x,
          Real* out,
          std::size_t count,
          ByOrder,
          cudaStream_t stream = nullptr) {
    detail::StartAllN<-1>(memory, nmax, x, out, count, 1, count, stream);
}

/// The same with the values of one argument together.
template <typename Real, typename Option>
void AllN(const Memory<Real, Option>& memory,
          int nmax,
          const Real* x,
          Real* out,
          std::size_t count,
          ByArgument layout,
          cudaStream_t stream = nullptr) {
    detail::StartAllN<-1>(memory, nmax, x, out, count, detail::Stride(layout, nmax), 1, stream);
}

/// One order at many arguments, `out[i * stride] = F_kOrder(x[i])`.
template <int kOrder, typename Real, typename Option>
void FixedN(const Memory<Real, Option>& memory,
            const Real* x,
            Real* out,
            std::size_t count,
            std::size_t stride = 1,
            cudaStream_t stream = nullptr) {
    static_assert(kOrder >= 0 && kOrder <= kMaxOrder, "the order is from 0 to kMaxOrder");
    detail::StartFixedN<kOrder>(memory, kOrder, x, out, count, stride, stream);
}

/// The same at an order known only at run time.
template <typename Real, typename Option>
void FixedN(const Memory<Real, Option>& memory,
            int n,
            const Real* x,
            Real* out,
            std::size_t count,
            std::size_t stride = 1,
            cudaStream_t stream = nullptr) {
    detail::StartFixedN<-1>(memory, n, x, out, count, stride, stream);
}

/// All orders at many arguments, each up to its own highest order, `out[k * count + i] = F_k(x[i])`
/// for k from 0 to `n[i]`. Places above `n[i]` are not touched. \p n is in device memory, too.
template <typename Real, typename Option>
void AllNAtOrders(const Memory<Real, Option>& memory,
                  const int* n,
                  const Real* x,
                  Real* out,
                  std::size_t count,
                  ByOrder,
                  cudaStream_t stream = nullptr) {
    detail::StartAllNAtOrders(memory, n, x, out, count, 1, count, stream);
}

/// The same with the values of one argument together, `out[i * stride + k] = F_k(x[i])`. The layout
/// must name a stride of at least the largest `n[i] + 1`.
template <typename Real, typename Option>
void AllNAtOrders(const Memory<Real, Option>& memory,
                  const int* n,
                  const Real* x,
                  Real* out,
                  std::size_t count,
                  ByArgument layout,
                  cudaStream_t stream = nullptr) {
    detail::StartAllNAtOrders(memory, n, x, out, count, layout.stride, 1, stream);
}

} // namespace boys::cuda

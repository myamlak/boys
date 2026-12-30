# CUDA

The library runs in CUDA kernels, with the same options and the same guarantee as on the CPU. Single precision
uses only single-precision arithmetic, so it does not depend on how fast the card's double precision is.

## Use in a kernel

```cpp
#include <boys/cuda.hpp>

template <typename Tables>
__global__ void MyKernel(Tables tables, const double* x, double* out) {
    double f[5];
    boys::device::AllOrders<4>(tables, x[threadIdx.x], f);   // f[n] = F_n(x)
    // ... your integral
}

const boys::cuda::MemoryFor<double, boys::Call::kAllOrders> memory;  // on the host, once for each device
MyKernel<<<blocks, 256>>>(memory.Tables(), x, out);
```

`MemoryFor` copies the tables of the default option for one kind of call to the device, and its destructor frees them. `Tables()` is a small object that a
kernel takes by value. Its type carries the precision and the option, so a kernel cannot read the wrong table.

- `boys::device::AllOrders<n>(tables, x, out)` and `boys::device::Single<n>(tables, x)`, if you know the
  order when you compile. The loops over the orders are then written out. This is recommended wherever
  possible; the effect is larger than on a CPU.
- `boys::device::AllOrders(tables, n, x, out)` and `boys::device::Single(tables, n, x)` otherwise.
- `AllOrders` takes a stride as its last parameter, for results that lie apart.

Complete programs: [in_a_kernel.cu](../examples/in_a_kernel.cu),
[potential_on_a_device.cu](../examples/potential_on_a_device.cu).

## Device arrays

```cpp
#include <boys/cuda.hpp>

boys::cuda::AllN<8>(memory, x, out, count, boys::ByOrder{});        // x and out are device pointers
```

`FixedN`, `AllN` and `AllNAtOrders` start a kernel of the library and return at once, like every launch. The last
parameter is the stream.

An order, a stride or a device that does not fit throws `std::invalid_argument`. Only the orders in the array of
`AllNAtOrders` are on the device and cannot be checked, so its stride has to be right. If CUDA cannot start the kernel, you
get `std::runtime_error`. Errors while the kernel runs, for example from a host pointer, show up as in all CUDA
programs: in the next call that waits for the device.

## Building

With CMake link `boys::boys` and compile your `.cu` files as C++20. By hand:

```
nvcc -std=c++20 -O3 --expt-relaxed-constexpr -I boys/include my_program.cu
```

With Visual Studio as the host compiler add `-Xcompiler=/Zc:preprocessor`. Do not use `-use_fast_math`, `-ftz=true`,
`-prec-div=false` or `-prec-sqrt=false`. The guarantee does not hold with them.

## Selecting an option

The fastest option depends more strongly on the hardware than on a CPU and should be measured on the device used for
production. `boys_probe_cuda` does this in half a minute and writes the defaults: [Measuring on a GPU](measuring.md#on-a-gpu).

In double precision the default has [two settings for a GPU](choosing-an-option.md#settings-of-the-function-table-on-a-gpu),
`Grid::kFine` and `LargeArguments::kTable`. They can save time at low orders and for calls that mix small and large x, and
they need larger tables.

An option can also be named explicitly: `boys::cuda::Memory<float, Mine>`. `boys::cuda::MemoryFor<double, boys::Call::kSingle>`
takes your build's default for one kind of call. **Name the kind of call that your kernel makes.** The fastest option for
arrays can be several times slower than another one inside a kernel, and `boys::cuda::Memory<double>` without a second
parameter is the default for arrays (`Call::kAllN`).

## Several devices

Make one `Memory` for each device, while that device is the current one, and use it only there. `Device()` says
where it is, and `Bytes()` how much device memory its tables take.

## Testing a device

The tests

```
cmake -S boys -B build -DCMAKE_BUILD_TYPE=Release -DBOYS_BUILD_CUDA=ON
cmake --build build --target cuda_0 cuda_1 cuda_2
ctest --test-dir build -R cuda_ --output-on-failure
```

With the Visual Studio generator, add `--config Release` to `cmake --build` and `-C Release` to `ctest`.

They compare every option and every call with values of 28 digits on the device.

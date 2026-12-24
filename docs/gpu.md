# On a GPU

The library runs in CUDA kernels, with the same options and the same guarantee as on the CPU. Single precision
uses only single-precision arithmetic, so it does not depend on how fast the card's double precision is.

## In a kernel of your own

```cpp
#include <boys/cuda.hpp>

template <typename Tables>
__global__ void MyKernel(Tables tables, const double* x, double* out) {
    double f[5];
    boys::device::AllOrders<4>(tables, x[threadIdx.x], f);   // f[n] = F_n(x)
    // ... your integral
}

const boys::cuda::Memory<double> memory;      // on the host, once for each device
MyKernel<<<blocks, 256>>>(memory.Tables(), x, out);
```

`Memory` copies the tables to the device and frees them when it goes away. `Tables()` is a small object that a
kernel takes by value. Its type carries the precision and the option, so a kernel cannot read the wrong table.

- `boys::device::AllOrders<n>(tables, x, out)` and `boys::device::Single<n>(tables, x)`, if you know the
  order when you compile. The loops over the orders are then written out. Do this where you can: it matters
  more than on a CPU.
- `boys::device::AllOrders(tables, n, x, out)` and `boys::device::Single(tables, n, x)` otherwise.
- `AllOrders` takes a stride as its last parameter, for results that lie apart.

Complete programs: [in_a_kernel.cu](../examples/in_a_kernel.cu),
[potential_on_a_device.cu](../examples/potential_on_a_device.cu).

## For an array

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

## Build it

With CMake link `boys::boys` and compile your `.cu` files as C++20. By hand:

```
nvcc -std=c++20 -O3 -I boys/include my_program.cu
```

With Visual Studio as the host compiler add `-Xcompiler=/Zc:preprocessor`. Do not use `-use_fast_math`, `-ftz=true`,
`-prec-div=false` or `-prec-sqrt=false`. The guarantee does not hold with them.

## Which option?

It depends on the card more than on a CPU. Measure on the card you compute on:

```
cmake -S boys -B build -DCMAKE_BUILD_TYPE=Release -DBOYS_BUILD_CUDA=ON -DBOYS_PROBE_ORDER=4
cmake --build build --target boys_probe_cuda
build/probe/boys_probe_cuda --write boys_own_defaults.hpp
```

`--other-data` makes the kernels for `single` and `all-orders` read data of their own as well, as yours do.
[Choosing an option](choosing-an-option.md) has the rest.

To name an option yourself: `boys::cuda::Memory<float, Mine>`. `boys::cuda::MemoryFor<double, boys::Call::kSingle>`
takes your build's default for one kind of call.

## Several devices

Make one `Memory` for each device, while that device is the current one, and use it only there. `Device()` says
where it is, and `Bytes()` how much device memory its tables take.

## Is it correct on my card?

```
cmake --build build --target cuda_0 cuda_1 cuda_2
ctest --test-dir build -R cuda_ --output-on-failure
```

compares every option and every call with values of 28 digits on your device.

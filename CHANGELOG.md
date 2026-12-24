# Changes

## 6.0.0

A new library under the old name. Programs that used version 5 have to be changed.

- One guarantee for everything: a relative error of at most 1e-14 in double and 3e-7 in single
  precision, for every option, order and argument, on the CPU and on CUDA devices. Version 5 stated its
  bounds relative to F_0(x), so high orders could be far less accurate.
- A function table is the new default. The fitted options are computed anew: high orders are fitted as
  exp(x) F_n(x), and orders that come from a recursion start from a fit at the highest one.
- Headers only. An order known when compiling is a template argument, and a call is compiled into the
  caller's loop.
- One set of names for all options: `Single`, `AllOrders`, `FixedN`, `AllN`, `AllNAtOrders`, in
  `boys/boys.hpp` for the CPU and in `boys/device.hpp` for CUDA kernels.
- Code for AVX-512 and for ARM (NEON) besides AVX2.
- One option probe for the CPU (`boys_probe`) and one for CUDA devices (`boys_probe_cuda`). They measure
  a program's own calls and write its defaults. `boys/every_option.hpp` does the same for a loop of your
  own (`examples/measure_my_loop.cpp`).
- `boys::compiled` chooses the instructions at run time and carries the C interface.
- Removed: half precision (fp16 and bf16).

# Performance guide

The following factors determine the speed of an application that uses the library, in the order of their usual effect.

1. **Compiler options.** On x86-64 the compiler uses only the baseline without `-march=native` (GCC, Clang) or
   `/arch:AVX2` (Visual C++): two doubles per register and no fused multiply-add. On 64-bit ARM the vector registers are
   always used. The library consists of small functions and
   requires an optimizing build (`-O3`, `/O2`).

2. **Calls with many arguments.** `AllN` and `FixedN` fill whole vector registers. The gain over calls for one argument is
   largest for a single order.

3. **Order known at compile time.** `boys::AllOrders<4>(x, f)` is faster than `boys::AllOrders(4, x, f)`.

4. **Unneeded orders.** One call with the highest order of a mixed batch computes more than necessary. `AllNAtOrders`, or one
   batch for each order, avoids this.

5. **Layout of the results.** `ByOrder` suits a subsequent loop over the arguments, `ByArgument` one over the orders.

6. **Size of the arrays.** Blocks of 64 arguments stay in the first-level cache, including the results of every call.
   Large output arrays, for example all 33 orders of 500 arguments, leave it.

7. **Option.** The fastest one depends on the processor and the calls: see [Measuring](measuring.md).

8. **Headers instead of the compiled library.** Functions of [`boys::compiled`](compiled.md) and of the C interface are not
   inlined. They should be called with many arguments at a time.

## On a GPU

- **Order known at compile time.** The effect is larger than on a processor. Sort the work by its highest order and use one
  kernel for each.
- **Small and large x.** The threads compute in groups of 32, and a group with x on both sides of 106 computes both ways.
  Place the small x before the large ones, or use [`LargeArguments::kTable`](choosing-an-option.md#settings-of-the-function-table-on-a-gpu).
- **Other data.** The tables share the second-level cache with the data of the kernel. If the cache is full, a smaller table
  is better than fewer operations.
- **Option.** Measure it on the device: [Measuring on a GPU](measuring.md#on-a-gpu).

## Notes

**Overhead.** A release build performs no checks. No function allocates memory or initializes tables, and the option is
selected at compile time.

**AVX-512.** It is not faster on every processor. The macro `BOYS_NO_AVX512`, defined for the whole program, restricts the
library to AVX2.

**Sorting the arguments.** On a processor this is not necessary. `FixedN`, and `AllN` with `ByOrder`, group arguments by kind: below
32 for a fitted option, below 106 for the table, and large arguments. In calls for one argument, a random sequence of
small and large arguments causes some mispredicted branches.

**Cost of the accuracy.** The default does no more work than the guarantee requires. `boys::MostDigits` computes the
remaining digits at a higher cost in double precision, and on the CPU in single precision ([Accuracy](accuracy.md)).

**Compile time.** The tables are large. Include only the header of the option in use; `boys/all_options.hpp` is meant for
programs that compare all options.

# My program is slower than I expected

Go through this list from the top. The first points matter most.

1. **Did you compile for your processor?** Without `-march=native` (GCC, Clang) or `/arch:AVX2` (Visual Studio)
   the compiler may use only what every 64-bit processor has: two doubles at a time and no fused multiply-add.
   Did you compile with optimization at all? The library is made of small functions that only an optimizing
   compiler puts together.

2. **Do you call for one x at a time?** Collect the x first and use `AllN` or `FixedN`. For one order at many x
   the gain is the largest.

3. **Do you know the order when you compile?** Write `boys::AllOrders<4>(x, f)` and not
   `boys::AllOrders(n, x, f)`.

4. **Do you compute orders you don't need?** One call with the highest order of a whole batch is simple, but
   `AllNAtOrders` or one batch for each order can be less work.

5. **Do your x lie in the right layout?** A loop over the arguments wants `ByOrder`.

6. **Are the arrays too large?** Calls for about 50 to 500 arguments stay in the fastest cache. A million at once
   goes through main memory.

7. **Is another option faster?** [Measure](measuring.md).

8. **Do you use [`boys::compiled`](compiled.md) or the C interface?** They cannot be compiled into your loop. Use the calls for
   many arguments there.

## Questions about time

**Is there anything to pay besides the arithmetic?** No. A release build checks nothing. No call allocates memory or
sets up a table, and with the headers there is not even a function call. The compiler chooses the option.

**Is AVX-512 always better?** Not on every processor. Define `BOYS_NO_AVX512` for the whole program to use AVX2
inside the library, and compare.

**Does the order of x matter?** A little. For x ≥ 106 there is a separate formula. If large and small x follow each
other at random in calls for one x, the processor guesses wrong now and then. `FixedN`, and `AllN` with `ByOrder`, put
the small and the large ones together themselves, so there is no need to sort.

**Does the accuracy cost time?** The guarantee costs little: the function table does the work that it needs and no
more. The last digits cost more, and only `boys::MostDigits` computes them ([Accuracy](accuracy.md)).

**Why does compiling take so long?** The tables are large. Include only the header of the option you use.
`boys/all_options.hpp` is for programs that compare them all.

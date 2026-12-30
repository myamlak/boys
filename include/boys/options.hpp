#pragma once

/// \file
/// The options: how the library computes a value. Every option gives every order with a relative
/// error of at most \c kRelativeBound (double) or \c kRelativeBoundF32 (float). They differ in
/// speed and in the size of their tables, and which one is fastest depends on the processor and on
/// the program. The option probe measures them all (docs/measuring.md).

#include <concepts>
#include <cstddef>
#include <cstdint>

namespace boys {

/// The highest order the library computes.
inline constexpr int kMaxOrder = 32;

/// The guarantee of every option in double precision: |computed - F_n(x)| <= kRelativeBound F_n(x),
/// for every order and every x >= 0 at which F_n(x) is a normal number.
inline constexpr double kRelativeBound = 1e-14;

/// The same in single precision.
inline constexpr double kRelativeBoundF32 = 3e-7;

/// The bounds of \c Route::kFunctionTable, which are smaller, and which tools/function_table.py
/// proves: for x < 106 in double precision, and with \c Digits::kMost for every x.
inline constexpr double kFunctionTableBound = 3.6e-16;

/// For x >= 106 in double precision with \c Digits::kGuaranteed. Every option computes these x in
/// the same way.
inline constexpr double kLargeArgumentBound = 7.5e-15;

/// The bound of \c Grid::kFine for x < 60, a setting for double precision on a CUDA device.
/// tools/device_tables.py proves it.
inline constexpr double kFineTableBound = 1.1e-15;

/// The bound of \c LargeArguments::kTable, a setting for double precision on a CUDA device.
/// tools/device_tables.py proves it.
inline constexpr double kLargeTableBound = 1.6e-15;

/// The highest order for which \c Grid::kFine has a table.
inline constexpr int kFineTableOrder = 8;

/// The highest order for which \c LargeArguments::kTable with \c Grid::kEven has a table.
inline constexpr int kLargeTableOrder = 24;

/// In single precision. On the CPU, where the arithmetic is that of double precision, the bound is
/// 6.9e-8.
inline constexpr double kFunctionTableBoundF32 = 1.4e-7;

/// Where a value comes from.
enum class Route : std::uint8_t {
    /// A table of F_0 to F_39 at 1696 points and a short sum around the nearest one. No exponential
    /// and no recursion. Of the other settings only \c Digits applies to it and, on a CUDA device,
    /// \c Grid and \c LargeArguments.
    kFunctionTable,
    /// Polynomials fitted to F_n on intervals of x.
    kChebyshev,
    /// Quotients of two polynomials.
    kRational,
};

/// How a polynomial of \c Route::kChebyshev is computed.
enum class Scheme : std::uint8_t {
    /// Powers of the argument, by Horner's rule.
    kHorner,
    /// Chebyshev polynomials, by Clenshaw's rule for the even and the odd ones apart.
    kSplitClenshaw,
};

/// What the vector registers hold.
enum class Pack : std::uint8_t {
    /// Several orders of one argument. Every order is then computed from its own fit.
    kOrders,
    /// One order of several arguments. With the partitions \c kCoarsest and \c kNarrow the highest
    /// order is computed from its fit and the others from it, downwards.
    kArguments,
};

/// How wide the intervals of the fits are. Wide ones need smaller tables and longer polynomials.
enum class Partition : std::uint8_t {
    kCoarsest, ///< width 2
    kNarrow, ///< width 1/2
    kUniform, ///< width 1/16; no exponential and no recursion
};

/// How the step from one order to the next divides by n + 1/2. Only \c Pack::kArguments with
/// \c Partition::kCoarsest or \c Partition::kNarrow takes such steps.
enum class Division : std::uint8_t {
    kExact, ///< a division
    kReciprocal, ///< a multiplication by the rounded reciprocal
    kRefinedReciprocal, ///< the same with a correction
};

/// How exp(-x) is computed for \c Partition::kCoarsest and \c Partition::kNarrow.
enum class Exponential : std::uint8_t {
    kLibrary, ///< the compiler's own function
    kFast, ///< a polynomial of this library, which the compiler can put into vector registers
};

/// How much work goes into the digits beyond the guarantee, where the function table or the formula
/// for x >= 106 computes.
enum class Digits : std::uint8_t {
    /// What the guarantee needs, with room to spare. The errors are at most \c kFunctionTableBound
    /// for x < 106, \c kLargeArgumentBound from there on and \c kFunctionTableBoundF32 in single
    /// precision.
    kGuaranteed,
    /// Almost every digit the type has. In double precision this costs time for x >= 106, where
    /// \c kFunctionTableBound then holds too; in single precision, on the CPU, for every x.
    kMost,
};

/// How far apart the points of the function table are, in double precision on a CUDA device.
enum class Grid : std::uint8_t {
    /// Evenly spaced by 1/16, for every order, with six corrections in the sum.
    kEven,
    /// Closer together, by 1/256 at small x and up to 1/32 at large x, with four corrections: fewer
    /// operations and a larger table. For calls whose highest order is at most \c kFineTableOrder;
    /// the others use \c kEven and the formula for x >= 106.
    kFine,
};

/// How the function table computes large x in double precision on a CUDA device: x >= 106, or
/// x >= 60 with \c Grid::kFine.
enum class LargeArguments : std::uint8_t {
    /// The formula without the exponential: few operations, in a branch of its own. A group of
    /// threads that has x on both sides computes both branches.
    kFormula,
    /// The same sum as for small x, with more rows of the table: no branch. With \c Grid::kEven for
    /// calls whose highest order is at most \c kLargeTableOrder; the others use the formula.
    /// \c Digits does not apply.
    kTable,
};

/// One choice for each setting. \c WithPack and the others below change one setting of an option.
///
/// Some settings mean nothing for some options. They are then ignored, and two options that differ
/// only there compute the same values in the same way:
///
/// - \c Partition applies to \c kChebyshev and \c kRational, for x < 32. From there on every option
///   uses the function table.
/// - \c Scheme applies to \c kChebyshev. \c kRational always uses Horner's rule.
/// - \c Pack applies to \c kChebyshev and \c kRational.
/// - \c Division applies to \c Pack::kArguments with \c Partition::kCoarsest or
///   \c Partition::kNarrow.
/// - \c Exponential applies to the CPU, with \c Partition::kCoarsest or \c Partition::kNarrow. A
///   CUDA device has one exponential for each precision.
/// - \c Digits applies wherever the function table computes, so to every option for x >= 32. In
///   double precision it makes a difference for x >= 106 only. On a CUDA device single precision
///   has one way.
/// - \c Grid and \c LargeArguments apply to \c kFunctionTable in double precision on a CUDA device.
///
/// \code
/// using Mine = boys::WithPack<boys::Pack::kArguments,
///                             boys::Option<boys::Route::kChebyshev, boys::Partition::kNarrow>>;
/// \endcode
template <Route kRouteChoice,
          Partition kPartitionChoice = Partition::kUniform,
          Scheme kSchemeChoice = Scheme::kHorner,
          Pack kPackChoice = Pack::kOrders,
          Division kDivisionChoice = Division::kReciprocal,
          Exponential kExponentialChoice = Exponential::kFast,
          Digits kDigitsChoice = Digits::kGuaranteed,
          Grid kGridChoice = Grid::kEven,
          LargeArguments kLargeArgumentsChoice = LargeArguments::kFormula>
struct Option {
    static constexpr Route kRoute = kRouteChoice; ///< where a value comes from
    static constexpr Partition kPartition = kPartitionChoice; ///< the width of the intervals
    static constexpr Scheme kScheme = kSchemeChoice; ///< how a polynomial is computed
    static constexpr Pack kPack = kPackChoice; ///< what the vector registers hold
    static constexpr Division kDivision = kDivisionChoice; ///< how the recursion divides
    static constexpr Exponential kExponential = kExponentialChoice; ///< how exp(-x) is computed
    static constexpr Digits kDigits = kDigitsChoice; ///< how many digits beyond the guarantee
    static constexpr Grid kGrid = kGridChoice; ///< the points of the function table on a device
    static constexpr LargeArguments kLargeArguments = kLargeArgumentsChoice; ///< large x there
};

/// Anything with the first seven members of \c Option. Without the last two it has their defaults.
template <typename T>
concept OptionLike = requires {
    { T::kRoute } -> std::convertible_to<Route>;
    { T::kPartition } -> std::convertible_to<Partition>;
    { T::kScheme } -> std::convertible_to<Scheme>;
    { T::kPack } -> std::convertible_to<Pack>;
    { T::kDivision } -> std::convertible_to<Division>;
    { T::kExponential } -> std::convertible_to<Exponential>;
    { T::kDigits } -> std::convertible_to<Digits>;
};

/// The grid of an option.
template <OptionLike T> consteval Grid GridOf() noexcept {
    if constexpr (requires { T::kGrid; })
    {
        return T::kGrid;
    } else
    {
        return Grid::kEven;
    }
}

/// How an option computes large x on a device.
template <OptionLike T> consteval LargeArguments LargeArgumentsOf() noexcept {
    if constexpr (requires { T::kLargeArguments; })
    {
        return T::kLargeArguments;
    } else
    {
        return LargeArguments::kFormula;
    }
}

/// The function table, which needs no other setting.
using FunctionTable = Option<Route::kFunctionTable>;

/// The function table with almost every digit the type has, for every x.
using MostDigits = Option<Route::kFunctionTable,
                          Partition::kUniform,
                          Scheme::kHorner,
                          Pack::kOrders,
                          Division::kReciprocal,
                          Exponential::kFast,
                          Digits::kMost>;

/// \p Base with another route.
template <Route kNew, OptionLike Base = FunctionTable>
using WithRoute = Option<kNew,
                         Base::kPartition,
                         Base::kScheme,
                         Base::kPack,
                         Base::kDivision,
                         Base::kExponential,
                         Base::kDigits,
                         GridOf<Base>(),
                         LargeArgumentsOf<Base>()>;

/// \p Base with another partition.
template <Partition kNew, OptionLike Base>
using WithPartition = Option<Base::kRoute,
                             kNew,
                             Base::kScheme,
                             Base::kPack,
                             Base::kDivision,
                             Base::kExponential,
                             Base::kDigits,
                             GridOf<Base>(),
                             LargeArgumentsOf<Base>()>;

/// \p Base with another scheme.
template <Scheme kNew, OptionLike Base>
using WithScheme = Option<Base::kRoute,
                          Base::kPartition,
                          kNew,
                          Base::kPack,
                          Base::kDivision,
                          Base::kExponential,
                          Base::kDigits,
                          GridOf<Base>(),
                          LargeArgumentsOf<Base>()>;

/// \p Base with another content of the vector registers.
template <Pack kNew, OptionLike Base>
using WithPack = Option<Base::kRoute,
                        Base::kPartition,
                        Base::kScheme,
                        kNew,
                        Base::kDivision,
                        Base::kExponential,
                        Base::kDigits,
                        GridOf<Base>(),
                        LargeArgumentsOf<Base>()>;

/// \p Base with another division.
template <Division kNew, OptionLike Base>
using WithDivision = Option<Base::kRoute,
                            Base::kPartition,
                            Base::kScheme,
                            Base::kPack,
                            kNew,
                            Base::kExponential,
                            Base::kDigits,
                            GridOf<Base>(),
                            LargeArgumentsOf<Base>()>;

/// \p Base with another exponential.
template <Exponential kNew, OptionLike Base>
using WithExponential = Option<Base::kRoute,
                               Base::kPartition,
                               Base::kScheme,
                               Base::kPack,
                               Base::kDivision,
                               kNew,
                               Base::kDigits,
                               GridOf<Base>(),
                               LargeArgumentsOf<Base>()>;

/// \p Base with another choice of digits.
template <Digits kNew, OptionLike Base>
using WithDigits = Option<Base::kRoute,
                          Base::kPartition,
                          Base::kScheme,
                          Base::kPack,
                          Base::kDivision,
                          Base::kExponential,
                          kNew,
                          GridOf<Base>(),
                          LargeArgumentsOf<Base>()>;

/// \p Base with another grid.
template <Grid kNew, OptionLike Base = FunctionTable>
using WithGrid = Option<Base::kRoute,
                        Base::kPartition,
                        Base::kScheme,
                        Base::kPack,
                        Base::kDivision,
                        Base::kExponential,
                        Base::kDigits,
                        kNew,
                        LargeArgumentsOf<Base>()>;

/// \p Base with another way for large x.
template <LargeArguments kNew, OptionLike Base = FunctionTable>
using WithLargeArguments = Option<Base::kRoute,
                                  Base::kPartition,
                                  Base::kScheme,
                                  Base::kPack,
                                  Base::kDivision,
                                  Base::kExponential,
                                  Base::kDigits,
                                  GridOf<Base>(),
                                  kNew>;

/// The kinds of call. Each has its own default option (boys/defaults.hpp).
enum class Call : std::uint8_t {
    kSingle, ///< one order at one argument
    kAllOrders, ///< all orders at one argument
    kFixedN, ///< one order at many arguments
    kAllN, ///< all orders at many arguments
    kAllNAtOrders, ///< the same with an order for each argument
};

/// The layout in which the values of one argument stand together:
/// `out[i * stride + n] = F_n(x[i])`.
struct ByArgument {
    /// The distance between the values of one argument and those of the next, at least the highest
    /// order plus one. For \c AllN 0 means no gap: the highest order plus one. \c AllNAtOrders
    /// needs a stride, because its highest order stands in an array.
    std::size_t stride = 0;
};

/// The layout in which the values of one order stand together: `out[n * count + i] = F_n(x[i])`.
struct ByOrder {};

/// A type of value the library computes.
template <typename T>
concept Value = std::same_as<T, double> || std::same_as<T, float>;

/// Where a call runs.
enum class Target : std::uint8_t { kCpu, kCuda };

/// The default option for one kind of call, where boys/defaults.hpp names none: the function table.
template <Target kTarget, typename Real, Call kCall> struct DefaultOption {
    /// The option.
    using Type = FunctionTable;
};

} // namespace boys

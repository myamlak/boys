#pragma once

/// \file
/// The options: how the library computes a value. Every option gives every order with a relative
/// error of at most \c kRelativeBound (double) or \c kRelativeBoundF32 (float). They differ in
/// speed and in the size of their tables, and which one is fastest depends on the processor and on
/// the program. The option probe measures them all (docs/choosing-an-option.md).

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

/// The bound of \c Route::kFunctionTable in double precision, which is smaller, and which
/// tools/function_table.py proves.
inline constexpr double kFunctionTableBound = 3.7e-16;

/// The same in single precision on a CUDA device. On the CPU a float result is the double one,
/// rounded.
inline constexpr double kFunctionTableBoundF32 = 1.4e-7;

/// Where a value comes from.
enum class Route : std::uint8_t {
    /// A table of F_0 to F_39 at 1696 points and a short sum around the nearest one. No exponential
    /// and no recursion. The other settings do not apply to it.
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
          Exponential kExponentialChoice = Exponential::kFast>
struct Option {
    static constexpr Route kRoute = kRouteChoice; ///< where a value comes from
    static constexpr Partition kPartition = kPartitionChoice; ///< the width of the intervals
    static constexpr Scheme kScheme = kSchemeChoice; ///< how a polynomial is computed
    static constexpr Pack kPack = kPackChoice; ///< what the vector registers hold
    static constexpr Division kDivision = kDivisionChoice; ///< how the recursion divides
    static constexpr Exponential kExponential = kExponentialChoice; ///< how exp(-x) is computed
};

/// Anything with the six members of \c Option.
template <typename T>
concept OptionLike = requires {
    { T::kRoute } -> std::convertible_to<Route>;
    { T::kPartition } -> std::convertible_to<Partition>;
    { T::kScheme } -> std::convertible_to<Scheme>;
    { T::kPack } -> std::convertible_to<Pack>;
    { T::kDivision } -> std::convertible_to<Division>;
    { T::kExponential } -> std::convertible_to<Exponential>;
};

/// The function table, which needs no other setting.
using FunctionTable = Option<Route::kFunctionTable>;

/// \p Base with another route.
template <Route kNew, OptionLike Base = FunctionTable>
using WithRoute =
    Option<kNew, Base::kPartition, Base::kScheme, Base::kPack, Base::kDivision, Base::kExponential>;

/// \p Base with another partition.
template <Partition kNew, OptionLike Base>
using WithPartition =
    Option<Base::kRoute, kNew, Base::kScheme, Base::kPack, Base::kDivision, Base::kExponential>;

/// \p Base with another scheme.
template <Scheme kNew, OptionLike Base>
using WithScheme =
    Option<Base::kRoute, Base::kPartition, kNew, Base::kPack, Base::kDivision, Base::kExponential>;

/// \p Base with another content of the vector registers.
template <Pack kNew, OptionLike Base>
using WithPack = Option<Base::kRoute,
                        Base::kPartition,
                        Base::kScheme,
                        kNew,
                        Base::kDivision,
                        Base::kExponential>;

/// \p Base with another division.
template <Division kNew, OptionLike Base>
using WithDivision =
    Option<Base::kRoute, Base::kPartition, Base::kScheme, Base::kPack, kNew, Base::kExponential>;

/// \p Base with another exponential.
template <Exponential kNew, OptionLike Base>
using WithExponential =
    Option<Base::kRoute, Base::kPartition, Base::kScheme, Base::kPack, Base::kDivision, kNew>;

/// The kinds of call. Each has a default option of its own (boys/defaults.hpp).
enum class Call : std::uint8_t {
    kSingle, ///< one order at one argument
    kAllOrders, ///< all orders at one argument
    kFixedN, ///< one order at many arguments
    kAllN, ///< all orders at many arguments
    kAllNAtOrders, ///< the same with an order for each argument
};

/// The layout in which the values of one argument stand together: `out[i * stride + n] =
/// F_n(x[i])`.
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
    using Type = FunctionTable; ///< the option
};

} // namespace boys

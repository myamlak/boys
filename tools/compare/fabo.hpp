#pragma once

/// \file
/// FABO (https://github.com/LXYan2333/fabo) as a method for boys/own_method.hpp: its evaluator for
/// Highway vectors, for one argument at a time its scalar one, and its CUDA evaluator. It has a
/// table for each highest order from 0 to 24. The generated file compared.hpp includes those that
/// are compared. This adapter is this repository's own code. FABO is fetched separately under
/// MPL-2.0 or LGPL-3.0-only and no code from it is in this file.

#include <algorithm>
#include <boys/own_method.hpp>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fast_boys/selected.h>
#include <utility>
#include <vector>

#if defined(__CUDACC__)
#include <fast_boys/cuda.cuh>
#include <fast_boys/table.h>
#else
#include <fast_boys/scalar.h>
#include <fast_boys/selected_simd.h>
#include <hwy/highway.h>
#endif

namespace compare {

/// FABO for the orders 0 to kTop with its table for the orders 0 to kTable. The comparison calls it
/// with exactly this highest order and with the values side by side, and it takes nothing else.
template <int kTop, int kTable = kTop> struct Fabo {
    static constexpr const char* kName = "FABO";
    static constexpr int kHighestOrder = kTop;
    using Model = fast_boys::selected::Model<kTable>;

    static const fast_boys::BoysTable<Model>& Table() {
        static constexpr fast_boys::BoysTable<Model> table{};
        return table;
    }

#if defined(__CUDACC__)
    static __device__ void DeviceAllOrders(
        const double* values, int, double x, double* out, std::size_t stride) {
        const auto view = fast_boys::TableView<Model>::from_pointer(
            reinterpret_cast<const std::uint64_t*>(values));
        fast_boys::cuda::make_evaluator(view).template evaluate<0, kTop>(x, out, stride);
    }

    template <typename T> static std::vector<T> DeviceValues() {
        std::vector<T> values(Model::table_bytes / sizeof(T));
        std::memcpy(values.data(), Table().data(), Model::table_bytes);
        return values;
    }
#else
    static BOYS_FORCE_INLINE void AllOrders(int nmax, double x, double* out) noexcept {
        assert(nmax == kTop);
        static_cast<void>(nmax);
        const auto f = fast_boys::scalar::evaluate<0, kTop>(Table().view(), x);
        std::copy(f.begin(), f.end(), out);
    }

    static BOYS_FORCE_INLINE double Single(int n, double x) noexcept {
        assert(n == kTop);
        static_cast<void>(n);
        return fast_boys::scalar::evaluate<kTop, kTop>(Table().view(), x)[0];
    }

    static BOYS_FORCE_INLINE void AllN(
        int nmax, const double* x, double* out, std::size_t count, boys::ByOrder) noexcept {
        assert(nmax == kTop);
        static_cast<void>(nmax);
        Vectors<0>(x, out, count, std::make_index_sequence<kTop + 1>{});
    }

    static BOYS_FORCE_INLINE void FixedN(
        int n, const double* x, double* out, std::size_t count, std::size_t stride) noexcept {
        assert(n == kTop && stride == 1);
        static_cast<void>(n);
        static_cast<void>(stride);
        Vectors<kTop>(x, out, count, std::make_index_sequence<1>{});
    }

private:
    // The orders from kFirst on for all x. The last, incomplete vector goes through a full one.
    template <int kFirst, std::size_t... kAt>
    static HWY_ATTR void Vectors(const double* x,
                                 double* out,
                                 std::size_t count,
                                 std::index_sequence<kAt...>) {
        namespace hn = hwy::HWY_NAMESPACE;
        namespace fb = fast_boys::simd::HWY_NAMESPACE;
        const fb::D d;
        const std::size_t width = hn::Lanes(d);
        static_assert(hn::MaxLanes(fb::D()) >= 4,
                      "compile with -march=native or -mavx2 -mfma -maes -mpclmul");
        const auto evaluator = fb::make_evaluator(Table().view());
        std::size_t i = 0;

        for (; i + width <= count; i += width)
        {
            fb::V v[sizeof...(kAt)];
            evaluator.template evaluate<kFirst, kTop>(d, hn::LoadU(d, x + i), v[kAt]...);
            (hn::StoreU(v[kAt], d, out + kAt * count + i), ...);
        }

        if (i < count)
        {
            fb::V v[sizeof...(kAt)];
            evaluator.template evaluate<kFirst, kTop>(d, hn::LoadN(d, x + i, count - i), v[kAt]...);
            (hn::StoreN(v[kAt], d, out + kAt * count + i, count - i), ...);
        }
    }
#endif
};

/// The same with the table for all of FABO's orders, for programs that need more than one.
template <int kTop> using FaboOneTable = Fabo<kTop, 24>;

} // namespace compare

// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2026 Yukimasa Sugizaki

#ifndef SVENTT_MODMUL_AVX2_LAZY_FIXED_POINT_64_HPP_INCLUDED
#define SVENTT_MODMUL_AVX2_LAZY_FIXED_POINT_64_HPP_INCLUDED

#include <bit>
#include <cstdint>

#include <immintrin.h>

#include "sventt/common/avx2.hpp"
#include "sventt/lazy.hpp"
#include "sventt/modmul/avx2/lazy-common.hpp"
#include "sventt/options.hpp"

namespace sventt {

struct LazyFixedPoint64AVX2 : option::LazyModmulMixin {
  template <auto Options = OptionSet{}> class Layer {
    static_assert(
        validate_options_v<Options, LazyFixedPoint64AVX2::option_keys>,
        "invalid option passed to LazyFixedPoint64AVX2");

  public:
    using modulus_type = option_type_t<Options, option_key::ModulusType>;
    static constexpr std::uint64_t bound{
        option_value_or<Options, option_key::LazyBound,
                        lazy::get_default_bound<modulus_type>()>};
    static_assert(bound >= 1 && static_cast<unsigned __int128>(2) * bound *
                                        modulus_type::get_modulus() <=
                                    UINT64_MAX,
                  "Lazy bound must leave room for sums and differences "
                  "below 2^64");
    static constexpr bool is_lazy = true;

  private:
    static constexpr std::uint64_t N{modulus_type::get_modulus()};
    static constexpr typename modulus_type::shoup_inverse_type N_inv{
        modulus_type::get_shoup_inverse()};

    static_assert(lazy::supports_modulus<modulus_type>(),
                  "Lazy modmul requires an odd modulus with bit width <= 63");

  public:
    static constexpr std::uint64_t get_bound(void) { return bound; }

    static constexpr std::uint64_t to_montgomery(const std::uint64_t b) {
      return b;
    }

    static constexpr std::uint64_t from_montgomery(const std::uint64_t b) {
      return b;
    }

    static __m256i to_montgomery(const __m256i b) noexcept { return b; }

    static __m256i from_montgomery(const __m256i b) noexcept { return b; }

    static constexpr std::uint64_t precompute(const std::uint64_t b) {
      const unsigned __int128 N_inv128{
          (static_cast<unsigned __int128>(N_inv.modulus_inverse_hi) << 64) |
          N_inv.modulus_inverse_lo};
      const std::uint64_t bp{static_cast<std::uint64_t>(
          static_cast<unsigned __int128>(b) * N_inv128 >> 64)};
      const std::uint64_t hi{static_cast<std::uint64_t>(
          (static_cast<unsigned __int128>(bp) + 1) * N >> 64)};
      return (hi < b) ? (bp + 1) : bp;
    }

    [[gnu::always_inline]] static inline __m256i
    precompute(const __m256i b) noexcept {
      const __m256i Nvec{avx2::set1(N)};
      const __m256i one{avx2::set1(1)};
      __m256i bp{_mm256_add_epi64(
          avx2::mulhi_epu64(b, avx2::set1(N_inv.modulus_inverse_lo)),
          avx2::mullo_epu64(b, avx2::set1(N_inv.modulus_inverse_hi)))};
      const __m256i bp1{_mm256_add_epi64(bp, one)};
      const __m256i hi{avx2::mulhi_epu64(bp1, Nvec)};
      const __m256i mask{avx2::cmplt_epu64(hi, b)};
      bp = _mm256_add_epi64(bp, _mm256_and_si256(mask, one));
      return bp;
    }

    [[gnu::always_inline]] static inline __m256i
    multiply_lazy(const __m256i a, const __m256i b, const __m256i bp) noexcept {
      const __m256i q{avx2::mulhi_epu64(a, bp)};
      const __m256i ab{avx2::mullo_epu64(a, b)};
      return _mm256_sub_epi64(ab, avx2::mullo_epu64(q, avx2::set1(N)));
    }

    template <PrecomputeMode = PrecomputeMode::exact>
    static __m256i multiply(const __m256i a, const __m256i b) noexcept {
      return multiply(a, b, precompute(b));
    }

    static __m256i multiply(const __m256i a, const __m256i b,
                            const __m256i bp) noexcept {
      return multiply_lazy(a, b, bp);
    }

    [[gnu::always_inline]] static inline __m256i
    multiply_normalize(const __m256i a, const __m256i b,
                       const __m256i bp) noexcept {
      return avx2::lazy::reduce_modulus<modulus_type>(multiply_lazy(a, b, bp));
    }

    [[gnu::always_inline]] static inline __m256i
    multiply_normalize(const __m256i a, const __m256i b) noexcept {
      return multiply_normalize(a, b, precompute(b));
    }

    [[gnu::always_inline]] static inline void
    butterfly_forward(__m256i &x0, __m256i &x1) noexcept {
      avx2::lazy::butterfly_forward<Layer>(x0, x1);
    }

    [[gnu::always_inline]] static inline void
    butterfly_forward(__m256i &x0, __m256i &x1, const __m256i w,
                      const __m256i wp) noexcept {
      avx2::lazy::butterfly_forward<Layer>(x0, x1, w, wp);
    }

    [[gnu::always_inline]] static inline void
    butterfly_forward(__m256i &x0, __m256i &x1, const __m256i w0,
                      const __m256i w0p, const __m256i w1,
                      const __m256i w1p) noexcept {
      avx2::lazy::butterfly_forward<Layer>(x0, x1, w0, w0p, w1, w1p);
    }

    [[gnu::always_inline]] static inline void
    butterfly_inverse(__m256i &x0, __m256i &x1) noexcept {
      avx2::lazy::butterfly_inverse<Layer>(x0, x1);
    }

    [[gnu::always_inline]] static inline void
    butterfly_inverse(__m256i &x0, __m256i &x1, const __m256i w,
                      const __m256i wp) noexcept {
      avx2::lazy::butterfly_inverse<Layer>(x0, x1, w, wp);
    }
  };
};

} // namespace sventt

#endif /* SVENTT_MODMUL_AVX2_LAZY_FIXED_POINT_64_HPP_INCLUDED */

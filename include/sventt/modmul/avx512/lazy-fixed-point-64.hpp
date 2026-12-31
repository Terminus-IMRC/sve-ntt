// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2026 Yukimasa Sugizaki

#ifndef SVENTT_MODMUL_AVX512_LAZY_FIXED_POINT_64_HPP_INCLUDED
#define SVENTT_MODMUL_AVX512_LAZY_FIXED_POINT_64_HPP_INCLUDED

#include <cstdint>

#include <immintrin.h>

#include "sventt/common/avx512.hpp"
#include "sventt/lazy.hpp"
#include "sventt/modmul/avx512/lazy-common.hpp"
#include "sventt/options.hpp"

namespace sventt {

struct LazyFixedPoint64AVX512 : option::LazyModmulMixin {
  template <auto Options = OptionSet{}> class Layer {
    static_assert(
        validate_options_v<Options, LazyFixedPoint64AVX512::option_keys>,
        "invalid option passed to LazyFixedPoint64AVX512");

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

    static __m512i to_montgomery(const __m512i b) noexcept { return b; }

    static __m512i from_montgomery(const __m512i b) noexcept { return b; }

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

    [[gnu::always_inline]] static inline __m512i
    precompute(const __m512i b) noexcept {
      const __m512i Nvec{avx512::set1(N)};
      const __m512i one{avx512::set1(1)};
      __m512i bp{_mm512_add_epi64(
          avx512::mulhi_epu64(b, avx512::set1(N_inv.modulus_inverse_lo)),
          avx512::mullo_epu64(b, avx512::set1(N_inv.modulus_inverse_hi)))};
      const __m512i bp1{_mm512_add_epi64(bp, one)};
      const __m512i hi{avx512::mulhi_epu64(bp1, Nvec)};
      const __mmask8 mask{_mm512_cmp_epu64_mask(hi, b, _MM_CMPINT_LT)};
      return _mm512_mask_add_epi64(bp, mask, bp, one);
    }

    [[gnu::always_inline]] static inline __m512i
    multiply_lazy(const __m512i a, const __m512i b, const __m512i bp) noexcept {
      const __m512i q{avx512::mulhi_epu64(a, bp)};
      const __m512i ab{avx512::mullo_epu64(a, b)};
      return _mm512_sub_epi64(ab, avx512::mullo_epu64(q, avx512::set1(N)));
    }

    template <PrecomputeMode = PrecomputeMode::exact>
    static __m512i multiply(const __m512i a, const __m512i b) noexcept {
      return multiply(a, b, precompute(b));
    }

    static __m512i multiply(const __m512i a, const __m512i b,
                            const __m512i bp) noexcept {
      return multiply_lazy(a, b, bp);
    }

    [[gnu::always_inline]] static inline __m512i
    multiply_normalize(const __m512i a, const __m512i b,
                       const __m512i bp) noexcept {
      return avx512::lazy::reduce_modulus<modulus_type>(
          multiply_lazy(a, b, bp));
    }

    [[gnu::always_inline]] static inline __m512i
    multiply_normalize(const __m512i a, const __m512i b) noexcept {
      return multiply_normalize(a, b, precompute(b));
    }

    [[gnu::always_inline]] static inline void
    butterfly_forward(__m512i &x0, __m512i &x1) noexcept {
      avx512::lazy::butterfly_forward<Layer>(x0, x1);
    }

    [[gnu::always_inline]] static inline void
    butterfly_forward(__m512i &x0, __m512i &x1, const __m512i w,
                      const __m512i wp) noexcept {
      avx512::lazy::butterfly_forward<Layer>(x0, x1, w, wp);
    }

    [[gnu::always_inline]] static inline void
    butterfly_forward(__m512i &x0, __m512i &x1, const __m512i w0,
                      const __m512i w0p, const __m512i w1,
                      const __m512i w1p) noexcept {
      avx512::lazy::butterfly_forward<Layer>(x0, x1, w0, w0p, w1, w1p);
    }

    [[gnu::always_inline]] static inline void
    butterfly_inverse(__m512i &x0, __m512i &x1) noexcept {
      avx512::lazy::butterfly_inverse<Layer>(x0, x1);
    }

    [[gnu::always_inline]] static inline void
    butterfly_inverse(__m512i &x0, __m512i &x1, const __m512i w,
                      const __m512i wp) noexcept {
      avx512::lazy::butterfly_inverse<Layer>(x0, x1, w, wp);
    }
  };
};

} // namespace sventt

#endif /* SVENTT_MODMUL_AVX512_LAZY_FIXED_POINT_64_HPP_INCLUDED */

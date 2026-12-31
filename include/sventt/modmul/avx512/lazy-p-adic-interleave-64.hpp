// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2026 Yukimasa Sugizaki

#ifndef SVENTT_MODMUL_AVX512_LAZY_P_ADIC_INTERLEAVE_64_HPP_INCLUDED
#define SVENTT_MODMUL_AVX512_LAZY_P_ADIC_INTERLEAVE_64_HPP_INCLUDED

#include <bit>
#include <cstdint>

#include <immintrin.h>

#include "sventt/common/avx512.hpp"
#include "sventt/lazy.hpp"
#include "sventt/modmul/avx512/lazy-common.hpp"
#include "sventt/options.hpp"

namespace sventt {

struct LazyPAdicInterleave64AVX512 : option::LazyModmulMixin {
  template <auto Options = OptionSet{}> class Layer {
    static_assert(
        validate_options_v<Options, LazyPAdicInterleave64AVX512::option_keys>,
        "invalid option passed to LazyPAdicInterleave64AVX512");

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
    static constexpr std::uint64_t step{bound * N};
    static constexpr std::uint64_t R_mod_N{static_cast<std::uint64_t>(
        (static_cast<unsigned __int128>(UINT64_C(1)) << 64) % N)};
    static constexpr std::uint64_t R2_mod_N{
        modulus_type::multiply(R_mod_N, R_mod_N)};
    static constexpr bool use_input_limited_path{
        std::bit_width(N) <= 62 ? step <= 2 * N : step <= N};

    static_assert(lazy::supports_modulus<modulus_type>(),
                  "Lazy modmul requires an odd modulus with bit width <= 63");
    static_assert((N & UINT64_C(0xffff'ffff)) == 1);

    [[gnu::always_inline]] static inline __m512i
    multiply_lazy_no_final(const __m512i a, const __m512i b) noexcept {
      const __m512i Nvec{avx512::set1(N)};
      const __m512i N1vec{avx512::set1(N >> 32)};
      const __m512i a1{_mm512_srli_epi64(a, 32)};
      const __m512i b1{_mm512_srli_epi64(b, 32)};
      const __m512i a0b0{avx512::mul_epu32(a, b)};
      const __m512i a1b0{avx512::mul_epu32(a1, b)};
      const __m512i a0b1{avx512::mul_epu32(a, b1)};
      const __m512i a1b1{avx512::mul_epu32(a1, b1)};

      __m512i c{_mm512_sub_epi64(
          _mm512_add_epi64(_mm512_add_epi64(_mm512_srli_epi64(a0b0, 32), Nvec),
                           a0b1),
          avx512::mul_epu32(a0b0, N1vec))};
      if constexpr (std::bit_width(N) >= 63) {
        c = _mm512_min_epu64(c, _mm512_sub_epi64(c, Nvec));
      }
      c = _mm512_add_epi64(c, a1b0);
      return _mm512_add_epi64(
          _mm512_add_epi64(_mm512_srli_epi64(c, 32), Nvec),
          _mm512_sub_epi64(a1b1, avx512::mul_epu32(c, N1vec)));
    }

  public:
    static constexpr std::uint64_t get_bound(void) { return bound; }

    static constexpr std::uint64_t to_montgomery(const std::uint64_t b) {
      return modulus_type::multiply(b, -N);
    }

    static constexpr std::uint64_t from_montgomery(const std::uint64_t b) {
      return modulus_type::multiply(b, modulus_type::invert(-N));
    }

    static __m512i to_montgomery(const __m512i b) noexcept {
      return multiply_normalize(b, avx512::set1(R2_mod_N));
    }

    static __m512i from_montgomery(const __m512i b) noexcept {
      return multiply_normalize(b, avx512::set1(1));
    }

    static constexpr std::uint64_t precompute(const std::uint64_t b) {
      return b;
    }

    [[gnu::always_inline]] static inline __m512i
    precompute(const __m512i b) noexcept {
      return b;
    }

    [[gnu::always_inline]] static inline __m512i
    multiply_lazy(const __m512i a, const __m512i b, const __m512i bp) noexcept {
      (void)bp;
      const __m512i Nvec{avx512::set1(N)};
      const __m512i N1vec{avx512::set1(N >> 32)};
      const __m512i a1{_mm512_srli_epi64(a, 32)};
      const __m512i b1{_mm512_srli_epi64(b, 32)};
      const __m512i a0b0{avx512::mul_epu32(a, b)};
      const __m512i a1b0{avx512::mul_epu32(a1, b)};
      const __m512i a0b1{avx512::mul_epu32(a, b1)};
      const __m512i a1b1{avx512::mul_epu32(a1, b1)};

      __m512i c{_mm512_sub_epi64(
          _mm512_add_epi64(_mm512_add_epi64(_mm512_srli_epi64(a0b0, 32), Nvec),
                           a0b1),
          avx512::mul_epu32(a0b0, N1vec))};
      if constexpr (std::bit_width(N) >= 63) {
        c = _mm512_min_epu64(c, _mm512_sub_epi64(c, Nvec));
      }

      const __m512i sum{_mm512_add_epi64(c, a1b0)};
      const __mmask8 carry_mask{_mm512_cmp_epu64_mask(sum, c, _MM_CMPINT_LT)};
      const __m512i out{_mm512_add_epi64(
          _mm512_add_epi64(_mm512_srli_epi64(sum, 32), Nvec),
          _mm512_sub_epi64(a1b1, avx512::mul_epu32(sum, N1vec)))};
      return _mm512_mask_add_epi64(out, carry_mask, out,
                                   avx512::set1(UINT64_C(1) << 32));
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
      if constexpr (use_input_limited_path) {
        const __m512i offset{avx512::set1(step)};
        const __m512i sum{_mm512_add_epi64(x0, x1)};
        const __m512i diff{_mm512_add_epi64(_mm512_sub_epi64(x0, x1), offset)};
        const __m512i reduced_sum{avx512::lazy::reduce_bound<Layer>(sum)};
        const __m512i reduced_diff{avx512::lazy::reduce_bound<Layer>(diff)};
        __m512i y1{multiply_lazy_no_final(reduced_diff, w)};
        if constexpr (bound < 2) {
          y1 = avx512::lazy::reduce_bound<Layer>(y1);
        }
        x0 = reduced_sum;
        x1 = y1;
      } else {
        avx512::lazy::butterfly_forward<Layer>(x0, x1, w, wp);
      }
    }

    [[gnu::always_inline]] static inline void
    butterfly_forward(__m512i &x0, __m512i &x1, const __m512i w0,
                      const __m512i w0p, const __m512i w1,
                      const __m512i w1p) noexcept {
      if constexpr (use_input_limited_path) {
        const __m512i offset{avx512::set1(step)};
        const __m512i sum{_mm512_add_epi64(x0, x1)};
        const __m512i diff{_mm512_add_epi64(_mm512_sub_epi64(x0, x1), offset)};
        const __m512i reduced_sum{avx512::lazy::reduce_bound<Layer>(sum)};
        const __m512i reduced_diff{avx512::lazy::reduce_bound<Layer>(diff)};
        __m512i y0{multiply_lazy_no_final(reduced_sum, w0)};
        __m512i y1{multiply_lazy_no_final(reduced_diff, w1)};
        if constexpr (bound < 2) {
          y0 = avx512::lazy::reduce_bound<Layer>(y0);
          y1 = avx512::lazy::reduce_bound<Layer>(y1);
        }
        x0 = y0;
        x1 = y1;
      } else {
        avx512::lazy::butterfly_forward<Layer>(x0, x1, w0, w0p, w1, w1p);
      }
    }

    [[gnu::always_inline]] static inline void
    butterfly_inverse(__m512i &x0, __m512i &x1) noexcept {
      avx512::lazy::butterfly_inverse<Layer>(x0, x1);
    }

    [[gnu::always_inline]] static inline void
    butterfly_inverse(__m512i &x0, __m512i &x1, const __m512i w,
                      const __m512i wp) noexcept {
      if constexpr (use_input_limited_path) {
        x1 = multiply_lazy_no_final(x1, w);
        if constexpr (bound < 2) {
          x1 = avx512::lazy::reduce_bound<Layer>(x1);
        }
        butterfly_forward(x0, x1);
      } else {
        avx512::lazy::butterfly_inverse<Layer>(x0, x1, w, wp);
      }
    }
  };
};

} // namespace sventt

#endif /* SVENTT_MODMUL_AVX512_LAZY_P_ADIC_INTERLEAVE_64_HPP_INCLUDED */

// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2026 Yukimasa Sugizaki

#ifndef SVENTT_MODMUL_AVX2_LAZY_MONTGOMERY_FRIENDLY_P_ADIC_64_HPP_INCLUDED
#define SVENTT_MODMUL_AVX2_LAZY_MONTGOMERY_FRIENDLY_P_ADIC_64_HPP_INCLUDED

#include <bit>
#include <cstdint>

#include <immintrin.h>

#include "sventt/common/avx2.hpp"
#include "sventt/lazy.hpp"
#include "sventt/modmul/avx2/lazy-common.hpp"
#include "sventt/modmul/avx2/modular.hpp"
#include "sventt/options.hpp"

namespace sventt {

struct LazyMontgomeryFriendlyPAdic64AVX2 : option::LazyModmulMixin {
  template <auto Options = OptionSet{}> class Layer {
    static_assert(validate_options_v<
                      Options, LazyMontgomeryFriendlyPAdic64AVX2::option_keys>,
                  "invalid option passed to LazyMontgomeryFriendlyPAdic64AVX2");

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
    static constexpr bool use_input_limited_path{
        std::bit_width(N) <= 62 ? step <= 2 * N : step <= N};

    static_assert(lazy::supports_modulus<modulus_type>(),
                  "Lazy modmul requires an odd modulus with bit width <= 63");
    static_assert((N & UINT64_C(0xffff'ffff)) == 1);

    /* Valid for a < 2N (bit width <= 62) or a < N (bit width 63). */
    [[gnu::always_inline]] static inline __m256i
    multiply_lazy_no_final(const __m256i a, const __m256i b) noexcept {
      const __m256i Nvec{avx2::set1(N)};
      const __m256i N1vec{avx2::set1(N >> 32)};
      const __m256i a1{_mm256_srli_epi64(a, 32)};
      const __m256i b1{_mm256_srli_epi64(b, 32)};
      const __m256i a0b0{avx2::mul_epu32(a, b)};
      const __m256i a1b0{avx2::mul_epu32(a1, b)};
      const __m256i a0b1{avx2::mul_epu32(a, b1)};
      const __m256i a1b1{avx2::mul_epu32(a1, b1)};

      __m256i c{_mm256_sub_epi64(
          _mm256_add_epi64(_mm256_add_epi64(_mm256_srli_epi64(a0b0, 32), Nvec),
                           a0b1),
          avx2::mul_epu32(a0b0, N1vec))};
      if constexpr (std::bit_width(N) >= 63) {
        c = avx2::modular::reduce_once<N>(c);
      }
      c = _mm256_add_epi64(c, a1b0);
      return _mm256_add_epi64(
          _mm256_add_epi64(_mm256_srli_epi64(c, 32), Nvec),
          _mm256_sub_epi64(a1b1, avx2::mul_epu32(c, N1vec)));
    }

  public:
    static constexpr std::uint64_t get_bound(void) { return bound; }

    static constexpr std::uint64_t to_montgomery(const std::uint64_t b) {
      return modulus_type::multiply(b, -N);
    }

    static constexpr std::uint64_t from_montgomery(const std::uint64_t b) {
      return modulus_type::multiply(b, modulus_type::invert(-N));
    }

    static constexpr std::uint64_t precompute(const std::uint64_t b) {
      return b;
    }

    [[gnu::always_inline]] static inline __m256i
    precompute(const __m256i b) noexcept {
      return b;
    }

    [[gnu::always_inline]] static inline __m256i
    multiply_lazy(const __m256i a, const __m256i b, const __m256i bp) noexcept {
      (void)bp;
      const __m256i Nvec{avx2::set1(N)};
      const __m256i N1vec{avx2::set1(N >> 32)};
      const __m256i a1{_mm256_srli_epi64(a, 32)};
      const __m256i b1{_mm256_srli_epi64(b, 32)};
      const __m256i a0b0{avx2::mul_epu32(a, b)};
      const __m256i a1b0{avx2::mul_epu32(a1, b)};
      const __m256i a0b1{avx2::mul_epu32(a, b1)};
      const __m256i a1b1{avx2::mul_epu32(a1, b1)};

      __m256i c{_mm256_sub_epi64(
          _mm256_add_epi64(_mm256_add_epi64(_mm256_srli_epi64(a0b0, 32), Nvec),
                           a0b1),
          avx2::mul_epu32(a0b0, N1vec))};
      if constexpr (std::bit_width(N) >= 63) {
        c = avx2::modular::reduce_once<N>(c);
      }

      /*
       * The sum c + a1b0 can carry out of 64 bits when a is not normalized.
       * The carry contributes 2^32 to the quotient after the shift by 32.
       */
      const __m256i sum{_mm256_add_epi64(c, a1b0)};
      const __m256i carry_mask{avx2::cmplt_epu64(sum, c)};
      const __m256i carry{
          _mm256_and_si256(carry_mask, avx2::set1(UINT64_C(1) << 32))};
      const __m256i out{_mm256_add_epi64(
          _mm256_add_epi64(_mm256_srli_epi64(sum, 32), Nvec),
          _mm256_sub_epi64(a1b1, avx2::mul_epu32(sum, N1vec)))};
      return _mm256_add_epi64(out, carry);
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
      if constexpr (use_input_limited_path) {
        const __m256i offset{avx2::set1(step)};
        const __m256i sum{_mm256_add_epi64(x0, x1)};
        const __m256i diff{_mm256_add_epi64(_mm256_sub_epi64(x0, x1), offset)};
        __m256i y0{avx2::lazy::reduce_bound<Layer>(sum)};
        const __m256i reduced_diff{avx2::lazy::reduce_bound<Layer>(diff)};
        __m256i y1{multiply_lazy_no_final(reduced_diff, w)};
        if constexpr (bound < 2) {
          y1 = avx2::lazy::reduce_bound<Layer>(y1);
        }
        x0 = y0;
        x1 = y1;
      } else {
        avx2::lazy::butterfly_forward<Layer>(x0, x1, w, wp);
      }
    }

    [[gnu::always_inline]] static inline void
    butterfly_forward(__m256i &x0, __m256i &x1, const __m256i w0,
                      const __m256i w0p, const __m256i w1,
                      const __m256i w1p) noexcept {
      if constexpr (use_input_limited_path) {
        const __m256i offset{avx2::set1(step)};
        const __m256i sum{_mm256_add_epi64(x0, x1)};
        const __m256i diff{_mm256_add_epi64(_mm256_sub_epi64(x0, x1), offset)};
        const __m256i reduced_sum{avx2::lazy::reduce_bound<Layer>(sum)};
        const __m256i reduced_diff{avx2::lazy::reduce_bound<Layer>(diff)};
        __m256i y0{multiply_lazy_no_final(reduced_sum, w0)};
        __m256i y1{multiply_lazy_no_final(reduced_diff, w1)};
        if constexpr (bound < 2) {
          y0 = avx2::lazy::reduce_bound<Layer>(y0);
          y1 = avx2::lazy::reduce_bound<Layer>(y1);
        }
        x0 = y0;
        x1 = y1;
      } else {
        avx2::lazy::butterfly_forward<Layer>(x0, x1, w0, w0p, w1, w1p);
      }
    }

    [[gnu::always_inline]] static inline void
    butterfly_inverse(__m256i &x0, __m256i &x1) noexcept {
      avx2::lazy::butterfly_inverse<Layer>(x0, x1);
    }

    [[gnu::always_inline]] static inline void
    butterfly_inverse(__m256i &x0, __m256i &x1, const __m256i w,
                      const __m256i wp) noexcept {
      if constexpr (use_input_limited_path) {
        x1 = multiply_lazy_no_final(x1, w);
        if constexpr (bound < 2) {
          x1 = avx2::lazy::reduce_bound<Layer>(x1);
        }
        butterfly_forward(x0, x1);
      } else {
        avx2::lazy::butterfly_inverse<Layer>(x0, x1, w, wp);
      }
    }
  };
};

} // namespace sventt

#endif /* SVENTT_MODMUL_AVX2_LAZY_MONTGOMERY_FRIENDLY_P_ADIC_64_HPP_INCLUDED   \
        */

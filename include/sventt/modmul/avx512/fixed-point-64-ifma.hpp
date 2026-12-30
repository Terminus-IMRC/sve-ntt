// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2026 Yukimasa Sugizaki

#ifndef SVENTT_MODMUL_AVX512_FIXED_POINT_64_IFMA_HPP_INCLUDED
#define SVENTT_MODMUL_AVX512_FIXED_POINT_64_IFMA_HPP_INCLUDED

#include <bit>
#include <cstdint>

#include <immintrin.h>

#include "sventt/common/avx512-ifma.hpp"
#include "sventt/common/avx512.hpp"
#include "sventt/modmul/avx512/fixed-point-64.hpp"
#include "sventt/modmul/avx512/modular.hpp"

namespace sventt {

/*
 * Fixed-point (Shoup) modmul using a 52-bit radix. Precomputation stores
 * floor(b * 2^52 / N), so the quotient estimate is one VPMADD52HUQ operation.
 * Requiring N < 2^52 keeps both the modulus and all inputs in the 52-bit
 * operand range of AVX-512 IFMA.
 */
template <class modulus_type_> class FixedPoint64AVX512IFMA {

public:
  using modulus_type = modulus_type_;

private:
  static constexpr std::uint64_t N{modulus_type::get_modulus()};
  static constexpr typename modulus_type::shoup_inverse_type N_inv{
      modulus_type::get_shoup_inverse()};

  static_assert(N % 2 == 1);
  static_assert(std::bit_width(N) <= avx512::ifma_bits);

public:
  static constexpr std::uint64_t to_montgomery(const std::uint64_t b) {
    return b;
  }

  static constexpr std::uint64_t from_montgomery(const std::uint64_t b) {
    return b;
  }

  static __m512i to_montgomery(const __m512i b) noexcept { return b; }

  static __m512i from_montgomery(const __m512i b) noexcept { return b; }

  template <bool do_correction = true>
  static std::uint64_t precompute(const std::uint64_t b) noexcept {
    (void)do_correction;
    return static_cast<std::uint64_t>(
        (static_cast<unsigned __int128>(b) << avx512::ifma_bits) / N);
  }

  template <bool do_correction = true>
  static __m512i precompute(const __m512i b) noexcept {
    (void)do_correction;
    if constexpr (N > (UINT64_C(1) << 12)) {
      /*
       * N_inv = floor((2^128 - 1) / N). For N > 2^12, N_inv_hi fits in 52
       * bits. Compute floor(b * N_inv / 2^64) from 52-bit limbs, apply the
       * exact-floor correction, then shift right by 12 to obtain
       * floor(b * 2^52 / N).
       */
      constexpr std::uint64_t N_inv_lo{N_inv.modulus_inverse_lo};
      constexpr std::uint64_t N_inv_hi{N_inv.modulus_inverse_hi};
      constexpr std::uint64_t inv_lo52{N_inv_lo & avx512::ifma_mask};
      constexpr std::uint64_t inv_hi12{N_inv_lo >> avx512::ifma_bits};

      const __m512i b_hi{avx512::low_product52(b, avx512::set1(N_inv_hi))};
      const __m512i hi_lo52{avx512::madd52hi_zero(b, avx512::set1(inv_lo52))};
      const __m512i lo_hi12{avx512::low_product52(b, avx512::set1(inv_hi12))};
      const __m512i lo_part{_mm512_srli_epi64(
          _mm512_add_epi64(hi_lo52, lo_hi12), 64 - avx512::ifma_bits)};
      __m512i bp{_mm512_add_epi64(b_hi, lo_part)};

      const __m512i t{_mm512_add_epi64(avx512::mullo_epu64(bp, avx512::set1(N)),
                                       avx512::set1(N - 1))};
      bp = _mm512_add_epi64(bp, _mm512_srli_epi64(t, 63));
      return _mm512_srli_epi64(bp, 64 - avx512::ifma_bits);
    } else {
      /*
       * FixedPoint64AVX512::precompute<true> returns floor(b * 2^64 / N).
       * Shifting right by 12 yields floor(b * 2^52 / N) exactly.
       */
      const __m512i bp{
          FixedPoint64AVX512<modulus_type>::template precompute<true>(b)};
      return _mm512_srli_epi64(bp, 64 - avx512::ifma_bits);
    }
  }

  static std::uint64_t reconstruct(const std::uint64_t bp) noexcept {
    const unsigned __int128 product{static_cast<unsigned __int128>(bp) * N};
    return static_cast<std::uint64_t>(
        (product + (avx512::ifma_modulus_limit - 1)) >> avx512::ifma_bits);
  }

  static __m512i reconstruct(const __m512i bp) noexcept {
    const __m512i zero{_mm512_setzero_si512()};
    const __m512i hi{avx512::madd52hi_zero(bp, avx512::set1(N))};
    return _mm512_mask_add_epi64(hi, _mm512_cmpneq_epi64_mask(bp, zero), hi,
                                 avx512::set1(1));
  }

  static __m512i add(const __m512i a, const __m512i b) noexcept {
    return avx512::modular::add<N>(a, b);
  }

  static __m512i subtract(const __m512i a, const __m512i b) noexcept {
    return avx512::modular::subtract<N>(a, b);
  }

  template <bool do_correction = true>
  static __m512i multiply(const __m512i a, const __m512i b) noexcept {
    return multiply(a, b, precompute<do_correction>(b));
  }

  /*
   * For 0 <= a, b < N, q = floor(a * bp / 2^52) underestimates
   * floor(a * b / N) with residual a * b - q * N in [0, 2N).
   */
  static __m512i multiply(const __m512i a, const __m512i b,
                          const __m512i bp) noexcept {
    const __m512i q{avx512::madd52hi_zero(a, bp)};
#if defined(__AVX512DQ__)
    const __m512i ab{_mm512_mullox_epi64(a, b)};
    const __m512i qN{_mm512_mullox_epi64(q, avx512::set1(N))};
    return _mm512_sub_epi64(ab, qN);
#else
    const __m512i p0{avx512::madd52lo_zero(a, b)};
    const __m512i p1{avx512::madd52hi_zero(a, b)};
    const __m512i Nvec{avx512::set1(N)};
    const __m512i q0{avx512::madd52lo_zero(q, Nvec)};
    const __m512i q1{avx512::madd52hi_zero(q, Nvec)};
    const __m512i lo{_mm512_sub_epi64(p0, q0)};
    const __m512i hi{_mm512_sub_epi64(p1, q1)};
    return _mm512_add_epi64(lo, _mm512_slli_epi64(hi, avx512::ifma_bits));
#endif
  }

  static __m512i multiply_normalize(const __m512i a, const __m512i b) noexcept {
    return multiply_normalize(a, b, precompute(b));
  }

  static __m512i multiply_normalize(const __m512i a, const __m512i b,
                                    const __m512i bp) noexcept {
    const __m512i c{multiply(a, b, bp)};
    const __m512i Nvec{avx512::set1(N)};
    return _mm512_min_epu64(c, _mm512_sub_epi64(c, Nvec));
  }

  static void butterfly_forward(__m512i &x0, __m512i &x1) noexcept {
    const __m512i y0{add(x0, x1)};
    const __m512i y1{subtract(x0, x1)};
    x0 = y0;
    x1 = y1;
  }

  static void butterfly_forward(__m512i &x0, __m512i &x1, const __m512i w,
                                const __m512i wp) noexcept {
    const __m512i y0{add(x0, x1)};
    const __m512i y1{multiply_normalize(subtract(x0, x1), w, wp)};
    x0 = y0;
    x1 = y1;
  }

  static void butterfly_forward(__m512i &x0, __m512i &x1, const __m512i w0,
                                const __m512i w0p, const __m512i w1,
                                const __m512i w1p) noexcept {
    const __m512i y0{multiply_normalize(add(x0, x1), w0, w0p)};
    const __m512i y1{multiply_normalize(subtract(x0, x1), w1, w1p)};
    x0 = y0;
    x1 = y1;
  }

  static void butterfly_inverse(__m512i &x0, __m512i &x1) noexcept {
    butterfly_forward(x0, x1);
  }

  static void butterfly_inverse(__m512i &x0, __m512i &x1, const __m512i w,
                                const __m512i wp) noexcept {
    x1 = multiply_normalize(x1, w, wp);
    butterfly_inverse(x0, x1);
  }
};

} // namespace sventt

#endif /* SVENTT_MODMUL_AVX512_FIXED_POINT_64_IFMA_HPP_INCLUDED */

// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2026 Yukimasa Sugizaki

#ifndef SVENTT_MODMUL_AVX512_BINARY64_HPP_INCLUDED
#define SVENTT_MODMUL_AVX512_BINARY64_HPP_INCLUDED

#include <cstdint>

#include <immintrin.h>

#include "sventt/common/avx512.hpp"
#include "sventt/modmul/binary64-common.hpp"

namespace sventt {
namespace avx512 {
namespace binary64_detail {

inline __m512d as_pd(const __m512i x) noexcept {
  return _mm512_castsi512_pd(x);
}

inline __m512i as_si(const __m512d x) noexcept {
  return _mm512_castpd_si512(x);
}

inline __m512i add(const __m512i a_bits, const __m512i b_bits,
                   const double N_double) noexcept {
  const __m512d N{_mm512_set1_pd(N_double)};
  const __m512d sum{_mm512_add_pd(as_pd(a_bits), as_pd(b_bits))};
  const __m512d reduced{_mm512_sub_pd(sum, N)};
  const __mmask8 ge{_mm512_cmp_pd_mask(sum, N, _CMP_GE_OQ)};
  return as_si(_mm512_mask_mov_pd(sum, ge, reduced));
}

inline __m512i subtract(const __m512i a_bits, const __m512i b_bits,
                        const double N_double) noexcept {
  const __m512d N{_mm512_set1_pd(N_double)};
  const __m512d zero{_mm512_setzero_pd()};
  const __m512d difference{_mm512_sub_pd(as_pd(a_bits), as_pd(b_bits))};
  const __m512d adjusted{_mm512_add_pd(difference, N)};
  const __mmask8 lt{_mm512_cmp_pd_mask(difference, zero, _CMP_LT_OQ)};
  return as_si(_mm512_mask_mov_pd(difference, lt, adjusted));
}

} // namespace binary64_detail
} // namespace avx512

template <class modulus_type_>
class UnsignedBinary64ShoupAVX512
    : public UnsignedBinary64ShoupBase<modulus_type_> {

  using base_type = UnsignedBinary64ShoupBase<modulus_type_>;

  static constexpr double N_double{base_type::N_double};

public:
  using modulus_type = modulus_type_;
  using vector_type = __m512i;

  using base_type::precompute;
  using base_type::reconstruct;

  static __m512i precompute(const __m512i b_bits) noexcept {
    const __m512d N{_mm512_set1_pd(N_double)};
    return avx512::binary64_detail::as_si(
        _mm512_div_pd(avx512::binary64_detail::as_pd(b_bits), N));
  }

  static __m512i reconstruct(const __m512i bp_bits) noexcept {
    const __m512d N{_mm512_set1_pd(N_double)};
    const __m512d half{_mm512_set1_pd(0.5)};
    const __m512d product{
        _mm512_mul_pd(avx512::binary64_detail::as_pd(bp_bits), N)};
    return avx512::binary64_detail::as_si(
        _mm512_roundscale_pd(_mm512_add_pd(product, half),
                             _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC));
  }

  static __m512i add(const __m512i a, const __m512i b) noexcept {
    return avx512::binary64_detail::add(a, b, N_double);
  }

  static __m512i subtract(const __m512i a, const __m512i b) noexcept {
    return avx512::binary64_detail::subtract(a, b, N_double);
  }

  static __m512i multiply(const __m512i a_bits, const __m512i b_bits,
                          const __m512i bp_bits) noexcept {
    const __m512d a{avx512::binary64_detail::as_pd(a_bits)};
    const __m512d b{avx512::binary64_detail::as_pd(b_bits)};
    const __m512d bp{avx512::binary64_detail::as_pd(bp_bits)};
    const __m512d Nvec{_mm512_set1_pd(N_double)};
    const __m512d round{_mm512_set1_pd(binary64::rounding_constant)};

    const __m512d ab1{_mm512_mul_pd(a, b)};
    const __m512d ab0{_mm512_fmsub_pd(a, b, ab1)};
    const __m512d q{_mm512_sub_pd(_mm512_fmadd_pd(a, bp, round), round)};
    const __m512d c1{_mm512_fnmadd_pd(q, Nvec, ab1)};
    const __m512d c0{_mm512_add_pd(c1, ab0)};
    const __mmask8 ge{_mm512_cmp_pd_mask(c0, Nvec, _CMP_GE_OQ)};
    return avx512::binary64_detail::as_si(_mm512_mask_sub_pd(c0, ge, c0, Nvec));
  }

  static __m512i multiply(const __m512i a, const __m512i b) noexcept {
    return multiply(a, b, precompute(b));
  }

  static __m512i multiply_normalize(const __m512i a, const __m512i b,
                                    const __m512i bp) noexcept {
    return multiply(a, b, bp);
  }

  static __m512i multiply_normalize(const __m512i a, const __m512i b) noexcept {
    return multiply(a, b);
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

template <class modulus_type_>
class UnsignedBinary64MontgomeryAVX512
    : public UnsignedBinary64MontgomeryBase<modulus_type_> {

  using base_type = UnsignedBinary64MontgomeryBase<modulus_type_>;

  static constexpr double N_double{base_type::N_double};
  static constexpr double N_inv_scaled{base_type::N_inv_scaled};

public:
  using modulus_type = modulus_type_;
  using vector_type = __m512i;

  using base_type::precompute;
  using base_type::reconstruct;

  static __m512i precompute(const __m512i b_bits) noexcept {
    const __m512d b{avx512::binary64_detail::as_pd(b_bits)};
    const __m512d N_inv{_mm512_set1_pd(N_inv_scaled)};
    const __m512d round{_mm512_set1_pd(binary64::rounding_constant)};
    const __m512d bp1{_mm512_sub_pd(_mm512_fmadd_pd(b, N_inv, round), round)};
    const __m512d bp0{_mm512_fmsub_pd(b, N_inv, bp1)};
    return avx512::binary64_detail::as_si(bp0);
  }

  static __m512i reconstruct(const __m512i bp_bits) noexcept {
    alignas(64) std::uint64_t lanes[avx512::cntd];
    avx512::store(lanes, bp_bits);
    for (std::uint64_t &lane : lanes) {
      lane = base_type::reconstruct(lane);
    }
    return avx512::load(lanes);
  }

  static __m512i add(const __m512i a, const __m512i b) noexcept {
    return avx512::binary64_detail::add(a, b, N_double);
  }

  static __m512i subtract(const __m512i a, const __m512i b) noexcept {
    return avx512::binary64_detail::subtract(a, b, N_double);
  }

  static __m512i multiply(const __m512i a_bits, const __m512i b_bits,
                          const __m512i bp_bits) noexcept {
    const __m512d a{avx512::binary64_detail::as_pd(a_bits)};
    const __m512d b{avx512::binary64_detail::as_pd(b_bits)};
    const __m512d bp{avx512::binary64_detail::as_pd(bp_bits)};
    const __m512d Nvec{_mm512_set1_pd(N_double)};
    const __m512d round{_mm512_set1_pd(binary64::rounding_constant)};
    const __m512d scale{_mm512_set1_pd(0x1p-53)};

    const __m512d b_scaled{_mm512_mul_pd(b, scale)};
    const __m512d ab1{_mm512_fmadd_pd(a, b_scaled, round)};
    const __m512d abp1{_mm512_sub_pd(_mm512_fmadd_pd(a, bp, round), round)};
    const __m512d q{_mm512_fmsub_pd(a, bp, abp1)};
    const __m512d qN1{_mm512_fmadd_pd(q, Nvec, round)};
    const __m512d c{_mm512_sub_pd(ab1, qN1)};
    const __mmask8 lt{_mm512_cmp_pd_mask(ab1, qN1, _CMP_LT_OQ)};
    return avx512::binary64_detail::as_si(_mm512_mask_add_pd(c, lt, c, Nvec));
  }

  static __m512i multiply(const __m512i a, const __m512i b) noexcept {
    return multiply(a, b, precompute(b));
  }

  static __m512i multiply_normalize(const __m512i a, const __m512i b,
                                    const __m512i bp) noexcept {
    return multiply(a, b, bp);
  }

  static __m512i multiply_normalize(const __m512i a, const __m512i b) noexcept {
    return multiply(a, b);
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

#endif /* SVENTT_MODMUL_AVX512_BINARY64_HPP_INCLUDED */

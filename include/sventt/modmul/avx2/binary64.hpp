// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2026 Yukimasa Sugizaki

#ifndef SVENTT_MODMUL_AVX2_BINARY64_HPP_INCLUDED
#define SVENTT_MODMUL_AVX2_BINARY64_HPP_INCLUDED

#include <cstdint>

#include <immintrin.h>

#include "sventt/common/avx2.hpp"
#include "sventt/modmul/binary64-common.hpp"

namespace sventt {
namespace avx2 {
namespace binary64_detail {

inline __m256d as_pd(const __m256i x) noexcept {
  return _mm256_castsi256_pd(x);
}

inline __m256i as_si(const __m256d x) noexcept {
  return _mm256_castpd_si256(x);
}

inline __m256i add(const __m256i a_bits, const __m256i b_bits,
                   const double N_double) noexcept {
  const __m256d N{_mm256_set1_pd(N_double)};
  const __m256d sum{_mm256_add_pd(as_pd(a_bits), as_pd(b_bits))};
  const __m256d reduced{_mm256_sub_pd(sum, N)};
  /*
   * blendv selects the second operand when the sign bit of the mask is set.
   * A negative reduced value therefore selects sum, and a nonnegative one
   * selects reduced without a separate comparison.
   */
  return as_si(_mm256_blendv_pd(reduced, sum, reduced));
}

inline __m256i subtract(const __m256i a_bits, const __m256i b_bits,
                        const double N_double) noexcept {
  const __m256d N{_mm256_set1_pd(N_double)};
  const __m256d difference{_mm256_sub_pd(as_pd(a_bits), as_pd(b_bits))};
  const __m256d adjusted{_mm256_add_pd(difference, N)};
  return as_si(_mm256_blendv_pd(difference, adjusted, difference));
}

} // namespace binary64_detail
} // namespace avx2

template <class modulus_type_>
class UnsignedBinary64ShoupAVX2
    : public UnsignedBinary64ShoupBase<modulus_type_> {

  using base_type = UnsignedBinary64ShoupBase<modulus_type_>;

  static constexpr double N_double{base_type::N_double};

public:
  using modulus_type = modulus_type_;
  using vector_type = __m256i;

  using base_type::precompute;
  using base_type::reconstruct;

  static __m256i precompute(const __m256i b_bits) noexcept {
    const __m256d N{_mm256_set1_pd(N_double)};
    return avx2::binary64_detail::as_si(
        _mm256_div_pd(avx2::binary64_detail::as_pd(b_bits), N));
  }

  static __m256i reconstruct(const __m256i bp_bits) noexcept {
    const __m256d N{_mm256_set1_pd(N_double)};
    const __m256d half{_mm256_set1_pd(0.5)};
    const __m256d product{
        _mm256_mul_pd(avx2::binary64_detail::as_pd(bp_bits), N)};
    return avx2::binary64_detail::as_si(
        _mm256_round_pd(_mm256_add_pd(product, half),
                        _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC));
  }

  static __m256i add(const __m256i a, const __m256i b) noexcept {
    return avx2::binary64_detail::add(a, b, N_double);
  }

  static __m256i subtract(const __m256i a, const __m256i b) noexcept {
    return avx2::binary64_detail::subtract(a, b, N_double);
  }

  static __m256i multiply(const __m256i a_bits, const __m256i b_bits,
                          const __m256i bp_bits) noexcept {
    const __m256d a{avx2::binary64_detail::as_pd(a_bits)};
    const __m256d b{avx2::binary64_detail::as_pd(b_bits)};
    const __m256d bp{avx2::binary64_detail::as_pd(bp_bits)};
    const __m256d Nvec{_mm256_set1_pd(N_double)};
    const __m256d round{_mm256_set1_pd(binary64::rounding_constant)};

    const __m256d ab1{_mm256_mul_pd(a, b)};
    const __m256d ab0{_mm256_fmsub_pd(a, b, ab1)};
    const __m256d q{_mm256_sub_pd(_mm256_fmadd_pd(a, bp, round), round)};
    const __m256d c1{_mm256_fnmadd_pd(q, Nvec, ab1)};
    const __m256d c0{_mm256_add_pd(c1, ab0)};
    const __m256d ge{_mm256_cmp_pd(c0, Nvec, _CMP_GE_OQ)};
    return avx2::binary64_detail::as_si(
        _mm256_sub_pd(c0, _mm256_and_pd(ge, Nvec)));
  }

  static __m256i multiply(const __m256i a, const __m256i b) noexcept {
    return multiply(a, b, precompute(b));
  }

  static __m256i multiply_normalize(const __m256i a, const __m256i b,
                                    const __m256i bp) noexcept {
    return multiply(a, b, bp);
  }

  static __m256i multiply_normalize(const __m256i a, const __m256i b) noexcept {
    return multiply(a, b);
  }

  static void butterfly_forward(__m256i &x0, __m256i &x1) noexcept {
    const __m256i y0{add(x0, x1)};
    const __m256i y1{subtract(x0, x1)};
    x0 = y0;
    x1 = y1;
  }

  static void butterfly_forward(__m256i &x0, __m256i &x1, const __m256i w,
                                const __m256i wp) noexcept {
    const __m256i y0{add(x0, x1)};
    const __m256i y1{multiply_normalize(subtract(x0, x1), w, wp)};
    x0 = y0;
    x1 = y1;
  }

  static void butterfly_forward(__m256i &x0, __m256i &x1, const __m256i w0,
                                const __m256i w0p, const __m256i w1,
                                const __m256i w1p) noexcept {
    const __m256i y0{multiply_normalize(add(x0, x1), w0, w0p)};
    const __m256i y1{multiply_normalize(subtract(x0, x1), w1, w1p)};
    x0 = y0;
    x1 = y1;
  }

  static void butterfly_inverse(__m256i &x0, __m256i &x1) noexcept {
    butterfly_forward(x0, x1);
  }

  static void butterfly_inverse(__m256i &x0, __m256i &x1, const __m256i w,
                                const __m256i wp) noexcept {
    x1 = multiply_normalize(x1, w, wp);
    butterfly_inverse(x0, x1);
  }
};

template <class modulus_type_>
class UnsignedBinary64MontgomeryAVX2
    : public UnsignedBinary64MontgomeryBase<modulus_type_> {

  using base_type = UnsignedBinary64MontgomeryBase<modulus_type_>;

  static constexpr double N_double{base_type::N_double};
  static constexpr double N_inv_scaled{base_type::N_inv_scaled};

public:
  using modulus_type = modulus_type_;
  using vector_type = __m256i;

  using base_type::precompute;
  using base_type::reconstruct;

  static __m256i precompute(const __m256i b_bits) noexcept {
    const __m256d b{avx2::binary64_detail::as_pd(b_bits)};
    const __m256d N_inv{_mm256_set1_pd(N_inv_scaled)};
    const __m256d round{_mm256_set1_pd(binary64::rounding_constant)};
    const __m256d bp1{_mm256_sub_pd(_mm256_fmadd_pd(b, N_inv, round), round)};
    const __m256d bp0{_mm256_fmsub_pd(b, N_inv, bp1)};
    return avx2::binary64_detail::as_si(bp0);
  }

  static __m256i reconstruct(const __m256i bp_bits) noexcept {
    alignas(32) std::uint64_t lanes[avx2::cntd];
    avx2::store(lanes, bp_bits);
    for (std::uint64_t &lane : lanes) {
      lane = base_type::reconstruct(lane);
    }
    return avx2::load(lanes);
  }

  static __m256i add(const __m256i a, const __m256i b) noexcept {
    return avx2::binary64_detail::add(a, b, N_double);
  }

  static __m256i subtract(const __m256i a, const __m256i b) noexcept {
    return avx2::binary64_detail::subtract(a, b, N_double);
  }

  static __m256i multiply(const __m256i a_bits, const __m256i b_bits,
                          const __m256i bp_bits) noexcept {
    const __m256d a{avx2::binary64_detail::as_pd(a_bits)};
    const __m256d b{avx2::binary64_detail::as_pd(b_bits)};
    const __m256d bp{avx2::binary64_detail::as_pd(bp_bits)};
    const __m256d Nvec{_mm256_set1_pd(N_double)};
    const __m256d round{_mm256_set1_pd(binary64::rounding_constant)};
    const __m256d scale{_mm256_set1_pd(0x1p-53)};

    const __m256d b_scaled{_mm256_mul_pd(b, scale)};
    const __m256d ab1{_mm256_fmadd_pd(a, b_scaled, round)};
    const __m256d abp1{_mm256_sub_pd(_mm256_fmadd_pd(a, bp, round), round)};
    const __m256d q{_mm256_fmsub_pd(a, bp, abp1)};
    const __m256d qN1{_mm256_fmadd_pd(q, Nvec, round)};
    const __m256d c{_mm256_sub_pd(ab1, qN1)};
    const __m256d lt{_mm256_cmp_pd(ab1, qN1, _CMP_LT_OQ)};
    return avx2::binary64_detail::as_si(
        _mm256_add_pd(c, _mm256_and_pd(lt, Nvec)));
  }

  static __m256i multiply(const __m256i a, const __m256i b) noexcept {
    return multiply(a, b, precompute(b));
  }

  static __m256i multiply_normalize(const __m256i a, const __m256i b,
                                    const __m256i bp) noexcept {
    return multiply(a, b, bp);
  }

  static __m256i multiply_normalize(const __m256i a, const __m256i b) noexcept {
    return multiply(a, b);
  }

  static void butterfly_forward(__m256i &x0, __m256i &x1) noexcept {
    const __m256i y0{add(x0, x1)};
    const __m256i y1{subtract(x0, x1)};
    x0 = y0;
    x1 = y1;
  }

  static void butterfly_forward(__m256i &x0, __m256i &x1, const __m256i w,
                                const __m256i wp) noexcept {
    const __m256i y0{add(x0, x1)};
    const __m256i y1{multiply_normalize(subtract(x0, x1), w, wp)};
    x0 = y0;
    x1 = y1;
  }

  static void butterfly_forward(__m256i &x0, __m256i &x1, const __m256i w0,
                                const __m256i w0p, const __m256i w1,
                                const __m256i w1p) noexcept {
    const __m256i y0{multiply_normalize(add(x0, x1), w0, w0p)};
    const __m256i y1{multiply_normalize(subtract(x0, x1), w1, w1p)};
    x0 = y0;
    x1 = y1;
  }

  static void butterfly_inverse(__m256i &x0, __m256i &x1) noexcept {
    butterfly_forward(x0, x1);
  }

  static void butterfly_inverse(__m256i &x0, __m256i &x1, const __m256i w,
                                const __m256i wp) noexcept {
    x1 = multiply_normalize(x1, w, wp);
    butterfly_inverse(x0, x1);
  }
};

} // namespace sventt

#endif /* SVENTT_MODMUL_AVX2_BINARY64_HPP_INCLUDED */

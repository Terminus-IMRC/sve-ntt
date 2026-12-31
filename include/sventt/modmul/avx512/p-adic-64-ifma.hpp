// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2026 Yukimasa Sugizaki

#ifndef SVENTT_MODMUL_AVX512_P_ADIC_64_IFMA_HPP_INCLUDED
#define SVENTT_MODMUL_AVX512_P_ADIC_64_IFMA_HPP_INCLUDED

#include <bit>
#include <cstdint>

#include <immintrin.h>

#include "sventt/common/avx512-ifma.hpp"
#include "sventt/common/avx512.hpp"
#include "sventt/modmul/avx512/modular.hpp"
#include "sventt/options.hpp"

namespace sventt {

/*
 * Montgomery modmul with radix R = 2^52 for N < 2^52. The precomputed value
 * is b * N^{-1} mod 2^52. Because the low 52 bits of a*b and q*N cancel, the
 * quotient and product reduction use only VPMADD52LUQ/VPMADD52HUQ.
 */
template <class modulus_type_> class PAdic64AVX512IFMA {

public:
  using modulus_type = modulus_type_;

private:
  static constexpr std::uint64_t N{modulus_type::get_modulus()};
  static constexpr std::uint64_t N_inv{modulus_type::get_montgomery_inverse() &
                                       avx512::ifma_mask};
  static constexpr std::uint64_t R_mod_N{(UINT64_C(1) << avx512::ifma_bits) %
                                         N};
  static constexpr std::uint64_t R2_mod_N{
      modulus_type::multiply(R_mod_N, R_mod_N)};

  static_assert(N % 2 == 1);
  static_assert(std::bit_width(N) <= avx512::ifma_bits);

public:
  static constexpr std::uint64_t to_montgomery(const std::uint64_t b) {
    return modulus_type::multiply(b, R_mod_N);
  }

  static constexpr std::uint64_t from_montgomery(const std::uint64_t b) {
    return modulus_type::multiply(b, modulus_type::invert(R_mod_N));
  }

  static __m512i to_montgomery(const __m512i b) noexcept {
    const __m512i R2{avx512::set1(R2_mod_N)};
    return multiply_normalize(b, R2, precompute(R2));
  }

  static __m512i from_montgomery(const __m512i b) noexcept {
    return multiply_normalize(b, avx512::set1(1));
  }

  static constexpr std::uint64_t precompute(const std::uint64_t b) noexcept {
    return (b * N_inv) & avx512::ifma_mask;
  }

  static constexpr std::uint64_t reconstruct(const std::uint64_t bp) noexcept {
    return (bp * N) & avx512::ifma_mask;
  }

  template <PrecomputeMode = PrecomputeMode::exact>
  static __m512i precompute(const __m512i b) noexcept {
    return avx512::madd52lo_zero(b, avx512::set1(N_inv));
  }

  static __m512i reconstruct(const __m512i bp) noexcept {
    return avx512::madd52lo_zero(bp, avx512::set1(N));
  }

  static __m512i add(const __m512i a, const __m512i b) noexcept {
    return avx512::modular::add<N>(a, b);
  }

  static __m512i subtract(const __m512i a, const __m512i b) noexcept {
    return avx512::modular::subtract<N>(a, b);
  }

  /*
   * Inputs a, b must be below 2^52. Returns a Montgomery product in [0, 2N).
   * The low 52 bits of a*b and q*N are congruent modulo 2^52, so the high
   * words differ by the exact quotient (a*b - q*N) / 2^52 in (-N, N).
   */
  [[gnu::always_inline]] static inline __m512i
  multiply_lazy(const __m512i a, const __m512i b, const __m512i bp) noexcept {
    const __m512i Nvec{avx512::set1(N)};
    const __m512i q{avx512::madd52lo_zero(a, bp)};
    const __m512i ab1{avx512::madd52hi_zero(a, b)};
    const __m512i qN1{avx512::madd52hi_zero(q, Nvec)};
    return _mm512_add_epi64(_mm512_sub_epi64(ab1, qN1), Nvec);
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
    const __m512i c{multiply_lazy(a, b, bp)};
    const __m512i Nvec{avx512::set1(N)};
    return _mm512_min_epu64(c, _mm512_sub_epi64(c, Nvec));
  }

  static __m512i multiply_normalize(const __m512i a, const __m512i b) noexcept {
    return multiply_normalize(a, b, precompute(b));
  }

  static void butterfly_forward(__m512i &x0, __m512i &x1) noexcept {
    const __m512i y0{avx512::modular::add<N>(x0, x1)};
    const __m512i y1{avx512::modular::subtract<N>(x0, x1)};
    x0 = y0;
    x1 = y1;
  }

  static void butterfly_forward(__m512i &x0, __m512i &x1, const __m512i w,
                                const __m512i wp) noexcept {
    const __m512i y0{avx512::modular::add<N>(x0, x1)};
    const __m512i y1{
        multiply_normalize(avx512::modular::subtract<N>(x0, x1), w, wp)};
    x0 = y0;
    x1 = y1;
  }

  static void butterfly_forward(__m512i &x0, __m512i &x1, const __m512i w0,
                                const __m512i w0p, const __m512i w1,
                                const __m512i w1p) noexcept {
    const __m512i y0{
        multiply_normalize(avx512::modular::add<N>(x0, x1), w0, w0p)};
    const __m512i y1{
        multiply_normalize(avx512::modular::subtract<N>(x0, x1), w1, w1p)};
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

#endif /* SVENTT_MODMUL_AVX512_P_ADIC_64_IFMA_HPP_INCLUDED */

// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2025 Yukimasa Sugizaki

#ifndef SVENTT_MODMUL_AVX512_FIXED_POINT_64_HPP_INCLUDED
#define SVENTT_MODMUL_AVX512_FIXED_POINT_64_HPP_INCLUDED

#include <bit>
#include <cstdint>

#include "sventt/common/avx512.hpp"
#include "sventt/modmul/avx512/modular.hpp"
#include "sventt/options.hpp"

namespace sventt {

template <class modulus_type_> class FixedPoint64AVX512 {

public:
  using modulus_type = modulus_type_;

private:
  static constexpr std::uint64_t N{modulus_type::get_modulus()};
  static constexpr typename modulus_type::shoup_inverse_type N_inv{
      modulus_type::get_shoup_inverse()};

  static constexpr unsigned __int128 get_ninv128(void) noexcept {
    return (static_cast<unsigned __int128>(N_inv.modulus_inverse_hi) << 64) |
           N_inv.modulus_inverse_lo;
  }

  static_assert(N % 2 == 1);
  static_assert(std::bit_width(N) <= 63);

public:
  static constexpr std::uint64_t to_montgomery(const std::uint64_t b) {
    return b;
  }

  static constexpr std::uint64_t from_montgomery(const std::uint64_t b) {
    return b;
  }

  static __m512i to_montgomery(const __m512i b) noexcept { return b; }

  static __m512i from_montgomery(const __m512i b) noexcept { return b; }

  template <PrecomputeMode mode = PrecomputeMode::exact>
  static std::uint64_t precompute(const std::uint64_t b) noexcept {
    const std::uint64_t bp{static_cast<std::uint64_t>(
        static_cast<unsigned __int128>(b) * get_ninv128() >> 64)};
    if constexpr (mode == PrecomputeMode::exact) {
      return bp + ((bp * N + N - 1) >> 63);
    } else {
      return bp;
    }
  }

  template <PrecomputeMode mode = PrecomputeMode::exact>
  static __m512i precompute(const __m512i b) noexcept {
    const __m512i Nvec{avx512::set1(N)};
    __m512i bp{_mm512_add_epi64(
        avx512::mulhi_epu64(b, avx512::set1(N_inv.modulus_inverse_lo)),
        avx512::mullo_epu64(b, avx512::set1(N_inv.modulus_inverse_hi)))};
    if constexpr (mode == PrecomputeMode::exact) {
      const __m512i t{
          _mm512_add_epi64(avx512::mullo_epu64(bp, Nvec), avx512::set1(N - 1))};
      bp = _mm512_add_epi64(bp, _mm512_srli_epi64(t, 63));
    }
    return bp;
  }

  static std::uint64_t reconstruct(const std::uint64_t bp) noexcept {
    const unsigned __int128 product{static_cast<unsigned __int128>(bp) * N};
    return static_cast<std::uint64_t>(product >> 64) +
           (static_cast<std::uint64_t>(product) != 0);
  }

  /*
   * Recover b from the corrected precomputation computed by
   * precompute<PrecomputeMode::exact>. Since N is odd, bp * N is nonzero modulo
   * 2^64 exactly when bp is nonzero.
   */
  static __m512i reconstruct(const __m512i bp) noexcept {
    const __m512i zero{_mm512_setzero_si512()};
    const __m512i hi{avx512::mulhi_epu64(bp, avx512::set1(N))};
    return _mm512_mask_add_epi64(hi, _mm512_cmpneq_epi64_mask(bp, zero), hi,
                                 avx512::set1(1));
  }

  static __m512i add(const __m512i a, const __m512i b) noexcept {
    return avx512::modular::add<N>(a, b);
  }

  static __m512i subtract(const __m512i a, const __m512i b) noexcept {
    return avx512::modular::subtract<N>(a, b);
  }

  template <PrecomputeMode mode = PrecomputeMode::exact>
  static __m512i multiply(const __m512i a, const __m512i b) noexcept {
    return multiply(a, b, precompute<mode>(b));
  }

  static __m512i multiply(const __m512i a, const __m512i b,
                          const __m512i bp) noexcept {
    const __m512i q{avx512::mulhi_epu64(a, bp)};
    const __m512i ab{avx512::mullo_epu64(a, b)};
    const __m512i Nvec{avx512::set1(N)};
    return _mm512_sub_epi64(ab, avx512::mullo_epu64(q, Nvec));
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

#endif /* SVENTT_MODMUL_AVX512_FIXED_POINT_64_HPP_INCLUDED */

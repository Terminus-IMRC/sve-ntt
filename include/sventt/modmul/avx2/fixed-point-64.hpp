// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2025 Yukimasa Sugizaki

#ifndef SVENTT_MODMUL_AVX2_FIXED_POINT_64_HPP_INCLUDED
#define SVENTT_MODMUL_AVX2_FIXED_POINT_64_HPP_INCLUDED

#include <bit>
#include <cstdint>

#include "sventt/common/avx2.hpp"
#include "sventt/modmul/avx2/modular.hpp"
#include "sventt/options.hpp"

namespace sventt {

template <class modulus_type_> class FixedPoint64AVX2 {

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

  static __m256i to_montgomery(const __m256i b) noexcept { return b; }

  static __m256i from_montgomery(const __m256i b) noexcept { return b; }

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
  static __m256i precompute(const __m256i b) noexcept {
    const __m256i Nvec{avx2::set1(N)};
    __m256i bp{_mm256_add_epi64(
        avx2::mulhi_epu64(b, avx2::set1(N_inv.modulus_inverse_lo)),
        avx2::mullo_epu64(b, avx2::set1(N_inv.modulus_inverse_hi)))};
    if constexpr (mode == PrecomputeMode::exact) {
      const __m256i t{
          _mm256_add_epi64(avx2::mullo_epu64(bp, Nvec), avx2::set1(N - 1))};
      bp = _mm256_add_epi64(bp, _mm256_srli_epi64(t, 63));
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
  static __m256i reconstruct(const __m256i bp) noexcept {
    const __m256i hi{avx2::mulhi_epu64(bp, avx2::set1(N))};
    const __m256i nonzero{_mm256_andnot_si256(
        _mm256_cmpeq_epi64(bp, _mm256_setzero_si256()), avx2::set1(1))};
    return _mm256_add_epi64(hi, nonzero);
  }

  static __m256i add(const __m256i a, const __m256i b) noexcept {
    return avx2::modular::add<N>(a, b);
  }

  static __m256i subtract(const __m256i a, const __m256i b) noexcept {
    return avx2::modular::subtract<N>(a, b);
  }

  template <PrecomputeMode mode = PrecomputeMode::exact>
  static __m256i multiply(const __m256i a, const __m256i b) noexcept {
    return multiply(a, b, precompute<mode>(b));
  }

  static __m256i multiply(const __m256i a, const __m256i b,
                          const __m256i bp) noexcept {
    const __m256i q{avx2::mulhi_epu64(a, bp)};
    const __m256i ab{avx2::mullo_epu64(a, b)};
    const __m256i Nvec{avx2::set1(N)};
    return _mm256_sub_epi64(ab, avx2::mullo_epu64(q, Nvec));
  }

  static __m256i multiply_normalize(const __m256i a, const __m256i b) noexcept {
    return multiply_normalize(a, b, precompute(b));
  }

  static __m256i multiply_normalize(const __m256i a, const __m256i b,
                                    const __m256i bp) noexcept {
    const __m256i c{multiply(a, b, bp)};
    return avx2::modular::reduce_once<N>(c);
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

#endif /* SVENTT_MODMUL_AVX2_FIXED_POINT_64_HPP_INCLUDED */

// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2025 Yukimasa Sugizaki

#ifndef SVENTT_MODMUL_AVX2_EXTENDED_HARVEY_64_HPP_INCLUDED
#define SVENTT_MODMUL_AVX2_EXTENDED_HARVEY_64_HPP_INCLUDED

#include <bit>
#include <cstdint>

#include "sventt/common/avx2.hpp"
#include "sventt/modmul/avx2/modular.hpp"

namespace sventt {

/*
 * Extended Harvey arithmetic with redundant representatives in [0, 2N).
 * The bounds require N < 2^64 / 4, i.e. bit_width(N) <= 62.
 */
template <class modulus_type_> class ExtendedHarvey64AVX2 {

public:
  using modulus_type = modulus_type_;

private:
  static constexpr std::uint64_t N{modulus_type::get_modulus()};
  static constexpr std::uint64_t two_N{N * 2};

  static_assert(N % 2 == 1);
  static_assert(std::bit_width(N) <= 62);

  static __m256i multiply_low_N(const __m256i q) noexcept {
    if constexpr ((N & UINT64_C(0xffff'ffff)) == 1) {
      const __m256i N1_vec{avx2::set1(N >> 32)};
      return _mm256_add_epi64(
          q, _mm256_slli_epi64(avx2::mul_epu32(q, N1_vec), 32));
    } else {
      return avx2::mullo_epu64(q, avx2::set1(N));
    }
  }

public:
  static std::uint64_t precompute(const std::uint64_t b) noexcept {
    return static_cast<std::uint64_t>(
        (static_cast<unsigned __int128>(b) << 64) / N);
  }

  /*
   * Vector setup is not on the hot path of the layers, which store
   * precomputation tables in auxiliary memory.
   */
  static __m256i precompute(const __m256i b) noexcept {
    alignas(32) std::uint64_t values[4];
    avx2::store(values, b);
    for (std::uint64_t &value : values) {
      value = precompute(value);
    }
    return avx2::load(values);
  }

  static __m256i add_mod_2N(const __m256i a, const __m256i b) noexcept {
    const __m256i two_N_vec{avx2::set1(two_N)};
    const __m256i sum{_mm256_add_epi64(a, b)};
    const __m256i mask_lt{avx2::cmplt_epu64(sum, two_N_vec)};
    return _mm256_sub_epi64(sum, _mm256_andnot_si256(mask_lt, two_N_vec));
  }

  static __m256i subtract_mod_2N(const __m256i a, const __m256i b) noexcept {
    const __m256i two_N_vec{avx2::set1(two_N)};
    const __m256i difference{_mm256_sub_epi64(a, b)};
    const __m256i mask_lt{avx2::cmplt_epu64(a, b)};
    return _mm256_add_epi64(difference, _mm256_and_si256(mask_lt, two_N_vec));
  }

  static __m256i reduce_mod_N(const __m256i c) noexcept {
    return avx2::modular::reduce_once<N>(c);
  }

  /* Shoup product with 0 <= t < 2N, returning [0, 2N). */
  static __m256i multiply(const __m256i t, const __m256i w,
                          const __m256i wp) noexcept {
    const __m256i q{avx2::mulhi_epu64(t, wp)};
    return _mm256_sub_epi64(avx2::mullo_epu64(t, w), multiply_low_N(q));
  }

  /*
   * Product of two terms with one quotient estimate. The carry from the low
   * words of the precomputed products is omitted, so the residual is in
   * [0, 3N) and one conditional subtraction restores [0, 2N).
   */
  static __m256i multiply_extended(const __m256i t1, const __m256i t2,
                                   const __m256i w1, const __m256i wp1,
                                   const __m256i w2,
                                   const __m256i wp2) noexcept {
    const __m256i q{_mm256_add_epi64(avx2::mulhi_epu64(t1, wp1),
                                     avx2::mulhi_epu64(t2, wp2))};
    const __m256i c{_mm256_sub_epi64(
        _mm256_add_epi64(avx2::mullo_epu64(t1, w1), avx2::mullo_epu64(t2, w2)),
        multiply_low_N(q))};
    const __m256i two_N_vec{avx2::set1(two_N)};
    const __m256i mask_lt{avx2::cmplt_epu64(c, two_N_vec)};
    return _mm256_sub_epi64(c, _mm256_andnot_si256(mask_lt, two_N_vec));
  }
};

} // namespace sventt

#endif /* SVENTT_MODMUL_AVX2_EXTENDED_HARVEY_64_HPP_INCLUDED */

// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2025 Yukimasa Sugizaki

#ifndef SVENTT_MODMUL_AVX512_EXTENDED_HARVEY_64_HPP_INCLUDED
#define SVENTT_MODMUL_AVX512_EXTENDED_HARVEY_64_HPP_INCLUDED

#include <bit>
#include <cstdint>

#include "sventt/common/avx512.hpp"

namespace sventt {

/*
 * Extended Harvey arithmetic with redundant representatives in [0, 2N).
 * The bounds require N < 2^64 / 4, i.e. bit_width(N) <= 62.
 */
template <class modulus_type_> class ExtendedHarvey64AVX512 {

public:
  using modulus_type = modulus_type_;

private:
  static constexpr std::uint64_t N{modulus_type::get_modulus()};
  static constexpr std::uint64_t two_N{N * 2};

  static_assert(N % 2 == 1);
  static_assert(std::bit_width(N) <= 62);

public:
  static std::uint64_t precompute(const std::uint64_t b) noexcept {
    return static_cast<std::uint64_t>(
        (static_cast<unsigned __int128>(b) << 64) / N);
  }

  /* Vector setup is not on the hot path of the layers. */
  static __m512i precompute(const __m512i b) noexcept {
    alignas(64) std::uint64_t values[8];
    avx512::store(values, b);
    for (std::uint64_t &value : values) {
      value = precompute(value);
    }
    return avx512::load(values);
  }

  static __m512i add_mod_2N(const __m512i a, const __m512i b) noexcept {
    const __m512i two_N_vec{avx512::set1(two_N)};
    const __m512i sum{_mm512_add_epi64(a, b)};
    return _mm512_min_epu64(sum, _mm512_sub_epi64(sum, two_N_vec));
  }

  static __m512i subtract_mod_2N(const __m512i a, const __m512i b) noexcept {
    const __m512i two_N_vec{avx512::set1(two_N)};
    const __m512i difference{_mm512_sub_epi64(a, b)};
    return _mm512_min_epu64(difference,
                            _mm512_add_epi64(difference, two_N_vec));
  }

  static __m512i reduce_mod_N(const __m512i c) noexcept {
    return _mm512_min_epu64(c, _mm512_sub_epi64(c, avx512::set1(N)));
  }

  /* Shoup product with 0 <= t < 2N, returning [0, 2N). */
  static __m512i multiply(const __m512i t, const __m512i w,
                          const __m512i wp) noexcept {
    const __m512i N_vec{avx512::set1(N)};
    const __m512i q{avx512::mulhi_epu64(t, wp)};
    return _mm512_sub_epi64(avx512::mullo_epu64(t, w),
                            avx512::mullo_epu64(q, N_vec));
  }

  /*
   * Product of two terms with one quotient estimate. The carry from the low
   * words of the precomputed products is omitted, so the residual is in
   * [0, 3N) and one conditional subtraction restores [0, 2N).
   */
  static __m512i multiply_extended(const __m512i t1, const __m512i t2,
                                   const __m512i w1, const __m512i wp1,
                                   const __m512i w2,
                                   const __m512i wp2) noexcept {
    const __m512i N_vec{avx512::set1(N)};
    const __m512i two_N_vec{avx512::set1(two_N)};
    const __m512i q{_mm512_add_epi64(avx512::mulhi_epu64(t1, wp1),
                                     avx512::mulhi_epu64(t2, wp2))};
    const __m512i c{
        _mm512_sub_epi64(_mm512_add_epi64(avx512::mullo_epu64(t1, w1),
                                          avx512::mullo_epu64(t2, w2)),
                         avx512::mullo_epu64(q, N_vec))};
    return _mm512_min_epu64(c, _mm512_sub_epi64(c, two_N_vec));
  }
};

} // namespace sventt

#endif /* SVENTT_MODMUL_AVX512_EXTENDED_HARVEY_64_HPP_INCLUDED */

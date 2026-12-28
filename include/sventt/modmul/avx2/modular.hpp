// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2025 Yukimasa Sugizaki

#ifndef SVENTT_MODMUL_AVX2_MODULAR_HPP_INCLUDED
#define SVENTT_MODMUL_AVX2_MODULAR_HPP_INCLUDED

#include <bit>
#include <cstdint>

#include "sventt/common/avx2.hpp"

namespace sventt {
namespace avx2 {
namespace modular {

template <std::uint64_t modulus>
inline __m256i subtract(const __m256i a, const __m256i b) noexcept {
  const __m256i N{set1(modulus)};
  const __m256i c{_mm256_sub_epi64(a, b)};
  if constexpr (std::bit_width(modulus) <= 63) {
    const __m256i mask{_mm256_cmpgt_epi64(_mm256_setzero_si256(), c)};
    return _mm256_add_epi64(c, _mm256_and_si256(mask, N));
  } else {
    const __m256i mask{cmplt_epu64(a, b)};
    return mask_add_epi64(c, mask, N);
  }
}

/* Reduce a value known to be less than twice the modulus. */
template <std::uint64_t modulus>
inline __m256i reduce_once(const __m256i c) noexcept {
  const __m256i N{set1(modulus)};
  if constexpr (std::bit_width(modulus) <= 62) {
    const __m256i mask{_mm256_cmpgt_epi64(c, set1(modulus - UINT64_C(1)))};
    return _mm256_sub_epi64(c, _mm256_and_si256(mask, N));
  } else {
    const __m256i t{_mm256_sub_epi64(c, N)};
    const __m256i mask{_mm256_cmpgt_epi64(_mm256_setzero_si256(), t)};
    return _mm256_add_epi64(t, _mm256_and_si256(mask, N));
  }
}

/*
 * Montgomery multiplication for a modulus congruent to one modulo 2^32.
 * Inputs are bounded by twice the modulus for bit widths up to 62 and by
 * the modulus for 63-bit moduli.
 */
template <std::uint64_t modulus>
inline __m256i multiply_montgomery_low_word_one(const __m256i a,
                                                const __m256i b) noexcept {
  static_assert((modulus & UINT64_C(0xffff'ffff)) == 1);
  static_assert(std::bit_width(modulus) <= 63);

  const __m256i N{set1(modulus)};
  const __m256i N1{set1(modulus >> 32)};
  const __m256i a1{_mm256_srli_epi64(a, 32)};
  const __m256i b1{_mm256_srli_epi64(b, 32)};
  const __m256i a0b0{mul_epu32(a, b)};
  const __m256i a1b0{mul_epu32(a1, b)};
  const __m256i a0b1{mul_epu32(a, b1)};
  const __m256i a1b1{mul_epu32(a1, b1)};

  __m256i c{_mm256_sub_epi64(
      _mm256_add_epi64(_mm256_add_epi64(_mm256_srli_epi64(a0b0, 32), N), a0b1),
      mul_epu32(a0b0, N1))};
  if constexpr (std::bit_width(modulus) >= 63) {
    c = reduce_once<modulus>(c);
  }
  c = _mm256_add_epi64(c, a1b0);
  c = _mm256_add_epi64(_mm256_add_epi64(_mm256_srli_epi64(c, 32), N),
                       _mm256_sub_epi64(a1b1, mul_epu32(c, N1)));
  return reduce_once<modulus>(c);
}

template <std::uint64_t modulus>
inline __m256i add(const __m256i a, const __m256i b) noexcept {
  if constexpr (std::bit_width(modulus) <= 63) {
    return reduce_once<modulus>(_mm256_add_epi64(a, b));
  } else {
    const __m256i N{set1(modulus)};
    return subtract<modulus>(a, _mm256_sub_epi64(N, b));
  }
}

} // namespace modular
} // namespace avx2
} // namespace sventt

#endif /* SVENTT_MODMUL_AVX2_MODULAR_HPP_INCLUDED */

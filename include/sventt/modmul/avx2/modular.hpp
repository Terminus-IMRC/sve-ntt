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

// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2025 Yukimasa Sugizaki

#ifndef SVENTT_MODMUL_AVX512_MODULAR_HPP_INCLUDED
#define SVENTT_MODMUL_AVX512_MODULAR_HPP_INCLUDED

#include <bit>
#include <cstdint>

#include "sventt/common/avx512.hpp"

namespace sventt {
namespace avx512 {
namespace modular {

template <std::uint64_t modulus>
inline __m512i subtract(const __m512i a, const __m512i b) noexcept {
  const __m512i N{set1(modulus)};
  const __m512i c{_mm512_sub_epi64(a, b)};
  if constexpr (std::bit_width(modulus) <= 63) {
    return _mm512_min_epu64(c, _mm512_add_epi64(c, N));
  } else {
    const __mmask8 mask{_mm512_cmplt_epu64_mask(a, b)};
    return _mm512_mask_add_epi64(c, mask, c, N);
  }
}

template <std::uint64_t modulus>
inline __m512i add(const __m512i a, const __m512i b) noexcept {
  const __m512i N{set1(modulus)};
  if constexpr (std::bit_width(modulus) <= 63) {
    const __m512i c{_mm512_add_epi64(a, b)};
    return _mm512_min_epu64(c, _mm512_sub_epi64(c, N));
  } else {
    return subtract<modulus>(a, _mm512_sub_epi64(N, b));
  }
}

} // namespace modular
} // namespace avx512
} // namespace sventt

#endif /* SVENTT_MODMUL_AVX512_MODULAR_HPP_INCLUDED */

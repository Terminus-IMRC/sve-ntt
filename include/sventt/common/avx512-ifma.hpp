// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2026 Yukimasa Sugizaki

#ifndef SVENTT_COMMON_AVX512_IFMA_HPP_INCLUDED
#define SVENTT_COMMON_AVX512_IFMA_HPP_INCLUDED

#include <cstdint>

#include <immintrin.h>

#include "sventt/common/avx512.hpp"

namespace sventt {
namespace avx512 {

inline constexpr int ifma_bits{52};
inline constexpr std::uint64_t ifma_modulus_limit{UINT64_C(1) << ifma_bits};
inline constexpr std::uint64_t ifma_mask{ifma_modulus_limit - 1};

inline __m512i madd52lo(const __m512i addend, const __m512i a,
                        const __m512i b) noexcept {
  return _mm512_madd52lo_epu64(addend, a, b);
}

inline __m512i madd52hi(const __m512i addend, const __m512i a,
                        const __m512i b) noexcept {
  return _mm512_madd52hi_epu64(addend, a, b);
}

inline __m512i madd52lo_zero(const __m512i a, const __m512i b) noexcept {
  return madd52lo(_mm512_setzero_si512(), a, b);
}

inline __m512i madd52hi_zero(const __m512i a, const __m512i b) noexcept {
  return madd52hi(_mm512_setzero_si512(), a, b);
}

/*
 * Low 64 bits of a 64-by-64-bit product of operands below 2^52. AVX-512DQ
 * provides a single vpmullq; otherwise two IFMA operations and a shift
 * assemble the low word more compactly than the generic vpmuludq sequence.
 */
inline __m512i low_product52(const __m512i a, const __m512i b) noexcept {
#if defined(__AVX512DQ__)
  return _mm512_mullox_epi64(a, b);
#else
  const __m512i lo{madd52lo_zero(a, b)};
  const __m512i hi{madd52hi_zero(a, b)};
  return _mm512_add_epi64(lo, _mm512_slli_epi64(hi, ifma_bits));
#endif
}

} // namespace avx512
} // namespace sventt

#endif /* SVENTT_COMMON_AVX512_IFMA_HPP_INCLUDED */

// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2026 Yukimasa Sugizaki

#ifndef SVENTT_MODMUL_AVX512_EXTENDED_HARVEY_64_IFMA_HPP_INCLUDED
#define SVENTT_MODMUL_AVX512_EXTENDED_HARVEY_64_IFMA_HPP_INCLUDED

#include <bit>
#include <cstdint>

#include <immintrin.h>

#include "sventt/common/avx512-ifma.hpp"
#include "sventt/common/avx512.hpp"
#include "sventt/modmul/avx512/fixed-point-64-ifma.hpp"

namespace sventt {

/*
 * Extended Harvey arithmetic with redundant representatives in [0, 2N), using
 * 52-bit Shoup precomputation. The 52-bit IFMA operand range requires
 * 2N < 2^52, so the modulus must have bit width at most 51. The combined
 * product estimate q < 4N requires N < 2^50 to stay below 2^52 on the
 * non-AVX-512DQ path; AVX-512DQ handles the full 64-bit q directly.
 */
template <class modulus_type_> class ExtendedHarvey64AVX512IFMA {

public:
  using modulus_type = modulus_type_;

private:
  static constexpr std::uint64_t N{modulus_type::get_modulus()};
  static constexpr std::uint64_t two_N{N * 2};

  static_assert(N % 2 == 1);
  static_assert(std::bit_width(N) <= 51,
                "Extended Harvey with AVX-512 IFMA requires N < 2^51");

public:
  static std::uint64_t precompute(const std::uint64_t b) noexcept {
    return static_cast<std::uint64_t>(
        (static_cast<unsigned __int128>(b) << avx512::ifma_bits) / N);
  }

  static __m512i precompute(const __m512i b) noexcept {
    return FixedPoint64AVX512IFMA<modulus_type>::precompute(b);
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
    const __m512i q{avx512::madd52hi_zero(t, wp)};
    const __m512i tw{avx512::low_product52(t, w)};
    const __m512i qN{avx512::low_product52(q, N_vec)};
    return _mm512_sub_epi64(tw, qN);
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
    const __m512i q{_mm512_add_epi64(avx512::madd52hi_zero(t1, wp1),
                                     avx512::madd52hi_zero(t2, wp2))};
    const __m512i terms{_mm512_add_epi64(avx512::low_product52(t1, w1),
                                         avx512::low_product52(t2, w2))};
#if defined(__AVX512DQ__)
    const __m512i qN{_mm512_mullox_epi64(q, N_vec)};
#else
    __m512i qN;
    if constexpr (std::bit_width(N) <= 50) {
      qN = avx512::low_product52(q, N_vec);
    } else {
      qN = avx512::mullo_epu64(q, N_vec);
    }
#endif
    const __m512i c{_mm512_sub_epi64(terms, qN)};
    return _mm512_min_epu64(c, _mm512_sub_epi64(c, two_N_vec));
  }
};

} // namespace sventt

#endif /* SVENTT_MODMUL_AVX512_EXTENDED_HARVEY_64_IFMA_HPP_INCLUDED */

// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2025 Yukimasa Sugizaki

#ifndef SVENTT_MODMUL_AVX2_P_ADIC_INTERLEAVE_64_HPP_INCLUDED
#define SVENTT_MODMUL_AVX2_P_ADIC_INTERLEAVE_64_HPP_INCLUDED

#include <bit>
#include <cstdint>

#include "sventt/common/avx2.hpp"
#include "sventt/modmul/avx2/modular.hpp"

namespace sventt {

template <class modulus_type_> class PAdicInterleave64AVX2 {

public:
  using modulus_type = modulus_type_;

private:
  static constexpr std::uint64_t N{modulus_type::get_modulus()};
  static constexpr std::uint64_t R_mod_N{static_cast<std::uint64_t>(
      (static_cast<unsigned __int128>(UINT64_C(1)) << 64) % N)};
  static constexpr std::uint64_t R2_mod_N{
      modulus_type::multiply(R_mod_N, R_mod_N)};

  static_assert(N % 2 == 1);
  static_assert(N % (UINT64_C(1) << 32) == 1);
  static_assert(std::bit_width(N) <= 63);

public:
  static constexpr std::uint64_t to_montgomery(const std::uint64_t b) {
    return modulus_type::multiply(b, -N);
  }

  static constexpr std::uint64_t from_montgomery(const std::uint64_t b) {
    return modulus_type::multiply(b, modulus_type::invert(-N));
  }

  static __m256i to_montgomery(const __m256i b) noexcept {
    return multiply(b, avx2::set1(R2_mod_N));
  }

  static __m256i from_montgomery(const __m256i b) noexcept {
    return multiply(b, avx2::set1(1));
  }

  static std::uint64_t precompute(const std::uint64_t b) noexcept { return b; }

  template <bool do_correction = true>
  static __m256i precompute(const __m256i b) noexcept {
    (void)do_correction;
    return b;
  }

  static __m256i add(const __m256i a, const __m256i b) noexcept {
    return avx2::modular::add<N>(a, b);
  }

  static __m256i subtract(const __m256i a, const __m256i b) noexcept {
    return avx2::modular::subtract<N>(a, b);
  }

  static __m256i multiply(const __m256i a, const __m256i b) noexcept {
    const __m256i Nvec{avx2::set1(N)};
    const __m256i N1{_mm256_srli_epi64(Nvec, 32)};
    const __m256i a1{_mm256_srli_epi64(a, 32)};
    const __m256i b1{_mm256_srli_epi64(b, 32)};
    const __m256i a0b0{avx2::mul_epu32(a, b)};
    const __m256i a1b0{avx2::mul_epu32(a1, b)};
    const __m256i a0b1{avx2::mul_epu32(a, b1)};
    const __m256i a1b1{avx2::mul_epu32(a1, b1)};

    __m256i c{_mm256_sub_epi64(
        _mm256_add_epi64(_mm256_add_epi64(_mm256_srli_epi64(a0b0, 32), Nvec),
                         a0b1),
        avx2::mul_epu32(a0b0, N1))};
    if constexpr (std::bit_width(N) >= 63) {
      c = avx2::min_epu64(c, _mm256_sub_epi64(c, Nvec));
    }
    c = _mm256_add_epi64(c, a1b0);
    c = _mm256_add_epi64(_mm256_add_epi64(_mm256_srli_epi64(c, 32), Nvec),
                         _mm256_sub_epi64(a1b1, avx2::mul_epu32(c, N1)));
    c = avx2::min_epu64(c, _mm256_sub_epi64(c, Nvec));
    return c;
  }

  static __m256i multiply(const __m256i a, const __m256i b,
                          const __m256i) noexcept {
    return multiply(a, b);
  }

  static __m256i multiply_normalize(const __m256i a, const __m256i b) noexcept {
    return multiply(a, b);
  }

  static __m256i multiply_normalize(const __m256i a, const __m256i b,
                                    const __m256i bp) noexcept {
    return multiply(a, b, bp);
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

#endif /* SVENTT_MODMUL_AVX2_P_ADIC_INTERLEAVE_64_HPP_INCLUDED */

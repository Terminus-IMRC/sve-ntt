// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2025 Yukimasa Sugizaki

#ifndef SVENTT_MODMUL_AVX2_P_ADIC_INTERLEAVE_64_HPP_INCLUDED
#define SVENTT_MODMUL_AVX2_P_ADIC_INTERLEAVE_64_HPP_INCLUDED

#include <bit>
#include <cstdint>

#include "sventt/common/avx2.hpp"
#include "sventt/modmul/avx2/modular.hpp"
#include "sventt/options.hpp"

namespace sventt {

template <class modulus_type_> class MontgomeryFriendlyPAdicInterleave64AVX2 {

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

  static std::uint64_t reconstruct(const std::uint64_t bp) noexcept {
    return bp;
  }

  template <PrecomputeMode = PrecomputeMode::exact>
  static __m256i precompute(const __m256i b) noexcept {
    return b;
  }

  static __m256i reconstruct(const __m256i bp) noexcept { return bp; }

  static __m256i add(const __m256i a, const __m256i b) noexcept {
    return avx2::modular::add<N>(a, b);
  }

  static __m256i subtract(const __m256i a, const __m256i b) noexcept {
    return avx2::modular::subtract<N>(a, b);
  }

  static __m256i multiply(const __m256i a, const __m256i b) noexcept {
    return avx2::modular::multiply_montgomery_low_word_one<N>(a, b);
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
    __m256i y1;
    if constexpr (std::bit_width(N) <= 62) {
      const __m256i Nvec{avx2::set1(N)};
      y1 = _mm256_sub_epi64(_mm256_add_epi64(x0, Nvec), x1);
    } else {
      y1 = subtract(x0, x1);
    }
    y1 = multiply_normalize(y1, w, wp);
    x0 = y0;
    x1 = y1;
  }

  static void butterfly_forward(__m256i &x0, __m256i &x1, const __m256i w0,
                                const __m256i w0p, const __m256i w1,
                                const __m256i w1p) noexcept {
    __m256i y0, y1;
    if constexpr (std::bit_width(N) <= 62) {
      const __m256i Nvec{avx2::set1(N)};
      y0 = _mm256_add_epi64(x0, x1);
      y1 = _mm256_sub_epi64(_mm256_add_epi64(x0, Nvec), x1);
    } else {
      y0 = add(x0, x1);
      y1 = subtract(x0, x1);
    }
    y0 = multiply_normalize(y0, w0, w0p);
    y1 = multiply_normalize(y1, w1, w1p);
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

template <class modulus_type_>
using PAdicInterleave64AVX2 =
    MontgomeryFriendlyPAdicInterleave64AVX2<modulus_type_>;

} // namespace sventt

#endif /* SVENTT_MODMUL_AVX2_P_ADIC_INTERLEAVE_64_HPP_INCLUDED */

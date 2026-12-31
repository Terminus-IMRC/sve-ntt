// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2025 Yukimasa Sugizaki

#ifndef SVENTT_MODMUL_AVX512_P_ADIC_INTERLEAVE_64_HPP_INCLUDED
#define SVENTT_MODMUL_AVX512_P_ADIC_INTERLEAVE_64_HPP_INCLUDED

#include <bit>
#include <cstdint>

#include "sventt/common/avx512.hpp"
#include "sventt/modmul/avx512/modular.hpp"
#include "sventt/options.hpp"

namespace sventt {

template <class modulus_type_> class PAdicInterleave64AVX512 {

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

  static __m512i to_montgomery(const __m512i b) noexcept {
    return multiply(b, avx512::set1(R2_mod_N));
  }

  static __m512i from_montgomery(const __m512i b) noexcept {
    return multiply(b, avx512::set1(1));
  }

  static std::uint64_t precompute(const std::uint64_t b) noexcept { return b; }

  static std::uint64_t reconstruct(const std::uint64_t bp) noexcept {
    return bp;
  }

  template <PrecomputeMode = PrecomputeMode::exact>
  static __m512i precompute(const __m512i b) noexcept {
    return b;
  }

  static __m512i reconstruct(const __m512i bp) noexcept { return bp; }

  static __m512i add(const __m512i a, const __m512i b) noexcept {
    return avx512::modular::add<N>(a, b);
  }

  static __m512i subtract(const __m512i a, const __m512i b) noexcept {
    return avx512::modular::subtract<N>(a, b);
  }

  static __m512i multiply(const __m512i a, const __m512i b) noexcept {
    const __m512i Nvec{avx512::set1(N)};
    const __m512i N1{_mm512_srli_epi64(Nvec, 32)};
    const __m512i a1{_mm512_srli_epi64(a, 32)};
    const __m512i b1{_mm512_srli_epi64(b, 32)};
    const __m512i a0b0{avx512::mul_epu32(a, b)};
    const __m512i a1b0{avx512::mul_epu32(a1, b)};
    const __m512i a0b1{avx512::mul_epu32(a, b1)};
    const __m512i a1b1{avx512::mul_epu32(a1, b1)};

    __m512i c{_mm512_sub_epi64(
        _mm512_add_epi64(_mm512_add_epi64(_mm512_srli_epi64(a0b0, 32), Nvec),
                         a0b1),
        avx512::mul_epu32(a0b0, N1))};
    if constexpr (std::bit_width(N) >= 63) {
      c = _mm512_min_epu64(c, _mm512_sub_epi64(c, Nvec));
    }
    c = _mm512_add_epi64(c, a1b0);
    c = _mm512_add_epi64(_mm512_add_epi64(_mm512_srli_epi64(c, 32), Nvec),
                         _mm512_sub_epi64(a1b1, avx512::mul_epu32(c, N1)));
    c = _mm512_min_epu64(c, _mm512_sub_epi64(c, Nvec));
    return c;
  }

  static __m512i multiply(const __m512i a, const __m512i b,
                          const __m512i) noexcept {
    return multiply(a, b);
  }

  static __m512i multiply_normalize(const __m512i a, const __m512i b) noexcept {
    return multiply(a, b);
  }

  static __m512i multiply_normalize(const __m512i a, const __m512i b,
                                    const __m512i bp) noexcept {
    return multiply(a, b, bp);
  }

  static void butterfly_forward(__m512i &x0, __m512i &x1) noexcept {
    const __m512i y0{add(x0, x1)};
    const __m512i y1{subtract(x0, x1)};
    x0 = y0;
    x1 = y1;
  }

  static void butterfly_forward(__m512i &x0, __m512i &x1, const __m512i w,
                                const __m512i wp) noexcept {
    const __m512i y0{add(x0, x1)};
    const __m512i y1{multiply_normalize(subtract(x0, x1), w, wp)};
    x0 = y0;
    x1 = y1;
  }

  static void butterfly_forward(__m512i &x0, __m512i &x1, const __m512i w0,
                                const __m512i w0p, const __m512i w1,
                                const __m512i w1p) noexcept {
    const __m512i y0{multiply_normalize(add(x0, x1), w0, w0p)};
    const __m512i y1{multiply_normalize(subtract(x0, x1), w1, w1p)};
    x0 = y0;
    x1 = y1;
  }

  static void butterfly_inverse(__m512i &x0, __m512i &x1) noexcept {
    butterfly_forward(x0, x1);
  }

  static void butterfly_inverse(__m512i &x0, __m512i &x1, const __m512i w,
                                const __m512i wp) noexcept {
    x1 = multiply_normalize(x1, w, wp);
    butterfly_inverse(x0, x1);
  }
};

} // namespace sventt

#endif /* SVENTT_MODMUL_AVX512_P_ADIC_INTERLEAVE_64_HPP_INCLUDED */

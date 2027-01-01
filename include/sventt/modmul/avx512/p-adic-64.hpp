// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2025 Yukimasa Sugizaki

#ifndef SVENTT_MODMUL_AVX512_P_ADIC_64_HPP_INCLUDED
#define SVENTT_MODMUL_AVX512_P_ADIC_64_HPP_INCLUDED

#include <bit>
#include <cstdint>

#include "sventt/common/avx512.hpp"
#include "sventt/modmul/avx512/modular.hpp"
#include "sventt/options.hpp"

namespace sventt {

template <class modulus_type_> class PAdic64AVX512 {

public:
  using modulus_type = modulus_type_;

  static constexpr std::uint64_t to_montgomery(const std::uint64_t b) {
    constexpr std::uint64_t N{modulus_type::get_modulus()};
    return modulus_type::multiply(b, -N);
  }

  static constexpr std::uint64_t from_montgomery(const std::uint64_t b) {
    constexpr std::uint64_t N{modulus_type::get_modulus()};
    return modulus_type::multiply(b, modulus_type::invert(-N));
  }

  static __m512i to_montgomery(const __m512i b) noexcept {
    constexpr std::uint64_t R_mod_N{static_cast<std::uint64_t>(
        (static_cast<unsigned __int128>(UINT64_C(1)) << 64) %
        modulus_type::get_modulus())};
    constexpr std::uint64_t R2_mod_N{modulus_type::multiply(R_mod_N, R_mod_N)};
    const __m512i R2{avx512::set1(R2_mod_N)};
    return multiply_normalize(b, R2, precompute(R2));
  }

  /* Returns N if b is zero, but it does not seem to be problematic. */
  static __m512i from_montgomery(const __m512i b) noexcept {
    constexpr std::uint64_t N{modulus_type::get_modulus()};
    constexpr std::uint64_t N_inv{modulus_type::get_montgomery_inverse()};
    const __m512i Nvec{avx512::set1(N)};

    const __m512i q{avx512::mullo_epu64(b, avx512::set1(N_inv))};
    const __m512i qN1{avx512::mulhi_epu64(q, Nvec)};
    return _mm512_sub_epi64(Nvec, qN1);
  }

  static __m512i add(const __m512i a, const __m512i b) noexcept {
    constexpr std::uint64_t N{modulus_type::get_modulus()};
    return avx512::modular::add<N>(a, b);
  }

  static __m512i subtract(const __m512i a, const __m512i b) noexcept {
    constexpr std::uint64_t N{modulus_type::get_modulus()};
    return avx512::modular::subtract<N>(a, b);
  }

  static std::uint64_t precompute(const std::uint64_t b) noexcept {
    constexpr std::uint64_t N_inv{modulus_type::get_montgomery_inverse()};
    return b * N_inv;
  }

  static std::uint64_t reconstruct(const std::uint64_t bp) noexcept {
    constexpr std::uint64_t N{modulus_type::get_modulus()};
    return bp * N;
  }

  template <PrecomputeMode = PrecomputeMode::exact>
  static __m512i precompute(const __m512i b) noexcept {
    constexpr std::uint64_t N_inv{modulus_type::get_montgomery_inverse()};
    return avx512::mullo_epu64(b, avx512::set1(N_inv));
  }

  static __m512i reconstruct(const __m512i bp) noexcept {
    constexpr std::uint64_t N{modulus_type::get_modulus()};
    return avx512::mullo_epu64(bp, avx512::set1(N));
  }

  static __m512i multiply(const __m512i a, const __m512i b) noexcept {
    return multiply(a, b, precompute(b));
  }

  static __m512i multiply(const __m512i a, const __m512i b,
                          const __m512i bp) noexcept {
    constexpr std::uint64_t N{modulus_type::get_modulus()};
    const __m512i Nvec{avx512::set1(N)};
    const __m512i q{avx512::mullo_epu64(a, bp)};
    const __m512i ab1{avx512::mulhi_epu64(a, b)};
    const __m512i qN1{avx512::mulhi_epu64(q, Nvec)};
    if constexpr (std::bit_width(N) <= 63) {
      return _mm512_sub_epi64(_mm512_add_epi64(ab1, Nvec), qN1);
    } else {
      return avx512::modular::subtract<N>(ab1, qN1);
    }
  }

  static __m512i multiply_normalize(const __m512i a, const __m512i b) noexcept {
    return multiply_normalize(a, b, precompute(b));
  }

  static __m512i multiply_normalize(const __m512i a, const __m512i b,
                                    const __m512i bp) noexcept {
    constexpr std::uint64_t N{modulus_type::get_modulus()};
    const __m512i Nvec{avx512::set1(N)};
    const __m512i q{avx512::mullo_epu64(a, bp)};
    const __m512i ab1{avx512::mulhi_epu64(a, b)};
    const __m512i qN1{avx512::mulhi_epu64(q, Nvec)};
    return avx512::modular::subtract<N>(ab1, qN1);
  }

  static void butterfly_forward(__m512i &x0, __m512i &x1) noexcept {
    constexpr std::uint64_t N{modulus_type::get_modulus()};

    const __m512i y0{avx512::modular::add<N>(x0, x1)};
    const __m512i y1{avx512::modular::subtract<N>(x0, x1)};
    x0 = y0;
    x1 = y1;
  }

  static void butterfly_forward(__m512i &x0, __m512i &x1, const __m512i w,
                                const __m512i wp) noexcept {
    constexpr std::uint64_t N{modulus_type::get_modulus()};

    const __m512i y0{avx512::modular::add<N>(x0, x1)};

    __m512i y1;
    if constexpr (std::bit_width(N) <= 63) {
      const __m512i Nvec{avx512::set1(N)};
      y1 = _mm512_sub_epi64(_mm512_add_epi64(x0, Nvec), x1);
    } else {
      y1 = avx512::modular::subtract<N>(x0, x1);
    }

    y1 = multiply_normalize(y1, w, wp);

    x0 = y0;
    x1 = y1;
  }

  static void butterfly_forward(__m512i &x0, __m512i &x1, const __m512i w0,
                                const __m512i w0p, const __m512i w1,
                                const __m512i w1p) noexcept {
    constexpr std::uint64_t N{modulus_type::get_modulus()};

    __m512i y0;
    if constexpr (std::bit_width(N) == 64) {
      y0 = avx512::modular::add<N>(x0, x1);
    } else {
      y0 = _mm512_add_epi64(x0, x1);
    }
    y0 = multiply_normalize(y0, w0, w0p);

    __m512i y1;
    if constexpr (std::bit_width(N) <= 63) {
      const __m512i Nvec{avx512::set1(N)};
      y1 = _mm512_sub_epi64(_mm512_add_epi64(x0, Nvec), x1);
    } else {
      y1 = avx512::modular::subtract<N>(x0, x1);
    }
    y1 = multiply_normalize(y1, w1, w1p);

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

#endif /* SVENTT_MODMUL_AVX512_P_ADIC_64_HPP_INCLUDED */

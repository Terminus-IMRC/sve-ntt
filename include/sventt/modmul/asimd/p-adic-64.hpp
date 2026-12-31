// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2025 Yukimasa Sugizaki

#ifndef SVENTT_MODMUL_ASIMD_P_ADIC_64_HPP_INCLUDED
#define SVENTT_MODMUL_ASIMD_P_ADIC_64_HPP_INCLUDED

#include <bit>
#include <cstdint>

#include "sventt/common/asimd.hpp"
#include "sventt/modmul/asimd/modular.hpp"
#include "sventt/options.hpp"

namespace sventt {

template <class modulus_type_> class PAdic64ASIMD {

  /*
   * The interleaved reduction needs four times the modulus to fit in 64
   * bits to avoid losing a carry from an intermediate sum.
   */
  static constexpr bool use_interleaved_reduction{
      modulus_type_::get_modulus() % (UINT64_C(1) << 32) == 1 &&
      std::bit_width(modulus_type_::get_modulus()) <= 62};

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

  static uint64x2_t to_montgomery(const uint64x2_t b) noexcept {
    constexpr std::uint64_t R_mod_N{static_cast<std::uint64_t>(
        (static_cast<unsigned __int128>(UINT64_C(1)) << 64) %
        modulus_type::get_modulus())};
    constexpr std::uint64_t R2_mod_N{modulus_type::multiply(R_mod_N, R_mod_N)};
    const uint64x2_t R2{asimd::set1(R2_mod_N)};
    return multiply_normalize(b, R2, precompute(R2));
  }

  static uint64x2_t from_montgomery(const uint64x2_t b) noexcept {
    constexpr std::uint64_t N{modulus_type::get_modulus()};
    constexpr std::uint64_t N_inv{modulus_type::get_montgomery_inverse()};
    const uint64x2_t Nvec{asimd::set1(N)};

    const uint64x2_t q{asimd::modular::mullo_epu64_const<N_inv>(b)};
    const uint64x2_t qN1{asimd::modular::mulhi_epu64_const<N>(q)};
    return vsubq_u64(Nvec, qN1);
  }

  static uint64x2_t add(const uint64x2_t a, const uint64x2_t b) noexcept {
    constexpr std::uint64_t N{modulus_type::get_modulus()};
    return asimd::modular::add<N>(a, b);
  }

  static uint64x2_t subtract(const uint64x2_t a, const uint64x2_t b) noexcept {
    constexpr std::uint64_t N{modulus_type::get_modulus()};
    return asimd::modular::subtract<N>(a, b);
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
  static uint64x2_t precompute(const uint64x2_t b) noexcept {
    constexpr std::uint64_t N_inv{modulus_type::get_montgomery_inverse()};
    return asimd::modular::mullo_epu64_const<N_inv>(b);
  }

  static uint64x2_t reconstruct(const uint64x2_t bp) noexcept {
    constexpr std::uint64_t N{modulus_type::get_modulus()};
    return asimd::modular::mullo_epu64_const<N>(bp);
  }

  static uint64x2_t multiply(const uint64x2_t a, const uint64x2_t b) noexcept {
    return multiply(a, b, precompute(b));
  }

  static uint64x2_t multiply(const uint64x2_t a, const uint64x2_t b,
                             const uint64x2_t bp) noexcept {
    constexpr std::uint64_t N{modulus_type::get_modulus()};
    const uint64x2_t Nvec{asimd::set1(N)};
    const uint64x2_t q{asimd::mullo_epu64(a, bp)};
    const uint64x2_t ab1{asimd::mulhi_epu64(a, b)};
    const uint64x2_t qN1{asimd::modular::mulhi_epu64_const<N>(q)};
    if constexpr (std::bit_width(N) <= 63) {
      return vsubq_u64(vaddq_u64(ab1, Nvec), qN1);
    } else {
      return asimd::modular::subtract<N>(ab1, qN1);
    }
  }

  static uint64x2_t multiply_normalize(const uint64x2_t a,
                                       const uint64x2_t b) noexcept {
    if constexpr (use_interleaved_reduction) {
      constexpr std::uint64_t N{modulus_type::get_modulus()};
      return asimd::modular::multiply_normalize_low32_one<N>(a, b);
    } else {
      return multiply_normalize(a, b, precompute(b));
    }
  }

  static uint64x2_t multiply_normalize(const uint64x2_t a, const uint64x2_t b,
                                       const uint64x2_t bp) noexcept {
    if constexpr (use_interleaved_reduction) {
      constexpr std::uint64_t N{modulus_type::get_modulus()};
      (void)bp;
      return asimd::modular::multiply_normalize_low32_one<N>(a, b);
    } else {
      constexpr std::uint64_t N{modulus_type::get_modulus()};
      const uint64x2_t q{asimd::mullo_epu64(a, bp)};
      const uint64x2_t ab1{asimd::mulhi_epu64(a, b)};
      const uint64x2_t qN1{asimd::modular::mulhi_epu64_const<N>(q)};
      return asimd::modular::subtract<N>(ab1, qN1);
    }
  }

  static void butterfly_forward(uint64x2_t &x0, uint64x2_t &x1) noexcept {
    constexpr std::uint64_t N{modulus_type::get_modulus()};

    const uint64x2_t y0{asimd::modular::add<N>(x0, x1)};
    const uint64x2_t y1{asimd::modular::subtract<N>(x0, x1)};
    x0 = y0;
    x1 = y1;
  }

  static void butterfly_forward(uint64x2_t &x0, uint64x2_t &x1,
                                const uint64x2_t w,
                                const uint64x2_t wp) noexcept {
    constexpr std::uint64_t N{modulus_type::get_modulus()};

    const uint64x2_t y0{asimd::modular::add<N>(x0, x1)};

    uint64x2_t y1;
    if constexpr (std::bit_width(N) <= 63) {
      const uint64x2_t Nvec{asimd::set1(N)};
      y1 = vsubq_u64(vaddq_u64(x0, Nvec), x1);
    } else {
      y1 = asimd::modular::subtract<N>(x0, x1);
    }

    y1 = multiply_normalize(y1, w, wp);

    x0 = y0;
    x1 = y1;
  }

  static void butterfly_forward(uint64x2_t &x0, uint64x2_t &x1,
                                const uint64x2_t w0, const uint64x2_t w0p,
                                const uint64x2_t w1,
                                const uint64x2_t w1p) noexcept {
    constexpr std::uint64_t N{modulus_type::get_modulus()};

    uint64x2_t y0;
    if constexpr (std::bit_width(N) == 64) {
      y0 = asimd::modular::add<N>(x0, x1);
    } else {
      y0 = vaddq_u64(x0, x1);
    }
    y0 = multiply_normalize(y0, w0, w0p);

    uint64x2_t y1;
    if constexpr (std::bit_width(N) <= 63) {
      const uint64x2_t Nvec{asimd::set1(N)};
      y1 = vsubq_u64(vaddq_u64(x0, Nvec), x1);
    } else {
      y1 = asimd::modular::subtract<N>(x0, x1);
    }
    y1 = multiply_normalize(y1, w1, w1p);

    x0 = y0;
    x1 = y1;
  }

  static void butterfly_inverse(uint64x2_t &x0, uint64x2_t &x1) noexcept {
    butterfly_forward(x0, x1);
  }

  static void butterfly_inverse(uint64x2_t &x0, uint64x2_t &x1,
                                const uint64x2_t w,
                                const uint64x2_t wp) noexcept {
    x1 = multiply_normalize(x1, w, wp);
    butterfly_inverse(x0, x1);
  }
};

} // namespace sventt

#endif /* SVENTT_MODMUL_ASIMD_P_ADIC_64_HPP_INCLUDED */

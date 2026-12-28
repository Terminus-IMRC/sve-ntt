// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2025 Yukimasa Sugizaki

#ifndef SVENTT_MODMUL_ASIMD_P_ADIC_INTERLEAVE_64_HPP_INCLUDED
#define SVENTT_MODMUL_ASIMD_P_ADIC_INTERLEAVE_64_HPP_INCLUDED

#include <bit>
#include <cstdint>

#include "sventt/common/asimd.hpp"
#include "sventt/modmul/asimd/modular.hpp"

namespace sventt {

template <class modulus_type_> class PAdicInterleave64ASIMD {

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

  static uint64x2_t to_montgomery(const uint64x2_t b) noexcept {
    return multiply(b, asimd::set1(R2_mod_N));
  }

  static uint64x2_t from_montgomery(const uint64x2_t b) noexcept {
    return multiply(b, asimd::set1(1));
  }

  static std::uint64_t precompute(const std::uint64_t b) noexcept { return b; }

  template <bool do_correction = true>
  static uint64x2_t precompute(const uint64x2_t b) noexcept {
    (void)do_correction;
    return b;
  }

  static uint64x2_t add(const uint64x2_t a, const uint64x2_t b) noexcept {
    return asimd::modular::add<N>(a, b);
  }

  static uint64x2_t subtract(const uint64x2_t a, const uint64x2_t b) noexcept {
    return asimd::modular::subtract<N>(a, b);
  }

  static uint64x2_t multiply(const uint64x2_t a, const uint64x2_t b) noexcept {
    const uint64x2_t Nvec{asimd::set1(N)};
    const uint64x2_t N1{vshrq_n_u64(Nvec, 32)};
    const uint64x2_t a1{vshrq_n_u64(a, 32)};
    const uint64x2_t b1{vshrq_n_u64(b, 32)};
    const uint64x2_t a0b0{asimd::mul_epu32(a, b)};
    const uint64x2_t a1b0{asimd::mul_epu32(a1, b)};
    const uint64x2_t a0b1{asimd::mul_epu32(a, b1)};
    const uint64x2_t a1b1{asimd::mul_epu32(a1, b1)};

    uint64x2_t c{
        vsubq_u64(vaddq_u64(vaddq_u64(vshrq_n_u64(a0b0, 32), Nvec), a0b1),
                  asimd::mul_epu32(a0b0, N1))};
    if constexpr (std::bit_width(N) >= 63) {
      c = asimd::min_epu64(c, vsubq_u64(c, Nvec));
    }
    c = vaddq_u64(c, a1b0);
    c = vaddq_u64(vaddq_u64(vshrq_n_u64(c, 32), Nvec),
                  vsubq_u64(a1b1, asimd::mul_epu32(c, N1)));
    c = asimd::min_epu64(c, vsubq_u64(c, Nvec));
    return c;
  }

  static uint64x2_t multiply(const uint64x2_t a, const uint64x2_t b,
                             const uint64x2_t) noexcept {
    return multiply(a, b);
  }

  static uint64x2_t multiply_normalize(const uint64x2_t a,
                                       const uint64x2_t b) noexcept {
    return multiply(a, b);
  }

  static uint64x2_t multiply_normalize(const uint64x2_t a, const uint64x2_t b,
                                       const uint64x2_t bp) noexcept {
    return multiply(a, b, bp);
  }

  static void butterfly_forward(uint64x2_t &x0, uint64x2_t &x1) noexcept {
    const uint64x2_t y0{add(x0, x1)};
    const uint64x2_t y1{subtract(x0, x1)};
    x0 = y0;
    x1 = y1;
  }

  static void butterfly_forward(uint64x2_t &x0, uint64x2_t &x1,
                                const uint64x2_t w,
                                const uint64x2_t wp) noexcept {
    const uint64x2_t y0{add(x0, x1)};
    const uint64x2_t y1{multiply_normalize(subtract(x0, x1), w, wp)};
    x0 = y0;
    x1 = y1;
  }

  static void butterfly_forward(uint64x2_t &x0, uint64x2_t &x1,
                                const uint64x2_t w0, const uint64x2_t w0p,
                                const uint64x2_t w1,
                                const uint64x2_t w1p) noexcept {
    const uint64x2_t y0{multiply_normalize(add(x0, x1), w0, w0p)};
    const uint64x2_t y1{multiply_normalize(subtract(x0, x1), w1, w1p)};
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

#endif /* SVENTT_MODMUL_ASIMD_P_ADIC_INTERLEAVE_64_HPP_INCLUDED */

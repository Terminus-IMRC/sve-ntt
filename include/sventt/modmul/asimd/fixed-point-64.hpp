// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2025 Yukimasa Sugizaki

#ifndef SVENTT_MODMUL_ASIMD_FIXED_POINT_64_HPP_INCLUDED
#define SVENTT_MODMUL_ASIMD_FIXED_POINT_64_HPP_INCLUDED

#include <bit>
#include <cstdint>

#include "sventt/common/asimd.hpp"
#include "sventt/modmul/asimd/modular.hpp"
#include "sventt/options.hpp"

namespace sventt {

template <class modulus_type_> class FixedPoint64ASIMD {

public:
  using modulus_type = modulus_type_;

private:
  static constexpr std::uint64_t N{modulus_type::get_modulus()};
  static constexpr typename modulus_type::shoup_inverse_type N_inv{
      modulus_type::get_shoup_inverse()};

  static constexpr unsigned __int128 get_ninv128(void) noexcept {
    return (static_cast<unsigned __int128>(N_inv.modulus_inverse_hi) << 64) |
           N_inv.modulus_inverse_lo;
  }

  static_assert(N % 2 == 1);
  static_assert(std::bit_width(N) <= 63);

public:
  static constexpr std::uint64_t to_montgomery(const std::uint64_t b) {
    return b;
  }

  static constexpr std::uint64_t from_montgomery(const std::uint64_t b) {
    return b;
  }

  static uint64x2_t to_montgomery(const uint64x2_t b) noexcept { return b; }

  static uint64x2_t from_montgomery(const uint64x2_t b) noexcept { return b; }

  template <PrecomputeMode mode = PrecomputeMode::exact>
  static std::uint64_t precompute(const std::uint64_t b) noexcept {
    const std::uint64_t bp{static_cast<std::uint64_t>(
        static_cast<unsigned __int128>(b) * get_ninv128() >> 64)};
    if constexpr (mode == PrecomputeMode::exact) {
      return bp + ((bp * N + N - 1) >> 63);
    } else {
      return bp;
    }
  }

  template <PrecomputeMode mode = PrecomputeMode::exact>
  static uint64x2_t precompute(const uint64x2_t b) noexcept {
    uint64x2_t bp{vaddq_u64(
        asimd::mulhi_epu64(b, asimd::set1(N_inv.modulus_inverse_lo)),
        asimd::modular::mullo_epu64_const<N_inv.modulus_inverse_hi>(b))};
    if constexpr (mode == PrecomputeMode::exact) {
      const uint64x2_t t{vaddq_u64(asimd::modular::mullo_epu64_const<N>(bp),
                                   asimd::set1(N - 1))};
      bp = vaddq_u64(bp, vshrq_n_u64(t, 63));
    }
    return bp;
  }

  static std::uint64_t reconstruct(const std::uint64_t bp) noexcept {
    const unsigned __int128 product{static_cast<unsigned __int128>(bp) * N};
    return static_cast<std::uint64_t>(product >> 64) +
           (static_cast<std::uint64_t>(product) != 0);
  }

  /*
   * Recover b from the corrected precomputation computed by
   * precompute<PrecomputeMode::exact>. Since N is odd, bp * N is nonzero modulo
   * 2^64 exactly when bp is nonzero.
   */
  static uint64x2_t reconstruct(const uint64x2_t bp) noexcept {
    const uint64x2_t zero{asimd::set1(0)};
    const uint64x2_t one{asimd::set1(1)};
    const uint64x2_t hi{asimd::mulhi_epu64(bp, asimd::set1(N))};
    const uint64x2_t nonzero{vbslq_u64(vceqq_u64(bp, zero), zero, one)};
    return vaddq_u64(hi, nonzero);
  }

  static uint64x2_t add(const uint64x2_t a, const uint64x2_t b) noexcept {
    return asimd::modular::add<N>(a, b);
  }

  static uint64x2_t subtract(const uint64x2_t a, const uint64x2_t b) noexcept {
    return asimd::modular::subtract<N>(a, b);
  }

  template <PrecomputeMode mode = PrecomputeMode::exact>
  static uint64x2_t multiply(const uint64x2_t a, const uint64x2_t b) noexcept {
    return multiply(a, b, precompute<mode>(b));
  }

  static uint64x2_t multiply(const uint64x2_t a, const uint64x2_t b,
                             const uint64x2_t bp) noexcept {
    const uint64x2_t q{asimd::mulhi_epu64(a, bp)};
    const uint64x2_t ab{asimd::mullo_epu64(a, b)};
    return vsubq_u64(ab, asimd::modular::mullo_epu64_const<N>(q));
  }

  static uint64x2_t multiply_normalize(const uint64x2_t a,
                                       const uint64x2_t b) noexcept {
    return multiply_normalize(a, b, precompute(b));
  }

  static uint64x2_t multiply_normalize(const uint64x2_t a, const uint64x2_t b,
                                       const uint64x2_t bp) noexcept {
    const uint64x2_t c{multiply(a, b, bp)};
    const uint64x2_t Nvec{asimd::set1(N)};
    return asimd::min_epu64(c, vsubq_u64(c, Nvec));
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

#endif /* SVENTT_MODMUL_ASIMD_FIXED_POINT_64_HPP_INCLUDED */

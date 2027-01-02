// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2026 Yukimasa Sugizaki

#ifndef SVENTT_MODMUL_ASIMD_BINARY64_HPP_INCLUDED
#define SVENTT_MODMUL_ASIMD_BINARY64_HPP_INCLUDED

#include <cstdint>

#include <arm_neon.h>

#include "sventt/common/asimd.hpp"
#include "sventt/modmul/binary64-common.hpp"

namespace sventt {
namespace asimd {
namespace binary64_detail {

inline float64x2_t as_f64(const uint64x2_t x) noexcept {
  return vreinterpretq_f64_u64(x);
}

inline uint64x2_t as_u64(const float64x2_t x) noexcept {
  return vreinterpretq_u64_f64(x);
}

inline uint64x2_t add(const uint64x2_t a_bits, const uint64x2_t b_bits,
                      const double N_double) noexcept {
  const float64x2_t N{vdupq_n_f64(N_double)};
  const float64x2_t sum{vaddq_f64(as_f64(a_bits), as_f64(b_bits))};
  return as_u64(vbslq_f64(vcgeq_f64(sum, N), vsubq_f64(sum, N), sum));
}

inline uint64x2_t subtract(const uint64x2_t a_bits, const uint64x2_t b_bits,
                           const double N_double) noexcept {
  const float64x2_t N{vdupq_n_f64(N_double)};
  const float64x2_t zero{vdupq_n_f64(0.)};
  const float64x2_t difference{vsubq_f64(as_f64(a_bits), as_f64(b_bits))};
  return as_u64(vbslq_f64(vcltq_f64(difference, zero), vaddq_f64(difference, N),
                          difference));
}

} // namespace binary64_detail
} // namespace asimd

template <class modulus_type_>
class UnsignedBinary64ShoupASIMD
    : public UnsignedBinary64ShoupBase<modulus_type_> {

  using base_type = UnsignedBinary64ShoupBase<modulus_type_>;

  static constexpr double N_double{base_type::N_double};

public:
  using modulus_type = modulus_type_;
  using vector_type = uint64x2_t;

  using base_type::precompute;
  using base_type::reconstruct;

  static uint64x2_t precompute(const uint64x2_t b_bits) noexcept {
    const float64x2_t N{vdupq_n_f64(N_double)};
    return asimd::binary64_detail::as_u64(
        vdivq_f64(asimd::binary64_detail::as_f64(b_bits), N));
  }

  static uint64x2_t reconstruct(const uint64x2_t bp_bits) noexcept {
    const float64x2_t N{vdupq_n_f64(N_double)};
    const float64x2_t half{vdupq_n_f64(0.5)};
    const float64x2_t product{
        vmulq_f64(asimd::binary64_detail::as_f64(bp_bits), N)};
    return asimd::binary64_detail::as_u64(vrndmq_f64(vaddq_f64(product, half)));
  }

  static uint64x2_t add(const uint64x2_t a, const uint64x2_t b) noexcept {
    return asimd::binary64_detail::add(a, b, N_double);
  }

  static uint64x2_t subtract(const uint64x2_t a, const uint64x2_t b) noexcept {
    return asimd::binary64_detail::subtract(a, b, N_double);
  }

  static uint64x2_t multiply(const uint64x2_t a_bits, const uint64x2_t b_bits,
                             const uint64x2_t bp_bits) noexcept {
    const float64x2_t a{asimd::binary64_detail::as_f64(a_bits)};
    const float64x2_t b{asimd::binary64_detail::as_f64(b_bits)};
    const float64x2_t bp{asimd::binary64_detail::as_f64(bp_bits)};
    const float64x2_t N{vdupq_n_f64(N_double)};
    const float64x2_t round{vdupq_n_f64(binary64::rounding_constant)};

    const float64x2_t ab1{vmulq_f64(a, b)};
    const float64x2_t ab0{vfmaq_f64(vnegq_f64(ab1), a, b)};
    const float64x2_t q{vsubq_f64(vfmaq_f64(round, a, bp), round)};
    const float64x2_t c1{vfmsq_f64(ab1, q, N)};
    const float64x2_t c0{vaddq_f64(c1, ab0)};
    return asimd::binary64_detail::as_u64(
        vbslq_f64(vcgeq_f64(c0, N), vsubq_f64(c0, N), c0));
  }

  static uint64x2_t multiply(const uint64x2_t a, const uint64x2_t b) noexcept {
    return multiply(a, b, precompute(b));
  }

  static uint64x2_t multiply_normalize(const uint64x2_t a, const uint64x2_t b,
                                       const uint64x2_t bp) noexcept {
    return multiply(a, b, bp);
  }

  static uint64x2_t multiply_normalize(const uint64x2_t a,
                                       const uint64x2_t b) noexcept {
    return multiply(a, b);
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

template <class modulus_type_>
class UnsignedBinary64MontgomeryASIMD
    : public UnsignedBinary64MontgomeryBase<modulus_type_> {

  using base_type = UnsignedBinary64MontgomeryBase<modulus_type_>;

  static constexpr double N_double{base_type::N_double};
  static constexpr double N_inv_scaled{base_type::N_inv_scaled};

public:
  using modulus_type = modulus_type_;
  using vector_type = uint64x2_t;

  using base_type::precompute;
  using base_type::reconstruct;

  static uint64x2_t precompute(const uint64x2_t b_bits) noexcept {
    const float64x2_t b{asimd::binary64_detail::as_f64(b_bits)};
    const float64x2_t N_inv{vdupq_n_f64(N_inv_scaled)};
    const float64x2_t round{vdupq_n_f64(binary64::rounding_constant)};
    const float64x2_t bp1{vsubq_f64(vfmaq_f64(round, b, N_inv), round)};
    const float64x2_t bp0{vfmaq_f64(vnegq_f64(bp1), b, N_inv)};
    return asimd::binary64_detail::as_u64(bp0);
  }

  static uint64x2_t reconstruct(const uint64x2_t bp_bits) noexcept {
    constexpr double R_double{static_cast<double>(binary64::radix)};
    const float64x2_t bp{asimd::binary64_detail::as_f64(bp_bits)};
    const float64x2_t R{vdupq_n_f64(R_double)};
    const uint64x2_t numerator{vcvtq_u64_f64(vmulq_f64(bp, R))};
    const uint64x2_t N{vdupq_n_u64(base_type::modulus_type::get_modulus())};
    const uint64x2_t product{asimd::mullo_epu64(numerator, N)};
    const uint64x2_t mask{vdupq_n_u64(binary64::radix_mask)};
    return vreinterpretq_u64_f64(vcvtq_f64_u64(vandq_u64(product, mask)));
  }

  static uint64x2_t add(const uint64x2_t a, const uint64x2_t b) noexcept {
    return asimd::binary64_detail::add(a, b, N_double);
  }

  static uint64x2_t subtract(const uint64x2_t a, const uint64x2_t b) noexcept {
    return asimd::binary64_detail::subtract(a, b, N_double);
  }

  static uint64x2_t multiply(const uint64x2_t a_bits, const uint64x2_t b_bits,
                             const uint64x2_t bp_bits) noexcept {
    const float64x2_t a{asimd::binary64_detail::as_f64(a_bits)};
    const float64x2_t b{asimd::binary64_detail::as_f64(b_bits)};
    const float64x2_t bp{asimd::binary64_detail::as_f64(bp_bits)};
    const float64x2_t N{vdupq_n_f64(N_double)};
    const float64x2_t round{vdupq_n_f64(binary64::rounding_constant)};
    const float64x2_t scale{vdupq_n_f64(0x1p-53)};

    const float64x2_t b_scaled{vmulq_f64(b, scale)};
    const float64x2_t ab1{vfmaq_f64(round, a, b_scaled)};
    const float64x2_t abp1{vsubq_f64(vfmaq_f64(round, a, bp), round)};
    const float64x2_t q{vfmaq_f64(vnegq_f64(abp1), a, bp)};
    const float64x2_t qN1{vfmaq_f64(round, q, N)};
    const float64x2_t c{vsubq_f64(ab1, qN1)};
    return asimd::binary64_detail::as_u64(
        vbslq_f64(vcltq_f64(ab1, qN1), vaddq_f64(c, N), c));
  }

  static uint64x2_t multiply(const uint64x2_t a, const uint64x2_t b) noexcept {
    return multiply(a, b, precompute(b));
  }

  static uint64x2_t multiply_normalize(const uint64x2_t a, const uint64x2_t b,
                                       const uint64x2_t bp) noexcept {
    return multiply(a, b, bp);
  }

  static uint64x2_t multiply_normalize(const uint64x2_t a,
                                       const uint64x2_t b) noexcept {
    return multiply(a, b);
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

#endif /* SVENTT_MODMUL_ASIMD_BINARY64_HPP_INCLUDED */

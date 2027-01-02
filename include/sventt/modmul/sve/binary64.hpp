// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2026 Yukimasa Sugizaki

#ifndef SVENTT_MODMUL_SVE_BINARY64_HPP_INCLUDED
#define SVENTT_MODMUL_SVE_BINARY64_HPP_INCLUDED

#include <cstdint>

#include <arm_sve.h>

#include "sventt/common/sve.hpp"
#include "sventt/modmul/binary64-common.hpp"

namespace sventt {
namespace sve {
namespace binary64_detail {

inline svfloat64_t as_f64(const svuint64_t x) noexcept {
  return svreinterpret_f64(x);
}

inline svuint64_t as_u64(const svfloat64_t x) noexcept {
  return svreinterpret_u64(x);
}

inline svuint64_t add(const svuint64_t a_bits, const svuint64_t b_bits,
                      const double N_double) noexcept {
  const svbool_t ptrue{svptrue_b64()};
  const svfloat64_t N{svdup_f64(N_double)};
  const svfloat64_t sum{svadd_x(ptrue, as_f64(a_bits), as_f64(b_bits))};
  const svfloat64_t reduced{svsub_x(ptrue, sum, N)};
  return as_u64(svsel(svcmpge(ptrue, sum, N), reduced, sum));
}

inline svuint64_t subtract(const svuint64_t a_bits, const svuint64_t b_bits,
                           const double N_double) noexcept {
  const svbool_t ptrue{svptrue_b64()};
  const svfloat64_t N{svdup_f64(N_double)};
  const svfloat64_t zero{svdup_f64(0.)};
  const svfloat64_t difference{svsub_x(ptrue, as_f64(a_bits), as_f64(b_bits))};
  const svfloat64_t adjusted{svadd_x(ptrue, difference, N)};
  return as_u64(svsel(svcmplt(ptrue, difference, zero), adjusted, difference));
}

} // namespace binary64_detail
} // namespace sve

template <class modulus_type_>
class UnsignedBinary64ShoupSVE
    : public UnsignedBinary64ShoupBase<modulus_type_> {

  using base_type = UnsignedBinary64ShoupBase<modulus_type_>;

  static constexpr double N_double{base_type::N_double};

public:
  using modulus_type = modulus_type_;
  using vector_type = svuint64_t;

  using base_type::precompute;
  using base_type::reconstruct;

  static svuint64_t precompute(const svuint64_t b_bits) noexcept {
    const svbool_t ptrue{svptrue_b64()};
    const svfloat64_t N{svdup_f64(N_double)};
    return sve::binary64_detail::as_u64(
        svdiv_x(ptrue, sve::binary64_detail::as_f64(b_bits), N));
  }

  static svuint64_t reconstruct(const svuint64_t bp_bits) noexcept {
    const svbool_t ptrue{svptrue_b64()};
    const svfloat64_t N{svdup_f64(N_double)};
    const svfloat64_t half{svdup_f64(0.5)};
    const svfloat64_t product{
        svmul_x(ptrue, sve::binary64_detail::as_f64(bp_bits), N)};
    return sve::binary64_detail::as_u64(
        svrintm_x(ptrue, svadd_x(ptrue, product, half)));
  }

  static svuint64_t add(const svuint64_t a, const svuint64_t b) noexcept {
    return sve::binary64_detail::add(a, b, N_double);
  }

  static svuint64_t subtract(const svuint64_t a, const svuint64_t b) noexcept {
    return sve::binary64_detail::subtract(a, b, N_double);
  }

  static svuint64_t multiply(const svuint64_t a_bits, const svuint64_t b_bits,
                             const svuint64_t bp_bits) noexcept {
    const svbool_t ptrue{svptrue_b64()};
    const svfloat64_t a{sve::binary64_detail::as_f64(a_bits)};
    const svfloat64_t b{sve::binary64_detail::as_f64(b_bits)};
    const svfloat64_t bp{sve::binary64_detail::as_f64(bp_bits)};
    const svfloat64_t N{svdup_f64(N_double)};
    const svfloat64_t round{svdup_f64(binary64::rounding_constant)};

    const svfloat64_t ab1{svmul_x(ptrue, a, b)};
    const svfloat64_t ab0{svnmsb_x(ptrue, a, b, ab1)};
    const svfloat64_t q{svsub_x(ptrue, svmad_x(ptrue, a, bp, round), round)};
    const svfloat64_t c1{svmls_x(ptrue, ab1, q, N)};
    const svfloat64_t c0{svadd_x(ptrue, c1, ab0)};
    return sve::binary64_detail::as_u64(svsub_m(svcmpge(ptrue, c0, N), c0, N));
  }

  static svuint64_t multiply(const svuint64_t a, const svuint64_t b) noexcept {
    return multiply(a, b, precompute(b));
  }

  static svuint64_t multiply_normalize(const svuint64_t a, const svuint64_t b,
                                       const svuint64_t bp) noexcept {
    return multiply(a, b, bp);
  }

  static svuint64_t multiply_normalize(const svuint64_t a,
                                       const svuint64_t b) noexcept {
    return multiply(a, b);
  }

  static void butterfly_forward(svuint64_t &x0, svuint64_t &x1) noexcept {
    const svuint64_t y0{add(x0, x1)};
    const svuint64_t y1{subtract(x0, x1)};
    x0 = y0;
    x1 = y1;
  }

  static void butterfly_forward(svuint64_t &x0, svuint64_t &x1,
                                const svuint64_t w,
                                const svuint64_t wp) noexcept {
    const svuint64_t y0{add(x0, x1)};
    const svuint64_t y1{multiply_normalize(subtract(x0, x1), w, wp)};
    x0 = y0;
    x1 = y1;
  }

  static void butterfly_forward(svuint64_t &x0, svuint64_t &x1,
                                const svuint64_t w0, const svuint64_t w0p,
                                const svuint64_t w1,
                                const svuint64_t w1p) noexcept {
    const svuint64_t y0{multiply_normalize(add(x0, x1), w0, w0p)};
    const svuint64_t y1{multiply_normalize(subtract(x0, x1), w1, w1p)};
    x0 = y0;
    x1 = y1;
  }

  static void butterfly_inverse(svuint64_t &x0, svuint64_t &x1) noexcept {
    butterfly_forward(x0, x1);
  }

  static void butterfly_inverse(svuint64_t &x0, svuint64_t &x1,
                                const svuint64_t w,
                                const svuint64_t wp) noexcept {
    x1 = multiply_normalize(x1, w, wp);
    butterfly_inverse(x0, x1);
  }
};

template <class modulus_type_>
class UnsignedBinary64MontgomerySVE
    : public UnsignedBinary64MontgomeryBase<modulus_type_> {

  using base_type = UnsignedBinary64MontgomeryBase<modulus_type_>;

  static constexpr double N_double{base_type::N_double};
  static constexpr double N_inv_scaled{base_type::N_inv_scaled};

public:
  using modulus_type = modulus_type_;
  using vector_type = svuint64_t;

  using base_type::precompute;
  using base_type::reconstruct;

  static svuint64_t precompute(const svuint64_t b_bits) noexcept {
    const svbool_t ptrue{svptrue_b64()};
    const svfloat64_t b{sve::binary64_detail::as_f64(b_bits)};
    const svfloat64_t N_inv{svdup_f64(N_inv_scaled)};
    const svfloat64_t round{svdup_f64(binary64::rounding_constant)};
    const svfloat64_t bp1{
        svsub_x(ptrue, svmad_x(ptrue, b, N_inv, round), round)};
    const svfloat64_t bp0{svnmsb_x(ptrue, b, N_inv, bp1)};
    return sve::binary64_detail::as_u64(bp0);
  }

  static svuint64_t reconstruct(const svuint64_t bp_bits) noexcept {
    const svbool_t ptrue{svptrue_b64()};
    alignas(64) std::uint64_t lanes[sventt::cntd];
    svst1(ptrue, lanes, bp_bits);
    for (std::uint64_t &lane : lanes) {
      lane = base_type::reconstruct(lane);
    }
    return svld1(ptrue, lanes);
  }

  static svuint64_t add(const svuint64_t a, const svuint64_t b) noexcept {
    return sve::binary64_detail::add(a, b, N_double);
  }

  static svuint64_t subtract(const svuint64_t a, const svuint64_t b) noexcept {
    return sve::binary64_detail::subtract(a, b, N_double);
  }

  static svuint64_t multiply(const svuint64_t a_bits, const svuint64_t b_bits,
                             const svuint64_t bp_bits) noexcept {
    const svbool_t ptrue{svptrue_b64()};
    const svfloat64_t a{sve::binary64_detail::as_f64(a_bits)};
    const svfloat64_t b{sve::binary64_detail::as_f64(b_bits)};
    const svfloat64_t bp{sve::binary64_detail::as_f64(bp_bits)};
    const svfloat64_t N{svdup_f64(N_double)};
    const svfloat64_t round{svdup_f64(binary64::rounding_constant)};
    const svfloat64_t scale{svdup_f64(0x1p-53)};

    const svfloat64_t b_scaled{svmul_x(ptrue, b, scale)};
    const svfloat64_t ab1{svmad_x(ptrue, a, b_scaled, round)};
    const svfloat64_t abp1{svsub_x(ptrue, svmad_x(ptrue, a, bp, round), round)};
    const svfloat64_t q{svnmsb_x(ptrue, a, bp, abp1)};
    const svfloat64_t qN1{svmad_x(ptrue, q, N, round)};
    const svfloat64_t c{svsub_x(ptrue, ab1, qN1)};
    return sve::binary64_detail::as_u64(
        svadd_m(svcmplt(ptrue, ab1, qN1), c, N));
  }

  static svuint64_t multiply(const svuint64_t a, const svuint64_t b) noexcept {
    return multiply(a, b, precompute(b));
  }

  static svuint64_t multiply_normalize(const svuint64_t a, const svuint64_t b,
                                       const svuint64_t bp) noexcept {
    return multiply(a, b, bp);
  }

  static svuint64_t multiply_normalize(const svuint64_t a,
                                       const svuint64_t b) noexcept {
    return multiply(a, b);
  }

  static void butterfly_forward(svuint64_t &x0, svuint64_t &x1) noexcept {
    const svuint64_t y0{add(x0, x1)};
    const svuint64_t y1{subtract(x0, x1)};
    x0 = y0;
    x1 = y1;
  }

  static void butterfly_forward(svuint64_t &x0, svuint64_t &x1,
                                const svuint64_t w,
                                const svuint64_t wp) noexcept {
    const svuint64_t y0{add(x0, x1)};
    const svuint64_t y1{multiply_normalize(subtract(x0, x1), w, wp)};
    x0 = y0;
    x1 = y1;
  }

  static void butterfly_forward(svuint64_t &x0, svuint64_t &x1,
                                const svuint64_t w0, const svuint64_t w0p,
                                const svuint64_t w1,
                                const svuint64_t w1p) noexcept {
    const svuint64_t y0{multiply_normalize(add(x0, x1), w0, w0p)};
    const svuint64_t y1{multiply_normalize(subtract(x0, x1), w1, w1p)};
    x0 = y0;
    x1 = y1;
  }

  static void butterfly_inverse(svuint64_t &x0, svuint64_t &x1) noexcept {
    butterfly_forward(x0, x1);
  }

  static void butterfly_inverse(svuint64_t &x0, svuint64_t &x1,
                                const svuint64_t w,
                                const svuint64_t wp) noexcept {
    x1 = multiply_normalize(x1, w, wp);
    butterfly_inverse(x0, x1);
  }
};

} // namespace sventt

#endif /* SVENTT_MODMUL_SVE_BINARY64_HPP_INCLUDED */

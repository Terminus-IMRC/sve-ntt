// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2025 Yukimasa Sugizaki

#ifndef SVENTT_MODMUL_SVE_P_ADIC_64_HPP_INCLUDED
#define SVENTT_MODMUL_SVE_P_ADIC_64_HPP_INCLUDED

#include <bit>
#include <cstdint>

#include <arm_sve.h>

#include "sventt/options.hpp"

namespace sventt {

template <class modulus_type_> class PAdic64SVE {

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

  static svuint64_t to_montgomery(const svuint64_t b) {
    constexpr std::uint64_t R_mod_N{static_cast<std::uint64_t>(
        (static_cast<unsigned __int128>(UINT64_C(1)) << 64) %
        modulus_type::get_modulus())};
    constexpr std::uint64_t R2_mod_N{modulus_type::multiply(R_mod_N, R_mod_N)};
    const svuint64_t R2{svdup_u64(R2_mod_N)};
    return multiply_normalize(b, R2, precompute(R2));
  }

  /* Returns N if b is zero, but it does not seem to be problematic. */
  static svuint64_t from_montgomery(const svuint64_t b) {
    constexpr std::uint64_t N{modulus_type::get_modulus()};
    constexpr std::uint64_t N_inv{modulus_type::get_montgomery_inverse()};
    const svbool_t ptrue{svptrue_b8()};
    const svuint64_t q{svmul_x(ptrue, b, N_inv)};
    const svuint64_t qN1{svmulh_x(ptrue, q, N)};
    const svuint64_t c{svsubr_x(ptrue, qN1, N)};
    return c;
  }

  static svuint64_t add(const svuint64_t a, const svuint64_t b) {
    constexpr std::uint64_t N{modulus_type::get_modulus()};
    const svbool_t ptrue{svptrue_b8()};

    if constexpr (std::bit_width(N) <= 63) {
      const svuint64_t c{svadd_x(ptrue, a, b)};
      return svmin_x(ptrue, c, svsub_x(ptrue, c, N));
    } else {
      return subtract(a, svsubr_x(ptrue, b, N));
    }
  }

  static svuint64_t subtract(const svuint64_t a, const svuint64_t b) {
    constexpr std::uint64_t N{modulus_type::get_modulus()};
    const svbool_t ptrue{svptrue_b8()};

    const svuint64_t c{svsub_x(ptrue, a, b)};
    if constexpr (std::bit_width(N) <= 63) {
      return svmin_x(ptrue, c, svadd_x(ptrue, c, N));
    } else {
      return svadd_m(svcmplt(ptrue, a, b), c, N);
    }
  }

  static std::uint64_t precompute(const std::uint64_t b) {
    constexpr std::uint64_t N_inv{modulus_type::get_montgomery_inverse()};
    return b * N_inv;
  }

  static std::uint64_t reconstruct(const std::uint64_t bp) {
    constexpr std::uint64_t N{modulus_type::get_modulus()};
    return bp * N;
  }

  template <PrecomputeMode = PrecomputeMode::exact>
  static svuint64_t precompute(const svuint64_t b) {
    constexpr std::uint64_t N_inv{modulus_type::get_montgomery_inverse()};
    const svbool_t ptrue{svptrue_b8()};
    return svmul_x(ptrue, b, N_inv);
  }

  static svuint64_t reconstruct(const svuint64_t bp) {
    constexpr std::uint64_t N{modulus_type::get_modulus()};
    const svbool_t ptrue{svptrue_b8()};
    return svmul_x(ptrue, bp, svdup_u64(N));
  }

  static svuint64_t multiply(const svuint64_t a, const svuint64_t b) {
    return multiply(a, b, precompute(b));
  }

  static svuint64_t multiply(const svuint64_t a, const svuint64_t b,
                             const svuint64_t bp) {
    constexpr std::uint64_t N{modulus_type::get_modulus()};
    const svbool_t ptrue{svptrue_b8()};
    const svuint64_t q{svmul_x(ptrue, a, bp)};
    const svuint64_t ab1{svmulh_x(ptrue, a, b)};
    const svuint64_t qN1{svmulh_x(ptrue, q, N)};
    if constexpr (std::bit_width(N) <= 63) {
      return svsub_x(ptrue, svadd_x(ptrue, ab1, N), qN1);
    } else {
      return subtract(ab1, qN1);
    }
  }

  static svuint64_t multiply_normalize(const svuint64_t a, const svuint64_t b) {
    return multiply_normalize(a, b, precompute(b));
  }

  static svuint64_t multiply_normalize(const svuint64_t a, const svuint64_t b,
                                       const svuint64_t bp) {
    constexpr std::uint64_t N{modulus_type::get_modulus()};
    const svbool_t ptrue{svptrue_b8()};
    const svuint64_t q{svmul_x(ptrue, a, bp)};
    const svuint64_t ab1{svmulh_x(ptrue, a, b)};
    const svuint64_t qN1{svmulh_x(ptrue, q, N)};
    return subtract(ab1, qN1);
  }

  static void butterfly_forward(svuint64_t &x0, svuint64_t &x1) {
    const svuint64_t y0{add(x0, x1)};
    const svuint64_t y1{subtract(x0, x1)};
    x0 = y0;
    x1 = y1;
  }

  static void butterfly_forward(svuint64_t &x0, svuint64_t &x1,
                                const svuint64_t w, const svuint64_t wp) {
    constexpr std::uint64_t N{modulus_type::get_modulus()};

    const svuint64_t y0{add(x0, x1)};

    svuint64_t y1;
    if constexpr (std::bit_width(N) <= 63) {
      const svbool_t ptrue{svptrue_b8()};
      y1 = svsub_x(ptrue, svadd_x(ptrue, x0, N), x1);
    } else {
      y1 = subtract(x0, x1);
    }

    y1 = multiply_normalize(y1, w, wp);

    x0 = y0;
    x1 = y1;
  }

  static void butterfly_forward(svuint64_t &x0, svuint64_t &x1,
                                const svuint64_t w0, const svuint64_t w0p,
                                const svuint64_t w1, const svuint64_t w1p) {
    constexpr std::uint64_t N{modulus_type::get_modulus()};

    svuint64_t y0;
    if constexpr (std::bit_width(N) == 64) {
      y0 = add(x0, x1);
    } else {
      const svbool_t ptrue{svptrue_b8()};
      y0 = svadd_x(ptrue, x0, x1);
    }
    y0 = multiply_normalize(y0, w0, w0p);

    svuint64_t y1;
    if constexpr (std::bit_width(N) <= 63) {
      const svbool_t ptrue{svptrue_b8()};
      y1 = svsub_x(ptrue, svadd_x(ptrue, x0, N), x1);
    } else {
      y1 = subtract(x0, x1);
    }
    y1 = multiply_normalize(y1, w1, w1p);

    x0 = y0;
    x1 = y1;
  }

  static void butterfly_inverse(svuint64_t &x0, svuint64_t &x1) {
    butterfly_forward(x0, x1);
  }

  static void butterfly_inverse(svuint64_t &x0, svuint64_t &x1,
                                const svuint64_t w, const svuint64_t wp) {
    x1 = multiply_normalize(x1, w, wp);
    butterfly_inverse(x0, x1);
  }
};

} // namespace sventt

#endif /* SVENTT_MODMUL_SVE_P_ADIC_64_HPP_INCLUDED */

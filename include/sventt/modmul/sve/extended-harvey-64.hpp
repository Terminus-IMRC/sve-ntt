// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2025 Yukimasa Sugizaki

#ifndef SVENTT_MODMUL_SVE_EXTENDED_HARVEY_64_HPP_INCLUDED
#define SVENTT_MODMUL_SVE_EXTENDED_HARVEY_64_HPP_INCLUDED

#include <bit>
#include <cstdint>

#include <arm_sve.h>

#include "sventt/common/sve.hpp"

namespace sventt {

/*
 * Extended Harvey arithmetic with redundant representatives in [0, 2N).
 * The bounds require N < 2^64 / 4, i.e. bit_width(N) <= 62.
 */
template <class modulus_type_> class ExtendedHarvey64SVE {

public:
  using modulus_type = modulus_type_;

private:
  static constexpr std::uint64_t N{modulus_type::get_modulus()};
  static constexpr std::uint64_t two_N{N * 2};

  static_assert(N % 2 == 1);
  static_assert(std::bit_width(N) <= 62);

public:
  static std::uint64_t precompute(const std::uint64_t b) noexcept {
    return static_cast<std::uint64_t>(
        (static_cast<unsigned __int128>(b) << 64) / N);
  }

  /* Vector setup is not on the hot path of the layers. */
  static svuint64_t precompute(const svuint64_t b) noexcept {
    const svbool_t ptrue{svptrue_b8()};
    alignas(64) std::uint64_t values[8];
    svst1(ptrue, values, b);
    for (std::uint64_t i{}; i < cntd; ++i) {
      values[i] = precompute(values[i]);
    }
    return svld1(ptrue, values);
  }

  static svuint64_t add_mod_2N(const svuint64_t a,
                               const svuint64_t b) noexcept {
    const svbool_t ptrue{svptrue_b8()};
    const svuint64_t two_N_vec{svdup_u64(two_N)};
    const svuint64_t sum{svadd_x(ptrue, a, b)};
    return svmin_x(ptrue, sum, svsub_x(ptrue, sum, two_N_vec));
  }

  static svuint64_t subtract_mod_2N(const svuint64_t a,
                                    const svuint64_t b) noexcept {
    const svbool_t ptrue{svptrue_b8()};
    const svuint64_t two_N_vec{svdup_u64(two_N)};
    const svuint64_t difference{svsub_x(ptrue, a, b)};
    return svmin_x(ptrue, difference, svadd_x(ptrue, difference, two_N_vec));
  }

  static svuint64_t reduce_mod_N(const svuint64_t c) noexcept {
    const svbool_t ptrue{svptrue_b8()};
    return svmin_x(ptrue, c, svsub_x(ptrue, c, svdup_u64(N)));
  }

  /* Shoup product with 0 <= t < 2N, returning [0, 2N). */
  static svuint64_t multiply(const svuint64_t t, const svuint64_t w,
                             const svuint64_t wp) noexcept {
    const svbool_t ptrue{svptrue_b8()};
    const svuint64_t q{svmulh_x(ptrue, t, wp)};
    const svuint64_t wt{svmul_x(ptrue, t, w)};
    return svsub_x(ptrue, wt, svmul_x(ptrue, q, svdup_u64(N)));
  }

  /*
   * Product of two terms with one quotient estimate. The carry from the low
   * words of the precomputed products is omitted, so the residual is in
   * [0, 3N) and one conditional subtraction restores [0, 2N).
   */
  static svuint64_t multiply_extended(const svuint64_t t1, const svuint64_t t2,
                                      const svuint64_t w1, const svuint64_t wp1,
                                      const svuint64_t w2,
                                      const svuint64_t wp2) noexcept {
    const svbool_t ptrue{svptrue_b8()};
    const svuint64_t N_vec{svdup_u64(N)};
    const svuint64_t two_N_vec{svdup_u64(two_N)};
    const svuint64_t q{
        svadd_x(ptrue, svmulh_x(ptrue, t1, wp1), svmulh_x(ptrue, t2, wp2))};
    const svuint64_t c{svsub_x(
        ptrue, svadd_x(ptrue, svmul_x(ptrue, t1, w1), svmul_x(ptrue, t2, w2)),
        svmul_x(ptrue, q, N_vec))};
    return svmin_x(ptrue, c, svsub_x(ptrue, c, two_N_vec));
  }
};

} // namespace sventt

#endif /* SVENTT_MODMUL_SVE_EXTENDED_HARVEY_64_HPP_INCLUDED */

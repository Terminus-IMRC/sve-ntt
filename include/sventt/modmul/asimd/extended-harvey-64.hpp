// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2025 Yukimasa Sugizaki

#ifndef SVENTT_MODMUL_ASIMD_EXTENDED_HARVEY_64_HPP_INCLUDED
#define SVENTT_MODMUL_ASIMD_EXTENDED_HARVEY_64_HPP_INCLUDED

#include <bit>
#include <cstdint>

#include "sventt/common/asimd.hpp"
#include "sventt/modmul/asimd/modular.hpp"

namespace sventt {

/*
 * Extended Harvey arithmetic with redundant representatives in [0, 2N).
 * The bounds require N < 2^64 / 4, i.e. bit_width(N) <= 62.
 */
template <class modulus_type_> class ExtendedHarvey64ASIMD {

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
  static uint64x2_t precompute(const uint64x2_t b) noexcept {
    alignas(16) std::uint64_t values[2];
    asimd::store(values, b);
    for (std::uint64_t &value : values) {
      value = precompute(value);
    }
    return asimd::load(values);
  }

  static uint64x2_t add_mod_2N(const uint64x2_t a,
                               const uint64x2_t b) noexcept {
    const uint64x2_t two_N_vec{asimd::set1(two_N)};
    const uint64x2_t sum{vaddq_u64(a, b)};
    return asimd::min_epu64(sum, vsubq_u64(sum, two_N_vec));
  }

  static uint64x2_t subtract_mod_2N(const uint64x2_t a,
                                    const uint64x2_t b) noexcept {
    const uint64x2_t two_N_vec{asimd::set1(two_N)};
    const uint64x2_t difference{vsubq_u64(a, b)};
    return asimd::min_epu64(difference, vaddq_u64(difference, two_N_vec));
  }

  static uint64x2_t reduce_mod_N(const uint64x2_t c) noexcept {
    return asimd::min_epu64(c, vsubq_u64(c, asimd::set1(N)));
  }

  /* Shoup product with 0 <= t < 2N, returning [0, 2N). */
  static uint64x2_t multiply(const uint64x2_t t, const uint64x2_t w,
                             const uint64x2_t wp) noexcept {
    const uint64x2_t q{asimd::mulhi_epu64(t, wp)};
    return vsubq_u64(asimd::mullo_epu64(t, w),
                     asimd::modular::mullo_epu64_const<N>(q));
  }

  /*
   * Product of two terms with one quotient estimate. The carry from the low
   * words of the precomputed products is omitted, so the residual is in
   * [0, 3N) and one conditional subtraction restores [0, 2N).
   */
  static uint64x2_t multiply_extended(const uint64x2_t t1, const uint64x2_t t2,
                                      const uint64x2_t w1, const uint64x2_t wp1,
                                      const uint64x2_t w2,
                                      const uint64x2_t wp2) noexcept {
    const uint64x2_t two_N_vec{asimd::set1(two_N)};
    const uint64x2_t q{
        vaddq_u64(asimd::mulhi_epu64(t1, wp1), asimd::mulhi_epu64(t2, wp2))};
    const uint64x2_t c{vsubq_u64(
        vaddq_u64(asimd::mullo_epu64(t1, w1), asimd::mullo_epu64(t2, w2)),
        asimd::modular::mullo_epu64_const<N>(q))};
    return asimd::min_epu64(c, vsubq_u64(c, two_N_vec));
  }
};

} // namespace sventt

#endif /* SVENTT_MODMUL_ASIMD_EXTENDED_HARVEY_64_HPP_INCLUDED */

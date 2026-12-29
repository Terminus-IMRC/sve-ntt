// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2025 Yukimasa Sugizaki

#ifndef SVENTT_MODMUL_SCALAR_EXTENDED_HARVEY_64_HPP_INCLUDED
#define SVENTT_MODMUL_SCALAR_EXTENDED_HARVEY_64_HPP_INCLUDED

#include <algorithm>
#include <bit>
#include <cstdint>

namespace sventt {

/*
 * Extended Harvey arithmetic with redundant representatives in [0, 2N).
 * The bounds require N < 2^64 / 4, i.e. bit_width(N) <= 62.
 */
template <class modulus_type_> class ExtendedHarvey64Scalar {

public:
  using modulus_type = modulus_type_;

private:
  static constexpr std::uint64_t N{modulus_type::get_modulus()};
  static constexpr std::uint64_t two_N{N * 2};

  static_assert(N % 2 == 1);
  static_assert(std::bit_width(N) <= 62);

  static constexpr std::uint64_t mulhi(const std::uint64_t a,
                                       const std::uint64_t b) noexcept {
    return static_cast<std::uint64_t>(static_cast<unsigned __int128>(a) * b >>
                                      64);
  }

public:
  static std::uint64_t precompute(const std::uint64_t b) noexcept {
    return static_cast<std::uint64_t>(
        (static_cast<unsigned __int128>(b) << 64) / N);
  }

  /* Reduce a value known to be less than 2N into [0, 2N). */
  static constexpr std::uint64_t add_mod_2N(const std::uint64_t a,
                                            const std::uint64_t b) noexcept {
    const std::uint64_t sum{a + b};
    return std::min(sum, sum - two_N);
  }

  static constexpr std::uint64_t
  subtract_mod_2N(const std::uint64_t a, const std::uint64_t b) noexcept {
    const std::uint64_t difference{a - b};
    return std::min(difference, difference + two_N);
  }

  /* Reduce a value known to be less than 2N into [0, N). */
  static constexpr std::uint64_t reduce_mod_N(const std::uint64_t c) noexcept {
    return std::min(c, c - N);
  }

  /* Shoup product with 0 <= t < 2N, returning [0, 2N). */
  static constexpr std::uint64_t multiply(const std::uint64_t t,
                                          const std::uint64_t w,
                                          const std::uint64_t wp) noexcept {
    const std::uint64_t q{mulhi(t, wp)};
    return w * t - q * N;
  }

  /*
   * Product of two terms with one quotient estimate:
   *   w1 t1 + w2 t2 - floor((wp1 t1 + wp2 t2) / 2^64) N
   * Ignoring the carry from the low words of the precomputed products can
   * underestimate the quotient by at most one, so the residual lies in
   * [0, 3N) and one conditional subtraction restores [0, 2N).
   */
  static constexpr std::uint64_t
  multiply_extended(const std::uint64_t t1, const std::uint64_t t2,
                    const std::uint64_t w1, const std::uint64_t wp1,
                    const std::uint64_t w2, const std::uint64_t wp2) noexcept {
    const std::uint64_t q{mulhi(t1, wp1) + mulhi(t2, wp2)};
    const std::uint64_t c{t1 * w1 + t2 * w2 - q * N};
    return std::min(c, c - two_N);
  }
};

} // namespace sventt

#endif /* SVENTT_MODMUL_SCALAR_EXTENDED_HARVEY_64_HPP_INCLUDED */

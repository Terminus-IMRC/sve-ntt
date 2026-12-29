// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2026 Yukimasa Sugizaki

#ifndef SVENTT_MODMUL_SCALAR_LAZY_FIXED_POINT_64_HPP_INCLUDED
#define SVENTT_MODMUL_SCALAR_LAZY_FIXED_POINT_64_HPP_INCLUDED

#include <cstdint>

#include "sventt/lazy.hpp"

namespace sventt {

/*
 * Lazy Shoup (fixed-point) modmul without the reduction step. With the exact
 * floor(b * 2^64 / N) reciprocal, the low 64-bit result a * b - q * N is in
 * [0, 2N) for every a < 2^64 and every b < N. The input b must be normalized.
 */
template <class modulus_type_> class LazyFixedPoint64Scalar {

public:
  using modulus_type = modulus_type_;
  static constexpr bool is_lazy = true;

  static_assert(lazy::supports_modulus<modulus_type>(),
                "Lazy modmul requires an odd modulus with bit width <= 63");

  static constexpr std::uint64_t get_bound(void) {
    return lazy::get_default_bound<modulus_type>();
  }

  static constexpr std::uint64_t to_montgomery(const std::uint64_t b) {
    return b;
  }

  static constexpr std::uint64_t from_montgomery(const std::uint64_t b) {
    return b;
  }

  static constexpr std::uint64_t precompute(const std::uint64_t b) {
    constexpr std::uint64_t N{modulus_type::get_modulus()};
    constexpr typename modulus_type::shoup_inverse_type N_inv{
        modulus_type::get_shoup_inverse()};
    const unsigned __int128 N_inv128{
        (static_cast<unsigned __int128>(N_inv.modulus_inverse_hi) << 64) |
        N_inv.modulus_inverse_lo};

    const std::uint64_t bp{static_cast<std::uint64_t>(
        static_cast<unsigned __int128>(b) * N_inv128 >> 64)};
    const std::uint64_t hi{static_cast<std::uint64_t>(
        (static_cast<unsigned __int128>(bp) + 1) * N >> 64)};
    return (hi < b) ? (bp + 1) : bp;
  }

  static constexpr std::uint64_t precompute_lazy(const std::uint64_t b) {
    constexpr typename modulus_type::shoup_inverse_type N_inv{
        modulus_type::get_shoup_inverse()};
    const unsigned __int128 N_inv128{
        (static_cast<unsigned __int128>(N_inv.modulus_inverse_hi) << 64) |
        N_inv.modulus_inverse_lo};

    if constexpr (lazy::shoup_precompute_can_skip_exact<modulus_type,
                                                        get_bound()>()) {
      return static_cast<std::uint64_t>(
          static_cast<unsigned __int128>(b) * N_inv128 >> 64);
    } else {
      return precompute(b);
    }
  }

  template <bool do_correction = true>
  static constexpr std::uint64_t multiply(const std::uint64_t a,
                                          const std::uint64_t b) {
    (void)do_correction;
    return multiply(a, b, precompute_lazy(b));
  }

  static constexpr std::uint64_t multiply(const std::uint64_t a,
                                          const std::uint64_t b,
                                          const std::uint64_t bp) {
    constexpr std::uint64_t N{modulus_type::get_modulus()};
    const std::uint64_t q{static_cast<std::uint64_t>(
        static_cast<unsigned __int128>(a) * bp >> 64)};
    return a * b - q * N;
  }

  static constexpr std::uint64_t multiply_normalize(const std::uint64_t a,
                                                    const std::uint64_t b,
                                                    const std::uint64_t bp) {
    constexpr std::uint64_t N{modulus_type::get_modulus()};
    const std::uint64_t c{multiply(a, b, bp)};
    return (c < N) ? c : c - N;
  }

  static constexpr std::uint64_t multiply_normalize(const std::uint64_t a,
                                                    const std::uint64_t b) {
    return multiply_normalize(a, b, precompute(b));
  }
};

} // namespace sventt

#endif /* SVENTT_MODMUL_SCALAR_LAZY_FIXED_POINT_64_HPP_INCLUDED */

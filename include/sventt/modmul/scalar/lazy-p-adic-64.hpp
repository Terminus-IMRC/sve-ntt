// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2026 Yukimasa Sugizaki

#ifndef SVENTT_MODMUL_SCALAR_LAZY_P_ADIC_64_HPP_INCLUDED
#define SVENTT_MODMUL_SCALAR_LAZY_P_ADIC_64_HPP_INCLUDED

#include <cstdint>

#include "sventt/lazy.hpp"

namespace sventt {

/*
 * Lazy p-adic (Montgomery) modmul. Without the final subtraction the result is
 * in [0, 2N) for every a < 2^64 and every normalized b < N.
 */
template <class modulus_type_> class LazyPAdic64Scalar {

public:
  using modulus_type = modulus_type_;
  static constexpr bool is_lazy = true;

  static_assert(lazy::supports_modulus<modulus_type>(),
                "Lazy modmul requires an odd modulus with bit width <= 63");

  static constexpr std::uint64_t get_bound(void) {
    return lazy::get_default_bound<modulus_type>();
  }

  static constexpr std::uint64_t to_montgomery(const std::uint64_t b) {
    constexpr std::uint64_t N{modulus_type::get_modulus()};
    return modulus_type::multiply(b, -N);
  }

  static constexpr std::uint64_t from_montgomery(const std::uint64_t b) {
    constexpr std::uint64_t N{modulus_type::get_modulus()};
    return modulus_type::multiply(b, modulus_type::invert(-N));
  }

  static constexpr std::uint64_t precompute(const std::uint64_t b) {
    constexpr std::uint64_t N_inv{modulus_type::get_montgomery_inverse()};
    return b * N_inv;
  }

  static constexpr std::uint64_t precompute_lazy(const std::uint64_t b) {
    return precompute(b);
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
    const std::uint64_t q{a * bp};
    const std::uint64_t ab1{static_cast<std::uint64_t>(
        static_cast<unsigned __int128>(a) * b >> 64)};
    const std::uint64_t qN1{static_cast<std::uint64_t>(
        static_cast<unsigned __int128>(q) * N >> 64)};
    return ab1 - qN1 + N;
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

#endif /* SVENTT_MODMUL_SCALAR_LAZY_P_ADIC_64_HPP_INCLUDED */

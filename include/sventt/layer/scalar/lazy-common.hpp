// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2026 Yukimasa Sugizaki

#ifndef SVENTT_LAYER_SCALAR_LAZY_COMMON_HPP_INCLUDED
#define SVENTT_LAYER_SCALAR_LAZY_COMMON_HPP_INCLUDED

#include <cstdint>

#include "sventt/lazy.hpp"

namespace sventt {
namespace scalar_lazy {

/*
 * Scalar operations for residues in [0, bound * N). Additions and differences
 * are reduced only once, when their range reaches 2 * bound * N. Products by
 * normalized twiddles stay in [0, 2N), so they need a correction only when the
 * output bound is one modulus (63-bit moduli).
 */
template <class modmul_type_, std::uint64_t bound_> class operations {

public:
  using modmul_type = modmul_type_;
  using modulus_type = typename modmul_type::modulus_type;

  static_assert(lazy::supports_modulus<modulus_type>(),
                "Lazy modmul requires an odd modulus with bit width <= 63");
  static_assert(
      bound_ >= 1 && static_cast<unsigned __int128>(2) * bound_ *
                             modulus_type::get_modulus() <=
                         UINT64_MAX,
      "Lazy bound must leave room for sums and differences below 2^64");

  static constexpr std::uint64_t N{modulus_type::get_modulus()};
  static constexpr std::uint64_t bound{bound_};
  static constexpr std::uint64_t step{N * bound};

  static constexpr std::uint64_t reduce_bound(const std::uint64_t x) {
    return (x < step) ? x : x - step;
  }

  static constexpr std::uint64_t product_bound(const std::uint64_t x) {
    if constexpr (bound < 2) {
      return reduce_bound(x);
    } else {
      return x;
    }
  }

  static constexpr std::uint64_t add(const std::uint64_t x,
                                     const std::uint64_t y) {
    return reduce_bound(x + y);
  }

  static constexpr std::uint64_t subtract(const std::uint64_t x,
                                          const std::uint64_t y) {
    return reduce_bound(x - y + step);
  }

  static std::uint64_t multiply(const std::uint64_t x, const std::uint64_t w,
                                const std::uint64_t wp) {
    return product_bound(modmul_type::multiply(x, w, wp));
  }

  static std::uint64_t diff_multiply(const std::uint64_t x,
                                     const std::uint64_t y,
                                     const std::uint64_t w,
                                     const std::uint64_t wp) {
    return multiply(x - y + step, w, wp);
  }

  static constexpr std::uint64_t normalize_twiddle(const std::uint64_t w) {
    return (w < N) ? w : w - N;
  }
};

} // namespace scalar_lazy
} // namespace sventt

#endif /* SVENTT_LAYER_SCALAR_LAZY_COMMON_HPP_INCLUDED */

// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2026 Yukimasa Sugizaki

#ifndef SVENTT_LAZY_HPP_INCLUDED
#define SVENTT_LAZY_HPP_INCLUDED

#include <bit>
#include <cstdint>

namespace sventt {
namespace lazy {

/*
 * Lazy representations store residues in [0, bound * modulus) and use
 * unsaturated 64-bit arithmetic. The largest number of modulus multiples that
 * fits in 64 bits is floor((2^64 - 1) / modulus). Reserving at least half of
 * that headroom for sums and differences keeps every intermediate strictly
 * below 2^64 and leaves at least one redundant multiple above the bound.
 */
template <class modulus_type> constexpr bool supports_modulus(void) {
  constexpr std::uint64_t N{modulus_type::get_modulus()};
  return N > 1 && N % 2 == 1 && std::bit_width(N) <= 63;
}

template <class modulus_type> constexpr std::uint64_t get_max_bound(void) {
  return UINT64_MAX / modulus_type::get_modulus();
}

template <class modulus_type> constexpr std::uint64_t get_default_bound(void) {
  return get_max_bound<modulus_type>() / 2;
}

template <class modulus_type>
constexpr std::uint64_t get_bound_modulus(const std::uint64_t bound) {
  return bound * modulus_type::get_modulus();
}

/*
 * Without the exact-floor correction, Shoup precomputation uses
 * floor(b * floor(2^128 / N) / 2^64), whose error is below 1 + r / 2^64 with
 * r = 2^128 mod N. The product stays below 2N for every input a < 2 bound N
 * when 2 bound N * (2^64 + r) < 2^128.
 */
template <class modulus_type, std::uint64_t bound>
constexpr bool shoup_precompute_can_skip_exact(void) {
  constexpr std::uint64_t N{modulus_type::get_modulus()};
  constexpr unsigned __int128 two64{static_cast<unsigned __int128>(1) << 64};
  constexpr unsigned __int128 N_mod{two64 % N};
  constexpr unsigned __int128 r{(N_mod * N_mod) % N};
  constexpr unsigned __int128 max_input{static_cast<unsigned __int128>(2) *
                                        bound * N};
  return max_input * r < ((two64 - max_input) << 64);
}

} // namespace lazy
} // namespace sventt

#endif /* SVENTT_LAZY_HPP_INCLUDED */

// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2026 Yukimasa Sugizaki

#ifndef SVENTT_MODMUL_AVX512_LAZY_COMMON_IFMA_HPP_INCLUDED
#define SVENTT_MODMUL_AVX512_LAZY_COMMON_IFMA_HPP_INCLUDED

#include <bit>
#include <cstdint>

#include "sventt/common/avx512-ifma.hpp"

namespace sventt {
namespace avx512 {
namespace lazy_ifma {

template <class modulus_type> constexpr bool supports_modulus(void) {
  constexpr std::uint64_t N{modulus_type::get_modulus()};
  return N > 1 && N % 2 == 1 && std::bit_width(N) <= avx512::ifma_bits;
}

/*
 * The lazy butterfly forms sum and difference values below 2 * bound * N.
 * Keep that upper bound within the 52-bit IFMA operand range. A modulus
 * in [2^51, 2^52) has no such extra bit, so its bound is clamped to one and
 * the modmul class normalizes multiply inputs before issuing IFMA.
 */
template <class modulus_type> constexpr std::uint64_t get_bound(void) {
  constexpr std::uint64_t N{modulus_type::get_modulus()};
  constexpr std::uint64_t max_bound{avx512::ifma_modulus_limit / (2 * N)};
  return max_bound == 0 ? UINT64_C(1) : max_bound;
}

template <class modulus_type>
constexpr bool inputs_fit_ifma(const std::uint64_t bound) {
  constexpr std::uint64_t N{modulus_type::get_modulus()};
  return static_cast<unsigned __int128>(2) * bound * N <=
         avx512::ifma_modulus_limit;
}

template <class modulus_type> constexpr bool inputs_fit_ifma(void) {
  return inputs_fit_ifma<modulus_type>(get_bound<modulus_type>());
}

} // namespace lazy_ifma
} // namespace avx512
} // namespace sventt

#endif /* SVENTT_MODMUL_AVX512_LAZY_COMMON_IFMA_HPP_INCLUDED */

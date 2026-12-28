// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2025 Yukimasa Sugizaki

#ifndef SVENTT_MODMUL_ASIMD_MODULAR_HPP_INCLUDED
#define SVENTT_MODMUL_ASIMD_MODULAR_HPP_INCLUDED

#include <bit>
#include <cstdint>

#include "sventt/common/asimd.hpp"

namespace sventt {
namespace asimd {
namespace modular {

template <std::uint64_t modulus>
inline uint64x2_t subtract(const uint64x2_t a, const uint64x2_t b) noexcept {
  const uint64x2_t N{set1(modulus)};
  const uint64x2_t c{vsubq_u64(a, b)};
  if constexpr (std::bit_width(modulus) <= 63) {
    return min_epu64(c, vaddq_u64(c, N));
  } else {
    const uint64x2_t mask{cmplt_epu64(a, b)};
    return mask_add_epi64(c, mask, N);
  }
}

template <std::uint64_t modulus>
inline uint64x2_t add(const uint64x2_t a, const uint64x2_t b) noexcept {
  const uint64x2_t N{set1(modulus)};
  if constexpr (std::bit_width(modulus) <= 63) {
    const uint64x2_t c{vaddq_u64(a, b)};
    return min_epu64(c, vsubq_u64(c, N));
  } else {
    return subtract<modulus>(a, vsubq_u64(N, b));
  }
}

} // namespace modular
} // namespace asimd
} // namespace sventt

#endif /* SVENTT_MODMUL_ASIMD_MODULAR_HPP_INCLUDED */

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

template <std::uint64_t modulus>
inline uint64x2_t mullo_epu64_const(const uint64x2_t a) noexcept {
  if constexpr (modulus % (UINT64_C(1) << 32) == 1) {
    constexpr std::uint32_t modulus_hi{
        static_cast<std::uint32_t>(modulus >> 32)};
    const uint32x2_t a_lo{low32(a)};
    const uint32x2_t a_hi{high32(a)};
    const uint32x2_t hi{vdup_n_u32(modulus_hi)};

    const uint32x2_t t{vadd_u32(a_hi, vmul_u32(a_lo, hi))};
    return vaddw_u32(vshll_n_u32(t, 32), a_lo);
  } else {
    return mullo_epu64(a, set1(modulus));
  }
}

template <std::uint64_t modulus>
inline uint64x2_t mulhi_epu64_const(const uint64x2_t a) noexcept {
  if constexpr (modulus % (UINT64_C(1) << 32) == 1 &&
                std::bit_width(modulus) <= 63) {
    constexpr std::uint32_t modulus_hi{
        static_cast<std::uint32_t>(modulus >> 32)};
    const uint32x2_t a_lo{low32(a)};
    const uint32x2_t a_hi{high32(a)};
    const uint32x2_t hi{vdup_n_u32(modulus_hi)};

    const uint64x2_t a_lo_hi{vmull_u32(a_lo, hi)};
    const uint64x2_t a_hi_hi{vmull_u32(a_hi, hi)};
    const uint64x2_t t{vaddw_u32(a_lo_hi, a_hi)};
    return vaddq_u64(vshrq_n_u64(t, 32), a_hi_hi);
  } else {
    return mulhi_epu64(a, set1(modulus));
  }
}

} // namespace modular
} // namespace asimd
} // namespace sventt

#endif /* SVENTT_MODMUL_ASIMD_MODULAR_HPP_INCLUDED */

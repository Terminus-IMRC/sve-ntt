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

template <std::uint64_t constant>
inline uint64x2_t mullo_epu64_const(const uint64x2_t a) noexcept {
  constexpr std::uint32_t constant_lo{static_cast<std::uint32_t>(constant)};
  constexpr std::uint32_t constant_hi{
      static_cast<std::uint32_t>(constant >> 32)};

  if constexpr (constant_lo == 1) {
    const uint32x2_t a_lo{low32(a)};
    const uint32x2_t a_hi{high32(a)};
    const uint32x2_t c_hi{vdup_n_u32(constant_hi)};

    const uint32x2_t t{vadd_u32(a_hi, vmul_u32(a_lo, c_hi))};
    return vaddw_u32(vshll_n_u32(t, 32), a_lo);
  } else if constexpr (constant_lo == UINT32_MAX) {
    constexpr std::uint32_t constant_hi_plus_one{constant_hi + 1};
    const uint32x2_t c_hi_plus_one{vdup_n_u32(constant_hi_plus_one)};

    const uint32x2_t t{vmul_u32(low32(a), c_hi_plus_one)};
    const uint64x2_t neg_a{vsubq_u64(vdupq_n_u64(0), a)};
    return vaddq_u64(neg_a, vshll_n_u32(t, 32));
  } else {
    const uint32x2_t a_lo{low32(a)};
    const uint32x2_t a_hi{high32(a)};
    const uint32x2_t c_lo{vdup_n_u32(constant_lo)};
    const uint32x2_t c_hi{vdup_n_u32(constant_hi)};

    const uint64x2_t a_lo_c_lo{vmull_u32(a_lo, c_lo)};
    uint32x2_t t{vmul_u32(a_lo, c_hi)};
    t = vmla_u32(t, a_hi, c_lo);
    return vaddq_u64(a_lo_c_lo, vshll_n_u32(t, 32));
  }
}

template <std::uint64_t modulus>
inline uint64x2_t multiply_normalize_low32_one(const uint64x2_t a,
                                               const uint64x2_t b) noexcept {
  static_assert(modulus % (UINT64_C(1) << 32) == 1);
  static_assert(std::bit_width(modulus) <= 63);

  const uint64x2_t N{set1(modulus)};
  const uint64x2_t N1{vshrq_n_u64(N, 32)};
  const uint64x2_t a1{vshrq_n_u64(a, 32)};
  const uint64x2_t b1{vshrq_n_u64(b, 32)};
  const uint64x2_t a0b0{mul_epu32(a, b)};
  const uint64x2_t a1b0{mul_epu32(a1, b)};
  const uint64x2_t a0b1{mul_epu32(a, b1)};
  const uint64x2_t a1b1{mul_epu32(a1, b1)};

  uint64x2_t c{vsubq_u64(vaddq_u64(vaddq_u64(vshrq_n_u64(a0b0, 32), N), a0b1),
                         mul_epu32(a0b0, N1))};
  if constexpr (std::bit_width(modulus) == 63) {
    c = min_epu64(c, vsubq_u64(c, N));
  }

  c = vaddq_u64(c, a1b0);
  c = vaddq_u64(vaddq_u64(vshrq_n_u64(c, 32), N),
                vsubq_u64(a1b1, mul_epu32(c, N1)));
  c = min_epu64(c, vsubq_u64(c, N));
  return c;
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

// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2026 Yukimasa Sugizaki

#ifndef SVENTT_MODMUL_ASIMD_LAZY_COMMON_HPP_INCLUDED
#define SVENTT_MODMUL_ASIMD_LAZY_COMMON_HPP_INCLUDED

#include <cstdint>

#include <arm_neon.h>

#include "sventt/common/asimd.hpp"
#include "sventt/lazy.hpp"

namespace sventt {
namespace asimd {
namespace lazy {

template <class modulus_type>
[[gnu::always_inline]] inline uint64x2_t
reduce_modulus(const uint64x2_t x) noexcept {
  constexpr std::uint64_t N{modulus_type::get_modulus()};
  const uint64x2_t Nvec{set1(N)};
  return min_epu64(x, vsubq_u64(x, Nvec));
}

template <class modmul_type>
[[gnu::always_inline]] inline uint64x2_t
reduce_bound(const uint64x2_t x) noexcept {
  using modulus_type = typename modmul_type::modulus_type;
  constexpr std::uint64_t step{
      sventt::lazy::get_bound_modulus<modulus_type>(modmul_type::get_bound())};
  const uint64x2_t offset{set1(step)};
  return min_epu64(x, vsubq_u64(x, offset));
}

template <class modmul_type>
[[gnu::always_inline]] inline void butterfly_forward(uint64x2_t &x0,
                                                     uint64x2_t &x1) noexcept {
  using modulus_type = typename modmul_type::modulus_type;
  constexpr std::uint64_t step{
      sventt::lazy::get_bound_modulus<modulus_type>(modmul_type::get_bound())};
  const uint64x2_t offset{set1(step)};

  const uint64x2_t sum{vaddq_u64(x0, x1)};
  const uint64x2_t diff{vaddq_u64(vsubq_u64(x0, x1), offset)};

  x0 = reduce_bound<modmul_type>(sum);
  x1 = reduce_bound<modmul_type>(diff);
}

template <class modmul_type>
[[gnu::always_inline]] inline void
butterfly_forward(uint64x2_t &x0, uint64x2_t &x1, const uint64x2_t w,
                  const uint64x2_t wp) noexcept {
  using modulus_type = typename modmul_type::modulus_type;
  constexpr std::uint64_t bound{modmul_type::get_bound()};
  constexpr std::uint64_t step{
      sventt::lazy::get_bound_modulus<modulus_type>(bound)};
  const uint64x2_t offset{set1(step)};

  const uint64x2_t sum{vaddq_u64(x0, x1)};
  const uint64x2_t diff{vaddq_u64(vsubq_u64(x0, x1), offset)};

  uint64x2_t y0{reduce_bound<modmul_type>(sum)};
  uint64x2_t y1{modmul_type::multiply_lazy(diff, w, wp)};
  if constexpr (bound < 2) {
    y1 = reduce_bound<modmul_type>(y1);
  }

  x0 = y0;
  x1 = y1;
}

template <class modmul_type>
[[gnu::always_inline]] inline void
butterfly_forward(uint64x2_t &x0, uint64x2_t &x1, const uint64x2_t w0,
                  const uint64x2_t w0p, const uint64x2_t w1,
                  const uint64x2_t w1p) noexcept {
  using modulus_type = typename modmul_type::modulus_type;
  constexpr std::uint64_t bound{modmul_type::get_bound()};
  constexpr std::uint64_t step{
      sventt::lazy::get_bound_modulus<modulus_type>(bound)};
  const uint64x2_t offset{set1(step)};

  const uint64x2_t sum{vaddq_u64(x0, x1)};
  const uint64x2_t diff{vaddq_u64(vsubq_u64(x0, x1), offset)};

  uint64x2_t y0{modmul_type::multiply_lazy(sum, w0, w0p)};
  uint64x2_t y1{modmul_type::multiply_lazy(diff, w1, w1p)};
  if constexpr (bound < 2) {
    y0 = reduce_bound<modmul_type>(y0);
    y1 = reduce_bound<modmul_type>(y1);
  }

  x0 = y0;
  x1 = y1;
}

template <class modmul_type>
[[gnu::always_inline]] inline void butterfly_inverse(uint64x2_t &x0,
                                                     uint64x2_t &x1) noexcept {
  butterfly_forward<modmul_type>(x0, x1);
}

template <class modmul_type>
[[gnu::always_inline]] inline void
butterfly_inverse(uint64x2_t &x0, uint64x2_t &x1, const uint64x2_t w,
                  const uint64x2_t wp) noexcept {
  constexpr std::uint64_t bound{modmul_type::get_bound()};

  x1 = modmul_type::multiply_lazy(x1, w, wp);
  if constexpr (bound < 2) {
    x1 = reduce_bound<modmul_type>(x1);
  }

  butterfly_forward<modmul_type>(x0, x1);
}

} // namespace lazy
} // namespace asimd
} // namespace sventt

#endif /* SVENTT_MODMUL_ASIMD_LAZY_COMMON_HPP_INCLUDED */

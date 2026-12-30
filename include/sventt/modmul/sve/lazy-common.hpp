// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2026 Yukimasa Sugizaki

#ifndef SVENTT_MODMUL_SVE_LAZY_COMMON_HPP_INCLUDED
#define SVENTT_MODMUL_SVE_LAZY_COMMON_HPP_INCLUDED

#include <cstdint>

#include <arm_sve.h>

#include "sventt/common/sve.hpp"
#include "sventt/lazy.hpp"

namespace sventt {
namespace sve {
namespace lazy {

template <class modulus_type>
[[gnu::always_inline]] inline svuint64_t
reduce_modulus(const svuint64_t x) noexcept {
  constexpr std::uint64_t N{modulus_type::get_modulus()};
  const svbool_t ptrue{svptrue_b8()};
  const svuint64_t Nvec{svdup_u64(N)};
  return svmin_x(ptrue, x, svsub_x(ptrue, x, Nvec));
}

template <class modmul_type>
[[gnu::always_inline]] inline svuint64_t
reduce_bound(const svuint64_t x) noexcept {
  using modulus_type = typename modmul_type::modulus_type;
  constexpr std::uint64_t step{
      sventt::lazy::get_bound_modulus<modulus_type>(modmul_type::get_bound())};
  const svbool_t ptrue{svptrue_b8()};
  const svuint64_t offset{svdup_u64(step)};
  return svmin_x(ptrue, x, svsub_x(ptrue, x, offset));
}

template <class modmul_type>
[[gnu::always_inline]] inline void butterfly_forward(svuint64_t &x0,
                                                     svuint64_t &x1) noexcept {
  using modulus_type = typename modmul_type::modulus_type;
  constexpr std::uint64_t step{
      sventt::lazy::get_bound_modulus<modulus_type>(modmul_type::get_bound())};
  const svbool_t ptrue{svptrue_b8()};
  const svuint64_t offset{svdup_u64(step)};

  const svuint64_t sum{svadd_x(ptrue, x0, x1)};
  const svuint64_t diff{svadd_x(ptrue, svsub_x(ptrue, x0, x1), offset)};

  x0 = reduce_bound<modmul_type>(sum);
  x1 = reduce_bound<modmul_type>(diff);
}

template <class modmul_type>
[[gnu::always_inline]] inline void
butterfly_forward(svuint64_t &x0, svuint64_t &x1, const svuint64_t w,
                  const svuint64_t wp) noexcept {
  using modulus_type = typename modmul_type::modulus_type;
  constexpr std::uint64_t bound{modmul_type::get_bound()};
  constexpr std::uint64_t step{
      sventt::lazy::get_bound_modulus<modulus_type>(bound)};
  const svbool_t ptrue{svptrue_b8()};
  const svuint64_t offset{svdup_u64(step)};

  const svuint64_t sum{svadd_x(ptrue, x0, x1)};
  const svuint64_t diff{svadd_x(ptrue, svsub_x(ptrue, x0, x1), offset)};

  svuint64_t y0{reduce_bound<modmul_type>(sum)};
  svuint64_t y1{modmul_type::multiply_lazy(diff, w, wp)};
  if constexpr (bound < 2) {
    y1 = reduce_bound<modmul_type>(y1);
  }

  x0 = y0;
  x1 = y1;
}

template <class modmul_type>
[[gnu::always_inline]] inline void
butterfly_forward(svuint64_t &x0, svuint64_t &x1, const svuint64_t w0,
                  const svuint64_t w0p, const svuint64_t w1,
                  const svuint64_t w1p) noexcept {
  using modulus_type = typename modmul_type::modulus_type;
  constexpr std::uint64_t bound{modmul_type::get_bound()};
  constexpr std::uint64_t step{
      sventt::lazy::get_bound_modulus<modulus_type>(bound)};
  const svbool_t ptrue{svptrue_b8()};
  const svuint64_t offset{svdup_u64(step)};

  const svuint64_t sum{svadd_x(ptrue, x0, x1)};
  const svuint64_t diff{svadd_x(ptrue, svsub_x(ptrue, x0, x1), offset)};

  svuint64_t y0{modmul_type::multiply_lazy(sum, w0, w0p)};
  svuint64_t y1{modmul_type::multiply_lazy(diff, w1, w1p)};
  if constexpr (bound < 2) {
    y0 = reduce_bound<modmul_type>(y0);
    y1 = reduce_bound<modmul_type>(y1);
  }

  x0 = y0;
  x1 = y1;
}

template <class modmul_type>
[[gnu::always_inline]] inline void butterfly_inverse(svuint64_t &x0,
                                                     svuint64_t &x1) noexcept {
  butterfly_forward<modmul_type>(x0, x1);
}

template <class modmul_type>
[[gnu::always_inline]] inline void
butterfly_inverse(svuint64_t &x0, svuint64_t &x1, const svuint64_t w,
                  const svuint64_t wp) noexcept {
  constexpr std::uint64_t bound{modmul_type::get_bound()};

  x1 = modmul_type::multiply_lazy(x1, w, wp);
  if constexpr (bound < 2) {
    x1 = reduce_bound<modmul_type>(x1);
  }

  butterfly_forward<modmul_type>(x0, x1);
}

} // namespace lazy
} // namespace sve
} // namespace sventt

#endif /* SVENTT_MODMUL_SVE_LAZY_COMMON_HPP_INCLUDED */

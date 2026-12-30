// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2026 Yukimasa Sugizaki

#ifndef SVENTT_MODMUL_SVE_LAZY_FIXED_POINT_64_HPP_INCLUDED
#define SVENTT_MODMUL_SVE_LAZY_FIXED_POINT_64_HPP_INCLUDED

#include <cstdint>

#include <arm_sve.h>

#include "sventt/common/sve.hpp"
#include "sventt/lazy.hpp"
#include "sventt/modmul/sve/lazy-common.hpp"

namespace sventt {

template <class modulus_type_> class LazyFixedPoint64SVE {

public:
  using modulus_type = modulus_type_;
  static constexpr bool is_lazy = true;

private:
  static constexpr std::uint64_t N{modulus_type::get_modulus()};
  static constexpr typename modulus_type::shoup_inverse_type N_inv{
      modulus_type::get_shoup_inverse()};

  static_assert(lazy::supports_modulus<modulus_type>(),
                "Lazy modmul requires an odd modulus with bit width <= 63");

public:
  static constexpr std::uint64_t get_bound(void) {
    return lazy::get_default_bound<modulus_type>();
  }

  static constexpr std::uint64_t to_montgomery(const std::uint64_t b) {
    return b;
  }

  static constexpr std::uint64_t from_montgomery(const std::uint64_t b) {
    return b;
  }

  static svuint64_t to_montgomery(const svuint64_t b) noexcept { return b; }

  static svuint64_t from_montgomery(const svuint64_t b) noexcept { return b; }

  [[gnu::always_inline]] static inline svuint64_t
  precompute(const svuint64_t b) noexcept {
    const svbool_t ptrue{svptrue_b8()};
    const svuint64_t one{svdup_u64(1)};
    const svuint64_t Nvec{svdup_u64(N)};

    svuint64_t bp{svmulh_x(ptrue, b, N_inv.modulus_inverse_lo)};
    bp = svmla_x(ptrue, bp, b, N_inv.modulus_inverse_hi);
    const svuint64_t bp1{svadd_x(ptrue, bp, one)};
    const svuint64_t hi{svmulh_x(ptrue, bp1, Nvec)};
    const svbool_t mask{svcmplt(ptrue, hi, b)};
    return svadd_m(mask, bp, one);
  }

  static std::uint64_t precompute(const std::uint64_t b) {
    const svbool_t pfirst{svptrue_pat_b64(SV_VL1)};
    return svlastb(pfirst, precompute(svdup_u64(b)));
  }

  [[gnu::always_inline]] static inline svuint64_t
  multiply_lazy(const svuint64_t a, const svuint64_t b,
                const svuint64_t bp) noexcept {
    const svbool_t ptrue{svptrue_b8()};
    const svuint64_t q{svmulh_x(ptrue, a, bp)};
    const svuint64_t ab{svmul_x(ptrue, a, b)};
    return svmls_x(ptrue, ab, q, N);
  }

  template <bool do_correction = true>
  static svuint64_t multiply(const svuint64_t a, const svuint64_t b) {
    return multiply(a, b, precompute(b));
  }

  static svuint64_t multiply(const svuint64_t a, const svuint64_t b,
                             const svuint64_t bp) {
    return multiply_lazy(a, b, bp);
  }

  [[gnu::always_inline]] static inline svuint64_t
  multiply_normalize(const svuint64_t a, const svuint64_t b,
                     const svuint64_t bp) noexcept {
    return sve::lazy::reduce_modulus<modulus_type>(multiply_lazy(a, b, bp));
  }

  [[gnu::always_inline]] static inline svuint64_t
  multiply_normalize(const svuint64_t a, const svuint64_t b) noexcept {
    return multiply_normalize(a, b, precompute(b));
  }

  [[gnu::always_inline]] static inline void
  butterfly_forward(svuint64_t &x0, svuint64_t &x1) noexcept {
    sve::lazy::butterfly_forward<LazyFixedPoint64SVE>(x0, x1);
  }

  [[gnu::always_inline]] static inline void
  butterfly_forward(svuint64_t &x0, svuint64_t &x1, const svuint64_t w,
                    const svuint64_t wp) noexcept {
    sve::lazy::butterfly_forward<LazyFixedPoint64SVE>(x0, x1, w, wp);
  }

  [[gnu::always_inline]] static inline void
  butterfly_forward(svuint64_t &x0, svuint64_t &x1, const svuint64_t w0,
                    const svuint64_t w0p, const svuint64_t w1,
                    const svuint64_t w1p) noexcept {
    sve::lazy::butterfly_forward<LazyFixedPoint64SVE>(x0, x1, w0, w0p, w1, w1p);
  }

  [[gnu::always_inline]] static inline void
  butterfly_inverse(svuint64_t &x0, svuint64_t &x1) noexcept {
    sve::lazy::butterfly_inverse<LazyFixedPoint64SVE>(x0, x1);
  }

  [[gnu::always_inline]] static inline void
  butterfly_inverse(svuint64_t &x0, svuint64_t &x1, const svuint64_t w,
                    const svuint64_t wp) noexcept {
    sve::lazy::butterfly_inverse<LazyFixedPoint64SVE>(x0, x1, w, wp);
  }
};

} // namespace sventt

#endif /* SVENTT_MODMUL_SVE_LAZY_FIXED_POINT_64_HPP_INCLUDED */

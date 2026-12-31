// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2026 Yukimasa Sugizaki

#ifndef SVENTT_MODMUL_ASIMD_LAZY_P_ADIC_INTERLEAVE_64_HPP_INCLUDED
#define SVENTT_MODMUL_ASIMD_LAZY_P_ADIC_INTERLEAVE_64_HPP_INCLUDED

#include <bit>
#include <cstdint>

#include <arm_neon.h>

#include "sventt/common/asimd.hpp"
#include "sventt/lazy.hpp"
#include "sventt/modmul/asimd/lazy-common.hpp"
#include "sventt/options.hpp"

namespace sventt {

struct LazyPAdicInterleave64ASIMD : option::LazyModmulMixin {
  template <auto Options = OptionSet{}> class Layer {
    static_assert(
        validate_options_v<Options, LazyPAdicInterleave64ASIMD::option_keys>,
        "invalid option passed to LazyPAdicInterleave64ASIMD");

  public:
    using modulus_type = option_type_t<Options, option_key::ModulusType>;
    static constexpr std::uint64_t bound{
        option_value_or<Options, option_key::LazyBound,
                        lazy::get_default_bound<modulus_type>()>};
    static_assert(bound >= 1 && static_cast<unsigned __int128>(2) * bound *
                                        modulus_type::get_modulus() <=
                                    UINT64_MAX,
                  "Lazy bound must leave room for sums and differences "
                  "below 2^64");
    static constexpr bool is_lazy = true;

  private:
    static constexpr std::uint64_t N{modulus_type::get_modulus()};
    static constexpr std::uint64_t step{bound * N};
    static constexpr std::uint64_t R_mod_N{static_cast<std::uint64_t>(
        (static_cast<unsigned __int128>(UINT64_C(1)) << 64) % N)};
    static constexpr std::uint64_t R2_mod_N{
        modulus_type::multiply(R_mod_N, R_mod_N)};
    static constexpr bool use_input_limited_path{
        std::bit_width(N) <= 62 ? step <= 2 * N : step <= N};

    static_assert(lazy::supports_modulus<modulus_type>(),
                  "Lazy modmul requires an odd modulus with bit width <= 63");
    static_assert((N & UINT64_C(0xffff'ffff)) == 1);

    [[gnu::always_inline]] static inline uint64x2_t
    multiply_lazy_no_final(const uint64x2_t a, const uint64x2_t b) noexcept {
      const uint64x2_t Nvec{asimd::set1(N)};
      const uint64x2_t N1vec{asimd::set1(N >> 32)};
      const uint64x2_t a1{vshrq_n_u64(a, 32)};
      const uint64x2_t b1{vshrq_n_u64(b, 32)};
      const uint64x2_t a0b0{asimd::mul_epu32(a, b)};
      const uint64x2_t a1b0{asimd::mul_epu32(a1, b)};
      const uint64x2_t a0b1{asimd::mul_epu32(a, b1)};
      const uint64x2_t a1b1{asimd::mul_epu32(a1, b1)};

      uint64x2_t c{
          vsubq_u64(vaddq_u64(vaddq_u64(vshrq_n_u64(a0b0, 32), Nvec), a0b1),
                    asimd::mul_epu32(a0b0, N1vec))};
      if constexpr (std::bit_width(N) >= 63) {
        c = asimd::min_epu64(c, vsubq_u64(c, Nvec));
      }
      c = vaddq_u64(c, a1b0);
      return vaddq_u64(vaddq_u64(vshrq_n_u64(c, 32), Nvec),
                       vsubq_u64(a1b1, asimd::mul_epu32(c, N1vec)));
    }

  public:
    static constexpr std::uint64_t get_bound(void) { return bound; }

    static constexpr std::uint64_t to_montgomery(const std::uint64_t b) {
      return modulus_type::multiply(b, -N);
    }

    static constexpr std::uint64_t from_montgomery(const std::uint64_t b) {
      return modulus_type::multiply(b, modulus_type::invert(-N));
    }

    static uint64x2_t to_montgomery(const uint64x2_t b) noexcept {
      return multiply_normalize(b, asimd::set1(R2_mod_N));
    }

    static uint64x2_t from_montgomery(const uint64x2_t b) noexcept {
      return multiply_normalize(b, asimd::set1(1));
    }

    static constexpr std::uint64_t precompute(const std::uint64_t b) {
      return b;
    }

    [[gnu::always_inline]] static inline uint64x2_t
    precompute(const uint64x2_t b) noexcept {
      return b;
    }

    [[gnu::always_inline]] static inline uint64x2_t
    multiply_lazy(const uint64x2_t a, const uint64x2_t b,
                  const uint64x2_t bp) noexcept {
      (void)bp;
      const uint64x2_t Nvec{asimd::set1(N)};
      const uint64x2_t N1vec{asimd::set1(N >> 32)};
      const uint64x2_t a1{vshrq_n_u64(a, 32)};
      const uint64x2_t b1{vshrq_n_u64(b, 32)};
      const uint64x2_t a0b0{asimd::mul_epu32(a, b)};
      const uint64x2_t a1b0{asimd::mul_epu32(a1, b)};
      const uint64x2_t a0b1{asimd::mul_epu32(a, b1)};
      const uint64x2_t a1b1{asimd::mul_epu32(a1, b1)};

      uint64x2_t c{
          vsubq_u64(vaddq_u64(vaddq_u64(vshrq_n_u64(a0b0, 32), Nvec), a0b1),
                    asimd::mul_epu32(a0b0, N1vec))};
      if constexpr (std::bit_width(N) >= 63) {
        c = asimd::min_epu64(c, vsubq_u64(c, Nvec));
      }

      const uint64x2_t sum{vaddq_u64(c, a1b0)};
      const uint64x2_t carry_mask{asimd::cmplt_epu64(sum, c)};
      const uint64x2_t out{
          vaddq_u64(vaddq_u64(vshrq_n_u64(sum, 32), Nvec),
                    vsubq_u64(a1b1, asimd::mul_epu32(sum, N1vec)))};
      return vaddq_u64(out,
                       vandq_u64(carry_mask, asimd::set1(UINT64_C(1) << 32)));
    }

    template <PrecomputeMode = PrecomputeMode::exact>
    static uint64x2_t multiply(const uint64x2_t a,
                               const uint64x2_t b) noexcept {
      return multiply(a, b, precompute(b));
    }

    static uint64x2_t multiply(const uint64x2_t a, const uint64x2_t b,
                               const uint64x2_t bp) noexcept {
      return multiply_lazy(a, b, bp);
    }

    [[gnu::always_inline]] static inline uint64x2_t
    multiply_normalize(const uint64x2_t a, const uint64x2_t b,
                       const uint64x2_t bp) noexcept {
      return asimd::lazy::reduce_modulus<modulus_type>(multiply_lazy(a, b, bp));
    }

    [[gnu::always_inline]] static inline uint64x2_t
    multiply_normalize(const uint64x2_t a, const uint64x2_t b) noexcept {
      return multiply_normalize(a, b, precompute(b));
    }

    [[gnu::always_inline]] static inline void
    butterfly_forward(uint64x2_t &x0, uint64x2_t &x1) noexcept {
      asimd::lazy::butterfly_forward<Layer>(x0, x1);
    }

    [[gnu::always_inline]] static inline void
    butterfly_forward(uint64x2_t &x0, uint64x2_t &x1, const uint64x2_t w,
                      const uint64x2_t wp) noexcept {
      if constexpr (use_input_limited_path) {
        const uint64x2_t offset{asimd::set1(step)};
        const uint64x2_t sum{vaddq_u64(x0, x1)};
        const uint64x2_t diff{vaddq_u64(vsubq_u64(x0, x1), offset)};
        const uint64x2_t reduced_sum{asimd::lazy::reduce_bound<Layer>(sum)};
        const uint64x2_t reduced_diff{asimd::lazy::reduce_bound<Layer>(diff)};
        uint64x2_t y1{multiply_lazy_no_final(reduced_diff, w)};
        if constexpr (bound < 2) {
          y1 = asimd::lazy::reduce_bound<Layer>(y1);
        }
        x0 = reduced_sum;
        x1 = y1;
      } else {
        asimd::lazy::butterfly_forward<Layer>(x0, x1, w, wp);
      }
    }

    [[gnu::always_inline]] static inline void
    butterfly_forward(uint64x2_t &x0, uint64x2_t &x1, const uint64x2_t w0,
                      const uint64x2_t w0p, const uint64x2_t w1,
                      const uint64x2_t w1p) noexcept {
      if constexpr (use_input_limited_path) {
        const uint64x2_t offset{asimd::set1(step)};
        const uint64x2_t sum{vaddq_u64(x0, x1)};
        const uint64x2_t diff{vaddq_u64(vsubq_u64(x0, x1), offset)};
        const uint64x2_t reduced_sum{asimd::lazy::reduce_bound<Layer>(sum)};
        const uint64x2_t reduced_diff{asimd::lazy::reduce_bound<Layer>(diff)};
        uint64x2_t y0{multiply_lazy_no_final(reduced_sum, w0)};
        uint64x2_t y1{multiply_lazy_no_final(reduced_diff, w1)};
        if constexpr (bound < 2) {
          y0 = asimd::lazy::reduce_bound<Layer>(y0);
          y1 = asimd::lazy::reduce_bound<Layer>(y1);
        }
        x0 = y0;
        x1 = y1;
      } else {
        asimd::lazy::butterfly_forward<Layer>(x0, x1, w0, w0p, w1, w1p);
      }
    }

    [[gnu::always_inline]] static inline void
    butterfly_inverse(uint64x2_t &x0, uint64x2_t &x1) noexcept {
      asimd::lazy::butterfly_inverse<Layer>(x0, x1);
    }

    [[gnu::always_inline]] static inline void
    butterfly_inverse(uint64x2_t &x0, uint64x2_t &x1, const uint64x2_t w,
                      const uint64x2_t wp) noexcept {
      if constexpr (use_input_limited_path) {
        x1 = multiply_lazy_no_final(x1, w);
        if constexpr (bound < 2) {
          x1 = asimd::lazy::reduce_bound<Layer>(x1);
        }
        butterfly_forward(x0, x1);
      } else {
        asimd::lazy::butterfly_inverse<Layer>(x0, x1, w, wp);
      }
    }
  };
};

} // namespace sventt

#endif /* SVENTT_MODMUL_ASIMD_LAZY_P_ADIC_INTERLEAVE_64_HPP_INCLUDED */

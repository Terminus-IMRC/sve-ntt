// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2026 Yukimasa Sugizaki

#ifndef SVENTT_MODMUL_ASIMD_LAZY_FIXED_POINT_64_HPP_INCLUDED
#define SVENTT_MODMUL_ASIMD_LAZY_FIXED_POINT_64_HPP_INCLUDED

#include <cstdint>

#include <arm_neon.h>

#include "sventt/common/asimd.hpp"
#include "sventt/lazy.hpp"
#include "sventt/modmul/asimd/lazy-common.hpp"
#include "sventt/options.hpp"

namespace sventt {

struct LazyFixedPoint64ASIMD : option::LazyModmulMixin {
  template <auto Options = OptionSet{}> class Layer {
    static_assert(
        validate_options_v<Options, LazyFixedPoint64ASIMD::option_keys>,
        "invalid option passed to LazyFixedPoint64ASIMD");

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
    static constexpr typename modulus_type::shoup_inverse_type N_inv{
        modulus_type::get_shoup_inverse()};

    static_assert(lazy::supports_modulus<modulus_type>(),
                  "Lazy modmul requires an odd modulus with bit width <= 63");

  public:
    static constexpr std::uint64_t get_bound(void) { return bound; }

    static constexpr std::uint64_t to_montgomery(const std::uint64_t b) {
      return b;
    }

    static constexpr std::uint64_t from_montgomery(const std::uint64_t b) {
      return b;
    }

    static uint64x2_t to_montgomery(const uint64x2_t b) noexcept { return b; }

    static uint64x2_t from_montgomery(const uint64x2_t b) noexcept { return b; }

    static constexpr std::uint64_t precompute(const std::uint64_t b) {
      const unsigned __int128 N_inv128{
          (static_cast<unsigned __int128>(N_inv.modulus_inverse_hi) << 64) |
          N_inv.modulus_inverse_lo};
      const std::uint64_t bp{static_cast<std::uint64_t>(
          static_cast<unsigned __int128>(b) * N_inv128 >> 64)};
      const std::uint64_t hi{static_cast<std::uint64_t>(
          (static_cast<unsigned __int128>(bp) + 1) * N >> 64)};
      return (hi < b) ? (bp + 1) : bp;
    }

    [[gnu::always_inline]] static inline uint64x2_t
    precompute(const uint64x2_t b) noexcept {
      const uint64x2_t Nvec{asimd::set1(N)};
      const uint64x2_t one{asimd::set1(1)};
      uint64x2_t bp{vaddq_u64(
          asimd::mulhi_epu64(b, asimd::set1(N_inv.modulus_inverse_lo)),
          asimd::modular::mullo_epu64_const<N_inv.modulus_inverse_hi>(b))};
      const uint64x2_t bp1{vaddq_u64(bp, one)};
      const uint64x2_t hi{asimd::mulhi_epu64(bp1, Nvec)};
      const uint64x2_t mask{asimd::cmplt_epu64(hi, b)};
      return asimd::mask_add_epi64(bp, mask, one);
    }

    [[gnu::always_inline]] static inline uint64x2_t
    multiply_lazy(const uint64x2_t a, const uint64x2_t b,
                  const uint64x2_t bp) noexcept {
      const uint64x2_t q{asimd::mulhi_epu64(a, bp)};
      const uint64x2_t ab{asimd::mullo_epu64(a, b)};
      return vsubq_u64(ab, asimd::modular::mullo_epu64_const<N>(q));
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
      asimd::lazy::butterfly_forward<Layer>(x0, x1, w, wp);
    }

    [[gnu::always_inline]] static inline void
    butterfly_forward(uint64x2_t &x0, uint64x2_t &x1, const uint64x2_t w0,
                      const uint64x2_t w0p, const uint64x2_t w1,
                      const uint64x2_t w1p) noexcept {
      asimd::lazy::butterfly_forward<Layer>(x0, x1, w0, w0p, w1, w1p);
    }

    [[gnu::always_inline]] static inline void
    butterfly_inverse(uint64x2_t &x0, uint64x2_t &x1) noexcept {
      asimd::lazy::butterfly_inverse<Layer>(x0, x1);
    }

    [[gnu::always_inline]] static inline void
    butterfly_inverse(uint64x2_t &x0, uint64x2_t &x1, const uint64x2_t w,
                      const uint64x2_t wp) noexcept {
      asimd::lazy::butterfly_inverse<Layer>(x0, x1, w, wp);
    }
  };
};

} // namespace sventt

#endif /* SVENTT_MODMUL_ASIMD_LAZY_FIXED_POINT_64_HPP_INCLUDED */

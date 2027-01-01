// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2026 Yukimasa Sugizaki

#ifndef SVENTT_LAYER_SCALAR_LAZY_RADIX_EIGHT_HPP_INCLUDED
#define SVENTT_LAYER_SCALAR_LAZY_RADIX_EIGHT_HPP_INCLUDED

#include <cstdint>

#include "sventt/layer/scalar/lazy-common.hpp"
#include "sventt/options.hpp"
#include "sventt/vector.hpp"

namespace sventt {

struct LazyRadixEightScalar : option::LazyRadixScalarMixin {
  template <auto Options = OptionSet{}> class Layer {
    static_assert(
        validate_options_v<Options, LazyRadixEightScalar::option_keys>,
        "invalid option passed to LazyRadixEightScalar");

  public:
    using modmul_type = option_type_t<Options, option_key::ModularMultiplier>;
    using modulus_type = typename modmul_type::modulus_type;
    static constexpr std::uint64_t m{
        option_value<Options, option_key::TransformLength>};
    static constexpr std::uint64_t n{
        option_value<Options, option_key::StageLength>};
    static constexpr std::uint64_t inverse_factor{
        option_value_or<Options, option_key::InverseFactor, UINT64_C(1)>};
    static constexpr std::uint64_t bound{
        option_value_or<Options, option_key::LazyBound,
                        lazy::get_default_bound<modulus_type>()>};

    static constexpr std::uint64_t get_radix(void) { return 8; }

    static constexpr std::uint64_t get_m(void) { return m; }

    static constexpr std::uint64_t get_n(void) { return n; }

    static constexpr std::uint64_t get_bound(void) { return bound; }

    static_assert(n >= get_radix());
    static_assert(modmul_type::is_lazy);
    static_assert(lazy::supports_modulus<modulus_type>());
    static_assert(bound == modmul_type::get_bound());

  private:
    using ops = scalar_lazy::operations<modmul_type, bound>;

  public:
    template <class vector_type> static void prepare_forward(vector_type &aux) {
      const std::uint64_t omega_n{modulus_type::get_root_forward(n)};
      aux.push_back(modmul_type::to_montgomery(omega_n));
    }

    static void compute_forward(std::uint64_t *const dst,
                                const std::uint64_t *const src,
                                const std::byte *&aux) {
      constexpr std::uint64_t unity{modmul_type::to_montgomery(1)};
      constexpr std::uint64_t omega_n81{
          modmul_type::to_montgomery(modulus_type::get_root_forward(8))};
      constexpr std::uint64_t omega_n82{
          modmul_type::to_montgomery(modulus_type::get_root_forward(4))};
      constexpr std::uint64_t omega_n83{modmul_type::from_montgomery(
          modulus_type::multiply(omega_n81, omega_n82))};
      const std::uint64_t omega_n{
          pointer_utility::get_and_advance<std::uint64_t>(aux)};
      const std::uint64_t omega_n_precomp{
          modmul_type::precompute_lazy(omega_n)};
      std::uint64_t omega_i{unity}, omega_i_n81{omega_n81},
          omega_i_n82{omega_n82}, omega_i_n83{omega_n83}, omega_2i{unity},
          omega_2i_n41{omega_n82}, omega_4i{unity};
      for (std::uint64_t i{}; i < n / 8; ++i) {
        const std::uint64_t omega_n82_precomp{
            modmul_type::precompute_lazy(omega_n82)};
        const std::uint64_t omega_i_precomp{
            modmul_type::precompute_lazy(omega_i)},
            omega_i_n81_precomp{modmul_type::precompute_lazy(omega_i_n81)},
            omega_i_n82_precomp{modmul_type::precompute_lazy(omega_i_n82)},
            omega_i_n83_precomp{modmul_type::precompute_lazy(omega_i_n83)},
            omega_2i_precomp{modmul_type::precompute_lazy(omega_2i)},
            omega_2i_n41_precomp{modmul_type::precompute_lazy(omega_2i_n41)},
            omega_4i_precomp{modmul_type::precompute_lazy(omega_4i)};
        for (std::uint64_t j{}; j < m; j += n) {
          const std::uint64_t x0{src[i + j + n / 8 * 0]},
              x1{src[i + j + n / 8 * 1]}, x2{src[i + j + n / 8 * 2]},
              x3{src[i + j + n / 8 * 3]}, x4{src[i + j + n / 8 * 4]},
              x5{src[i + j + n / 8 * 5]}, x6{src[i + j + n / 8 * 6]},
              x7{src[i + j + n / 8 * 7]};
          const std::uint64_t y0{ops::add(x0, x4)};
          const std::uint64_t y1{ops::add(x1, x5)};
          const std::uint64_t y2{ops::add(x2, x6)};
          const std::uint64_t y3{ops::add(x3, x7)};
          const std::uint64_t y4{
              ops::diff_multiply(x0, x4, omega_i, omega_i_precomp)};
          const std::uint64_t y5{
              ops::diff_multiply(x1, x5, omega_i_n81, omega_i_n81_precomp)};
          const std::uint64_t y6{
              ops::diff_multiply(x2, x6, omega_i_n82, omega_i_n82_precomp)};
          const std::uint64_t y7{
              ops::diff_multiply(x3, x7, omega_i_n83, omega_i_n83_precomp)};
          const std::uint64_t x0n{ops::add(y0, y2)};
          const std::uint64_t x1n{ops::add(y1, y3)};
          const std::uint64_t x2n{
              ops::diff_multiply(y0, y2, omega_2i, omega_2i_precomp)};
          const std::uint64_t x3n{
              ops::diff_multiply(y1, y3, omega_2i_n41, omega_2i_n41_precomp)};
          const std::uint64_t x4n{ops::add(y4, y6)};
          const std::uint64_t x5n{ops::add(y5, y7)};
          const std::uint64_t x6n{
              ops::diff_multiply(y4, y6, omega_2i, omega_2i_precomp)};
          const std::uint64_t x7n{
              ops::diff_multiply(y5, y7, omega_2i_n41, omega_2i_n41_precomp)};
          dst[i + j + n / 8 * 0] = ops::add(x0n, x1n);
          dst[i + j + n / 8 * 1] =
              ops::diff_multiply(x0n, x1n, omega_4i, omega_4i_precomp);
          dst[i + j + n / 8 * 2] = ops::add(x2n, x3n);
          dst[i + j + n / 8 * 3] =
              ops::diff_multiply(x2n, x3n, omega_4i, omega_4i_precomp);
          dst[i + j + n / 8 * 4] = ops::add(x4n, x5n);
          dst[i + j + n / 8 * 5] =
              ops::diff_multiply(x4n, x5n, omega_4i, omega_4i_precomp);
          dst[i + j + n / 8 * 6] = ops::add(x6n, x7n);
          dst[i + j + n / 8 * 7] =
              ops::diff_multiply(x6n, x7n, omega_4i, omega_4i_precomp);
        }
        omega_i = ops::normalize_twiddle(
            modmul_type::multiply(omega_i, omega_n, omega_n_precomp));
        omega_i_n81 = ops::normalize_twiddle(
            modmul_type::multiply(omega_i_n81, omega_n, omega_n_precomp));
        omega_i_n82 = ops::normalize_twiddle(
            modmul_type::multiply(omega_i_n82, omega_n, omega_n_precomp));
        omega_i_n83 = ops::normalize_twiddle(
            modmul_type::multiply(omega_i_n83, omega_n, omega_n_precomp));
        omega_2i =
            ops::normalize_twiddle(modmul_type::multiply(omega_i, omega_i));
        omega_2i_n41 = ops::normalize_twiddle(
            modmul_type::multiply(omega_2i, omega_n82, omega_n82_precomp));
        omega_4i =
            ops::normalize_twiddle(modmul_type::multiply(omega_2i, omega_2i));
      }
    }

    static void compute_forward(std::uint64_t *const dst,
                                const std::byte *&aux) {
      compute_forward(dst, dst, aux);
    }

    template <class vector_type> static void prepare_inverse(vector_type &aux) {
      if constexpr (n == get_radix()) {
        if constexpr (inverse_factor != 1) {
          const std::uint64_t m_inv{modulus_type::invert(inverse_factor)};
          const std::uint64_t omega_n81{modulus_type::get_root_inverse(8)};
          const std::uint64_t omega_n82{modulus_type::get_root_inverse(4)};
          const std::uint64_t omega_n83{
              modulus_type::multiply(omega_n81, omega_n82)};
          const std::uint64_t omega_n81_m_inv{
              modulus_type::multiply(omega_n81, m_inv)};
          const std::uint64_t omega_n82_m_inv{
              modulus_type::multiply(omega_n82, m_inv)};
          const std::uint64_t omega_n83_m_inv{
              modulus_type::multiply(omega_n83, m_inv)};
          aux.push_back(modmul_type::to_montgomery(m_inv));
          aux.push_back(modmul_type::to_montgomery(omega_n81_m_inv));
          aux.push_back(modmul_type::to_montgomery(omega_n82_m_inv));
          aux.push_back(modmul_type::to_montgomery(omega_n83_m_inv));
        }
      } else {
        static_assert(inverse_factor == 1);
        const std::uint64_t omega_n{modulus_type::get_root_inverse(n)};
        aux.push_back(modmul_type::to_montgomery(omega_n));
      }
    }

    static void compute_inverse(std::uint64_t *const dst,
                                const std::uint64_t *const src,
                                const std::byte *&aux) {
      constexpr std::uint64_t unity{modmul_type::to_montgomery(1)};
      constexpr std::uint64_t omega_n81{
          modmul_type::to_montgomery(modulus_type::get_root_inverse(8))};
      constexpr std::uint64_t omega_n82{
          modmul_type::to_montgomery(modulus_type::get_root_inverse(4))};
      constexpr std::uint64_t omega_n83{modmul_type::from_montgomery(
          modulus_type::multiply(omega_n81, omega_n82))};
      const std::uint64_t omega_n82_precomp{
          modmul_type::precompute_lazy(omega_n82)};
      if constexpr (n == get_radix()) {
        if constexpr (inverse_factor == 1) {
          const std::uint64_t omega_n81_precomp{
              modmul_type::precompute_lazy(omega_n81)};
          const std::uint64_t omega_n83_precomp{
              modmul_type::precompute_lazy(omega_n83)};
          for (std::uint64_t j{}; j < m; j += 8) {
            const std::uint64_t x0{src[j + 0]}, x1{src[j + 1]}, x2{src[j + 2]},
                x3{src[j + 3]}, x4{src[j + 4]}, x5{src[j + 5]}, x6{src[j + 6]},
                x7{src[j + 7]};
            const std::uint64_t y0{ops::add(x0, x1)};
            const std::uint64_t y1{ops::subtract(x0, x1)};
            const std::uint64_t y2{ops::add(x2, x3)};
            const std::uint64_t y3{
                ops::diff_multiply(x2, x3, omega_n82, omega_n82_precomp)};
            const std::uint64_t y4{ops::add(x4, x5)};
            const std::uint64_t y5{ops::subtract(x4, x5)};
            const std::uint64_t y6{ops::add(x6, x7)};
            const std::uint64_t y7{
                ops::diff_multiply(x6, x7, omega_n82, omega_n82_precomp)};
            const std::uint64_t x0n{ops::add(y0, y2)};
            const std::uint64_t x1n{ops::add(y1, y3)};
            const std::uint64_t x2n{ops::subtract(y0, y2)};
            const std::uint64_t x3n{ops::subtract(y1, y3)};
            const std::uint64_t x4n{ops::add(y4, y6)};
            const std::uint64_t x5n{
                ops::multiply(y5 + y7, omega_n81, omega_n81_precomp)};
            const std::uint64_t x6n{
                ops::diff_multiply(y4, y6, omega_n82, omega_n82_precomp)};
            const std::uint64_t x7n{
                ops::diff_multiply(y5, y7, omega_n83, omega_n83_precomp)};
            dst[j + 0] = ops::add(x0n, x4n);
            dst[j + 1] = ops::add(x1n, x5n);
            dst[j + 2] = ops::add(x2n, x6n);
            dst[j + 3] = ops::add(x3n, x7n);
            dst[j + 4] = ops::subtract(x0n, x4n);
            dst[j + 5] = ops::subtract(x1n, x5n);
            dst[j + 6] = ops::subtract(x2n, x6n);
            dst[j + 7] = ops::subtract(x3n, x7n);
          }
        } else {
          const std::uint64_t m_inv{
              pointer_utility::get_and_advance<std::uint64_t>(aux)};
          const std::uint64_t omega_n81_m_inv{
              pointer_utility::get_and_advance<std::uint64_t>(aux)};
          const std::uint64_t omega_n82_m_inv{
              pointer_utility::get_and_advance<std::uint64_t>(aux)};
          const std::uint64_t omega_n83_m_inv{
              pointer_utility::get_and_advance<std::uint64_t>(aux)};
          const std::uint64_t m_inv_precomp{
              modmul_type::precompute_lazy(m_inv)};
          const std::uint64_t omega_n81_m_inv_precomp{
              modmul_type::precompute_lazy(omega_n81_m_inv)};
          const std::uint64_t omega_n82_m_inv_precomp{
              modmul_type::precompute_lazy(omega_n82_m_inv)};
          const std::uint64_t omega_n83_m_inv_precomp{
              modmul_type::precompute_lazy(omega_n83_m_inv)};
          for (std::uint64_t j{}; j < m; j += 8) {
            const std::uint64_t x0{src[j + 0]}, x1{src[j + 1]}, x2{src[j + 2]},
                x3{src[j + 3]}, x4{src[j + 4]}, x5{src[j + 5]}, x6{src[j + 6]},
                x7{src[j + 7]};
            const std::uint64_t y0{
                ops::multiply(x0 + x1, m_inv, m_inv_precomp)};
            const std::uint64_t y1{
                ops::multiply(x0 - x1 + ops::step, m_inv, m_inv_precomp)};
            const std::uint64_t y2{
                ops::multiply(x2 + x3, m_inv, m_inv_precomp)};
            const std::uint64_t y3{ops::multiply(
                x2 - x3 + ops::step, omega_n82_m_inv, omega_n82_m_inv_precomp)};
            const std::uint64_t y4{ops::add(x4, x5)};
            const std::uint64_t y5{ops::subtract(x4, x5)};
            const std::uint64_t y6{ops::add(x6, x7)};
            const std::uint64_t y7{
                ops::diff_multiply(x6, x7, omega_n82, omega_n82_precomp)};
            const std::uint64_t x0n{ops::add(y0, y2)};
            const std::uint64_t x1n{ops::add(y1, y3)};
            const std::uint64_t x2n{ops::subtract(y0, y2)};
            const std::uint64_t x3n{ops::subtract(y1, y3)};
            const std::uint64_t x4n{
                ops::multiply(y4 + y6, m_inv, m_inv_precomp)};
            const std::uint64_t x5n{ops::multiply(y5 + y7, omega_n81_m_inv,
                                                  omega_n81_m_inv_precomp)};
            const std::uint64_t x6n{ops::diff_multiply(
                y4, y6, omega_n82_m_inv, omega_n82_m_inv_precomp)};
            const std::uint64_t x7n{ops::diff_multiply(
                y5, y7, omega_n83_m_inv, omega_n83_m_inv_precomp)};
            dst[j + 0] = ops::add(x0n, x4n);
            dst[j + 1] = ops::add(x1n, x5n);
            dst[j + 2] = ops::add(x2n, x6n);
            dst[j + 3] = ops::add(x3n, x7n);
            dst[j + 4] = ops::subtract(x0n, x4n);
            dst[j + 5] = ops::subtract(x1n, x5n);
            dst[j + 6] = ops::subtract(x2n, x6n);
            dst[j + 7] = ops::subtract(x3n, x7n);
          }
        }
      } else {
        const std::uint64_t omega_n{
            pointer_utility::get_and_advance<std::uint64_t>(aux)};
        const std::uint64_t omega_n_precomp{
            modmul_type::precompute_lazy(omega_n)};
        std::uint64_t omega_i{unity}, omega_i_n81{omega_n81},
            omega_i_n82{omega_n82}, omega_i_n83{omega_n83}, omega_2i{unity},
            omega_2i_n41{omega_n82}, omega_4i{unity};
        for (std::uint64_t i{}; i < n / 8; ++i) {
          const std::uint64_t omega_i_precomp{
              modmul_type::precompute_lazy(omega_i)},
              omega_i_n81_precomp{modmul_type::precompute_lazy(omega_i_n81)},
              omega_i_n82_precomp{modmul_type::precompute_lazy(omega_i_n82)},
              omega_i_n83_precomp{modmul_type::precompute_lazy(omega_i_n83)},
              omega_2i_precomp{modmul_type::precompute_lazy(omega_2i)},
              omega_2i_n41_precomp{modmul_type::precompute_lazy(omega_2i_n41)},
              omega_4i_precomp{modmul_type::precompute_lazy(omega_4i)};
          for (std::uint64_t j{}; j < m; j += n) {
            const std::uint64_t x0{src[i + j + n / 8 * 0]};
            const std::uint64_t x1{ops::multiply(src[i + j + n / 8 * 1],
                                                 omega_4i, omega_4i_precomp)};
            const std::uint64_t x2{src[i + j + n / 8 * 2]};
            const std::uint64_t x3{ops::multiply(src[i + j + n / 8 * 3],
                                                 omega_4i, omega_4i_precomp)};
            const std::uint64_t x4{src[i + j + n / 8 * 4]};
            const std::uint64_t x5{ops::multiply(src[i + j + n / 8 * 5],
                                                 omega_4i, omega_4i_precomp)};
            const std::uint64_t x6{src[i + j + n / 8 * 6]};
            const std::uint64_t x7{ops::multiply(src[i + j + n / 8 * 7],
                                                 omega_4i, omega_4i_precomp)};
            const std::uint64_t y0{ops::add(x0, x1)};
            const std::uint64_t y1{ops::subtract(x0, x1)};
            const std::uint64_t y2{
                ops::multiply(x2 + x3, omega_2i, omega_2i_precomp)};
            const std::uint64_t y3{
                ops::diff_multiply(x2, x3, omega_2i_n41, omega_2i_n41_precomp)};
            const std::uint64_t y4{ops::add(x4, x5)};
            const std::uint64_t y5{ops::subtract(x4, x5)};
            const std::uint64_t y6{
                ops::multiply(x6 + x7, omega_2i, omega_2i_precomp)};
            const std::uint64_t y7{
                ops::diff_multiply(x6, x7, omega_2i_n41, omega_2i_n41_precomp)};
            const std::uint64_t x0n{ops::add(y0, y2)};
            const std::uint64_t x1n{ops::add(y1, y3)};
            const std::uint64_t x2n{ops::subtract(y0, y2)};
            const std::uint64_t x3n{ops::subtract(y1, y3)};
            const std::uint64_t x4n{
                ops::multiply(y4 + y6, omega_i, omega_i_precomp)};
            const std::uint64_t x5n{
                ops::multiply(y5 + y7, omega_i_n81, omega_i_n81_precomp)};
            const std::uint64_t x6n{
                ops::diff_multiply(y4, y6, omega_i_n82, omega_i_n82_precomp)};
            const std::uint64_t x7n{
                ops::diff_multiply(y5, y7, omega_i_n83, omega_i_n83_precomp)};
            dst[i + j + n / 8 * 0] = ops::add(x0n, x4n);
            dst[i + j + n / 8 * 1] = ops::add(x1n, x5n);
            dst[i + j + n / 8 * 2] = ops::add(x2n, x6n);
            dst[i + j + n / 8 * 3] = ops::add(x3n, x7n);
            dst[i + j + n / 8 * 4] = ops::subtract(x0n, x4n);
            dst[i + j + n / 8 * 5] = ops::subtract(x1n, x5n);
            dst[i + j + n / 8 * 6] = ops::subtract(x2n, x6n);
            dst[i + j + n / 8 * 7] = ops::subtract(x3n, x7n);
          }
          omega_i = ops::normalize_twiddle(
              modmul_type::multiply(omega_i, omega_n, omega_n_precomp));
          omega_i_n81 = ops::normalize_twiddle(
              modmul_type::multiply(omega_i_n81, omega_n, omega_n_precomp));
          omega_i_n82 = ops::normalize_twiddle(
              modmul_type::multiply(omega_i_n82, omega_n, omega_n_precomp));
          omega_i_n83 = ops::normalize_twiddle(
              modmul_type::multiply(omega_i_n83, omega_n, omega_n_precomp));
          omega_2i =
              ops::normalize_twiddle(modmul_type::multiply(omega_i, omega_i));
          omega_2i_n41 = ops::normalize_twiddle(
              modmul_type::multiply(omega_2i, omega_n82, omega_n82_precomp));
          omega_4i =
              ops::normalize_twiddle(modmul_type::multiply(omega_2i, omega_2i));
        }
      }
    }

    static void compute_inverse(std::uint64_t *const dst,
                                const std::byte *&aux) {
      compute_inverse(dst, dst, aux);
    }
  };
};

} // namespace sventt

#endif /* SVENTT_LAYER_SCALAR_LAZY_RADIX_EIGHT_HPP_INCLUDED */

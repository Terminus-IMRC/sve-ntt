// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2026 Yukimasa Sugizaki

#ifndef SVENTT_LAYER_SCALAR_LAZY_RADIX_FOUR_HPP_INCLUDED
#define SVENTT_LAYER_SCALAR_LAZY_RADIX_FOUR_HPP_INCLUDED

#include <cstdint>

#include "sventt/layer/scalar/lazy-common.hpp"
#include "sventt/options.hpp"
#include "sventt/vector.hpp"

namespace sventt {

struct LazyRadixFourScalar : option::LazyRadixScalarMixin {
  template <auto Options = OptionSet{}> class Layer {
    static_assert(validate_options_v<Options, LazyRadixFourScalar::option_keys>,
                  "invalid option passed to LazyRadixFourScalar");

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

    static constexpr std::uint64_t get_radix(void) { return 4; }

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
      constexpr std::uint64_t omega_n4{
          modmul_type::to_montgomery(modulus_type::get_root_forward(4))};
      const std::uint64_t omega_n{
          pointer_utility::get_and_advance<std::uint64_t>(aux)};
      const std::uint64_t omega_n_precomp{
          modmul_type::precompute_lazy(omega_n)};
      std::uint64_t omega_i{unity}, omega_i_n4{omega_n4}, omega_2i{unity};
      for (std::uint64_t i{}; i < n / 4; ++i) {
        const std::uint64_t omega_i_precomp{
            modmul_type::precompute_lazy(omega_i)},
            omega_i_n4_precomp{modmul_type::precompute_lazy(omega_i_n4)},
            omega_2i_precomp{modmul_type::precompute_lazy(omega_2i)};
        for (std::uint64_t j{}; j < m; j += n) {
          const std::uint64_t x0{src[i + j + n / 4 * 0]},
              x1{src[i + j + n / 4 * 1]}, x2{src[i + j + n / 4 * 2]},
              x3{src[i + j + n / 4 * 3]};
          const std::uint64_t y0{ops::add(x0, x2)};
          const std::uint64_t y1{ops::add(x1, x3)};
          const std::uint64_t y2{
              ops::diff_multiply(x0, x2, omega_i, omega_i_precomp)};
          const std::uint64_t y3{
              ops::diff_multiply(x1, x3, omega_i_n4, omega_i_n4_precomp)};
          dst[i + j + n / 4 * 0] = ops::add(y0, y1);
          dst[i + j + n / 4 * 1] =
              ops::diff_multiply(y0, y1, omega_2i, omega_2i_precomp);
          dst[i + j + n / 4 * 2] = ops::add(y2, y3);
          dst[i + j + n / 4 * 3] =
              ops::diff_multiply(y2, y3, omega_2i, omega_2i_precomp);
        }
        omega_i = ops::normalize_twiddle(
            modmul_type::multiply(omega_i, omega_n, omega_n_precomp));
        omega_i_n4 = ops::normalize_twiddle(
            modmul_type::multiply(omega_i_n4, omega_n, omega_n_precomp));
        omega_2i =
            ops::normalize_twiddle(modmul_type::multiply(omega_i, omega_i));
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
          const std::uint64_t omega_n4{modulus_type::get_root_inverse(4)};
          const std::uint64_t omega_n4_m_inv{
              modulus_type::multiply(omega_n4, m_inv)};
          aux.push_back(modmul_type::to_montgomery(m_inv));
          aux.push_back(modmul_type::to_montgomery(omega_n4_m_inv));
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
      constexpr std::uint64_t omega_n4{
          modmul_type::to_montgomery(modulus_type::get_root_inverse(4))};
      if constexpr (n == get_radix()) {
        if constexpr (inverse_factor == 1) {
          const std::uint64_t omega_n4_precomp{
              modmul_type::precompute_lazy(omega_n4)};
          for (std::uint64_t j{}; j < m; j += 4) {
            const std::uint64_t x0{src[j + 0]}, x1{src[j + 1]}, x2{src[j + 2]},
                x3{src[j + 3]};
            const std::uint64_t y0{ops::add(x0, x1)};
            const std::uint64_t y1{ops::subtract(x0, x1)};
            const std::uint64_t y2{ops::add(x2, x3)};
            const std::uint64_t y3{
                ops::diff_multiply(x2, x3, omega_n4, omega_n4_precomp)};
            dst[j + 0] = ops::add(y0, y2);
            dst[j + 1] = ops::add(y1, y3);
            dst[j + 2] = ops::subtract(y0, y2);
            dst[j + 3] = ops::subtract(y1, y3);
          }
        } else {
          const std::uint64_t m_inv{
              pointer_utility::get_and_advance<std::uint64_t>(aux)};
          const std::uint64_t omega_n4_m_inv{
              pointer_utility::get_and_advance<std::uint64_t>(aux)};
          const std::uint64_t m_inv_precomp{
              modmul_type::precompute_lazy(m_inv)};
          const std::uint64_t omega_n4_m_inv_precomp{
              modmul_type::precompute_lazy(omega_n4_m_inv)};
          for (std::uint64_t j{}; j < m; j += 4) {
            const std::uint64_t x0{src[j + 0]}, x1{src[j + 1]}, x2{src[j + 2]},
                x3{src[j + 3]};
            const std::uint64_t y0{
                ops::multiply(x0 + x1, m_inv, m_inv_precomp)};
            const std::uint64_t y1{
                ops::multiply(x0 - x1 + ops::step, m_inv, m_inv_precomp)};
            const std::uint64_t y2{
                ops::multiply(x2 + x3, m_inv, m_inv_precomp)};
            const std::uint64_t y3{ops::multiply(
                x2 - x3 + ops::step, omega_n4_m_inv, omega_n4_m_inv_precomp)};
            dst[j + 0] = ops::add(y0, y2);
            dst[j + 1] = ops::add(y1, y3);
            dst[j + 2] = ops::subtract(y0, y2);
            dst[j + 3] = ops::subtract(y1, y3);
          }
        }
      } else {
        const std::uint64_t omega_n{
            pointer_utility::get_and_advance<std::uint64_t>(aux)};
        const std::uint64_t omega_n_precomp{
            modmul_type::precompute_lazy(omega_n)};
        std::uint64_t omega_i{unity}, omega_i_n4{omega_n4}, omega_2i{unity};
        for (std::uint64_t i{}; i < n / 4; ++i) {
          const std::uint64_t omega_i_precomp{
              modmul_type::precompute_lazy(omega_i)},
              omega_i_n4_precomp{modmul_type::precompute_lazy(omega_i_n4)},
              omega_2i_precomp{modmul_type::precompute_lazy(omega_2i)};
          for (std::uint64_t j{}; j < m; j += n) {
            const std::uint64_t x0{src[i + j + n / 4 * 0]};
            const std::uint64_t x1{ops::multiply(src[i + j + n / 4 * 1],
                                                 omega_2i, omega_2i_precomp)};
            const std::uint64_t x2{src[i + j + n / 4 * 2]};
            const std::uint64_t x3{ops::multiply(src[i + j + n / 4 * 3],
                                                 omega_2i, omega_2i_precomp)};
            const std::uint64_t y0{ops::add(x0, x1)};
            const std::uint64_t y1{ops::subtract(x0, x1)};
            const std::uint64_t y2{
                ops::multiply(x2 + x3, omega_i, omega_i_precomp)};
            const std::uint64_t y3{
                ops::diff_multiply(x2, x3, omega_i_n4, omega_i_n4_precomp)};
            dst[i + j + n / 4 * 0] = ops::add(y0, y2);
            dst[i + j + n / 4 * 1] = ops::add(y1, y3);
            dst[i + j + n / 4 * 2] = ops::subtract(y0, y2);
            dst[i + j + n / 4 * 3] = ops::subtract(y1, y3);
          }
          omega_i = ops::normalize_twiddle(
              modmul_type::multiply(omega_i, omega_n, omega_n_precomp));
          omega_i_n4 = ops::normalize_twiddle(
              modmul_type::multiply(omega_i_n4, omega_n, omega_n_precomp));
          omega_2i =
              ops::normalize_twiddle(modmul_type::multiply(omega_i, omega_i));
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

#endif /* SVENTT_LAYER_SCALAR_LAZY_RADIX_FOUR_HPP_INCLUDED */

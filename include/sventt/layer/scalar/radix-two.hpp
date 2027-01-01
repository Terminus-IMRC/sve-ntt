// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2025 Yukimasa Sugizaki

#ifndef SVENTT_LAYER_SCALAR_RADIX_TWO_HPP_INCLUDED
#define SVENTT_LAYER_SCALAR_RADIX_TWO_HPP_INCLUDED

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "sventt/options.hpp"
#include "sventt/vector.hpp"

namespace sventt {

struct RadixTwoScalar : option::RadixCommonMixin {
  template <auto Options = OptionSet{}> class Layer {
    static_assert(validate_options_v<Options, RadixTwoScalar::option_keys>,
                  "invalid option passed to RadixTwoScalar");

  public:
    using modmul_type = option_type_t<Options, option_key::ModularMultiplier>;
    using modulus_type = typename modmul_type::modulus_type;
    static constexpr std::uint64_t m{
        option_value<Options, option_key::TransformLength>};
    static constexpr std::uint64_t n{
        option_value<Options, option_key::StageLength>};
    static constexpr std::uint64_t inverse_factor{
        option_value_or<Options, option_key::InverseFactor, UINT64_C(1)>};

    static constexpr std::uint64_t get_radix(void) { return 2; }

    static constexpr std::uint64_t get_m(void) { return m; }

    static constexpr std::uint64_t get_n(void) { return n; }

    static_assert(n >= get_radix());
    static_assert(inverse_factor == 1 || n == get_radix(),
                  "Multiplying by inverse factor in intermediate layer is not "
                  "supported");

    template <class vector_type> static void prepare_forward(vector_type &aux) {
      const std::uint64_t omega_n{modulus_type::get_root_forward(n)};
      aux.push_back(modmul_type::to_montgomery(omega_n));
    }

    static void compute_forward(std::uint64_t *const dst,
                                const std::uint64_t *const src,
                                const std::byte *&aux) {
      constexpr std::uint64_t N{modulus_type::get_modulus()};
      constexpr std::uint64_t unity{modmul_type::to_montgomery(1)};
      const std::uint64_t omega_n{
          pointer_utility::get_and_advance<std::uint64_t>(aux)};
      const std::uint64_t omega_n_precomp{modmul_type::precompute(omega_n)};
      std::uint64_t omega_i{unity};
      for (std::uint64_t i{}; i < n / 2; ++i) {
        const std::uint64_t omega_i_precomp{modmul_type::precompute(omega_i)};
        for (std::uint64_t j{}; j < m; j += n) {
          std::uint64_t x0, x1, y0, y1;
          x0 = src[i + j + n / 2 * 0];
          x1 = src[i + j + n / 2 * 1];
          y0 = x0 + x1;
          y1 = modmul_type::multiply(x0 - x1 + N * 2, omega_i, omega_i_precomp);
          y0 = std::min(y0, y0 - N * 2);
          dst[i + j + n / 2 * 0] = y0;
          dst[i + j + n / 2 * 1] = y1;
        }
        omega_i = modmul_type::multiply(omega_i, omega_n, omega_n_precomp);
        omega_i = std::min(omega_i, omega_i - N);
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
          aux.push_back(modmul_type::to_montgomery(m_inv));
        }
      } else {
        const std::uint64_t omega_n{modulus_type::get_root_inverse(n)};
        aux.push_back(modmul_type::to_montgomery(omega_n));
      }
    }

    static void compute_inverse(std::uint64_t *const dst,
                                const std::uint64_t *const src,
                                const std::byte *&aux) {
      constexpr std::uint64_t N{modulus_type::get_modulus()};
      constexpr std::uint64_t unity{modmul_type::to_montgomery(1)};
      if constexpr (n == get_radix()) {
        if constexpr (inverse_factor == 1) {
          for (std::uint64_t j{}; j < m; j += 2) {
            std::uint64_t x0, x1, y0, y1;
            x0 = src[j + 0];
            x1 = src[j + 1];
            y0 = x0 + x1;
            y1 = x0 - x1;
            dst[j + 0] = std::min(y0, y0 - N * 2);
            dst[j + 1] = std::min(y1, y1 + N * 2);
          }
        } else {
          const std::uint64_t m_inv{
              pointer_utility::get_and_advance<std::uint64_t>(aux)};
          const std::uint64_t m_inv_precomp{modmul_type::precompute(m_inv)};
          for (std::uint64_t j{}; j < m; j += 2) {
            std::uint64_t x0, x1, y0, y1;
            x0 = src[j + 0];
            x1 = src[j + 1];
            y0 = modmul_type::multiply(x0 + x1, m_inv, m_inv_precomp);
            y1 = modmul_type::multiply(x0 - x1 + N * 2, m_inv, m_inv_precomp);
            dst[j + 0] = y0;
            dst[j + 1] = y1;
          }
        }
      } else {
        const std::uint64_t omega_n{
            pointer_utility::get_and_advance<std::uint64_t>(aux)};
        const std::uint64_t omega_n_precomp{modmul_type::precompute(omega_n)};
        std::uint64_t omega_i{unity};
        for (std::uint64_t i{}; i < n / 2; ++i) {
          const std::uint64_t omega_i_precomp{modmul_type::precompute(omega_i)};
          for (std::uint64_t j{}; j < m; j += n) {
            std::uint64_t x0, x1, y0, y1;
            x0 = src[i + j + n / 2 * 0];
            x1 = modmul_type::multiply(src[i + j + n / 2 * 1], omega_i,
                                       omega_i_precomp);
            y0 = x0 + x1;
            y1 = x0 - x1;
            dst[i + j + n / 2 * 0] = std::min(y0, y0 - N * 2);
            dst[i + j + n / 2 * 1] = std::min(y1, y1 + N * 2);
          }
          omega_i = modmul_type::multiply(omega_i, omega_n, omega_n_precomp);
          omega_i = std::min(omega_i, omega_i - N);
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

#endif /* SVENTT_LAYER_SCALAR_RADIX_TWO_HPP_INCLUDED */

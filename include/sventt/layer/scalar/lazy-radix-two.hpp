// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2026 Yukimasa Sugizaki

#ifndef SVENTT_LAYER_SCALAR_LAZY_RADIX_TWO_HPP_INCLUDED
#define SVENTT_LAYER_SCALAR_LAZY_RADIX_TWO_HPP_INCLUDED

#include <cstdint>

#include "sventt/layer/scalar/lazy-common.hpp"
#include "sventt/vector.hpp"

namespace sventt {

template <class modmul_type_, std::uint64_t m, std::uint64_t n,
          std::uint64_t inverse_factor = 1,
          std::uint64_t bound =
              lazy::get_default_bound<typename modmul_type_::modulus_type>()>
class LazyRadixTwoScalarLayer {

public:
  using modmul_type = modmul_type_;
  using modulus_type = typename modmul_type::modulus_type;

  static constexpr std::uint64_t get_radix(void) { return 2; }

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
    const std::uint64_t unity{modmul_type::to_montgomery(1)};
    const std::uint64_t omega_n{
        pointer_utility::get_and_advance<std::uint64_t>(aux)};
    const std::uint64_t omega_n_precomp{modmul_type::precompute_lazy(omega_n)};
    std::uint64_t omega_i{unity};
    for (std::uint64_t i{}; i < n / 2; ++i) {
      const std::uint64_t omega_i_precomp{
          modmul_type::precompute_lazy(omega_i)};
      for (std::uint64_t j{}; j < m; j += n) {
        const std::uint64_t x0{src[i + j + n / 2 * 0]};
        const std::uint64_t x1{src[i + j + n / 2 * 1]};
        const std::uint64_t y0{ops::add(x0, x1)};
        const std::uint64_t y1{
            ops::diff_multiply(x0, x1, omega_i, omega_i_precomp)};
        dst[i + j + n / 2 * 0] = y0;
        dst[i + j + n / 2 * 1] = y1;
      }
      omega_i = ops::normalize_twiddle(
          modmul_type::multiply(omega_i, omega_n, omega_n_precomp));
    }
  }

  static void compute_forward(std::uint64_t *const dst, const std::byte *&aux) {
    compute_forward(dst, dst, aux);
  }

  template <class vector_type> static void prepare_inverse(vector_type &aux) {
    if constexpr (n == get_radix()) {
      if constexpr (inverse_factor != 1) {
        const std::uint64_t m_inv{modulus_type::invert(inverse_factor)};
        aux.push_back(modmul_type::to_montgomery(m_inv));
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
    const std::uint64_t unity{modmul_type::to_montgomery(1)};
    if constexpr (n == get_radix()) {
      if constexpr (inverse_factor == 1) {
        for (std::uint64_t j{}; j < m; j += 2) {
          const std::uint64_t x0{src[j + 0]};
          const std::uint64_t x1{src[j + 1]};
          dst[j + 0] = ops::add(x0, x1);
          dst[j + 1] = ops::subtract(x0, x1);
        }
      } else {
        const std::uint64_t m_inv{
            pointer_utility::get_and_advance<std::uint64_t>(aux)};
        const std::uint64_t m_inv_precomp{modmul_type::precompute_lazy(m_inv)};
        for (std::uint64_t j{}; j < m; j += 2) {
          const std::uint64_t x0{src[j + 0]};
          const std::uint64_t x1{src[j + 1]};
          dst[j + 0] = ops::multiply(x0 + x1, m_inv, m_inv_precomp);
          dst[j + 1] = ops::multiply(x0 - x1 + ops::step, m_inv, m_inv_precomp);
        }
      }
    } else {
      const std::uint64_t omega_n{
          pointer_utility::get_and_advance<std::uint64_t>(aux)};
      const std::uint64_t omega_n_precomp{
          modmul_type::precompute_lazy(omega_n)};
      std::uint64_t omega_i{unity};
      for (std::uint64_t i{}; i < n / 2; ++i) {
        const std::uint64_t omega_i_precomp{
            modmul_type::precompute_lazy(omega_i)};
        for (std::uint64_t j{}; j < m; j += n) {
          const std::uint64_t x0{src[i + j + n / 2 * 0]};
          const std::uint64_t x1{
              ops::multiply(src[i + j + n / 2 * 1], omega_i, omega_i_precomp)};
          dst[i + j + n / 2 * 0] = ops::add(x0, x1);
          dst[i + j + n / 2 * 1] = ops::subtract(x0, x1);
        }
        omega_i = ops::normalize_twiddle(
            modmul_type::multiply(omega_i, omega_n, omega_n_precomp));
      }
    }
  }

  static void compute_inverse(std::uint64_t *const dst, const std::byte *&aux) {
    compute_inverse(dst, dst, aux);
  }
};

} // namespace sventt

#endif /* SVENTT_LAYER_SCALAR_LAZY_RADIX_TWO_HPP_INCLUDED */

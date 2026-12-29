// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2025 Yukimasa Sugizaki

#ifndef SVENTT_LAYER_SCALAR_GENERIC_HPP_INCLUDED
#define SVENTT_LAYER_SCALAR_GENERIC_HPP_INCLUDED

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

#include "sventt/utility.hpp"
#include "sventt/vector.hpp"

namespace sventt {

template <class modmul_type_, std::uint64_t m, class inner_kernel_type_,
          std::uint64_t inverse_factor = 1, bool fuse_twiddle = false>
class GenericScalarLayer {

public:
  using modmul_type = modmul_type_;
  using modulus_type = modmul_type::modulus_type;
  using inner_kernel_type = inner_kernel_type_;

  static_assert(m % inner_kernel_type::get_m() == 0);

  static constexpr std::uint64_t get_m(void) { return m; }

  static constexpr std::uint64_t get_radix(void) {
    return inner_kernel_type::get_m();
  }

  class buffer_type {

  public:
    void touch_pages_cyclically(void) {}
  };

  template <class vector_type> static void prepare_forward(vector_type &aux) {
    inner_kernel_type::prepare_forward(aux);

    constexpr std::uint64_t N{modulus_type::get_modulus()};
    constexpr std::uint64_t inner_m{inner_kernel_type::get_m()};
    constexpr std::uint64_t omega_m{modulus_type::get_root_forward(m)};
    if constexpr (fuse_twiddle) {
      constexpr std::uint64_t num_columns{m / inner_m};
      std::array<std::uint64_t, inner_m> omega, omega_precomp, current;
      for (std::uint64_t j{}; j < inner_m; ++j) {
        omega[j] = modmul_type::to_montgomery(modulus_type::power(
            omega_m, bitreverse(j) >> (65 - std::bit_width(inner_m))));
        omega_precomp[j] = modmul_type::precompute(omega[j]);
        current[j] = modmul_type::to_montgomery(1);
      }
      for (std::uint64_t i{}; i < num_columns; ++i) {
        for (std::uint64_t j{}; j < inner_m; ++j) {
          aux.push_back(current[j]);
        }
        for (std::uint64_t j{}; j < inner_m; ++j) {
          current[j] =
              modmul_type::multiply(current[j], omega[j], omega_precomp[j]);
          current[j] = std::min(current[j], current[j] - N);
        }
      }
    } else {
      for (std::uint64_t j{}; j < inner_m; ++j) {
        aux.push_back(modmul_type::to_montgomery(modulus_type::power(
            omega_m, bitreverse(j) >> (65 - std::bit_width(inner_m)))));
      }
    }
  }

  static void compute_forward_without_twiddle(std::uint64_t *const dst,
                                              const std::uint64_t *const src,
                                              const std::byte *&aux,
                                              buffer_type &) {
    constexpr std::uint64_t inner_m{inner_kernel_type::get_m()};

    const std::byte *const aux_orig{aux};
    for (std::uint64_t i{}; i < m / inner_m; ++i) {
      alignas(64) std::array<std::uint64_t, inner_m> arr;
      for (std::uint64_t j{}; j < inner_m; ++j) {
        arr[j] = src[m / inner_m * j + i];
      }
      aux = aux_orig;
      inner_kernel_type::compute_forward(arr.data(), aux);
      for (std::uint64_t j{}; j < inner_m; ++j) {
        dst[m / inner_m * j + i] = arr[j];
      }
    }

    /* Increment in advance. */
    aux += 8 * (fuse_twiddle ? m : inner_m);
  }

  static void compute_forward_without_twiddle(std::uint64_t *const dst,
                                              const std::byte *&aux,
                                              buffer_type &buffer) {
    compute_forward_without_twiddle(dst, dst, aux, buffer);
  }

  static void twiddle_rows_forward(std::uint64_t *const dst,
                                   const std::uint64_t *const src,
                                   const std::byte *const aux,
                                   const std::uint64_t j_start,
                                   const std::uint64_t j_end,
                                   const std::uint64_t stride_dst,
                                   const std::uint64_t stride_src) {
    constexpr std::uint64_t N{modulus_type::get_modulus()};
    constexpr std::uint64_t unity{modmul_type::to_montgomery(1)};
    constexpr std::uint64_t inner_m{inner_kernel_type::get_m()};

    if constexpr (fuse_twiddle) {
      const std::uint64_t *const table{
          reinterpret_cast<const std::uint64_t *>(aux) - m};
      for (std::uint64_t j{j_start}; j < j_end; ++j) {
        for (std::uint64_t i{}; i < m / inner_m; ++i) {
          dst[stride_dst * j + i] = modmul_type::multiply(
              src[stride_src * j + i], table[i * inner_m + j]);
        }
      }
    } else {
      for (std::uint64_t j{j_start}; j < j_end; ++j) {
        const std::uint64_t omega_j{
            pointer_utility::get<std::uint64_t>(aux - 8 * inner_m + 8 * j)};
        const std::uint64_t omega_j_precomp{modmul_type::precompute(omega_j)};
        std::uint64_t omega_ij{unity};
        for (std::uint64_t i{}; i < m / inner_m; ++i) {
          dst[stride_dst * j + i] =
              modmul_type::multiply(src[stride_src * j + i], omega_ij);
          omega_ij = modmul_type::multiply(omega_ij, omega_j, omega_j_precomp);
          omega_ij = std::min(omega_ij, omega_ij - N);
        }
      }
    }
  }

  static void twiddle_rows_forward(std::uint64_t *const dst,
                                   const std::byte *const aux,
                                   const std::uint64_t j_start,
                                   const std::uint64_t j_end,
                                   const std::uint64_t stride) {
    twiddle_rows_forward(dst, dst, aux, j_start, j_end, stride, stride);
  }

  static void compute_forward(std::uint64_t *const dst,
                              const std::uint64_t *const src,
                              const std::byte *&aux) {
    constexpr std::uint64_t inner_m{inner_kernel_type::get_m()};
    constexpr std::uint64_t num_columns{m / inner_m};
    if constexpr (fuse_twiddle) {
      const std::byte *const aux_orig{aux};
      const std::uint64_t *table{};
      for (std::uint64_t i{}; i < num_columns; ++i) {
        alignas(64) std::array<std::uint64_t, inner_m> arr;
        for (std::uint64_t j{}; j < inner_m; ++j) {
          arr[j] = src[num_columns * j + i];
        }
        const std::byte *aux_local{aux_orig};
        inner_kernel_type::compute_forward(arr.data(), aux_local);
        table = reinterpret_cast<const std::uint64_t *>(aux_local);
        for (std::uint64_t j{}; j < inner_m; ++j) {
          dst[num_columns * j + i] =
              modmul_type::multiply(arr[j], table[i * inner_m + j]);
        }
      }
      aux = reinterpret_cast<const std::byte *>(table + m);
    } else {
      buffer_type buffer;
      compute_forward_without_twiddle(dst, src, aux, buffer);
      twiddle_rows_forward(dst, aux, 0, inner_m, num_columns);
    }
  }

  static void compute_forward(std::uint64_t *const dst, const std::byte *&aux) {
    compute_forward(dst, dst, aux);
  }

  template <class vector_type> static void prepare_inverse(vector_type &aux) {
    constexpr std::uint64_t N{modulus_type::get_modulus()};
    constexpr std::uint64_t inner_m{inner_kernel_type::get_m()};
    constexpr std::uint64_t omega_m{modulus_type::get_root_inverse(m)};
    if constexpr (fuse_twiddle) {
      constexpr std::uint64_t inverse_scale{modmul_type::to_montgomery(
          inverse_factor == 1 ? UINT64_C(1)
                              : modulus_type::invert(inverse_factor))};
      constexpr std::uint64_t num_columns{m / inner_m};
      std::array<std::uint64_t, inner_m> omega, omega_precomp, current;
      for (std::uint64_t j{}; j < inner_m; ++j) {
        omega[j] = modmul_type::to_montgomery(modulus_type::power(
            omega_m, bitreverse(j) >> (65 - std::bit_width(inner_m))));
        omega_precomp[j] = modmul_type::precompute(omega[j]);
        current[j] = inverse_scale;
      }
      for (std::uint64_t i{}; i < num_columns; ++i) {
        for (std::uint64_t j{}; j < inner_m; ++j) {
          aux.push_back(current[j]);
        }
        for (std::uint64_t j{}; j < inner_m; ++j) {
          current[j] =
              modmul_type::multiply(current[j], omega[j], omega_precomp[j]);
          current[j] = std::min(current[j], current[j] - N);
        }
      }
    } else {
      for (std::uint64_t j{}; j < inner_m; ++j) {
        aux.push_back(modmul_type::to_montgomery(modulus_type::power(
            omega_m, bitreverse(j) >> (65 - std::bit_width(inner_m)))));
      }
    }

    inner_kernel_type::prepare_inverse(aux);
  }

  static void twiddle_rows_inverse(std::uint64_t *const dst,
                                   const std::uint64_t *const src,
                                   const std::byte *const aux,
                                   const std::uint64_t j_start,
                                   const std::uint64_t j_end,
                                   const std::uint64_t stride_dst,
                                   const std::uint64_t stride_src) {
    constexpr std::uint64_t N{modulus_type::get_modulus()};
    constexpr std::uint64_t inverse_scale{modmul_type::to_montgomery(
        inverse_factor == 1 ? UINT64_C(1)
                            : modulus_type::invert(inverse_factor))};
    constexpr std::uint64_t inner_m{inner_kernel_type::get_m()};

    if constexpr (fuse_twiddle) {
      const std::uint64_t *const table{
          reinterpret_cast<const std::uint64_t *>(aux)};
      for (std::uint64_t j{j_start}; j < j_end; ++j) {
        for (std::uint64_t i{}; i < m / inner_m; ++i) {
          dst[stride_dst * j + i] = modmul_type::multiply(
              src[stride_src * j + i], table[i * inner_m + j]);
        }
      }
    } else {
      for (std::uint64_t j{j_start}; j < j_end; ++j) {
        const std::uint64_t omega_j{
            pointer_utility::get<std::uint64_t>(aux + 8 * j)};
        const std::uint64_t omega_j_precomp{modmul_type::precompute(omega_j)};
        std::uint64_t omega_ij{inverse_scale};
        for (std::uint64_t i{}; i < m / inner_m; ++i) {
          dst[stride_dst * j + i] =
              modmul_type::multiply(src[stride_src * j + i], omega_ij);
          omega_ij = modmul_type::multiply(omega_ij, omega_j, omega_j_precomp);
          omega_ij = std::min(omega_ij, omega_ij - N);
        }
      }
    }
  }

  static void twiddle_rows_inverse(std::uint64_t *const dst,
                                   const std::byte *const aux,
                                   const std::uint64_t j_start,
                                   const std::uint64_t j_end,
                                   const std::uint64_t stride) {
    twiddle_rows_inverse(dst, dst, aux, j_start, j_end, stride, stride);
  }

  static void compute_inverse_without_twiddle(std::uint64_t *const dst,
                                              const std::uint64_t *const src,
                                              const std::byte *&aux,
                                              buffer_type &) {
    constexpr std::uint64_t inner_m{inner_kernel_type::get_m()};

    aux += 8 * (fuse_twiddle ? m : inner_m);
    const std::byte *const aux_orig{aux};
    for (std::uint64_t i{}; i < m / inner_m; ++i) {
      alignas(64) std::array<std::uint64_t, inner_m> arr;
      for (std::uint64_t j{}; j < inner_m; ++j) {
        arr[j] = src[m / inner_m * j + i];
      }
      aux = aux_orig;
      inner_kernel_type::compute_inverse(arr.data(), aux);
      for (std::uint64_t j{}; j < inner_m; ++j) {
        dst[m / inner_m * j + i] = arr[j];
      }
    }
  }

  static void compute_inverse_without_twiddle(std::uint64_t *const dst,
                                              const std::byte *&aux,
                                              buffer_type &buffer) {
    compute_inverse_without_twiddle(dst, dst, aux, buffer);
  }

  static void compute_inverse(std::uint64_t *const dst,
                              const std::uint64_t *const src,
                              const std::byte *&aux) {
    constexpr std::uint64_t inner_m{inner_kernel_type::get_m()};
    constexpr std::uint64_t num_columns{m / inner_m};
    if constexpr (fuse_twiddle) {
      const std::uint64_t *const table{
          reinterpret_cast<const std::uint64_t *>(aux)};
      const std::byte *const inner_orig{aux + sizeof(std::uint64_t) * m};
      const std::byte *inner_end{};
      for (std::uint64_t i{}; i < num_columns; ++i) {
        alignas(64) std::array<std::uint64_t, inner_m> arr;
        for (std::uint64_t j{}; j < inner_m; ++j) {
          arr[j] = modmul_type::multiply(src[num_columns * j + i],
                                         table[i * inner_m + j]);
        }
        const std::byte *aux_local{inner_orig};
        inner_kernel_type::compute_inverse(arr.data(), aux_local);
        inner_end = aux_local;
        for (std::uint64_t j{}; j < inner_m; ++j) {
          dst[num_columns * j + i] = arr[j];
        }
      }
      aux = inner_end;
    } else {
      buffer_type buffer;
      twiddle_rows_inverse(dst, src, aux, 0, inner_m, num_columns, num_columns);
      compute_inverse_without_twiddle(dst, aux, buffer);
    }
  }

  static void compute_inverse(std::uint64_t *const dst, const std::byte *&aux) {
    compute_inverse(dst, dst, aux);
  }
};

} // namespace sventt

#endif /* SVENTT_LAYER_SCALAR_GENERIC_HPP_INCLUDED */

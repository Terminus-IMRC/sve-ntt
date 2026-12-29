// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2025 Yukimasa Sugizaki

#ifndef SVENTT_LAYER_SCALAR_GENERIC_HPP_INCLUDED
#define SVENTT_LAYER_SCALAR_GENERIC_HPP_INCLUDED

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

#include "sventt/twiddle.hpp"
#include "sventt/utility.hpp"
#include "sventt/vector.hpp"

namespace sventt {

template <class modmul_type_, std::uint64_t m, class inner_kernel_type_,
          TwiddleTableMode twiddle_mode = TwiddleTableMode::row_factor>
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

  static constexpr std::uint64_t get_twiddle_words(void) {
    constexpr std::uint64_t inner_m{inner_kernel_type::get_m()};
    if constexpr (twiddle_mode == TwiddleTableMode::full) {
      return 2 * m;
    } else if constexpr (twiddle_mode == TwiddleTableMode::row_factor) {
      return inner_m;
    } else {
      return m;
    }
  }

  class buffer_type {

  public:
    void touch_pages_cyclically(void) {}
  };

private:
  template <class vector_type>
  static void prepare_twiddles(vector_type &aux, const std::uint64_t omega_m) {
    constexpr std::uint64_t N{modulus_type::get_modulus()};
    constexpr std::uint64_t inner_m{inner_kernel_type::get_m()};
    constexpr std::uint64_t num_columns{m / inner_m};
    constexpr std::uint64_t unity{modmul_type::to_montgomery(1)};

    for (std::uint64_t j{}; j < inner_m; ++j) {
      const std::uint64_t omega_j{
          modmul_type::to_montgomery(modulus_type::power(
              omega_m, bitreverse(j) >> (65 - std::bit_width(inner_m))))};
      if constexpr (twiddle_mode == TwiddleTableMode::row_factor) {
        aux.push_back(omega_j);
      } else {
        const std::uint64_t omega_j_precomp{modmul_type::precompute(omega_j)};
        std::uint64_t omega_ij{unity};
        for (std::uint64_t i{}; i < num_columns; ++i) {
          if constexpr (twiddle_mode == TwiddleTableMode::full) {
            aux.push_back(omega_ij);
            aux.push_back(modmul_type::precompute(omega_ij));
          } else if constexpr (twiddle_mode ==
                               TwiddleTableMode::multiplier_only) {
            aux.push_back(omega_ij);
          } else {
            aux.push_back(modmul_type::precompute(omega_ij));
          }
          omega_ij = modmul_type::multiply(omega_ij, omega_j, omega_j_precomp);
          omega_ij = std::min(omega_ij, omega_ij - N);
        }
      }
    }
  }

public:
  template <class vector_type> static void prepare_forward(vector_type &aux) {
    inner_kernel_type::prepare_forward(aux);

    constexpr std::uint64_t omega_m{modulus_type::get_root_forward(m)};
    prepare_twiddles(aux, omega_m);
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
    aux += 8 * get_twiddle_words();
  }

  static void compute_forward_without_twiddle(std::uint64_t *const dst,
                                              const std::byte *&aux,
                                              buffer_type &buffer) {
    compute_forward_without_twiddle(dst, dst, aux, buffer);
  }

private:
  static void apply_twiddles(std::uint64_t *const dst,
                             const std::uint64_t *const src,
                             const std::uint64_t *const twiddles,
                             const std::uint64_t j_start,
                             const std::uint64_t j_end,
                             const std::uint64_t stride_dst,
                             const std::uint64_t stride_src) {
    constexpr std::uint64_t N{modulus_type::get_modulus()};
    constexpr std::uint64_t inner_m{inner_kernel_type::get_m()};
    constexpr std::uint64_t num_columns{m / inner_m};
    constexpr std::uint64_t unity{modmul_type::to_montgomery(1)};

    if constexpr (twiddle_mode == TwiddleTableMode::row_factor) {
      for (std::uint64_t j{j_start}; j < j_end; ++j) {
        const std::uint64_t omega_j{twiddles[j]};
        const std::uint64_t omega_j_precomp{modmul_type::precompute(omega_j)};
        std::uint64_t omega_ij{unity};
        for (std::uint64_t i{}; i < num_columns; ++i) {
          dst[stride_dst * j + i] =
              modmul_type::multiply(src[stride_src * j + i], omega_ij);
          omega_ij = modmul_type::multiply(omega_ij, omega_j, omega_j_precomp);
          omega_ij = std::min(omega_ij, omega_ij - N);
        }
      }
    } else {
      constexpr std::uint64_t words_per_entry{
          twiddle_mode == TwiddleTableMode::full ? 2 : 1};
      for (std::uint64_t j{j_start}; j < j_end; ++j) {
        const std::uint64_t *const row{twiddles +
                                       j * num_columns * words_per_entry};
        for (std::uint64_t i{}; i < num_columns; ++i) {
          std::uint64_t w, wp;
          if constexpr (twiddle_mode == TwiddleTableMode::full) {
            w = row[2 * i];
            wp = row[2 * i + 1];
          } else if constexpr (twiddle_mode ==
                               TwiddleTableMode::multiplier_only) {
            w = row[i];
            wp = modmul_type::precompute(w);
          } else {
            wp = row[i];
            w = modmul_type::reconstruct(wp);
          }
          dst[stride_dst * j + i] =
              modmul_type::multiply(src[stride_src * j + i], w, wp);
        }
      }
    }
  }

public:
  static void twiddle_rows_forward(std::uint64_t *const dst,
                                   const std::uint64_t *const src,
                                   const std::byte *const aux,
                                   const std::uint64_t j_start,
                                   const std::uint64_t j_end,
                                   const std::uint64_t stride_dst,
                                   const std::uint64_t stride_src) {
    const std::uint64_t *const twiddles{reinterpret_cast<const std::uint64_t *>(
        aux - sizeof(std::uint64_t) * get_twiddle_words())};
    apply_twiddles(dst, src, twiddles, j_start, j_end, stride_dst, stride_src);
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
    buffer_type buffer;
    compute_forward_without_twiddle(dst, src, aux, buffer);
    twiddle_rows_forward(dst, aux, 0, inner_m, m / inner_m);
  }

  static void compute_forward(std::uint64_t *const dst, const std::byte *&aux) {
    compute_forward(dst, dst, aux);
  }

  template <class vector_type> static void prepare_inverse(vector_type &aux) {
    constexpr std::uint64_t omega_m{modulus_type::get_root_inverse(m)};
    prepare_twiddles(aux, omega_m);

    inner_kernel_type::prepare_inverse(aux);
  }

  static void twiddle_rows_inverse(std::uint64_t *const dst,
                                   const std::uint64_t *const src,
                                   const std::byte *const aux,
                                   const std::uint64_t j_start,
                                   const std::uint64_t j_end,
                                   const std::uint64_t stride_dst,
                                   const std::uint64_t stride_src) {
    const std::uint64_t *const twiddles{
        reinterpret_cast<const std::uint64_t *>(aux)};
    apply_twiddles(dst, src, twiddles, j_start, j_end, stride_dst, stride_src);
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

    aux += 8 * get_twiddle_words();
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
    buffer_type buffer;
    twiddle_rows_inverse(dst, src, aux, 0, inner_m, m / inner_m, m / inner_m);
    compute_inverse_without_twiddle(dst, aux, buffer);
  }

  static void compute_inverse(std::uint64_t *const dst, const std::byte *&aux) {
    compute_inverse(dst, dst, aux);
  }
};

} // namespace sventt

#endif /* SVENTT_LAYER_SCALAR_GENERIC_HPP_INCLUDED */

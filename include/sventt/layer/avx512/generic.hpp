// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2025 Yukimasa Sugizaki

#ifndef SVENTT_LAYER_AVX512_GENERIC_HPP_INCLUDED
#define SVENTT_LAYER_AVX512_GENERIC_HPP_INCLUDED

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include <immintrin.h>

#include <omp.h>

#include "sventt/common/avx512.hpp"
#include "sventt/utility.hpp"
#include "sventt/vector.hpp"

namespace sventt {

template <class modmul_type_, std::uint64_t m, class inner_kernel_type_,
          std::uint64_t buffer_padding_elements,
          std::uint64_t twiddle_unroll_count, class transposition_type,
          bool transpose_in_place = false, std::uint64_t inverse_factor = 1,
          bool fuse_twiddle = false>
class GenericAVX512Layer {
  static constexpr std::uint64_t cntd{avx512::cntd};

public:
  using modmul_type = modmul_type_;
  using modulus_type = modmul_type::modulus_type;
  using inner_kernel_type = inner_kernel_type_;

  static_assert(m % inner_kernel_type::get_m() == 0);
  static_assert(!transpose_in_place ||
                m / inner_kernel_type::get_m() == inner_kernel_type::get_m());
  static_assert(!fuse_twiddle || !transpose_in_place);

  static constexpr std::uint64_t get_m(void) { return m; }

  static constexpr std::uint64_t get_radix(void) {
    return inner_kernel_type::get_m();
  }

  static constexpr std::uint64_t get_twiddle_words(void) {
    if constexpr (fuse_twiddle) {
      return 2 * m;
    } else {
      return cntd * inner_kernel_type::get_m();
    }
  }

private:
  template <class vector_type>
  static void prepare_full_twiddles(vector_type &aux,
                                    const std::uint64_t omega_m,
                                    const std::uint64_t scale) {
    constexpr std::uint64_t inner_m{inner_kernel_type::get_m()};
    constexpr std::uint64_t num_columns{m / inner_m};

    for (std::uint64_t j{}; j < inner_m; ++j) {
      const std::uint64_t omega_j{modulus_type::power(
          omega_m, bitreverse(j) >> (65 - std::bit_width(inner_m)))};
      const std::uint64_t step_scalar{modulus_type::power(omega_j, cntd)};
      const __m512i step{avx512::set1(modmul_type::to_montgomery(step_scalar))};
      const __m512i step_precomp{modmul_type::precompute(step)};

      std::uint64_t omega_lane{1};
      alignas(64) std::uint64_t lanes[cntd];
      for (std::uint64_t lane{}; lane < cntd; ++lane) {
        const std::uint64_t omega_scaled{
            scale == 1 ? omega_lane
                       : modulus_type::multiply(omega_lane, scale)};
        lanes[lane] = modmul_type::to_montgomery(omega_scaled);
        omega_lane = modulus_type::multiply(omega_lane, omega_j);
      }

      __m512i w{avx512::load(lanes)};
      for (std::uint64_t i{}; i < num_columns; i += cntd) {
        alignas(64) std::uint64_t w_values[cntd], wp_values[cntd];
        const __m512i wp{modmul_type::precompute(w)};
        avx512::store(w_values, w);
        avx512::store(wp_values, wp);
        for (std::uint64_t lane{}; lane < cntd; ++lane) {
          aux.push_back(w_values[lane]);
        }
        for (std::uint64_t lane{}; lane < cntd; ++lane) {
          aux.push_back(wp_values[lane]);
        }
        w = modmul_type::multiply_normalize(w, step, step_precomp);
      }
    }
  }

  static void twiddle_rows_full(std::uint64_t *const dst,
                                const std::uint64_t *const src,
                                const std::uint64_t *const table,
                                const std::uint64_t j_start,
                                const std::uint64_t j_end,
                                const std::uint64_t stride_dst,
                                const std::uint64_t stride_src) {
    constexpr std::uint64_t inner_m{inner_kernel_type::get_m()};
    constexpr std::uint64_t num_columns{m / inner_m};
    constexpr std::uint64_t values_per_row{2 * num_columns};
    for (std::uint64_t j{j_start}; j < j_end; ++j) {
      const std::uint64_t *const row{&table[j * values_per_row]};
      for (std::uint64_t i{}; i < num_columns; i += cntd) {
        const __m512i w{avx512::load(&row[2 * i])};
        const __m512i wp{avx512::load(&row[2 * i + cntd])};
        __m512i t{avx512::load(&src[stride_src * j + i])};
        t = modmul_type::multiply_normalize(t, w, wp);
        avx512::store(&dst[stride_dst * j + i], t);
      }
    }
  }

public:
  class buffer_type {

    PageMemory<std::uint64_t> buffer{
        transpose_in_place
            ? 0
            : ((inner_kernel_type::get_m() + buffer_padding_elements) *
                   (m / inner_kernel_type::get_m()) -
               buffer_padding_elements),
        m >= (std::uint64_t{1} << 18)};

  public:
    decltype(buffer) &get(void) { return buffer; }

    void touch_pages_cyclically(void) {
      const std::uint64_t page_size{(m >= (std::uint64_t{1} << 18))
                                        ? (std::uint64_t{1} << 21)
                                        : (std::uint64_t{1} << 16)};

/* TODO: Take the number of NUMA domains as an argument. */
#pragma omp parallel
      {
        sventt::touch_pages_cyclically(
            buffer.data(),
            sizeof(typename decltype(buffer)::value_type) * buffer.size(),
            page_size, 4, 12, omp_get_thread_num() / 12,
            omp_get_thread_num() % 12);
      }
    }
  };

  template <class vector_type> static void prepare_forward(vector_type &aux) {
    const auto precompute{
        [&aux](const std::uint64_t num_elements, std::uint64_t &omega,
               const std::uint64_t factor, const bool precompute_precompute) {
          std::vector<std::uint64_t> v;
          for (std::uint64_t i{}; i < num_elements; ++i) {
            v.push_back(modmul_type::to_montgomery(omega));
            aux.push_back(v.back());
            omega = modulus_type::multiply(omega, factor);
          }
          if (precompute_precompute) {
            for (std::uint64_t i{}; i < num_elements; ++i) {
              aux.push_back(modmul_type::precompute(v.at(i)));
            }
          }
        }};

    /* aux size, to be corrected later */
    aux.template push_back<std::uint64_t>({});
    const typename vector_type::size_type aux_pos_after_size{aux.size()};

    inner_kernel_type::prepare_forward(aux);

    constexpr std::uint64_t inner_m{inner_kernel_type::get_m()};
    constexpr std::uint64_t omega_m{modulus_type::get_root_forward(m)};
    if constexpr (fuse_twiddle) {
      prepare_full_twiddles(aux, omega_m, 1);
    } else {
      for (std::uint64_t j{}; j < inner_m; ++j) {
        const std::uint64_t omega_j{modulus_type::power(
            omega_m, bitreverse(j) >> (65 - std::bit_width(inner_m)))};
        std::uint64_t omega_ij;
        omega_ij = modulus_type::power(omega_j, cntd);
        precompute(1, omega_ij, {}, false);
        omega_ij = omega_j;
        precompute(cntd - 1, omega_ij, omega_j, false);
      }
    }

    aux.template reinterpret_at<std::uint64_t>(aux_pos_after_size -
                                               sizeof(std::uint64_t)) =
        aux.size() - aux_pos_after_size;
  }

  static void compute_forward_without_twiddle(std::uint64_t *const dst,
                                              const std::uint64_t *const src,
                                              const std::byte *&aux_arg,
                                              buffer_type &buffer_arg) {
    constexpr std::uint64_t inner_m{inner_kernel_type::get_m()};

    const std::byte *aux;
    {
      const std::uint64_t aux_size{
          pointer_utility::get_and_advance<std::uint64_t>(aux_arg)};
      aux = aux_arg;
      /* Note: This includes the size of twiddles used in twiddle_rows. */
      aux_arg += aux_size;
    }

    auto &buffer{buffer_arg.get()};

    if constexpr (transpose_in_place) {
      if (src == dst) {
        transposition_type::transpose(dst, inner_m);
      } else {
        transposition_type::transpose(dst, src, inner_m, m / inner_m, inner_m,
                                      m / inner_m);
      }
    } else {
      transposition_type::transpose(&buffer[0], src, inner_m, m / inner_m,
                                    inner_m + buffer_padding_elements,
                                    m / inner_m);
    }

    const std::byte *const aux_orig{aux};
#pragma omp for
    for (std::uint64_t i = 0; i < m / inner_m; ++i) {
      aux = aux_orig;
      if constexpr (transpose_in_place) {
        inner_kernel_type::compute_forward(&dst[inner_m * i], aux);
      } else {
        inner_kernel_type::compute_forward(
            &buffer[(inner_m + buffer_padding_elements) * i], aux);
      }
    }

    if constexpr (transpose_in_place) {
      transposition_type::transpose(dst, inner_m);
    } else {
      transposition_type::transpose(dst, &buffer[0], m / inner_m, inner_m,
                                    m / inner_m,
                                    inner_m + buffer_padding_elements);
    }
  }

  static void compute_forward_without_twiddle(std::uint64_t *const dst,
                                              const std::byte *&aux,
                                              buffer_type &buffer) {
    compute_forward_without_twiddle(dst, dst, aux, buffer);
  }

  static void twiddle_rows_forward(std::uint64_t *const dst,
                                   const std::uint64_t *const src,
                                   const std::byte *const aux_arg,
                                   const std::uint64_t j_start,
                                   const std::uint64_t j_end,
                                   const std::uint64_t stride_dst,
                                   const std::uint64_t stride_src) {
    constexpr std::uint64_t inner_m{inner_kernel_type::get_m()};
    if constexpr (fuse_twiddle) {
      const std::uint64_t *const table{
          reinterpret_cast<const std::uint64_t *>(aux_arg) - 2 * m};
      twiddle_rows_full(dst, src, table, j_start, j_end, stride_dst,
                        stride_src);
    } else {
      constexpr std::uint64_t unity{modmul_type::to_montgomery(1)};
      const std::uint64_t *aux{
          reinterpret_cast<const std::uint64_t *>(aux_arg) - cntd * inner_m};

      for (std::uint64_t j{j_start}; j < j_end; ++j) {
        if constexpr (twiddle_unroll_count == 1) {
          __m512i omega_ij{avx512::load(&aux[cntd * j])};
          const __m512i omega_j_cntd{avx512::dup_lane0(omega_ij)};
          const __m512i omega_j_cntd_precomp{
              modmul_type::precompute(omega_j_cntd)};
          omega_ij = avx512::set_lane0(omega_ij, unity);

          for (std::uint64_t i{}; i < m / inner_m; i += cntd) {
            __m512i t;

            t = avx512::load(&src[stride_src * j + i]);

            t = modmul_type::multiply_normalize(t, omega_ij);

            avx512::store(&dst[stride_dst * j + i], t);

            omega_ij = modmul_type::multiply_normalize(omega_ij, omega_j_cntd,
                                                       omega_j_cntd_precomp);
          }
        } else if constexpr (twiddle_unroll_count == 2) {
          __m512i omega_ij_0, omega_ij_1;
          __m512i omega_j_cntd, omega_j_cntd_precomp;
          omega_ij_0 = avx512::load(&aux[cntd * j]);
          omega_j_cntd = avx512::dup_lane0(omega_ij_0);
          omega_j_cntd_precomp = modmul_type::precompute(omega_j_cntd);
          omega_ij_0 = avx512::set_lane0(omega_ij_0, unity);
          omega_ij_1 = modmul_type::multiply_normalize(omega_ij_0, omega_j_cntd,
                                                       omega_j_cntd_precomp);
          omega_j_cntd = modmul_type::multiply_normalize(
              omega_ij_1, omega_j_cntd, omega_j_cntd_precomp);
          omega_j_cntd = avx512::dup_lane0(omega_j_cntd);
          omega_j_cntd_precomp = modmul_type::precompute(omega_j_cntd);

          for (std::uint64_t i{}; i < m / inner_m; i += cntd * 2) {
            __m512i t0, t1;

            t0 = avx512::load(&src[stride_src * j + i + cntd * 0]);
            t1 = avx512::load(&src[stride_src * j + i + cntd * 1]);

            t0 = modmul_type::multiply_normalize(t0, omega_ij_0);
            t1 = modmul_type::multiply_normalize(t1, omega_ij_1);

            avx512::store(&dst[stride_dst * j + i + cntd * 0], t0);
            avx512::store(&dst[stride_dst * j + i + cntd * 1], t1);

            omega_ij_0 = modmul_type::multiply_normalize(
                omega_ij_0, omega_j_cntd, omega_j_cntd_precomp);
            omega_ij_1 = modmul_type::multiply_normalize(
                omega_ij_1, omega_j_cntd, omega_j_cntd_precomp);
          }
        } else if constexpr (twiddle_unroll_count == 4) {
          __m512i omega_ij_0, omega_ij_1, omega_ij_2, omega_ij_3;
          __m512i omega_j_cntd, omega_j_cntd_precomp;
          omega_ij_0 = avx512::load(&aux[cntd * j]);
          omega_j_cntd = avx512::dup_lane0(omega_ij_0);
          omega_j_cntd_precomp = modmul_type::precompute(omega_j_cntd);
          omega_ij_0 = avx512::set_lane0(omega_ij_0, unity);
          omega_ij_1 = modmul_type::multiply_normalize(omega_ij_0, omega_j_cntd,
                                                       omega_j_cntd_precomp);
          omega_ij_2 = modmul_type::multiply_normalize(omega_ij_1, omega_j_cntd,
                                                       omega_j_cntd_precomp);
          omega_ij_3 = modmul_type::multiply_normalize(omega_ij_2, omega_j_cntd,
                                                       omega_j_cntd_precomp);
          omega_j_cntd = modmul_type::multiply_normalize(
              omega_ij_3, omega_j_cntd, omega_j_cntd_precomp);
          omega_j_cntd = avx512::dup_lane0(omega_j_cntd);
          omega_j_cntd_precomp = modmul_type::precompute(omega_j_cntd);

          for (std::uint64_t i{}; i < m / inner_m; i += cntd * 4) {
            __m512i t0, t1, t2, t3;

            t0 = avx512::load(&src[stride_src * j + i + cntd * 0]);
            t1 = avx512::load(&src[stride_src * j + i + cntd * 1]);
            t2 = avx512::load(&src[stride_src * j + i + cntd * 2]);
            t3 = avx512::load(&src[stride_src * j + i + cntd * 3]);

            t0 = modmul_type::multiply_normalize(t0, omega_ij_0);
            t1 = modmul_type::multiply_normalize(t1, omega_ij_1);
            t2 = modmul_type::multiply_normalize(t2, omega_ij_2);
            t3 = modmul_type::multiply_normalize(t3, omega_ij_3);

            avx512::store(&dst[stride_dst * j + i + cntd * 0], t0);
            avx512::store(&dst[stride_dst * j + i + cntd * 1], t1);
            avx512::store(&dst[stride_dst * j + i + cntd * 2], t2);
            avx512::store(&dst[stride_dst * j + i + cntd * 3], t3);

            omega_ij_0 = modmul_type::multiply_normalize(
                omega_ij_0, omega_j_cntd, omega_j_cntd_precomp);
            omega_ij_1 = modmul_type::multiply_normalize(
                omega_ij_1, omega_j_cntd, omega_j_cntd_precomp);
            omega_ij_2 = modmul_type::multiply_normalize(
                omega_ij_2, omega_j_cntd, omega_j_cntd_precomp);
            omega_ij_3 = modmul_type::multiply_normalize(
                omega_ij_3, omega_j_cntd, omega_j_cntd_precomp);
          }
        } else {
          throw std::invalid_argument{"Unsupported twiddle unroll count"};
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
                              const std::byte *&aux_arg) {
    constexpr std::uint64_t inner_m{inner_kernel_type::get_m()};
    constexpr std::uint64_t num_columns{m / inner_m};
    if constexpr (fuse_twiddle) {
      const std::uint64_t aux_size{
          pointer_utility::get_and_advance<std::uint64_t>(aux_arg)};
      const std::byte *const aux{aux_arg};
      aux_arg += aux_size;

      const std::uint64_t *const twiddles{
          reinterpret_cast<const std::uint64_t *>(aux_arg) - 2 * m};

      buffer_type buffer;
      std::uint64_t *const buffer_data{buffer.get().data()};

#pragma omp parallel
      {
        transposition_type::transpose(buffer_data, src, inner_m, num_columns,
                                      inner_m + buffer_padding_elements,
                                      num_columns);

        const std::byte *const aux_orig{aux};
#pragma omp for
        for (std::uint64_t i = 0; i < num_columns; ++i) {
          const std::byte *aux_local{aux_orig};
          inner_kernel_type::compute_forward(
              &buffer_data[(inner_m + buffer_padding_elements) * i], aux_local);
        }

        transposition_type::template transpose_twiddle_after<modmul_type>(
            dst, buffer_data, num_columns, inner_m, num_columns,
            inner_m + buffer_padding_elements, twiddles, 2 * num_columns, 0);
      }
    } else {
      buffer_type buffer;
      compute_forward_without_twiddle(dst, src, aux_arg, buffer);
      twiddle_rows_forward(dst, aux_arg, 0, inner_m, num_columns);
    }
  }

  static void compute_forward(std::uint64_t *const dst, const std::byte *&aux) {
    compute_forward(dst, dst, aux);
  }

  template <class vector_type> static void prepare_inverse(vector_type &aux) {
    const auto precompute{
        [&aux](const std::uint64_t num_elements, std::uint64_t &omega,
               const std::uint64_t factor, const bool precompute_precompute) {
          std::vector<std::uint64_t> v;
          for (std::uint64_t i{}; i < num_elements; ++i) {
            v.push_back(modmul_type::to_montgomery(omega));
            aux.push_back(v.back());
            omega = modulus_type::multiply(omega, factor);
          }
          if (precompute_precompute) {
            for (std::uint64_t i{}; i < num_elements; ++i) {
              aux.push_back(modmul_type::precompute(v.at(i)));
            }
          }
        }};

    constexpr std::uint64_t inner_m{inner_kernel_type::get_m()};
    constexpr std::uint64_t omega_m{modulus_type::get_root_inverse(m)};
    if (m / inner_m % cntd != 0) {
      throw std::invalid_argument{"AVX-512 vector length is too large"};
    }
    std::uint64_t inverse_scale{1};
    if constexpr (inverse_factor != 1) {
      inverse_scale = modulus_type::invert(inverse_factor);
    }
    if constexpr (fuse_twiddle) {
      prepare_full_twiddles(aux, omega_m, inverse_scale);
    } else {
      for (std::uint64_t j{}; j < inner_m; ++j) {
        const std::uint64_t omega_j{modulus_type::power(
            omega_m, bitreverse(j) >> (65 - std::bit_width(inner_m)))};
        std::uint64_t omega_ij;
        omega_ij = modulus_type::power(omega_j, cntd);
        precompute(1, omega_ij, {}, false);
        if constexpr (inverse_factor == 1) {
          omega_ij = omega_j;
        } else {
          omega_ij = modulus_type::multiply(omega_j, inverse_scale);
        }
        precompute(cntd - 1, omega_ij, omega_j, false);
      }
    }

    /* aux size, to be corrected later */
    aux.template push_back<std::uint64_t>({});
    const typename vector_type::size_type aux_pos_after_size{aux.size()};

    inner_kernel_type::prepare_inverse(aux);

    aux.template reinterpret_at<std::uint64_t>(aux_pos_after_size -
                                               sizeof(std::uint64_t)) =
        aux.size() - aux_pos_after_size;
  }

  static void twiddle_rows_inverse(std::uint64_t *const dst,
                                   const std::uint64_t *const src,
                                   const std::byte *const aux_arg,
                                   const std::uint64_t j_start,
                                   const std::uint64_t j_end,
                                   const std::uint64_t stride_dst,
                                   const std::uint64_t stride_src) {
    constexpr std::uint64_t inner_m{inner_kernel_type::get_m()};
    if constexpr (fuse_twiddle) {
      const std::uint64_t *const table{
          reinterpret_cast<const std::uint64_t *>(aux_arg)};
      twiddle_rows_full(dst, src, table, j_start, j_end, stride_dst,
                        stride_src);
    } else {
      constexpr std::uint64_t inverse_scale{modmul_type::to_montgomery(
          inverse_factor == 1 ? UINT64_C(1)
                              : modulus_type::invert(inverse_factor))};
      const std::uint64_t *aux{
          reinterpret_cast<const std::uint64_t *>(aux_arg)};

      for (std::uint64_t j{j_start}; j < j_end; ++j) {
        __m512i omega_ij{avx512::load(&aux[cntd * j])};
        const __m512i omega_j_cntd{avx512::dup_lane0(omega_ij)};
        const __m512i omega_j_cntd_precomp{
            modmul_type::precompute(omega_j_cntd)};
        omega_ij = avx512::set_lane0(omega_ij, inverse_scale);

        for (std::uint64_t i{}; i < m / inner_m; i += cntd) {
          __m512i t;

          t = avx512::load(&src[stride_src * j + i]);

          t = modmul_type::multiply_normalize(t, omega_ij);

          avx512::store(&dst[stride_dst * j + i], t);

          omega_ij = modmul_type::multiply_normalize(omega_ij, omega_j_cntd,
                                                     omega_j_cntd_precomp);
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
                                              const std::byte *&aux_arg,
                                              buffer_type &buffer_arg) {
    constexpr std::uint64_t inner_m{inner_kernel_type::get_m()};

    aux_arg += sizeof(std::uint64_t) * get_twiddle_words();
    const std::byte *aux;
    {
      const std::uint64_t aux_size{
          pointer_utility::get_and_advance<std::uint64_t>(aux_arg)};
      aux = aux_arg;
      aux_arg += aux_size;
    }

    auto &buffer{buffer_arg.get()};

    if constexpr (transpose_in_place) {
      if (src == dst) {
        transposition_type::transpose(dst, inner_m);
      } else {
        transposition_type::transpose(dst, src, inner_m, m / inner_m, inner_m,
                                      m / inner_m);
      }
    } else {
      transposition_type::transpose(&buffer[0], src, inner_m, m / inner_m,
                                    inner_m + buffer_padding_elements,
                                    m / inner_m);
    }

    const std::byte *const aux_orig{aux};
#pragma omp for
    for (std::uint64_t i = 0; i < m / inner_m; ++i) {
      aux = aux_orig;
      if constexpr (transpose_in_place) {
        inner_kernel_type::compute_inverse(&dst[inner_m * i], aux);
      } else {
        inner_kernel_type::compute_inverse(
            &buffer[(inner_m + buffer_padding_elements) * i], aux);
      }
    }

    if constexpr (transpose_in_place) {
      transposition_type::transpose(dst, inner_m);
    } else {
      transposition_type::transpose(dst, &buffer[0], m / inner_m, inner_m,
                                    m / inner_m,
                                    inner_m + buffer_padding_elements);
    }
  }

  static void compute_inverse_without_twiddle(std::uint64_t *const dst,
                                              const std::byte *&aux,
                                              buffer_type &buffer) {
    compute_inverse_without_twiddle(dst, dst, aux, buffer);
  }

  static void compute_inverse(std::uint64_t *const dst,
                              const std::uint64_t *const src,
                              const std::byte *&aux_arg) {
    constexpr std::uint64_t inner_m{inner_kernel_type::get_m()};
    constexpr std::uint64_t num_columns{m / inner_m};
    if constexpr (fuse_twiddle) {
      const std::uint64_t *const twiddles{
          reinterpret_cast<const std::uint64_t *>(aux_arg)};
      aux_arg += sizeof(std::uint64_t) * 2 * m;
      const std::uint64_t aux_size{
          pointer_utility::get_and_advance<std::uint64_t>(aux_arg)};
      const std::byte *const aux{aux_arg};
      aux_arg += aux_size;

      buffer_type buffer;
      std::uint64_t *const buffer_data{buffer.get().data()};

#pragma omp parallel
      {
        transposition_type::template transpose_twiddle_before<modmul_type>(
            buffer_data, src, inner_m, num_columns,
            inner_m + buffer_padding_elements, num_columns, twiddles,
            2 * num_columns, 0);

        const std::byte *const aux_orig{aux};
#pragma omp for
        for (std::uint64_t i = 0; i < num_columns; ++i) {
          const std::byte *aux_local{aux_orig};
          inner_kernel_type::compute_inverse(
              &buffer_data[(inner_m + buffer_padding_elements) * i], aux_local);
        }

        transposition_type::transpose(dst, buffer_data, num_columns, inner_m,
                                      num_columns,
                                      inner_m + buffer_padding_elements);
      }
    } else {
      buffer_type buffer;
      twiddle_rows_inverse(dst, src, aux_arg, 0, inner_m, num_columns,
                           num_columns);
      compute_inverse_without_twiddle(dst, aux_arg, buffer);
    }
  }

  static void compute_inverse(std::uint64_t *const dst, const std::byte *&aux) {
    compute_inverse(dst, dst, aux);
  }
};

} // namespace sventt

#endif /* SVENTT_LAYER_AVX512_GENERIC_HPP_INCLUDED */

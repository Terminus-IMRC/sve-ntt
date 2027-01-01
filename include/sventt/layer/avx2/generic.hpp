// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2025 Yukimasa Sugizaki

#ifndef SVENTT_LAYER_AVX2_GENERIC_HPP_INCLUDED
#define SVENTT_LAYER_AVX2_GENERIC_HPP_INCLUDED

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include <immintrin.h>

#include <omp.h>

#include "sventt/common/avx2.hpp"
#include "sventt/options.hpp"
#include "sventt/twiddle.hpp"
#include "sventt/utility.hpp"
#include "sventt/vector.hpp"

namespace sventt {

struct GenericAVX2 : option::GenericVectorMixin {
  template <auto Options = OptionSet{}> class Layer {
    static_assert(validate_options_v<Options, GenericAVX2::option_keys>,
                  "invalid option passed to GenericAVX2");

  public:
    using modmul_type = option_type_t<Options, option_key::ModularMultiplier>;
    using modulus_type = typename modmul_type::modulus_type;
    using inner_kernel_type = option_type_t<Options, option_key::InnerKernel>;
    using transposition_type =
        option_type_t<Options, option_key::Transposition>;
    static constexpr std::uint64_t m{
        option_value<Options, option_key::TransformLength>};
    static constexpr std::uint64_t buffer_padding_elements{
        option_value<Options, option_key::BufferPadding>};
    static constexpr std::uint64_t twiddle_unroll_count{
        option_value<Options, option_key::UnrollAmount>};
    static constexpr std::uint64_t inverse_factor{
        option_value_or<Options, option_key::InverseFactor, UINT64_C(1)>};
    static constexpr bool transpose_in_place{
        has_option_v<Options, option_key::TransposeInPlace>};
    static constexpr bool fuse_twiddle{
        has_option_v<Options, option_key::FuseTwiddle>};
    static constexpr TwiddleTableMode twiddle_mode{
        option_value_or<Options, option_key::TwiddleMode,
                        TwiddleTableMode::full>};

  private:
    static constexpr std::uint64_t cntd{avx2::cntd};

  public:
    static_assert(m % inner_kernel_type::get_m() == 0);
    static_assert(!transpose_in_place ||
                  m / inner_kernel_type::get_m() == inner_kernel_type::get_m());
    static_assert(!fuse_twiddle || !transpose_in_place);
    static_assert(!fuse_twiddle || twiddle_mode == TwiddleTableMode::full,
                  "fuse_twiddle requires paired full twiddle tables");

    static constexpr std::uint64_t get_m(void) { return m; }

    static constexpr std::uint64_t get_radix(void) {
      return inner_kernel_type::get_m();
    }

    static constexpr std::uint64_t get_twiddle_words(void) {
      constexpr std::uint64_t inner_m{inner_kernel_type::get_m()};
      if constexpr (twiddle_mode == TwiddleTableMode::full) {
        return 2 * m;
      } else if constexpr (twiddle_mode == TwiddleTableMode::row_factor) {
        return 5 * inner_m;
      } else {
        return m;
      }
    }

    class buffer_type {

      static constexpr std::uint64_t length{
          transpose_in_place
              ? 0
              : ((inner_kernel_type::get_m() + buffer_padding_elements) *
                     (m / inner_kernel_type::get_m()) -
                 buffer_padding_elements)};

      std::unique_ptr<std::uint64_t[]> buffer{
          std::make_unique_for_overwrite<std::uint64_t[]>(length)};

    public:
      std::uint64_t *get(void) { return buffer.get(); }

      /* Pages are faulted in by the threads that use them. */
      void touch_pages_cyclically(void) {}
    };

  private:
    static constexpr std::uint64_t twiddle_values{get_twiddle_words()};

    template <class vector_type>
    static void push_vector(vector_type &aux, const __m256i x) {
      alignas(32) std::uint64_t values[cntd];
      avx2::store(values, x);
      for (std::uint64_t i{}; i < cntd; ++i) {
        aux.push_back(values[i]);
      }
    }

    template <class vector_type>
    static void prepare_twiddles(vector_type &aux,
                                 const std::uint64_t omega_m) {
      constexpr std::uint64_t inner_m{inner_kernel_type::get_m()};
      constexpr std::uint64_t num_columns{m / inner_m};
      for (std::uint64_t j{}; j < inner_m; ++j) {
        const std::uint64_t omega_j{modulus_type::power(
            omega_m, bitreverse(j) >> (65 - std::bit_width(inner_m)))};
        const std::uint64_t step_scalar{modulus_type::power(omega_j, cntd)};
        const std::uint64_t step_montgomery{
            modmul_type::to_montgomery(step_scalar)};

        std::uint64_t omega_lane{1};
        std::uint64_t lanes[cntd];
        for (std::uint64_t i{}; i < cntd; ++i) {
          lanes[i] = modmul_type::to_montgomery(omega_lane);
          omega_lane = modulus_type::multiply(omega_lane, omega_j);
        }

        __m256i w{avx2::load(lanes)};
        if constexpr (twiddle_mode == TwiddleTableMode::row_factor) {
          push_vector(aux, w);
          aux.push_back(step_montgomery);
        } else {
          const __m256i step{avx2::set1(step_montgomery)};
          const __m256i step_precomp{modmul_type::precompute(step)};
          for (std::uint64_t i{}; i < num_columns; i += cntd) {
            if constexpr (twiddle_mode == TwiddleTableMode::full) {
              push_vector(aux, w);
              push_vector(aux, modmul_type::precompute(w));
            } else if constexpr (twiddle_mode ==
                                 TwiddleTableMode::multiplier_only) {
              push_vector(aux, w);
            } else {
              push_vector(aux, modmul_type::precompute(w));
            }
            w = modmul_type::multiply_normalize(w, step, step_precomp);
          }
        }
      }
    }

    template <class vector_type>
    static void prepare_twiddles_scaled(vector_type &aux,
                                        const std::uint64_t omega_m,
                                        const std::uint64_t scale) {
      constexpr std::uint64_t inner_m{inner_kernel_type::get_m()};
      constexpr std::uint64_t num_columns{m / inner_m};
      for (std::uint64_t j{}; j < inner_m; ++j) {
        const std::uint64_t omega_j{modulus_type::power(
            omega_m, bitreverse(j) >> (65 - std::bit_width(inner_m)))};
        const std::uint64_t step_scalar{modulus_type::power(omega_j, cntd)};
        const std::uint64_t step_montgomery{
            modmul_type::to_montgomery(step_scalar)};

        std::uint64_t omega_lane{1};
        std::uint64_t lanes[cntd];
        for (std::uint64_t i{}; i < cntd; ++i) {
          lanes[i] = modmul_type::to_montgomery(
              modulus_type::multiply(omega_lane, scale));
          omega_lane = modulus_type::multiply(omega_lane, omega_j);
        }

        __m256i w{avx2::load(lanes)};
        if constexpr (twiddle_mode == TwiddleTableMode::row_factor) {
          push_vector(aux, w);
          aux.push_back(step_montgomery);
        } else {
          const __m256i step{avx2::set1(step_montgomery)};
          const __m256i step_precomp{modmul_type::precompute(step)};
          for (std::uint64_t i{}; i < num_columns; i += cntd) {
            if constexpr (twiddle_mode == TwiddleTableMode::full) {
              push_vector(aux, w);
              push_vector(aux, modmul_type::precompute(w));
            } else if constexpr (twiddle_mode ==
                                 TwiddleTableMode::multiplier_only) {
              push_vector(aux, w);
            } else {
              push_vector(aux, modmul_type::precompute(w));
            }
            w = modmul_type::multiply_normalize(w, step, step_precomp);
          }
        }
      }
    }

    static void twiddle_rows(std::uint64_t *const dst,
                             const std::uint64_t *const src,
                             const std::uint64_t *const twiddles,
                             const std::uint64_t j_start,
                             const std::uint64_t j_end,
                             const std::uint64_t stride_dst,
                             const std::uint64_t stride_src) {
      constexpr std::uint64_t inner_m{inner_kernel_type::get_m()};
      constexpr std::uint64_t num_columns{m / inner_m};

      if constexpr (twiddle_mode == TwiddleTableMode::full) {
        constexpr std::uint64_t values_per_row{2 * num_columns};
        for (std::uint64_t j{j_start}; j < j_end; ++j) {
          const std::uint64_t *tw{twiddles + j * values_per_row};
          if constexpr (twiddle_unroll_count == 1) {
            for (std::uint64_t i{}; i < num_columns; i += cntd) {
              const __m256i w{avx2::load(tw)};
              const __m256i wp{avx2::load(tw + cntd)};
              tw += 2 * cntd;

              __m256i t{avx2::load(&src[stride_src * j + i])};
              t = modmul_type::multiply_normalize(t, w, wp);
              avx2::store(&dst[stride_dst * j + i], t);
            }
          } else if constexpr (twiddle_unroll_count == 2) {
            for (std::uint64_t i{}; i < num_columns; i += cntd * 2) {
              const __m256i w0{avx2::load(tw)};
              const __m256i wp0{avx2::load(tw + cntd)};
              const __m256i w1{avx2::load(tw + 2 * cntd)};
              const __m256i wp1{avx2::load(tw + 3 * cntd)};
              tw += 4 * cntd;

              __m256i t0{avx2::load(&src[stride_src * j + i + cntd * 0])};
              __m256i t1{avx2::load(&src[stride_src * j + i + cntd * 1])};
              t0 = modmul_type::multiply_normalize(t0, w0, wp0);
              t1 = modmul_type::multiply_normalize(t1, w1, wp1);
              avx2::store(&dst[stride_dst * j + i + cntd * 0], t0);
              avx2::store(&dst[stride_dst * j + i + cntd * 1], t1);
            }
          } else if constexpr (twiddle_unroll_count == 4) {
            for (std::uint64_t i{}; i < num_columns; i += cntd * 4) {
              const __m256i w0{avx2::load(tw)};
              const __m256i wp0{avx2::load(tw + cntd)};
              const __m256i w1{avx2::load(tw + 2 * cntd)};
              const __m256i wp1{avx2::load(tw + 3 * cntd)};
              const __m256i w2{avx2::load(tw + 4 * cntd)};
              const __m256i wp2{avx2::load(tw + 5 * cntd)};
              const __m256i w3{avx2::load(tw + 6 * cntd)};
              const __m256i wp3{avx2::load(tw + 7 * cntd)};
              tw += 8 * cntd;

              __m256i t0{avx2::load(&src[stride_src * j + i + cntd * 0])};
              __m256i t1{avx2::load(&src[stride_src * j + i + cntd * 1])};
              __m256i t2{avx2::load(&src[stride_src * j + i + cntd * 2])};
              __m256i t3{avx2::load(&src[stride_src * j + i + cntd * 3])};
              t0 = modmul_type::multiply_normalize(t0, w0, wp0);
              t1 = modmul_type::multiply_normalize(t1, w1, wp1);
              t2 = modmul_type::multiply_normalize(t2, w2, wp2);
              t3 = modmul_type::multiply_normalize(t3, w3, wp3);
              avx2::store(&dst[stride_dst * j + i + cntd * 0], t0);
              avx2::store(&dst[stride_dst * j + i + cntd * 1], t1);
              avx2::store(&dst[stride_dst * j + i + cntd * 2], t2);
              avx2::store(&dst[stride_dst * j + i + cntd * 3], t3);
            }
          } else {
            throw std::invalid_argument{"Unsupported twiddle unroll count"};
          }
        }
      } else if constexpr (twiddle_mode == TwiddleTableMode::row_factor) {
        constexpr std::uint64_t values_per_row{5};
        for (std::uint64_t j{j_start}; j < j_end; ++j) {
          const std::uint64_t *const row{twiddles + j * values_per_row};
          __m256i w{avx2::load(row)};
          const __m256i step{avx2::set1(row[cntd])};
          const __m256i step_precomp{modmul_type::precompute(step)};
          for (std::uint64_t i{}; i < num_columns; i += cntd) {
            const __m256i wp{modmul_type::precompute(w)};
            __m256i t{avx2::load(&src[stride_src * j + i])};
            t = modmul_type::multiply_normalize(t, w, wp);
            avx2::store(&dst[stride_dst * j + i], t);
            if (i + cntd < num_columns) {
              w = modmul_type::multiply_normalize(w, step, step_precomp);
            }
          }
        }
      } else {
        constexpr std::uint64_t values_per_row{num_columns};
        for (std::uint64_t j{j_start}; j < j_end; ++j) {
          const std::uint64_t *tw{twiddles + j * values_per_row};
          if constexpr (twiddle_unroll_count == 1) {
            for (std::uint64_t i{}; i < num_columns; i += cntd) {
              __m256i w0, wp0;
              if constexpr (twiddle_mode == TwiddleTableMode::multiplier_only) {
                w0 = avx2::load(tw);
                tw += cntd;
                wp0 = modmul_type::precompute(w0);
              } else {
                wp0 = avx2::load(tw);
                tw += cntd;
                w0 = modmul_type::reconstruct(wp0);
              }

              __m256i t{avx2::load(&src[stride_src * j + i])};
              t = modmul_type::multiply_normalize(t, w0, wp0);
              avx2::store(&dst[stride_dst * j + i], t);
            }
          } else if constexpr (twiddle_unroll_count == 2) {
            for (std::uint64_t i{}; i < num_columns; i += cntd * 2) {
              __m256i w0, wp0, w1, wp1;
              if constexpr (twiddle_mode == TwiddleTableMode::multiplier_only) {
                w0 = avx2::load(tw);
                w1 = avx2::load(tw + cntd);
                tw += 2 * cntd;
                wp0 = modmul_type::precompute(w0);
                wp1 = modmul_type::precompute(w1);
              } else {
                wp0 = avx2::load(tw);
                wp1 = avx2::load(tw + cntd);
                tw += 2 * cntd;
                w0 = modmul_type::reconstruct(wp0);
                w1 = modmul_type::reconstruct(wp1);
              }

              __m256i t0{avx2::load(&src[stride_src * j + i + cntd * 0])};
              __m256i t1{avx2::load(&src[stride_src * j + i + cntd * 1])};
              t0 = modmul_type::multiply_normalize(t0, w0, wp0);
              t1 = modmul_type::multiply_normalize(t1, w1, wp1);
              avx2::store(&dst[stride_dst * j + i + cntd * 0], t0);
              avx2::store(&dst[stride_dst * j + i + cntd * 1], t1);
            }
          } else if constexpr (twiddle_unroll_count == 4) {
            for (std::uint64_t i{}; i < num_columns; i += cntd * 4) {
              __m256i w0, wp0, w1, wp1, w2, wp2, w3, wp3;
              if constexpr (twiddle_mode == TwiddleTableMode::multiplier_only) {
                w0 = avx2::load(tw + 0 * cntd);
                w1 = avx2::load(tw + 1 * cntd);
                w2 = avx2::load(tw + 2 * cntd);
                w3 = avx2::load(tw + 3 * cntd);
                tw += 4 * cntd;
                wp0 = modmul_type::precompute(w0);
                wp1 = modmul_type::precompute(w1);
                wp2 = modmul_type::precompute(w2);
                wp3 = modmul_type::precompute(w3);
              } else {
                wp0 = avx2::load(tw + 0 * cntd);
                wp1 = avx2::load(tw + 1 * cntd);
                wp2 = avx2::load(tw + 2 * cntd);
                wp3 = avx2::load(tw + 3 * cntd);
                tw += 4 * cntd;
                w0 = modmul_type::reconstruct(wp0);
                w1 = modmul_type::reconstruct(wp1);
                w2 = modmul_type::reconstruct(wp2);
                w3 = modmul_type::reconstruct(wp3);
              }

              __m256i t0{avx2::load(&src[stride_src * j + i + cntd * 0])};
              __m256i t1{avx2::load(&src[stride_src * j + i + cntd * 1])};
              __m256i t2{avx2::load(&src[stride_src * j + i + cntd * 2])};
              __m256i t3{avx2::load(&src[stride_src * j + i + cntd * 3])};
              t0 = modmul_type::multiply_normalize(t0, w0, wp0);
              t1 = modmul_type::multiply_normalize(t1, w1, wp1);
              t2 = modmul_type::multiply_normalize(t2, w2, wp2);
              t3 = modmul_type::multiply_normalize(t3, w3, wp3);
              avx2::store(&dst[stride_dst * j + i + cntd * 0], t0);
              avx2::store(&dst[stride_dst * j + i + cntd * 1], t1);
              avx2::store(&dst[stride_dst * j + i + cntd * 2], t2);
              avx2::store(&dst[stride_dst * j + i + cntd * 3], t3);
            }
          } else {
            throw std::invalid_argument{"Unsupported twiddle unroll count"};
          }
        }
      }
    }

  public:
    template <class vector_type> static void prepare_forward(vector_type &aux) {
      /* aux size, to be corrected later */
      aux.template push_back<std::uint64_t>({});
      const typename vector_type::size_type aux_pos_after_size{aux.size()};

      inner_kernel_type::prepare_forward(aux);
      prepare_twiddles(aux, modulus_type::get_root_forward(m));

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

      std::uint64_t *const buffer{buffer_arg.get()};

      if constexpr (transpose_in_place) {
        if (src == dst) {
          transposition_type::transpose(dst, inner_m);
        } else {
          transposition_type::transpose(dst, src, inner_m, m / inner_m, inner_m,
                                        m / inner_m);
        }
      } else {
        transposition_type::transpose(buffer, src, inner_m, m / inner_m,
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
              buffer + (inner_m + buffer_padding_elements) * i, aux);
        }
      }

      if constexpr (transpose_in_place) {
        transposition_type::transpose(dst, inner_m);
      } else {
        transposition_type::transpose(dst, buffer, m / inner_m, inner_m,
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
      const std::uint64_t *const twiddles{
          reinterpret_cast<const std::uint64_t *>(aux_arg) - twiddle_values};
      twiddle_rows(dst, src, twiddles, j_start, j_end, stride_dst, stride_src);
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
            reinterpret_cast<const std::uint64_t *>(aux_arg) - twiddle_values};

        buffer_type buffer;
        std::uint64_t *const buffer_data{buffer.get()};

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
                buffer_data + (inner_m + buffer_padding_elements) * i,
                aux_local);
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

    static void compute_forward(std::uint64_t *const dst,
                                const std::byte *&aux) {
      compute_forward(dst, dst, aux);
    }

    template <class vector_type> static void prepare_inverse(vector_type &aux) {
      constexpr std::uint64_t inner_m{inner_kernel_type::get_m()};
      constexpr std::uint64_t omega_m{modulus_type::get_root_inverse(m)};
      if (m / inner_m % cntd != 0) {
        throw std::invalid_argument{"AVX2 vector length is too large"};
      }
      if constexpr (inverse_factor == 1) {
        prepare_twiddles(aux, omega_m);
      } else {
        const std::uint64_t scale{modulus_type::invert(inverse_factor)};
        prepare_twiddles_scaled(aux, omega_m, scale);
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
      const std::uint64_t *const twiddles{
          reinterpret_cast<const std::uint64_t *>(aux_arg)};
      twiddle_rows(dst, src, twiddles, j_start, j_end, stride_dst, stride_src);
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

      aux_arg += sizeof(std::uint64_t) * twiddle_values;
      const std::byte *aux;
      {
        const std::uint64_t aux_size{
            pointer_utility::get_and_advance<std::uint64_t>(aux_arg)};
        aux = aux_arg;
        aux_arg += aux_size;
      }

      std::uint64_t *const buffer{buffer_arg.get()};

      if constexpr (transpose_in_place) {
        if (src == dst) {
          transposition_type::transpose(dst, inner_m);
        } else {
          transposition_type::transpose(dst, src, inner_m, m / inner_m, inner_m,
                                        m / inner_m);
        }
      } else {
        transposition_type::transpose(buffer, src, inner_m, m / inner_m,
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
              buffer + (inner_m + buffer_padding_elements) * i, aux);
        }
      }

      if constexpr (transpose_in_place) {
        transposition_type::transpose(dst, inner_m);
      } else {
        transposition_type::transpose(dst, buffer, m / inner_m, inner_m,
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
        aux_arg += sizeof(std::uint64_t) * twiddle_values;
        const std::uint64_t aux_size{
            pointer_utility::get_and_advance<std::uint64_t>(aux_arg)};
        const std::byte *const aux{aux_arg};
        aux_arg += aux_size;

        buffer_type buffer;
        std::uint64_t *const buffer_data{buffer.get()};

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
                buffer_data + (inner_m + buffer_padding_elements) * i,
                aux_local);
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

    static void compute_inverse(std::uint64_t *const dst,
                                const std::byte *&aux) {
      compute_inverse(dst, dst, aux);
    }
  };
};

} // namespace sventt

#endif /* SVENTT_LAYER_AVX2_GENERIC_HPP_INCLUDED */

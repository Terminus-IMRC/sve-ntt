// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2025 Yukimasa Sugizaki

#ifndef SVENTT_LAYER_AVX2_BLOCKED_GENERIC_HPP_INCLUDED
#define SVENTT_LAYER_AVX2_BLOCKED_GENERIC_HPP_INCLUDED

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <vector>

#include <immintrin.h>

#include <omp.h>

#include "sventt/common/avx2.hpp"
#include "sventt/layer/avx2/generic.hpp"
#include "sventt/options.hpp"
#include "sventt/twiddle.hpp"
#include "sventt/vector.hpp"

namespace sventt {

struct BlockedGenericAVX2 : option::BlockedGenericMixin {
  template <auto Options = OptionSet{}> class Layer {
    static_assert(validate_options_v<Options, BlockedGenericAVX2::option_keys>,
                  "invalid option passed to BlockedGenericAVX2");

  public:
    using modmul_type = option_type_t<Options, option_key::ModularMultiplier>;
    using modulus_type = typename modmul_type::modulus_type;
    using inner_kernel_type = option_type_t<Options, option_key::InnerKernel>;
    using transposition_type =
        option_type_t<Options, option_key::Transposition>;
    static constexpr std::uint64_t m{
        option_value<Options, option_key::TransformLength>};
    static constexpr std::uint64_t block_padding_elements{
        option_value<Options, option_key::BlockPadding>};
    static constexpr std::uint64_t twiddle_unroll_count{
        option_value<Options, option_key::UnrollAmount>};
    static constexpr std::uint64_t block_rows{
        option_value<Options, option_key::BlockRows>};
    static constexpr std::uint64_t inverse_factor{
        option_value_or<Options, option_key::InverseFactor, UINT64_C(1)>};
    static constexpr bool fuse_twiddle{
        has_option_v<Options, option_key::FuseTwiddle>};
    static constexpr TwiddleTableMode twiddle_mode{
        option_value_or<Options, option_key::TwiddleMode,
                        TwiddleTableMode::full>};

  private:
    static constexpr std::uint64_t cntd{avx2::cntd};
    static constexpr std::uint64_t twiddle_values{2 * m};

  public:
    static_assert(!fuse_twiddle || twiddle_mode == TwiddleTableMode::full,
                  "fuse_twiddle requires paired full twiddle tables");

  private:
    static constexpr auto generic_options{remove_option_v<
        filter_options_v<rename_option_key_v<Options, option_key::BlockPadding,
                                             option_key::BufferPadding>,
                         GenericAVX2::option_keys>,
        option_key::FuseTwiddle>};
    using generic_layer_type = GenericAVX2::Layer<generic_options>;

  public:
    static constexpr std::uint64_t get_m(void) { return m; }

    static constexpr std::uint64_t get_radix(void) {
      return inner_kernel_type::get_m();
    }

    class buffer_type {

      static constexpr std::uint64_t length{
          (inner_kernel_type::get_m() + block_padding_elements) * block_rows -
          block_padding_elements};
      /*
       * Align the length to 4096 bytes to avoid false Store Fetch Interlocks
       * (SFIs) on A64FX.
       */
      static constexpr std::uint64_t length_aligned{
          (length % 512 == 0) ? length : length + 512 - length % 512};

      std::unique_ptr<std::uint64_t[]> buffer{
          std::make_unique_for_overwrite<std::uint64_t[]>(
              length_aligned * omp_get_max_threads())};

    public:
      std::uint64_t *get(const std::uint64_t thread_num) {
        return buffer.get() + length_aligned * thread_num;
      }

      /* Pages are faulted in by the threads that use them. */
      void touch_pages_cyclically(void) {}
    };

    template <class vector_type> static void prepare_forward(vector_type &aux) {
      constexpr std::uint64_t inner_m{inner_kernel_type::get_m()};

      if (block_rows % cntd != 0) {
        throw std::invalid_argument{
            "Block size needs to be a multiple of cntd"};
      }
      if (m / inner_m % block_rows != 0) {
        throw std::invalid_argument{"AVX2 vector length is too large"};
      }

      generic_layer_type::prepare_forward(aux);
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

      std::uint64_t *const buffer{buffer_arg.get(omp_get_thread_num())};

      const std::byte *const aux_orig{aux};
#pragma omp for
      for (std::uint64_t i = 0; i < m / inner_m; i += block_rows) {
        transposition_type::transpose(buffer, &src[i], inner_m, block_rows,
                                      inner_m + block_padding_elements,
                                      m / inner_m);

        for (std::uint64_t ii{}; ii < block_rows; ++ii) {
          aux = aux_orig;
          inner_kernel_type::compute_forward(
              &buffer[(inner_m + block_padding_elements) * ii], aux);
        }

        transposition_type::transpose(&dst[i], buffer, block_rows, inner_m,
                                      m / inner_m,
                                      inner_m + block_padding_elements);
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
      generic_layer_type::twiddle_rows_forward(dst, src, aux_arg, j_start,
                                               j_end, stride_dst, stride_src);
    }

    static void twiddle_rows_forward(std::uint64_t *const dst,
                                     const std::byte *const aux,
                                     const std::uint64_t j_start,
                                     const std::uint64_t j_end,
                                     const std::uint64_t stride) {
      generic_layer_type::twiddle_rows_forward(dst, aux, j_start, j_end,
                                               stride);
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

#pragma omp parallel
        {
          std::uint64_t *const buffer_data{buffer.get(omp_get_thread_num())};
          const std::byte *const aux_orig{aux};
#pragma omp for
          for (std::uint64_t i = 0; i < num_columns; i += block_rows) {
            transposition_type::transpose(
                buffer_data, &src[i], inner_m, block_rows,
                inner_m + block_padding_elements, num_columns);

            for (std::uint64_t ii{}; ii < block_rows; ++ii) {
              const std::byte *aux_local{aux_orig};
              inner_kernel_type::compute_forward(
                  buffer_data + (inner_m + block_padding_elements) * ii,
                  aux_local);
            }

            transposition_type::template transpose_twiddle_after<modmul_type>(
                &dst[i], buffer_data, block_rows, inner_m, num_columns,
                inner_m + block_padding_elements, twiddles, 2 * num_columns, i);
          }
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

      if (block_rows % cntd != 0) {
        throw std::invalid_argument{
            "Block size needs to be a multiple of cntd"};
      }
      if (m / inner_m % block_rows != 0) {
        throw std::invalid_argument{"AVX2 vector length is too large"};
      }

      generic_layer_type::prepare_inverse(aux);
    }

    static void twiddle_rows_inverse(std::uint64_t *const dst,
                                     const std::uint64_t *const src,
                                     const std::byte *const aux_arg,
                                     const std::uint64_t j_start,
                                     const std::uint64_t j_end,
                                     const std::uint64_t stride_dst,
                                     const std::uint64_t stride_src) {
      generic_layer_type::twiddle_rows_inverse(dst, src, aux_arg, j_start,
                                               j_end, stride_dst, stride_src);
    }

    static void twiddle_rows_inverse(std::uint64_t *const dst,
                                     const std::byte *const aux,
                                     const std::uint64_t j_start,
                                     const std::uint64_t j_end,
                                     const std::uint64_t stride) {
      generic_layer_type::twiddle_rows_inverse(dst, aux, j_start, j_end,
                                               stride);
    }

    static void compute_inverse_without_twiddle(std::uint64_t *const dst,
                                                const std::uint64_t *const src,
                                                const std::byte *&aux_arg,
                                                buffer_type &buffer_arg) {
      constexpr std::uint64_t inner_m{inner_kernel_type::get_m()};

      aux_arg +=
          sizeof(std::uint64_t) * generic_layer_type::get_twiddle_words();
      const std::byte *aux;
      {
        const std::uint64_t aux_size{
            pointer_utility::get_and_advance<std::uint64_t>(aux_arg)};
        aux = aux_arg;
        aux_arg += aux_size;
      }

      std::uint64_t *const buffer{buffer_arg.get(omp_get_thread_num())};

      const std::byte *const aux_orig{aux};
#pragma omp for
      for (std::uint64_t i = 0; i < m / inner_m; i += block_rows) {
        transposition_type::transpose(buffer, &src[i], inner_m, block_rows,
                                      inner_m + block_padding_elements,
                                      m / inner_m);

        for (std::uint64_t ii{}; ii < block_rows; ++ii) {
          aux = aux_orig;
          inner_kernel_type::compute_inverse(
              &buffer[(inner_m + block_padding_elements) * ii], aux);
        }

        transposition_type::transpose(&dst[i], buffer, block_rows, inner_m,
                                      m / inner_m,
                                      inner_m + block_padding_elements);
      }
    }

    static void compute_inverse_without_twiddle(std::uint64_t *const dst,
                                                const std::uint64_t *const src,
                                                const std::byte *&aux_arg) {
      buffer_type buffer;
      compute_inverse_without_twiddle(dst, src, aux_arg, buffer);
    }

    static void compute_inverse_without_twiddle(std::uint64_t *const dst,
                                                const std::byte *&aux,
                                                buffer_type &buffer) {
      compute_inverse_without_twiddle(dst, dst, aux, buffer);
    }

    static void compute_inverse_without_twiddle(std::uint64_t *const dst,
                                                const std::byte *&aux) {
      compute_inverse_without_twiddle(dst, dst, aux);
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

#pragma omp parallel
        {
          std::uint64_t *const buffer_data{buffer.get(omp_get_thread_num())};
          const std::byte *const aux_orig{aux};
#pragma omp for
          for (std::uint64_t i = 0; i < num_columns; i += block_rows) {
            transposition_type::template transpose_twiddle_before<modmul_type>(
                buffer_data, &src[i], inner_m, block_rows,
                inner_m + block_padding_elements, num_columns, twiddles,
                2 * num_columns, i);

            for (std::uint64_t ii{}; ii < block_rows; ++ii) {
              const std::byte *aux_local{aux_orig};
              inner_kernel_type::compute_inverse(
                  buffer_data + (inner_m + block_padding_elements) * ii,
                  aux_local);
            }

            transposition_type::transpose(&dst[i], buffer_data, block_rows,
                                          inner_m, num_columns,
                                          inner_m + block_padding_elements);
          }
        }
      } else {
        twiddle_rows_inverse(dst, src, aux_arg, 0, inner_m, num_columns,
                             num_columns);
        compute_inverse_without_twiddle(dst, aux_arg);
      }
    }

    static void compute_inverse(std::uint64_t *const dst,
                                const std::byte *&aux) {
      compute_inverse(dst, dst, aux);
    }
  };
};

} // namespace sventt

#endif /* SVENTT_LAYER_AVX2_BLOCKED_GENERIC_HPP_INCLUDED */

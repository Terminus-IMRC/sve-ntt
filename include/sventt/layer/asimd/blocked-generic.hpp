// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2025 Yukimasa Sugizaki

#ifndef SVENTT_LAYER_ASIMD_BLOCKED_GENERIC_HPP_INCLUDED
#define SVENTT_LAYER_ASIMD_BLOCKED_GENERIC_HPP_INCLUDED

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <utility>
#include <vector>

#include <arm_neon.h>

#include <omp.h>

#include "sventt/common/asimd.hpp"
#include "sventt/layer/asimd/generic.hpp"
#include "sventt/options.hpp"
#include "sventt/twiddle.hpp"
#include "sventt/vector.hpp"

namespace sventt {

struct BlockedGenericASIMD : option::BlockedGenericMixin {
  template <auto Options = OptionSet{}> class Layer {
    static_assert(validate_options_v<Options, BlockedGenericASIMD::option_keys>,
                  "invalid option passed to BlockedGenericASIMD");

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
    static constexpr std::uint64_t cntd{asimd::cntd};
    static_assert(!fuse_twiddle || twiddle_mode == TwiddleTableMode::full);

    static constexpr auto generic_options{
        filter_options_v<rename_option_key_v<Options, option_key::BlockPadding,
                                             option_key::BufferPadding>,
                         GenericASIMD::option_keys>};
    using generic_layer_type = GenericASIMD::Layer<generic_options>;

  public:
    static constexpr std::uint64_t get_m(void) { return m; }

    static constexpr std::uint64_t get_radix(void) {
      return inner_kernel_type::get_m();
    }

    class buffer_type {

      std::uint64_t length_aligned{};
      std::uint64_t num_buffers{};
      bool allocate_huge_pages{};
      PageMemory<std::uint64_t> buffer;

      static std::vector<PageMemory<std::uint64_t>> &cache(void) {
        static thread_local std::vector<PageMemory<std::uint64_t>> buffers;
        return buffers;
      }

    public:
      buffer_type(void) {
        constexpr std::uint64_t inner_m{inner_kernel_type::get_m()};
        const std::uint64_t length{(inner_m + block_padding_elements) *
                                       block_rows -
                                   block_padding_elements};
        /*
         * Align the length to 4096 bytes to avoid false Store Fetch Interlocks
         * (SFIs) on A64FX.
         */
        length_aligned =
            (length % 512 == 0) ? length : length + 512 - length % 512;
        if constexpr (m / inner_m == block_rows) {
          num_buffers = 1;
        } else {
          num_buffers = static_cast<std::uint64_t>(
              std::max(omp_get_max_threads(), omp_get_num_threads()));
        }
        allocate_huge_pages =
            length_aligned * num_buffers >= (std::uint64_t{1} << 18);

        const std::uint64_t total{length_aligned * num_buffers};
        auto &pool{cache()};
        if (!pool.empty() && pool.back().size() == total) {
          buffer = std::move(pool.back());
          pool.pop_back();
        } else {
          if (pool.capacity() == 0) {
            pool.reserve(4);
          }
          buffer.reset(total, allocate_huge_pages ? MemoryOption::huge_pages
                                                  : MemoryOption::normal);
        }
      }

      ~buffer_type(void) { cache().push_back(std::move(buffer)); }

      std::uint64_t *get(const std::uint64_t thread_num) {
        return &buffer[length_aligned * thread_num];
      }

      void touch_pages_cyclically(void) {
        if (!allocate_huge_pages) {
          return;
        }

        constexpr std::uint64_t page_elements{std::uint64_t{1} << 18};
#pragma omp parallel
        {
          const std::uint64_t num_threads{
              static_cast<std::uint64_t>(omp_get_num_threads())};
          for (std::uint64_t i = omp_get_thread_num(); i < num_buffers;
               i += num_threads) {
            for (std::uint64_t j{}; j < length_aligned; j += page_elements) {
              buffer[length_aligned * i + j] = {};
            }
          }
        }
      }
    };

    template <class vector_type> static void prepare_forward(vector_type &aux) {
      constexpr std::uint64_t inner_m{inner_kernel_type::get_m()};

      if (block_rows % cntd != 0) {
        throw std::invalid_argument{
            "Block size needs to be a multiple of cntd"};
      }
      if (m / inner_m % block_rows != 0) {
        throw std::invalid_argument{"ASIMD vector length is too large"};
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

      const std::byte *const aux_orig{aux};
      if constexpr (m / inner_m == block_rows) {
        if (omp_get_num_threads() > 1) {
          std::uint64_t *const buffer{buffer_arg.get(0)};

#pragma omp single
          {
            transposition_type::transpose(buffer, src, inner_m, block_rows,
                                          inner_m + block_padding_elements,
                                          m / inner_m);
          }

#pragma omp for
          for (std::uint64_t ii = 0; ii < block_rows; ++ii) {
            const std::byte *aux_thread{aux_orig};
            inner_kernel_type::compute_forward(
                &buffer[(inner_m + block_padding_elements) * ii], aux_thread);
          }

#pragma omp single
          {
            transposition_type::transpose(dst, buffer, block_rows, inner_m,
                                          m / inner_m,
                                          inner_m + block_padding_elements);
          }
          return;
        }
      }

      std::uint64_t *const buffer{buffer_arg.get(omp_get_thread_num())};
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
            reinterpret_cast<const std::uint64_t *>(aux_arg) - 2 * m};

        buffer_type buffer;
        const std::byte *const aux_orig{aux};

        if constexpr (num_columns == block_rows) {
#pragma omp parallel
          {
            std::uint64_t *const buffer_data{buffer.get(0)};

#pragma omp single
            {
              transposition_type::transpose(
                  buffer_data, src, inner_m, block_rows,
                  inner_m + block_padding_elements, num_columns);
            }

#pragma omp for
            for (std::uint64_t ii = 0; ii < block_rows; ++ii) {
              const std::byte *aux_local{aux_orig};
              inner_kernel_type::compute_forward(
                  &buffer_data[(inner_m + block_padding_elements) * ii],
                  aux_local);
            }

#pragma omp single
            {
              transposition_type::template transpose_twiddle_after<modmul_type>(
                  dst, buffer_data, block_rows, inner_m, num_columns,
                  inner_m + block_padding_elements, twiddles, 2 * num_columns,
                  0);
            }
          }
        } else {
#pragma omp parallel
          {
            std::uint64_t *const buffer_data{buffer.get(omp_get_thread_num())};
#pragma omp for
            for (std::uint64_t i = 0; i < num_columns; i += block_rows) {
              transposition_type::transpose(
                  buffer_data, &src[i], inner_m, block_rows,
                  inner_m + block_padding_elements, num_columns);

              for (std::uint64_t ii{}; ii < block_rows; ++ii) {
                const std::byte *aux_local{aux_orig};
                inner_kernel_type::compute_forward(
                    &buffer_data[(inner_m + block_padding_elements) * ii],
                    aux_local);
              }

              transposition_type::template transpose_twiddle_after<modmul_type>(
                  &dst[i], buffer_data, block_rows, inner_m, num_columns,
                  inner_m + block_padding_elements, twiddles, 2 * num_columns,
                  i);
            }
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
        throw std::invalid_argument{"ASIMD vector length is too large"};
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

      aux_arg += 8 * generic_layer_type::get_twiddle_words();
      const std::byte *aux;
      {
        const std::uint64_t aux_size{
            pointer_utility::get_and_advance<std::uint64_t>(aux_arg)};
        aux = aux_arg;
        aux_arg += aux_size;
      }

      const std::byte *const aux_orig{aux};
      if constexpr (m / inner_m == block_rows) {
        if (omp_get_num_threads() > 1) {
          std::uint64_t *const buffer{buffer_arg.get(0)};

#pragma omp single
          {
            transposition_type::transpose(buffer, src, inner_m, block_rows,
                                          inner_m + block_padding_elements,
                                          m / inner_m);
          }

#pragma omp for
          for (std::uint64_t ii = 0; ii < block_rows; ++ii) {
            const std::byte *aux_thread{aux_orig};
            inner_kernel_type::compute_inverse(
                &buffer[(inner_m + block_padding_elements) * ii], aux_thread);
          }

#pragma omp single
          {
            transposition_type::transpose(dst, buffer, block_rows, inner_m,
                                          m / inner_m,
                                          inner_m + block_padding_elements);
          }
          return;
        }
      }

      std::uint64_t *const buffer{buffer_arg.get(omp_get_thread_num())};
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
        aux_arg += sizeof(std::uint64_t) * 2 * m;
        const std::uint64_t aux_size{
            pointer_utility::get_and_advance<std::uint64_t>(aux_arg)};
        const std::byte *const aux{aux_arg};
        aux_arg += aux_size;

        buffer_type buffer;
        const std::byte *const aux_orig{aux};

        if constexpr (num_columns == block_rows) {
#pragma omp parallel
          {
            std::uint64_t *const buffer_data{buffer.get(0)};

#pragma omp single
            {
              transposition_type::template transpose_twiddle_before<
                  modmul_type>(buffer_data, src, inner_m, block_rows,
                               inner_m + block_padding_elements, num_columns,
                               twiddles, 2 * num_columns, 0);
            }

#pragma omp for
            for (std::uint64_t ii = 0; ii < block_rows; ++ii) {
              const std::byte *aux_local{aux_orig};
              inner_kernel_type::compute_inverse(
                  &buffer_data[(inner_m + block_padding_elements) * ii],
                  aux_local);
            }

#pragma omp single
            {
              transposition_type::transpose(dst, buffer_data, block_rows,
                                            inner_m, num_columns,
                                            inner_m + block_padding_elements);
            }
          }
        } else {
#pragma omp parallel
          {
            std::uint64_t *const buffer_data{buffer.get(omp_get_thread_num())};
#pragma omp for
            for (std::uint64_t i = 0; i < num_columns; i += block_rows) {
              transposition_type::template transpose_twiddle_before<
                  modmul_type>(buffer_data, &src[i], inner_m, block_rows,
                               inner_m + block_padding_elements, num_columns,
                               twiddles, 2 * num_columns, i);

              for (std::uint64_t ii{}; ii < block_rows; ++ii) {
                const std::byte *aux_local{aux_orig};
                inner_kernel_type::compute_inverse(
                    &buffer_data[(inner_m + block_padding_elements) * ii],
                    aux_local);
              }

              transposition_type::transpose(&dst[i], buffer_data, block_rows,
                                            inner_m, num_columns,
                                            inner_m + block_padding_elements);
            }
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

#endif /* SVENTT_LAYER_ASIMD_BLOCKED_GENERIC_HPP_INCLUDED */

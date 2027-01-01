// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2025 Yukimasa Sugizaki

#ifndef SVENTT_LAYER_SVE_GENERIC_HPP_INCLUDED
#define SVENTT_LAYER_SVE_GENERIC_HPP_INCLUDED

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include <arm_sve.h>

#include <omp.h>

#include "sventt/common/sve.hpp"
#include "sventt/options.hpp"
#include "sventt/twiddle.hpp"
#include "sventt/utility.hpp"
#include "sventt/vector.hpp"

namespace sventt {

struct GenericSVE : option::GenericVectorMixin {
  template <auto Options = OptionSet{}> class Layer {
    static_assert(validate_options_v<Options, GenericSVE::option_keys>,
                  "invalid option passed to GenericSVE");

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
    static void load_compressed_twiddle(svuint64_t &w, svuint64_t &wp,
                                        const std::uint64_t *const tw) {
      const svbool_t ptrue{svptrue_b8()};
      if constexpr (twiddle_mode == TwiddleTableMode::multiplier_only) {
        w = svld1(ptrue, tw);
        wp = modmul_type::precompute(w);
      } else {
        wp = svld1(ptrue, tw);
        w = modmul_type::reconstruct(wp);
      }
    }

    template <class vector_type>
    static void append_twiddle_table(vector_type &aux,
                                     const std::uint64_t omega_m,
                                     const std::uint64_t scale = 1) {
      constexpr std::uint64_t inner_m{inner_kernel_type::get_m()};
      constexpr std::uint64_t len{m / inner_m};
      const svbool_t ptrue{svptrue_b8()};

      for (std::uint64_t j{}; j < inner_m; ++j) {
        const std::uint64_t omega_j{modulus_type::power(
            omega_m, bitreverse(j) >> (65 - std::bit_width(inner_m)))};
        const std::uint64_t omega_j_cntd{modulus_type::power(omega_j, cntd)};
        const std::uint64_t factor_scalar{
            modmul_type::to_montgomery(omega_j_cntd)};
        const svuint64_t factor{svdup_u64(factor_scalar)};
        const svuint64_t factor_precomp{modmul_type::precompute(factor)};

        std::array<std::uint64_t, cntd> initial;
        std::uint64_t omega{1};
        for (std::uint64_t lane{}; lane < cntd; ++lane) {
          initial[lane] = modmul_type::to_montgomery(
              scale == 1 ? omega : modulus_type::multiply(omega, scale));
          omega = modulus_type::multiply(omega, omega_j);
        }

        if constexpr (twiddle_mode == TwiddleTableMode::row_factor) {
          for (std::uint64_t lane{}; lane < cntd; ++lane) {
            aux.push_back(initial[lane]);
          }
          aux.push_back(factor_scalar);
          continue;
        }

        svuint64_t w{svld1(ptrue, initial.data())};
        for (std::uint64_t i{}; i < len; i += cntd) {
          if constexpr (twiddle_mode == TwiddleTableMode::full) {
            const svuint64_t wp{modmul_type::precompute(w)};
            std::array<std::uint64_t, cntd> w_values, wp_values;
            svst1(ptrue, w_values.data(), w);
            svst1(ptrue, wp_values.data(), wp);
            for (std::uint64_t lane{}; lane < cntd; ++lane) {
              aux.push_back(w_values[lane]);
            }
            for (std::uint64_t lane{}; lane < cntd; ++lane) {
              aux.push_back(wp_values[lane]);
            }
          } else if constexpr (twiddle_mode ==
                               TwiddleTableMode::multiplier_only) {
            std::array<std::uint64_t, cntd> w_values;
            svst1(ptrue, w_values.data(), w);
            for (std::uint64_t lane{}; lane < cntd; ++lane) {
              aux.push_back(w_values[lane]);
            }
          } else {
            const svuint64_t wp{modmul_type::precompute(w)};
            std::array<std::uint64_t, cntd> wp_values;
            svst1(ptrue, wp_values.data(), wp);
            for (std::uint64_t lane{}; lane < cntd; ++lane) {
              aux.push_back(wp_values[lane]);
            }
          }
          w = modmul_type::multiply_normalize(w, factor, factor_precomp);
        }
      }
    }

    /* Keep the row loop inlined into the recursive NTT call site. */
    __attribute__((always_inline)) static void
    twiddle_rows(std::uint64_t *const dst, const std::uint64_t *const src,
                 const std::uint64_t *const table, const std::uint64_t j_start,
                 const std::uint64_t j_end, const std::uint64_t stride_dst,
                 const std::uint64_t stride_src) {
      constexpr std::uint64_t inner_m{inner_kernel_type::get_m()};
      constexpr std::uint64_t len{m / inner_m};
      const svbool_t ptrue{svptrue_b8()};

      if constexpr (twiddle_mode == TwiddleTableMode::row_factor) {
        for (std::uint64_t j{j_start}; j < j_end; ++j) {
          const std::uint64_t *const row{table + j * (cntd + 1)};
          svuint64_t w{svld1(ptrue, row)};
          const svuint64_t step{svdup_u64(row[cntd])};
          const svuint64_t step_precomp{modmul_type::precompute(step)};
          for (std::uint64_t i{}; i < len; i += cntd) {
            const svuint64_t wp{modmul_type::precompute(w)};
            svuint64_t t{svld1(ptrue, &src[stride_src * j + i])};

            t = modmul_type::multiply_normalize(t, w, wp);

            svst1(ptrue, &dst[stride_dst * j + i], t);
            if (i + cntd < len) {
              w = modmul_type::multiply_normalize(w, step, step_precomp);
            }
          }
        }
      } else if constexpr (twiddle_mode == TwiddleTableMode::full) {
        for (std::uint64_t j{j_start}; j < j_end; ++j) {
          const std::uint64_t *const row{table + j * (2 * len)};

          if constexpr (twiddle_unroll_count == 1) {
            for (std::uint64_t i{}; i < len; i += cntd) {
              const svuint64_t w{svld1(ptrue, &row[2 * i])};
              const svuint64_t wp{svld1(ptrue, &row[2 * i + cntd])};
              svuint64_t t{svld1(ptrue, &src[stride_src * j + i])};

              t = modmul_type::multiply_normalize(t, w, wp);

              svst1(ptrue, &dst[stride_dst * j + i], t);
            }
          } else if constexpr (twiddle_unroll_count == 2) {
            for (std::uint64_t i{}; i < len; i += cntd * 2) {
              const svuint64_t w0{svld1(ptrue, &row[2 * i])};
              const svuint64_t wp0{svld1(ptrue, &row[2 * i + cntd])};
              const svuint64_t w1{svld1(ptrue, &row[2 * i + 2 * cntd])};
              const svuint64_t wp1{svld1(ptrue, &row[2 * i + 3 * cntd])};
              svuint64_t t0{svld1(ptrue, &src[stride_src * j + i])};
              svuint64_t t1{svld1(ptrue, &src[stride_src * j + i + cntd])};

              t0 = modmul_type::multiply_normalize(t0, w0, wp0);
              t1 = modmul_type::multiply_normalize(t1, w1, wp1);

              svst1(ptrue, &dst[stride_dst * j + i], t0);
              svst1(ptrue, &dst[stride_dst * j + i + cntd], t1);
            }
          } else if constexpr (twiddle_unroll_count == 4) {
            for (std::uint64_t i{}; i < len; i += cntd * 4) {
              const svuint64_t w0{svld1(ptrue, &row[2 * i])};
              const svuint64_t wp0{svld1(ptrue, &row[2 * i + cntd])};
              const svuint64_t w1{svld1(ptrue, &row[2 * i + 2 * cntd])};
              const svuint64_t wp1{svld1(ptrue, &row[2 * i + 3 * cntd])};
              const svuint64_t w2{svld1(ptrue, &row[2 * i + 4 * cntd])};
              const svuint64_t wp2{svld1(ptrue, &row[2 * i + 5 * cntd])};
              const svuint64_t w3{svld1(ptrue, &row[2 * i + 6 * cntd])};
              const svuint64_t wp3{svld1(ptrue, &row[2 * i + 7 * cntd])};
              svuint64_t t0{svld1(ptrue, &src[stride_src * j + i])};
              svuint64_t t1{svld1(ptrue, &src[stride_src * j + i + cntd])};
              svuint64_t t2{svld1(ptrue, &src[stride_src * j + i + cntd * 2])};
              svuint64_t t3{svld1(ptrue, &src[stride_src * j + i + cntd * 3])};

              t0 = modmul_type::multiply_normalize(t0, w0, wp0);
              t1 = modmul_type::multiply_normalize(t1, w1, wp1);
              t2 = modmul_type::multiply_normalize(t2, w2, wp2);
              t3 = modmul_type::multiply_normalize(t3, w3, wp3);

              svst1(ptrue, &dst[stride_dst * j + i], t0);
              svst1(ptrue, &dst[stride_dst * j + i + cntd], t1);
              svst1(ptrue, &dst[stride_dst * j + i + cntd * 2], t2);
              svst1(ptrue, &dst[stride_dst * j + i + cntd * 3], t3);
            }
          } else {
            throw std::invalid_argument{"Unsupported twiddle unroll count"};
          }
        }
      } else {
        for (std::uint64_t j{j_start}; j < j_end; ++j) {
          const std::uint64_t *const row{table + j * len};

          if constexpr (twiddle_unroll_count == 1) {
            for (std::uint64_t i{}; i < len; i += cntd) {
              svuint64_t w, wp;
              load_compressed_twiddle(w, wp, &row[i]);
              svuint64_t t{svld1(ptrue, &src[stride_src * j + i])};

              t = modmul_type::multiply_normalize(t, w, wp);

              svst1(ptrue, &dst[stride_dst * j + i], t);
            }
          } else if constexpr (twiddle_unroll_count == 2) {
            for (std::uint64_t i{}; i < len; i += cntd * 2) {
              svuint64_t w0, wp0, w1, wp1;
              load_compressed_twiddle(w0, wp0, &row[i]);
              load_compressed_twiddle(w1, wp1, &row[i + cntd]);
              svuint64_t t0{svld1(ptrue, &src[stride_src * j + i])};
              svuint64_t t1{svld1(ptrue, &src[stride_src * j + i + cntd])};

              t0 = modmul_type::multiply_normalize(t0, w0, wp0);
              t1 = modmul_type::multiply_normalize(t1, w1, wp1);

              svst1(ptrue, &dst[stride_dst * j + i], t0);
              svst1(ptrue, &dst[stride_dst * j + i + cntd], t1);
            }
          } else if constexpr (twiddle_unroll_count == 4) {
            for (std::uint64_t i{}; i < len; i += cntd * 4) {
              svuint64_t w0, wp0, w1, wp1, w2, wp2, w3, wp3;
              load_compressed_twiddle(w0, wp0, &row[i]);
              load_compressed_twiddle(w1, wp1, &row[i + cntd]);
              load_compressed_twiddle(w2, wp2, &row[i + cntd * 2]);
              load_compressed_twiddle(w3, wp3, &row[i + cntd * 3]);
              svuint64_t t0{svld1(ptrue, &src[stride_src * j + i])};
              svuint64_t t1{svld1(ptrue, &src[stride_src * j + i + cntd])};
              svuint64_t t2{svld1(ptrue, &src[stride_src * j + i + cntd * 2])};
              svuint64_t t3{svld1(ptrue, &src[stride_src * j + i + cntd * 3])};

              t0 = modmul_type::multiply_normalize(t0, w0, wp0);
              t1 = modmul_type::multiply_normalize(t1, w1, wp1);
              t2 = modmul_type::multiply_normalize(t2, w2, wp2);
              t3 = modmul_type::multiply_normalize(t3, w3, wp3);

              svst1(ptrue, &dst[stride_dst * j + i], t0);
              svst1(ptrue, &dst[stride_dst * j + i + cntd], t1);
              svst1(ptrue, &dst[stride_dst * j + i + cntd * 2], t2);
              svst1(ptrue, &dst[stride_dst * j + i + cntd * 3], t3);
            }
          } else {
            throw std::invalid_argument{"Unsupported twiddle unroll count"};
          }
        }
      }
    }

  public:
    static_assert(m % inner_kernel_type::get_m() == 0);
    static_assert(!transpose_in_place ||
                  m / inner_kernel_type::get_m() == inner_kernel_type::get_m());
    static_assert(!fuse_twiddle || !transpose_in_place);
    static_assert(!fuse_twiddle || twiddle_mode == TwiddleTableMode::full);

    static constexpr std::uint64_t get_m(void) { return m; }

    static constexpr std::uint64_t get_radix(void) {
      return inner_kernel_type::get_m();
    }

    static constexpr std::uint64_t get_twiddle_words(void) {
      constexpr std::uint64_t inner_m{inner_kernel_type::get_m()};
      if constexpr (twiddle_mode == TwiddleTableMode::full) {
        return 2 * m;
      } else if constexpr (twiddle_mode == TwiddleTableMode::row_factor) {
        return (cntd + 1) * inner_m;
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

      PageMemory<std::uint64_t> buffer;

      static std::vector<PageMemory<std::uint64_t>> &cache(void) {
        static thread_local std::vector<PageMemory<std::uint64_t>> buffers;
        return buffers;
      }

    public:
      buffer_type(void) {
        auto &pool{cache()};
        if (!pool.empty() && pool.back().size() == length) {
          buffer = std::move(pool.back());
          pool.pop_back();
        } else {
          if (pool.capacity() == 0) {
            pool.reserve(4);
          }
          buffer.reset(length, m >= (std::uint64_t{1} << 18)
                                   ? MemoryOption::huge_pages
                                   : MemoryOption::normal);
        }
      }

      ~buffer_type(void) { cache().push_back(std::move(buffer)); }

      decltype(buffer) &get(void) { return buffer; }

      void touch_pages_cyclically(void) {
        if (m < (std::uint64_t{1} << 18)) {
          return;
        }

        constexpr std::uint64_t page_size{std::uint64_t{1} << 21};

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
      /* aux size, to be corrected later */
      aux.template push_back<std::uint64_t>({});
      const typename vector_type::size_type aux_pos_after_size{aux.size()};

      inner_kernel_type::prepare_forward(aux);

      constexpr std::uint64_t inner_m{inner_kernel_type::get_m()};
      if (m / inner_m % cntd != 0) {
        throw std::invalid_argument{"SVE vector length is too large"};
      }
      append_twiddle_table(aux, modulus_type::get_root_forward(m));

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
      const std::uint64_t *const table{
          reinterpret_cast<const std::uint64_t *>(aux_arg) -
          get_twiddle_words()};
      twiddle_rows(dst, src, table, j_start, j_end, stride_dst, stride_src);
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
                &buffer_data[(inner_m + buffer_padding_elements) * i],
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
      if (m / inner_m % cntd != 0) {
        throw std::invalid_argument{"SVE vector length is too large"};
      }
      if constexpr (inverse_factor == 1) {
        append_twiddle_table(aux, modulus_type::get_root_inverse(m));
      } else {
        const std::uint64_t scale{modulus_type::invert(inverse_factor)};
        append_twiddle_table(aux, modulus_type::get_root_inverse(m), scale);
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
      const std::uint64_t *const table{
          reinterpret_cast<const std::uint64_t *>(aux_arg)};
      twiddle_rows(dst, src, table, j_start, j_end, stride_dst, stride_src);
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

      aux_arg += 8 * get_twiddle_words();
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
                &buffer_data[(inner_m + buffer_padding_elements) * i],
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

#endif /* SVENTT_LAYER_SVE_GENERIC_HPP_INCLUDED */

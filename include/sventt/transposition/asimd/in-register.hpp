// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2025 Yukimasa Sugizaki

#ifndef SVENTT_TRANSPOSITION_ASIMD_IN_REGISTER_HPP_INCLUDED
#define SVENTT_TRANSPOSITION_ASIMD_IN_REGISTER_HPP_INCLUDED

#include <cstdint>
#include <stdexcept>

#include "sventt/common/asimd.hpp"
#include "sventt/options.hpp"
#include "sventt/transposition/asimd/common.hpp"

namespace sventt {

struct TransposeASIMDInRegister : option::TransposeTwoDimensionalMixin {
  template <auto Options = OptionSet{}> class Layer {
    static_assert(
        validate_options_v<Options, TransposeASIMDInRegister::option_keys>,
        "invalid option passed to TransposeASIMDInRegister");

    static constexpr std::uint64_t block_rows{
        option_value<Options, option_key::TransposeBlockRows>};
    static constexpr std::uint64_t block_cols{
        option_value<Options, option_key::BlockCols>};

  public:
    static void
    transpose(std::uint64_t *const dst, const std::uint64_t *const src,
              const std::uint64_t src_rows, const std::uint64_t src_cols,
              const std::uint64_t ld_dst, const std::uint64_t ld_src) {
      if (src_rows % block_rows != 0 || src_cols % block_cols != 0) {
        throw std::invalid_argument{
            "Matrix dimensions are not divisible by block dimensions"};
      }
      if (block_rows % asimd::cntd != 0 || block_cols % asimd::cntd != 0) {
        throw std::invalid_argument{
            "Block dimensions are not divisible by ASIMD vector length"};
      }

      for (std::uint64_t i{}; i < src_rows; i += block_rows) {
        for (std::uint64_t j{}; j < src_cols; j += block_cols) {
          for (std::uint64_t ii{}; ii < block_rows; ii += asimd::cntd) {
            for (std::uint64_t jj{}; jj < block_cols; jj += asimd::cntd) {
              uint64x2_t x0, x1;

              x0 = asimd::load(&src[ld_src * (i + ii + 0) + j + jj]);
              x1 = asimd::load(&src[ld_src * (i + ii + 1) + j + jj]);

              asimd::transpose_2x2(x0, x1);

              asimd::store(&dst[ld_dst * (j + jj + 0) + i + ii], x0);
              asimd::store(&dst[ld_dst * (j + jj + 1) + i + ii], x1);
            }
          }
        }
      }
    }

    template <class modmul_type>
    static void transpose_twiddle_before(
        std::uint64_t *const dst, const std::uint64_t *const src,
        const std::uint64_t src_rows, const std::uint64_t src_cols,
        const std::uint64_t ld_dst, const std::uint64_t ld_src,
        const std::uint64_t *const twiddles, const std::uint64_t twiddle_ld,
        const std::uint64_t column_offset) {
      if (src_rows % block_rows != 0 || src_cols % block_cols != 0) {
        throw std::invalid_argument{
            "Matrix dimensions are not divisible by block dimensions"};
      }
      if (block_rows % asimd::cntd != 0 || block_cols % asimd::cntd != 0) {
        throw std::invalid_argument{
            "Block dimensions are not divisible by ASIMD vector length"};
      }

      for (std::uint64_t i{}; i < src_rows; i += block_rows) {
        for (std::uint64_t j{}; j < src_cols; j += block_cols) {
          for (std::uint64_t ii{}; ii < block_rows; ii += asimd::cntd) {
            for (std::uint64_t jj{}; jj < block_cols; jj += asimd::cntd) {
              const std::uint64_t col{column_offset + j + jj};
              const std::uint64_t *const tw0{
                  &twiddles[(i + ii + 0) * twiddle_ld + 2 * col]};
              const std::uint64_t *const tw1{
                  &twiddles[(i + ii + 1) * twiddle_ld + 2 * col]};
              uint64x2_t x0, x1;

              x0 = asimd::load(&src[ld_src * (i + ii + 0) + j + jj]);
              x1 = asimd::load(&src[ld_src * (i + ii + 1) + j + jj]);

              x0 = modmul_type::multiply_normalize(
                  x0, asimd::load(tw0), asimd::load(&tw0[asimd::cntd]));
              x1 = modmul_type::multiply_normalize(
                  x1, asimd::load(tw1), asimd::load(&tw1[asimd::cntd]));

              asimd::transpose_2x2(x0, x1);

              asimd::store(&dst[ld_dst * (j + jj + 0) + i + ii], x0);
              asimd::store(&dst[ld_dst * (j + jj + 1) + i + ii], x1);
            }
          }
        }
      }
    }

    template <class modmul_type>
    static void transpose_twiddle_after(
        std::uint64_t *const dst, const std::uint64_t *const src,
        const std::uint64_t src_rows, const std::uint64_t src_cols,
        const std::uint64_t ld_dst, const std::uint64_t ld_src,
        const std::uint64_t *const twiddles, const std::uint64_t twiddle_ld,
        const std::uint64_t column_offset) {
      if (src_rows % block_rows != 0 || src_cols % block_cols != 0) {
        throw std::invalid_argument{
            "Matrix dimensions are not divisible by block dimensions"};
      }
      if (block_rows % asimd::cntd != 0 || block_cols % asimd::cntd != 0) {
        throw std::invalid_argument{
            "Block dimensions are not divisible by ASIMD vector length"};
      }

      for (std::uint64_t i{}; i < src_rows; i += block_rows) {
        for (std::uint64_t j{}; j < src_cols; j += block_cols) {
          for (std::uint64_t ii{}; ii < block_rows; ii += asimd::cntd) {
            for (std::uint64_t jj{}; jj < block_cols; jj += asimd::cntd) {
              const std::uint64_t col{column_offset + i + ii};
              const std::uint64_t *const tw0{
                  &twiddles[(j + jj + 0) * twiddle_ld + 2 * col]};
              const std::uint64_t *const tw1{
                  &twiddles[(j + jj + 1) * twiddle_ld + 2 * col]};
              uint64x2_t x0, x1;

              x0 = asimd::load(&src[ld_src * (i + ii + 0) + j + jj]);
              x1 = asimd::load(&src[ld_src * (i + ii + 1) + j + jj]);

              asimd::transpose_2x2(x0, x1);

              x0 = modmul_type::multiply_normalize(
                  x0, asimd::load(tw0), asimd::load(&tw0[asimd::cntd]));
              x1 = modmul_type::multiply_normalize(
                  x1, asimd::load(tw1), asimd::load(&tw1[asimd::cntd]));

              asimd::store(&dst[ld_dst * (j + jj + 0) + i + ii], x0);
              asimd::store(&dst[ld_dst * (j + jj + 1) + i + ii], x1);
            }
          }
        }
      }
    }
  };
};
;

struct TransposeParallelASIMDInRegister : option::TransposeTwoDimensionalMixin {
  template <auto Options = OptionSet{}> class Layer {
    static_assert(validate_options_v<
                      Options, TransposeParallelASIMDInRegister::option_keys>,
                  "invalid option passed to TransposeParallelASIMDInRegister");

    static constexpr std::uint64_t block_rows{
        option_value<Options, option_key::TransposeBlockRows>};
    static constexpr std::uint64_t block_cols{
        option_value<Options, option_key::BlockCols>};

  public:
    static void
    transpose(std::uint64_t *const dst, const std::uint64_t *const src,
              const std::uint64_t src_rows, const std::uint64_t src_cols,
              const std::uint64_t ld_dst, const std::uint64_t ld_src) {
      if (src_rows % block_rows != 0 || src_cols % block_cols != 0) {
        throw std::invalid_argument{
            "Matrix dimensions are not divisible by block dimensions"};
      }
      if (block_rows % asimd::cntd != 0 || block_cols % asimd::cntd != 0) {
        throw std::invalid_argument{
            "Block dimensions are not divisible by ASIMD vector length"};
      }

      /* TODO: Support block_rows != block_cols cases? */
      if (block_rows == block_cols && dst == src && src_rows == src_cols &&
          ld_dst == src_rows && ld_src == src_cols) {
        transpose(dst, src_rows);
        return;
      }

#pragma omp for collapse(2)
      for (std::uint64_t i = 0; i < src_rows; i += block_rows) {
        for (std::uint64_t j = 0; j < src_cols; j += block_cols) {
          for (std::uint64_t ii = 0; ii < block_rows; ii += asimd::cntd) {
            for (std::uint64_t jj = 0; jj < block_cols; jj += asimd::cntd) {
              uint64x2_t x0, x1;

              x0 = asimd::load(&src[ld_src * (i + ii + 0) + j + jj]);
              x1 = asimd::load(&src[ld_src * (i + ii + 1) + j + jj]);

              asimd::transpose_2x2(x0, x1);

              asimd::store(&dst[ld_dst * (j + jj + 0) + i + ii], x0);
              asimd::store(&dst[ld_dst * (j + jj + 1) + i + ii], x1);
            }
          }
        }
      }
    }

    template <class modmul_type>
    static void transpose_twiddle_before(
        std::uint64_t *const dst, const std::uint64_t *const src,
        const std::uint64_t src_rows, const std::uint64_t src_cols,
        const std::uint64_t ld_dst, const std::uint64_t ld_src,
        const std::uint64_t *const twiddles, const std::uint64_t twiddle_ld,
        const std::uint64_t column_offset) {
      if (src_rows % block_rows != 0 || src_cols % block_cols != 0) {
        throw std::invalid_argument{
            "Matrix dimensions are not divisible by block dimensions"};
      }
      if (block_rows % asimd::cntd != 0 || block_cols % asimd::cntd != 0) {
        throw std::invalid_argument{
            "Block dimensions are not divisible by ASIMD vector length"};
      }

#pragma omp for collapse(2)
      for (std::uint64_t i = 0; i < src_rows; i += block_rows) {
        for (std::uint64_t j = 0; j < src_cols; j += block_cols) {
          for (std::uint64_t ii = 0; ii < block_rows; ii += asimd::cntd) {
            for (std::uint64_t jj = 0; jj < block_cols; jj += asimd::cntd) {
              const std::uint64_t col{column_offset + j + jj};
              const std::uint64_t *const tw0{
                  &twiddles[(i + ii + 0) * twiddle_ld + 2 * col]};
              const std::uint64_t *const tw1{
                  &twiddles[(i + ii + 1) * twiddle_ld + 2 * col]};
              uint64x2_t x0, x1;

              x0 = asimd::load(&src[ld_src * (i + ii + 0) + j + jj]);
              x1 = asimd::load(&src[ld_src * (i + ii + 1) + j + jj]);

              x0 = modmul_type::multiply_normalize(
                  x0, asimd::load(tw0), asimd::load(&tw0[asimd::cntd]));
              x1 = modmul_type::multiply_normalize(
                  x1, asimd::load(tw1), asimd::load(&tw1[asimd::cntd]));

              asimd::transpose_2x2(x0, x1);

              asimd::store(&dst[ld_dst * (j + jj + 0) + i + ii], x0);
              asimd::store(&dst[ld_dst * (j + jj + 1) + i + ii], x1);
            }
          }
        }
      }
    }

    template <class modmul_type>
    static void transpose_twiddle_after(
        std::uint64_t *const dst, const std::uint64_t *const src,
        const std::uint64_t src_rows, const std::uint64_t src_cols,
        const std::uint64_t ld_dst, const std::uint64_t ld_src,
        const std::uint64_t *const twiddles, const std::uint64_t twiddle_ld,
        const std::uint64_t column_offset) {
      if (src_rows % block_rows != 0 || src_cols % block_cols != 0) {
        throw std::invalid_argument{
            "Matrix dimensions are not divisible by block dimensions"};
      }
      if (block_rows % asimd::cntd != 0 || block_cols % asimd::cntd != 0) {
        throw std::invalid_argument{
            "Block dimensions are not divisible by ASIMD vector length"};
      }

#pragma omp for collapse(2)
      for (std::uint64_t i = 0; i < src_rows; i += block_rows) {
        for (std::uint64_t j = 0; j < src_cols; j += block_cols) {
          for (std::uint64_t ii = 0; ii < block_rows; ii += asimd::cntd) {
            for (std::uint64_t jj = 0; jj < block_cols; jj += asimd::cntd) {
              const std::uint64_t col{column_offset + i + ii};
              const std::uint64_t *const tw0{
                  &twiddles[(j + jj + 0) * twiddle_ld + 2 * col]};
              const std::uint64_t *const tw1{
                  &twiddles[(j + jj + 1) * twiddle_ld + 2 * col]};
              uint64x2_t x0, x1;

              x0 = asimd::load(&src[ld_src * (i + ii + 0) + j + jj]);
              x1 = asimd::load(&src[ld_src * (i + ii + 1) + j + jj]);

              asimd::transpose_2x2(x0, x1);

              x0 = modmul_type::multiply_normalize(
                  x0, asimd::load(tw0), asimd::load(&tw0[asimd::cntd]));
              x1 = modmul_type::multiply_normalize(
                  x1, asimd::load(tw1), asimd::load(&tw1[asimd::cntd]));

              asimd::store(&dst[ld_dst * (j + jj + 0) + i + ii], x0);
              asimd::store(&dst[ld_dst * (j + jj + 1) + i + ii], x1);
            }
          }
        }
      }
    }

    static void transpose(std::uint64_t *const dst, const std::uint64_t dim) {
      if (block_rows != block_cols) {
        throw std::invalid_argument{
            "Block dimensions need to be equal at least for now"};
      }
      if (dim % block_rows != 0 || dim % block_cols != 0) {
        throw std::invalid_argument{
            "Matrix dimensions are not divisible by block dimensions"};
      }
      if (block_rows % asimd::cntd != 0 || block_cols % asimd::cntd != 0) {
        throw std::invalid_argument{
            "Block dimensions are not divisible by ASIMD vector length"};
      }

#pragma omp for collapse(2)
      for (std::uint64_t i = 0; i < dim; i += block_rows) {
        for (std::uint64_t j = 0; j <= i; j += block_cols) {
          if (j < i) {
            for (std::uint64_t ii = 0; ii < block_rows; ii += asimd::cntd) {
              for (std::uint64_t jj = 0; jj < block_cols; jj += asimd::cntd) {
                uint64x2_t x0, x1;
                uint64x2_t y0, y1;

                x0 = asimd::load(&dst[dim * (i + ii + 0) + j + jj]);
                x1 = asimd::load(&dst[dim * (i + ii + 1) + j + jj]);

                asimd::transpose_2x2(x0, x1);

                y0 = asimd::load(&dst[dim * (j + jj + 0) + i + ii]);
                y1 = asimd::load(&dst[dim * (j + jj + 1) + i + ii]);

                asimd::transpose_2x2(y0, y1);

                asimd::store(&dst[dim * (j + jj + 0) + i + ii], x0);
                asimd::store(&dst[dim * (j + jj + 1) + i + ii], x1);

                asimd::store(&dst[dim * (i + ii + 0) + j + jj], y0);
                asimd::store(&dst[dim * (i + ii + 1) + j + jj], y1);
              }
            }
          } else {
            /* The remaining i = j case. */
            for (std::uint64_t ii = 0; ii < block_rows; ii += asimd::cntd) {
              for (std::uint64_t jj = 0; jj < ii; jj += asimd::cntd) {
                uint64x2_t x0, x1;
                uint64x2_t y0, y1;

                x0 = asimd::load(&dst[dim * (i + ii + 0) + i + jj]);
                x1 = asimd::load(&dst[dim * (i + ii + 1) + i + jj]);

                asimd::transpose_2x2(x0, x1);

                y0 = asimd::load(&dst[dim * (i + jj + 0) + i + ii]);
                y1 = asimd::load(&dst[dim * (i + jj + 1) + i + ii]);

                asimd::transpose_2x2(y0, y1);

                asimd::store(&dst[dim * (i + jj + 0) + i + ii], x0);
                asimd::store(&dst[dim * (i + jj + 1) + i + ii], x1);

                asimd::store(&dst[dim * (i + ii + 0) + i + jj], y0);
                asimd::store(&dst[dim * (i + ii + 1) + i + jj], y1);
              }

              /* The remaining ii = jj case. */
              uint64x2_t x0, x1;

              x0 = asimd::load(&dst[dim * (i + ii + 0) + i + ii]);
              x1 = asimd::load(&dst[dim * (i + ii + 1) + i + ii]);

              asimd::transpose_2x2(x0, x1);

              asimd::store(&dst[dim * (i + ii + 0) + i + ii], x0);
              asimd::store(&dst[dim * (i + ii + 1) + i + ii], x1);
            }
          }
        }
      }
    }
  };
};
;

} // namespace sventt

#endif /* SVENTT_TRANSPOSITION_ASIMD_IN_REGISTER_HPP_INCLUDED */

// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2025 Yukimasa Sugizaki

#ifndef SVENTT_TRANSPOSITION_AVX2_IN_REGISTER_HPP_INCLUDED
#define SVENTT_TRANSPOSITION_AVX2_IN_REGISTER_HPP_INCLUDED

#include <cstdint>
#include <stdexcept>

#include "sventt/common/avx2.hpp"
#include "sventt/options.hpp"
#include "sventt/transposition/avx2/common.hpp"

namespace sventt {

struct TransposeAVX2InRegister : option::TransposeTwoDimensionalMixin {
  template <auto Options = OptionSet{}> class Layer {
    static_assert(
        validate_options_v<Options, TransposeAVX2InRegister::option_keys>,
        "invalid option passed to TransposeAVX2InRegister");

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
      if (block_rows % avx2::cntd != 0 || block_cols % avx2::cntd != 0) {
        throw std::invalid_argument{
            "Block dimensions are not divisible by AVX2 vector length"};
      }

      for (std::uint64_t j{}; j < src_cols; j += block_cols) {
        for (std::uint64_t i{}; i < src_rows; i += block_rows) {
          for (std::uint64_t jj{}; jj < block_cols; jj += avx2::cntd) {
            for (std::uint64_t ii{}; ii < block_rows; ii += avx2::cntd) {
              __m256i x0, x1, x2, x3;

              x0 = avx2::load(&src[ld_src * (i + ii + 0) + j + jj]);
              x1 = avx2::load(&src[ld_src * (i + ii + 1) + j + jj]);
              x2 = avx2::load(&src[ld_src * (i + ii + 2) + j + jj]);
              x3 = avx2::load(&src[ld_src * (i + ii + 3) + j + jj]);

              avx2::transpose_4x4(x0, x1, x2, x3);

              avx2::store(&dst[ld_dst * (j + jj + 0) + i + ii], x0);
              avx2::store(&dst[ld_dst * (j + jj + 1) + i + ii], x1);
              avx2::store(&dst[ld_dst * (j + jj + 2) + i + ii], x2);
              avx2::store(&dst[ld_dst * (j + jj + 3) + i + ii], x3);
            }
          }
        }
      }
    }

    /*
     * Multiply each source element by its twiddle factor before transposing.
     * Twiddles are laid out row-major as pairs of vectors (w, precomputed w)
     * for consecutive column blocks.
     */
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
      if (block_rows % avx2::cntd != 0 || block_cols % avx2::cntd != 0) {
        throw std::invalid_argument{
            "Block dimensions are not divisible by AVX2 vector length"};
      }

      for (std::uint64_t j{}; j < src_cols; j += block_cols) {
        for (std::uint64_t i{}; i < src_rows; i += block_rows) {
          for (std::uint64_t jj{}; jj < block_cols; jj += avx2::cntd) {
            for (std::uint64_t ii{}; ii < block_rows; ii += avx2::cntd) {
              const std::uint64_t col{column_offset + j + jj};
              const std::uint64_t *tw{twiddles + (i + ii) * twiddle_ld +
                                      2 * col};
              __m256i x0, x1, x2, x3;

              x0 = avx2::load(&src[ld_src * (i + ii + 0) + j + jj]);
              x0 = modmul_type::multiply_normalize(x0, avx2::load(tw),
                                                   avx2::load(tw + avx2::cntd));
              tw += twiddle_ld;

              x1 = avx2::load(&src[ld_src * (i + ii + 1) + j + jj]);
              x1 = modmul_type::multiply_normalize(x1, avx2::load(tw),
                                                   avx2::load(tw + avx2::cntd));
              tw += twiddle_ld;

              x2 = avx2::load(&src[ld_src * (i + ii + 2) + j + jj]);
              x2 = modmul_type::multiply_normalize(x2, avx2::load(tw),
                                                   avx2::load(tw + avx2::cntd));
              tw += twiddle_ld;

              x3 = avx2::load(&src[ld_src * (i + ii + 3) + j + jj]);
              x3 = modmul_type::multiply_normalize(x3, avx2::load(tw),
                                                   avx2::load(tw + avx2::cntd));

              avx2::transpose_4x4(x0, x1, x2, x3);

              avx2::store(&dst[ld_dst * (j + jj + 0) + i + ii], x0);
              avx2::store(&dst[ld_dst * (j + jj + 1) + i + ii], x1);
              avx2::store(&dst[ld_dst * (j + jj + 2) + i + ii], x2);
              avx2::store(&dst[ld_dst * (j + jj + 3) + i + ii], x3);
            }
          }
        }
      }
    }

    /*
     * Transpose and then multiply each destination element by its twiddle
     * factor before storing.
     */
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
      if (block_rows % avx2::cntd != 0 || block_cols % avx2::cntd != 0) {
        throw std::invalid_argument{
            "Block dimensions are not divisible by AVX2 vector length"};
      }

      for (std::uint64_t j{}; j < src_cols; j += block_cols) {
        for (std::uint64_t i{}; i < src_rows; i += block_rows) {
          for (std::uint64_t jj{}; jj < block_cols; jj += avx2::cntd) {
            for (std::uint64_t ii{}; ii < block_rows; ii += avx2::cntd) {
              const std::uint64_t col{column_offset + i + ii};
              const std::uint64_t *tw{twiddles + (j + jj) * twiddle_ld +
                                      2 * col};
              __m256i x0, x1, x2, x3;

              x0 = avx2::load(&src[ld_src * (i + ii + 0) + j + jj]);
              x1 = avx2::load(&src[ld_src * (i + ii + 1) + j + jj]);
              x2 = avx2::load(&src[ld_src * (i + ii + 2) + j + jj]);
              x3 = avx2::load(&src[ld_src * (i + ii + 3) + j + jj]);

              avx2::transpose_4x4(x0, x1, x2, x3);

              x0 = modmul_type::multiply_normalize(x0, avx2::load(tw),
                                                   avx2::load(tw + avx2::cntd));
              tw += twiddle_ld;
              avx2::store(&dst[ld_dst * (j + jj + 0) + i + ii], x0);

              x1 = modmul_type::multiply_normalize(x1, avx2::load(tw),
                                                   avx2::load(tw + avx2::cntd));
              tw += twiddle_ld;
              avx2::store(&dst[ld_dst * (j + jj + 1) + i + ii], x1);

              x2 = modmul_type::multiply_normalize(x2, avx2::load(tw),
                                                   avx2::load(tw + avx2::cntd));
              tw += twiddle_ld;
              avx2::store(&dst[ld_dst * (j + jj + 2) + i + ii], x2);

              x3 = modmul_type::multiply_normalize(x3, avx2::load(tw),
                                                   avx2::load(tw + avx2::cntd));
              avx2::store(&dst[ld_dst * (j + jj + 3) + i + ii], x3);
            }
          }
        }
      }
    }
  };
};
;

struct TransposeParallelAVX2InRegister : option::TransposeTwoDimensionalMixin {
  template <auto Options = OptionSet{}> class Layer {
    static_assert(validate_options_v<
                      Options, TransposeParallelAVX2InRegister::option_keys>,
                  "invalid option passed to TransposeParallelAVX2InRegister");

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
      if (block_rows % avx2::cntd != 0 || block_cols % avx2::cntd != 0) {
        throw std::invalid_argument{
            "Block dimensions are not divisible by AVX2 vector length"};
      }

      /* TODO: Support block_rows != block_cols cases? */
      if (block_rows == block_cols && dst == src && src_rows == src_cols &&
          ld_dst == src_rows && ld_src == src_cols) {
        transpose(dst, src_rows);
        return;
      }

#pragma omp for collapse(2)
      for (std::uint64_t j = 0; j < src_cols; j += block_cols) {
        for (std::uint64_t i = 0; i < src_rows; i += block_rows) {
          for (std::uint64_t jj = 0; jj < block_cols; jj += avx2::cntd) {
            for (std::uint64_t ii = 0; ii < block_rows; ii += avx2::cntd) {
              __m256i x0, x1, x2, x3;

              x0 = avx2::load(&src[ld_src * (i + ii + 0) + j + jj]);
              x1 = avx2::load(&src[ld_src * (i + ii + 1) + j + jj]);
              x2 = avx2::load(&src[ld_src * (i + ii + 2) + j + jj]);
              x3 = avx2::load(&src[ld_src * (i + ii + 3) + j + jj]);

              avx2::transpose_4x4(x0, x1, x2, x3);

              avx2::store(&dst[ld_dst * (j + jj + 0) + i + ii], x0);
              avx2::store(&dst[ld_dst * (j + jj + 1) + i + ii], x1);
              avx2::store(&dst[ld_dst * (j + jj + 2) + i + ii], x2);
              avx2::store(&dst[ld_dst * (j + jj + 3) + i + ii], x3);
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
      if (block_rows % avx2::cntd != 0 || block_cols % avx2::cntd != 0) {
        throw std::invalid_argument{
            "Block dimensions are not divisible by AVX2 vector length"};
      }

#pragma omp for collapse(2)
      for (std::uint64_t j = 0; j < src_cols; j += block_cols) {
        for (std::uint64_t i = 0; i < src_rows; i += block_rows) {
          for (std::uint64_t jj = 0; jj < block_cols; jj += avx2::cntd) {
            for (std::uint64_t ii = 0; ii < block_rows; ii += avx2::cntd) {
              const std::uint64_t col{column_offset + j + jj};
              const std::uint64_t *tw{twiddles + (i + ii) * twiddle_ld +
                                      2 * col};
              __m256i x0, x1, x2, x3;

              x0 = avx2::load(&src[ld_src * (i + ii + 0) + j + jj]);
              x0 = modmul_type::multiply_normalize(x0, avx2::load(tw),
                                                   avx2::load(tw + avx2::cntd));
              tw += twiddle_ld;

              x1 = avx2::load(&src[ld_src * (i + ii + 1) + j + jj]);
              x1 = modmul_type::multiply_normalize(x1, avx2::load(tw),
                                                   avx2::load(tw + avx2::cntd));
              tw += twiddle_ld;

              x2 = avx2::load(&src[ld_src * (i + ii + 2) + j + jj]);
              x2 = modmul_type::multiply_normalize(x2, avx2::load(tw),
                                                   avx2::load(tw + avx2::cntd));
              tw += twiddle_ld;

              x3 = avx2::load(&src[ld_src * (i + ii + 3) + j + jj]);
              x3 = modmul_type::multiply_normalize(x3, avx2::load(tw),
                                                   avx2::load(tw + avx2::cntd));

              avx2::transpose_4x4(x0, x1, x2, x3);

              avx2::store(&dst[ld_dst * (j + jj + 0) + i + ii], x0);
              avx2::store(&dst[ld_dst * (j + jj + 1) + i + ii], x1);
              avx2::store(&dst[ld_dst * (j + jj + 2) + i + ii], x2);
              avx2::store(&dst[ld_dst * (j + jj + 3) + i + ii], x3);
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
      if (block_rows % avx2::cntd != 0 || block_cols % avx2::cntd != 0) {
        throw std::invalid_argument{
            "Block dimensions are not divisible by AVX2 vector length"};
      }

#pragma omp for collapse(2)
      for (std::uint64_t j = 0; j < src_cols; j += block_cols) {
        for (std::uint64_t i = 0; i < src_rows; i += block_rows) {
          for (std::uint64_t jj = 0; jj < block_cols; jj += avx2::cntd) {
            for (std::uint64_t ii = 0; ii < block_rows; ii += avx2::cntd) {
              const std::uint64_t col{column_offset + i + ii};
              const std::uint64_t *tw{twiddles + (j + jj) * twiddle_ld +
                                      2 * col};
              __m256i x0, x1, x2, x3;

              x0 = avx2::load(&src[ld_src * (i + ii + 0) + j + jj]);
              x1 = avx2::load(&src[ld_src * (i + ii + 1) + j + jj]);
              x2 = avx2::load(&src[ld_src * (i + ii + 2) + j + jj]);
              x3 = avx2::load(&src[ld_src * (i + ii + 3) + j + jj]);

              avx2::transpose_4x4(x0, x1, x2, x3);

              x0 = modmul_type::multiply_normalize(x0, avx2::load(tw),
                                                   avx2::load(tw + avx2::cntd));
              tw += twiddle_ld;
              avx2::store(&dst[ld_dst * (j + jj + 0) + i + ii], x0);

              x1 = modmul_type::multiply_normalize(x1, avx2::load(tw),
                                                   avx2::load(tw + avx2::cntd));
              tw += twiddle_ld;
              avx2::store(&dst[ld_dst * (j + jj + 1) + i + ii], x1);

              x2 = modmul_type::multiply_normalize(x2, avx2::load(tw),
                                                   avx2::load(tw + avx2::cntd));
              tw += twiddle_ld;
              avx2::store(&dst[ld_dst * (j + jj + 2) + i + ii], x2);

              x3 = modmul_type::multiply_normalize(x3, avx2::load(tw),
                                                   avx2::load(tw + avx2::cntd));
              avx2::store(&dst[ld_dst * (j + jj + 3) + i + ii], x3);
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
      if (block_rows % avx2::cntd != 0 || block_cols % avx2::cntd != 0) {
        throw std::invalid_argument{
            "Block dimensions are not divisible by AVX2 vector length"};
      }

#pragma omp for collapse(2)
      for (std::uint64_t i = 0; i < dim; i += block_rows) {
        for (std::uint64_t j = 0; j <= i; j += block_cols) {
          if (j < i) {
            for (std::uint64_t ii = 0; ii < block_rows; ii += avx2::cntd) {
              for (std::uint64_t jj = 0; jj < block_cols; jj += avx2::cntd) {
                __m256i x0, x1, x2, x3;
                __m256i y0, y1, y2, y3;

                x0 = avx2::load(&dst[dim * (i + ii + 0) + j + jj]);
                x1 = avx2::load(&dst[dim * (i + ii + 1) + j + jj]);
                x2 = avx2::load(&dst[dim * (i + ii + 2) + j + jj]);
                x3 = avx2::load(&dst[dim * (i + ii + 3) + j + jj]);

                avx2::transpose_4x4(x0, x1, x2, x3);

                y0 = avx2::load(&dst[dim * (j + jj + 0) + i + ii]);
                y1 = avx2::load(&dst[dim * (j + jj + 1) + i + ii]);
                y2 = avx2::load(&dst[dim * (j + jj + 2) + i + ii]);
                y3 = avx2::load(&dst[dim * (j + jj + 3) + i + ii]);

                avx2::transpose_4x4(y0, y1, y2, y3);

                avx2::store(&dst[dim * (j + jj + 0) + i + ii], x0);
                avx2::store(&dst[dim * (j + jj + 1) + i + ii], x1);
                avx2::store(&dst[dim * (j + jj + 2) + i + ii], x2);
                avx2::store(&dst[dim * (j + jj + 3) + i + ii], x3);

                avx2::store(&dst[dim * (i + ii + 0) + j + jj], y0);
                avx2::store(&dst[dim * (i + ii + 1) + j + jj], y1);
                avx2::store(&dst[dim * (i + ii + 2) + j + jj], y2);
                avx2::store(&dst[dim * (i + ii + 3) + j + jj], y3);
              }
            }
          } else {
            /* The remaining i = j case. */
            for (std::uint64_t ii = 0; ii < block_rows; ii += avx2::cntd) {
              for (std::uint64_t jj = 0; jj < ii; jj += avx2::cntd) {
                __m256i x0, x1, x2, x3;
                __m256i y0, y1, y2, y3;

                x0 = avx2::load(&dst[dim * (i + ii + 0) + i + jj]);
                x1 = avx2::load(&dst[dim * (i + ii + 1) + i + jj]);
                x2 = avx2::load(&dst[dim * (i + ii + 2) + i + jj]);
                x3 = avx2::load(&dst[dim * (i + ii + 3) + i + jj]);

                avx2::transpose_4x4(x0, x1, x2, x3);

                y0 = avx2::load(&dst[dim * (i + jj + 0) + i + ii]);
                y1 = avx2::load(&dst[dim * (i + jj + 1) + i + ii]);
                y2 = avx2::load(&dst[dim * (i + jj + 2) + i + ii]);
                y3 = avx2::load(&dst[dim * (i + jj + 3) + i + ii]);

                avx2::transpose_4x4(y0, y1, y2, y3);

                avx2::store(&dst[dim * (i + jj + 0) + i + ii], x0);
                avx2::store(&dst[dim * (i + jj + 1) + i + ii], x1);
                avx2::store(&dst[dim * (i + jj + 2) + i + ii], x2);
                avx2::store(&dst[dim * (i + jj + 3) + i + ii], x3);

                avx2::store(&dst[dim * (i + ii + 0) + i + jj], y0);
                avx2::store(&dst[dim * (i + ii + 1) + i + jj], y1);
                avx2::store(&dst[dim * (i + ii + 2) + i + jj], y2);
                avx2::store(&dst[dim * (i + ii + 3) + i + jj], y3);
              }

              /* The remaining ii = jj case. */
              __m256i x0, x1, x2, x3;

              x0 = avx2::load(&dst[dim * (i + ii + 0) + i + ii]);
              x1 = avx2::load(&dst[dim * (i + ii + 1) + i + ii]);
              x2 = avx2::load(&dst[dim * (i + ii + 2) + i + ii]);
              x3 = avx2::load(&dst[dim * (i + ii + 3) + i + ii]);

              avx2::transpose_4x4(x0, x1, x2, x3);

              avx2::store(&dst[dim * (i + ii + 0) + i + ii], x0);
              avx2::store(&dst[dim * (i + ii + 1) + i + ii], x1);
              avx2::store(&dst[dim * (i + ii + 2) + i + ii], x2);
              avx2::store(&dst[dim * (i + ii + 3) + i + ii], x3);
            }
          }
        }
      }
    }
  };
};
;

} // namespace sventt

#endif /* SVENTT_TRANSPOSITION_AVX2_IN_REGISTER_HPP_INCLUDED */

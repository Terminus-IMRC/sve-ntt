// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2025 Yukimasa Sugizaki

#ifndef SVENTT_TRANSPOSITION_SVE_IN_REGISTER_HPP_INCLUDED
#define SVENTT_TRANSPOSITION_SVE_IN_REGISTER_HPP_INCLUDED

#include <cstdint>
#include <stdexcept>

#include <arm_sve.h>

#include "sventt/common/sve.hpp"
#include "sventt/options.hpp"
#include "sventt/transposition/sve/common.hpp"

namespace sventt {

struct TransposeSVEInRegister : option::TransposeTwoDimensionalMixin {
  template <auto Options = OptionSet{}> class Layer {
    static_assert(
        validate_options_v<Options, TransposeSVEInRegister::option_keys>,
        "invalid option passed to TransposeSVEInRegister");

    static constexpr std::uint64_t block_rows{
        option_value<Options, option_key::TransposeBlockRows>};
    static constexpr std::uint64_t block_cols{
        option_value<Options, option_key::BlockCols>};

  public:
    static void
    transpose(std::uint64_t *const dst, const std::uint64_t *const src,
              const std::uint64_t src_rows, const std::uint64_t src_cols,
              const std::uint64_t ld_dst, const std::uint64_t ld_src) {
      const svbool_t ptrue{svptrue_b8()};

      if (src_rows % block_rows != 0 || src_cols % block_cols != 0) {
        throw std::invalid_argument{
            "Matrix dimensions are not divisible by block dimensions"};
      }
      if (block_rows % cntd != 0 || block_cols % cntd != 0) {
        throw std::invalid_argument{
            "Block dimensions are not divisible by SVE vector length"};
      }

      if constexpr (cntd == 2) {
        for (std::uint64_t i{}; i < src_rows; i += block_rows) {
          for (std::uint64_t j{}; j < src_cols; j += block_cols) {
            for (std::uint64_t ii{}; ii < block_rows; ii += 2) {
              for (std::uint64_t jj{}; jj < block_cols; jj += 2) {
                svuint64_t x0, x1;

                x0 = svld1(ptrue, &src[ld_src * (i + ii + 0) + j + jj]);
                x1 = svld1(ptrue, &src[ld_src * (i + ii + 1) + j + jj]);

                transpose_2x2(x0, x1);

                svst1(ptrue, &dst[ld_dst * (j + jj + 0) + i + ii], x0);
                svst1(ptrue, &dst[ld_dst * (j + jj + 1) + i + ii], x1);
              }
            }
          }
        }
      } else if constexpr (cntd == 4) {
        for (std::uint64_t i{}; i < src_rows; i += block_rows) {
          for (std::uint64_t j{}; j < src_cols; j += block_cols) {
            for (std::uint64_t ii{}; ii < block_rows; ii += 4) {
              for (std::uint64_t jj{}; jj < block_cols; jj += 4) {
                svuint64_t x0, x1, x2, x3;

                x0 = svld1(ptrue, &src[ld_src * (i + ii + 0) + j + jj]);
                x1 = svld1(ptrue, &src[ld_src * (i + ii + 1) + j + jj]);
                x2 = svld1(ptrue, &src[ld_src * (i + ii + 2) + j + jj]);
                x3 = svld1(ptrue, &src[ld_src * (i + ii + 3) + j + jj]);

                transpose_4x4_lazy(x0, x1, x2, x3);

                svst1(ptrue, &dst[ld_dst * (j + jj + 0) + i + ii], x0);
                svst1(ptrue, &dst[ld_dst * (j + jj + 1) + i + ii], x1);
                svst1(ptrue, &dst[ld_dst * (j + jj + 2) + i + ii], x2);
                svst1(ptrue, &dst[ld_dst * (j + jj + 3) + i + ii], x3);
              }
            }
          }
        }
      } else if constexpr (cntd == 8) {
        for (std::uint64_t i{}; i < src_rows; i += block_rows) {
          for (std::uint64_t j{}; j < src_cols; j += block_cols) {
            for (std::uint64_t ii{}; ii < block_rows; ii += 8) {
              for (std::uint64_t jj{}; jj < block_cols; jj += 8) {
                svuint64_t x0, x1, x2, x3, x4, x5, x6, x7;

                x0 = svld1(ptrue, &src[ld_src * (i + ii + 0) + j + jj]);
                x1 = svld1(ptrue, &src[ld_src * (i + ii + 1) + j + jj]);
                x2 = svld1(ptrue, &src[ld_src * (i + ii + 2) + j + jj]);
                x3 = svld1(ptrue, &src[ld_src * (i + ii + 3) + j + jj]);
                x4 = svld1(ptrue, &src[ld_src * (i + ii + 4) + j + jj]);
                x5 = svld1(ptrue, &src[ld_src * (i + ii + 5) + j + jj]);
                x6 = svld1(ptrue, &src[ld_src * (i + ii + 6) + j + jj]);
                x7 = svld1(ptrue, &src[ld_src * (i + ii + 7) + j + jj]);

                transpose_8x8(x0, x1, x2, x3, x4, x5, x6, x7);

                svst1(ptrue, &dst[ld_dst * (j + jj + 0) + i + ii], x0);
                svst1(ptrue, &dst[ld_dst * (j + jj + 1) + i + ii], x1);
                svst1(ptrue, &dst[ld_dst * (j + jj + 2) + i + ii], x2);
                svst1(ptrue, &dst[ld_dst * (j + jj + 3) + i + ii], x3);
                svst1(ptrue, &dst[ld_dst * (j + jj + 4) + i + ii], x4);
                svst1(ptrue, &dst[ld_dst * (j + jj + 5) + i + ii], x5);
                svst1(ptrue, &dst[ld_dst * (j + jj + 6) + i + ii], x6);
                svst1(ptrue, &dst[ld_dst * (j + jj + 7) + i + ii], x7);
              }
            }
          }
        }
      } else {
        throw std::invalid_argument{"Unsupported SVE vector length"};
      }
    }

    template <class modmul_type>
    static void transpose_twiddle_before(
        std::uint64_t *const dst, const std::uint64_t *const src,
        const std::uint64_t src_rows, const std::uint64_t src_cols,
        const std::uint64_t ld_dst, const std::uint64_t ld_src,
        const std::uint64_t *const twiddles, const std::uint64_t twiddle_ld,
        const std::uint64_t column_offset) {
      const svbool_t ptrue{svptrue_b8()};

      if (src_rows % block_rows != 0 || src_cols % block_cols != 0) {
        throw std::invalid_argument{
            "Matrix dimensions are not divisible by block dimensions"};
      }
      if (block_rows % cntd != 0 || block_cols % cntd != 0) {
        throw std::invalid_argument{
            "Block dimensions are not divisible by SVE vector length"};
      }

      if constexpr (cntd == 2) {
        for (std::uint64_t i{}; i < src_rows; i += block_rows) {
          for (std::uint64_t j{}; j < src_cols; j += block_cols) {
            for (std::uint64_t ii{}; ii < block_rows; ii += 2) {
              for (std::uint64_t jj{}; jj < block_cols; jj += 2) {
                const std::uint64_t col{column_offset + j + jj};
                const std::uint64_t *const tw0{
                    &twiddles[(i + ii + 0) * twiddle_ld + 2 * col]};
                const std::uint64_t *const tw1{
                    &twiddles[(i + ii + 1) * twiddle_ld + 2 * col]};
                svuint64_t x0, x1;

                x0 = svld1(ptrue, &src[ld_src * (i + ii + 0) + j + jj]);
                x1 = svld1(ptrue, &src[ld_src * (i + ii + 1) + j + jj]);

                x0 = modmul_type::multiply_normalize(x0, svld1(ptrue, tw0),
                                                     svld1(ptrue, &tw0[cntd]));
                x1 = modmul_type::multiply_normalize(x1, svld1(ptrue, tw1),
                                                     svld1(ptrue, &tw1[cntd]));

                transpose_2x2(x0, x1);

                svst1(ptrue, &dst[ld_dst * (j + jj + 0) + i + ii], x0);
                svst1(ptrue, &dst[ld_dst * (j + jj + 1) + i + ii], x1);
              }
            }
          }
        }
      } else if constexpr (cntd == 4) {
        for (std::uint64_t i{}; i < src_rows; i += block_rows) {
          for (std::uint64_t j{}; j < src_cols; j += block_cols) {
            for (std::uint64_t ii{}; ii < block_rows; ii += 4) {
              for (std::uint64_t jj{}; jj < block_cols; jj += 4) {
                const std::uint64_t col{column_offset + j + jj};
                svuint64_t x0, x1, x2, x3;

                x0 = svld1(ptrue, &src[ld_src * (i + ii + 0) + j + jj]);
                x1 = svld1(ptrue, &src[ld_src * (i + ii + 1) + j + jj]);
                x2 = svld1(ptrue, &src[ld_src * (i + ii + 2) + j + jj]);
                x3 = svld1(ptrue, &src[ld_src * (i + ii + 3) + j + jj]);

                const std::uint64_t *const tw0{
                    &twiddles[(i + ii + 0) * twiddle_ld + 2 * col]};
                const std::uint64_t *const tw1{
                    &twiddles[(i + ii + 1) * twiddle_ld + 2 * col]};
                const std::uint64_t *const tw2{
                    &twiddles[(i + ii + 2) * twiddle_ld + 2 * col]};
                const std::uint64_t *const tw3{
                    &twiddles[(i + ii + 3) * twiddle_ld + 2 * col]};
                x0 = modmul_type::multiply_normalize(x0, svld1(ptrue, tw0),
                                                     svld1(ptrue, &tw0[cntd]));
                x1 = modmul_type::multiply_normalize(x1, svld1(ptrue, tw1),
                                                     svld1(ptrue, &tw1[cntd]));
                x2 = modmul_type::multiply_normalize(x2, svld1(ptrue, tw2),
                                                     svld1(ptrue, &tw2[cntd]));
                x3 = modmul_type::multiply_normalize(x3, svld1(ptrue, tw3),
                                                     svld1(ptrue, &tw3[cntd]));

                transpose_4x4_lazy(x0, x1, x2, x3);

                svst1(ptrue, &dst[ld_dst * (j + jj + 0) + i + ii], x0);
                svst1(ptrue, &dst[ld_dst * (j + jj + 1) + i + ii], x1);
                svst1(ptrue, &dst[ld_dst * (j + jj + 2) + i + ii], x2);
                svst1(ptrue, &dst[ld_dst * (j + jj + 3) + i + ii], x3);
              }
            }
          }
        }
      } else if constexpr (cntd == 8) {
        for (std::uint64_t i{}; i < src_rows; i += block_rows) {
          for (std::uint64_t j{}; j < src_cols; j += block_cols) {
            for (std::uint64_t ii{}; ii < block_rows; ii += 8) {
              for (std::uint64_t jj{}; jj < block_cols; jj += 8) {
                const std::uint64_t col{column_offset + j + jj};
                svuint64_t x0, x1, x2, x3, x4, x5, x6, x7;

                x0 = svld1(ptrue, &src[ld_src * (i + ii + 0) + j + jj]);
                x1 = svld1(ptrue, &src[ld_src * (i + ii + 1) + j + jj]);
                x2 = svld1(ptrue, &src[ld_src * (i + ii + 2) + j + jj]);
                x3 = svld1(ptrue, &src[ld_src * (i + ii + 3) + j + jj]);
                x4 = svld1(ptrue, &src[ld_src * (i + ii + 4) + j + jj]);
                x5 = svld1(ptrue, &src[ld_src * (i + ii + 5) + j + jj]);
                x6 = svld1(ptrue, &src[ld_src * (i + ii + 6) + j + jj]);
                x7 = svld1(ptrue, &src[ld_src * (i + ii + 7) + j + jj]);

                const std::uint64_t *const tw0{
                    &twiddles[(i + ii + 0) * twiddle_ld + 2 * col]};
                const std::uint64_t *const tw1{
                    &twiddles[(i + ii + 1) * twiddle_ld + 2 * col]};
                const std::uint64_t *const tw2{
                    &twiddles[(i + ii + 2) * twiddle_ld + 2 * col]};
                const std::uint64_t *const tw3{
                    &twiddles[(i + ii + 3) * twiddle_ld + 2 * col]};
                const std::uint64_t *const tw4{
                    &twiddles[(i + ii + 4) * twiddle_ld + 2 * col]};
                const std::uint64_t *const tw5{
                    &twiddles[(i + ii + 5) * twiddle_ld + 2 * col]};
                const std::uint64_t *const tw6{
                    &twiddles[(i + ii + 6) * twiddle_ld + 2 * col]};
                const std::uint64_t *const tw7{
                    &twiddles[(i + ii + 7) * twiddle_ld + 2 * col]};
                x0 = modmul_type::multiply_normalize(x0, svld1(ptrue, tw0),
                                                     svld1(ptrue, &tw0[cntd]));
                x1 = modmul_type::multiply_normalize(x1, svld1(ptrue, tw1),
                                                     svld1(ptrue, &tw1[cntd]));
                x2 = modmul_type::multiply_normalize(x2, svld1(ptrue, tw2),
                                                     svld1(ptrue, &tw2[cntd]));
                x3 = modmul_type::multiply_normalize(x3, svld1(ptrue, tw3),
                                                     svld1(ptrue, &tw3[cntd]));
                x4 = modmul_type::multiply_normalize(x4, svld1(ptrue, tw4),
                                                     svld1(ptrue, &tw4[cntd]));
                x5 = modmul_type::multiply_normalize(x5, svld1(ptrue, tw5),
                                                     svld1(ptrue, &tw5[cntd]));
                x6 = modmul_type::multiply_normalize(x6, svld1(ptrue, tw6),
                                                     svld1(ptrue, &tw6[cntd]));
                x7 = modmul_type::multiply_normalize(x7, svld1(ptrue, tw7),
                                                     svld1(ptrue, &tw7[cntd]));

                transpose_8x8(x0, x1, x2, x3, x4, x5, x6, x7);

                svst1(ptrue, &dst[ld_dst * (j + jj + 0) + i + ii], x0);
                svst1(ptrue, &dst[ld_dst * (j + jj + 1) + i + ii], x1);
                svst1(ptrue, &dst[ld_dst * (j + jj + 2) + i + ii], x2);
                svst1(ptrue, &dst[ld_dst * (j + jj + 3) + i + ii], x3);
                svst1(ptrue, &dst[ld_dst * (j + jj + 4) + i + ii], x4);
                svst1(ptrue, &dst[ld_dst * (j + jj + 5) + i + ii], x5);
                svst1(ptrue, &dst[ld_dst * (j + jj + 6) + i + ii], x6);
                svst1(ptrue, &dst[ld_dst * (j + jj + 7) + i + ii], x7);
              }
            }
          }
        }
      } else {
        throw std::invalid_argument{"Unsupported SVE vector length"};
      }
    }

    template <class modmul_type>
    static void transpose_twiddle_after(
        std::uint64_t *const dst, const std::uint64_t *const src,
        const std::uint64_t src_rows, const std::uint64_t src_cols,
        const std::uint64_t ld_dst, const std::uint64_t ld_src,
        const std::uint64_t *const twiddles, const std::uint64_t twiddle_ld,
        const std::uint64_t column_offset) {
      const svbool_t ptrue{svptrue_b8()};

      if (src_rows % block_rows != 0 || src_cols % block_cols != 0) {
        throw std::invalid_argument{
            "Matrix dimensions are not divisible by block dimensions"};
      }
      if (block_rows % cntd != 0 || block_cols % cntd != 0) {
        throw std::invalid_argument{
            "Block dimensions are not divisible by SVE vector length"};
      }

      if constexpr (cntd == 2) {
        for (std::uint64_t i{}; i < src_rows; i += block_rows) {
          for (std::uint64_t j{}; j < src_cols; j += block_cols) {
            for (std::uint64_t ii{}; ii < block_rows; ii += 2) {
              for (std::uint64_t jj{}; jj < block_cols; jj += 2) {
                const std::uint64_t col{column_offset + i + ii};
                svuint64_t x0, x1;

                x0 = svld1(ptrue, &src[ld_src * (i + ii + 0) + j + jj]);
                x1 = svld1(ptrue, &src[ld_src * (i + ii + 1) + j + jj]);

                transpose_2x2(x0, x1);

                const std::uint64_t *const tw0{
                    &twiddles[(j + jj + 0) * twiddle_ld + 2 * col]};
                const std::uint64_t *const tw1{
                    &twiddles[(j + jj + 1) * twiddle_ld + 2 * col]};
                x0 = modmul_type::multiply_normalize(x0, svld1(ptrue, tw0),
                                                     svld1(ptrue, &tw0[cntd]));
                x1 = modmul_type::multiply_normalize(x1, svld1(ptrue, tw1),
                                                     svld1(ptrue, &tw1[cntd]));

                svst1(ptrue, &dst[ld_dst * (j + jj + 0) + i + ii], x0);
                svst1(ptrue, &dst[ld_dst * (j + jj + 1) + i + ii], x1);
              }
            }
          }
        }
      } else if constexpr (cntd == 4) {
        for (std::uint64_t i{}; i < src_rows; i += block_rows) {
          for (std::uint64_t j{}; j < src_cols; j += block_cols) {
            for (std::uint64_t ii{}; ii < block_rows; ii += 4) {
              for (std::uint64_t jj{}; jj < block_cols; jj += 4) {
                const std::uint64_t col{column_offset + i + ii};
                svuint64_t x0, x1, x2, x3;

                x0 = svld1(ptrue, &src[ld_src * (i + ii + 0) + j + jj]);
                x1 = svld1(ptrue, &src[ld_src * (i + ii + 1) + j + jj]);
                x2 = svld1(ptrue, &src[ld_src * (i + ii + 2) + j + jj]);
                x3 = svld1(ptrue, &src[ld_src * (i + ii + 3) + j + jj]);

                transpose_4x4_lazy(x0, x1, x2, x3);

                const std::uint64_t *const tw0{
                    &twiddles[(j + jj + 0) * twiddle_ld + 2 * col]};
                const std::uint64_t *const tw1{
                    &twiddles[(j + jj + 1) * twiddle_ld + 2 * col]};
                const std::uint64_t *const tw2{
                    &twiddles[(j + jj + 2) * twiddle_ld + 2 * col]};
                const std::uint64_t *const tw3{
                    &twiddles[(j + jj + 3) * twiddle_ld + 2 * col]};
                x0 = modmul_type::multiply_normalize(x0, svld1(ptrue, tw0),
                                                     svld1(ptrue, &tw0[cntd]));
                x1 = modmul_type::multiply_normalize(x1, svld1(ptrue, tw1),
                                                     svld1(ptrue, &tw1[cntd]));
                x2 = modmul_type::multiply_normalize(x2, svld1(ptrue, tw2),
                                                     svld1(ptrue, &tw2[cntd]));
                x3 = modmul_type::multiply_normalize(x3, svld1(ptrue, tw3),
                                                     svld1(ptrue, &tw3[cntd]));

                svst1(ptrue, &dst[ld_dst * (j + jj + 0) + i + ii], x0);
                svst1(ptrue, &dst[ld_dst * (j + jj + 1) + i + ii], x1);
                svst1(ptrue, &dst[ld_dst * (j + jj + 2) + i + ii], x2);
                svst1(ptrue, &dst[ld_dst * (j + jj + 3) + i + ii], x3);
              }
            }
          }
        }
      } else if constexpr (cntd == 8) {
        for (std::uint64_t i{}; i < src_rows; i += block_rows) {
          for (std::uint64_t j{}; j < src_cols; j += block_cols) {
            for (std::uint64_t ii{}; ii < block_rows; ii += 8) {
              for (std::uint64_t jj{}; jj < block_cols; jj += 8) {
                const std::uint64_t col{column_offset + i + ii};
                svuint64_t x0, x1, x2, x3, x4, x5, x6, x7;

                x0 = svld1(ptrue, &src[ld_src * (i + ii + 0) + j + jj]);
                x1 = svld1(ptrue, &src[ld_src * (i + ii + 1) + j + jj]);
                x2 = svld1(ptrue, &src[ld_src * (i + ii + 2) + j + jj]);
                x3 = svld1(ptrue, &src[ld_src * (i + ii + 3) + j + jj]);
                x4 = svld1(ptrue, &src[ld_src * (i + ii + 4) + j + jj]);
                x5 = svld1(ptrue, &src[ld_src * (i + ii + 5) + j + jj]);
                x6 = svld1(ptrue, &src[ld_src * (i + ii + 6) + j + jj]);
                x7 = svld1(ptrue, &src[ld_src * (i + ii + 7) + j + jj]);

                transpose_8x8(x0, x1, x2, x3, x4, x5, x6, x7);

                const std::uint64_t *const tw0{
                    &twiddles[(j + jj + 0) * twiddle_ld + 2 * col]};
                const std::uint64_t *const tw1{
                    &twiddles[(j + jj + 1) * twiddle_ld + 2 * col]};
                const std::uint64_t *const tw2{
                    &twiddles[(j + jj + 2) * twiddle_ld + 2 * col]};
                const std::uint64_t *const tw3{
                    &twiddles[(j + jj + 3) * twiddle_ld + 2 * col]};
                const std::uint64_t *const tw4{
                    &twiddles[(j + jj + 4) * twiddle_ld + 2 * col]};
                const std::uint64_t *const tw5{
                    &twiddles[(j + jj + 5) * twiddle_ld + 2 * col]};
                const std::uint64_t *const tw6{
                    &twiddles[(j + jj + 6) * twiddle_ld + 2 * col]};
                const std::uint64_t *const tw7{
                    &twiddles[(j + jj + 7) * twiddle_ld + 2 * col]};
                x0 = modmul_type::multiply_normalize(x0, svld1(ptrue, tw0),
                                                     svld1(ptrue, &tw0[cntd]));
                x1 = modmul_type::multiply_normalize(x1, svld1(ptrue, tw1),
                                                     svld1(ptrue, &tw1[cntd]));
                x2 = modmul_type::multiply_normalize(x2, svld1(ptrue, tw2),
                                                     svld1(ptrue, &tw2[cntd]));
                x3 = modmul_type::multiply_normalize(x3, svld1(ptrue, tw3),
                                                     svld1(ptrue, &tw3[cntd]));
                x4 = modmul_type::multiply_normalize(x4, svld1(ptrue, tw4),
                                                     svld1(ptrue, &tw4[cntd]));
                x5 = modmul_type::multiply_normalize(x5, svld1(ptrue, tw5),
                                                     svld1(ptrue, &tw5[cntd]));
                x6 = modmul_type::multiply_normalize(x6, svld1(ptrue, tw6),
                                                     svld1(ptrue, &tw6[cntd]));
                x7 = modmul_type::multiply_normalize(x7, svld1(ptrue, tw7),
                                                     svld1(ptrue, &tw7[cntd]));

                svst1(ptrue, &dst[ld_dst * (j + jj + 0) + i + ii], x0);
                svst1(ptrue, &dst[ld_dst * (j + jj + 1) + i + ii], x1);
                svst1(ptrue, &dst[ld_dst * (j + jj + 2) + i + ii], x2);
                svst1(ptrue, &dst[ld_dst * (j + jj + 3) + i + ii], x3);
                svst1(ptrue, &dst[ld_dst * (j + jj + 4) + i + ii], x4);
                svst1(ptrue, &dst[ld_dst * (j + jj + 5) + i + ii], x5);
                svst1(ptrue, &dst[ld_dst * (j + jj + 6) + i + ii], x6);
                svst1(ptrue, &dst[ld_dst * (j + jj + 7) + i + ii], x7);
              }
            }
          }
        }
      } else {
        throw std::invalid_argument{"Unsupported SVE vector length"};
      }
    }
  };
};
;

struct TransposeParallelSVEInRegister : option::TransposeTwoDimensionalMixin {
  template <auto Options = OptionSet{}> class Layer {
    static_assert(validate_options_v<
                      Options, TransposeParallelSVEInRegister::option_keys>,
                  "invalid option passed to TransposeParallelSVEInRegister");

    static constexpr std::uint64_t block_rows{
        option_value<Options, option_key::TransposeBlockRows>};
    static constexpr std::uint64_t block_cols{
        option_value<Options, option_key::BlockCols>};

  public:
    static void
    transpose(std::uint64_t *const dst, const std::uint64_t *const src,
              const std::uint64_t src_rows, const std::uint64_t src_cols,
              const std::uint64_t ld_dst, const std::uint64_t ld_src) {
      const svbool_t ptrue{svptrue_b8()};

      if (src_rows % block_rows != 0 || src_cols % block_cols != 0) {
        throw std::invalid_argument{
            "Matrix dimensions are not divisible by block dimensions"};
      }
      if (block_rows % cntd != 0 || block_cols % cntd != 0) {
        throw std::invalid_argument{
            "Block dimensions are not divisible by SVE vector length"};
      }
      if constexpr (cntd == 2) {
        if (block_rows % 4 != 0 || block_cols % 4 != 0) {
          throw std::invalid_argument{
              "Block dimensions need to be divisible by 4 for 128-bit SVE"};
        }
      }

      /* TODO: Support block_rows != block_cols cases? */
      if (block_rows == block_cols && dst == src && src_rows == src_cols &&
          ld_dst == src_rows && ld_src == src_cols) {
        transpose(dst, src_rows);
        return;
      }

      if constexpr (cntd == 2) {
#pragma omp for collapse(2)
        for (std::uint64_t i = 0; i < src_rows; i += block_rows) {
          for (std::uint64_t j = 0; j < src_cols; j += block_cols) {
            for (std::uint64_t ii = 0; ii < block_rows; ii += 4) {
              for (std::uint64_t jj = 0; jj < block_cols; jj += 4) {
                svuint64_t x0, x1, x2, x3, x4, x5, x6, x7;

                x0 = svld1(ptrue,
                           &src[ld_src * (i + ii + 0) + j + jj + cntd * 0]);
                x1 = svld1(ptrue,
                           &src[ld_src * (i + ii + 0) + j + jj + cntd * 1]);
                x2 = svld1(ptrue,
                           &src[ld_src * (i + ii + 1) + j + jj + cntd * 0]);
                x3 = svld1(ptrue,
                           &src[ld_src * (i + ii + 1) + j + jj + cntd * 1]);
                x4 = svld1(ptrue,
                           &src[ld_src * (i + ii + 2) + j + jj + cntd * 0]);
                x5 = svld1(ptrue,
                           &src[ld_src * (i + ii + 2) + j + jj + cntd * 1]);
                x6 = svld1(ptrue,
                           &src[ld_src * (i + ii + 3) + j + jj + cntd * 0]);
                x7 = svld1(ptrue,
                           &src[ld_src * (i + ii + 3) + j + jj + cntd * 1]);

                deinterleave(x0, x1);
                deinterleave(x2, x3);
                deinterleave(x4, x5);
                deinterleave(x6, x7);
                swap(x1, x2);
                swap(x5, x6);

                deinterleave(x0, x1);
                deinterleave(x2, x3);
                deinterleave(x4, x5);
                deinterleave(x6, x7);
                swap(x1, x4);
                swap(x3, x6);

                svst1(ptrue, &dst[ld_dst * (j + jj + 0) + i + ii + cntd * 0],
                      x0);
                svst1(ptrue, &dst[ld_dst * (j + jj + 0) + i + ii + cntd * 1],
                      x1);
                svst1(ptrue, &dst[ld_dst * (j + jj + 1) + i + ii + cntd * 0],
                      x2);
                svst1(ptrue, &dst[ld_dst * (j + jj + 1) + i + ii + cntd * 1],
                      x3);
                svst1(ptrue, &dst[ld_dst * (j + jj + 2) + i + ii + cntd * 0],
                      x4);
                svst1(ptrue, &dst[ld_dst * (j + jj + 2) + i + ii + cntd * 1],
                      x5);
                svst1(ptrue, &dst[ld_dst * (j + jj + 3) + i + ii + cntd * 0],
                      x6);
                svst1(ptrue, &dst[ld_dst * (j + jj + 3) + i + ii + cntd * 1],
                      x7);
              }
            }
          }
        }
      } else if constexpr (cntd == 4) {
#pragma omp for collapse(2)
        for (std::uint64_t i = 0; i < src_rows; i += block_rows) {
          for (std::uint64_t j = 0; j < src_cols; j += block_cols) {
            for (std::uint64_t ii = 0; ii < block_rows; ii += 4) {
              for (std::uint64_t jj = 0; jj < block_cols; jj += 4) {
                svuint64_t x0, x1, x2, x3;

                x0 = svld1(ptrue, &src[ld_src * (i + ii + 0) + j + jj]);
                x1 = svld1(ptrue, &src[ld_src * (i + ii + 1) + j + jj]);
                x2 = svld1(ptrue, &src[ld_src * (i + ii + 2) + j + jj]);
                x3 = svld1(ptrue, &src[ld_src * (i + ii + 3) + j + jj]);

                transpose_4x4_lazy(x0, x1, x2, x3);

                svst1(ptrue, &dst[ld_dst * (j + jj + 0) + i + ii], x0);
                svst1(ptrue, &dst[ld_dst * (j + jj + 1) + i + ii], x1);
                svst1(ptrue, &dst[ld_dst * (j + jj + 2) + i + ii], x2);
                svst1(ptrue, &dst[ld_dst * (j + jj + 3) + i + ii], x3);
              }
            }
          }
        }
      } else if constexpr (cntd == 8) {
#pragma omp for collapse(2)
        for (std::uint64_t i = 0; i < src_rows; i += block_rows) {
          for (std::uint64_t j = 0; j < src_cols; j += block_cols) {
            for (std::uint64_t ii = 0; ii < block_rows; ii += 8) {
              for (std::uint64_t jj = 0; jj < block_cols; jj += 8) {
                svuint64_t x0, x1, x2, x3, x4, x5, x6, x7;

                x0 = svld1(ptrue, &src[ld_src * (i + ii + 0) + j + jj]);
                x1 = svld1(ptrue, &src[ld_src * (i + ii + 1) + j + jj]);
                x2 = svld1(ptrue, &src[ld_src * (i + ii + 2) + j + jj]);
                x3 = svld1(ptrue, &src[ld_src * (i + ii + 3) + j + jj]);
                x4 = svld1(ptrue, &src[ld_src * (i + ii + 4) + j + jj]);
                x5 = svld1(ptrue, &src[ld_src * (i + ii + 5) + j + jj]);
                x6 = svld1(ptrue, &src[ld_src * (i + ii + 6) + j + jj]);
                x7 = svld1(ptrue, &src[ld_src * (i + ii + 7) + j + jj]);

                transpose_8x8(x0, x1, x2, x3, x4, x5, x6, x7);

                svst1(ptrue, &dst[ld_dst * (j + jj + 0) + i + ii], x0);
                svst1(ptrue, &dst[ld_dst * (j + jj + 1) + i + ii], x1);
                svst1(ptrue, &dst[ld_dst * (j + jj + 2) + i + ii], x2);
                svst1(ptrue, &dst[ld_dst * (j + jj + 3) + i + ii], x3);
                svst1(ptrue, &dst[ld_dst * (j + jj + 4) + i + ii], x4);
                svst1(ptrue, &dst[ld_dst * (j + jj + 5) + i + ii], x5);
                svst1(ptrue, &dst[ld_dst * (j + jj + 6) + i + ii], x6);
                svst1(ptrue, &dst[ld_dst * (j + jj + 7) + i + ii], x7);
              }
            }
          }
        }
      } else {
        throw std::invalid_argument{"Unsupported SVE vector length"};
      }
    }

    template <class modmul_type>
    static void transpose_twiddle_before(
        std::uint64_t *const dst, const std::uint64_t *const src,
        const std::uint64_t src_rows, const std::uint64_t src_cols,
        const std::uint64_t ld_dst, const std::uint64_t ld_src,
        const std::uint64_t *const twiddles, const std::uint64_t twiddle_ld,
        const std::uint64_t column_offset) {
      const svbool_t ptrue{svptrue_b8()};

      if (src_rows % block_rows != 0 || src_cols % block_cols != 0) {
        throw std::invalid_argument{
            "Matrix dimensions are not divisible by block dimensions"};
      }
      if (block_rows % cntd != 0 || block_cols % cntd != 0) {
        throw std::invalid_argument{
            "Block dimensions are not divisible by SVE vector length"};
      }
      if constexpr (cntd == 2) {
        if (block_rows % 4 != 0 || block_cols % 4 != 0) {
          throw std::invalid_argument{
              "Block dimensions need to be divisible by 4 for 128-bit SVE"};
        }
      }

      const auto apply = [&](svuint64_t &x, const std::uint64_t row,
                             const std::uint64_t col) {
        const std::uint64_t *const tw{&twiddles[row * twiddle_ld + 2 * col]};
        x = modmul_type::multiply_normalize(x, svld1(ptrue, tw),
                                            svld1(ptrue, &tw[cntd]));
      };

      if constexpr (cntd == 2) {
#pragma omp for collapse(2)
        for (std::uint64_t i = 0; i < src_rows; i += block_rows) {
          for (std::uint64_t j = 0; j < src_cols; j += block_cols) {
            for (std::uint64_t ii = 0; ii < block_rows; ii += 4) {
              for (std::uint64_t jj = 0; jj < block_cols; jj += 4) {
                const std::uint64_t col{column_offset + j + jj};
                svuint64_t x0, x1, x2, x3, x4, x5, x6, x7;

                x0 = svld1(ptrue,
                           &src[ld_src * (i + ii + 0) + j + jj + cntd * 0]);
                x1 = svld1(ptrue,
                           &src[ld_src * (i + ii + 0) + j + jj + cntd * 1]);
                x2 = svld1(ptrue,
                           &src[ld_src * (i + ii + 1) + j + jj + cntd * 0]);
                x3 = svld1(ptrue,
                           &src[ld_src * (i + ii + 1) + j + jj + cntd * 1]);
                x4 = svld1(ptrue,
                           &src[ld_src * (i + ii + 2) + j + jj + cntd * 0]);
                x5 = svld1(ptrue,
                           &src[ld_src * (i + ii + 2) + j + jj + cntd * 1]);
                x6 = svld1(ptrue,
                           &src[ld_src * (i + ii + 3) + j + jj + cntd * 0]);
                x7 = svld1(ptrue,
                           &src[ld_src * (i + ii + 3) + j + jj + cntd * 1]);

                apply(x0, i + ii + 0, col + cntd * 0);
                apply(x1, i + ii + 0, col + cntd * 1);
                apply(x2, i + ii + 1, col + cntd * 0);
                apply(x3, i + ii + 1, col + cntd * 1);
                apply(x4, i + ii + 2, col + cntd * 0);
                apply(x5, i + ii + 2, col + cntd * 1);
                apply(x6, i + ii + 3, col + cntd * 0);
                apply(x7, i + ii + 3, col + cntd * 1);

                deinterleave(x0, x1);
                deinterleave(x2, x3);
                deinterleave(x4, x5);
                deinterleave(x6, x7);
                swap(x1, x2);
                swap(x5, x6);

                deinterleave(x0, x1);
                deinterleave(x2, x3);
                deinterleave(x4, x5);
                deinterleave(x6, x7);
                swap(x1, x4);
                swap(x3, x6);

                svst1(ptrue, &dst[ld_dst * (j + jj + 0) + i + ii + cntd * 0],
                      x0);
                svst1(ptrue, &dst[ld_dst * (j + jj + 0) + i + ii + cntd * 1],
                      x1);
                svst1(ptrue, &dst[ld_dst * (j + jj + 1) + i + ii + cntd * 0],
                      x2);
                svst1(ptrue, &dst[ld_dst * (j + jj + 1) + i + ii + cntd * 1],
                      x3);
                svst1(ptrue, &dst[ld_dst * (j + jj + 2) + i + ii + cntd * 0],
                      x4);
                svst1(ptrue, &dst[ld_dst * (j + jj + 2) + i + ii + cntd * 1],
                      x5);
                svst1(ptrue, &dst[ld_dst * (j + jj + 3) + i + ii + cntd * 0],
                      x6);
                svst1(ptrue, &dst[ld_dst * (j + jj + 3) + i + ii + cntd * 1],
                      x7);
              }
            }
          }
        }
      } else if constexpr (cntd == 4) {
#pragma omp for collapse(2)
        for (std::uint64_t i = 0; i < src_rows; i += block_rows) {
          for (std::uint64_t j = 0; j < src_cols; j += block_cols) {
            for (std::uint64_t ii = 0; ii < block_rows; ii += 4) {
              for (std::uint64_t jj = 0; jj < block_cols; jj += 4) {
                const std::uint64_t col{column_offset + j + jj};
                svuint64_t x0, x1, x2, x3;

                x0 = svld1(ptrue, &src[ld_src * (i + ii + 0) + j + jj]);
                x1 = svld1(ptrue, &src[ld_src * (i + ii + 1) + j + jj]);
                x2 = svld1(ptrue, &src[ld_src * (i + ii + 2) + j + jj]);
                x3 = svld1(ptrue, &src[ld_src * (i + ii + 3) + j + jj]);

                apply(x0, i + ii + 0, col);
                apply(x1, i + ii + 1, col);
                apply(x2, i + ii + 2, col);
                apply(x3, i + ii + 3, col);

                transpose_4x4_lazy(x0, x1, x2, x3);

                svst1(ptrue, &dst[ld_dst * (j + jj + 0) + i + ii], x0);
                svst1(ptrue, &dst[ld_dst * (j + jj + 1) + i + ii], x1);
                svst1(ptrue, &dst[ld_dst * (j + jj + 2) + i + ii], x2);
                svst1(ptrue, &dst[ld_dst * (j + jj + 3) + i + ii], x3);
              }
            }
          }
        }
      } else if constexpr (cntd == 8) {
#pragma omp for collapse(2)
        for (std::uint64_t i = 0; i < src_rows; i += block_rows) {
          for (std::uint64_t j = 0; j < src_cols; j += block_cols) {
            for (std::uint64_t ii = 0; ii < block_rows; ii += 8) {
              for (std::uint64_t jj = 0; jj < block_cols; jj += 8) {
                const std::uint64_t col{column_offset + j + jj};
                svuint64_t x0, x1, x2, x3, x4, x5, x6, x7;

                x0 = svld1(ptrue, &src[ld_src * (i + ii + 0) + j + jj]);
                x1 = svld1(ptrue, &src[ld_src * (i + ii + 1) + j + jj]);
                x2 = svld1(ptrue, &src[ld_src * (i + ii + 2) + j + jj]);
                x3 = svld1(ptrue, &src[ld_src * (i + ii + 3) + j + jj]);
                x4 = svld1(ptrue, &src[ld_src * (i + ii + 4) + j + jj]);
                x5 = svld1(ptrue, &src[ld_src * (i + ii + 5) + j + jj]);
                x6 = svld1(ptrue, &src[ld_src * (i + ii + 6) + j + jj]);
                x7 = svld1(ptrue, &src[ld_src * (i + ii + 7) + j + jj]);

                apply(x0, i + ii + 0, col);
                apply(x1, i + ii + 1, col);
                apply(x2, i + ii + 2, col);
                apply(x3, i + ii + 3, col);
                apply(x4, i + ii + 4, col);
                apply(x5, i + ii + 5, col);
                apply(x6, i + ii + 6, col);
                apply(x7, i + ii + 7, col);

                transpose_8x8(x0, x1, x2, x3, x4, x5, x6, x7);

                svst1(ptrue, &dst[ld_dst * (j + jj + 0) + i + ii], x0);
                svst1(ptrue, &dst[ld_dst * (j + jj + 1) + i + ii], x1);
                svst1(ptrue, &dst[ld_dst * (j + jj + 2) + i + ii], x2);
                svst1(ptrue, &dst[ld_dst * (j + jj + 3) + i + ii], x3);
                svst1(ptrue, &dst[ld_dst * (j + jj + 4) + i + ii], x4);
                svst1(ptrue, &dst[ld_dst * (j + jj + 5) + i + ii], x5);
                svst1(ptrue, &dst[ld_dst * (j + jj + 6) + i + ii], x6);
                svst1(ptrue, &dst[ld_dst * (j + jj + 7) + i + ii], x7);
              }
            }
          }
        }
      } else {
        throw std::invalid_argument{"Unsupported SVE vector length"};
      }
    }

    template <class modmul_type>
    static void transpose_twiddle_after(
        std::uint64_t *const dst, const std::uint64_t *const src,
        const std::uint64_t src_rows, const std::uint64_t src_cols,
        const std::uint64_t ld_dst, const std::uint64_t ld_src,
        const std::uint64_t *const twiddles, const std::uint64_t twiddle_ld,
        const std::uint64_t column_offset) {
      const svbool_t ptrue{svptrue_b8()};

      if (src_rows % block_rows != 0 || src_cols % block_cols != 0) {
        throw std::invalid_argument{
            "Matrix dimensions are not divisible by block dimensions"};
      }
      if (block_rows % cntd != 0 || block_cols % cntd != 0) {
        throw std::invalid_argument{
            "Block dimensions are not divisible by SVE vector length"};
      }
      if constexpr (cntd == 2) {
        if (block_rows % 4 != 0 || block_cols % 4 != 0) {
          throw std::invalid_argument{
              "Block dimensions need to be divisible by 4 for 128-bit SVE"};
        }
      }

      const auto apply = [&](svuint64_t &x, const std::uint64_t row,
                             const std::uint64_t col) {
        const std::uint64_t *const tw{&twiddles[row * twiddle_ld + 2 * col]};
        x = modmul_type::multiply_normalize(x, svld1(ptrue, tw),
                                            svld1(ptrue, &tw[cntd]));
      };

      if constexpr (cntd == 2) {
#pragma omp for collapse(2)
        for (std::uint64_t i = 0; i < src_rows; i += block_rows) {
          for (std::uint64_t j = 0; j < src_cols; j += block_cols) {
            for (std::uint64_t ii = 0; ii < block_rows; ii += 4) {
              for (std::uint64_t jj = 0; jj < block_cols; jj += 4) {
                const std::uint64_t col{column_offset + i + ii};
                svuint64_t x0, x1, x2, x3, x4, x5, x6, x7;

                x0 = svld1(ptrue,
                           &src[ld_src * (i + ii + 0) + j + jj + cntd * 0]);
                x1 = svld1(ptrue,
                           &src[ld_src * (i + ii + 0) + j + jj + cntd * 1]);
                x2 = svld1(ptrue,
                           &src[ld_src * (i + ii + 1) + j + jj + cntd * 0]);
                x3 = svld1(ptrue,
                           &src[ld_src * (i + ii + 1) + j + jj + cntd * 1]);
                x4 = svld1(ptrue,
                           &src[ld_src * (i + ii + 2) + j + jj + cntd * 0]);
                x5 = svld1(ptrue,
                           &src[ld_src * (i + ii + 2) + j + jj + cntd * 1]);
                x6 = svld1(ptrue,
                           &src[ld_src * (i + ii + 3) + j + jj + cntd * 0]);
                x7 = svld1(ptrue,
                           &src[ld_src * (i + ii + 3) + j + jj + cntd * 1]);

                deinterleave(x0, x1);
                deinterleave(x2, x3);
                deinterleave(x4, x5);
                deinterleave(x6, x7);
                swap(x1, x2);
                swap(x5, x6);

                deinterleave(x0, x1);
                deinterleave(x2, x3);
                deinterleave(x4, x5);
                deinterleave(x6, x7);
                swap(x1, x4);
                swap(x3, x6);

                apply(x0, j + jj + 0, col + cntd * 0);
                apply(x1, j + jj + 0, col + cntd * 1);
                apply(x2, j + jj + 1, col + cntd * 0);
                apply(x3, j + jj + 1, col + cntd * 1);
                apply(x4, j + jj + 2, col + cntd * 0);
                apply(x5, j + jj + 2, col + cntd * 1);
                apply(x6, j + jj + 3, col + cntd * 0);
                apply(x7, j + jj + 3, col + cntd * 1);

                svst1(ptrue, &dst[ld_dst * (j + jj + 0) + i + ii + cntd * 0],
                      x0);
                svst1(ptrue, &dst[ld_dst * (j + jj + 0) + i + ii + cntd * 1],
                      x1);
                svst1(ptrue, &dst[ld_dst * (j + jj + 1) + i + ii + cntd * 0],
                      x2);
                svst1(ptrue, &dst[ld_dst * (j + jj + 1) + i + ii + cntd * 1],
                      x3);
                svst1(ptrue, &dst[ld_dst * (j + jj + 2) + i + ii + cntd * 0],
                      x4);
                svst1(ptrue, &dst[ld_dst * (j + jj + 2) + i + ii + cntd * 1],
                      x5);
                svst1(ptrue, &dst[ld_dst * (j + jj + 3) + i + ii + cntd * 0],
                      x6);
                svst1(ptrue, &dst[ld_dst * (j + jj + 3) + i + ii + cntd * 1],
                      x7);
              }
            }
          }
        }
      } else if constexpr (cntd == 4) {
#pragma omp for collapse(2)
        for (std::uint64_t i = 0; i < src_rows; i += block_rows) {
          for (std::uint64_t j = 0; j < src_cols; j += block_cols) {
            for (std::uint64_t ii = 0; ii < block_rows; ii += 4) {
              for (std::uint64_t jj = 0; jj < block_cols; jj += 4) {
                const std::uint64_t col{column_offset + i + ii};
                svuint64_t x0, x1, x2, x3;

                x0 = svld1(ptrue, &src[ld_src * (i + ii + 0) + j + jj]);
                x1 = svld1(ptrue, &src[ld_src * (i + ii + 1) + j + jj]);
                x2 = svld1(ptrue, &src[ld_src * (i + ii + 2) + j + jj]);
                x3 = svld1(ptrue, &src[ld_src * (i + ii + 3) + j + jj]);

                transpose_4x4_lazy(x0, x1, x2, x3);

                apply(x0, j + jj + 0, col);
                apply(x1, j + jj + 1, col);
                apply(x2, j + jj + 2, col);
                apply(x3, j + jj + 3, col);

                svst1(ptrue, &dst[ld_dst * (j + jj + 0) + i + ii], x0);
                svst1(ptrue, &dst[ld_dst * (j + jj + 1) + i + ii], x1);
                svst1(ptrue, &dst[ld_dst * (j + jj + 2) + i + ii], x2);
                svst1(ptrue, &dst[ld_dst * (j + jj + 3) + i + ii], x3);
              }
            }
          }
        }
      } else if constexpr (cntd == 8) {
#pragma omp for collapse(2)
        for (std::uint64_t i = 0; i < src_rows; i += block_rows) {
          for (std::uint64_t j = 0; j < src_cols; j += block_cols) {
            for (std::uint64_t ii = 0; ii < block_rows; ii += 8) {
              for (std::uint64_t jj = 0; jj < block_cols; jj += 8) {
                const std::uint64_t col{column_offset + i + ii};
                svuint64_t x0, x1, x2, x3, x4, x5, x6, x7;

                x0 = svld1(ptrue, &src[ld_src * (i + ii + 0) + j + jj]);
                x1 = svld1(ptrue, &src[ld_src * (i + ii + 1) + j + jj]);
                x2 = svld1(ptrue, &src[ld_src * (i + ii + 2) + j + jj]);
                x3 = svld1(ptrue, &src[ld_src * (i + ii + 3) + j + jj]);
                x4 = svld1(ptrue, &src[ld_src * (i + ii + 4) + j + jj]);
                x5 = svld1(ptrue, &src[ld_src * (i + ii + 5) + j + jj]);
                x6 = svld1(ptrue, &src[ld_src * (i + ii + 6) + j + jj]);
                x7 = svld1(ptrue, &src[ld_src * (i + ii + 7) + j + jj]);

                transpose_8x8(x0, x1, x2, x3, x4, x5, x6, x7);

                apply(x0, j + jj + 0, col);
                apply(x1, j + jj + 1, col);
                apply(x2, j + jj + 2, col);
                apply(x3, j + jj + 3, col);
                apply(x4, j + jj + 4, col);
                apply(x5, j + jj + 5, col);
                apply(x6, j + jj + 6, col);
                apply(x7, j + jj + 7, col);

                svst1(ptrue, &dst[ld_dst * (j + jj + 0) + i + ii], x0);
                svst1(ptrue, &dst[ld_dst * (j + jj + 1) + i + ii], x1);
                svst1(ptrue, &dst[ld_dst * (j + jj + 2) + i + ii], x2);
                svst1(ptrue, &dst[ld_dst * (j + jj + 3) + i + ii], x3);
                svst1(ptrue, &dst[ld_dst * (j + jj + 4) + i + ii], x4);
                svst1(ptrue, &dst[ld_dst * (j + jj + 5) + i + ii], x5);
                svst1(ptrue, &dst[ld_dst * (j + jj + 6) + i + ii], x6);
                svst1(ptrue, &dst[ld_dst * (j + jj + 7) + i + ii], x7);
              }
            }
          }
        }
      } else {
        throw std::invalid_argument{"Unsupported SVE vector length"};
      }
    }

    static void transpose(std::uint64_t *const dst, const std::uint64_t dim) {
      const svbool_t ptrue{svptrue_b8()};

      if (block_rows != block_cols) {
        throw std::invalid_argument{
            "Block dimensions need to be equal at least for now"};
      }
      if (dim % block_rows != 0 || dim % block_cols != 0) {
        throw std::invalid_argument{
            "Matrix dimensions are not divisible by block dimensions"};
      }
      if (block_rows % cntd != 0 || block_cols % cntd != 0) {
        throw std::invalid_argument{
            "Block dimensions are not divisible by SVE vector length"};
      }

      if constexpr (cntd == 8) {
#pragma omp for collapse(2)
        for (std::uint64_t i = 0; i < dim; i += block_rows) {
          for (std::uint64_t j = 0; j <= i; j += block_cols) {
            if (j < i) {
              for (std::uint64_t ii = 0; ii < block_rows; ii += 8) {
                for (std::uint64_t jj = 0; jj < block_cols; jj += 8) {
                  svuint64_t x0, x1, x2, x3, x4, x5, x6, x7;
                  svuint64_t y0, y1, y2, y3, y4, y5, y6, y7;

                  x0 = svld1(ptrue, &dst[dim * (i + ii + 0) + j + jj]);
                  x1 = svld1(ptrue, &dst[dim * (i + ii + 1) + j + jj]);
                  x2 = svld1(ptrue, &dst[dim * (i + ii + 2) + j + jj]);
                  x3 = svld1(ptrue, &dst[dim * (i + ii + 3) + j + jj]);
                  x4 = svld1(ptrue, &dst[dim * (i + ii + 4) + j + jj]);
                  x5 = svld1(ptrue, &dst[dim * (i + ii + 5) + j + jj]);
                  x6 = svld1(ptrue, &dst[dim * (i + ii + 6) + j + jj]);
                  x7 = svld1(ptrue, &dst[dim * (i + ii + 7) + j + jj]);

                  transpose_8x8(x0, x1, x2, x3, x4, x5, x6, x7);

                  y0 = svld1(ptrue, &dst[dim * (j + jj + 0) + i + ii]);
                  y1 = svld1(ptrue, &dst[dim * (j + jj + 1) + i + ii]);
                  y2 = svld1(ptrue, &dst[dim * (j + jj + 2) + i + ii]);
                  y3 = svld1(ptrue, &dst[dim * (j + jj + 3) + i + ii]);
                  y4 = svld1(ptrue, &dst[dim * (j + jj + 4) + i + ii]);
                  y5 = svld1(ptrue, &dst[dim * (j + jj + 5) + i + ii]);
                  y6 = svld1(ptrue, &dst[dim * (j + jj + 6) + i + ii]);
                  y7 = svld1(ptrue, &dst[dim * (j + jj + 7) + i + ii]);

                  transpose_8x8(y0, y1, y2, y3, y4, y5, y6, y7);

                  svst1(ptrue, &dst[dim * (j + jj + 0) + i + ii], x0);
                  svst1(ptrue, &dst[dim * (j + jj + 1) + i + ii], x1);
                  svst1(ptrue, &dst[dim * (j + jj + 2) + i + ii], x2);
                  svst1(ptrue, &dst[dim * (j + jj + 3) + i + ii], x3);
                  svst1(ptrue, &dst[dim * (j + jj + 4) + i + ii], x4);
                  svst1(ptrue, &dst[dim * (j + jj + 5) + i + ii], x5);
                  svst1(ptrue, &dst[dim * (j + jj + 6) + i + ii], x6);
                  svst1(ptrue, &dst[dim * (j + jj + 7) + i + ii], x7);

                  svst1(ptrue, &dst[dim * (i + ii + 0) + j + jj], y0);
                  svst1(ptrue, &dst[dim * (i + ii + 1) + j + jj], y1);
                  svst1(ptrue, &dst[dim * (i + ii + 2) + j + jj], y2);
                  svst1(ptrue, &dst[dim * (i + ii + 3) + j + jj], y3);
                  svst1(ptrue, &dst[dim * (i + ii + 4) + j + jj], y4);
                  svst1(ptrue, &dst[dim * (i + ii + 5) + j + jj], y5);
                  svst1(ptrue, &dst[dim * (i + ii + 6) + j + jj], y6);
                  svst1(ptrue, &dst[dim * (i + ii + 7) + j + jj], y7);
                }
              }
            } else {
              /* The remaining i = j case. */
              for (std::uint64_t ii = 0; ii < block_rows; ii += 8) {
                for (std::uint64_t jj = 0; jj < ii; jj += 8) {
                  svuint64_t x0, x1, x2, x3, x4, x5, x6, x7;
                  svuint64_t y0, y1, y2, y3, y4, y5, y6, y7;

                  x0 = svld1(ptrue, &dst[dim * (i + ii + 0) + i + jj]);
                  x1 = svld1(ptrue, &dst[dim * (i + ii + 1) + i + jj]);
                  x2 = svld1(ptrue, &dst[dim * (i + ii + 2) + i + jj]);
                  x3 = svld1(ptrue, &dst[dim * (i + ii + 3) + i + jj]);
                  x4 = svld1(ptrue, &dst[dim * (i + ii + 4) + i + jj]);
                  x5 = svld1(ptrue, &dst[dim * (i + ii + 5) + i + jj]);
                  x6 = svld1(ptrue, &dst[dim * (i + ii + 6) + i + jj]);
                  x7 = svld1(ptrue, &dst[dim * (i + ii + 7) + i + jj]);

                  transpose_8x8(x0, x1, x2, x3, x4, x5, x6, x7);

                  y0 = svld1(ptrue, &dst[dim * (i + jj + 0) + i + ii]);
                  y1 = svld1(ptrue, &dst[dim * (i + jj + 1) + i + ii]);
                  y2 = svld1(ptrue, &dst[dim * (i + jj + 2) + i + ii]);
                  y3 = svld1(ptrue, &dst[dim * (i + jj + 3) + i + ii]);
                  y4 = svld1(ptrue, &dst[dim * (i + jj + 4) + i + ii]);
                  y5 = svld1(ptrue, &dst[dim * (i + jj + 5) + i + ii]);
                  y6 = svld1(ptrue, &dst[dim * (i + jj + 6) + i + ii]);
                  y7 = svld1(ptrue, &dst[dim * (i + jj + 7) + i + ii]);

                  transpose_8x8(y0, y1, y2, y3, y4, y5, y6, y7);

                  svst1(ptrue, &dst[dim * (i + jj + 0) + i + ii], x0);
                  svst1(ptrue, &dst[dim * (i + jj + 1) + i + ii], x1);
                  svst1(ptrue, &dst[dim * (i + jj + 2) + i + ii], x2);
                  svst1(ptrue, &dst[dim * (i + jj + 3) + i + ii], x3);
                  svst1(ptrue, &dst[dim * (i + jj + 4) + i + ii], x4);
                  svst1(ptrue, &dst[dim * (i + jj + 5) + i + ii], x5);
                  svst1(ptrue, &dst[dim * (i + jj + 6) + i + ii], x6);
                  svst1(ptrue, &dst[dim * (i + jj + 7) + i + ii], x7);

                  svst1(ptrue, &dst[dim * (i + ii + 0) + i + jj], y0);
                  svst1(ptrue, &dst[dim * (i + ii + 1) + i + jj], y1);
                  svst1(ptrue, &dst[dim * (i + ii + 2) + i + jj], y2);
                  svst1(ptrue, &dst[dim * (i + ii + 3) + i + jj], y3);
                  svst1(ptrue, &dst[dim * (i + ii + 4) + i + jj], y4);
                  svst1(ptrue, &dst[dim * (i + ii + 5) + i + jj], y5);
                  svst1(ptrue, &dst[dim * (i + ii + 6) + i + jj], y6);
                  svst1(ptrue, &dst[dim * (i + ii + 7) + i + jj], y7);
                }

                /* The remaining ii = jj case. */
                svuint64_t x0, x1, x2, x3, x4, x5, x6, x7;
                svuint64_t y0, y1, y2, y3, y4, y5, y6, y7;

                x0 = svld1(ptrue, &dst[dim * (i + ii + 0) + i + ii]);
                x1 = svld1(ptrue, &dst[dim * (i + ii + 1) + i + ii]);
                x2 = svld1(ptrue, &dst[dim * (i + ii + 2) + i + ii]);
                x3 = svld1(ptrue, &dst[dim * (i + ii + 3) + i + ii]);
                x4 = svld1(ptrue, &dst[dim * (i + ii + 4) + i + ii]);
                x5 = svld1(ptrue, &dst[dim * (i + ii + 5) + i + ii]);
                x6 = svld1(ptrue, &dst[dim * (i + ii + 6) + i + ii]);
                x7 = svld1(ptrue, &dst[dim * (i + ii + 7) + i + ii]);

                transpose_8x8(x0, x1, x2, x3, x4, x5, x6, x7);

                y0 = svld1(ptrue, &dst[dim * (i + ii + 0) + i + ii]);
                y1 = svld1(ptrue, &dst[dim * (i + ii + 1) + i + ii]);
                y2 = svld1(ptrue, &dst[dim * (i + ii + 2) + i + ii]);
                y3 = svld1(ptrue, &dst[dim * (i + ii + 3) + i + ii]);
                y4 = svld1(ptrue, &dst[dim * (i + ii + 4) + i + ii]);
                y5 = svld1(ptrue, &dst[dim * (i + ii + 5) + i + ii]);
                y6 = svld1(ptrue, &dst[dim * (i + ii + 6) + i + ii]);
                y7 = svld1(ptrue, &dst[dim * (i + ii + 7) + i + ii]);

                transpose_8x8(y0, y1, y2, y3, y4, y5, y6, y7);

                svst1(ptrue, &dst[dim * (i + ii + 0) + i + ii], x0);
                svst1(ptrue, &dst[dim * (i + ii + 1) + i + ii], x1);
                svst1(ptrue, &dst[dim * (i + ii + 2) + i + ii], x2);
                svst1(ptrue, &dst[dim * (i + ii + 3) + i + ii], x3);
                svst1(ptrue, &dst[dim * (i + ii + 4) + i + ii], x4);
                svst1(ptrue, &dst[dim * (i + ii + 5) + i + ii], x5);
                svst1(ptrue, &dst[dim * (i + ii + 6) + i + ii], x6);
                svst1(ptrue, &dst[dim * (i + ii + 7) + i + ii], x7);

                svst1(ptrue, &dst[dim * (i + ii + 0) + i + ii], y0);
                svst1(ptrue, &dst[dim * (i + ii + 1) + i + ii], y1);
                svst1(ptrue, &dst[dim * (i + ii + 2) + i + ii], y2);
                svst1(ptrue, &dst[dim * (i + ii + 3) + i + ii], y3);
                svst1(ptrue, &dst[dim * (i + ii + 4) + i + ii], y4);
                svst1(ptrue, &dst[dim * (i + ii + 5) + i + ii], y5);
                svst1(ptrue, &dst[dim * (i + ii + 6) + i + ii], y6);
                svst1(ptrue, &dst[dim * (i + ii + 7) + i + ii], y7);
              }
            }
          }
        }
      } else {
        transpose_in_place_sve(dst, dim);
      }
    }
  };
};
;

} // namespace sventt

#endif /* SVENTT_TRANSPOSITION_SVE_IN_REGISTER_HPP_INCLUDED */

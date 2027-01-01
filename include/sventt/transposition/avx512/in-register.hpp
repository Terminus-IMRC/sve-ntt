// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2025 Yukimasa Sugizaki

#ifndef SVENTT_TRANSPOSITION_AVX512_IN_REGISTER_HPP_INCLUDED
#define SVENTT_TRANSPOSITION_AVX512_IN_REGISTER_HPP_INCLUDED

#include <cstdint>
#include <stdexcept>

#include "sventt/common/avx512.hpp"
#include "sventt/options.hpp"
#include "sventt/transposition/avx512/common.hpp"

namespace sventt {

struct TransposeAVX512InRegister : option::TransposeTwoDimensionalMixin {
  template <auto Options = OptionSet{}> class Layer {
    static_assert(
        validate_options_v<Options, TransposeAVX512InRegister::option_keys>,
        "invalid option passed to TransposeAVX512InRegister");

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
      if (block_rows % avx512::cntd != 0 || block_cols % avx512::cntd != 0) {
        throw std::invalid_argument{
            "Block dimensions are not divisible by AVX-512 vector length"};
      }

      for (std::uint64_t i{}; i < src_rows; i += block_rows) {
        for (std::uint64_t j{}; j < src_cols; j += block_cols) {
          for (std::uint64_t ii{}; ii < block_rows; ii += avx512::cntd) {
            for (std::uint64_t jj{}; jj < block_cols; jj += avx512::cntd) {
              __m512i x0, x1, x2, x3, x4, x5, x6, x7;

              x0 = avx512::load(&src[ld_src * (i + ii + 0) + j + jj]);
              x1 = avx512::load(&src[ld_src * (i + ii + 1) + j + jj]);
              x2 = avx512::load(&src[ld_src * (i + ii + 2) + j + jj]);
              x3 = avx512::load(&src[ld_src * (i + ii + 3) + j + jj]);
              x4 = avx512::load(&src[ld_src * (i + ii + 4) + j + jj]);
              x5 = avx512::load(&src[ld_src * (i + ii + 5) + j + jj]);
              x6 = avx512::load(&src[ld_src * (i + ii + 6) + j + jj]);
              x7 = avx512::load(&src[ld_src * (i + ii + 7) + j + jj]);

              avx512::transpose_8x8(x0, x1, x2, x3, x4, x5, x6, x7);

              avx512::store(&dst[ld_dst * (j + jj + 0) + i + ii], x0);
              avx512::store(&dst[ld_dst * (j + jj + 1) + i + ii], x1);
              avx512::store(&dst[ld_dst * (j + jj + 2) + i + ii], x2);
              avx512::store(&dst[ld_dst * (j + jj + 3) + i + ii], x3);
              avx512::store(&dst[ld_dst * (j + jj + 4) + i + ii], x4);
              avx512::store(&dst[ld_dst * (j + jj + 5) + i + ii], x5);
              avx512::store(&dst[ld_dst * (j + jj + 6) + i + ii], x6);
              avx512::store(&dst[ld_dst * (j + jj + 7) + i + ii], x7);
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
      if (block_rows % avx512::cntd != 0 || block_cols % avx512::cntd != 0) {
        throw std::invalid_argument{
            "Block dimensions are not divisible by AVX-512 vector length"};
      }

      for (std::uint64_t i{}; i < src_rows; i += block_rows) {
        for (std::uint64_t j{}; j < src_cols; j += block_cols) {
          for (std::uint64_t ii{}; ii < block_rows; ii += avx512::cntd) {
            for (std::uint64_t jj{}; jj < block_cols; jj += avx512::cntd) {
              const std::uint64_t col{column_offset + j + jj};
              __m512i x0, x1, x2, x3, x4, x5, x6, x7;

              x0 = avx512::load(&src[ld_src * (i + ii + 0) + j + jj]);
              x1 = avx512::load(&src[ld_src * (i + ii + 1) + j + jj]);
              x2 = avx512::load(&src[ld_src * (i + ii + 2) + j + jj]);
              x3 = avx512::load(&src[ld_src * (i + ii + 3) + j + jj]);
              x4 = avx512::load(&src[ld_src * (i + ii + 4) + j + jj]);
              x5 = avx512::load(&src[ld_src * (i + ii + 5) + j + jj]);
              x6 = avx512::load(&src[ld_src * (i + ii + 6) + j + jj]);
              x7 = avx512::load(&src[ld_src * (i + ii + 7) + j + jj]);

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
              x0 = modmul_type::multiply_normalize(
                  x0, avx512::load(tw0), avx512::load(&tw0[avx512::cntd]));
              x1 = modmul_type::multiply_normalize(
                  x1, avx512::load(tw1), avx512::load(&tw1[avx512::cntd]));
              x2 = modmul_type::multiply_normalize(
                  x2, avx512::load(tw2), avx512::load(&tw2[avx512::cntd]));
              x3 = modmul_type::multiply_normalize(
                  x3, avx512::load(tw3), avx512::load(&tw3[avx512::cntd]));
              x4 = modmul_type::multiply_normalize(
                  x4, avx512::load(tw4), avx512::load(&tw4[avx512::cntd]));
              x5 = modmul_type::multiply_normalize(
                  x5, avx512::load(tw5), avx512::load(&tw5[avx512::cntd]));
              x6 = modmul_type::multiply_normalize(
                  x6, avx512::load(tw6), avx512::load(&tw6[avx512::cntd]));
              x7 = modmul_type::multiply_normalize(
                  x7, avx512::load(tw7), avx512::load(&tw7[avx512::cntd]));

              avx512::transpose_8x8(x0, x1, x2, x3, x4, x5, x6, x7);

              avx512::store(&dst[ld_dst * (j + jj + 0) + i + ii], x0);
              avx512::store(&dst[ld_dst * (j + jj + 1) + i + ii], x1);
              avx512::store(&dst[ld_dst * (j + jj + 2) + i + ii], x2);
              avx512::store(&dst[ld_dst * (j + jj + 3) + i + ii], x3);
              avx512::store(&dst[ld_dst * (j + jj + 4) + i + ii], x4);
              avx512::store(&dst[ld_dst * (j + jj + 5) + i + ii], x5);
              avx512::store(&dst[ld_dst * (j + jj + 6) + i + ii], x6);
              avx512::store(&dst[ld_dst * (j + jj + 7) + i + ii], x7);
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
      if (block_rows % avx512::cntd != 0 || block_cols % avx512::cntd != 0) {
        throw std::invalid_argument{
            "Block dimensions are not divisible by AVX-512 vector length"};
      }

      for (std::uint64_t i{}; i < src_rows; i += block_rows) {
        for (std::uint64_t j{}; j < src_cols; j += block_cols) {
          for (std::uint64_t ii{}; ii < block_rows; ii += avx512::cntd) {
            for (std::uint64_t jj{}; jj < block_cols; jj += avx512::cntd) {
              const std::uint64_t col{column_offset + i + ii};
              __m512i x0, x1, x2, x3, x4, x5, x6, x7;

              x0 = avx512::load(&src[ld_src * (i + ii + 0) + j + jj]);
              x1 = avx512::load(&src[ld_src * (i + ii + 1) + j + jj]);
              x2 = avx512::load(&src[ld_src * (i + ii + 2) + j + jj]);
              x3 = avx512::load(&src[ld_src * (i + ii + 3) + j + jj]);
              x4 = avx512::load(&src[ld_src * (i + ii + 4) + j + jj]);
              x5 = avx512::load(&src[ld_src * (i + ii + 5) + j + jj]);
              x6 = avx512::load(&src[ld_src * (i + ii + 6) + j + jj]);
              x7 = avx512::load(&src[ld_src * (i + ii + 7) + j + jj]);

              avx512::transpose_8x8(x0, x1, x2, x3, x4, x5, x6, x7);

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
              x0 = modmul_type::multiply_normalize(
                  x0, avx512::load(tw0), avx512::load(&tw0[avx512::cntd]));
              avx512::store(&dst[ld_dst * (j + jj + 0) + i + ii], x0);
              x1 = modmul_type::multiply_normalize(
                  x1, avx512::load(tw1), avx512::load(&tw1[avx512::cntd]));
              avx512::store(&dst[ld_dst * (j + jj + 1) + i + ii], x1);
              x2 = modmul_type::multiply_normalize(
                  x2, avx512::load(tw2), avx512::load(&tw2[avx512::cntd]));
              avx512::store(&dst[ld_dst * (j + jj + 2) + i + ii], x2);
              x3 = modmul_type::multiply_normalize(
                  x3, avx512::load(tw3), avx512::load(&tw3[avx512::cntd]));
              avx512::store(&dst[ld_dst * (j + jj + 3) + i + ii], x3);
              x4 = modmul_type::multiply_normalize(
                  x4, avx512::load(tw4), avx512::load(&tw4[avx512::cntd]));
              avx512::store(&dst[ld_dst * (j + jj + 4) + i + ii], x4);
              x5 = modmul_type::multiply_normalize(
                  x5, avx512::load(tw5), avx512::load(&tw5[avx512::cntd]));
              avx512::store(&dst[ld_dst * (j + jj + 5) + i + ii], x5);
              x6 = modmul_type::multiply_normalize(
                  x6, avx512::load(tw6), avx512::load(&tw6[avx512::cntd]));
              avx512::store(&dst[ld_dst * (j + jj + 6) + i + ii], x6);
              x7 = modmul_type::multiply_normalize(
                  x7, avx512::load(tw7), avx512::load(&tw7[avx512::cntd]));
              avx512::store(&dst[ld_dst * (j + jj + 7) + i + ii], x7);
            }
          }
        }
      }
    }
  };
};
;

struct TransposeParallelAVX512InRegister
    : option::TransposeTwoDimensionalMixin {
  template <auto Options = OptionSet{}> class Layer {
    static_assert(validate_options_v<
                      Options, TransposeParallelAVX512InRegister::option_keys>,
                  "invalid option passed to TransposeParallelAVX512InRegister");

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
      if (block_rows % avx512::cntd != 0 || block_cols % avx512::cntd != 0) {
        throw std::invalid_argument{
            "Block dimensions are not divisible by AVX-512 vector length"};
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
          for (std::uint64_t ii = 0; ii < block_rows; ii += avx512::cntd) {
            for (std::uint64_t jj = 0; jj < block_cols; jj += avx512::cntd) {
              __m512i x0, x1, x2, x3, x4, x5, x6, x7;

              x0 = avx512::load(&src[ld_src * (i + ii + 0) + j + jj]);
              x1 = avx512::load(&src[ld_src * (i + ii + 1) + j + jj]);
              x2 = avx512::load(&src[ld_src * (i + ii + 2) + j + jj]);
              x3 = avx512::load(&src[ld_src * (i + ii + 3) + j + jj]);
              x4 = avx512::load(&src[ld_src * (i + ii + 4) + j + jj]);
              x5 = avx512::load(&src[ld_src * (i + ii + 5) + j + jj]);
              x6 = avx512::load(&src[ld_src * (i + ii + 6) + j + jj]);
              x7 = avx512::load(&src[ld_src * (i + ii + 7) + j + jj]);

              avx512::transpose_8x8(x0, x1, x2, x3, x4, x5, x6, x7);

              avx512::store(&dst[ld_dst * (j + jj + 0) + i + ii], x0);
              avx512::store(&dst[ld_dst * (j + jj + 1) + i + ii], x1);
              avx512::store(&dst[ld_dst * (j + jj + 2) + i + ii], x2);
              avx512::store(&dst[ld_dst * (j + jj + 3) + i + ii], x3);
              avx512::store(&dst[ld_dst * (j + jj + 4) + i + ii], x4);
              avx512::store(&dst[ld_dst * (j + jj + 5) + i + ii], x5);
              avx512::store(&dst[ld_dst * (j + jj + 6) + i + ii], x6);
              avx512::store(&dst[ld_dst * (j + jj + 7) + i + ii], x7);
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
      if (block_rows % avx512::cntd != 0 || block_cols % avx512::cntd != 0) {
        throw std::invalid_argument{
            "Block dimensions are not divisible by AVX-512 vector length"};
      }

#pragma omp for collapse(2)
      for (std::uint64_t i = 0; i < src_rows; i += block_rows) {
        for (std::uint64_t j = 0; j < src_cols; j += block_cols) {
          for (std::uint64_t ii = 0; ii < block_rows; ii += avx512::cntd) {
            for (std::uint64_t jj = 0; jj < block_cols; jj += avx512::cntd) {
              const std::uint64_t col{column_offset + j + jj};
              __m512i x0, x1, x2, x3, x4, x5, x6, x7;

              x0 = avx512::load(&src[ld_src * (i + ii + 0) + j + jj]);
              x1 = avx512::load(&src[ld_src * (i + ii + 1) + j + jj]);
              x2 = avx512::load(&src[ld_src * (i + ii + 2) + j + jj]);
              x3 = avx512::load(&src[ld_src * (i + ii + 3) + j + jj]);
              x4 = avx512::load(&src[ld_src * (i + ii + 4) + j + jj]);
              x5 = avx512::load(&src[ld_src * (i + ii + 5) + j + jj]);
              x6 = avx512::load(&src[ld_src * (i + ii + 6) + j + jj]);
              x7 = avx512::load(&src[ld_src * (i + ii + 7) + j + jj]);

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
              x0 = modmul_type::multiply_normalize(
                  x0, avx512::load(tw0), avx512::load(&tw0[avx512::cntd]));
              x1 = modmul_type::multiply_normalize(
                  x1, avx512::load(tw1), avx512::load(&tw1[avx512::cntd]));
              x2 = modmul_type::multiply_normalize(
                  x2, avx512::load(tw2), avx512::load(&tw2[avx512::cntd]));
              x3 = modmul_type::multiply_normalize(
                  x3, avx512::load(tw3), avx512::load(&tw3[avx512::cntd]));
              x4 = modmul_type::multiply_normalize(
                  x4, avx512::load(tw4), avx512::load(&tw4[avx512::cntd]));
              x5 = modmul_type::multiply_normalize(
                  x5, avx512::load(tw5), avx512::load(&tw5[avx512::cntd]));
              x6 = modmul_type::multiply_normalize(
                  x6, avx512::load(tw6), avx512::load(&tw6[avx512::cntd]));
              x7 = modmul_type::multiply_normalize(
                  x7, avx512::load(tw7), avx512::load(&tw7[avx512::cntd]));

              avx512::transpose_8x8(x0, x1, x2, x3, x4, x5, x6, x7);

              avx512::store(&dst[ld_dst * (j + jj + 0) + i + ii], x0);
              avx512::store(&dst[ld_dst * (j + jj + 1) + i + ii], x1);
              avx512::store(&dst[ld_dst * (j + jj + 2) + i + ii], x2);
              avx512::store(&dst[ld_dst * (j + jj + 3) + i + ii], x3);
              avx512::store(&dst[ld_dst * (j + jj + 4) + i + ii], x4);
              avx512::store(&dst[ld_dst * (j + jj + 5) + i + ii], x5);
              avx512::store(&dst[ld_dst * (j + jj + 6) + i + ii], x6);
              avx512::store(&dst[ld_dst * (j + jj + 7) + i + ii], x7);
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
      if (block_rows % avx512::cntd != 0 || block_cols % avx512::cntd != 0) {
        throw std::invalid_argument{
            "Block dimensions are not divisible by AVX-512 vector length"};
      }

#pragma omp for collapse(2)
      for (std::uint64_t i = 0; i < src_rows; i += block_rows) {
        for (std::uint64_t j = 0; j < src_cols; j += block_cols) {
          for (std::uint64_t ii = 0; ii < block_rows; ii += avx512::cntd) {
            for (std::uint64_t jj = 0; jj < block_cols; jj += avx512::cntd) {
              const std::uint64_t col{column_offset + i + ii};
              __m512i x0, x1, x2, x3, x4, x5, x6, x7;

              x0 = avx512::load(&src[ld_src * (i + ii + 0) + j + jj]);
              x1 = avx512::load(&src[ld_src * (i + ii + 1) + j + jj]);
              x2 = avx512::load(&src[ld_src * (i + ii + 2) + j + jj]);
              x3 = avx512::load(&src[ld_src * (i + ii + 3) + j + jj]);
              x4 = avx512::load(&src[ld_src * (i + ii + 4) + j + jj]);
              x5 = avx512::load(&src[ld_src * (i + ii + 5) + j + jj]);
              x6 = avx512::load(&src[ld_src * (i + ii + 6) + j + jj]);
              x7 = avx512::load(&src[ld_src * (i + ii + 7) + j + jj]);

              avx512::transpose_8x8(x0, x1, x2, x3, x4, x5, x6, x7);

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
              x0 = modmul_type::multiply_normalize(
                  x0, avx512::load(tw0), avx512::load(&tw0[avx512::cntd]));
              avx512::store(&dst[ld_dst * (j + jj + 0) + i + ii], x0);
              x1 = modmul_type::multiply_normalize(
                  x1, avx512::load(tw1), avx512::load(&tw1[avx512::cntd]));
              avx512::store(&dst[ld_dst * (j + jj + 1) + i + ii], x1);
              x2 = modmul_type::multiply_normalize(
                  x2, avx512::load(tw2), avx512::load(&tw2[avx512::cntd]));
              avx512::store(&dst[ld_dst * (j + jj + 2) + i + ii], x2);
              x3 = modmul_type::multiply_normalize(
                  x3, avx512::load(tw3), avx512::load(&tw3[avx512::cntd]));
              avx512::store(&dst[ld_dst * (j + jj + 3) + i + ii], x3);
              x4 = modmul_type::multiply_normalize(
                  x4, avx512::load(tw4), avx512::load(&tw4[avx512::cntd]));
              avx512::store(&dst[ld_dst * (j + jj + 4) + i + ii], x4);
              x5 = modmul_type::multiply_normalize(
                  x5, avx512::load(tw5), avx512::load(&tw5[avx512::cntd]));
              avx512::store(&dst[ld_dst * (j + jj + 5) + i + ii], x5);
              x6 = modmul_type::multiply_normalize(
                  x6, avx512::load(tw6), avx512::load(&tw6[avx512::cntd]));
              avx512::store(&dst[ld_dst * (j + jj + 6) + i + ii], x6);
              x7 = modmul_type::multiply_normalize(
                  x7, avx512::load(tw7), avx512::load(&tw7[avx512::cntd]));
              avx512::store(&dst[ld_dst * (j + jj + 7) + i + ii], x7);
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
      if (block_rows % avx512::cntd != 0 || block_cols % avx512::cntd != 0) {
        throw std::invalid_argument{
            "Block dimensions are not divisible by AVX-512 vector length"};
      }

#pragma omp for collapse(2)
      for (std::uint64_t i = 0; i < dim; i += block_rows) {
        for (std::uint64_t j = 0; j <= i; j += block_cols) {
          if (j < i) {
            for (std::uint64_t ii = 0; ii < block_rows; ii += avx512::cntd) {
              for (std::uint64_t jj = 0; jj < block_cols; jj += avx512::cntd) {
                __m512i x0, x1, x2, x3, x4, x5, x6, x7;
                __m512i y0, y1, y2, y3, y4, y5, y6, y7;

                x0 = avx512::load(&dst[dim * (i + ii + 0) + j + jj]);
                x1 = avx512::load(&dst[dim * (i + ii + 1) + j + jj]);
                x2 = avx512::load(&dst[dim * (i + ii + 2) + j + jj]);
                x3 = avx512::load(&dst[dim * (i + ii + 3) + j + jj]);
                x4 = avx512::load(&dst[dim * (i + ii + 4) + j + jj]);
                x5 = avx512::load(&dst[dim * (i + ii + 5) + j + jj]);
                x6 = avx512::load(&dst[dim * (i + ii + 6) + j + jj]);
                x7 = avx512::load(&dst[dim * (i + ii + 7) + j + jj]);

                avx512::transpose_8x8(x0, x1, x2, x3, x4, x5, x6, x7);

                y0 = avx512::load(&dst[dim * (j + jj + 0) + i + ii]);
                y1 = avx512::load(&dst[dim * (j + jj + 1) + i + ii]);
                y2 = avx512::load(&dst[dim * (j + jj + 2) + i + ii]);
                y3 = avx512::load(&dst[dim * (j + jj + 3) + i + ii]);
                y4 = avx512::load(&dst[dim * (j + jj + 4) + i + ii]);
                y5 = avx512::load(&dst[dim * (j + jj + 5) + i + ii]);
                y6 = avx512::load(&dst[dim * (j + jj + 6) + i + ii]);
                y7 = avx512::load(&dst[dim * (j + jj + 7) + i + ii]);

                avx512::transpose_8x8(y0, y1, y2, y3, y4, y5, y6, y7);

                avx512::store(&dst[dim * (j + jj + 0) + i + ii], x0);
                avx512::store(&dst[dim * (j + jj + 1) + i + ii], x1);
                avx512::store(&dst[dim * (j + jj + 2) + i + ii], x2);
                avx512::store(&dst[dim * (j + jj + 3) + i + ii], x3);
                avx512::store(&dst[dim * (j + jj + 4) + i + ii], x4);
                avx512::store(&dst[dim * (j + jj + 5) + i + ii], x5);
                avx512::store(&dst[dim * (j + jj + 6) + i + ii], x6);
                avx512::store(&dst[dim * (j + jj + 7) + i + ii], x7);

                avx512::store(&dst[dim * (i + ii + 0) + j + jj], y0);
                avx512::store(&dst[dim * (i + ii + 1) + j + jj], y1);
                avx512::store(&dst[dim * (i + ii + 2) + j + jj], y2);
                avx512::store(&dst[dim * (i + ii + 3) + j + jj], y3);
                avx512::store(&dst[dim * (i + ii + 4) + j + jj], y4);
                avx512::store(&dst[dim * (i + ii + 5) + j + jj], y5);
                avx512::store(&dst[dim * (i + ii + 6) + j + jj], y6);
                avx512::store(&dst[dim * (i + ii + 7) + j + jj], y7);
              }
            }
          } else {
            /* The remaining i = j case. */
            for (std::uint64_t ii = 0; ii < block_rows; ii += avx512::cntd) {
              for (std::uint64_t jj = 0; jj < ii; jj += avx512::cntd) {
                __m512i x0, x1, x2, x3, x4, x5, x6, x7;
                __m512i y0, y1, y2, y3, y4, y5, y6, y7;

                x0 = avx512::load(&dst[dim * (i + ii + 0) + i + jj]);
                x1 = avx512::load(&dst[dim * (i + ii + 1) + i + jj]);
                x2 = avx512::load(&dst[dim * (i + ii + 2) + i + jj]);
                x3 = avx512::load(&dst[dim * (i + ii + 3) + i + jj]);
                x4 = avx512::load(&dst[dim * (i + ii + 4) + i + jj]);
                x5 = avx512::load(&dst[dim * (i + ii + 5) + i + jj]);
                x6 = avx512::load(&dst[dim * (i + ii + 6) + i + jj]);
                x7 = avx512::load(&dst[dim * (i + ii + 7) + i + jj]);

                avx512::transpose_8x8(x0, x1, x2, x3, x4, x5, x6, x7);

                y0 = avx512::load(&dst[dim * (i + jj + 0) + i + ii]);
                y1 = avx512::load(&dst[dim * (i + jj + 1) + i + ii]);
                y2 = avx512::load(&dst[dim * (i + jj + 2) + i + ii]);
                y3 = avx512::load(&dst[dim * (i + jj + 3) + i + ii]);
                y4 = avx512::load(&dst[dim * (i + jj + 4) + i + ii]);
                y5 = avx512::load(&dst[dim * (i + jj + 5) + i + ii]);
                y6 = avx512::load(&dst[dim * (i + jj + 6) + i + ii]);
                y7 = avx512::load(&dst[dim * (i + jj + 7) + i + ii]);

                avx512::transpose_8x8(y0, y1, y2, y3, y4, y5, y6, y7);

                avx512::store(&dst[dim * (i + jj + 0) + i + ii], x0);
                avx512::store(&dst[dim * (i + jj + 1) + i + ii], x1);
                avx512::store(&dst[dim * (i + jj + 2) + i + ii], x2);
                avx512::store(&dst[dim * (i + jj + 3) + i + ii], x3);
                avx512::store(&dst[dim * (i + jj + 4) + i + ii], x4);
                avx512::store(&dst[dim * (i + jj + 5) + i + ii], x5);
                avx512::store(&dst[dim * (i + jj + 6) + i + ii], x6);
                avx512::store(&dst[dim * (i + jj + 7) + i + ii], x7);

                avx512::store(&dst[dim * (i + ii + 0) + i + jj], y0);
                avx512::store(&dst[dim * (i + ii + 1) + i + jj], y1);
                avx512::store(&dst[dim * (i + ii + 2) + i + jj], y2);
                avx512::store(&dst[dim * (i + ii + 3) + i + jj], y3);
                avx512::store(&dst[dim * (i + ii + 4) + i + jj], y4);
                avx512::store(&dst[dim * (i + ii + 5) + i + jj], y5);
                avx512::store(&dst[dim * (i + ii + 6) + i + jj], y6);
                avx512::store(&dst[dim * (i + ii + 7) + i + jj], y7);
              }

              /* The remaining ii = jj case. */
              __m512i x0, x1, x2, x3, x4, x5, x6, x7;

              x0 = avx512::load(&dst[dim * (i + ii + 0) + i + ii]);
              x1 = avx512::load(&dst[dim * (i + ii + 1) + i + ii]);
              x2 = avx512::load(&dst[dim * (i + ii + 2) + i + ii]);
              x3 = avx512::load(&dst[dim * (i + ii + 3) + i + ii]);
              x4 = avx512::load(&dst[dim * (i + ii + 4) + i + ii]);
              x5 = avx512::load(&dst[dim * (i + ii + 5) + i + ii]);
              x6 = avx512::load(&dst[dim * (i + ii + 6) + i + ii]);
              x7 = avx512::load(&dst[dim * (i + ii + 7) + i + ii]);

              avx512::transpose_8x8(x0, x1, x2, x3, x4, x5, x6, x7);

              avx512::store(&dst[dim * (i + ii + 0) + i + ii], x0);
              avx512::store(&dst[dim * (i + ii + 1) + i + ii], x1);
              avx512::store(&dst[dim * (i + ii + 2) + i + ii], x2);
              avx512::store(&dst[dim * (i + ii + 3) + i + ii], x3);
              avx512::store(&dst[dim * (i + ii + 4) + i + ii], x4);
              avx512::store(&dst[dim * (i + ii + 5) + i + ii], x5);
              avx512::store(&dst[dim * (i + ii + 6) + i + ii], x6);
              avx512::store(&dst[dim * (i + ii + 7) + i + ii], x7);
            }
          }
        }
      }
    }
  };
};
;

} // namespace sventt

#endif /* SVENTT_TRANSPOSITION_AVX512_IN_REGISTER_HPP_INCLUDED */

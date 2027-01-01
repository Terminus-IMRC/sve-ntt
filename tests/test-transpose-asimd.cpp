// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2025 Yukimasa Sugizaki

#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include <sventt/sventt.hpp>

namespace {

std::vector<std::uint64_t> make_matrix(const std::uint64_t rows,
                                       const std::uint64_t cols,
                                       const std::uint64_t ld) {
  std::vector<std::uint64_t> matrix(ld * rows);
  for (std::uint64_t i{}; i < rows; ++i) {
    for (std::uint64_t j{}; j < cols; ++j) {
      matrix[ld * i + j] = i * 1000 + j;
    }
  }
  return matrix;
}

template <std::uint64_t block_rows, std::uint64_t block_cols>
void verify_out_of_place(const std::uint64_t rows, const std::uint64_t cols,
                         const std::uint64_t pad_src,
                         const std::uint64_t pad_dst) {
  const auto src{make_matrix(rows, cols, cols + pad_src)};
  std::vector<std::uint64_t> dst((rows + pad_dst) * cols);

  sventt::TransposeASIMDInRegister::Layer<
      sventt::TransposeASIMDInRegister::BlockRows<block_rows> +
      sventt::TransposeASIMDInRegister::BlockCols<block_cols>>::
      transpose(dst.data(), src.data(), rows, cols, rows + pad_dst,
                cols + pad_src);

  for (std::uint64_t i{}; i < rows; ++i) {
    for (std::uint64_t j{}; j < cols; ++j) {
      ASSERT_EQ(dst[(rows + pad_dst) * j + i], src[(cols + pad_src) * i + j]);
    }
  }
}

TEST(TransposeASIMDInRegister, OutOfPlace) {
  verify_out_of_place<8, 8>(32, 64, 0, 0);
  verify_out_of_place<8, 8>(32, 64, 8, 8);
  verify_out_of_place<4, 16>(64, 32, 8, 0);
}

TEST(TransposeParallelASIMDInRegister, OutOfPlace) {
  constexpr std::uint64_t rows{32}, cols{64}, pad_src{8}, pad_dst{8};
  const auto src{make_matrix(rows, cols, cols + pad_src)};
  std::vector<std::uint64_t> dst((rows + pad_dst) * cols);

  sventt::TransposeParallelASIMDInRegister::Layer<
      sventt::TransposeParallelASIMDInRegister::BlockRows<8> +
      sventt::TransposeParallelASIMDInRegister::BlockCols<16>>::
      transpose(dst.data(), src.data(), rows, cols, rows + pad_dst,
                cols + pad_src);

  for (std::uint64_t i{}; i < rows; ++i) {
    for (std::uint64_t j{}; j < cols; ++j) {
      ASSERT_EQ(dst[(rows + pad_dst) * j + i], src[(cols + pad_src) * i + j]);
    }
  }
}

TEST(TransposeParallelASIMDInRegister, InPlace) {
  constexpr std::uint64_t dim{64};
  auto matrix{make_matrix(dim, dim, dim)};
  const auto original{matrix};

  sventt::TransposeParallelASIMDInRegister::Layer<
      sventt::TransposeParallelASIMDInRegister::BlockRows<8> +
      sventt::TransposeParallelASIMDInRegister::BlockCols<8>>::
      transpose(matrix.data(), dim);

  for (std::uint64_t i{}; i < dim; ++i) {
    for (std::uint64_t j{}; j < dim; ++j) {
      ASSERT_EQ(matrix[dim * i + j], original[dim * j + i]);
    }
  }
}

} // namespace

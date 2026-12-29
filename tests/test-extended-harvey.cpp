// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2025 Yukimasa Sugizaki

#include <array>
#include <cstdint>
#include <random>

#include <gtest/gtest.h>

#include <sventt/sventt.hpp>

#include "ntt-reference.hpp"

namespace {

std::uint64_t mul_mod(const std::uint64_t a, const std::uint64_t b,
                      const std::uint64_t N) {
  return static_cast<std::uint64_t>(static_cast<unsigned __int128>(a) * b % N);
}

std::uint64_t precompute_reference(const std::uint64_t b,
                                   const std::uint64_t N) {
  return static_cast<std::uint64_t>((static_cast<unsigned __int128>(b) << 64) /
                                    N);
}

template <class modmul_type>
void verify_scalar_modmul(const std::uint64_t seed) {
  using modulus_type = typename modmul_type::modulus_type;
  constexpr std::uint64_t N{modulus_type::get_modulus()};
  constexpr std::uint64_t two_N{N * 2};

  std::mt19937_64 rng{seed};
  constexpr std::array<std::uint64_t, 8> boundaries{0,     1, 2,     N - 2,
                                                    N - 1, N, N + 1, two_N - 1};

  for (std::uint64_t i{}; i < 2000; ++i) {
    const std::uint64_t t1{(i < boundaries.size()) ? boundaries[i]
                                                   : rng() % two_N};
    const std::uint64_t t2{(i < boundaries.size())
                               ? boundaries[boundaries.size() - 1 - i]
                               : rng() % two_N};
    const std::uint64_t w1{(i < boundaries.size()) ? boundaries[i] % N
                                                   : rng() % N};
    const std::uint64_t w2{(i < boundaries.size())
                               ? boundaries[boundaries.size() - 1 - i] % N
                               : rng() % N};
    const std::uint64_t wp1{modmul_type::precompute(w1)};
    const std::uint64_t wp2{modmul_type::precompute(w2)};

    ASSERT_EQ(wp1, precompute_reference(w1, N));
    ASSERT_EQ(wp2, precompute_reference(w2, N));

    const std::uint64_t p1{modmul_type::multiply(t1, w1, wp1)};
    EXPECT_LT(p1, two_N);
    EXPECT_EQ(p1 % N, mul_mod(w1, t1, N));

    const std::uint64_t p12{
        modmul_type::multiply_extended(t1, t2, w1, wp1, w2, wp2)};
    EXPECT_LT(p12, two_N);
    EXPECT_EQ(p12 % N, (mul_mod(w1, t1, N) + mul_mod(w2, t2, N)) % N);

    const std::uint64_t sum{modmul_type::add_mod_2N(t1, t2)};
    EXPECT_LT(sum, two_N);
    EXPECT_EQ(sum % N, (t1 % N + t2 % N) % N);

    const std::uint64_t difference{modmul_type::subtract_mod_2N(t1, t2)};
    EXPECT_LT(difference, two_N);
    EXPECT_EQ(difference % N, (t1 % N + N - t2 % N) % N);

    const std::uint64_t reduced{modmul_type::reduce_mod_N(t1)};
    EXPECT_LT(reduced, N);
    EXPECT_EQ(reduced, t1 % N);
  }
}

#if defined(__AVX2__)

__m256i make_vector(const std::array<std::uint64_t, 4> &values) {
  return _mm256_set_epi64x(values[3], values[2], values[1], values[0]);
}

std::array<std::uint64_t, 4> get_lanes(const __m256i x) {
  alignas(32) std::uint64_t lanes[4];
  sventt::avx2::store(lanes, x);
  return {lanes[0], lanes[1], lanes[2], lanes[3]};
}

template <class modmul_type> void verify_avx2_modmul(const std::uint64_t seed) {
  using modulus_type = typename modmul_type::modulus_type;
  constexpr std::uint64_t N{modulus_type::get_modulus()};
  constexpr std::uint64_t two_N{N * 2};

  std::mt19937_64 rng{seed};
  constexpr std::array<std::uint64_t, 8> boundaries{0,     1, 2,     N - 2,
                                                    N - 1, N, N + 1, two_N - 1};

  for (std::uint64_t i{}; i < 1000; ++i) {
    std::array<std::uint64_t, 4> t1, t2, w1, w2;
    for (std::uint64_t lane{}; lane < 4; ++lane) {
      if (i < boundaries.size()) {
        const std::uint64_t index{(i + lane) % boundaries.size()};
        t1[lane] = boundaries[index];
        t2[lane] = boundaries[boundaries.size() - 1 - index];
        w1[lane] = boundaries[index] % N;
        w2[lane] = boundaries[boundaries.size() - 1 - index] % N;
      } else {
        t1[lane] = rng() % two_N;
        t2[lane] = rng() % two_N;
        w1[lane] = rng() % N;
        w2[lane] = rng() % N;
      }
    }

    const __m256i vt1{make_vector(t1)};
    const __m256i vt2{make_vector(t2)};
    const __m256i vw1{make_vector(w1)};
    const __m256i vw2{make_vector(w2)};
    const __m256i vwp1{modmul_type::precompute(vw1)};
    const __m256i vwp2{modmul_type::precompute(vw2)};

    const auto wp1{get_lanes(vwp1)};
    const auto wp2{get_lanes(vwp2)};
    for (std::uint64_t lane{}; lane < 4; ++lane) {
      ASSERT_EQ(wp1[lane], precompute_reference(w1[lane], N));
      ASSERT_EQ(wp2[lane], precompute_reference(w2[lane], N));
    }

    const auto p1{get_lanes(modmul_type::multiply(vt1, vw1, vwp1))};
    const auto p12{get_lanes(
        modmul_type::multiply_extended(vt1, vt2, vw1, vwp1, vw2, vwp2))};
    const auto sum{get_lanes(modmul_type::add_mod_2N(vt1, vt2))};
    const auto difference{get_lanes(modmul_type::subtract_mod_2N(vt1, vt2))};
    const auto reduced{get_lanes(modmul_type::reduce_mod_N(vt1))};

    for (std::uint64_t lane{}; lane < 4; ++lane) {
      EXPECT_LT(p1[lane], two_N);
      EXPECT_EQ(p1[lane] % N, mul_mod(w1[lane], t1[lane], N));

      EXPECT_LT(p12[lane], two_N);
      EXPECT_EQ(p12[lane] % N, (mul_mod(w1[lane], t1[lane], N) +
                                mul_mod(w2[lane], t2[lane], N)) %
                                   N);

      EXPECT_LT(sum[lane], two_N);
      EXPECT_EQ(sum[lane] % N, (t1[lane] % N + t2[lane] % N) % N);

      EXPECT_LT(difference[lane], two_N);
      EXPECT_EQ(difference[lane] % N, (t1[lane] % N + N - t2[lane] % N) % N);

      EXPECT_LT(reduced[lane], N);
      EXPECT_EQ(reduced[lane], t1[lane] % N);
    }
  }
}

#endif

constexpr std::uint64_t modulus_62{UINT64_C(0x3a00'0000'0000'0001)};
constexpr std::uint64_t modulus_60{UINT64_C(0x0c40'0000'0000'0001)};
constexpr std::uint64_t modulus_max62{UINT64_C(0x3fff'ffff'ffff'ffff)};

using modulus_62_type = sventt::Modulus<modulus_62, UINT64_C(3)>;
using modulus_60_type = sventt::Modulus<modulus_60, UINT64_C(5)>;
using modulus_max62_type = sventt::Modulus<modulus_max62, UINT64_C(3)>;

} // namespace

TEST(ExtendedHarvey64Scalar, Modulus62) {
  verify_scalar_modmul<sventt::ExtendedHarvey64Scalar<modulus_62_type>>(
      UINT64_C(1));
}

TEST(ExtendedHarvey64Scalar, Modulus60) {
  verify_scalar_modmul<sventt::ExtendedHarvey64Scalar<modulus_60_type>>(
      UINT64_C(2));
}

TEST(ExtendedHarvey64Scalar, MaxModulus62) {
  verify_scalar_modmul<sventt::ExtendedHarvey64Scalar<modulus_max62_type>>(
      UINT64_C(3));
}

TEST(ExtendedHarvey64Scalar, ExhaustiveSmallModulus) {
  using modulus_type = sventt::Modulus<17, 3>;
  using modmul_type = sventt::ExtendedHarvey64Scalar<modulus_type>;
  constexpr std::uint64_t N{17};
  constexpr std::uint64_t two_N{N * 2};

  for (std::uint64_t t1{}; t1 < two_N; ++t1) {
    for (std::uint64_t w1{}; w1 < N; ++w1) {
      const std::uint64_t wp1{modmul_type::precompute(w1)};
      const std::uint64_t p1{modmul_type::multiply(t1, w1, wp1)};
      ASSERT_LT(p1, two_N);
      ASSERT_EQ(p1 % N, mul_mod(w1, t1, N));
      for (std::uint64_t t2{}; t2 < two_N; ++t2) {
        for (std::uint64_t w2{}; w2 < N; ++w2) {
          const std::uint64_t wp2{modmul_type::precompute(w2)};
          const std::uint64_t p12{
              modmul_type::multiply_extended(t1, t2, w1, wp1, w2, wp2)};
          ASSERT_LT(p12, two_N);
          ASSERT_EQ(p12 % N, (mul_mod(w1, t1, N) + mul_mod(w2, t2, N)) % N);
        }
      }
    }
  }
}

TEST(ExtendedHarvey64Scalar, ExhaustiveRadixFourBounds) {
  using modulus_type = sventt::Modulus<5, 2>;
  using modmul_type = sventt::ExtendedHarvey64Scalar<modulus_type>;
  using kernel_type = sventt::IterativeNTT<
      modulus_type, 4,
      sventt::RadixFourExtendedHarveyScalarLayer<modmul_type, 4, 4, 4>>;
  using ntt_type = sventt::NTT<kernel_type>;
  constexpr std::uint64_t N{5};

  const ntt_type ntt{true, true, false};
  const NTTReference reference{4, N, 2};

  for (std::uint64_t x0{}; x0 < 2 * N; ++x0) {
    for (std::uint64_t x1{}; x1 < 2 * N; ++x1) {
      for (std::uint64_t x2{}; x2 < 2 * N; ++x2) {
        for (std::uint64_t x3{}; x3 < 2 * N; ++x3) {
          const std::array<std::uint64_t, 4> src{x0, x1, x2, x3};
          std::array<std::uint64_t, 4> expected{};
          std::array<std::uint64_t, 4> reduced_src{};
          std::array<std::uint64_t, 4> dst{};
          std::array<std::uint64_t, 4> recovered{};

          for (std::uint64_t i{}; i < 4; ++i) {
            reduced_src[i] = src[i] % N;
          }
          reference.compute_forward(expected.data(), reduced_src.data());
          ntt.compute_forward(dst.data(), src.data());
          for (std::uint64_t i{}; i < 4; ++i) {
            ASSERT_LT(dst[i], N);
            ASSERT_EQ(dst[i], expected[i]);
          }

          ntt.compute_inverse(recovered.data(), dst.data());
          for (std::uint64_t i{}; i < 4; ++i) {
            ASSERT_LT(recovered[i], N);
            ASSERT_EQ(recovered[i], reduced_src[i]);
          }
        }
      }
    }
  }
}

#if defined(__AVX2__)

TEST(ExtendedHarvey64AVX2, Modulus62) {
  verify_avx2_modmul<sventt::ExtendedHarvey64AVX2<modulus_62_type>>(
      UINT64_C(4));
}

TEST(ExtendedHarvey64AVX2, Modulus60) {
  verify_avx2_modmul<sventt::ExtendedHarvey64AVX2<modulus_60_type>>(
      UINT64_C(5));
}

TEST(ExtendedHarvey64AVX2, MaxModulus62) {
  verify_avx2_modmul<sventt::ExtendedHarvey64AVX2<modulus_max62_type>>(
      UINT64_C(6));
}

TEST(ExtendedHarvey64AVX2, ExhaustiveSmallModulus) {
  using modulus_type = sventt::Modulus<17, 3>;
  using modmul_type = sventt::ExtendedHarvey64AVX2<modulus_type>;
  constexpr std::uint64_t N{17};
  constexpr std::uint64_t two_N{N * 2};

  for (std::uint64_t t1{}; t1 < two_N; ++t1) {
    for (std::uint64_t t2{}; t2 < two_N; ++t2) {
      for (std::uint64_t w1{}; w1 < N; ++w1) {
        for (std::uint64_t w2{}; w2 < N; ++w2) {
          const __m256i vt1{_mm256_set1_epi64x(t1)};
          const __m256i vt2{_mm256_set1_epi64x(t2)};
          const __m256i vw1{_mm256_set1_epi64x(w1)};
          const __m256i vw2{_mm256_set1_epi64x(w2)};
          const __m256i vwp1{modmul_type::precompute(vw1)};
          const __m256i vwp2{modmul_type::precompute(vw2)};
          const auto p12{get_lanes(
              modmul_type::multiply_extended(vt1, vt2, vw1, vwp1, vw2, vwp2))};
          const auto p1{get_lanes(modmul_type::multiply(vt1, vw1, vwp1))};
          ASSERT_LT(p1[0], two_N);
          ASSERT_EQ(p1[0] % N, mul_mod(w1, t1, N));
          ASSERT_LT(p12[0], two_N);
          ASSERT_EQ(p12[0] % N, (mul_mod(w1, t1, N) + mul_mod(w2, t2, N)) % N);
        }
      }
    }
  }
}

#endif

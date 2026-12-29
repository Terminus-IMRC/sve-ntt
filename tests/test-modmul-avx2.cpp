// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2025 Yukimasa Sugizaki

#include <cstdint>
#include <random>
#include <type_traits>

#include <gtest/gtest.h>

#include <sventt/sventt.hpp>

namespace {

inline std::uint64_t add_mod(const std::uint64_t a, const std::uint64_t b,
                             const std::uint64_t N) {
  return (static_cast<unsigned __int128>(a) + b) % N;
}

inline std::uint64_t sub_mod(const std::uint64_t a, const std::uint64_t b,
                             const std::uint64_t N) {
  return (a >= b) ? (a - b) : (a + N - b);
}

inline std::uint64_t mul_mod(const std::uint64_t a, const std::uint64_t b,
                             const std::uint64_t N) {
  return static_cast<unsigned __int128>(a) * b % N;
}

inline std::uint64_t lane0(const __m256i x) {
  alignas(32) std::uint64_t values[4];
  sventt::avx2::store(values, x);
  return values[0];
}

template <class modmul_type, bool is_montgomery>
void verify_modmul(const std::uint64_t N, const std::uint64_t seed) {
  using modulus_type = typename modmul_type::modulus_type;
  static_assert(
      std::is_same_v<modulus_type,
                     sventt::Modulus<modulus_type::get_modulus(), 3>>);

  std::mt19937_64 rng{seed};

  for (std::uint64_t i{}; i < UINT64_C(2000); ++i) {
    const std::uint64_t a{rng() % N};
    const std::uint64_t b{rng() % N};
    const std::uint64_t w{rng() % N};
    const std::uint64_t w1{rng() % N};

    const std::uint64_t a_rep{is_montgomery ? modmul_type::to_montgomery(a)
                                            : a};
    const std::uint64_t b_rep{is_montgomery ? modmul_type::to_montgomery(b)
                                            : b};
    const std::uint64_t w_rep{is_montgomery ? modmul_type::to_montgomery(w)
                                            : w};
    const std::uint64_t w1_rep{is_montgomery ? modmul_type::to_montgomery(w1)
                                             : w1};

    const __m256i va{sventt::avx2::set1(a_rep)};
    const __m256i vb{sventt::avx2::set1(b_rep)};
    const __m256i vw{sventt::avx2::set1(w_rep)};
    const __m256i vw1{sventt::avx2::set1(w1_rep)};

    if constexpr (is_montgomery) {
      EXPECT_EQ(modmul_type::from_montgomery(a_rep), a);
      EXPECT_EQ(lane0(modmul_type::from_montgomery(va)), a);
    }
    const std::uint64_t wp{modmul_type::precompute(w_rep)};
    const __m256i vwp{modmul_type::precompute(vw)};
    const __m256i vw1p{modmul_type::precompute(vw1)};
    EXPECT_EQ(lane0(vwp), wp);
    EXPECT_EQ(lane0(vw1p), modmul_type::precompute(w1_rep));
    EXPECT_EQ(modmul_type::reconstruct(wp), w_rep);
    EXPECT_EQ(lane0(modmul_type::reconstruct(vwp)), w_rep);
    EXPECT_EQ(modmul_type::reconstruct(modmul_type::precompute(UINT64_C(0))),
              UINT64_C(0));
    EXPECT_EQ(lane0(modmul_type::reconstruct(
                  modmul_type::precompute(sventt::avx2::set1(UINT64_C(0))))),
              UINT64_C(0));

    const std::uint64_t expected_rep{
        is_montgomery ? modmul_type::to_montgomery(mul_mod(a, b, N))
                      : mul_mod(a, b, N)};
    EXPECT_EQ(lane0(modmul_type::multiply_normalize(va, vb)), expected_rep);
    EXPECT_EQ(lane0(modmul_type::multiply(va, vb)) % N, expected_rep);

    const std::uint64_t expected_add{
        is_montgomery ? modmul_type::to_montgomery(add_mod(a, b, N))
                      : add_mod(a, b, N)};
    const std::uint64_t expected_sub{
        is_montgomery ? modmul_type::to_montgomery(sub_mod(a, b, N))
                      : sub_mod(a, b, N)};
    EXPECT_EQ(lane0(modmul_type::add(va, vb)), expected_add);
    EXPECT_EQ(lane0(modmul_type::subtract(va, vb)), expected_sub);

    {
      __m256i x0{va}, x1{vb};
      modmul_type::butterfly_forward(x0, x1);
      EXPECT_EQ(lane0(x0), expected_add);
      EXPECT_EQ(lane0(x1), expected_sub);
    }

    {
      __m256i x0{va}, x1{vb};
      modmul_type::butterfly_forward(x0, x1, vw, vwp);
      const std::uint64_t expected_mul{
          is_montgomery
              ? modmul_type::to_montgomery(mul_mod(sub_mod(a, b, N), w, N))
              : mul_mod(sub_mod(a, b, N), w, N)};
      EXPECT_EQ(lane0(x0), expected_add);
      EXPECT_EQ(lane0(x1), expected_mul);
    }

    {
      __m256i x0{va}, x1{vb};
      modmul_type::butterfly_inverse(x0, x1, vw, vwp);
      const std::uint64_t bw{mul_mod(b, w, N)};
      const std::uint64_t expected0{
          is_montgomery ? modmul_type::to_montgomery(add_mod(a, bw, N))
                        : add_mod(a, bw, N)};
      const std::uint64_t expected1{
          is_montgomery ? modmul_type::to_montgomery(sub_mod(a, bw, N))
                        : sub_mod(a, bw, N)};
      EXPECT_EQ(lane0(x0), expected0);
      EXPECT_EQ(lane0(x1), expected1);
    }

    {
      __m256i x0{va}, x1{vb};
      modmul_type::butterfly_forward(x0, x1, vw, vwp, vw1, vw1p);
      const std::uint64_t expected0{
          is_montgomery
              ? modmul_type::to_montgomery(mul_mod(add_mod(a, b, N), w, N))
              : mul_mod(add_mod(a, b, N), w, N)};
      const std::uint64_t expected1{
          is_montgomery
              ? modmul_type::to_montgomery(mul_mod(sub_mod(a, b, N), w1, N))
              : mul_mod(sub_mod(a, b, N), w1, N)};
      EXPECT_EQ(lane0(x0), expected0);
      EXPECT_EQ(lane0(x1), expected1);
    }
  }
}

constexpr std::uint64_t modulus_62{UINT64_C(0x3a00'0000'0000'0001)};
constexpr std::uint64_t modulus_62_non_friendly{
    UINT64_C(0x3a00'0000'0000'0019)};
constexpr std::uint64_t modulus_63{UINT64_C(0x7fff'ffff'ffff'ffe9)};
constexpr std::uint64_t modulus_63_low_one{UINT64_C(0x7fff'fff9'0000'0001)};
constexpr std::uint64_t modulus_64{UINT64_C(0xffff'fc6e'8000'0001)};

using modulus_62_type = sventt::Modulus<modulus_62, 3>;
using modulus_62_non_friendly_type =
    sventt::Modulus<modulus_62_non_friendly, 3>;
using modulus_63_type = sventt::Modulus<modulus_63, 3>;
using modulus_63_low_one_type = sventt::Modulus<modulus_63_low_one, 3>;
using modulus_64_type = sventt::Modulus<modulus_64, 3>;

} // namespace

TEST(PAdic64AVX2, Modulus62) {
  verify_modmul<sventt::PAdic64AVX2<modulus_62_type>, true>(modulus_62,
                                                            UINT64_C(1));
}

TEST(PAdic64AVX2, Modulus62NonFriendly) {
  verify_modmul<sventt::PAdic64AVX2<modulus_62_non_friendly_type>, true>(
      modulus_62_non_friendly, UINT64_C(2));
}

TEST(PAdic64AVX2, Modulus63LowWordOne) {
  verify_modmul<sventt::PAdic64AVX2<modulus_63_low_one_type>, true>(
      modulus_63_low_one, UINT64_C(2));
}

TEST(PAdic64AVX2, Modulus64) {
  verify_modmul<sventt::PAdic64AVX2<modulus_64_type>, true>(modulus_64,
                                                            UINT64_C(2));
}

TEST(FixedPoint64AVX2, Modulus62) {
  verify_modmul<sventt::FixedPoint64AVX2<modulus_62_type>, false>(modulus_62,
                                                                  UINT64_C(3));
}

TEST(FixedPoint64AVX2, Modulus63) {
  verify_modmul<sventt::FixedPoint64AVX2<modulus_63_type>, false>(modulus_63,
                                                                  UINT64_C(4));
}

TEST(MontgomeryFriendlyPAdic64AVX2, Modulus62) {
  verify_modmul<sventt::MontgomeryFriendlyPAdic64AVX2<modulus_62_type>, true>(
      modulus_62, UINT64_C(7));
}

TEST(MontgomeryFriendlyPAdic64AVX2, Modulus63) {
  verify_modmul<sventt::MontgomeryFriendlyPAdic64AVX2<modulus_63_low_one_type>,
                true>(modulus_63_low_one, UINT64_C(8));
}

TEST(MontgomeryFriendlyPAdicInterleave64AVX2, Modulus62) {
  verify_modmul<
      sventt::MontgomeryFriendlyPAdicInterleave64AVX2<modulus_62_type>, true>(
      modulus_62, 5);
}

TEST(MontgomeryFriendlyPAdicInterleave64AVX2, Modulus63) {
  verify_modmul<
      sventt::MontgomeryFriendlyPAdicInterleave64AVX2<modulus_63_low_one_type>,
      true>(modulus_63_low_one, 6);
}

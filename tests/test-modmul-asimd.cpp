// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2025 Yukimasa Sugizaki

#include <array>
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

inline std::array<std::uint64_t, 2> lanes(const uint64x2_t x) {
  alignas(16) std::array<std::uint64_t, 2> values;
  sventt::asimd::store(values.data(), x);
  return values;
}

inline std::array<std::uint64_t, 2> broadcast(const std::uint64_t x) {
  return {x, x};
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

    const uint64x2_t va{sventt::asimd::set1(a_rep)};
    const uint64x2_t vb{sventt::asimd::set1(b_rep)};
    const uint64x2_t vw{sventt::asimd::set1(w_rep)};
    const uint64x2_t vw1{sventt::asimd::set1(w1_rep)};

    if constexpr (is_montgomery) {
      EXPECT_EQ(modmul_type::from_montgomery(a_rep), a);
      EXPECT_EQ(lanes(modmul_type::from_montgomery(va)), broadcast(a));
    }
    const std::uint64_t wp{modmul_type::precompute(w_rep)};
    const uint64x2_t vwp{modmul_type::precompute(vw)};
    const uint64x2_t vw1p{modmul_type::precompute(vw1)};
    EXPECT_EQ(lanes(vwp), broadcast(wp));
    EXPECT_EQ(lanes(vw1p), broadcast(modmul_type::precompute(w1_rep)));
    EXPECT_EQ(modmul_type::reconstruct(wp), w_rep);
    EXPECT_EQ(lanes(modmul_type::reconstruct(vwp)), broadcast(w_rep));
    EXPECT_EQ(modmul_type::reconstruct(modmul_type::precompute(UINT64_C(0))),
              UINT64_C(0));
    EXPECT_EQ(lanes(modmul_type::reconstruct(
                  modmul_type::precompute(sventt::asimd::set1(UINT64_C(0))))),
              broadcast(UINT64_C(0)));

    const std::uint64_t expected_rep{
        is_montgomery ? modmul_type::to_montgomery(mul_mod(a, b, N))
                      : mul_mod(a, b, N)};
    EXPECT_EQ(lanes(modmul_type::multiply_normalize(va, vb)),
              broadcast(expected_rep));
    const auto product{lanes(modmul_type::multiply(va, vb))};
    EXPECT_EQ(product[0] % N, expected_rep);
    EXPECT_EQ(product[1] % N, expected_rep);

    const std::uint64_t expected_add{
        is_montgomery ? modmul_type::to_montgomery(add_mod(a, b, N))
                      : add_mod(a, b, N)};
    const std::uint64_t expected_sub{
        is_montgomery ? modmul_type::to_montgomery(sub_mod(a, b, N))
                      : sub_mod(a, b, N)};
    EXPECT_EQ(lanes(modmul_type::add(va, vb)), broadcast(expected_add));
    EXPECT_EQ(lanes(modmul_type::subtract(va, vb)), broadcast(expected_sub));

    {
      uint64x2_t x0{va}, x1{vb};
      modmul_type::butterfly_forward(x0, x1);
      EXPECT_EQ(lanes(x0), broadcast(expected_add));
      EXPECT_EQ(lanes(x1), broadcast(expected_sub));
    }

    {
      uint64x2_t x0{va}, x1{vb};
      modmul_type::butterfly_forward(x0, x1, vw, vwp);
      const std::uint64_t expected_mul{
          is_montgomery
              ? modmul_type::to_montgomery(mul_mod(sub_mod(a, b, N), w, N))
              : mul_mod(sub_mod(a, b, N), w, N)};
      EXPECT_EQ(lanes(x0), broadcast(expected_add));
      EXPECT_EQ(lanes(x1), broadcast(expected_mul));
    }

    {
      uint64x2_t x0{va}, x1{vb};
      modmul_type::butterfly_inverse(x0, x1, vw, vwp);
      const std::uint64_t bw{mul_mod(b, w, N)};
      const std::uint64_t expected0{
          is_montgomery ? modmul_type::to_montgomery(add_mod(a, bw, N))
                        : add_mod(a, bw, N)};
      const std::uint64_t expected1{
          is_montgomery ? modmul_type::to_montgomery(sub_mod(a, bw, N))
                        : sub_mod(a, bw, N)};
      EXPECT_EQ(lanes(x0), broadcast(expected0));
      EXPECT_EQ(lanes(x1), broadcast(expected1));
    }

    {
      uint64x2_t x0{va}, x1{vb};
      modmul_type::butterfly_forward(x0, x1, vw, vwp, vw1, vw1p);
      const std::uint64_t expected0{
          is_montgomery
              ? modmul_type::to_montgomery(mul_mod(add_mod(a, b, N), w, N))
              : mul_mod(add_mod(a, b, N), w, N)};
      const std::uint64_t expected1{
          is_montgomery
              ? modmul_type::to_montgomery(mul_mod(sub_mod(a, b, N), w1, N))
              : mul_mod(sub_mod(a, b, N), w1, N)};
      EXPECT_EQ(lanes(x0), broadcast(expected0));
      EXPECT_EQ(lanes(x1), broadcast(expected1));
    }
  }
}

constexpr std::uint64_t modulus_62{UINT64_C(0x3a00'0000'0000'0001)};
constexpr std::uint64_t modulus_63{UINT64_C(0x7fff'ffff'ffff'ffe9)};
constexpr std::uint64_t modulus_64{UINT64_C(0xffff'fc6e'8000'0001)};

using modulus_62_type = sventt::Modulus<modulus_62, 3>;
using modulus_63_type = sventt::Modulus<modulus_63, 3>;
using modulus_64_type = sventt::Modulus<modulus_64, 3>;

} // namespace

TEST(ASIMD, MultiplyHelpers) {
  const std::array<std::uint64_t, 8> values{UINT64_C(0),
                                            UINT64_C(1),
                                            UINT64_C(0xffff'ffff),
                                            UINT64_C(0x1'0000'0000),
                                            UINT64_C(0xffff'ffff'ffff'ffff),
                                            UINT64_C(0x8000'0000'0000'0000),
                                            UINT64_C(0x7fff'ffff'ffff'ffff),
                                            UINT64_C(0x1234'5678'9abc'def0)};

  for (const std::uint64_t a : values) {
    for (const std::uint64_t b : values) {
      const unsigned __int128 product{static_cast<unsigned __int128>(a) * b};
      const uint64x2_t va{sventt::asimd::set1(a)};
      const uint64x2_t vb{sventt::asimd::set1(b)};
      EXPECT_EQ(lanes(sventt::asimd::mullo_epu64(va, vb)), broadcast(product));
      EXPECT_EQ(lanes(sventt::asimd::mulhi_epu64(va, vb)),
                broadcast(product >> 64));
    }
  }

  std::mt19937_64 rng{UINT64_C(42)};
  for (std::uint64_t i{}; i < UINT64_C(10000); ++i) {
    const std::uint64_t a0{rng()}, a1{rng()};
    const std::uint64_t b0{rng()}, b1{rng()};
    alignas(16) const std::array<std::uint64_t, 2> a_values{a0, a1};
    alignas(16) const std::array<std::uint64_t, 2> b_values{b0, b1};
    const uint64x2_t va{sventt::asimd::load(a_values.data())};
    const uint64x2_t vb{sventt::asimd::load(b_values.data())};
    const unsigned __int128 product0{static_cast<unsigned __int128>(a0) * b0};
    const unsigned __int128 product1{static_cast<unsigned __int128>(a1) * b1};
    EXPECT_EQ(
        lanes(sventt::asimd::mullo_epu64(va, vb)),
        (std::array<std::uint64_t, 2>{static_cast<std::uint64_t>(product0),
                                      static_cast<std::uint64_t>(product1)}));
    EXPECT_EQ(lanes(sventt::asimd::mulhi_epu64(va, vb)),
              (std::array<std::uint64_t, 2>{
                  static_cast<std::uint64_t>(product0 >> 64),
                  static_cast<std::uint64_t>(product1 >> 64)}));
  }
}

TEST(PAdic64ASIMD, Modulus62) {
  verify_modmul<sventt::PAdic64ASIMD<modulus_62_type>, true>(modulus_62,
                                                             UINT64_C(1));
}

TEST(PAdic64ASIMD, Modulus64) {
  verify_modmul<sventt::PAdic64ASIMD<modulus_64_type>, true>(modulus_64,
                                                             UINT64_C(2));
}

TEST(FixedPoint64ASIMD, Modulus62) {
  verify_modmul<sventt::FixedPoint64ASIMD<modulus_62_type>, false>(modulus_62,
                                                                   UINT64_C(3));
}

TEST(FixedPoint64ASIMD, Modulus63) {
  verify_modmul<sventt::FixedPoint64ASIMD<modulus_63_type>, false>(modulus_63,
                                                                   UINT64_C(4));
}

TEST(PAdicInterleave64ASIMD, Modulus62) {
  verify_modmul<sventt::PAdicInterleave64ASIMD<modulus_62_type>, true>(
      modulus_62, UINT64_C(5));
}

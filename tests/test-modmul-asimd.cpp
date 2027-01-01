// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2025 Yukimasa Sugizaki

#include <algorithm>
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

using lanes_array = std::array<std::uint64_t, 2>;

inline lanes_array extract_lanes(const uint64x2_t x) {
  lanes_array values;
  sventt::asimd::store(values.data(), x);
  return values;
}

inline uint64x2_t load_lanes(const lanes_array &values) {
  return sventt::asimd::load(values.data());
}

template <class modmul_type, bool is_montgomery>
void verify_modmul(const std::uint64_t N, const std::uint64_t seed) {
  using modulus_type = typename modmul_type::modulus_type;
  static_assert(
      std::is_same_v<modulus_type,
                     sventt::Modulus::Layer<sventt::Modulus::ModulusValue<
                                                modulus_type::get_modulus()> +
                                            sventt::Modulus::Generator<3>>>);

  std::default_random_engine rng{seed};
  std::uniform_int_distribution<std::uint64_t> dist{UINT64_C(0), N - 1};

  for (std::uint64_t i{}; i < UINT64_C(1000); ++i) {
    lanes_array a, b, w, w1;
    std::ranges::generate(a, [&rng, &dist] { return dist(rng); });
    std::ranges::generate(b, [&rng, &dist] { return dist(rng); });
    std::ranges::generate(w, [&rng, &dist] { return dist(rng); });
    std::ranges::generate(w1, [&rng, &dist] { return dist(rng); });

    lanes_array a_rep, b_rep, w_rep, w1_rep;
    for (std::uint64_t lane{}; lane < 2; ++lane) {
      if constexpr (is_montgomery) {
        a_rep[lane] = modmul_type::to_montgomery(a[lane]);
        b_rep[lane] = modmul_type::to_montgomery(b[lane]);
        w_rep[lane] = modmul_type::to_montgomery(w[lane]);
        w1_rep[lane] = modmul_type::to_montgomery(w1[lane]);
      } else {
        a_rep[lane] = a[lane];
        b_rep[lane] = b[lane];
        w_rep[lane] = w[lane];
        w1_rep[lane] = w1[lane];
      }
    }

    const uint64x2_t va{load_lanes(a_rep)};
    const uint64x2_t vb{load_lanes(b_rep)};
    const uint64x2_t vw{load_lanes(w_rep)};
    const uint64x2_t vw1{load_lanes(w1_rep)};

    if constexpr (is_montgomery) {
      for (std::uint64_t lane{}; lane < 2; ++lane) {
        EXPECT_EQ(modmul_type::from_montgomery(a_rep[lane]), a[lane]);
        EXPECT_EQ(modmul_type::to_montgomery(a[lane]), a_rep[lane]);
      }
      EXPECT_EQ(extract_lanes(modmul_type::from_montgomery(va)), a);
      EXPECT_EQ(extract_lanes(modmul_type::to_montgomery(load_lanes(a))),
                a_rep);
    } else {
      EXPECT_EQ(extract_lanes(modmul_type::from_montgomery(va)), a);
      EXPECT_EQ(extract_lanes(modmul_type::to_montgomery(load_lanes(a))),
                a_rep);
    }
    const std::uint64_t wp{modmul_type::precompute(w_rep[0])};
    const uint64x2_t vwp{modmul_type::precompute(vw)};
    const uint64x2_t vbp{modmul_type::precompute(vb)};
    const uint64x2_t vw1p{modmul_type::precompute(vw1)};
    const auto wp_lanes{extract_lanes(vwp)};
    const auto w1p_lanes{extract_lanes(vw1p)};
    for (std::uint64_t lane{}; lane < 2; ++lane) {
      EXPECT_EQ(wp_lanes[lane], modmul_type::precompute(w_rep[lane]));
      EXPECT_EQ(w1p_lanes[lane], modmul_type::precompute(w1_rep[lane]));
    }
    const lanes_array zero_lanes{};
    EXPECT_EQ(modmul_type::reconstruct(wp), w_rep[0]);
    EXPECT_EQ(extract_lanes(modmul_type::reconstruct(vwp)), w_rep);
    EXPECT_EQ(modmul_type::reconstruct(modmul_type::precompute(UINT64_C(0))),
              UINT64_C(0));
    EXPECT_EQ(extract_lanes(modmul_type::reconstruct(
                  modmul_type::precompute(sventt::asimd::set1(UINT64_C(0))))),
              zero_lanes);

    const auto check_lanes = [&](const uint64x2_t actual,
                                 const lanes_array &expected,
                                 const bool reduce_mod_n = false) {
      const auto actual_lanes{extract_lanes(actual)};
      for (std::uint64_t lane{}; lane < 2; ++lane) {
        EXPECT_EQ(reduce_mod_n ? actual_lanes[lane] % N : actual_lanes[lane],
                  expected[lane]);
      }
    };

    lanes_array mul_expected, add_expected, sub_expected;
    for (std::uint64_t lane{}; lane < 2; ++lane) {
      const std::uint64_t expected{
          is_montgomery
              ? modmul_type::to_montgomery(mul_mod(a[lane], b[lane], N))
              : mul_mod(a[lane], b[lane], N)};
      mul_expected[lane] = expected;
      add_expected[lane] =
          is_montgomery
              ? modmul_type::to_montgomery(add_mod(a[lane], b[lane], N))
              : add_mod(a[lane], b[lane], N);
      sub_expected[lane] =
          is_montgomery
              ? modmul_type::to_montgomery(sub_mod(a[lane], b[lane], N))
              : sub_mod(a[lane], b[lane], N);
    }
    check_lanes(modmul_type::multiply_normalize(va, vb), mul_expected);
    check_lanes(modmul_type::multiply(va, vb), mul_expected, true);
    check_lanes(modmul_type::multiply(va, vb, vbp), mul_expected, true);
    check_lanes(modmul_type::multiply_normalize(va, vb, vbp), mul_expected);
    check_lanes(modmul_type::add(va, vb), add_expected);
    check_lanes(modmul_type::subtract(va, vb), sub_expected);

    {
      uint64x2_t x0{va}, x1{vb};
      modmul_type::butterfly_forward(x0, x1);
      check_lanes(x0, add_expected);
      check_lanes(x1, sub_expected);
    }

    {
      uint64x2_t x0{va}, x1{vb};
      modmul_type::butterfly_forward(x0, x1, vw, vwp);
      lanes_array expected1;
      for (std::uint64_t lane{}; lane < 2; ++lane) {
        const std::uint64_t product{
            mul_mod(sub_mod(a[lane], b[lane], N), w[lane], N)};
        expected1[lane] =
            is_montgomery ? modmul_type::to_montgomery(product) : product;
      }
      check_lanes(x0, add_expected);
      check_lanes(x1, expected1);
    }

    {
      uint64x2_t x0{va}, x1{vb};
      modmul_type::butterfly_forward(x0, x1, vw, vwp, vw1, vw1p);
      lanes_array expected0, expected1;
      for (std::uint64_t lane{}; lane < 2; ++lane) {
        const std::uint64_t p0{
            mul_mod(add_mod(a[lane], b[lane], N), w[lane], N)};
        const std::uint64_t p1{
            mul_mod(sub_mod(a[lane], b[lane], N), w1[lane], N)};
        expected0[lane] = is_montgomery ? modmul_type::to_montgomery(p0) : p0;
        expected1[lane] = is_montgomery ? modmul_type::to_montgomery(p1) : p1;
      }
      check_lanes(x0, expected0);
      check_lanes(x1, expected1);
    }

    {
      uint64x2_t x0{va}, x1{vb};
      modmul_type::butterfly_inverse(x0, x1, vw, vwp);
      lanes_array expected0, expected1;
      for (std::uint64_t lane{}; lane < 2; ++lane) {
        const std::uint64_t bw{mul_mod(b[lane], w[lane], N)};
        const std::uint64_t p0{add_mod(a[lane], bw, N)};
        const std::uint64_t p1{sub_mod(a[lane], bw, N)};
        expected0[lane] = is_montgomery ? modmul_type::to_montgomery(p0) : p0;
        expected1[lane] = is_montgomery ? modmul_type::to_montgomery(p1) : p1;
      }
      check_lanes(x0, expected0);
      check_lanes(x1, expected1);
    }
  }
}

constexpr std::uint64_t modulus_62{UINT64_C(0x3a00'0000'0000'0001)};
constexpr std::uint64_t modulus_62_non_friendly{
    UINT64_C(0x3a00'0000'0000'0019)};
constexpr std::uint64_t modulus_63{UINT64_C(0x7fff'ffff'ffff'ffe9)};
constexpr std::uint64_t modulus_63_low_one{UINT64_C(0x7fff'fff9'0000'0001)};
constexpr std::uint64_t modulus_64{UINT64_C(0xffff'fc6e'8000'0001)};

using modulus_62_type =
    sventt::Modulus::Layer<sventt::Modulus::ModulusValue<modulus_62> +
                           sventt::Modulus::Generator<3>>;
using modulus_62_non_friendly_type = sventt::Modulus::Layer<
    sventt::Modulus::ModulusValue<modulus_62_non_friendly> +
    sventt::Modulus::Generator<3>>;
using modulus_63_type =
    sventt::Modulus::Layer<sventt::Modulus::ModulusValue<modulus_63> +
                           sventt::Modulus::Generator<3>>;
using modulus_63_low_one_type =
    sventt::Modulus::Layer<sventt::Modulus::ModulusValue<modulus_63_low_one> +
                           sventt::Modulus::Generator<3>>;
using modulus_64_type =
    sventt::Modulus::Layer<sventt::Modulus::ModulusValue<modulus_64> +
                           sventt::Modulus::Generator<3>>;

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
      EXPECT_EQ(extract_lanes(sventt::asimd::mullo_epu64(va, vb)),
                (lanes_array{static_cast<std::uint64_t>(product),
                             static_cast<std::uint64_t>(product)}));
      EXPECT_EQ(extract_lanes(sventt::asimd::mulhi_epu64(va, vb)),
                (lanes_array{static_cast<std::uint64_t>(product >> 64),
                             static_cast<std::uint64_t>(product >> 64)}));
    }
  }

  std::default_random_engine rng{42};
  std::uniform_int_distribution<std::uint64_t> dist{UINT64_C(0), UINT64_MAX};
  for (std::uint64_t i{}; i < UINT64_C(10000); ++i) {
    const std::uint64_t a0{dist(rng)}, a1{dist(rng)};
    const std::uint64_t b0{dist(rng)}, b1{dist(rng)};
    const lanes_array a_values{a0, a1};
    const lanes_array b_values{b0, b1};
    const uint64x2_t va{load_lanes(a_values)};
    const uint64x2_t vb{load_lanes(b_values)};
    const unsigned __int128 product0{static_cast<unsigned __int128>(a0) * b0};
    const unsigned __int128 product1{static_cast<unsigned __int128>(a1) * b1};
    EXPECT_EQ(extract_lanes(sventt::asimd::mullo_epu64(va, vb)),
              (lanes_array{static_cast<std::uint64_t>(product0),
                           static_cast<std::uint64_t>(product1)}));
    EXPECT_EQ(extract_lanes(sventt::asimd::mulhi_epu64(va, vb)),
              (lanes_array{static_cast<std::uint64_t>(product0 >> 64),
                           static_cast<std::uint64_t>(product1 >> 64)}));
  }
}

TEST(PAdic64ASIMD, Modulus62) {
  verify_modmul<sventt::PAdic64ASIMD<modulus_62_type>, true>(modulus_62,
                                                             UINT64_C(1));
}

TEST(PAdic64ASIMD, Modulus62NonFriendly) {
  verify_modmul<sventt::PAdic64ASIMD<modulus_62_non_friendly_type>, true>(
      modulus_62_non_friendly, UINT64_C(2));
}

TEST(PAdic64ASIMD, Modulus63LowWordOne) {
  verify_modmul<sventt::PAdic64ASIMD<modulus_63_low_one_type>, true>(
      modulus_63_low_one, UINT64_C(3));
}

TEST(PAdic64ASIMD, Modulus64) {
  verify_modmul<sventt::PAdic64ASIMD<modulus_64_type>, true>(modulus_64,
                                                             UINT64_C(4));
}

TEST(FixedPoint64ASIMD, Modulus62) {
  verify_modmul<sventt::FixedPoint64ASIMD<modulus_62_type>, false>(modulus_62,
                                                                   UINT64_C(5));
}

TEST(FixedPoint64ASIMD, Modulus63) {
  verify_modmul<sventt::FixedPoint64ASIMD<modulus_63_type>, false>(modulus_63,
                                                                   UINT64_C(6));
}

TEST(FixedPoint64ASIMD, Modulus63LowWordOne) {
  verify_modmul<sventt::FixedPoint64ASIMD<modulus_63_low_one_type>, false>(
      modulus_63_low_one, UINT64_C(7));
}

TEST(PAdicInterleave64ASIMD, Modulus62) {
  verify_modmul<sventt::PAdicInterleave64ASIMD<modulus_62_type>, true>(
      modulus_62, UINT64_C(8));
}

TEST(PAdicInterleave64ASIMD, Modulus63LowWordOne) {
  verify_modmul<sventt::PAdicInterleave64ASIMD<modulus_63_low_one_type>, true>(
      modulus_63_low_one, UINT64_C(9));
}

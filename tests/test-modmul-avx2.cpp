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

inline std::array<std::uint64_t, 4> extract_lanes(const __m256i x) {
  alignas(32) std::array<std::uint64_t, 4> values;
  sventt::avx2::store(values.data(), x);
  return values;
}

inline std::uint64_t lane0(const __m256i x) { return extract_lanes(x)[0]; }

template <class modmul_type, bool is_montgomery>
void verify_modmul_lanes(const std::uint64_t N, const std::uint64_t seed) {
  std::default_random_engine rng{seed};
  std::uniform_int_distribution<std::uint64_t> dist{UINT64_C(0), N - 1};

  for (std::uint64_t i{}; i < UINT64_C(500); ++i) {
    std::array<std::uint64_t, 4> a, b, w, w1;
    std::ranges::generate(a, [&rng, &dist] { return dist(rng); });
    std::ranges::generate(b, [&rng, &dist] { return dist(rng); });
    std::ranges::generate(w, [&rng, &dist] { return dist(rng); });
    std::ranges::generate(w1, [&rng, &dist] { return dist(rng); });

    std::array<std::uint64_t, 4> a_rep, b_rep, w_rep, w1_rep;
    for (std::uint64_t lane{}; lane < 4; ++lane) {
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

    const __m256i va{sventt::avx2::load(a_rep.data())};
    const __m256i vb{sventt::avx2::load(b_rep.data())};
    const __m256i vw{sventt::avx2::load(w_rep.data())};
    const __m256i vw1{sventt::avx2::load(w1_rep.data())};
    const __m256i vwp{modmul_type::precompute(vw)};
    const __m256i vw1p{modmul_type::precompute(vw1)};

    if constexpr (is_montgomery) {
      EXPECT_EQ(extract_lanes(modmul_type::from_montgomery(va)), a);
    }
    const auto wp_lanes{extract_lanes(vwp)};
    const auto w1p_lanes{extract_lanes(vw1p)};
    for (std::uint64_t lane{}; lane < 4; ++lane) {
      EXPECT_EQ(wp_lanes[lane], modmul_type::precompute(w_rep[lane]));
      EXPECT_EQ(w1p_lanes[lane], modmul_type::precompute(w1_rep[lane]));
    }

    const auto check_lanes = [&](const __m256i actual,
                                 const std::array<std::uint64_t, 4> &expected,
                                 const bool reduce_mod_n = false) {
      const auto actual_lanes{extract_lanes(actual)};
      for (std::uint64_t lane{}; lane < 4; ++lane) {
        EXPECT_EQ(reduce_mod_n ? actual_lanes[lane] % N : actual_lanes[lane],
                  expected[lane]);
      }
    };

    std::array<std::uint64_t, 4> mul_expected, add_expected, sub_expected;
    for (std::uint64_t lane{}; lane < 4; ++lane) {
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
    check_lanes(modmul_type::add(va, vb), add_expected);
    check_lanes(modmul_type::subtract(va, vb), sub_expected);

    {
      __m256i x0{va}, x1{vb};
      modmul_type::butterfly_forward(x0, x1);
      check_lanes(x0, add_expected);
      check_lanes(x1, sub_expected);
    }

    {
      __m256i x0{va}, x1{vb};
      modmul_type::butterfly_forward(x0, x1, vw, vwp);
      std::array<std::uint64_t, 4> expected1;
      for (std::uint64_t lane{}; lane < 4; ++lane) {
        const std::uint64_t product{
            mul_mod(sub_mod(a[lane], b[lane], N), w[lane], N)};
        expected1[lane] =
            is_montgomery ? modmul_type::to_montgomery(product) : product;
      }
      check_lanes(x0, add_expected);
      check_lanes(x1, expected1);
    }

    {
      __m256i x0{va}, x1{vb};
      modmul_type::butterfly_forward(x0, x1, vw, vwp, vw1, vw1p);
      std::array<std::uint64_t, 4> expected0, expected1;
      for (std::uint64_t lane{}; lane < 4; ++lane) {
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
      __m256i x0{va}, x1{vb};
      modmul_type::butterfly_inverse(x0, x1, vw, vwp);
      std::array<std::uint64_t, 4> expected0, expected1;
      for (std::uint64_t lane{}; lane < 4; ++lane) {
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

  for (std::uint64_t i{}; i < UINT64_C(2000); ++i) {
    const std::uint64_t a{dist(rng)};
    const std::uint64_t b{dist(rng)};
    const std::uint64_t w{dist(rng)};
    const std::uint64_t w1{dist(rng)};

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
    const __m256i va_normal{sventt::avx2::set1(a)};
    const __m256i va_montgomery{modmul_type::to_montgomery(va_normal)};
    EXPECT_EQ(lane0(va_montgomery), a_rep);
    EXPECT_EQ(lane0(modmul_type::from_montgomery(va_montgomery)) % N, a);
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

  verify_modmul_lanes<modmul_type, is_montgomery>(N, seed + UINT64_C(1000003));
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

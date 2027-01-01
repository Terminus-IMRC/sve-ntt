// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2026 Yukimasa Sugizaki

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <random>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>

#include <immintrin.h>

#include <sventt/sventt.hpp>

#include "ntt-reference.hpp"

namespace {

using lanes_array = std::array<std::uint64_t, 8>;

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

inline lanes_array extract_lanes(const __m512i x) {
  lanes_array values;
  sventt::avx512::store(values.data(), x);
  return values;
}

inline __m512i load_lanes(const lanes_array &values) {
  return sventt::avx512::load(values.data());
}

constexpr std::uint64_t modulus_48{UINT64_C(0x0000'ffff'ffff'c001)};
constexpr std::uint64_t modulus_49{UINT64_C(0x0001'ffff'ffff'9001)};
constexpr std::uint64_t modulus_50{UINT64_C(0x0003'ffff'ffff'c001)};
constexpr std::uint64_t modulus_51{UINT64_C(0x0007'ffff'ffff'5001)};
constexpr std::uint64_t modulus_52{UINT64_C(0x000f'ffff'ffff'f001)};
constexpr std::uint64_t modulus_52_boundary{UINT64_C(0x000f'ffff'ffff'ffd1)};

using modulus_48_type =
    sventt::Modulus::Layer<sventt::Modulus::ModulusValue<modulus_48> +
                           sventt::Modulus::Generator<5>>;
using modulus_49_type =
    sventt::Modulus::Layer<sventt::Modulus::ModulusValue<modulus_49> +
                           sventt::Modulus::Generator<3>>;
using modulus_50_type =
    sventt::Modulus::Layer<sventt::Modulus::ModulusValue<modulus_50> +
                           sventt::Modulus::Generator<11>>;
using modulus_51_type =
    sventt::Modulus::Layer<sventt::Modulus::ModulusValue<modulus_51> +
                           sventt::Modulus::Generator<5>>;
using modulus_52_type =
    sventt::Modulus::Layer<sventt::Modulus::ModulusValue<modulus_52> +
                           sventt::Modulus::Generator<19>>;
using modulus_52_boundary_type =
    sventt::Modulus::Layer<sventt::Modulus::ModulusValue<modulus_52_boundary> +
                           sventt::Modulus::Generator<3>>;

template <class modulus_type>
constexpr std::uint64_t precompute_reference(const std::uint64_t b) {
  constexpr std::uint64_t N{modulus_type::get_modulus()};
  return static_cast<std::uint64_t>((static_cast<unsigned __int128>(b) << 52) /
                                    N);
}

template <class modulus_type>
lanes_array boundary_lanes(const std::uint64_t limit) {
  constexpr std::uint64_t N{modulus_type::get_modulus()};
  return {0, 1, 2, N - 2, N - 1, N / 2, N / 3, (limit == 0) ? 0 : limit - 1};
}

template <class modmul_type, bool is_montgomery>
void verify_scalar_modmul(const std::uint64_t seed) {
  using modulus_type = typename modmul_type::modulus_type;
  constexpr std::uint64_t N{modulus_type::get_modulus()};

  std::default_random_engine rng{seed};
  std::uniform_int_distribution<std::uint64_t> dist{UINT64_C(0), N - 1};
  constexpr std::array<std::uint64_t, 8> boundary_values{
      0, 1, 2, N - 2, N - 1, N / 2, N / 3, N - 3};

  const auto check = [&](const std::uint64_t b) {
    const std::uint64_t bp{modmul_type::precompute(b)};
    EXPECT_EQ(modmul_type::reconstruct(bp), b);
    if constexpr (std::is_same_v<modmul_type, sventt::FixedPoint64AVX512IFMA<
                                                  modulus_type>> ||
                  std::is_same_v<modmul_type,
                                 sventt::LazyFixedPoint64AVX512IFMA::Layer<
                                     sventt::LazyFixedPoint64AVX512IFMA::
                                         ModulusType<modulus_type>>>) {
      EXPECT_EQ(bp, precompute_reference<modulus_type>(b));
    }
    if constexpr (is_montgomery) {
      const std::uint64_t br{modmul_type::to_montgomery(b)};
      EXPECT_EQ(modmul_type::from_montgomery(br), b);
      EXPECT_EQ(modmul_type::reconstruct(modmul_type::precompute(br)), br);
    }
  };

  for (const std::uint64_t b : boundary_values) {
    check(b);
  }
  for (std::uint64_t i{}; i < UINT64_C(200); ++i) {
    check(dist(rng));
  }
}

template <class modmul_type, bool is_montgomery>
void verify_modmul(const std::uint64_t seed) {
  using modulus_type = typename modmul_type::modulus_type;
  constexpr std::uint64_t N{modulus_type::get_modulus()};

  std::default_random_engine rng{seed};
  std::uniform_int_distribution<std::uint64_t> dist{UINT64_C(0), N - 1};
  const auto to_rep = [](const std::uint64_t x) {
    if constexpr (is_montgomery) {
      return modmul_type::to_montgomery(x);
    } else {
      return x;
    }
  };
  const auto multiply_rep = [](const std::uint64_t a, const std::uint64_t b) {
    const std::uint64_t plain{mul_mod(a, b, N)};
    if constexpr (is_montgomery) {
      return modmul_type::to_montgomery(plain);
    } else {
      return plain;
    }
  };

  for (std::uint64_t i{}; i < UINT64_C(300); ++i) {
    lanes_array a, b, w, w1;
    if (i == 0) {
      a = boundary_lanes<modulus_type>(N);
      b = {N - 1, N - 2, 1, 0, N / 2, N / 3, 2, N - 3};
      w = boundary_lanes<modulus_type>(N);
      w1 = {1, 0, N - 1, N / 2, 3, N - 3, N - 2, 2};
    } else {
      std::ranges::generate(a, [&rng, &dist] { return dist(rng); });
      std::ranges::generate(b, [&rng, &dist] { return dist(rng); });
      std::ranges::generate(w, [&rng, &dist] { return dist(rng); });
      std::ranges::generate(w1, [&rng, &dist] { return dist(rng); });
    }

    lanes_array ar, br, wr, w1r;
    for (std::uint64_t lane{}; lane < 8; ++lane) {
      ar[lane] = to_rep(a[lane]);
      br[lane] = to_rep(b[lane]);
      wr[lane] = to_rep(w[lane]);
      w1r[lane] = to_rep(w1[lane]);
    }

    const __m512i va{load_lanes(ar)};
    const __m512i vb{load_lanes(br)};
    const __m512i vw{load_lanes(wr)};
    const __m512i vw1{load_lanes(w1r)};

    const lanes_array rotated{extract_lanes(modmul_type::from_montgomery(va))};
    EXPECT_EQ(rotated, a);
    EXPECT_EQ(extract_lanes(modmul_type::to_montgomery(load_lanes(a))), ar);

    const lanes_array wp_lanes{extract_lanes(modmul_type::precompute(vw))};
    for (std::uint64_t lane{}; lane < 8; ++lane) {
      EXPECT_EQ(wp_lanes[lane], modmul_type::precompute(wr[lane]));
    }
    const __m512i vwp{modmul_type::precompute(vw)};
    const __m512i vw1p{modmul_type::precompute(vw1)};
    const __m512i vbp{modmul_type::precompute(vb)};

    const lanes_array zero_lanes{};
    EXPECT_EQ(extract_lanes(modmul_type::reconstruct(
                  modmul_type::precompute(sventt::avx512::set1(0)))),
              zero_lanes);
    EXPECT_EQ(extract_lanes(modmul_type::reconstruct(vwp)), wr);

    const auto check_lanes = [&](const __m512i actual,
                                 const lanes_array &expected,
                                 const bool reduce_mod_n = false) {
      const lanes_array actual_lanes{extract_lanes(actual)};
      for (std::uint64_t lane{}; lane < 8; ++lane) {
        EXPECT_LT(actual_lanes[lane], 2 * N);
        EXPECT_EQ(reduce_mod_n ? actual_lanes[lane] % N : actual_lanes[lane],
                  expected[lane]);
      }
    };

    lanes_array mul_expected, add_expected, sub_expected;
    for (std::uint64_t lane{}; lane < 8; ++lane) {
      mul_expected[lane] = multiply_rep(a[lane], b[lane]);
      add_expected[lane] = multiply_rep(add_mod(a[lane], b[lane], N), 1);
      sub_expected[lane] = multiply_rep(sub_mod(a[lane], b[lane], N), 1);
    }

    check_lanes(modmul_type::multiply_normalize(va, vb), mul_expected);
    check_lanes(modmul_type::multiply(va, vb), mul_expected, true);
    check_lanes(modmul_type::multiply(va, vb, vbp), mul_expected, true);
    check_lanes(modmul_type::multiply_normalize(va, vb, vbp), mul_expected);
    check_lanes(modmul_type::add(va, vb), add_expected);
    check_lanes(modmul_type::subtract(va, vb), sub_expected);

    {
      __m512i x0{va}, x1{vb};
      modmul_type::butterfly_forward(x0, x1);
      check_lanes(x0, add_expected);
      check_lanes(x1, sub_expected);
    }

    {
      __m512i x0{va}, x1{vb};
      modmul_type::butterfly_forward(x0, x1, vw, vwp);
      lanes_array expected1;
      for (std::uint64_t lane{}; lane < 8; ++lane) {
        expected1[lane] =
            multiply_rep(mul_mod(sub_mod(a[lane], b[lane], N), w[lane], N), 1);
      }
      check_lanes(x0, add_expected);
      check_lanes(x1, expected1);
    }

    {
      __m512i x0{va}, x1{vb};
      modmul_type::butterfly_forward(x0, x1, vw, vwp, vw1, vw1p);
      lanes_array expected0, expected1;
      for (std::uint64_t lane{}; lane < 8; ++lane) {
        expected0[lane] =
            multiply_rep(mul_mod(add_mod(a[lane], b[lane], N), w[lane], N), 1);
        expected1[lane] =
            multiply_rep(mul_mod(sub_mod(a[lane], b[lane], N), w1[lane], N), 1);
      }
      check_lanes(x0, expected0);
      check_lanes(x1, expected1);
    }

    {
      __m512i x0{va}, x1{vb};
      modmul_type::butterfly_inverse(x0, x1, vw, vwp);
      lanes_array expected0, expected1;
      for (std::uint64_t lane{}; lane < 8; ++lane) {
        const std::uint64_t bw{mul_mod(b[lane], w[lane], N)};
        expected0[lane] = multiply_rep(add_mod(a[lane], bw, N), 1);
        expected1[lane] = multiply_rep(sub_mod(a[lane], bw, N), 1);
      }
      check_lanes(x0, expected0);
      check_lanes(x1, expected1);
    }
  }
}

template <class modulus_type, class modmul_type>
std::uint64_t expected_product(const std::uint64_t a, const std::uint64_t b) {
  constexpr std::uint64_t N{modulus_type::get_modulus()};
  const std::uint64_t plain{modulus_type::multiply(a % N, b % N)};
  return modulus_type::multiply(plain,
                                modmul_type::from_montgomery(UINT64_C(1)));
}

template <class modmul_type> void verify_lazy_modmul(const std::uint64_t seed) {
  using modulus_type = typename modmul_type::modulus_type;
  constexpr std::uint64_t N{modulus_type::get_modulus()};
  constexpr std::uint64_t bound{modmul_type::get_bound()};
  constexpr unsigned __int128 max_a_wide{
      static_cast<unsigned __int128>(2) * bound * N - 1};
  static_assert(max_a_wide <= UINT64_MAX);
  constexpr std::uint64_t max_a{static_cast<std::uint64_t>(max_a_wide)};

  std::default_random_engine rng{seed};
  std::uniform_int_distribution<std::uint64_t> dist_a{UINT64_C(0), max_a};
  std::uniform_int_distribution<std::uint64_t> dist_b{UINT64_C(0), N - 1};
  for (std::uint64_t i{}; i < UINT64_C(400); ++i) {
    lanes_array a, b, bp;
    if (i == 0) {
      a = {0, max_a, bound * N - 1, N - 1, N, 1, 2, max_a - 1};
      b = {0, N - 1, N - 2, 1, N / 2, N / 3, 2, N - 3};
    } else {
      std::ranges::generate(a, [&rng, &dist_a] { return dist_a(rng); });
      std::ranges::generate(b, [&rng, &dist_b] { return dist_b(rng); });
    }
    for (std::uint64_t lane{}; lane < 8; ++lane) {
      bp[lane] = modmul_type::precompute(b[lane]);
    }

    const __m512i va{load_lanes(a)};
    const __m512i vb{load_lanes(b)};
    const __m512i vbp{load_lanes(bp)};
    const __m512i vpre{modmul_type::precompute(vb)};
    const __m512i vc{modmul_type::multiply_lazy(va, vb, vbp)};
    const __m512i vcn{modmul_type::multiply_normalize(va, vb, vbp)};

    const lanes_array pre_lanes{extract_lanes(vpre)};
    const lanes_array c_lanes{extract_lanes(vc)};
    const lanes_array cn_lanes{extract_lanes(vcn)};
    for (std::uint64_t lane{}; lane < 8; ++lane) {
      EXPECT_EQ(pre_lanes[lane], bp[lane]);
      EXPECT_LT(c_lanes[lane], 2 * N);
      EXPECT_LT(cn_lanes[lane], N);
      const std::uint64_t expected{
          expected_product<modulus_type, modmul_type>(a[lane], b[lane])};
      EXPECT_EQ(c_lanes[lane] % N, expected);
      EXPECT_EQ(cn_lanes[lane], c_lanes[lane] % N);
      EXPECT_EQ(modmul_type::reconstruct(bp[lane]), b[lane]);
      if constexpr (std::is_same_v<modmul_type,
                                   sventt::LazyFixedPoint64AVX512IFMA::Layer<
                                       sventt::LazyFixedPoint64AVX512IFMA::
                                           ModulusType<modulus_type>>>) {
        EXPECT_EQ(bp[lane], precompute_reference<modulus_type>(b[lane]));
      }
    }
  }
}

template <class modmul_type>
void verify_lazy_butterflies(const std::uint64_t seed) {
  using modulus_type = typename modmul_type::modulus_type;
  constexpr std::uint64_t N{modulus_type::get_modulus()};
  constexpr std::uint64_t bound{modmul_type::get_bound()};
  constexpr std::uint64_t step{bound * N};
  const std::uint64_t rm1{modmul_type::from_montgomery(UINT64_C(1))};

  std::default_random_engine rng{seed};
  std::uniform_int_distribution<std::uint64_t> dist_step{UINT64_C(0), step - 1};
  std::uniform_int_distribution<std::uint64_t> dist_N{UINT64_C(0), N - 1};
  for (std::uint64_t i{}; i < UINT64_C(200); ++i) {
    lanes_array x0s, x1s, ws, w0s, w1s;
    if (i == 0) {
      x0s = {0, step - 1, step - 1, 0, N, step / 2, 1, step - 2};
      x1s = {0, step - 1, 0, step - 1, N, 1, step / 2, step - 2};
      ws = {0, N - 1, N - 2, 1, N / 2, N / 3, 2, N - 3};
      w0s = {N - 1, 0, 1, N - 2, N / 2, N / 3, 2, N - 3};
      w1s = {0, N - 1, 2, N - 3, 1, N / 2, N / 4, N - 2};
    } else {
      std::ranges::generate(x0s, [&rng, &dist_step] { return dist_step(rng); });
      std::ranges::generate(x1s, [&rng, &dist_step] { return dist_step(rng); });
      std::ranges::generate(ws, [&rng, &dist_N] { return dist_N(rng); });
      std::ranges::generate(w0s, [&rng, &dist_N] { return dist_N(rng); });
      std::ranges::generate(w1s, [&rng, &dist_N] { return dist_N(rng); });
    }

    const __m512i vw{load_lanes(ws)};
    const __m512i vwp{modmul_type::precompute(vw)};
    const __m512i vw0{load_lanes(w0s)};
    const __m512i vw0p{modmul_type::precompute(vw0)};
    const __m512i vw1{load_lanes(w1s)};
    const __m512i vw1p{modmul_type::precompute(vw1)};

    {
      __m512i x0{load_lanes(x0s)}, x1{load_lanes(x1s)};
      modmul_type::butterfly_forward(x0, x1);
      const lanes_array y0{extract_lanes(x0)};
      const lanes_array y1{extract_lanes(x1)};
      for (std::uint64_t lane{}; lane < 8; ++lane) {
        EXPECT_LT(y0[lane], step);
        EXPECT_LT(y1[lane], step);
        EXPECT_EQ(y0[lane] % N,
                  modulus_type::add(x0s[lane] % N, x1s[lane] % N));
        EXPECT_EQ(y1[lane] % N,
                  modulus_type::subtract(x0s[lane] % N, x1s[lane] % N));
      }
    }
    {
      __m512i x0{load_lanes(x0s)}, x1{load_lanes(x1s)};
      modmul_type::butterfly_forward(x0, x1, vw, vwp);
      const lanes_array y0{extract_lanes(x0)};
      const lanes_array y1{extract_lanes(x1)};
      for (std::uint64_t lane{}; lane < 8; ++lane) {
        EXPECT_LT(y0[lane], step);
        EXPECT_LT(y1[lane], step);
        EXPECT_EQ(y0[lane] % N,
                  modulus_type::add(x0s[lane] % N, x1s[lane] % N));
        const std::uint64_t diff{
            modulus_type::subtract(x0s[lane] % N, x1s[lane] % N)};
        const std::uint64_t expected{modulus_type::multiply(
            modulus_type::multiply(diff, ws[lane]), rm1)};
        EXPECT_EQ(y1[lane] % N, expected);
      }
    }
    {
      __m512i x0{load_lanes(x0s)}, x1{load_lanes(x1s)};
      modmul_type::butterfly_forward(x0, x1, vw0, vw0p, vw1, vw1p);
      const lanes_array y0{extract_lanes(x0)};
      const lanes_array y1{extract_lanes(x1)};
      for (std::uint64_t lane{}; lane < 8; ++lane) {
        EXPECT_LT(y0[lane], step);
        EXPECT_LT(y1[lane], step);
        const std::uint64_t sum{
            modulus_type::add(x0s[lane] % N, x1s[lane] % N)};
        const std::uint64_t diff{
            modulus_type::subtract(x0s[lane] % N, x1s[lane] % N)};
        EXPECT_EQ(y0[lane] % N,
                  modulus_type::multiply(modulus_type::multiply(sum, w0s[lane]),
                                         rm1));
        EXPECT_EQ(y1[lane] % N,
                  modulus_type::multiply(
                      modulus_type::multiply(diff, w1s[lane]), rm1));
      }
    }
    {
      __m512i x0{load_lanes(x0s)}, x1{load_lanes(x1s)};
      modmul_type::butterfly_inverse(x0, x1, vw, vwp);
      const lanes_array y0{extract_lanes(x0)};
      const lanes_array y1{extract_lanes(x1)};
      for (std::uint64_t lane{}; lane < 8; ++lane) {
        EXPECT_LT(y0[lane], step);
        EXPECT_LT(y1[lane], step);
        const std::uint64_t prod{modulus_type::multiply(
            modulus_type::multiply(x1s[lane] % N, ws[lane]), rm1)};
        EXPECT_EQ(y0[lane] % N, modulus_type::add(x0s[lane] % N, prod));
        EXPECT_EQ(y1[lane] % N, modulus_type::subtract(x0s[lane] % N, prod));
      }
    }
  }
}

template <class modmul_type>
void verify_extended_harvey(const std::uint64_t seed) {
  using modulus_type = typename modmul_type::modulus_type;
  constexpr std::uint64_t N{modulus_type::get_modulus()};
  constexpr std::uint64_t two_N{N * 2};

  std::default_random_engine rng{seed};
  std::uniform_int_distribution<std::uint64_t> dist_two_N{UINT64_C(0),
                                                          two_N - 1};
  std::uniform_int_distribution<std::uint64_t> dist_N{UINT64_C(0), N - 1};
  constexpr std::array<std::uint64_t, 8> boundaries{0,     1, 2,     N - 2,
                                                    N - 1, N, N + 1, two_N - 1};

  for (std::uint64_t i{}; i < UINT64_C(300); ++i) {
    lanes_array t1, t2, w1, w2;
    if (i == 0) {
      t1 = boundaries;
      t2 = {two_N - 1, N, N - 1, 2, 1, 0, N + 1, N - 2};
      w1 = {0, 1, N - 1, N - 2, 2, N / 2, N / 3, N - 3};
      w2 = {N - 1, 0, 1, 2, N / 2, N - 2, N - 3, N / 3};
    } else {
      std::ranges::generate(t1,
                            [&rng, &dist_two_N] { return dist_two_N(rng); });
      std::ranges::generate(t2,
                            [&rng, &dist_two_N] { return dist_two_N(rng); });
      std::ranges::generate(w1, [&rng, &dist_N] { return dist_N(rng); });
      std::ranges::generate(w2, [&rng, &dist_N] { return dist_N(rng); });
    }

    const __m512i vt1{load_lanes(t1)};
    const __m512i vt2{load_lanes(t2)};
    const __m512i vw1{load_lanes(w1)};
    const __m512i vw2{load_lanes(w2)};
    const __m512i vwp1{modmul_type::precompute(vw1)};
    const __m512i vwp2{modmul_type::precompute(vw2)};

    const lanes_array wp1{extract_lanes(vwp1)};
    const lanes_array wp2{extract_lanes(vwp2)};
    const lanes_array p1{extract_lanes(modmul_type::multiply(vt1, vw1, vwp1))};
    const lanes_array p12{extract_lanes(
        modmul_type::multiply_extended(vt1, vt2, vw1, vwp1, vw2, vwp2))};
    const lanes_array sum{extract_lanes(modmul_type::add_mod_2N(vt1, vt2))};
    const lanes_array difference{
        extract_lanes(modmul_type::subtract_mod_2N(vt1, vt2))};
    const lanes_array reduced{extract_lanes(modmul_type::reduce_mod_N(vt1))};

    for (std::uint64_t lane{}; lane < 8; ++lane) {
      EXPECT_EQ(wp1[lane], precompute_reference<modulus_type>(w1[lane]));
      EXPECT_EQ(wp2[lane], precompute_reference<modulus_type>(w2[lane]));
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

template <class modmul_type, class modulus_type, std::uint64_t m>
using normalized_kernel = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type> +
    sventt::IterativeNTT::TransformLength<m> +
    sventt::IterativeNTT::Layers<
        sventt::RadixFourAVX512::Layer<
            sventt::RadixFourAVX512::ModularMultiplier<modmul_type> +
            sventt::RadixFourAVX512::TransformLength<m> +
            sventt::RadixFourAVX512::StageLength<m> +
            sventt::RadixFourAVX512::InverseFactor<1> +
            sventt::RadixFourAVX512::TwiddleMode<
                sventt::TwiddleTableMode::multiplier_only>>,
        sventt::RadixFourAVX512::Layer<
            sventt::RadixFourAVX512::ModularMultiplier<modmul_type> +
            sventt::RadixFourAVX512::TransformLength<m> +
            sventt::RadixFourAVX512::StageLength<m / 4> +
            sventt::RadixFourAVX512::InverseFactor<1> +
            sventt::RadixFourAVX512::TwiddleMode<
                sventt::TwiddleTableMode::multiplier_only>>,
        sventt::RadixFourAVX512::Layer<
            sventt::RadixFourAVX512::ModularMultiplier<modmul_type> +
            sventt::RadixFourAVX512::TransformLength<m> +
            sventt::RadixFourAVX512::StageLength<m / 16> +
            sventt::RadixFourAVX512::InverseFactor<1>>,
        sventt::RadixFourAVX512::Layer<
            sventt::RadixFourAVX512::ModularMultiplier<modmul_type> +
            sventt::RadixFourAVX512::TransformLength<m> +
            sventt::RadixFourAVX512::StageLength<m / 64> +
            sventt::RadixFourAVX512::InverseFactor<m>>>>;

template <class modmul_type, class modulus_type, std::uint64_t m>
using lazy_kernel = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type> +
    sventt::IterativeNTT::TransformLength<m> +
    sventt::IterativeNTT::Layers<
        sventt::LazyRadixFourAVX512::Layer<
            sventt::LazyRadixFourAVX512::ModularMultiplier<modmul_type> +
            sventt::LazyRadixFourAVX512::TransformLength<m> +
            sventt::LazyRadixFourAVX512::StageLength<m> +
            sventt::LazyRadixFourAVX512::InverseFactor<1>>,
        sventt::LazyRadixFourAVX512::Layer<
            sventt::LazyRadixFourAVX512::ModularMultiplier<modmul_type> +
            sventt::LazyRadixFourAVX512::TransformLength<m> +
            sventt::LazyRadixFourAVX512::StageLength<m / 4> +
            sventt::LazyRadixFourAVX512::InverseFactor<1>>,
        sventt::LazyRadixFourAVX512::Layer<
            sventt::LazyRadixFourAVX512::ModularMultiplier<modmul_type> +
            sventt::LazyRadixFourAVX512::TransformLength<m> +
            sventt::LazyRadixFourAVX512::StageLength<m / 16> +
            sventt::LazyRadixFourAVX512::InverseFactor<1>>,
        sventt::LazyRadixFourAVX512::Layer<
            sventt::LazyRadixFourAVX512::ModularMultiplier<modmul_type> +
            sventt::LazyRadixFourAVX512::TransformLength<m> +
            sventt::LazyRadixFourAVX512::StageLength<m / 64> +
            sventt::LazyRadixFourAVX512::InverseFactor<m>>>>;

template <class modmul_type, class modulus_type, std::uint64_t m>
using extended_harvey_kernel = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type> +
    sventt::IterativeNTT::TransformLength<m> +
    sventt::IterativeNTT::Layers<
        sventt::RadixFourExtendedHarveyAVX512::Layer<
            sventt::RadixFourExtendedHarveyAVX512::ModularMultiplier<
                modmul_type> +
            sventt::RadixFourExtendedHarveyAVX512::TransformLength<m> +
            sventt::RadixFourExtendedHarveyAVX512::StageLength<m>>,
        sventt::RadixFourExtendedHarveyAVX512::Layer<
            sventt::RadixFourExtendedHarveyAVX512::ModularMultiplier<
                modmul_type> +
            sventt::RadixFourExtendedHarveyAVX512::TransformLength<m> +
            sventt::RadixFourExtendedHarveyAVX512::StageLength<m / 4>>,
        sventt::RadixFourExtendedHarveyAVX512::Layer<
            sventt::RadixFourExtendedHarveyAVX512::ModularMultiplier<
                modmul_type> +
            sventt::RadixFourExtendedHarveyAVX512::TransformLength<m> +
            sventt::RadixFourExtendedHarveyAVX512::StageLength<m / 16>>,
        sventt::RadixFourExtendedHarveyAVX512::Layer<
            sventt::RadixFourExtendedHarveyAVX512::ModularMultiplier<
                modmul_type> +
            sventt::RadixFourExtendedHarveyAVX512::TransformLength<m> +
            sventt::RadixFourExtendedHarveyAVX512::StageLength<m / 64> +
            sventt::RadixFourExtendedHarveyAVX512::InverseFactor<m>>>>;

template <class kernel_type, bool lazy = false, bool extended_harvey = false>
void verify_transform() {
  using modulus_type = typename kernel_type::modulus_type;
  constexpr std::uint64_t N{modulus_type::get_modulus()};
  constexpr std::uint64_t m{kernel_type::get_m()};
  constexpr std::uint64_t lazy_bound{
      (UINT64_C(1) << 51) / N == 0 ? UINT64_C(1) : (UINT64_C(1) << 51) / N};

  std::default_random_engine rng{m};
  std::uniform_int_distribution<std::uint64_t> dist{UINT64_C(0), N - 1};
  std::vector<std::uint64_t> src(m), dst(m), dst_inverse(m), work(m);
  std::ranges::generate(src, [&rng, &dist] { return dist(rng); });
  work = src;

  const NTTReference reference{m, N, modulus_type::get_generator()};
  std::vector<std::uint64_t> ref_forward(m), ref_inverse(m);
  reference.compute_forward(ref_forward.data(), src.data());
  reference.compute_inverse(ref_inverse.data(), src.data());

  const sventt::NTT<kernel_type> ntt{sventt::MemoryOption::normal};
  ntt.compute_forward(dst.data(), src.data());
  ntt.compute_inverse(dst_inverse.data(), src.data());
  const sventt::NTT<kernel_type> ntt_roundtrip{sventt::MemoryOption::normal};
  ntt_roundtrip.compute_forward(work.data());
  ntt_roundtrip.compute_inverse(work.data());

  for (std::uint64_t i{}; i < m; ++i) {
    if constexpr (lazy) {
      EXPECT_LT(dst[i], lazy_bound * N) << "index = " << i;
      EXPECT_LT(dst_inverse[i], lazy_bound * N) << "index = " << i;
      EXPECT_LT(work[i], lazy_bound * N) << "index = " << i;
    } else if constexpr (extended_harvey) {
      EXPECT_LT(dst[i], 2 * N) << "index = " << i;
      EXPECT_LT(dst_inverse[i], 2 * N) << "index = " << i;
      EXPECT_LT(work[i], 2 * N) << "index = " << i;
    } else {
      EXPECT_LT(dst[i], N) << "index = " << i;
      EXPECT_LT(dst_inverse[i], N) << "index = " << i;
      EXPECT_LT(work[i], N) << "index = " << i;
    }
    EXPECT_EQ(dst[i] % N, ref_forward[i]) << "forward index = " << i;
    EXPECT_EQ(dst_inverse[i] % N, ref_inverse[i]) << "inverse index = " << i;
    EXPECT_EQ(work[i] % N, src[i]) << "roundtrip index = " << i;
  }
}

template <class modulus_type, class modmul_type, bool lazy>
struct ntt_verifications {
  static constexpr std::uint64_t m{std::uint64_t{1} << 8};

  static void run() {
    if constexpr (lazy) {
      verify_transform<lazy_kernel<modmul_type, modulus_type, m>, true>();
    } else {
      verify_transform<normalized_kernel<modmul_type, modulus_type, m>>();
    }
  }
};

template <class modulus_type> struct extended_harvey_ntt_verification {
  using modmul_type = sventt::ExtendedHarvey64AVX512IFMA<modulus_type>;
  static constexpr std::uint64_t m{std::uint64_t{1} << 8};

  static void run() {
    verify_transform<extended_harvey_kernel<modmul_type, modulus_type, m>,
                     false, true>();
  }
};

} // namespace

TEST(FixedPoint64AVX512IFMA, Modulus48) {
  using modulus_type = modulus_48_type;
  using modmul_type = sventt::FixedPoint64AVX512IFMA<modulus_type>;
  verify_scalar_modmul<modmul_type, false>(1);
  verify_modmul<modmul_type, false>(2);
}

TEST(FixedPoint64AVX512IFMA, Modulus49) {
  using modulus_type = modulus_49_type;
  using modmul_type = sventt::FixedPoint64AVX512IFMA<modulus_type>;
  verify_scalar_modmul<modmul_type, false>(3);
  verify_modmul<modmul_type, false>(4);
}

TEST(FixedPoint64AVX512IFMA, Modulus50) {
  using modulus_type = modulus_50_type;
  using modmul_type = sventt::FixedPoint64AVX512IFMA<modulus_type>;
  verify_scalar_modmul<modmul_type, false>(5);
  verify_modmul<modmul_type, false>(6);
}

TEST(FixedPoint64AVX512IFMA, Modulus51) {
  using modulus_type = modulus_51_type;
  using modmul_type = sventt::FixedPoint64AVX512IFMA<modulus_type>;
  verify_scalar_modmul<modmul_type, false>(7);
  verify_modmul<modmul_type, false>(8);
}

TEST(FixedPoint64AVX512IFMA, Modulus52) {
  using modulus_type = modulus_52_type;
  using modmul_type = sventt::FixedPoint64AVX512IFMA<modulus_type>;
  verify_scalar_modmul<modmul_type, false>(9);
  verify_modmul<modmul_type, false>(10);
}

TEST(FixedPoint64AVX512IFMA, Modulus52Boundary) {
  using modulus_type = modulus_52_boundary_type;
  using modmul_type = sventt::FixedPoint64AVX512IFMA<modulus_type>;
  verify_scalar_modmul<modmul_type, false>(11);
  verify_modmul<modmul_type, false>(12);
}

TEST(PAdic64AVX512IFMA, Modulus48) {
  using modulus_type = modulus_48_type;
  using modmul_type = sventt::PAdic64AVX512IFMA<modulus_type>;
  verify_scalar_modmul<modmul_type, true>(13);
  verify_modmul<modmul_type, true>(14);
}

TEST(PAdic64AVX512IFMA, Modulus49) {
  using modulus_type = modulus_49_type;
  using modmul_type = sventt::PAdic64AVX512IFMA<modulus_type>;
  verify_scalar_modmul<modmul_type, true>(15);
  verify_modmul<modmul_type, true>(16);
}

TEST(PAdic64AVX512IFMA, Modulus50) {
  using modulus_type = modulus_50_type;
  using modmul_type = sventt::PAdic64AVX512IFMA<modulus_type>;
  verify_scalar_modmul<modmul_type, true>(17);
  verify_modmul<modmul_type, true>(18);
}

TEST(PAdic64AVX512IFMA, Modulus51) {
  using modulus_type = modulus_51_type;
  using modmul_type = sventt::PAdic64AVX512IFMA<modulus_type>;
  verify_scalar_modmul<modmul_type, true>(19);
  verify_modmul<modmul_type, true>(20);
}

TEST(PAdic64AVX512IFMA, Modulus52) {
  using modulus_type = modulus_52_type;
  using modmul_type = sventt::PAdic64AVX512IFMA<modulus_type>;
  verify_scalar_modmul<modmul_type, true>(21);
  verify_modmul<modmul_type, true>(22);
}

TEST(PAdic64AVX512IFMA, Modulus52Boundary) {
  using modulus_type = modulus_52_boundary_type;
  using modmul_type = sventt::PAdic64AVX512IFMA<modulus_type>;
  verify_scalar_modmul<modmul_type, true>(23);
  verify_modmul<modmul_type, true>(24);
}

TEST(LazyFixedPoint64AVX512IFMA, Bounds) {
  static_assert(
      sventt::LazyFixedPoint64AVX512IFMA::Layer<
          sventt::LazyFixedPoint64AVX512IFMA::ModulusType<modulus_48_type>>::
          get_bound() == 8);
  static_assert(
      sventt::LazyFixedPoint64AVX512IFMA::Layer<
          sventt::LazyFixedPoint64AVX512IFMA::ModulusType<modulus_49_type>>::
          get_bound() == 4);
  static_assert(
      sventt::LazyFixedPoint64AVX512IFMA::Layer<
          sventt::LazyFixedPoint64AVX512IFMA::ModulusType<modulus_50_type>>::
          get_bound() == 2);
  static_assert(
      sventt::LazyFixedPoint64AVX512IFMA::Layer<
          sventt::LazyFixedPoint64AVX512IFMA::ModulusType<modulus_51_type>>::
          get_bound() == 1);
  static_assert(
      sventt::LazyFixedPoint64AVX512IFMA::Layer<
          sventt::LazyFixedPoint64AVX512IFMA::ModulusType<modulus_52_type>>::
          get_bound() == 1);
}

TEST(LazyPAdic64AVX512IFMA, Bounds) {
  static_assert(
      sventt::LazyPAdic64AVX512IFMA::Layer<
          sventt::LazyPAdic64AVX512IFMA::ModulusType<modulus_48_type>>::
          get_bound() == 8);
  static_assert(
      sventt::LazyPAdic64AVX512IFMA::Layer<
          sventt::LazyPAdic64AVX512IFMA::ModulusType<modulus_49_type>>::
          get_bound() == 4);
  static_assert(
      sventt::LazyPAdic64AVX512IFMA::Layer<
          sventt::LazyPAdic64AVX512IFMA::ModulusType<modulus_50_type>>::
          get_bound() == 2);
  static_assert(
      sventt::LazyPAdic64AVX512IFMA::Layer<
          sventt::LazyPAdic64AVX512IFMA::ModulusType<modulus_51_type>>::
          get_bound() == 1);
  static_assert(
      sventt::LazyPAdic64AVX512IFMA::Layer<
          sventt::LazyPAdic64AVX512IFMA::ModulusType<modulus_52_type>>::
          get_bound() == 1);
}

TEST(LazyAVX512IFMA, FixedPointModuli48To52) {
  verify_scalar_modmul<
      sventt::LazyFixedPoint64AVX512IFMA::Layer<
          sventt::LazyFixedPoint64AVX512IFMA::ModulusType<modulus_48_type>>,
      false>(25);
  verify_lazy_modmul<sventt::LazyFixedPoint64AVX512IFMA::Layer<
      sventt::LazyFixedPoint64AVX512IFMA::ModulusType<modulus_48_type>>>(26);
  verify_lazy_butterflies<sventt::LazyFixedPoint64AVX512IFMA::Layer<
      sventt::LazyFixedPoint64AVX512IFMA::ModulusType<modulus_48_type>>>(27);
  verify_lazy_modmul<sventt::LazyFixedPoint64AVX512IFMA::Layer<
      sventt::LazyFixedPoint64AVX512IFMA::ModulusType<modulus_49_type>>>(28);
  verify_lazy_modmul<sventt::LazyFixedPoint64AVX512IFMA::Layer<
      sventt::LazyFixedPoint64AVX512IFMA::ModulusType<modulus_50_type>>>(29);
  verify_lazy_modmul<sventt::LazyFixedPoint64AVX512IFMA::Layer<
      sventt::LazyFixedPoint64AVX512IFMA::ModulusType<modulus_51_type>>>(30);
  verify_lazy_modmul<sventt::LazyFixedPoint64AVX512IFMA::Layer<
      sventt::LazyFixedPoint64AVX512IFMA::ModulusType<modulus_52_type>>>(31);
  verify_lazy_modmul<sventt::LazyFixedPoint64AVX512IFMA::Layer<
      sventt::LazyFixedPoint64AVX512IFMA::ModulusType<
          modulus_52_boundary_type>>>(32);
}

TEST(LazyAVX512IFMA, PAdicModuli48To52) {
  verify_scalar_modmul<
      sventt::LazyPAdic64AVX512IFMA::Layer<
          sventt::LazyPAdic64AVX512IFMA::ModulusType<modulus_48_type>>,
      true>(33);
  verify_lazy_modmul<sventt::LazyPAdic64AVX512IFMA::Layer<
      sventt::LazyPAdic64AVX512IFMA::ModulusType<modulus_48_type>>>(34);
  verify_lazy_butterflies<sventt::LazyPAdic64AVX512IFMA::Layer<
      sventt::LazyPAdic64AVX512IFMA::ModulusType<modulus_48_type>>>(35);
  verify_lazy_modmul<sventt::LazyPAdic64AVX512IFMA::Layer<
      sventt::LazyPAdic64AVX512IFMA::ModulusType<modulus_49_type>>>(36);
  verify_lazy_modmul<sventt::LazyPAdic64AVX512IFMA::Layer<
      sventt::LazyPAdic64AVX512IFMA::ModulusType<modulus_50_type>>>(37);
  verify_lazy_modmul<sventt::LazyPAdic64AVX512IFMA::Layer<
      sventt::LazyPAdic64AVX512IFMA::ModulusType<modulus_51_type>>>(38);
  verify_lazy_modmul<sventt::LazyPAdic64AVX512IFMA::Layer<
      sventt::LazyPAdic64AVX512IFMA::ModulusType<modulus_52_type>>>(39);
  verify_lazy_modmul<sventt::LazyPAdic64AVX512IFMA::Layer<
      sventt::LazyPAdic64AVX512IFMA::ModulusType<modulus_52_boundary_type>>>(
      40);
}

TEST(ExtendedHarvey64AVX512IFMA, Moduli48To51) {
  verify_extended_harvey<sventt::ExtendedHarvey64AVX512IFMA<modulus_48_type>>(
      41);
  verify_extended_harvey<sventt::ExtendedHarvey64AVX512IFMA<modulus_49_type>>(
      42);
  verify_extended_harvey<sventt::ExtendedHarvey64AVX512IFMA<modulus_50_type>>(
      43);
  verify_extended_harvey<sventt::ExtendedHarvey64AVX512IFMA<modulus_51_type>>(
      44);
}

TEST(AVX512IFMA, NTTFixedPointModuli48To52) {
  ntt_verifications<modulus_48_type,
                    sventt::FixedPoint64AVX512IFMA<modulus_48_type>,
                    false>::run();
  ntt_verifications<modulus_49_type,
                    sventt::FixedPoint64AVX512IFMA<modulus_49_type>,
                    false>::run();
  ntt_verifications<modulus_50_type,
                    sventt::FixedPoint64AVX512IFMA<modulus_50_type>,
                    false>::run();
  ntt_verifications<modulus_51_type,
                    sventt::FixedPoint64AVX512IFMA<modulus_51_type>,
                    false>::run();
  ntt_verifications<modulus_52_type,
                    sventt::FixedPoint64AVX512IFMA<modulus_52_type>,
                    false>::run();
}

TEST(AVX512IFMA, NTTPAdicModuli48To52) {
  ntt_verifications<modulus_48_type, sventt::PAdic64AVX512IFMA<modulus_48_type>,
                    false>::run();
  ntt_verifications<modulus_49_type, sventt::PAdic64AVX512IFMA<modulus_49_type>,
                    false>::run();
  ntt_verifications<modulus_50_type, sventt::PAdic64AVX512IFMA<modulus_50_type>,
                    false>::run();
  ntt_verifications<modulus_51_type, sventt::PAdic64AVX512IFMA<modulus_51_type>,
                    false>::run();
  ntt_verifications<modulus_52_type, sventt::PAdic64AVX512IFMA<modulus_52_type>,
                    false>::run();
}

TEST(AVX512IFMA, NTTLazyFixedPointModuli48To52) {
  ntt_verifications<
      modulus_48_type,
      sventt::LazyFixedPoint64AVX512IFMA::Layer<
          sventt::LazyFixedPoint64AVX512IFMA::ModulusType<modulus_48_type>>,
      true>::run();
  ntt_verifications<
      modulus_49_type,
      sventt::LazyFixedPoint64AVX512IFMA::Layer<
          sventt::LazyFixedPoint64AVX512IFMA::ModulusType<modulus_49_type>>,
      true>::run();
  ntt_verifications<
      modulus_50_type,
      sventt::LazyFixedPoint64AVX512IFMA::Layer<
          sventt::LazyFixedPoint64AVX512IFMA::ModulusType<modulus_50_type>>,
      true>::run();
  ntt_verifications<
      modulus_51_type,
      sventt::LazyFixedPoint64AVX512IFMA::Layer<
          sventt::LazyFixedPoint64AVX512IFMA::ModulusType<modulus_51_type>>,
      true>::run();
  ntt_verifications<
      modulus_52_type,
      sventt::LazyFixedPoint64AVX512IFMA::Layer<
          sventt::LazyFixedPoint64AVX512IFMA::ModulusType<modulus_52_type>>,
      true>::run();
}

TEST(AVX512IFMA, NTTLazyPAdicModuli48To52) {
  ntt_verifications<
      modulus_48_type,
      sventt::LazyPAdic64AVX512IFMA::Layer<
          sventt::LazyPAdic64AVX512IFMA::ModulusType<modulus_48_type>>,
      true>::run();
  ntt_verifications<
      modulus_49_type,
      sventt::LazyPAdic64AVX512IFMA::Layer<
          sventt::LazyPAdic64AVX512IFMA::ModulusType<modulus_49_type>>,
      true>::run();
  ntt_verifications<
      modulus_50_type,
      sventt::LazyPAdic64AVX512IFMA::Layer<
          sventt::LazyPAdic64AVX512IFMA::ModulusType<modulus_50_type>>,
      true>::run();
  ntt_verifications<
      modulus_51_type,
      sventt::LazyPAdic64AVX512IFMA::Layer<
          sventt::LazyPAdic64AVX512IFMA::ModulusType<modulus_51_type>>,
      true>::run();
  ntt_verifications<
      modulus_52_type,
      sventt::LazyPAdic64AVX512IFMA::Layer<
          sventt::LazyPAdic64AVX512IFMA::ModulusType<modulus_52_type>>,
      true>::run();
}

TEST(ExtendedHarvey64AVX512IFMA, NTTModuli48To51) {
  extended_harvey_ntt_verification<modulus_48_type>::run();
  extended_harvey_ntt_verification<modulus_49_type>::run();
  extended_harvey_ntt_verification<modulus_50_type>::run();
  extended_harvey_ntt_verification<modulus_51_type>::run();
}

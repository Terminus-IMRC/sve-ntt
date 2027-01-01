// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2026 Yukimasa Sugizaki

#include <algorithm>
#include <bit>
#include <cstdint>
#include <random>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>

#include <sventt/sventt.hpp>

#include "ntt-reference.hpp"

namespace {

using modulus_62_type = sventt::Modulus::Layer<
    sventt::Modulus::ModulusValue<UINT64_C(0x3a00'0000'0000'0001)> +
    sventt::Modulus::Generator<UINT64_C(3)>>;
using modulus_62_non_friendly_type = sventt::Modulus::Layer<
    sventt::Modulus::ModulusValue<UINT64_C(0x3a00'0000'0004'8001)> +
    sventt::Modulus::Generator<UINT64_C(3)>>;
using modulus_63_type = sventt::Modulus::Layer<
    sventt::Modulus::ModulusValue<UINT64_C(0x7fff'fff9'0000'0001)> +
    sventt::Modulus::Generator<UINT64_C(3)>>;
using modulus_64_type = sventt::Modulus::Layer<
    sventt::Modulus::ModulusValue<UINT64_C(0xffff'fc6e'8000'0001)> +
    sventt::Modulus::Generator<UINT64_C(3)>>;

static_assert(sventt::lazy::supports_modulus<modulus_62_type>());
static_assert(sventt::lazy::supports_modulus<modulus_62_non_friendly_type>());
static_assert(sventt::lazy::supports_modulus<modulus_63_type>());
static_assert(!sventt::lazy::supports_modulus<modulus_64_type>());

bool a0_extreme(const std::uint64_t index) {
  return index == 0 || index == 1 || index == 2;
}

template <class modulus_type, class modmul_type>
std::uint64_t expected_product(const std::uint64_t a, const std::uint64_t b) {
  constexpr std::uint64_t N{modulus_type::get_modulus()};
  const std::uint64_t plain{modulus_type::multiply(a % N, b % N)};
  return modulus_type::multiply(plain,
                                modmul_type::from_montgomery(UINT64_C(1)));
}

template <class modmul_type>
void verify_scalar_modmul(const std::uint64_t seed) {
  using modulus_type = typename modmul_type::modulus_type;
  constexpr std::uint64_t N{modulus_type::get_modulus()};
  constexpr std::uint64_t bound{modmul_type::get_bound()};
  constexpr unsigned __int128 max_a_wide{
      static_cast<unsigned __int128>(2) * bound * N - 1};
  constexpr bool max_a_fits{max_a_wide <= UINT64_MAX};
  const std::uint64_t max_a{max_a_fits ? static_cast<std::uint64_t>(max_a_wide)
                                       : UINT64_MAX};

  std::default_random_engine rng{seed};
  std::uniform_int_distribution<std::uint64_t> dist_a{UINT64_C(0), max_a};
  std::uniform_int_distribution<std::uint64_t> dist_b{UINT64_C(0), N - 1};

  for (std::uint64_t i{}; i < UINT64_C(2000); ++i) {
    const std::uint64_t a{a0_extreme(i) ? max_a : dist_a(rng)};
    const std::uint64_t b{(i == 0) ? N - 1 : dist_b(rng)};
    const std::uint64_t bp{modmul_type::precompute(b)};
    const std::uint64_t c{modmul_type::multiply(a, b, bp)};
    const std::uint64_t expected{
        expected_product<modulus_type, modmul_type>(a, b)};
    EXPECT_LT(c, 2 * N);
    EXPECT_EQ(c % N, expected);
    const std::uint64_t cn{modmul_type::multiply_normalize(a, b, bp)};
    EXPECT_LT(cn, N);
    EXPECT_EQ(cn, c % N);
    if constexpr (std::is_same_v<modmul_type,
                                 sventt::LazyFixedPoint64Scalar::Layer<
                                     sventt::LazyFixedPoint64Scalar::
                                         ModulusType<modulus_type>>>) {
      const unsigned __int128 exact{(static_cast<unsigned __int128>(b) << 64) /
                                    N};
      EXPECT_EQ(bp, static_cast<std::uint64_t>(exact));
    }
  }
}

template <class modmul_type>
void verify_scalar_precompute_lazy(const std::uint64_t seed) {
  using modulus_type = typename modmul_type::modulus_type;
  constexpr std::uint64_t N{modulus_type::get_modulus()};
  constexpr std::uint64_t bound{modmul_type::get_bound()};
  constexpr std::uint64_t max_a{2 * bound * N - 1};

  std::default_random_engine rng{seed};
  std::uniform_int_distribution<std::uint64_t> dist_a{UINT64_C(0), max_a};
  std::uniform_int_distribution<std::uint64_t> dist_b{UINT64_C(0), N - 1};
  for (std::uint64_t i{}; i < UINT64_C(2000); ++i) {
    const std::uint64_t a{(i == 0) ? max_a : dist_a(rng)};
    const std::uint64_t b{(i == 0) ? N - 1 : dist_b(rng)};
    const std::uint64_t bp{modmul_type::precompute_lazy(b)};
    const std::uint64_t c{modmul_type::multiply(a, b, bp)};
    const std::uint64_t expected{
        expected_product<modulus_type, modmul_type>(a, b)};
    EXPECT_LT(c, 2 * N);
    EXPECT_EQ(c % N, expected);
  }
}

template <class modmul_type>
void verify_scalar_layer_operations(const std::uint64_t seed) {
  using modulus_type = typename modmul_type::modulus_type;
  constexpr std::uint64_t N{modulus_type::get_modulus()};
  constexpr std::uint64_t bound{modmul_type::get_bound()};
  constexpr std::uint64_t step{bound * N};
  using ops = sventt::scalar_lazy::operations<modmul_type, bound>;

  std::default_random_engine rng{seed};
  std::uniform_int_distribution<std::uint64_t> dist_step{UINT64_C(0), step - 1};
  std::uniform_int_distribution<std::uint64_t> dist_N{UINT64_C(0), N - 1};
  for (std::uint64_t i{}; i < UINT64_C(2000); ++i) {
    const std::uint64_t x{(i == 0) ? step - 1 : dist_step(rng)};
    const std::uint64_t y{(i == 1) ? step - 1 : dist_step(rng)};
    const std::uint64_t w{(i == 0) ? N - 1 : dist_N(rng)};
    const std::uint64_t wp{modmul_type::precompute(w)};

    const std::uint64_t sum{ops::add(x, y)};
    EXPECT_LT(sum, step);
    EXPECT_EQ(sum % N, modulus_type::add(x % N, y % N));

    const std::uint64_t diff{ops::subtract(x, y)};
    EXPECT_LT(diff, step);
    EXPECT_EQ(diff % N, modulus_type::subtract(x % N, y % N));

    const std::uint64_t prod{ops::diff_multiply(x, y, w, wp)};
    EXPECT_LT(prod, step);
    const std::uint64_t expected{modulus_type::multiply(
        modulus_type::subtract(x % N, y % N),
        modulus_type::multiply(w, modmul_type::from_montgomery(1)))};
    EXPECT_EQ(prod % N, expected);
  }
}

using lazy_fixed_scalar_62 = sventt::LazyFixedPoint64Scalar::Layer<
    sventt::LazyFixedPoint64Scalar::ModulusType<modulus_62_type>>;
using lazy_padic_scalar_62 = sventt::LazyPAdic64Scalar::Layer<
    sventt::LazyPAdic64Scalar::ModulusType<modulus_62_type>>;
using lazy_fixed_scalar_63 = sventt::LazyFixedPoint64Scalar::Layer<
    sventt::LazyFixedPoint64Scalar::ModulusType<modulus_63_type>>;
using lazy_padic_scalar_63 = sventt::LazyPAdic64Scalar::Layer<
    sventt::LazyPAdic64Scalar::ModulusType<modulus_63_type>>;

static_assert(sventt::lazy::get_max_bound<modulus_62_type>() == 4);
static_assert(sventt::lazy::get_default_bound<modulus_62_type>() == 2);
static_assert(sventt::lazy::get_max_bound<modulus_63_type>() == 2);
static_assert(sventt::lazy::get_default_bound<modulus_63_type>() == 1);
static_assert(lazy_fixed_scalar_62::get_bound() == 2);
static_assert(lazy_padic_scalar_63::get_bound() == 1);

template <class kernel_type> void verify_transform() {
  using modulus_type = typename kernel_type::modulus_type;
  constexpr std::uint64_t N{modulus_type::get_modulus()};
  constexpr std::uint64_t m{kernel_type::get_m()};
  constexpr std::uint64_t bound{
      sventt::lazy::get_default_bound<modulus_type>()};
  constexpr std::uint64_t step{bound * N};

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
    ASSERT_LT(dst[i], step) << "index = " << i;
    ASSERT_LT(dst_inverse[i], step) << "index = " << i;
    ASSERT_LT(work[i], step) << "index = " << i;
    EXPECT_EQ(dst[i] % N, ref_forward[i]) << "forward index = " << i;
    EXPECT_EQ(dst_inverse[i] % N, ref_inverse[i]) << "inverse index = " << i;
    EXPECT_EQ(work[i] % N, src[i]) << "roundtrip index = " << i;
  }
}

#ifdef __AVX2__

using lazy_fixed_avx2_62 = sventt::LazyFixedPoint64AVX2::Layer<
    sventt::LazyFixedPoint64AVX2::ModulusType<modulus_62_type>>;
using lazy_padic_avx2_62_nf = sventt::LazyPAdic64AVX2::Layer<
    sventt::LazyPAdic64AVX2::ModulusType<modulus_62_non_friendly_type>>;
using lazy_friendly_avx2_62 = sventt::LazyMontgomeryFriendlyPAdic64AVX2::Layer<
    sventt::LazyMontgomeryFriendlyPAdic64AVX2::ModulusType<modulus_62_type>>;
using lazy_friendly_avx2_63 = sventt::LazyMontgomeryFriendlyPAdic64AVX2::Layer<
    sventt::LazyMontgomeryFriendlyPAdic64AVX2::ModulusType<modulus_63_type>>;

static_assert(lazy_friendly_avx2_62::get_bound() == 2);
static_assert(lazy_friendly_avx2_63::get_bound() == 1);
static_assert(
    sventt::LazyRadixTwoAVX2::Layer<
        sventt::LazyRadixTwoAVX2::ModularMultiplier<lazy_friendly_avx2_62> +
        sventt::LazyRadixTwoAVX2::TransformLength<std::uint64_t{1} << 3> +
        sventt::LazyRadixTwoAVX2::StageLength<std::uint64_t{1}
                                              << 3>>::get_bound() == 2);

std::uint64_t lane_value(const __m256i x, const std::uint64_t lane) {
  alignas(32) std::uint64_t values[4];
  sventt::avx2::store(values, x);
  return values[lane];
}

template <class modmul_type> void verify_avx2_modmul() {
  using modulus_type = typename modmul_type::modulus_type;
  constexpr std::uint64_t N{modulus_type::get_modulus()};
  constexpr std::uint64_t bound{modmul_type::get_bound()};
  constexpr unsigned __int128 max_a_wide{
      static_cast<unsigned __int128>(2) * bound * N - 1};
  const std::uint64_t max_a{max_a_wide <= UINT64_MAX
                                ? static_cast<std::uint64_t>(max_a_wide)
                                : UINT64_MAX};

  std::default_random_engine rng{N};
  std::uniform_int_distribution<std::uint64_t> dist_a{UINT64_C(0), max_a};
  std::uniform_int_distribution<std::uint64_t> dist_b{UINT64_C(0), N - 1};
  for (std::uint64_t i{}; i < UINT64_C(500); ++i) {
    alignas(32) std::uint64_t as[4], bs[4], bps[4];
    std::ranges::generate(as, [&rng, &dist_a] { return dist_a(rng); });
    std::ranges::generate(bs, [&rng, &dist_b] { return dist_b(rng); });
    if (i == 0) {
      as[0] = 0;
      as[1] = max_a;
      as[2] = bound * N - 1;
      bs[0] = 0;
      bs[1] = N - 1;
      bs[2] = N - 1;
      bs[3] = N - 1;
    }
    for (std::uint64_t lane{}; lane < 4; ++lane) {
      bps[lane] = modmul_type::precompute(bs[lane]);
    }
    const __m256i va{sventt::avx2::load(as)};
    const __m256i vb{sventt::avx2::load(bs)};
    const __m256i vbp{sventt::avx2::load(bps)};
    const __m256i vpre{modmul_type::precompute(vb)};
    const __m256i vc{modmul_type::multiply_lazy(va, vb, vbp)};
    const __m256i vcn{modmul_type::multiply_normalize(va, vb, vbp)};
    for (std::uint64_t lane{}; lane < 4; ++lane) {
      EXPECT_EQ(lane_value(vpre, lane), bps[lane]);
      const std::uint64_t c{lane_value(vc, lane)};
      const std::uint64_t cn{lane_value(vcn, lane)};
      const std::uint64_t expected{
          expected_product<modulus_type, modmul_type>(as[lane], bs[lane])};
      EXPECT_LT(c, 2 * N);
      EXPECT_LT(cn, N);
      EXPECT_EQ(c % N, expected);
      EXPECT_EQ(cn, c % N);
    }
    if constexpr (std::is_same_v<modmul_type,
                                 sventt::LazyFixedPoint64AVX2::Layer<
                                     sventt::LazyFixedPoint64AVX2::ModulusType<
                                         modulus_type>>>) {
      for (std::uint64_t lane{}; lane < 4; ++lane) {
        const unsigned __int128 exact{
            (static_cast<unsigned __int128>(bs[lane]) << 64) / N};
        EXPECT_EQ(bps[lane], static_cast<std::uint64_t>(exact));
      }
    }
  }
}

template <class modmul_type> void verify_avx2_butterflies() {
  using modulus_type = typename modmul_type::modulus_type;
  constexpr std::uint64_t N{modulus_type::get_modulus()};
  constexpr std::uint64_t bound{modmul_type::get_bound()};
  constexpr std::uint64_t step{bound * N};
  const std::uint64_t rm1{modmul_type::from_montgomery(UINT64_C(1))};

  std::default_random_engine rng{N + 1};
  std::uniform_int_distribution<std::uint64_t> dist_step{UINT64_C(0), step - 1};
  std::uniform_int_distribution<std::uint64_t> dist_N{UINT64_C(0), N - 1};
  for (std::uint64_t i{}; i < UINT64_C(200); ++i) {
    alignas(32) std::uint64_t x0s[4], x1s[4], ws[4], w0s[4], w1s[4];
    std::ranges::generate(x0s, [&rng, &dist_step] { return dist_step(rng); });
    std::ranges::generate(x1s, [&rng, &dist_step] { return dist_step(rng); });
    std::ranges::generate(ws, [&rng, &dist_N] { return dist_N(rng); });
    std::ranges::generate(w0s, [&rng, &dist_N] { return dist_N(rng); });
    std::ranges::generate(w1s, [&rng, &dist_N] { return dist_N(rng); });
    if (i == 0) {
      for (std::uint64_t lane{}; lane < 4; ++lane) {
        x0s[lane] = step - 1;
        x1s[lane] = 0;
        ws[lane] = N - 1;
      }
    }
    const __m256i w{sventt::avx2::load(ws)};
    const __m256i wp{modmul_type::precompute(w)};
    const __m256i w0{sventt::avx2::load(w0s)};
    const __m256i w0p{modmul_type::precompute(w0)};
    const __m256i w1{sventt::avx2::load(w1s)};
    const __m256i w1p{modmul_type::precompute(w1)};

    {
      __m256i x0{sventt::avx2::load(x0s)}, x1{sventt::avx2::load(x1s)};
      modmul_type::butterfly_forward(x0, x1);
      for (std::uint64_t lane{}; lane < 4; ++lane) {
        const std::uint64_t y0{lane_value(x0, lane)};
        const std::uint64_t y1{lane_value(x1, lane)};
        EXPECT_LT(y0, step);
        EXPECT_LT(y1, step);
        EXPECT_EQ(y0 % N, modulus_type::add(x0s[lane] % N, x1s[lane] % N));
        EXPECT_EQ(y1 % N, modulus_type::subtract(x0s[lane] % N, x1s[lane] % N));
      }
    }
    {
      __m256i x0{sventt::avx2::load(x0s)}, x1{sventt::avx2::load(x1s)};
      modmul_type::butterfly_forward(x0, x1, w, wp);
      for (std::uint64_t lane{}; lane < 4; ++lane) {
        const std::uint64_t y0{lane_value(x0, lane)};
        const std::uint64_t y1{lane_value(x1, lane)};
        EXPECT_LT(y0, step);
        EXPECT_LT(y1, step);
        EXPECT_EQ(y0 % N, modulus_type::add(x0s[lane] % N, x1s[lane] % N));
        const std::uint64_t diff{
            modulus_type::subtract(x0s[lane] % N, x1s[lane] % N)};
        const std::uint64_t expected{modulus_type::multiply(
            modulus_type::multiply(diff, ws[lane]), rm1)};
        EXPECT_EQ(y1 % N, expected);
      }
    }
    {
      __m256i x0{sventt::avx2::load(x0s)}, x1{sventt::avx2::load(x1s)};
      modmul_type::butterfly_forward(x0, x1, w0, w0p, w1, w1p);
      for (std::uint64_t lane{}; lane < 4; ++lane) {
        const std::uint64_t y0{lane_value(x0, lane)};
        const std::uint64_t y1{lane_value(x1, lane)};
        EXPECT_LT(y0, step);
        EXPECT_LT(y1, step);
        const std::uint64_t sum{
            modulus_type::add(x0s[lane] % N, x1s[lane] % N)};
        const std::uint64_t diff{
            modulus_type::subtract(x0s[lane] % N, x1s[lane] % N)};
        EXPECT_EQ(y0 % N, modulus_type::multiply(
                              modulus_type::multiply(sum, w0s[lane]), rm1));
        EXPECT_EQ(y1 % N, modulus_type::multiply(
                              modulus_type::multiply(diff, w1s[lane]), rm1));
      }
    }
    {
      __m256i x0{sventt::avx2::load(x0s)}, x1{sventt::avx2::load(x1s)};
      modmul_type::butterfly_inverse(x0, x1, w, wp);
      for (std::uint64_t lane{}; lane < 4; ++lane) {
        const std::uint64_t y0{lane_value(x0, lane)};
        const std::uint64_t y1{lane_value(x1, lane)};
        EXPECT_LT(y0, step);
        EXPECT_LT(y1, step);
        const std::uint64_t prod{modulus_type::multiply(
            modulus_type::multiply(x1s[lane] % N, ws[lane]), rm1)};
        EXPECT_EQ(y0 % N, modulus_type::add(x0s[lane] % N, prod));
        EXPECT_EQ(y1 % N, modulus_type::subtract(x0s[lane] % N, prod));
      }
    }
  }
}

#endif

// Scalar configurations.
using scalar_r2_m64_fixed = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_62_type> +
    sventt::IterativeNTT::TransformLength<std::uint64_t{1} << 6> +
    sventt::IterativeNTT::Layers<
        sventt::LazyRadixTwoScalar::Layer<
            sventt::LazyRadixTwoScalar::ModularMultiplier<
                lazy_fixed_scalar_62> +
            sventt::LazyRadixTwoScalar::TransformLength<std::uint64_t{1} << 6> +
            sventt::LazyRadixTwoScalar::StageLength<std::uint64_t{1} << 6>>,
        sventt::LazyRadixTwoScalar::Layer<
            sventt::LazyRadixTwoScalar::ModularMultiplier<
                lazy_fixed_scalar_62> +
            sventt::LazyRadixTwoScalar::TransformLength<std::uint64_t{1} << 6> +
            sventt::LazyRadixTwoScalar::StageLength<std::uint64_t{1} << 5>>,
        sventt::LazyRadixTwoScalar::Layer<
            sventt::LazyRadixTwoScalar::ModularMultiplier<
                lazy_fixed_scalar_62> +
            sventt::LazyRadixTwoScalar::TransformLength<std::uint64_t{1} << 6> +
            sventt::LazyRadixTwoScalar::StageLength<std::uint64_t{1} << 4>>,
        sventt::LazyRadixTwoScalar::Layer<
            sventt::LazyRadixTwoScalar::ModularMultiplier<
                lazy_fixed_scalar_62> +
            sventt::LazyRadixTwoScalar::TransformLength<std::uint64_t{1} << 6> +
            sventt::LazyRadixTwoScalar::StageLength<std::uint64_t{1} << 3>>,
        sventt::LazyRadixTwoScalar::Layer<
            sventt::LazyRadixTwoScalar::ModularMultiplier<
                lazy_fixed_scalar_62> +
            sventt::LazyRadixTwoScalar::TransformLength<std::uint64_t{1} << 6> +
            sventt::LazyRadixTwoScalar::StageLength<std::uint64_t{1} << 2>>,
        sventt::LazyRadixTwoScalar::Layer<
            sventt::LazyRadixTwoScalar::ModularMultiplier<
                lazy_fixed_scalar_62> +
            sventt::LazyRadixTwoScalar::TransformLength<std::uint64_t{1} << 6> +
            sventt::LazyRadixTwoScalar::StageLength<std::uint64_t{1} << 1> +
            sventt::LazyRadixTwoScalar::InverseFactor<std::uint64_t{1} << 6>>>>;

using scalar_r2_m1024_mixed = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_62_type> +
    sventt::IterativeNTT::TransformLength<std::uint64_t{1} << 10> +
    sventt::IterativeNTT::Layers<
        sventt::LazyRadixTwoScalar::Layer<
            sventt::LazyRadixTwoScalar::ModularMultiplier<
                lazy_fixed_scalar_62> +
            sventt::LazyRadixTwoScalar::TransformLength<std::uint64_t{1}
                                                        << 10> +
            sventt::LazyRadixTwoScalar::StageLength<std::uint64_t{1} << 10>>,
        sventt::LazyRadixTwoScalar::Layer<
            sventt::LazyRadixTwoScalar::ModularMultiplier<
                lazy_padic_scalar_62> +
            sventt::LazyRadixTwoScalar::TransformLength<std::uint64_t{1}
                                                        << 10> +
            sventt::LazyRadixTwoScalar::StageLength<std::uint64_t{1} << 9>>,
        sventt::LazyRadixTwoScalar::Layer<
            sventt::LazyRadixTwoScalar::ModularMultiplier<
                lazy_fixed_scalar_62> +
            sventt::LazyRadixTwoScalar::TransformLength<std::uint64_t{1}
                                                        << 10> +
            sventt::LazyRadixTwoScalar::StageLength<std::uint64_t{1} << 8>>,
        sventt::LazyRadixTwoScalar::Layer<
            sventt::LazyRadixTwoScalar::ModularMultiplier<
                lazy_padic_scalar_62> +
            sventt::LazyRadixTwoScalar::TransformLength<std::uint64_t{1}
                                                        << 10> +
            sventt::LazyRadixTwoScalar::StageLength<std::uint64_t{1} << 7>>,
        sventt::LazyRadixTwoScalar::Layer<
            sventt::LazyRadixTwoScalar::ModularMultiplier<
                lazy_fixed_scalar_62> +
            sventt::LazyRadixTwoScalar::TransformLength<std::uint64_t{1}
                                                        << 10> +
            sventt::LazyRadixTwoScalar::StageLength<std::uint64_t{1} << 6>>,
        sventt::LazyRadixTwoScalar::Layer<
            sventt::LazyRadixTwoScalar::ModularMultiplier<
                lazy_padic_scalar_62> +
            sventt::LazyRadixTwoScalar::TransformLength<std::uint64_t{1}
                                                        << 10> +
            sventt::LazyRadixTwoScalar::StageLength<std::uint64_t{1} << 5>>,
        sventt::LazyRadixTwoScalar::Layer<
            sventt::LazyRadixTwoScalar::ModularMultiplier<
                lazy_fixed_scalar_62> +
            sventt::LazyRadixTwoScalar::TransformLength<std::uint64_t{1}
                                                        << 10> +
            sventt::LazyRadixTwoScalar::StageLength<std::uint64_t{1} << 4>>,
        sventt::LazyRadixTwoScalar::Layer<
            sventt::LazyRadixTwoScalar::ModularMultiplier<
                lazy_padic_scalar_62> +
            sventt::LazyRadixTwoScalar::TransformLength<std::uint64_t{1}
                                                        << 10> +
            sventt::LazyRadixTwoScalar::StageLength<std::uint64_t{1} << 3>>,
        sventt::LazyRadixTwoScalar::Layer<
            sventt::LazyRadixTwoScalar::ModularMultiplier<
                lazy_fixed_scalar_62> +
            sventt::LazyRadixTwoScalar::TransformLength<std::uint64_t{1}
                                                        << 10> +
            sventt::LazyRadixTwoScalar::StageLength<std::uint64_t{1} << 2>>,
        sventt::LazyRadixTwoScalar::Layer<
            sventt::LazyRadixTwoScalar::ModularMultiplier<
                lazy_padic_scalar_62> +
            sventt::LazyRadixTwoScalar::TransformLength<std::uint64_t{1}
                                                        << 10> +
            sventt::LazyRadixTwoScalar::StageLength<std::uint64_t{1} << 1> +
            sventt::LazyRadixTwoScalar::InverseFactor<std::uint64_t{1}
                                                      << 10>>>>;

using scalar_r4_m64_padic = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_62_type> +
    sventt::IterativeNTT::TransformLength<std::uint64_t{1} << 6> +
    sventt::IterativeNTT::Layers<
        sventt::LazyRadixFourScalar::Layer<
            sventt::LazyRadixFourScalar::ModularMultiplier<
                lazy_padic_scalar_62> +
            sventt::LazyRadixFourScalar::TransformLength<std::uint64_t{1}
                                                         << 6> +
            sventt::LazyRadixFourScalar::StageLength<std::uint64_t{1} << 6>>,
        sventt::LazyRadixFourScalar::Layer<
            sventt::LazyRadixFourScalar::ModularMultiplier<
                lazy_padic_scalar_62> +
            sventt::LazyRadixFourScalar::TransformLength<std::uint64_t{1}
                                                         << 6> +
            sventt::LazyRadixFourScalar::StageLength<std::uint64_t{1} << 4>>,
        sventt::LazyRadixFourScalar::Layer<
            sventt::LazyRadixFourScalar::ModularMultiplier<
                lazy_padic_scalar_62> +
            sventt::LazyRadixFourScalar::TransformLength<std::uint64_t{1}
                                                         << 6> +
            sventt::LazyRadixFourScalar::StageLength<std::uint64_t{1} << 2> +
            sventt::LazyRadixFourScalar::InverseFactor<std::uint64_t{1}
                                                       << 6>>>>;

using scalar_r4_m1024_fixed = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_62_type> +
    sventt::IterativeNTT::TransformLength<std::uint64_t{1} << 10> +
    sventt::IterativeNTT::Layers<
        sventt::LazyRadixFourScalar::Layer<
            sventt::LazyRadixFourScalar::ModularMultiplier<
                lazy_fixed_scalar_62> +
            sventt::LazyRadixFourScalar::TransformLength<std::uint64_t{1}
                                                         << 10> +
            sventt::LazyRadixFourScalar::StageLength<std::uint64_t{1} << 10>>,
        sventt::LazyRadixFourScalar::Layer<
            sventt::LazyRadixFourScalar::ModularMultiplier<
                lazy_fixed_scalar_62> +
            sventt::LazyRadixFourScalar::TransformLength<std::uint64_t{1}
                                                         << 10> +
            sventt::LazyRadixFourScalar::StageLength<std::uint64_t{1} << 8>>,
        sventt::LazyRadixFourScalar::Layer<
            sventt::LazyRadixFourScalar::ModularMultiplier<
                lazy_fixed_scalar_62> +
            sventt::LazyRadixFourScalar::TransformLength<std::uint64_t{1}
                                                         << 10> +
            sventt::LazyRadixFourScalar::StageLength<std::uint64_t{1} << 6>>,
        sventt::LazyRadixFourScalar::Layer<
            sventt::LazyRadixFourScalar::ModularMultiplier<
                lazy_fixed_scalar_62> +
            sventt::LazyRadixFourScalar::TransformLength<std::uint64_t{1}
                                                         << 10> +
            sventt::LazyRadixFourScalar::StageLength<std::uint64_t{1} << 4>>,
        sventt::LazyRadixFourScalar::Layer<
            sventt::LazyRadixFourScalar::ModularMultiplier<
                lazy_fixed_scalar_62> +
            sventt::LazyRadixFourScalar::TransformLength<std::uint64_t{1}
                                                         << 10> +
            sventt::LazyRadixFourScalar::StageLength<std::uint64_t{1} << 2> +
            sventt::LazyRadixFourScalar::InverseFactor<std::uint64_t{1}
                                                       << 10>>>>;

using scalar_r8_m64_padic = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_62_type> +
    sventt::IterativeNTT::TransformLength<std::uint64_t{1} << 6> +
    sventt::IterativeNTT::Layers<
        sventt::LazyRadixEightScalar::Layer<
            sventt::LazyRadixEightScalar::ModularMultiplier<
                lazy_padic_scalar_62> +
            sventt::LazyRadixEightScalar::TransformLength<std::uint64_t{1}
                                                          << 6> +
            sventt::LazyRadixEightScalar::StageLength<std::uint64_t{1} << 6>>,
        sventt::LazyRadixEightScalar::Layer<
            sventt::LazyRadixEightScalar::ModularMultiplier<
                lazy_padic_scalar_62> +
            sventt::LazyRadixEightScalar::TransformLength<std::uint64_t{1}
                                                          << 6> +
            sventt::LazyRadixEightScalar::StageLength<std::uint64_t{1} << 3> +
            sventt::LazyRadixEightScalar::InverseFactor<std::uint64_t{1}
                                                        << 6>>>>;

using scalar_r8_m512_fixed = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_62_type> +
    sventt::IterativeNTT::TransformLength<std::uint64_t{1} << 9> +
    sventt::IterativeNTT::Layers<
        sventt::LazyRadixEightScalar::Layer<
            sventt::LazyRadixEightScalar::ModularMultiplier<
                lazy_fixed_scalar_62> +
            sventt::LazyRadixEightScalar::TransformLength<std::uint64_t{1}
                                                          << 9> +
            sventt::LazyRadixEightScalar::StageLength<std::uint64_t{1} << 9>>,
        sventt::LazyRadixEightScalar::Layer<
            sventt::LazyRadixEightScalar::ModularMultiplier<
                lazy_fixed_scalar_62> +
            sventt::LazyRadixEightScalar::TransformLength<std::uint64_t{1}
                                                          << 9> +
            sventt::LazyRadixEightScalar::StageLength<std::uint64_t{1} << 6>>,
        sventt::LazyRadixEightScalar::Layer<
            sventt::LazyRadixEightScalar::ModularMultiplier<
                lazy_fixed_scalar_62> +
            sventt::LazyRadixEightScalar::TransformLength<std::uint64_t{1}
                                                          << 9> +
            sventt::LazyRadixEightScalar::StageLength<std::uint64_t{1} << 3> +
            sventt::LazyRadixEightScalar::InverseFactor<std::uint64_t{1}
                                                        << 9>>>>;

using scalar_mixed_m256 = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_62_type> +
    sventt::IterativeNTT::TransformLength<std::uint64_t{1} << 8> +
    sventt::IterativeNTT::Layers<
        sventt::LazyRadixFourScalar::Layer<
            sventt::LazyRadixFourScalar::ModularMultiplier<
                lazy_fixed_scalar_62> +
            sventt::LazyRadixFourScalar::TransformLength<std::uint64_t{1}
                                                         << 8> +
            sventt::LazyRadixFourScalar::StageLength<std::uint64_t{1} << 8>>,
        sventt::LazyRadixFourScalar::Layer<
            sventt::LazyRadixFourScalar::ModularMultiplier<
                lazy_padic_scalar_62> +
            sventt::LazyRadixFourScalar::TransformLength<std::uint64_t{1}
                                                         << 8> +
            sventt::LazyRadixFourScalar::StageLength<std::uint64_t{1} << 6>>,
        sventt::LazyRadixTwoScalar::Layer<
            sventt::LazyRadixTwoScalar::ModularMultiplier<
                lazy_fixed_scalar_62> +
            sventt::LazyRadixTwoScalar::TransformLength<std::uint64_t{1} << 8> +
            sventt::LazyRadixTwoScalar::StageLength<std::uint64_t{1} << 4>>,
        sventt::LazyRadixEightScalar::Layer<
            sventt::LazyRadixEightScalar::ModularMultiplier<
                lazy_padic_scalar_62> +
            sventt::LazyRadixEightScalar::TransformLength<std::uint64_t{1}
                                                          << 8> +
            sventt::LazyRadixEightScalar::StageLength<std::uint64_t{1} << 3> +
            sventt::LazyRadixEightScalar::InverseFactor<std::uint64_t{1}
                                                        << 8>>>>;

using scalar_63_r2_m64_mixed = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_63_type> +
    sventt::IterativeNTT::TransformLength<std::uint64_t{1} << 6> +
    sventt::IterativeNTT::Layers<
        sventt::LazyRadixTwoScalar::Layer<
            sventt::LazyRadixTwoScalar::ModularMultiplier<
                lazy_fixed_scalar_63> +
            sventt::LazyRadixTwoScalar::TransformLength<std::uint64_t{1} << 6> +
            sventt::LazyRadixTwoScalar::StageLength<std::uint64_t{1} << 6>>,
        sventt::LazyRadixTwoScalar::Layer<
            sventt::LazyRadixTwoScalar::ModularMultiplier<
                lazy_padic_scalar_63> +
            sventt::LazyRadixTwoScalar::TransformLength<std::uint64_t{1} << 6> +
            sventt::LazyRadixTwoScalar::StageLength<std::uint64_t{1} << 5>>,
        sventt::LazyRadixTwoScalar::Layer<
            sventt::LazyRadixTwoScalar::ModularMultiplier<
                lazy_fixed_scalar_63> +
            sventt::LazyRadixTwoScalar::TransformLength<std::uint64_t{1} << 6> +
            sventt::LazyRadixTwoScalar::StageLength<std::uint64_t{1} << 4>>,
        sventt::LazyRadixTwoScalar::Layer<
            sventt::LazyRadixTwoScalar::ModularMultiplier<
                lazy_padic_scalar_63> +
            sventt::LazyRadixTwoScalar::TransformLength<std::uint64_t{1} << 6> +
            sventt::LazyRadixTwoScalar::StageLength<std::uint64_t{1} << 3>>,
        sventt::LazyRadixTwoScalar::Layer<
            sventt::LazyRadixTwoScalar::ModularMultiplier<
                lazy_fixed_scalar_63> +
            sventt::LazyRadixTwoScalar::TransformLength<std::uint64_t{1} << 6> +
            sventt::LazyRadixTwoScalar::StageLength<std::uint64_t{1} << 2>>,
        sventt::LazyRadixTwoScalar::Layer<
            sventt::LazyRadixTwoScalar::ModularMultiplier<
                lazy_padic_scalar_63> +
            sventt::LazyRadixTwoScalar::TransformLength<std::uint64_t{1} << 6> +
            sventt::LazyRadixTwoScalar::StageLength<std::uint64_t{1} << 1> +
            sventt::LazyRadixTwoScalar::InverseFactor<std::uint64_t{1} << 6>>>>;

using scalar_63_r2_m256_fixed = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_63_type> +
    sventt::IterativeNTT::TransformLength<std::uint64_t{1} << 8> +
    sventt::IterativeNTT::Layers<
        sventt::LazyRadixTwoScalar::Layer<
            sventt::LazyRadixTwoScalar::ModularMultiplier<
                lazy_fixed_scalar_63> +
            sventt::LazyRadixTwoScalar::TransformLength<std::uint64_t{1} << 8> +
            sventt::LazyRadixTwoScalar::StageLength<std::uint64_t{1} << 8>>,
        sventt::LazyRadixTwoScalar::Layer<
            sventt::LazyRadixTwoScalar::ModularMultiplier<
                lazy_fixed_scalar_63> +
            sventt::LazyRadixTwoScalar::TransformLength<std::uint64_t{1} << 8> +
            sventt::LazyRadixTwoScalar::StageLength<std::uint64_t{1} << 7>>,
        sventt::LazyRadixTwoScalar::Layer<
            sventt::LazyRadixTwoScalar::ModularMultiplier<
                lazy_fixed_scalar_63> +
            sventt::LazyRadixTwoScalar::TransformLength<std::uint64_t{1} << 8> +
            sventt::LazyRadixTwoScalar::StageLength<std::uint64_t{1} << 6>>,
        sventt::LazyRadixTwoScalar::Layer<
            sventt::LazyRadixTwoScalar::ModularMultiplier<
                lazy_fixed_scalar_63> +
            sventt::LazyRadixTwoScalar::TransformLength<std::uint64_t{1} << 8> +
            sventt::LazyRadixTwoScalar::StageLength<std::uint64_t{1} << 5>>,
        sventt::LazyRadixTwoScalar::Layer<
            sventt::LazyRadixTwoScalar::ModularMultiplier<
                lazy_fixed_scalar_63> +
            sventt::LazyRadixTwoScalar::TransformLength<std::uint64_t{1} << 8> +
            sventt::LazyRadixTwoScalar::StageLength<std::uint64_t{1} << 4>>,
        sventt::LazyRadixTwoScalar::Layer<
            sventt::LazyRadixTwoScalar::ModularMultiplier<
                lazy_fixed_scalar_63> +
            sventt::LazyRadixTwoScalar::TransformLength<std::uint64_t{1} << 8> +
            sventt::LazyRadixTwoScalar::StageLength<std::uint64_t{1} << 3>>,
        sventt::LazyRadixTwoScalar::Layer<
            sventt::LazyRadixTwoScalar::ModularMultiplier<
                lazy_fixed_scalar_63> +
            sventt::LazyRadixTwoScalar::TransformLength<std::uint64_t{1} << 8> +
            sventt::LazyRadixTwoScalar::StageLength<std::uint64_t{1} << 2>>,
        sventt::LazyRadixTwoScalar::Layer<
            sventt::LazyRadixTwoScalar::ModularMultiplier<
                lazy_fixed_scalar_63> +
            sventt::LazyRadixTwoScalar::TransformLength<std::uint64_t{1} << 8> +
            sventt::LazyRadixTwoScalar::StageLength<std::uint64_t{1} << 1> +
            sventt::LazyRadixTwoScalar::InverseFactor<std::uint64_t{1} << 8>>>>;

using scalar_63_r4_m64_padic = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_63_type> +
    sventt::IterativeNTT::TransformLength<std::uint64_t{1} << 6> +
    sventt::IterativeNTT::Layers<
        sventt::LazyRadixFourScalar::Layer<
            sventt::LazyRadixFourScalar::ModularMultiplier<
                lazy_padic_scalar_63> +
            sventt::LazyRadixFourScalar::TransformLength<std::uint64_t{1}
                                                         << 6> +
            sventt::LazyRadixFourScalar::StageLength<std::uint64_t{1} << 6>>,
        sventt::LazyRadixFourScalar::Layer<
            sventt::LazyRadixFourScalar::ModularMultiplier<
                lazy_padic_scalar_63> +
            sventt::LazyRadixFourScalar::TransformLength<std::uint64_t{1}
                                                         << 6> +
            sventt::LazyRadixFourScalar::StageLength<std::uint64_t{1} << 4>>,
        sventt::LazyRadixFourScalar::Layer<
            sventt::LazyRadixFourScalar::ModularMultiplier<
                lazy_padic_scalar_63> +
            sventt::LazyRadixFourScalar::TransformLength<std::uint64_t{1}
                                                         << 6> +
            sventt::LazyRadixFourScalar::StageLength<std::uint64_t{1} << 2> +
            sventt::LazyRadixFourScalar::InverseFactor<std::uint64_t{1}
                                                       << 6>>>>;

using scalar_63_r8_m64_fixed = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_63_type> +
    sventt::IterativeNTT::TransformLength<std::uint64_t{1} << 6> +
    sventt::IterativeNTT::Layers<
        sventt::LazyRadixEightScalar::Layer<
            sventt::LazyRadixEightScalar::ModularMultiplier<
                lazy_fixed_scalar_63> +
            sventt::LazyRadixEightScalar::TransformLength<std::uint64_t{1}
                                                          << 6> +
            sventt::LazyRadixEightScalar::StageLength<std::uint64_t{1} << 6>>,
        sventt::LazyRadixEightScalar::Layer<
            sventt::LazyRadixEightScalar::ModularMultiplier<
                lazy_fixed_scalar_63> +
            sventt::LazyRadixEightScalar::TransformLength<std::uint64_t{1}
                                                          << 6> +
            sventt::LazyRadixEightScalar::StageLength<std::uint64_t{1} << 3> +
            sventt::LazyRadixEightScalar::InverseFactor<std::uint64_t{1}
                                                        << 6>>>>;

using scalar_63_mixed_m256 = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_63_type> +
    sventt::IterativeNTT::TransformLength<std::uint64_t{1} << 8> +
    sventt::IterativeNTT::Layers<
        sventt::LazyRadixFourScalar::Layer<
            sventt::LazyRadixFourScalar::ModularMultiplier<
                lazy_fixed_scalar_63> +
            sventt::LazyRadixFourScalar::TransformLength<std::uint64_t{1}
                                                         << 8> +
            sventt::LazyRadixFourScalar::StageLength<std::uint64_t{1} << 8>>,
        sventt::LazyRadixFourScalar::Layer<
            sventt::LazyRadixFourScalar::ModularMultiplier<
                lazy_padic_scalar_63> +
            sventt::LazyRadixFourScalar::TransformLength<std::uint64_t{1}
                                                         << 8> +
            sventt::LazyRadixFourScalar::StageLength<std::uint64_t{1} << 6>>,
        sventt::LazyRadixTwoScalar::Layer<
            sventt::LazyRadixTwoScalar::ModularMultiplier<
                lazy_fixed_scalar_63> +
            sventt::LazyRadixTwoScalar::TransformLength<std::uint64_t{1} << 8> +
            sventt::LazyRadixTwoScalar::StageLength<std::uint64_t{1} << 4>>,
        sventt::LazyRadixEightScalar::Layer<
            sventt::LazyRadixEightScalar::ModularMultiplier<
                lazy_padic_scalar_63> +
            sventt::LazyRadixEightScalar::TransformLength<std::uint64_t{1}
                                                          << 8> +
            sventt::LazyRadixEightScalar::StageLength<std::uint64_t{1} << 3> +
            sventt::LazyRadixEightScalar::InverseFactor<std::uint64_t{1}
                                                        << 8>>>>;

using scalar_recursive_m32 = sventt::RecursiveNTT::Layer<
    sventt::RecursiveNTT::ModulusType<modulus_62_type> +
    sventt::RecursiveNTT::TransformLength<std::uint64_t{1} << 5> +
    sventt::RecursiveNTT::OuterLayer<sventt::LazyRadixTwoScalar::Layer<
        sventt::LazyRadixTwoScalar::ModularMultiplier<lazy_padic_scalar_62> +
        sventt::LazyRadixTwoScalar::TransformLength<std::uint64_t{1} << 5> +
        sventt::LazyRadixTwoScalar::StageLength<std::uint64_t{1} << 5>>> +
    sventt::RecursiveNTT::InnerKernel<sventt::IterativeNTT::Layer<
        sventt::IterativeNTT::ModulusType<modulus_62_type> +
        sventt::IterativeNTT::TransformLength<std::uint64_t{1} << 4> +
        sventt::IterativeNTT::Layers<
            sventt::LazyRadixTwoScalar::Layer<
                sventt::LazyRadixTwoScalar::ModularMultiplier<
                    lazy_fixed_scalar_62> +
                sventt::LazyRadixTwoScalar::TransformLength<std::uint64_t{1}
                                                            << 4> +
                sventt::LazyRadixTwoScalar::StageLength<std::uint64_t{1} << 4>>,
            sventt::LazyRadixTwoScalar::Layer<
                sventt::LazyRadixTwoScalar::ModularMultiplier<
                    lazy_padic_scalar_62> +
                sventt::LazyRadixTwoScalar::TransformLength<std::uint64_t{1}
                                                            << 4> +
                sventt::LazyRadixTwoScalar::StageLength<std::uint64_t{1} << 3>>,
            sventt::LazyRadixTwoScalar::Layer<
                sventt::LazyRadixTwoScalar::ModularMultiplier<
                    lazy_fixed_scalar_62> +
                sventt::LazyRadixTwoScalar::TransformLength<std::uint64_t{1}
                                                            << 4> +
                sventt::LazyRadixTwoScalar::StageLength<std::uint64_t{1} << 2>>,
            sventt::LazyRadixTwoScalar::Layer<
                sventt::LazyRadixTwoScalar::ModularMultiplier<
                    lazy_padic_scalar_62> +
                sventt::LazyRadixTwoScalar::TransformLength<std::uint64_t{1}
                                                            << 4> +
                sventt::LazyRadixTwoScalar::StageLength<std::uint64_t{1} << 1> +
                sventt::LazyRadixTwoScalar::InverseFactor<std::uint64_t{1}
                                                          << 5>>>>>>;

TEST(LazyScalar, ModmulAndBounds) {
  static_assert(
      sventt::lazy::shoup_precompute_can_skip_exact<modulus_62_type, 2>());
  static_assert(!sventt::lazy::shoup_precompute_can_skip_exact<
                modulus_62_non_friendly_type, 2>());
  static_assert(
      !sventt::lazy::shoup_precompute_can_skip_exact<modulus_63_type, 1>());
  verify_scalar_modmul<lazy_fixed_scalar_62>(1);
  verify_scalar_modmul<lazy_padic_scalar_62>(2);
  verify_scalar_modmul<lazy_fixed_scalar_63>(3);
  verify_scalar_modmul<lazy_padic_scalar_63>(4);
  verify_scalar_precompute_lazy<lazy_fixed_scalar_62>(9);
  verify_scalar_precompute_lazy<lazy_padic_scalar_62>(10);
  verify_scalar_precompute_lazy<lazy_fixed_scalar_63>(11);
  verify_scalar_precompute_lazy<lazy_padic_scalar_63>(12);
  verify_scalar_layer_operations<lazy_fixed_scalar_62>(5);
  verify_scalar_layer_operations<lazy_padic_scalar_62>(6);
  verify_scalar_layer_operations<lazy_fixed_scalar_63>(7);
  verify_scalar_layer_operations<lazy_padic_scalar_63>(8);
}

TEST(LazyScalar, RadixTwoM64Fixed) { verify_transform<scalar_r2_m64_fixed>(); }
TEST(LazyScalar, RadixTwoM1024Mixed) {
  verify_transform<scalar_r2_m1024_mixed>();
}
TEST(LazyScalar, RadixFourM64Padic) { verify_transform<scalar_r4_m64_padic>(); }
TEST(LazyScalar, RadixFourM1024Fixed) {
  verify_transform<scalar_r4_m1024_fixed>();
}
TEST(LazyScalar, RadixEightM64Padic) {
  verify_transform<scalar_r8_m64_padic>();
}
TEST(LazyScalar, RadixEightM512Fixed) {
  verify_transform<scalar_r8_m512_fixed>();
}
TEST(LazyScalar, MixedM256) { verify_transform<scalar_mixed_m256>(); }
TEST(LazyScalar63, RadixTwoM64Mixed) {
  verify_transform<scalar_63_r2_m64_mixed>();
}
TEST(LazyScalar63, RadixTwoM256Fixed) {
  verify_transform<scalar_63_r2_m256_fixed>();
}
TEST(LazyScalar63, RadixFourM64Padic) {
  verify_transform<scalar_63_r4_m64_padic>();
}
TEST(LazyScalar63, RadixEightM64Fixed) {
  verify_transform<scalar_63_r8_m64_fixed>();
}
TEST(LazyScalar63, MixedM256) { verify_transform<scalar_63_mixed_m256>(); }
TEST(LazyScalar, RecursiveM32) { verify_transform<scalar_recursive_m32>(); }

#ifdef __AVX2__

using avx2_r2_m256_friendly = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_62_type> +
    sventt::IterativeNTT::TransformLength<std::uint64_t{1} << 8> +
    sventt::IterativeNTT::Layers<
        sventt::LazyRadixTwoAVX2::Layer<
            sventt::LazyRadixTwoAVX2::ModularMultiplier<lazy_friendly_avx2_62> +
            sventt::LazyRadixTwoAVX2::TransformLength<std::uint64_t{1} << 8> +
            sventt::LazyRadixTwoAVX2::StageLength<std::uint64_t{1} << 8> +
            sventt::LazyRadixTwoAVX2::InverseFactor<1>>,
        sventt::LazyRadixTwoAVX2::Layer<
            sventt::LazyRadixTwoAVX2::ModularMultiplier<lazy_friendly_avx2_62> +
            sventt::LazyRadixTwoAVX2::TransformLength<std::uint64_t{1} << 8> +
            sventt::LazyRadixTwoAVX2::StageLength<std::uint64_t{1} << 7> +
            sventt::LazyRadixTwoAVX2::InverseFactor<1> +
            sventt::LazyRadixTwoAVX2::TwiddleMode<
                sventt::TwiddleTableMode::multiplier_only>>,
        sventt::LazyRadixTwoAVX2::Layer<
            sventt::LazyRadixTwoAVX2::ModularMultiplier<lazy_friendly_avx2_62> +
            sventt::LazyRadixTwoAVX2::TransformLength<std::uint64_t{1} << 8> +
            sventt::LazyRadixTwoAVX2::StageLength<std::uint64_t{1} << 6> +
            sventt::LazyRadixTwoAVX2::InverseFactor<1>>,
        sventt::LazyRadixTwoAVX2::Layer<
            sventt::LazyRadixTwoAVX2::ModularMultiplier<lazy_friendly_avx2_62> +
            sventt::LazyRadixTwoAVX2::TransformLength<std::uint64_t{1} << 8> +
            sventt::LazyRadixTwoAVX2::StageLength<std::uint64_t{1} << 5> +
            sventt::LazyRadixTwoAVX2::InverseFactor<1> +
            sventt::LazyRadixTwoAVX2::TwiddleMode<
                sventt::TwiddleTableMode::multiplier_only>>,
        sventt::LazyRadixTwoAVX2::Layer<
            sventt::LazyRadixTwoAVX2::ModularMultiplier<lazy_friendly_avx2_62> +
            sventt::LazyRadixTwoAVX2::TransformLength<std::uint64_t{1} << 8> +
            sventt::LazyRadixTwoAVX2::StageLength<std::uint64_t{1} << 4> +
            sventt::LazyRadixTwoAVX2::InverseFactor<1>>,
        sventt::LazyRadixTwoAVX2::Layer<
            sventt::LazyRadixTwoAVX2::ModularMultiplier<lazy_friendly_avx2_62> +
            sventt::LazyRadixTwoAVX2::TransformLength<std::uint64_t{1} << 8> +
            sventt::LazyRadixTwoAVX2::StageLength<std::uint64_t{1} << 3> +
            sventt::LazyRadixTwoAVX2::InverseFactor<1>>,
        sventt::LazyRadixTwoAVX2::Layer<
            sventt::LazyRadixTwoAVX2::ModularMultiplier<lazy_friendly_avx2_62> +
            sventt::LazyRadixTwoAVX2::TransformLength<std::uint64_t{1} << 8> +
            sventt::LazyRadixTwoAVX2::StageLength<std::uint64_t{1} << 2> +
            sventt::LazyRadixTwoAVX2::InverseFactor<1>>,
        sventt::LazyRadixTwoAVX2::Layer<
            sventt::LazyRadixTwoAVX2::ModularMultiplier<lazy_friendly_avx2_62> +
            sventt::LazyRadixTwoAVX2::TransformLength<std::uint64_t{1} << 8> +
            sventt::LazyRadixTwoAVX2::StageLength<std::uint64_t{1} << 1> +
            sventt::LazyRadixTwoAVX2::InverseFactor<std::uint64_t{1} << 8> +
            sventt::LazyRadixTwoAVX2::TwiddleMode<
                sventt::TwiddleTableMode::multiplier_only>>>>;

using avx2_r4_m256_friendly = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_62_type> +
    sventt::IterativeNTT::TransformLength<std::uint64_t{1} << 8> +
    sventt::IterativeNTT::Layers<
        sventt::LazyRadixFourAVX2::Layer<
            sventt::LazyRadixFourAVX2::ModularMultiplier<
                lazy_friendly_avx2_62> +
            sventt::LazyRadixFourAVX2::TransformLength<std::uint64_t{1} << 8> +
            sventt::LazyRadixFourAVX2::StageLength<std::uint64_t{1} << 8> +
            sventt::LazyRadixFourAVX2::InverseFactor<1>>,
        sventt::LazyRadixFourAVX2::Layer<
            sventt::LazyRadixFourAVX2::ModularMultiplier<
                lazy_friendly_avx2_62> +
            sventt::LazyRadixFourAVX2::TransformLength<std::uint64_t{1} << 8> +
            sventt::LazyRadixFourAVX2::StageLength<std::uint64_t{1} << 6> +
            sventt::LazyRadixFourAVX2::InverseFactor<1> +
            sventt::LazyRadixFourAVX2::TwiddleMode<
                sventt::TwiddleTableMode::multiplier_only>>,
        sventt::LazyRadixFourAVX2::Layer<
            sventt::LazyRadixFourAVX2::ModularMultiplier<
                lazy_friendly_avx2_62> +
            sventt::LazyRadixFourAVX2::TransformLength<std::uint64_t{1} << 8> +
            sventt::LazyRadixFourAVX2::StageLength<std::uint64_t{1} << 4> +
            sventt::LazyRadixFourAVX2::InverseFactor<1>>,
        sventt::LazyRadixFourAVX2::Layer<
            sventt::LazyRadixFourAVX2::ModularMultiplier<
                lazy_friendly_avx2_62> +
            sventt::LazyRadixFourAVX2::TransformLength<std::uint64_t{1} << 8> +
            sventt::LazyRadixFourAVX2::StageLength<std::uint64_t{1} << 2> +
            sventt::LazyRadixFourAVX2::InverseFactor<std::uint64_t{1} << 8>>>>;

using avx2_r8_m512_friendly = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_62_type> +
    sventt::IterativeNTT::TransformLength<std::uint64_t{1} << 9> +
    sventt::IterativeNTT::Layers<
        sventt::LazyRadixEightAVX2::Layer<
            sventt::LazyRadixEightAVX2::ModularMultiplier<
                lazy_friendly_avx2_62> +
            sventt::LazyRadixEightAVX2::TransformLength<std::uint64_t{1} << 9> +
            sventt::LazyRadixEightAVX2::StageLength<std::uint64_t{1} << 9> +
            sventt::LazyRadixEightAVX2::InverseFactor<1> +
            sventt::LazyRadixEightAVX2::TwiddleMode<
                sventt::TwiddleTableMode::multiplier_only>>,
        sventt::LazyRadixEightAVX2::Layer<
            sventt::LazyRadixEightAVX2::ModularMultiplier<
                lazy_friendly_avx2_62> +
            sventt::LazyRadixEightAVX2::TransformLength<std::uint64_t{1} << 9> +
            sventt::LazyRadixEightAVX2::StageLength<std::uint64_t{1} << 6> +
            sventt::LazyRadixEightAVX2::InverseFactor<1>>,
        sventt::LazyRadixEightAVX2::Layer<
            sventt::LazyRadixEightAVX2::ModularMultiplier<
                lazy_friendly_avx2_62> +
            sventt::LazyRadixEightAVX2::TransformLength<std::uint64_t{1} << 9> +
            sventt::LazyRadixEightAVX2::StageLength<std::uint64_t{1} << 3> +
            sventt::LazyRadixEightAVX2::InverseFactor<std::uint64_t{1} << 9> +
            sventt::LazyRadixEightAVX2::TwiddleMode<
                sventt::TwiddleTableMode::multiplier_only>>>>;

using avx2_r2_m64_padic_nf = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_62_non_friendly_type> +
    sventt::IterativeNTT::TransformLength<std::uint64_t{1} << 6> +
    sventt::IterativeNTT::Layers<
        sventt::LazyRadixTwoAVX2::Layer<
            sventt::LazyRadixTwoAVX2::ModularMultiplier<lazy_padic_avx2_62_nf> +
            sventt::LazyRadixTwoAVX2::TransformLength<std::uint64_t{1} << 6> +
            sventt::LazyRadixTwoAVX2::StageLength<std::uint64_t{1} << 6> +
            sventt::LazyRadixTwoAVX2::InverseFactor<1>>,
        sventt::LazyRadixTwoAVX2::Layer<
            sventt::LazyRadixTwoAVX2::ModularMultiplier<lazy_padic_avx2_62_nf> +
            sventt::LazyRadixTwoAVX2::TransformLength<std::uint64_t{1} << 6> +
            sventt::LazyRadixTwoAVX2::StageLength<std::uint64_t{1} << 5> +
            sventt::LazyRadixTwoAVX2::InverseFactor<1> +
            sventt::LazyRadixTwoAVX2::TwiddleMode<
                sventt::TwiddleTableMode::multiplier_only>>,
        sventt::LazyRadixTwoAVX2::Layer<
            sventt::LazyRadixTwoAVX2::ModularMultiplier<lazy_padic_avx2_62_nf> +
            sventt::LazyRadixTwoAVX2::TransformLength<std::uint64_t{1} << 6> +
            sventt::LazyRadixTwoAVX2::StageLength<std::uint64_t{1} << 4> +
            sventt::LazyRadixTwoAVX2::InverseFactor<1>>,
        sventt::LazyRadixTwoAVX2::Layer<
            sventt::LazyRadixTwoAVX2::ModularMultiplier<lazy_padic_avx2_62_nf> +
            sventt::LazyRadixTwoAVX2::TransformLength<std::uint64_t{1} << 6> +
            sventt::LazyRadixTwoAVX2::StageLength<std::uint64_t{1} << 3> +
            sventt::LazyRadixTwoAVX2::InverseFactor<1> +
            sventt::LazyRadixTwoAVX2::TwiddleMode<
                sventt::TwiddleTableMode::multiplier_only>>,
        sventt::LazyRadixTwoAVX2::Layer<
            sventt::LazyRadixTwoAVX2::ModularMultiplier<lazy_padic_avx2_62_nf> +
            sventt::LazyRadixTwoAVX2::TransformLength<std::uint64_t{1} << 6> +
            sventt::LazyRadixTwoAVX2::StageLength<std::uint64_t{1} << 2> +
            sventt::LazyRadixTwoAVX2::InverseFactor<1>>,
        sventt::LazyRadixTwoAVX2::Layer<
            sventt::LazyRadixTwoAVX2::ModularMultiplier<lazy_padic_avx2_62_nf> +
            sventt::LazyRadixTwoAVX2::TransformLength<std::uint64_t{1} << 6> +
            sventt::LazyRadixTwoAVX2::StageLength<std::uint64_t{1} << 1> +
            sventt::LazyRadixTwoAVX2::InverseFactor<std::uint64_t{1} << 6>>>>;

using avx2_r2_m64_fixed = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_62_type> +
    sventt::IterativeNTT::TransformLength<std::uint64_t{1} << 6> +
    sventt::IterativeNTT::Layers<
        sventt::LazyRadixTwoAVX2::Layer<
            sventt::LazyRadixTwoAVX2::ModularMultiplier<lazy_fixed_avx2_62> +
            sventt::LazyRadixTwoAVX2::TransformLength<std::uint64_t{1} << 6> +
            sventt::LazyRadixTwoAVX2::StageLength<std::uint64_t{1} << 6> +
            sventt::LazyRadixTwoAVX2::InverseFactor<1>>,
        sventt::LazyRadixTwoAVX2::Layer<
            sventt::LazyRadixTwoAVX2::ModularMultiplier<lazy_fixed_avx2_62> +
            sventt::LazyRadixTwoAVX2::TransformLength<std::uint64_t{1} << 6> +
            sventt::LazyRadixTwoAVX2::StageLength<std::uint64_t{1} << 5> +
            sventt::LazyRadixTwoAVX2::InverseFactor<1> +
            sventt::LazyRadixTwoAVX2::TwiddleMode<
                sventt::TwiddleTableMode::multiplier_only>>,
        sventt::LazyRadixTwoAVX2::Layer<
            sventt::LazyRadixTwoAVX2::ModularMultiplier<lazy_fixed_avx2_62> +
            sventt::LazyRadixTwoAVX2::TransformLength<std::uint64_t{1} << 6> +
            sventt::LazyRadixTwoAVX2::StageLength<std::uint64_t{1} << 4> +
            sventt::LazyRadixTwoAVX2::InverseFactor<1>>,
        sventt::LazyRadixTwoAVX2::Layer<
            sventt::LazyRadixTwoAVX2::ModularMultiplier<lazy_fixed_avx2_62> +
            sventt::LazyRadixTwoAVX2::TransformLength<std::uint64_t{1} << 6> +
            sventt::LazyRadixTwoAVX2::StageLength<std::uint64_t{1} << 3> +
            sventt::LazyRadixTwoAVX2::InverseFactor<1> +
            sventt::LazyRadixTwoAVX2::TwiddleMode<
                sventt::TwiddleTableMode::multiplier_only>>,
        sventt::LazyRadixTwoAVX2::Layer<
            sventt::LazyRadixTwoAVX2::ModularMultiplier<lazy_fixed_avx2_62> +
            sventt::LazyRadixTwoAVX2::TransformLength<std::uint64_t{1} << 6> +
            sventt::LazyRadixTwoAVX2::StageLength<std::uint64_t{1} << 2> +
            sventt::LazyRadixTwoAVX2::InverseFactor<1>>,
        sventt::LazyRadixTwoAVX2::Layer<
            sventt::LazyRadixTwoAVX2::ModularMultiplier<lazy_fixed_avx2_62> +
            sventt::LazyRadixTwoAVX2::TransformLength<std::uint64_t{1} << 6> +
            sventt::LazyRadixTwoAVX2::StageLength<std::uint64_t{1} << 1> +
            sventt::LazyRadixTwoAVX2::InverseFactor<std::uint64_t{1} << 6>>>>;

using avx2_63_r2_m64_friendly = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_63_type> +
    sventt::IterativeNTT::TransformLength<std::uint64_t{1} << 6> +
    sventt::IterativeNTT::Layers<
        sventt::LazyRadixTwoAVX2::Layer<
            sventt::LazyRadixTwoAVX2::ModularMultiplier<lazy_friendly_avx2_63> +
            sventt::LazyRadixTwoAVX2::TransformLength<std::uint64_t{1} << 6> +
            sventt::LazyRadixTwoAVX2::StageLength<std::uint64_t{1} << 6> +
            sventt::LazyRadixTwoAVX2::InverseFactor<1>>,
        sventt::LazyRadixTwoAVX2::Layer<
            sventt::LazyRadixTwoAVX2::ModularMultiplier<lazy_friendly_avx2_63> +
            sventt::LazyRadixTwoAVX2::TransformLength<std::uint64_t{1} << 6> +
            sventt::LazyRadixTwoAVX2::StageLength<std::uint64_t{1} << 5> +
            sventt::LazyRadixTwoAVX2::InverseFactor<1> +
            sventt::LazyRadixTwoAVX2::TwiddleMode<
                sventt::TwiddleTableMode::multiplier_only>>,
        sventt::LazyRadixTwoAVX2::Layer<
            sventt::LazyRadixTwoAVX2::ModularMultiplier<lazy_friendly_avx2_63> +
            sventt::LazyRadixTwoAVX2::TransformLength<std::uint64_t{1} << 6> +
            sventt::LazyRadixTwoAVX2::StageLength<std::uint64_t{1} << 4> +
            sventt::LazyRadixTwoAVX2::InverseFactor<1>>,
        sventt::LazyRadixTwoAVX2::Layer<
            sventt::LazyRadixTwoAVX2::ModularMultiplier<lazy_friendly_avx2_63> +
            sventt::LazyRadixTwoAVX2::TransformLength<std::uint64_t{1} << 6> +
            sventt::LazyRadixTwoAVX2::StageLength<std::uint64_t{1} << 3> +
            sventt::LazyRadixTwoAVX2::InverseFactor<1> +
            sventt::LazyRadixTwoAVX2::TwiddleMode<
                sventt::TwiddleTableMode::multiplier_only>>,
        sventt::LazyRadixTwoAVX2::Layer<
            sventt::LazyRadixTwoAVX2::ModularMultiplier<lazy_friendly_avx2_63> +
            sventt::LazyRadixTwoAVX2::TransformLength<std::uint64_t{1} << 6> +
            sventt::LazyRadixTwoAVX2::StageLength<std::uint64_t{1} << 2> +
            sventt::LazyRadixTwoAVX2::InverseFactor<1> +
            sventt::LazyRadixTwoAVX2::TwiddleMode<
                sventt::TwiddleTableMode::multiplier_only>>,
        sventt::LazyRadixTwoAVX2::Layer<
            sventt::LazyRadixTwoAVX2::ModularMultiplier<lazy_friendly_avx2_63> +
            sventt::LazyRadixTwoAVX2::TransformLength<std::uint64_t{1} << 6> +
            sventt::LazyRadixTwoAVX2::StageLength<std::uint64_t{1} << 1> +
            sventt::LazyRadixTwoAVX2::InverseFactor<std::uint64_t{1} << 6>>>>;

using avx2_63_r4_m64_friendly = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_63_type> +
    sventt::IterativeNTT::TransformLength<std::uint64_t{1} << 6> +
    sventt::IterativeNTT::Layers<
        sventt::LazyRadixFourAVX2::Layer<
            sventt::LazyRadixFourAVX2::ModularMultiplier<
                lazy_friendly_avx2_63> +
            sventt::LazyRadixFourAVX2::TransformLength<std::uint64_t{1} << 6> +
            sventt::LazyRadixFourAVX2::StageLength<std::uint64_t{1} << 6> +
            sventt::LazyRadixFourAVX2::InverseFactor<1>>,
        sventt::LazyRadixFourAVX2::Layer<
            sventt::LazyRadixFourAVX2::ModularMultiplier<
                lazy_friendly_avx2_63> +
            sventt::LazyRadixFourAVX2::TransformLength<std::uint64_t{1} << 6> +
            sventt::LazyRadixFourAVX2::StageLength<std::uint64_t{1} << 4> +
            sventt::LazyRadixFourAVX2::InverseFactor<1> +
            sventt::LazyRadixFourAVX2::TwiddleMode<
                sventt::TwiddleTableMode::multiplier_only>>,
        sventt::LazyRadixFourAVX2::Layer<
            sventt::LazyRadixFourAVX2::ModularMultiplier<
                lazy_friendly_avx2_63> +
            sventt::LazyRadixFourAVX2::TransformLength<std::uint64_t{1} << 6> +
            sventt::LazyRadixFourAVX2::StageLength<std::uint64_t{1} << 2> +
            sventt::LazyRadixFourAVX2::InverseFactor<std::uint64_t{1} << 6>>>>;

using avx2_63_r8_m64_friendly = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_63_type> +
    sventt::IterativeNTT::TransformLength<std::uint64_t{1} << 6> +
    sventt::IterativeNTT::Layers<
        sventt::LazyRadixEightAVX2::Layer<
            sventt::LazyRadixEightAVX2::ModularMultiplier<
                lazy_friendly_avx2_63> +
            sventt::LazyRadixEightAVX2::TransformLength<std::uint64_t{1} << 6> +
            sventt::LazyRadixEightAVX2::StageLength<std::uint64_t{1} << 6> +
            sventt::LazyRadixEightAVX2::InverseFactor<1>>,
        sventt::LazyRadixEightAVX2::Layer<
            sventt::LazyRadixEightAVX2::ModularMultiplier<
                lazy_friendly_avx2_63> +
            sventt::LazyRadixEightAVX2::TransformLength<std::uint64_t{1} << 6> +
            sventt::LazyRadixEightAVX2::StageLength<std::uint64_t{1} << 3> +
            sventt::LazyRadixEightAVX2::InverseFactor<std::uint64_t{1} << 6> +
            sventt::LazyRadixEightAVX2::TwiddleMode<
                sventt::TwiddleTableMode::multiplier_only>>>>;

using avx2_recursive_m64_friendly = sventt::RecursiveNTT::Layer<
    sventt::RecursiveNTT::ModulusType<modulus_62_type> +
    sventt::RecursiveNTT::TransformLength<std::uint64_t{1} << 6> +
    sventt::RecursiveNTT::OuterLayer<sventt::LazyRadixTwoAVX2::Layer<
        sventt::LazyRadixTwoAVX2::ModularMultiplier<lazy_friendly_avx2_62> +
        sventt::LazyRadixTwoAVX2::TransformLength<std::uint64_t{1} << 6> +
        sventt::LazyRadixTwoAVX2::StageLength<std::uint64_t{1} << 6> +
        sventt::LazyRadixTwoAVX2::InverseFactor<1>>> +
    sventt::RecursiveNTT::InnerKernel<sventt::IterativeNTT::Layer<
        sventt::IterativeNTT::ModulusType<modulus_62_type> +
        sventt::IterativeNTT::TransformLength<std::uint64_t{1} << 5> +
        sventt::IterativeNTT::Layers<
            sventt::LazyRadixTwoAVX2::Layer<
                sventt::LazyRadixTwoAVX2::ModularMultiplier<
                    lazy_friendly_avx2_62> +
                sventt::LazyRadixTwoAVX2::TransformLength<std::uint64_t{1}
                                                          << 5> +
                sventt::LazyRadixTwoAVX2::StageLength<std::uint64_t{1} << 5> +
                sventt::LazyRadixTwoAVX2::InverseFactor<1>>,
            sventt::LazyRadixTwoAVX2::Layer<
                sventt::LazyRadixTwoAVX2::ModularMultiplier<
                    lazy_friendly_avx2_62> +
                sventt::LazyRadixTwoAVX2::TransformLength<std::uint64_t{1}
                                                          << 5> +
                sventt::LazyRadixTwoAVX2::StageLength<std::uint64_t{1} << 4> +
                sventt::LazyRadixTwoAVX2::InverseFactor<1> +
                sventt::LazyRadixTwoAVX2::TwiddleMode<
                    sventt::TwiddleTableMode::multiplier_only>>,
            sventt::LazyRadixTwoAVX2::Layer<
                sventt::LazyRadixTwoAVX2::ModularMultiplier<
                    lazy_friendly_avx2_62> +
                sventt::LazyRadixTwoAVX2::TransformLength<std::uint64_t{1}
                                                          << 5> +
                sventt::LazyRadixTwoAVX2::StageLength<std::uint64_t{1} << 3> +
                sventt::LazyRadixTwoAVX2::InverseFactor<1>>,
            sventt::LazyRadixTwoAVX2::Layer<
                sventt::LazyRadixTwoAVX2::ModularMultiplier<
                    lazy_friendly_avx2_62> +
                sventt::LazyRadixTwoAVX2::TransformLength<std::uint64_t{1}
                                                          << 5> +
                sventt::LazyRadixTwoAVX2::StageLength<std::uint64_t{1} << 2> +
                sventt::LazyRadixTwoAVX2::InverseFactor<1> +
                sventt::LazyRadixTwoAVX2::TwiddleMode<
                    sventt::TwiddleTableMode::multiplier_only>>,
            sventt::LazyRadixTwoAVX2::Layer<
                sventt::LazyRadixTwoAVX2::ModularMultiplier<
                    lazy_friendly_avx2_62> +
                sventt::LazyRadixTwoAVX2::TransformLength<std::uint64_t{1}
                                                          << 5> +
                sventt::LazyRadixTwoAVX2::StageLength<std::uint64_t{1} << 1> +
                sventt::LazyRadixTwoAVX2::InverseFactor<std::uint64_t{1}
                                                        << 6>>>>>>;

TEST(LazyAVX2, ModmulAndBounds) {
  verify_avx2_modmul<lazy_fixed_avx2_62>();
  verify_avx2_modmul<lazy_friendly_avx2_62>();
  verify_avx2_modmul<lazy_padic_avx2_62_nf>();
  verify_avx2_modmul<lazy_friendly_avx2_63>();
  verify_avx2_butterflies<lazy_fixed_avx2_62>();
  verify_avx2_butterflies<lazy_friendly_avx2_62>();
  verify_avx2_butterflies<lazy_padic_avx2_62_nf>();
  verify_avx2_butterflies<lazy_friendly_avx2_63>();
}

TEST(LazyAVX2, RadixTwoM256Friendly) {
  verify_transform<avx2_r2_m256_friendly>();
}
TEST(LazyAVX2, RadixFourM256Friendly) {
  verify_transform<avx2_r4_m256_friendly>();
}
TEST(LazyAVX2, RadixEightM512Friendly) {
  verify_transform<avx2_r8_m512_friendly>();
}
TEST(LazyAVX2, RadixTwoM64PadicNonFriendly) {
  verify_transform<avx2_r2_m64_padic_nf>();
}
TEST(LazyAVX2, RadixTwoM64Fixed) { verify_transform<avx2_r2_m64_fixed>(); }
TEST(LazyAVX2_63, RadixTwoM64Friendly) {
  verify_transform<avx2_63_r2_m64_friendly>();
}
TEST(LazyAVX2_63, RadixFourM64Friendly) {
  verify_transform<avx2_63_r4_m64_friendly>();
}
TEST(LazyAVX2_63, RadixEightM64Friendly) {
  verify_transform<avx2_63_r8_m64_friendly>();
}
TEST(LazyAVX2, RecursiveM64Friendly) {
  verify_transform<avx2_recursive_m64_friendly>();
}
TEST(LazyAVX2, Full64RejectedByLazyTrait) {
  EXPECT_FALSE(sventt::lazy::supports_modulus<modulus_64_type>());
  EXPECT_EQ(sventt::lazy::get_default_bound<modulus_64_type>(), UINT64_C(0));
  using modmul_type = sventt::PAdic64AVX2<modulus_64_type>;
  constexpr std::uint64_t N{modulus_64_type::get_modulus()};
  std::default_random_engine rng{9};
  std::uniform_int_distribution<std::uint64_t> dist{UINT64_C(0), N - 1};
  for (std::uint64_t i{}; i < UINT64_C(200); ++i) {
    const std::uint64_t a{dist(rng)}, b{dist(rng)};
    const __m256i va{sventt::avx2::set1(a)};
    const __m256i vb{sventt::avx2::set1(b)};
    const std::uint64_t expected{
        modulus_64_type::multiply(modulus_64_type::multiply(a, b),
                                  modmul_type::from_montgomery(UINT64_C(1)))};
    EXPECT_EQ(lane_value(modmul_type::multiply(va, vb), 0), expected);
  }
}

#endif

} // namespace

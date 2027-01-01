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

template <class modulus_type, class modmul_type>
std::uint64_t expected_product(const std::uint64_t a, const std::uint64_t b) {
  constexpr std::uint64_t N{modulus_type::get_modulus()};
  const std::uint64_t plain{modulus_type::multiply(a % N, b % N)};
  return modulus_type::multiply(plain,
                                modmul_type::from_montgomery(UINT64_C(1)));
}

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

TEST(LazyCrossISA, Full64RejectedByTrait) {
  EXPECT_FALSE(sventt::lazy::supports_modulus<modulus_64_type>());
  EXPECT_EQ(sventt::lazy::get_default_bound<modulus_64_type>(), UINT64_C(0));
}

#ifdef __AVX512F__

using lazy_fixed_avx512_62 = sventt::LazyFixedPoint64AVX512::Layer<
    sventt::LazyFixedPoint64AVX512::ModulusType<modulus_62_type>>;
using lazy_padic_avx512_62 = sventt::LazyPAdic64AVX512::Layer<
    sventt::LazyPAdic64AVX512::ModulusType<modulus_62_type>>;
using lazy_padic_avx512_63 = sventt::LazyPAdic64AVX512::Layer<
    sventt::LazyPAdic64AVX512::ModulusType<modulus_63_type>>;
using lazy_interleave_avx512_62 = sventt::LazyPAdicInterleave64AVX512::Layer<
    sventt::LazyPAdicInterleave64AVX512::ModulusType<modulus_62_type>>;
using lazy_interleave_avx512_63 = sventt::LazyPAdicInterleave64AVX512::Layer<
    sventt::LazyPAdicInterleave64AVX512::ModulusType<modulus_63_type>>;

static_assert(lazy_fixed_avx512_62::get_bound() == 2);
static_assert(lazy_padic_avx512_63::get_bound() == 1);
static_assert(
    sventt::LazyRadixTwoAVX512::Layer<
        sventt::LazyRadixTwoAVX512::ModularMultiplier<lazy_padic_avx512_62> +
        sventt::LazyRadixTwoAVX512::TransformLength<std::uint64_t{1} << 3> +
        sventt::LazyRadixTwoAVX512::StageLength<std::uint64_t{1}
                                                << 3>>::get_bound() == 2);

std::uint64_t lane_value_avx512(const __m512i x, const std::uint64_t lane) {
  alignas(64) std::array<std::uint64_t, 8> values;
  sventt::avx512::store(values.data(), x);
  return values[lane];
}

template <class modmul_type> void verify_avx512_modmul() {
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
  for (std::uint64_t i{}; i < UINT64_C(200); ++i) {
    alignas(64) std::array<std::uint64_t, 8> as, bs, bps;
    std::ranges::generate(as, [&rng, &dist_a] { return dist_a(rng); });
    std::ranges::generate(bs, [&rng, &dist_b] { return dist_b(rng); });
    if (i == 0) {
      as[0] = 0;
      as[1] = max_a;
      as[2] = bound * N - 1;
      bs.fill(N - 1);
      bs[0] = 0;
    }
    for (std::uint64_t lane{}; lane < 8; ++lane) {
      bps[lane] = modmul_type::precompute(bs[lane]);
    }
    const __m512i va{sventt::avx512::load(as.data())};
    const __m512i vb{sventt::avx512::load(bs.data())};
    const __m512i vbp{sventt::avx512::load(bps.data())};
    const __m512i vpre{modmul_type::precompute(vb)};
    const __m512i vc{modmul_type::multiply_lazy(va, vb, vbp)};
    const __m512i vcn{modmul_type::multiply_normalize(va, vb, vbp)};
    for (std::uint64_t lane{}; lane < 8; ++lane) {
      EXPECT_EQ(lane_value_avx512(vpre, lane), bps[lane]);
      const std::uint64_t c{lane_value_avx512(vc, lane)};
      const std::uint64_t cn{lane_value_avx512(vcn, lane)};
      const std::uint64_t expected{
          expected_product<modulus_type, modmul_type>(as[lane], bs[lane])};
      EXPECT_LT(c, 2 * N);
      EXPECT_LT(cn, N);
      EXPECT_EQ(c % N, expected);
      EXPECT_EQ(cn, c % N);
      if constexpr (std::is_same_v<modmul_type,
                                   sventt::LazyFixedPoint64AVX512::Layer<
                                       sventt::LazyFixedPoint64AVX512::
                                           ModulusType<modulus_type>>>) {
        const unsigned __int128 exact{
            (static_cast<unsigned __int128>(bs[lane]) << 64) / N};
        EXPECT_EQ(bps[lane], static_cast<std::uint64_t>(exact));
      }
    }
  }
}

template <class modmul_type> void verify_avx512_butterflies() {
  using modulus_type = typename modmul_type::modulus_type;
  constexpr std::uint64_t N{modulus_type::get_modulus()};
  constexpr std::uint64_t bound{modmul_type::get_bound()};
  constexpr std::uint64_t step{bound * N};
  const std::uint64_t rm1{modmul_type::from_montgomery(UINT64_C(1))};

  std::default_random_engine rng{N + 1};
  std::uniform_int_distribution<std::uint64_t> dist_step{UINT64_C(0), step - 1};
  std::uniform_int_distribution<std::uint64_t> dist_N{UINT64_C(0), N - 1};
  for (std::uint64_t i{}; i < UINT64_C(80); ++i) {
    alignas(64) std::array<std::uint64_t, 8> x0s, x1s, ws, w0s, w1s;
    std::ranges::generate(x0s, [&rng, &dist_step] { return dist_step(rng); });
    std::ranges::generate(x1s, [&rng, &dist_step] { return dist_step(rng); });
    std::ranges::generate(ws, [&rng, &dist_N] { return dist_N(rng); });
    std::ranges::generate(w0s, [&rng, &dist_N] { return dist_N(rng); });
    std::ranges::generate(w1s, [&rng, &dist_N] { return dist_N(rng); });
    if (i == 0) {
      x0s.fill(step - 1);
      x1s.fill(0);
      ws.fill(N - 1);
    }
    const __m512i w{sventt::avx512::load(ws.data())};
    const __m512i wp{modmul_type::precompute(w)};
    const __m512i w0{sventt::avx512::load(w0s.data())};
    const __m512i w0p{modmul_type::precompute(w0)};
    const __m512i w1{sventt::avx512::load(w1s.data())};
    const __m512i w1p{modmul_type::precompute(w1)};

    {
      __m512i x0{sventt::avx512::load(x0s.data())},
          x1{sventt::avx512::load(x1s.data())};
      modmul_type::butterfly_forward(x0, x1);
      for (std::uint64_t lane{}; lane < 8; ++lane) {
        const std::uint64_t y0{lane_value_avx512(x0, lane)};
        const std::uint64_t y1{lane_value_avx512(x1, lane)};
        EXPECT_LT(y0, step);
        EXPECT_LT(y1, step);
        EXPECT_EQ(y0 % N, modulus_type::add(x0s[lane] % N, x1s[lane] % N));
        EXPECT_EQ(y1 % N, modulus_type::subtract(x0s[lane] % N, x1s[lane] % N));
      }
    }
    {
      __m512i x0{sventt::avx512::load(x0s.data())},
          x1{sventt::avx512::load(x1s.data())};
      modmul_type::butterfly_forward(x0, x1, w, wp);
      for (std::uint64_t lane{}; lane < 8; ++lane) {
        const std::uint64_t y0{lane_value_avx512(x0, lane)};
        const std::uint64_t y1{lane_value_avx512(x1, lane)};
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
      __m512i x0{sventt::avx512::load(x0s.data())},
          x1{sventt::avx512::load(x1s.data())};
      modmul_type::butterfly_forward(x0, x1, w0, w0p, w1, w1p);
      for (std::uint64_t lane{}; lane < 8; ++lane) {
        const std::uint64_t y0{lane_value_avx512(x0, lane)};
        const std::uint64_t y1{lane_value_avx512(x1, lane)};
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
      __m512i x0{sventt::avx512::load(x0s.data())},
          x1{sventt::avx512::load(x1s.data())};
      modmul_type::butterfly_inverse(x0, x1, w, wp);
      for (std::uint64_t lane{}; lane < 8; ++lane) {
        const std::uint64_t y0{lane_value_avx512(x0, lane)};
        const std::uint64_t y1{lane_value_avx512(x1, lane)};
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

using avx512_r2_m256_padic62 = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_62_type> +
    sventt::IterativeNTT::TransformLength<std::uint64_t{1} << 8> +
    sventt::IterativeNTT::Layers<
        sventt::LazyRadixTwoAVX512::Layer<
            sventt::LazyRadixTwoAVX512::ModularMultiplier<
                lazy_padic_avx512_62> +
            sventt::LazyRadixTwoAVX512::TransformLength<std::uint64_t{1} << 8> +
            sventt::LazyRadixTwoAVX512::StageLength<std::uint64_t{1} << 8>>,
        sventt::LazyRadixTwoAVX512::Layer<
            sventt::LazyRadixTwoAVX512::ModularMultiplier<
                lazy_padic_avx512_62> +
            sventt::LazyRadixTwoAVX512::TransformLength<std::uint64_t{1} << 8> +
            sventt::LazyRadixTwoAVX512::StageLength<std::uint64_t{1} << 7>>,
        sventt::LazyRadixTwoAVX512::Layer<
            sventt::LazyRadixTwoAVX512::ModularMultiplier<
                lazy_padic_avx512_62> +
            sventt::LazyRadixTwoAVX512::TransformLength<std::uint64_t{1} << 8> +
            sventt::LazyRadixTwoAVX512::StageLength<std::uint64_t{1} << 6>>,
        sventt::LazyRadixTwoAVX512::Layer<
            sventt::LazyRadixTwoAVX512::ModularMultiplier<
                lazy_padic_avx512_62> +
            sventt::LazyRadixTwoAVX512::TransformLength<std::uint64_t{1} << 8> +
            sventt::LazyRadixTwoAVX512::StageLength<std::uint64_t{1} << 5>>,
        sventt::LazyRadixTwoAVX512::Layer<
            sventt::LazyRadixTwoAVX512::ModularMultiplier<
                lazy_padic_avx512_62> +
            sventt::LazyRadixTwoAVX512::TransformLength<std::uint64_t{1} << 8> +
            sventt::LazyRadixTwoAVX512::StageLength<std::uint64_t{1} << 4>>,
        sventt::LazyRadixTwoAVX512::Layer<
            sventt::LazyRadixTwoAVX512::ModularMultiplier<
                lazy_padic_avx512_62> +
            sventt::LazyRadixTwoAVX512::TransformLength<std::uint64_t{1} << 8> +
            sventt::LazyRadixTwoAVX512::StageLength<std::uint64_t{1} << 3>>,
        sventt::LazyRadixTwoAVX512::Layer<
            sventt::LazyRadixTwoAVX512::ModularMultiplier<
                lazy_padic_avx512_62> +
            sventt::LazyRadixTwoAVX512::TransformLength<std::uint64_t{1} << 8> +
            sventt::LazyRadixTwoAVX512::StageLength<std::uint64_t{1} << 2>>,
        sventt::LazyRadixTwoAVX512::Layer<
            sventt::LazyRadixTwoAVX512::ModularMultiplier<
                lazy_padic_avx512_62> +
            sventt::LazyRadixTwoAVX512::TransformLength<std::uint64_t{1} << 8> +
            sventt::LazyRadixTwoAVX512::StageLength<std::uint64_t{1} << 1> +
            sventt::LazyRadixTwoAVX512::InverseFactor<std::uint64_t{1} << 8>>>>;

using avx512_r4_m256_padic62 = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_62_type> +
    sventt::IterativeNTT::TransformLength<std::uint64_t{1} << 8> +
    sventt::IterativeNTT::Layers<
        sventt::LazyRadixFourAVX512::Layer<
            sventt::LazyRadixFourAVX512::ModularMultiplier<
                lazy_padic_avx512_62> +
            sventt::LazyRadixFourAVX512::TransformLength<std::uint64_t{1}
                                                         << 8> +
            sventt::LazyRadixFourAVX512::StageLength<std::uint64_t{1} << 8>>,
        sventt::LazyRadixFourAVX512::Layer<
            sventt::LazyRadixFourAVX512::ModularMultiplier<
                lazy_padic_avx512_62> +
            sventt::LazyRadixFourAVX512::TransformLength<std::uint64_t{1}
                                                         << 8> +
            sventt::LazyRadixFourAVX512::StageLength<std::uint64_t{1} << 6>>,
        sventt::LazyRadixFourAVX512::Layer<
            sventt::LazyRadixFourAVX512::ModularMultiplier<
                lazy_padic_avx512_62> +
            sventt::LazyRadixFourAVX512::TransformLength<std::uint64_t{1}
                                                         << 8> +
            sventt::LazyRadixFourAVX512::StageLength<std::uint64_t{1} << 4>>,
        sventt::LazyRadixFourAVX512::Layer<
            sventt::LazyRadixFourAVX512::ModularMultiplier<
                lazy_padic_avx512_62> +
            sventt::LazyRadixFourAVX512::TransformLength<std::uint64_t{1}
                                                         << 8> +
            sventt::LazyRadixFourAVX512::StageLength<std::uint64_t{1} << 2> +
            sventt::LazyRadixFourAVX512::InverseFactor<std::uint64_t{1}
                                                       << 8>>>>;

using avx512_r8_m512_interleave62 = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_62_type> +
    sventt::IterativeNTT::TransformLength<std::uint64_t{1} << 9> +
    sventt::IterativeNTT::Layers<
        sventt::LazyRadixEightAVX512::Layer<
            sventt::LazyRadixEightAVX512::ModularMultiplier<
                lazy_interleave_avx512_62> +
            sventt::LazyRadixEightAVX512::TransformLength<std::uint64_t{1}
                                                          << 9> +
            sventt::LazyRadixEightAVX512::StageLength<std::uint64_t{1} << 9>>,
        sventt::LazyRadixEightAVX512::Layer<
            sventt::LazyRadixEightAVX512::ModularMultiplier<
                lazy_interleave_avx512_62> +
            sventt::LazyRadixEightAVX512::TransformLength<std::uint64_t{1}
                                                          << 9> +
            sventt::LazyRadixEightAVX512::StageLength<std::uint64_t{1} << 6>>,
        sventt::LazyRadixEightAVX512::Layer<
            sventt::LazyRadixEightAVX512::ModularMultiplier<
                lazy_interleave_avx512_62> +
            sventt::LazyRadixEightAVX512::TransformLength<std::uint64_t{1}
                                                          << 9> +
            sventt::LazyRadixEightAVX512::StageLength<std::uint64_t{1} << 3> +
            sventt::LazyRadixEightAVX512::InverseFactor<std::uint64_t{1}
                                                        << 9>>>>;

using avx512_63_r2_m64_padic = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_63_type> +
    sventt::IterativeNTT::TransformLength<std::uint64_t{1} << 6> +
    sventt::IterativeNTT::Layers<
        sventt::LazyRadixTwoAVX512::Layer<
            sventt::LazyRadixTwoAVX512::ModularMultiplier<
                lazy_padic_avx512_63> +
            sventt::LazyRadixTwoAVX512::TransformLength<std::uint64_t{1} << 6> +
            sventt::LazyRadixTwoAVX512::StageLength<std::uint64_t{1} << 6>>,
        sventt::LazyRadixTwoAVX512::Layer<
            sventt::LazyRadixTwoAVX512::ModularMultiplier<
                lazy_padic_avx512_63> +
            sventt::LazyRadixTwoAVX512::TransformLength<std::uint64_t{1} << 6> +
            sventt::LazyRadixTwoAVX512::StageLength<std::uint64_t{1} << 5>>,
        sventt::LazyRadixTwoAVX512::Layer<
            sventt::LazyRadixTwoAVX512::ModularMultiplier<
                lazy_padic_avx512_63> +
            sventt::LazyRadixTwoAVX512::TransformLength<std::uint64_t{1} << 6> +
            sventt::LazyRadixTwoAVX512::StageLength<std::uint64_t{1} << 4>>,
        sventt::LazyRadixTwoAVX512::Layer<
            sventt::LazyRadixTwoAVX512::ModularMultiplier<
                lazy_padic_avx512_63> +
            sventt::LazyRadixTwoAVX512::TransformLength<std::uint64_t{1} << 6> +
            sventt::LazyRadixTwoAVX512::StageLength<std::uint64_t{1} << 3>>,
        sventt::LazyRadixTwoAVX512::Layer<
            sventt::LazyRadixTwoAVX512::ModularMultiplier<
                lazy_padic_avx512_63> +
            sventt::LazyRadixTwoAVX512::TransformLength<std::uint64_t{1} << 6> +
            sventt::LazyRadixTwoAVX512::StageLength<std::uint64_t{1} << 2>>,
        sventt::LazyRadixTwoAVX512::Layer<
            sventt::LazyRadixTwoAVX512::ModularMultiplier<
                lazy_padic_avx512_63> +
            sventt::LazyRadixTwoAVX512::TransformLength<std::uint64_t{1} << 6> +
            sventt::LazyRadixTwoAVX512::StageLength<std::uint64_t{1} << 1> +
            sventt::LazyRadixTwoAVX512::InverseFactor<std::uint64_t{1} << 6>>>>;

using avx512_r2_m64_fixed62 = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_62_type> +
    sventt::IterativeNTT::TransformLength<std::uint64_t{1} << 6> +
    sventt::IterativeNTT::Layers<
        sventt::LazyRadixTwoAVX512::Layer<
            sventt::LazyRadixTwoAVX512::ModularMultiplier<
                lazy_fixed_avx512_62> +
            sventt::LazyRadixTwoAVX512::TransformLength<std::uint64_t{1} << 6> +
            sventt::LazyRadixTwoAVX512::StageLength<std::uint64_t{1} << 6>>,
        sventt::LazyRadixTwoAVX512::Layer<
            sventt::LazyRadixTwoAVX512::ModularMultiplier<
                lazy_fixed_avx512_62> +
            sventt::LazyRadixTwoAVX512::TransformLength<std::uint64_t{1} << 6> +
            sventt::LazyRadixTwoAVX512::StageLength<std::uint64_t{1} << 5>>,
        sventt::LazyRadixTwoAVX512::Layer<
            sventt::LazyRadixTwoAVX512::ModularMultiplier<
                lazy_fixed_avx512_62> +
            sventt::LazyRadixTwoAVX512::TransformLength<std::uint64_t{1} << 6> +
            sventt::LazyRadixTwoAVX512::StageLength<std::uint64_t{1} << 4>>,
        sventt::LazyRadixTwoAVX512::Layer<
            sventt::LazyRadixTwoAVX512::ModularMultiplier<
                lazy_fixed_avx512_62> +
            sventt::LazyRadixTwoAVX512::TransformLength<std::uint64_t{1} << 6> +
            sventt::LazyRadixTwoAVX512::StageLength<std::uint64_t{1} << 3>>,
        sventt::LazyRadixTwoAVX512::Layer<
            sventt::LazyRadixTwoAVX512::ModularMultiplier<
                lazy_fixed_avx512_62> +
            sventt::LazyRadixTwoAVX512::TransformLength<std::uint64_t{1} << 6> +
            sventt::LazyRadixTwoAVX512::StageLength<std::uint64_t{1} << 2>>,
        sventt::LazyRadixTwoAVX512::Layer<
            sventt::LazyRadixTwoAVX512::ModularMultiplier<
                lazy_fixed_avx512_62> +
            sventt::LazyRadixTwoAVX512::TransformLength<std::uint64_t{1} << 6> +
            sventt::LazyRadixTwoAVX512::StageLength<std::uint64_t{1} << 1> +
            sventt::LazyRadixTwoAVX512::InverseFactor<std::uint64_t{1} << 6>>>>;

TEST(LazyAVX512, ModmulAndBounds) {
  verify_avx512_modmul<lazy_fixed_avx512_62>();
  verify_avx512_modmul<lazy_padic_avx512_62>();
  verify_avx512_modmul<lazy_padic_avx512_63>();
  verify_avx512_modmul<lazy_interleave_avx512_62>();
  verify_avx512_modmul<lazy_interleave_avx512_63>();
  verify_avx512_butterflies<lazy_fixed_avx512_62>();
  verify_avx512_butterflies<lazy_padic_avx512_62>();
  verify_avx512_butterflies<lazy_padic_avx512_63>();
  verify_avx512_butterflies<lazy_interleave_avx512_62>();
  verify_avx512_butterflies<lazy_interleave_avx512_63>();
}

TEST(LazyAVX512, RadixTwoM256Padic) {
  verify_transform<avx512_r2_m256_padic62>();
}
TEST(LazyAVX512, RadixFourM256Padic) {
  verify_transform<avx512_r4_m256_padic62>();
}
TEST(LazyAVX512, RadixEightM512Interleave) {
  verify_transform<avx512_r8_m512_interleave62>();
}
TEST(LazyAVX512_63, RadixTwoM64Padic) {
  verify_transform<avx512_63_r2_m64_padic>();
}
TEST(LazyAVX512, RadixTwoM64Fixed) {
  verify_transform<avx512_r2_m64_fixed62>();
}

#endif

#ifdef __ARM_FEATURE_SVE

using lazy_fixed_sve_62 = sventt::LazyFixedPoint64SVE::Layer<
    sventt::LazyFixedPoint64SVE::ModulusType<modulus_62_type>>;
using lazy_padic_sve_62 = sventt::LazyPAdic64SVE::Layer<
    sventt::LazyPAdic64SVE::ModulusType<modulus_62_type>>;
using lazy_padic_sve_63 = sventt::LazyPAdic64SVE::Layer<
    sventt::LazyPAdic64SVE::ModulusType<modulus_63_type>>;
using lazy_padic_sve_62_nf = sventt::LazyPAdic64SVE::Layer<
    sventt::LazyPAdic64SVE::ModulusType<modulus_62_non_friendly_type>>;

static_assert(lazy_fixed_sve_62::get_bound() == 2);
static_assert(lazy_padic_sve_63::get_bound() == 1);
static_assert(
    sventt::LazyRadixTwoSVE::Layer<
        sventt::LazyRadixTwoSVE::ModularMultiplier<lazy_padic_sve_62> +
        sventt::LazyRadixTwoSVE::TransformLength<std::uint64_t{1} << 3> +
        sventt::LazyRadixTwoSVE::StageLength<std::uint64_t{1}
                                             << 3>>::get_bound() == 2);

std::uint64_t lane_value_sve(const svuint64_t x, const std::uint64_t lane) {
  alignas(64) std::array<std::uint64_t, 8> values{};
  svst1(svptrue_b8(), values.data(), x);
  return values[lane];
}

template <class modmul_type> void verify_sve_modmul() {
  using modulus_type = typename modmul_type::modulus_type;
  constexpr std::uint64_t N{modulus_type::get_modulus()};
  constexpr std::uint64_t bound{modmul_type::get_bound()};
  constexpr unsigned __int128 max_a_wide{
      static_cast<unsigned __int128>(2) * bound * N - 1};
  const std::uint64_t max_a{max_a_wide <= UINT64_MAX
                                ? static_cast<std::uint64_t>(max_a_wide)
                                : UINT64_MAX};
  const std::uint64_t lanes{svcntd()};
  ASSERT_LE(lanes, UINT64_C(8));

  std::default_random_engine rng{N};
  std::uniform_int_distribution<std::uint64_t> dist_a{UINT64_C(0), max_a};
  std::uniform_int_distribution<std::uint64_t> dist_b{UINT64_C(0), N - 1};
  for (std::uint64_t i{}; i < UINT64_C(200); ++i) {
    alignas(64) std::array<std::uint64_t, 8> as{}, bs{}, bps{};
    std::ranges::generate(as, [&rng, &dist_a] { return dist_a(rng); });
    std::ranges::generate(bs, [&rng, &dist_b] { return dist_b(rng); });
    if (i == 0) {
      as[0] = 0;
      as[1] = max_a;
      as[2] = bound * N - 1;
      bs.fill(N - 1);
      bs[0] = 0;
    }
    for (std::uint64_t lane{}; lane < lanes; ++lane) {
      bps[lane] = modmul_type::precompute(bs[lane]);
    }
    const svuint64_t va{svld1(svptrue_b8(), as.data())};
    const svuint64_t vb{svld1(svptrue_b8(), bs.data())};
    const svuint64_t vbp{svld1(svptrue_b8(), bps.data())};
    const svuint64_t vpre{modmul_type::precompute(vb)};
    const svuint64_t vc{modmul_type::multiply_lazy(va, vb, vbp)};
    const svuint64_t vcn{modmul_type::multiply_normalize(va, vb, vbp)};
    for (std::uint64_t lane{}; lane < lanes; ++lane) {
      EXPECT_EQ(lane_value_sve(vpre, lane), bps[lane]);
      const std::uint64_t c{lane_value_sve(vc, lane)};
      const std::uint64_t cn{lane_value_sve(vcn, lane)};
      const std::uint64_t expected{
          expected_product<modulus_type, modmul_type>(as[lane], bs[lane])};
      EXPECT_LT(c, 2 * N);
      EXPECT_LT(cn, N);
      EXPECT_EQ(c % N, expected);
      EXPECT_EQ(cn, c % N);
      if constexpr (std::is_same_v<modmul_type,
                                   sventt::LazyFixedPoint64SVE::Layer<
                                       sventt::LazyFixedPoint64SVE::ModulusType<
                                           modulus_type>>>) {
        const unsigned __int128 exact{
            (static_cast<unsigned __int128>(bs[lane]) << 64) / N};
        EXPECT_EQ(bps[lane], static_cast<std::uint64_t>(exact));
      }
    }
  }
}

template <class modmul_type> void verify_sve_butterflies() {
  using modulus_type = typename modmul_type::modulus_type;
  constexpr std::uint64_t N{modulus_type::get_modulus()};
  constexpr std::uint64_t bound{modmul_type::get_bound()};
  constexpr std::uint64_t step{bound * N};
  const std::uint64_t rm1{modmul_type::from_montgomery(UINT64_C(1))};
  const std::uint64_t lanes{svcntd()};
  ASSERT_LE(lanes, UINT64_C(8));

  std::default_random_engine rng{N + 1};
  std::uniform_int_distribution<std::uint64_t> dist_step{UINT64_C(0), step - 1};
  std::uniform_int_distribution<std::uint64_t> dist_N{UINT64_C(0), N - 1};
  for (std::uint64_t i{}; i < UINT64_C(80); ++i) {
    alignas(64) std::array<std::uint64_t, 8> x0s{}, x1s{}, ws{}, w0s{}, w1s{};
    std::ranges::generate(x0s, [&rng, &dist_step] { return dist_step(rng); });
    std::ranges::generate(x1s, [&rng, &dist_step] { return dist_step(rng); });
    std::ranges::generate(ws, [&rng, &dist_N] { return dist_N(rng); });
    std::ranges::generate(w0s, [&rng, &dist_N] { return dist_N(rng); });
    std::ranges::generate(w1s, [&rng, &dist_N] { return dist_N(rng); });
    if (i == 0) {
      x0s.fill(step - 1);
      x1s.fill(0);
      ws.fill(N - 1);
    }
    const svuint64_t w{svld1(svptrue_b8(), ws.data())};
    const svuint64_t wp{modmul_type::precompute(w)};
    const svuint64_t w0{svld1(svptrue_b8(), w0s.data())};
    const svuint64_t w0p{modmul_type::precompute(w0)};
    const svuint64_t w1{svld1(svptrue_b8(), w1s.data())};
    const svuint64_t w1p{modmul_type::precompute(w1)};

    {
      svuint64_t x0{svld1(svptrue_b8(), x0s.data())},
          x1{svld1(svptrue_b8(), x1s.data())};
      modmul_type::butterfly_forward(x0, x1);
      for (std::uint64_t lane{}; lane < lanes; ++lane) {
        const std::uint64_t y0{lane_value_sve(x0, lane)};
        const std::uint64_t y1{lane_value_sve(x1, lane)};
        EXPECT_LT(y0, step);
        EXPECT_LT(y1, step);
        EXPECT_EQ(y0 % N, modulus_type::add(x0s[lane] % N, x1s[lane] % N));
        EXPECT_EQ(y1 % N, modulus_type::subtract(x0s[lane] % N, x1s[lane] % N));
      }
    }
    {
      svuint64_t x0{svld1(svptrue_b8(), x0s.data())},
          x1{svld1(svptrue_b8(), x1s.data())};
      modmul_type::butterfly_forward(x0, x1, w, wp);
      for (std::uint64_t lane{}; lane < lanes; ++lane) {
        const std::uint64_t y0{lane_value_sve(x0, lane)};
        const std::uint64_t y1{lane_value_sve(x1, lane)};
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
      svuint64_t x0{svld1(svptrue_b8(), x0s.data())},
          x1{svld1(svptrue_b8(), x1s.data())};
      modmul_type::butterfly_forward(x0, x1, w0, w0p, w1, w1p);
      for (std::uint64_t lane{}; lane < lanes; ++lane) {
        const std::uint64_t y0{lane_value_sve(x0, lane)};
        const std::uint64_t y1{lane_value_sve(x1, lane)};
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
      svuint64_t x0{svld1(svptrue_b8(), x0s.data())},
          x1{svld1(svptrue_b8(), x1s.data())};
      modmul_type::butterfly_inverse(x0, x1, w, wp);
      for (std::uint64_t lane{}; lane < lanes; ++lane) {
        const std::uint64_t y0{lane_value_sve(x0, lane)};
        const std::uint64_t y1{lane_value_sve(x1, lane)};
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

using sve_r2_m256_padic62 = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_62_type> +
    sventt::IterativeNTT::TransformLength<std::uint64_t{1} << 8> +
    sventt::IterativeNTT::Layers<
        sventt::LazyRadixTwoSVE::Layer<
            sventt::LazyRadixTwoSVE::ModularMultiplier<lazy_padic_sve_62> +
            sventt::LazyRadixTwoSVE::TransformLength<std::uint64_t{1} << 8> +
            sventt::LazyRadixTwoSVE::StageLength<std::uint64_t{1} << 8>>,
        sventt::LazyRadixTwoSVE::Layer<
            sventt::LazyRadixTwoSVE::ModularMultiplier<lazy_padic_sve_62> +
            sventt::LazyRadixTwoSVE::TransformLength<std::uint64_t{1} << 8> +
            sventt::LazyRadixTwoSVE::StageLength<std::uint64_t{1} << 7>>,
        sventt::LazyRadixTwoSVE::Layer<
            sventt::LazyRadixTwoSVE::ModularMultiplier<lazy_padic_sve_62> +
            sventt::LazyRadixTwoSVE::TransformLength<std::uint64_t{1} << 8> +
            sventt::LazyRadixTwoSVE::StageLength<std::uint64_t{1} << 6>>,
        sventt::LazyRadixTwoSVE::Layer<
            sventt::LazyRadixTwoSVE::ModularMultiplier<lazy_padic_sve_62> +
            sventt::LazyRadixTwoSVE::TransformLength<std::uint64_t{1} << 8> +
            sventt::LazyRadixTwoSVE::StageLength<std::uint64_t{1} << 5>>,
        sventt::LazyRadixTwoSVE::Layer<
            sventt::LazyRadixTwoSVE::ModularMultiplier<lazy_padic_sve_62> +
            sventt::LazyRadixTwoSVE::TransformLength<std::uint64_t{1} << 8> +
            sventt::LazyRadixTwoSVE::StageLength<std::uint64_t{1} << 4>>,
        sventt::LazyRadixTwoSVE::Layer<
            sventt::LazyRadixTwoSVE::ModularMultiplier<lazy_padic_sve_62> +
            sventt::LazyRadixTwoSVE::TransformLength<std::uint64_t{1} << 8> +
            sventt::LazyRadixTwoSVE::StageLength<std::uint64_t{1} << 3>>,
        sventt::LazyRadixTwoSVE::Layer<
            sventt::LazyRadixTwoSVE::ModularMultiplier<lazy_padic_sve_62> +
            sventt::LazyRadixTwoSVE::TransformLength<std::uint64_t{1} << 8> +
            sventt::LazyRadixTwoSVE::StageLength<std::uint64_t{1} << 2>>,
        sventt::LazyRadixTwoSVE::Layer<
            sventt::LazyRadixTwoSVE::ModularMultiplier<lazy_padic_sve_62> +
            sventt::LazyRadixTwoSVE::TransformLength<std::uint64_t{1} << 8> +
            sventt::LazyRadixTwoSVE::StageLength<std::uint64_t{1} << 1> +
            sventt::LazyRadixTwoSVE::InverseFactor<std::uint64_t{1} << 8>>>>;

using sve_r4_m256_padic62 = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_62_type> +
    sventt::IterativeNTT::TransformLength<std::uint64_t{1} << 8> +
    sventt::IterativeNTT::Layers<
        sventt::LazyRadixFourSVE::Layer<
            sventt::LazyRadixFourSVE::ModularMultiplier<lazy_padic_sve_62> +
            sventt::LazyRadixFourSVE::TransformLength<std::uint64_t{1} << 8> +
            sventt::LazyRadixFourSVE::StageLength<std::uint64_t{1} << 8>>,
        sventt::LazyRadixFourSVE::Layer<
            sventt::LazyRadixFourSVE::ModularMultiplier<lazy_padic_sve_62> +
            sventt::LazyRadixFourSVE::TransformLength<std::uint64_t{1} << 8> +
            sventt::LazyRadixFourSVE::StageLength<std::uint64_t{1} << 6>>,
        sventt::LazyRadixFourSVE::Layer<
            sventt::LazyRadixFourSVE::ModularMultiplier<lazy_padic_sve_62> +
            sventt::LazyRadixFourSVE::TransformLength<std::uint64_t{1} << 8> +
            sventt::LazyRadixFourSVE::StageLength<std::uint64_t{1} << 4>>,
        sventt::LazyRadixFourSVE::Layer<
            sventt::LazyRadixFourSVE::ModularMultiplier<lazy_padic_sve_62> +
            sventt::LazyRadixFourSVE::TransformLength<std::uint64_t{1} << 8> +
            sventt::LazyRadixFourSVE::StageLength<std::uint64_t{1} << 2> +
            sventt::LazyRadixFourSVE::InverseFactor<std::uint64_t{1} << 8>>>>;

using sve_r8_m512_padic62 = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_62_type> +
    sventt::IterativeNTT::TransformLength<std::uint64_t{1} << 9> +
    sventt::IterativeNTT::Layers<
        sventt::LazyRadixEightSVE::Layer<
            sventt::LazyRadixEightSVE::ModularMultiplier<lazy_padic_sve_62> +
            sventt::LazyRadixEightSVE::TransformLength<std::uint64_t{1} << 9> +
            sventt::LazyRadixEightSVE::StageLength<std::uint64_t{1} << 9>>,
        sventt::LazyRadixEightSVE::Layer<
            sventt::LazyRadixEightSVE::ModularMultiplier<lazy_padic_sve_62> +
            sventt::LazyRadixEightSVE::TransformLength<std::uint64_t{1} << 9> +
            sventt::LazyRadixEightSVE::StageLength<std::uint64_t{1} << 6>>,
        sventt::LazyRadixEightSVE::Layer<
            sventt::LazyRadixEightSVE::ModularMultiplier<lazy_padic_sve_62> +
            sventt::LazyRadixEightSVE::TransformLength<std::uint64_t{1} << 9> +
            sventt::LazyRadixEightSVE::StageLength<std::uint64_t{1} << 3> +
            sventt::LazyRadixEightSVE::InverseFactor<std::uint64_t{1} << 9>>>>;

using sve_63_r2_m64_padic = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_63_type> +
    sventt::IterativeNTT::TransformLength<std::uint64_t{1} << 6> +
    sventt::IterativeNTT::Layers<
        sventt::LazyRadixTwoSVE::Layer<
            sventt::LazyRadixTwoSVE::ModularMultiplier<lazy_padic_sve_63> +
            sventt::LazyRadixTwoSVE::TransformLength<std::uint64_t{1} << 6> +
            sventt::LazyRadixTwoSVE::StageLength<std::uint64_t{1} << 6>>,
        sventt::LazyRadixTwoSVE::Layer<
            sventt::LazyRadixTwoSVE::ModularMultiplier<lazy_padic_sve_63> +
            sventt::LazyRadixTwoSVE::TransformLength<std::uint64_t{1} << 6> +
            sventt::LazyRadixTwoSVE::StageLength<std::uint64_t{1} << 5>>,
        sventt::LazyRadixTwoSVE::Layer<
            sventt::LazyRadixTwoSVE::ModularMultiplier<lazy_padic_sve_63> +
            sventt::LazyRadixTwoSVE::TransformLength<std::uint64_t{1} << 6> +
            sventt::LazyRadixTwoSVE::StageLength<std::uint64_t{1} << 4>>,
        sventt::LazyRadixTwoSVE::Layer<
            sventt::LazyRadixTwoSVE::ModularMultiplier<lazy_padic_sve_63> +
            sventt::LazyRadixTwoSVE::TransformLength<std::uint64_t{1} << 6> +
            sventt::LazyRadixTwoSVE::StageLength<std::uint64_t{1} << 3>>,
        sventt::LazyRadixTwoSVE::Layer<
            sventt::LazyRadixTwoSVE::ModularMultiplier<lazy_padic_sve_63> +
            sventt::LazyRadixTwoSVE::TransformLength<std::uint64_t{1} << 6> +
            sventt::LazyRadixTwoSVE::StageLength<std::uint64_t{1} << 2>>,
        sventt::LazyRadixTwoSVE::Layer<
            sventt::LazyRadixTwoSVE::ModularMultiplier<lazy_padic_sve_63> +
            sventt::LazyRadixTwoSVE::TransformLength<std::uint64_t{1} << 6> +
            sventt::LazyRadixTwoSVE::StageLength<std::uint64_t{1} << 1> +
            sventt::LazyRadixTwoSVE::InverseFactor<std::uint64_t{1} << 6>>>>;

using sve_r2_m64_fixed62 = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_62_type> +
    sventt::IterativeNTT::TransformLength<std::uint64_t{1} << 6> +
    sventt::IterativeNTT::Layers<
        sventt::LazyRadixTwoSVE::Layer<
            sventt::LazyRadixTwoSVE::ModularMultiplier<lazy_fixed_sve_62> +
            sventt::LazyRadixTwoSVE::TransformLength<std::uint64_t{1} << 6> +
            sventt::LazyRadixTwoSVE::StageLength<std::uint64_t{1} << 6>>,
        sventt::LazyRadixTwoSVE::Layer<
            sventt::LazyRadixTwoSVE::ModularMultiplier<lazy_fixed_sve_62> +
            sventt::LazyRadixTwoSVE::TransformLength<std::uint64_t{1} << 6> +
            sventt::LazyRadixTwoSVE::StageLength<std::uint64_t{1} << 5>>,
        sventt::LazyRadixTwoSVE::Layer<
            sventt::LazyRadixTwoSVE::ModularMultiplier<lazy_fixed_sve_62> +
            sventt::LazyRadixTwoSVE::TransformLength<std::uint64_t{1} << 6> +
            sventt::LazyRadixTwoSVE::StageLength<std::uint64_t{1} << 4>>,
        sventt::LazyRadixTwoSVE::Layer<
            sventt::LazyRadixTwoSVE::ModularMultiplier<lazy_fixed_sve_62> +
            sventt::LazyRadixTwoSVE::TransformLength<std::uint64_t{1} << 6> +
            sventt::LazyRadixTwoSVE::StageLength<std::uint64_t{1} << 3>>,
        sventt::LazyRadixTwoSVE::Layer<
            sventt::LazyRadixTwoSVE::ModularMultiplier<lazy_fixed_sve_62> +
            sventt::LazyRadixTwoSVE::TransformLength<std::uint64_t{1} << 6> +
            sventt::LazyRadixTwoSVE::StageLength<std::uint64_t{1} << 2>>,
        sventt::LazyRadixTwoSVE::Layer<
            sventt::LazyRadixTwoSVE::ModularMultiplier<lazy_fixed_sve_62> +
            sventt::LazyRadixTwoSVE::TransformLength<std::uint64_t{1} << 6> +
            sventt::LazyRadixTwoSVE::StageLength<std::uint64_t{1} << 1> +
            sventt::LazyRadixTwoSVE::InverseFactor<std::uint64_t{1} << 6>>>>;

using sve_r2_m64_padic_nf = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_62_non_friendly_type> +
    sventt::IterativeNTT::TransformLength<std::uint64_t{1} << 6> +
    sventt::IterativeNTT::Layers<
        sventt::LazyRadixTwoSVE::Layer<
            sventt::LazyRadixTwoSVE::ModularMultiplier<lazy_padic_sve_62_nf> +
            sventt::LazyRadixTwoSVE::TransformLength<std::uint64_t{1} << 6> +
            sventt::LazyRadixTwoSVE::StageLength<std::uint64_t{1} << 6>>,
        sventt::LazyRadixTwoSVE::Layer<
            sventt::LazyRadixTwoSVE::ModularMultiplier<lazy_padic_sve_62_nf> +
            sventt::LazyRadixTwoSVE::TransformLength<std::uint64_t{1} << 6> +
            sventt::LazyRadixTwoSVE::StageLength<std::uint64_t{1} << 5>>,
        sventt::LazyRadixTwoSVE::Layer<
            sventt::LazyRadixTwoSVE::ModularMultiplier<lazy_padic_sve_62_nf> +
            sventt::LazyRadixTwoSVE::TransformLength<std::uint64_t{1} << 6> +
            sventt::LazyRadixTwoSVE::StageLength<std::uint64_t{1} << 4>>,
        sventt::LazyRadixTwoSVE::Layer<
            sventt::LazyRadixTwoSVE::ModularMultiplier<lazy_padic_sve_62_nf> +
            sventt::LazyRadixTwoSVE::TransformLength<std::uint64_t{1} << 6> +
            sventt::LazyRadixTwoSVE::StageLength<std::uint64_t{1} << 3>>,
        sventt::LazyRadixTwoSVE::Layer<
            sventt::LazyRadixTwoSVE::ModularMultiplier<lazy_padic_sve_62_nf> +
            sventt::LazyRadixTwoSVE::TransformLength<std::uint64_t{1} << 6> +
            sventt::LazyRadixTwoSVE::StageLength<std::uint64_t{1} << 2>>,
        sventt::LazyRadixTwoSVE::Layer<
            sventt::LazyRadixTwoSVE::ModularMultiplier<lazy_padic_sve_62_nf> +
            sventt::LazyRadixTwoSVE::TransformLength<std::uint64_t{1} << 6> +
            sventt::LazyRadixTwoSVE::StageLength<std::uint64_t{1} << 1> +
            sventt::LazyRadixTwoSVE::InverseFactor<std::uint64_t{1} << 6>>>>;

TEST(LazySVE, ModmulAndBounds) {
  verify_sve_modmul<lazy_fixed_sve_62>();
  verify_sve_modmul<lazy_padic_sve_62>();
  verify_sve_modmul<lazy_padic_sve_63>();
  verify_sve_modmul<lazy_padic_sve_62_nf>();
  verify_sve_butterflies<lazy_fixed_sve_62>();
  verify_sve_butterflies<lazy_padic_sve_62>();
  verify_sve_butterflies<lazy_padic_sve_63>();
  verify_sve_butterflies<lazy_padic_sve_62_nf>();
}

TEST(LazySVE, RadixTwoM256Padic) { verify_transform<sve_r2_m256_padic62>(); }
TEST(LazySVE, RadixFourM256Padic) { verify_transform<sve_r4_m256_padic62>(); }
TEST(LazySVE, RadixEightM512Padic) { verify_transform<sve_r8_m512_padic62>(); }
TEST(LazySVE_63, RadixTwoM64Padic) { verify_transform<sve_63_r2_m64_padic>(); }
TEST(LazySVE, RadixTwoM64Fixed) { verify_transform<sve_r2_m64_fixed62>(); }
TEST(LazySVE, RadixTwoM64PadicNonFriendly) {
  verify_transform<sve_r2_m64_padic_nf>();
}

#endif

#ifdef __ARM_NEON

using lazy_fixed_asimd_62 = sventt::LazyFixedPoint64ASIMD::Layer<
    sventt::LazyFixedPoint64ASIMD::ModulusType<modulus_62_type>>;
using lazy_padic_asimd_62 = sventt::LazyPAdic64ASIMD::Layer<
    sventt::LazyPAdic64ASIMD::ModulusType<modulus_62_type>>;
using lazy_padic_asimd_62_nf = sventt::LazyPAdic64ASIMD::Layer<
    sventt::LazyPAdic64ASIMD::ModulusType<modulus_62_non_friendly_type>>;
using lazy_padic_asimd_63 = sventt::LazyPAdic64ASIMD::Layer<
    sventt::LazyPAdic64ASIMD::ModulusType<modulus_63_type>>;
using lazy_interleave_asimd_62 = sventt::LazyPAdicInterleave64ASIMD::Layer<
    sventt::LazyPAdicInterleave64ASIMD::ModulusType<modulus_62_type>>;
using lazy_interleave_asimd_63 = sventt::LazyPAdicInterleave64ASIMD::Layer<
    sventt::LazyPAdicInterleave64ASIMD::ModulusType<modulus_63_type>>;

static_assert(lazy_fixed_asimd_62::get_bound() == 2);
static_assert(lazy_padic_asimd_63::get_bound() == 1);
static_assert(
    sventt::LazyRadixTwoASIMD::Layer<
        sventt::LazyRadixTwoASIMD::ModularMultiplier<lazy_padic_asimd_62> +
        sventt::LazyRadixTwoASIMD::TransformLength<std::uint64_t{1} << 3> +
        sventt::LazyRadixTwoASIMD::StageLength<std::uint64_t{1}
                                               << 3>>::get_bound() == 2);

std::uint64_t lane_value_asimd(const uint64x2_t x, const std::uint64_t lane) {
  alignas(16) std::array<std::uint64_t, 2> values;
  sventt::asimd::store(values.data(), x);
  return values[lane];
}

template <class modmul_type> void verify_asimd_modmul() {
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
    alignas(16) std::array<std::uint64_t, 2> as, bs, bps;
    std::ranges::generate(as, [&rng, &dist_a] { return dist_a(rng); });
    std::ranges::generate(bs, [&rng, &dist_b] { return dist_b(rng); });
    if (i == 0) {
      as[0] = 0;
      as[1] = max_a;
      bs.fill(N - 1);
      bs[0] = 0;
    } else if (i == 1) {
      as[0] = bound * N - 1;
    }
    for (std::uint64_t lane{}; lane < 2; ++lane) {
      bps[lane] = modmul_type::precompute(bs[lane]);
    }
    const uint64x2_t va{sventt::asimd::load(as.data())};
    const uint64x2_t vb{sventt::asimd::load(bs.data())};
    const uint64x2_t vbp{sventt::asimd::load(bps.data())};
    const uint64x2_t vpre{modmul_type::precompute(vb)};
    const uint64x2_t vc{modmul_type::multiply_lazy(va, vb, vbp)};
    const uint64x2_t vcn{modmul_type::multiply_normalize(va, vb, vbp)};
    for (std::uint64_t lane{}; lane < 2; ++lane) {
      EXPECT_EQ(lane_value_asimd(vpre, lane), bps[lane]);
      const std::uint64_t c{lane_value_asimd(vc, lane)};
      const std::uint64_t cn{lane_value_asimd(vcn, lane)};
      const std::uint64_t expected{
          expected_product<modulus_type, modmul_type>(as[lane], bs[lane])};
      EXPECT_LT(c, 2 * N);
      EXPECT_LT(cn, N);
      EXPECT_EQ(c % N, expected);
      EXPECT_EQ(cn, c % N);
      if constexpr (std::is_same_v<modmul_type,
                                   sventt::LazyFixedPoint64ASIMD::Layer<
                                       sventt::LazyFixedPoint64ASIMD::
                                           ModulusType<modulus_type>>>) {
        const unsigned __int128 exact{
            (static_cast<unsigned __int128>(bs[lane]) << 64) / N};
        EXPECT_EQ(bps[lane], static_cast<std::uint64_t>(exact));
      }
    }
  }
}

template <class modmul_type> void verify_asimd_butterflies() {
  using modulus_type = typename modmul_type::modulus_type;
  constexpr std::uint64_t N{modulus_type::get_modulus()};
  constexpr std::uint64_t bound{modmul_type::get_bound()};
  constexpr std::uint64_t step{bound * N};
  const std::uint64_t rm1{modmul_type::from_montgomery(UINT64_C(1))};

  std::default_random_engine rng{N + 1};
  std::uniform_int_distribution<std::uint64_t> dist_step{UINT64_C(0), step - 1};
  std::uniform_int_distribution<std::uint64_t> dist_N{UINT64_C(0), N - 1};
  for (std::uint64_t i{}; i < UINT64_C(200); ++i) {
    alignas(16) std::array<std::uint64_t, 2> x0s, x1s, ws, w0s, w1s;
    std::ranges::generate(x0s, [&rng, &dist_step] { return dist_step(rng); });
    std::ranges::generate(x1s, [&rng, &dist_step] { return dist_step(rng); });
    std::ranges::generate(ws, [&rng, &dist_N] { return dist_N(rng); });
    std::ranges::generate(w0s, [&rng, &dist_N] { return dist_N(rng); });
    std::ranges::generate(w1s, [&rng, &dist_N] { return dist_N(rng); });
    if (i == 0) {
      x0s.fill(step - 1);
      x1s.fill(0);
      ws.fill(N - 1);
    }
    const uint64x2_t w{sventt::asimd::load(ws.data())};
    const uint64x2_t wp{modmul_type::precompute(w)};
    const uint64x2_t w0{sventt::asimd::load(w0s.data())};
    const uint64x2_t w0p{modmul_type::precompute(w0)};
    const uint64x2_t w1{sventt::asimd::load(w1s.data())};
    const uint64x2_t w1p{modmul_type::precompute(w1)};

    {
      uint64x2_t x0{sventt::asimd::load(x0s.data())},
          x1{sventt::asimd::load(x1s.data())};
      modmul_type::butterfly_forward(x0, x1);
      for (std::uint64_t lane{}; lane < 2; ++lane) {
        const std::uint64_t y0{lane_value_asimd(x0, lane)};
        const std::uint64_t y1{lane_value_asimd(x1, lane)};
        EXPECT_LT(y0, step);
        EXPECT_LT(y1, step);
        EXPECT_EQ(y0 % N, modulus_type::add(x0s[lane] % N, x1s[lane] % N));
        EXPECT_EQ(y1 % N, modulus_type::subtract(x0s[lane] % N, x1s[lane] % N));
      }
    }
    {
      uint64x2_t x0{sventt::asimd::load(x0s.data())},
          x1{sventt::asimd::load(x1s.data())};
      modmul_type::butterfly_forward(x0, x1, w, wp);
      for (std::uint64_t lane{}; lane < 2; ++lane) {
        const std::uint64_t y0{lane_value_asimd(x0, lane)};
        const std::uint64_t y1{lane_value_asimd(x1, lane)};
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
      uint64x2_t x0{sventt::asimd::load(x0s.data())},
          x1{sventt::asimd::load(x1s.data())};
      modmul_type::butterfly_forward(x0, x1, w0, w0p, w1, w1p);
      for (std::uint64_t lane{}; lane < 2; ++lane) {
        const std::uint64_t y0{lane_value_asimd(x0, lane)};
        const std::uint64_t y1{lane_value_asimd(x1, lane)};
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
      uint64x2_t x0{sventt::asimd::load(x0s.data())},
          x1{sventt::asimd::load(x1s.data())};
      modmul_type::butterfly_inverse(x0, x1, w, wp);
      for (std::uint64_t lane{}; lane < 2; ++lane) {
        const std::uint64_t y0{lane_value_asimd(x0, lane)};
        const std::uint64_t y1{lane_value_asimd(x1, lane)};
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

using asimd_r2_m256_padic_nf = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_62_non_friendly_type> +
    sventt::IterativeNTT::TransformLength<std::uint64_t{1} << 8> +
    sventt::IterativeNTT::Layers<
        sventt::LazyRadixTwoASIMD::Layer<
            sventt::LazyRadixTwoASIMD::ModularMultiplier<
                lazy_padic_asimd_62_nf> +
            sventt::LazyRadixTwoASIMD::TransformLength<std::uint64_t{1} << 8> +
            sventt::LazyRadixTwoASIMD::StageLength<std::uint64_t{1} << 8>>,
        sventt::LazyRadixTwoASIMD::Layer<
            sventt::LazyRadixTwoASIMD::ModularMultiplier<
                lazy_padic_asimd_62_nf> +
            sventt::LazyRadixTwoASIMD::TransformLength<std::uint64_t{1} << 8> +
            sventt::LazyRadixTwoASIMD::StageLength<std::uint64_t{1} << 7>>,
        sventt::LazyRadixTwoASIMD::Layer<
            sventt::LazyRadixTwoASIMD::ModularMultiplier<
                lazy_padic_asimd_62_nf> +
            sventt::LazyRadixTwoASIMD::TransformLength<std::uint64_t{1} << 8> +
            sventt::LazyRadixTwoASIMD::StageLength<std::uint64_t{1} << 6>>,
        sventt::LazyRadixTwoASIMD::Layer<
            sventt::LazyRadixTwoASIMD::ModularMultiplier<
                lazy_padic_asimd_62_nf> +
            sventt::LazyRadixTwoASIMD::TransformLength<std::uint64_t{1} << 8> +
            sventt::LazyRadixTwoASIMD::StageLength<std::uint64_t{1} << 5>>,
        sventt::LazyRadixTwoASIMD::Layer<
            sventt::LazyRadixTwoASIMD::ModularMultiplier<
                lazy_padic_asimd_62_nf> +
            sventt::LazyRadixTwoASIMD::TransformLength<std::uint64_t{1} << 8> +
            sventt::LazyRadixTwoASIMD::StageLength<std::uint64_t{1} << 4>>,
        sventt::LazyRadixTwoASIMD::Layer<
            sventt::LazyRadixTwoASIMD::ModularMultiplier<
                lazy_padic_asimd_62_nf> +
            sventt::LazyRadixTwoASIMD::TransformLength<std::uint64_t{1} << 8> +
            sventt::LazyRadixTwoASIMD::StageLength<std::uint64_t{1} << 3>>,
        sventt::LazyRadixTwoASIMD::Layer<
            sventt::LazyRadixTwoASIMD::ModularMultiplier<
                lazy_padic_asimd_62_nf> +
            sventt::LazyRadixTwoASIMD::TransformLength<std::uint64_t{1} << 8> +
            sventt::LazyRadixTwoASIMD::StageLength<std::uint64_t{1} << 2>>,
        sventt::LazyRadixTwoASIMD::Layer<
            sventt::LazyRadixTwoASIMD::ModularMultiplier<
                lazy_padic_asimd_62_nf> +
            sventt::LazyRadixTwoASIMD::TransformLength<std::uint64_t{1} << 8> +
            sventt::LazyRadixTwoASIMD::StageLength<std::uint64_t{1} << 1> +
            sventt::LazyRadixTwoASIMD::InverseFactor<std::uint64_t{1} << 8>>>>;

using asimd_r4_m256_interleave62 = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_62_type> +
    sventt::IterativeNTT::TransformLength<std::uint64_t{1} << 8> +
    sventt::IterativeNTT::Layers<
        sventt::LazyRadixFourASIMD::Layer<
            sventt::LazyRadixFourASIMD::ModularMultiplier<
                lazy_interleave_asimd_62> +
            sventt::LazyRadixFourASIMD::TransformLength<std::uint64_t{1} << 8> +
            sventt::LazyRadixFourASIMD::StageLength<std::uint64_t{1} << 8>>,
        sventt::LazyRadixFourASIMD::Layer<
            sventt::LazyRadixFourASIMD::ModularMultiplier<
                lazy_interleave_asimd_62> +
            sventt::LazyRadixFourASIMD::TransformLength<std::uint64_t{1} << 8> +
            sventt::LazyRadixFourASIMD::StageLength<std::uint64_t{1} << 6>>,
        sventt::LazyRadixFourASIMD::Layer<
            sventt::LazyRadixFourASIMD::ModularMultiplier<
                lazy_interleave_asimd_62> +
            sventt::LazyRadixFourASIMD::TransformLength<std::uint64_t{1} << 8> +
            sventt::LazyRadixFourASIMD::StageLength<std::uint64_t{1} << 4>>,
        sventt::LazyRadixFourASIMD::Layer<
            sventt::LazyRadixFourASIMD::ModularMultiplier<
                lazy_interleave_asimd_62> +
            sventt::LazyRadixFourASIMD::TransformLength<std::uint64_t{1} << 8> +
            sventt::LazyRadixFourASIMD::StageLength<std::uint64_t{1} << 2> +
            sventt::LazyRadixFourASIMD::InverseFactor<std::uint64_t{1} << 8>>>>;

using asimd_r8_m512_interleave62 = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_62_type> +
    sventt::IterativeNTT::TransformLength<std::uint64_t{1} << 9> +
    sventt::IterativeNTT::Layers<
        sventt::LazyRadixEightASIMD::Layer<
            sventt::LazyRadixEightASIMD::ModularMultiplier<
                lazy_interleave_asimd_62> +
            sventt::LazyRadixEightASIMD::TransformLength<std::uint64_t{1}
                                                         << 9> +
            sventt::LazyRadixEightASIMD::StageLength<std::uint64_t{1} << 9>>,
        sventt::LazyRadixEightASIMD::Layer<
            sventt::LazyRadixEightASIMD::ModularMultiplier<
                lazy_interleave_asimd_62> +
            sventt::LazyRadixEightASIMD::TransformLength<std::uint64_t{1}
                                                         << 9> +
            sventt::LazyRadixEightASIMD::StageLength<std::uint64_t{1} << 6>>,
        sventt::LazyRadixEightASIMD::Layer<
            sventt::LazyRadixEightASIMD::ModularMultiplier<
                lazy_interleave_asimd_62> +
            sventt::LazyRadixEightASIMD::TransformLength<std::uint64_t{1}
                                                         << 9> +
            sventt::LazyRadixEightASIMD::StageLength<std::uint64_t{1} << 3> +
            sventt::LazyRadixEightASIMD::InverseFactor<std::uint64_t{1}
                                                       << 9>>>>;

using asimd_63_r2_m64_padic = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_63_type> +
    sventt::IterativeNTT::TransformLength<std::uint64_t{1} << 6> +
    sventt::IterativeNTT::Layers<
        sventt::LazyRadixTwoASIMD::Layer<
            sventt::LazyRadixTwoASIMD::ModularMultiplier<lazy_padic_asimd_63> +
            sventt::LazyRadixTwoASIMD::TransformLength<std::uint64_t{1} << 6> +
            sventt::LazyRadixTwoASIMD::StageLength<std::uint64_t{1} << 6>>,
        sventt::LazyRadixTwoASIMD::Layer<
            sventt::LazyRadixTwoASIMD::ModularMultiplier<lazy_padic_asimd_63> +
            sventt::LazyRadixTwoASIMD::TransformLength<std::uint64_t{1} << 6> +
            sventt::LazyRadixTwoASIMD::StageLength<std::uint64_t{1} << 5>>,
        sventt::LazyRadixTwoASIMD::Layer<
            sventt::LazyRadixTwoASIMD::ModularMultiplier<lazy_padic_asimd_63> +
            sventt::LazyRadixTwoASIMD::TransformLength<std::uint64_t{1} << 6> +
            sventt::LazyRadixTwoASIMD::StageLength<std::uint64_t{1} << 4>>,
        sventt::LazyRadixTwoASIMD::Layer<
            sventt::LazyRadixTwoASIMD::ModularMultiplier<lazy_padic_asimd_63> +
            sventt::LazyRadixTwoASIMD::TransformLength<std::uint64_t{1} << 6> +
            sventt::LazyRadixTwoASIMD::StageLength<std::uint64_t{1} << 3>>,
        sventt::LazyRadixTwoASIMD::Layer<
            sventt::LazyRadixTwoASIMD::ModularMultiplier<lazy_padic_asimd_63> +
            sventt::LazyRadixTwoASIMD::TransformLength<std::uint64_t{1} << 6> +
            sventt::LazyRadixTwoASIMD::StageLength<std::uint64_t{1} << 2>>,
        sventt::LazyRadixTwoASIMD::Layer<
            sventt::LazyRadixTwoASIMD::ModularMultiplier<lazy_padic_asimd_63> +
            sventt::LazyRadixTwoASIMD::TransformLength<std::uint64_t{1} << 6> +
            sventt::LazyRadixTwoASIMD::StageLength<std::uint64_t{1} << 1> +
            sventt::LazyRadixTwoASIMD::InverseFactor<std::uint64_t{1} << 6>>>>;

using asimd_r2_m64_fixed62 = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_62_type> +
    sventt::IterativeNTT::TransformLength<std::uint64_t{1} << 6> +
    sventt::IterativeNTT::Layers<
        sventt::LazyRadixTwoASIMD::Layer<
            sventt::LazyRadixTwoASIMD::ModularMultiplier<lazy_fixed_asimd_62> +
            sventt::LazyRadixTwoASIMD::TransformLength<std::uint64_t{1} << 6> +
            sventt::LazyRadixTwoASIMD::StageLength<std::uint64_t{1} << 6>>,
        sventt::LazyRadixTwoASIMD::Layer<
            sventt::LazyRadixTwoASIMD::ModularMultiplier<lazy_fixed_asimd_62> +
            sventt::LazyRadixTwoASIMD::TransformLength<std::uint64_t{1} << 6> +
            sventt::LazyRadixTwoASIMD::StageLength<std::uint64_t{1} << 5>>,
        sventt::LazyRadixTwoASIMD::Layer<
            sventt::LazyRadixTwoASIMD::ModularMultiplier<lazy_fixed_asimd_62> +
            sventt::LazyRadixTwoASIMD::TransformLength<std::uint64_t{1} << 6> +
            sventt::LazyRadixTwoASIMD::StageLength<std::uint64_t{1} << 4>>,
        sventt::LazyRadixTwoASIMD::Layer<
            sventt::LazyRadixTwoASIMD::ModularMultiplier<lazy_fixed_asimd_62> +
            sventt::LazyRadixTwoASIMD::TransformLength<std::uint64_t{1} << 6> +
            sventt::LazyRadixTwoASIMD::StageLength<std::uint64_t{1} << 3>>,
        sventt::LazyRadixTwoASIMD::Layer<
            sventt::LazyRadixTwoASIMD::ModularMultiplier<lazy_fixed_asimd_62> +
            sventt::LazyRadixTwoASIMD::TransformLength<std::uint64_t{1} << 6> +
            sventt::LazyRadixTwoASIMD::StageLength<std::uint64_t{1} << 2>>,
        sventt::LazyRadixTwoASIMD::Layer<
            sventt::LazyRadixTwoASIMD::ModularMultiplier<lazy_fixed_asimd_62> +
            sventt::LazyRadixTwoASIMD::TransformLength<std::uint64_t{1} << 6> +
            sventt::LazyRadixTwoASIMD::StageLength<std::uint64_t{1} << 1> +
            sventt::LazyRadixTwoASIMD::InverseFactor<std::uint64_t{1} << 6>>>>;

TEST(LazyASIMD, ModmulAndBounds) {
  verify_asimd_modmul<lazy_fixed_asimd_62>();
  verify_asimd_modmul<lazy_padic_asimd_62>();
  verify_asimd_modmul<lazy_padic_asimd_62_nf>();
  verify_asimd_modmul<lazy_padic_asimd_63>();
  verify_asimd_modmul<lazy_interleave_asimd_62>();
  verify_asimd_modmul<lazy_interleave_asimd_63>();
  verify_asimd_butterflies<lazy_fixed_asimd_62>();
  verify_asimd_butterflies<lazy_padic_asimd_62>();
  verify_asimd_butterflies<lazy_padic_asimd_62_nf>();
  verify_asimd_butterflies<lazy_padic_asimd_63>();
  verify_asimd_butterflies<lazy_interleave_asimd_62>();
  verify_asimd_butterflies<lazy_interleave_asimd_63>();
}

TEST(LazyASIMD, RadixTwoM256PadicNonFriendly) {
  verify_transform<asimd_r2_m256_padic_nf>();
}
TEST(LazyASIMD, RadixFourM256Interleave) {
  verify_transform<asimd_r4_m256_interleave62>();
}
TEST(LazyASIMD, RadixEightM512Interleave) {
  verify_transform<asimd_r8_m512_interleave62>();
}
TEST(LazyASIMD_63, RadixTwoM64Padic) {
  verify_transform<asimd_63_r2_m64_padic>();
}
TEST(LazyASIMD, RadixTwoM64Fixed) { verify_transform<asimd_r2_m64_fixed62>(); }

#endif

} // namespace

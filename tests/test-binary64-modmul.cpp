// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2026 Yukimasa Sugizaki

#include <algorithm>
#include <array>
#include <cfenv>
#include <cstdint>
#include <random>
#include <tuple>
#include <type_traits>
#include <utility>

#include <gtest/gtest.h>

#include <sventt/sventt.hpp>

#if defined(__GNUC__)
#pragma GCC diagnostic ignored "-Wignored-attributes"
#endif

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

template <class vector_type> struct VectorIO;

#if defined(__AVX2__) && defined(__FMA__)

template <> struct VectorIO<__m256i> {
  using array_type = std::array<std::uint64_t, 4>;

  static array_type extract(const __m256i x) {
    alignas(32) array_type lanes;
    sventt::avx2::store(lanes.data(), x);
    return lanes;
  }

  static __m256i load(const array_type &lanes) {
    return sventt::avx2::load(lanes.data());
  }
};

#endif

#if defined(__AVX512F__)

template <> struct VectorIO<__m512i> {
  using array_type = std::array<std::uint64_t, 8>;

  static array_type extract(const __m512i x) {
    alignas(64) array_type lanes;
    sventt::avx512::store(lanes.data(), x);
    return lanes;
  }

  static __m512i load(const array_type &lanes) {
    return sventt::avx512::load(lanes.data());
  }
};

#endif

#if defined(__ARM_FEATURE_SVE) && __ARM_FEATURE_SVE_BITS != 0

template <> struct VectorIO<svuint64_t> {
  using array_type =
      std::array<std::uint64_t, static_cast<std::size_t>(sventt::cntd)>;

  static array_type extract(const svuint64_t x) {
    alignas(64) array_type lanes;
    svst1(svptrue_b64(), lanes.data(), x);
    return lanes;
  }

  static svuint64_t load(const array_type &lanes) {
    return svld1(svptrue_b64(), lanes.data());
  }
};

#endif

#if defined(__ARM_NEON)

template <> struct VectorIO<uint64x2_t> {
  using array_type = std::array<std::uint64_t, 2>;

  static array_type extract(const uint64x2_t x) {
    alignas(16) array_type lanes;
    vst1q_u64(lanes.data(), x);
    return lanes;
  }

  static uint64x2_t load(const array_type &lanes) {
    return vld1q_u64(lanes.data());
  }
};

#endif

template <class modmul_type, bool check_from_montgomery = true>
void verify_modmul(const std::uint64_t seed) {
  using modulus_type = typename modmul_type::modulus_type;
  using vector_type = typename modmul_type::vector_type;
  constexpr std::uint64_t N{modulus_type::get_modulus()};
  using io_type = VectorIO<vector_type>;
  using lane_array_type = typename io_type::array_type;
  constexpr std::uint64_t num_lanes{std::tuple_size_v<lane_array_type>};

  const sventt::RoundingModeGuard guard{FE_TOWARDZERO};

  std::mt19937_64 rng{seed};

  for (std::uint64_t i{}; i < std::min<std::uint64_t>(N, UINT64_C(2000)); ++i) {
    const std::uint64_t x{(i == 0) ? 0 : (i == 1) ? N - 1 : rng() % N};
    const std::uint64_t rep{modmul_type::to_operand(x)};
    EXPECT_EQ(modmul_type::from_operand(rep), x);
    if constexpr (check_from_montgomery) {
      EXPECT_EQ(modmul_type::from_montgomery(modmul_type::to_montgomery(x)), x);
    }
  }

  for (std::uint64_t iteration{}; iteration < UINT64_C(1000); ++iteration) {
    lane_array_type a_rep, b_rep, w_rep, w1_rep;
    std::array<std::uint64_t, num_lanes> a, b, w, w1;

    for (std::uint64_t lane{}; lane < num_lanes; ++lane) {
      if (iteration == 0) {
        a[lane] = (lane == 0) ? 0 : (lane == 1) ? N - 1 : N - 2;
        b[lane] = (lane == 0) ? N - 1 : (lane == 1) ? 1 : N - 2;
        w[lane] = (lane == 0) ? N - 1 : (lane == 1) ? 1 : N - 2;
        w1[lane] = (lane == 0) ? N - 1 : (lane == 1) ? 1 : N - 2;
      } else {
        a[lane] = rng() % N;
        b[lane] = rng() % N;
        w[lane] = rng() % N;
        w1[lane] = rng() % N;
      }
      a_rep[lane] = modmul_type::to_operand(a[lane]);
      b_rep[lane] = modmul_type::to_operand(b[lane]);
      w_rep[lane] = modmul_type::to_montgomery(w[lane]);
      w1_rep[lane] = modmul_type::to_montgomery(w1[lane]);
    }

    const vector_type va{io_type::load(a_rep)};
    const vector_type vb{io_type::load(b_rep)};
    const vector_type vw{io_type::load(w_rep)};
    const vector_type vw1{io_type::load(w1_rep)};
    const vector_type vwp{modmul_type::precompute(vw)};
    const vector_type vw1p{modmul_type::precompute(vw1)};

    const auto wp_lanes{io_type::extract(vwp)};
    const auto w1p_lanes{io_type::extract(vw1p)};
    const auto recon_lanes{io_type::extract(modmul_type::reconstruct(vwp))};
    for (std::uint64_t lane{}; lane < num_lanes; ++lane) {
      EXPECT_EQ(wp_lanes[lane], modmul_type::precompute(w_rep[lane]));
      EXPECT_EQ(w1p_lanes[lane], modmul_type::precompute(w1_rep[lane]));
      EXPECT_EQ(modmul_type::reconstruct(wp_lanes[lane]), w_rep[lane]);
      EXPECT_EQ(recon_lanes[lane], w_rep[lane]);
    }

    {
      const auto actual{io_type::extract(modmul_type::multiply(va, vw, vwp))};
      const auto actual_precomputed{
          io_type::extract(modmul_type::multiply(va, vw))};
      const auto actual_normalized{
          io_type::extract(modmul_type::multiply_normalize(va, vw, vwp))};
      const auto actual_normalized_2{
          io_type::extract(modmul_type::multiply_normalize(va, vw))};
      for (std::uint64_t lane{}; lane < num_lanes; ++lane) {
        const std::uint64_t expected{
            modmul_type::to_operand(mul_mod(a[lane], w[lane], N))};
        EXPECT_EQ(actual[lane], expected);
        EXPECT_EQ(actual_precomputed[lane], expected);
        EXPECT_EQ(actual_normalized[lane], expected);
        EXPECT_EQ(actual_normalized_2[lane], expected);

        const std::uint64_t expected_twiddle{
            modmul_type::to_montgomery(mul_mod(w[lane], w1[lane], N))};
        EXPECT_EQ(io_type::extract(modmul_type::multiply(vw, vw1, vw1p))[lane],
                  expected_twiddle);
      }
    }

    {
      const auto actual_add{io_type::extract(modmul_type::add(va, vb))};
      const auto actual_sub{io_type::extract(modmul_type::subtract(va, vb))};
      for (std::uint64_t lane{}; lane < num_lanes; ++lane) {
        EXPECT_EQ(actual_add[lane],
                  modmul_type::to_operand(add_mod(a[lane], b[lane], N)));
        EXPECT_EQ(actual_sub[lane],
                  modmul_type::to_operand(sub_mod(a[lane], b[lane], N)));
      }
    }

    {
      vector_type x0{va}, x1{vb};
      modmul_type::butterfly_forward(x0, x1);
      const auto y0{io_type::extract(x0)};
      const auto y1{io_type::extract(x1)};
      for (std::uint64_t lane{}; lane < num_lanes; ++lane) {
        EXPECT_EQ(y0[lane],
                  modmul_type::to_operand(add_mod(a[lane], b[lane], N)));
        EXPECT_EQ(y1[lane],
                  modmul_type::to_operand(sub_mod(a[lane], b[lane], N)));
      }
    }

    {
      vector_type x0{va}, x1{vb};
      modmul_type::butterfly_forward(x0, x1, vw, vwp);
      const auto y0{io_type::extract(x0)};
      const auto y1{io_type::extract(x1)};
      for (std::uint64_t lane{}; lane < num_lanes; ++lane) {
        EXPECT_EQ(y0[lane],
                  modmul_type::to_operand(add_mod(a[lane], b[lane], N)));
        EXPECT_EQ(y1[lane], modmul_type::to_operand(mul_mod(
                                sub_mod(a[lane], b[lane], N), w[lane], N)));
      }
    }

    {
      vector_type x0{va}, x1{vb};
      modmul_type::butterfly_forward(x0, x1, vw, vwp, vw1, vw1p);
      const auto y0{io_type::extract(x0)};
      const auto y1{io_type::extract(x1)};
      for (std::uint64_t lane{}; lane < num_lanes; ++lane) {
        EXPECT_EQ(y0[lane], modmul_type::to_operand(mul_mod(
                                add_mod(a[lane], b[lane], N), w[lane], N)));
        EXPECT_EQ(y1[lane], modmul_type::to_operand(mul_mod(
                                sub_mod(a[lane], b[lane], N), w1[lane], N)));
      }
    }

    {
      vector_type x0{va}, x1{vb};
      modmul_type::butterfly_inverse(x0, x1, vw, vwp);
      const auto y0{io_type::extract(x0)};
      const auto y1{io_type::extract(x1)};
      for (std::uint64_t lane{}; lane < num_lanes; ++lane) {
        const std::uint64_t bw{mul_mod(b[lane], w[lane], N)};
        EXPECT_EQ(y0[lane], modmul_type::to_operand(add_mod(a[lane], bw, N)));
        EXPECT_EQ(y1[lane], modmul_type::to_operand(sub_mod(a[lane], bw, N)));
      }
    }
  }
}

using modulus_17_type = sventt::Modulus<UINT64_C(17), UINT64_C(3)>;
using modulus_52_type =
    sventt::Modulus<UINT64_C(0x000f'ffff'ffff'f001), UINT64_C(19)>;
using modulus_2_52_minus_1_type =
    sventt::Modulus<UINT64_C(0x000f'ffff'ffff'ffff)>;
using modulus_2_52_type = sventt::Modulus<UINT64_C(0x0010'0000'0000'0000)>;
using modulus_2_52_plus_1_type =
    sventt::Modulus<UINT64_C(0x0010'0000'0000'0001)>;

#if defined(__AVX2__) && defined(__FMA__)

TEST(Binary64ShoupAVX2, Moduli) {
  verify_modmul<sventt::UnsignedBinary64ShoupAVX2<modulus_17_type>>(1);
  verify_modmul<sventt::UnsignedBinary64ShoupAVX2<modulus_52_type>>(2);
  verify_modmul<sventt::UnsignedBinary64ShoupAVX2<modulus_2_52_minus_1_type>>(
      3);
  verify_modmul<sventt::UnsignedBinary64ShoupAVX2<modulus_2_52_type>>(4);
}

TEST(Binary64MontgomeryAVX2, Moduli) {
  verify_modmul<sventt::UnsignedBinary64MontgomeryAVX2<modulus_17_type>>(5);
  verify_modmul<sventt::UnsignedBinary64MontgomeryAVX2<modulus_52_type>>(6);
  verify_modmul<
      sventt::UnsignedBinary64MontgomeryAVX2<modulus_2_52_minus_1_type>, false>(
      7);
  verify_modmul<
      sventt::UnsignedBinary64MontgomeryAVX2<modulus_2_52_plus_1_type>, false>(
      8);
}

#endif

#if defined(__AVX512F__)

TEST(Binary64ShoupAVX512, Moduli) {
  verify_modmul<sventt::UnsignedBinary64ShoupAVX512<modulus_17_type>>(9);
  verify_modmul<sventt::UnsignedBinary64ShoupAVX512<modulus_52_type>>(10);
  verify_modmul<sventt::UnsignedBinary64ShoupAVX512<modulus_2_52_minus_1_type>>(
      11);
  verify_modmul<sventt::UnsignedBinary64ShoupAVX512<modulus_2_52_type>>(12);
}

TEST(Binary64MontgomeryAVX512, Moduli) {
  verify_modmul<sventt::UnsignedBinary64MontgomeryAVX512<modulus_17_type>>(13);
  verify_modmul<sventt::UnsignedBinary64MontgomeryAVX512<modulus_52_type>>(14);
  verify_modmul<
      sventt::UnsignedBinary64MontgomeryAVX512<modulus_2_52_minus_1_type>,
      false>(15);
  verify_modmul<
      sventt::UnsignedBinary64MontgomeryAVX512<modulus_2_52_plus_1_type>,
      false>(16);
}

#endif

#if defined(__ARM_FEATURE_SVE) && __ARM_FEATURE_SVE_BITS != 0

TEST(Binary64ShoupSVE, Moduli) {
  verify_modmul<sventt::UnsignedBinary64ShoupSVE<modulus_17_type>>(17);
  verify_modmul<sventt::UnsignedBinary64ShoupSVE<modulus_52_type>>(18);
  verify_modmul<sventt::UnsignedBinary64ShoupSVE<modulus_2_52_minus_1_type>>(
      19);
  verify_modmul<sventt::UnsignedBinary64ShoupSVE<modulus_2_52_type>>(20);
}

TEST(Binary64MontgomerySVE, Moduli) {
  verify_modmul<sventt::UnsignedBinary64MontgomerySVE<modulus_17_type>>(21);
  verify_modmul<sventt::UnsignedBinary64MontgomerySVE<modulus_52_type>>(22);
  verify_modmul<
      sventt::UnsignedBinary64MontgomerySVE<modulus_2_52_minus_1_type>, false>(
      23);
  verify_modmul<sventt::UnsignedBinary64MontgomerySVE<modulus_2_52_plus_1_type>,
                false>(24);
}

#endif

#if defined(__ARM_NEON)

TEST(Binary64ShoupASIMD, Moduli) {
  verify_modmul<sventt::UnsignedBinary64ShoupASIMD<modulus_17_type>>(25);
  verify_modmul<sventt::UnsignedBinary64ShoupASIMD<modulus_52_type>>(26);
  verify_modmul<sventt::UnsignedBinary64ShoupASIMD<modulus_2_52_minus_1_type>>(
      27);
  verify_modmul<sventt::UnsignedBinary64ShoupASIMD<modulus_2_52_type>>(28);
}

TEST(Binary64MontgomeryASIMD, Moduli) {
  verify_modmul<sventt::UnsignedBinary64MontgomeryASIMD<modulus_17_type>>(29);
  verify_modmul<sventt::UnsignedBinary64MontgomeryASIMD<modulus_52_type>>(30);
  verify_modmul<
      sventt::UnsignedBinary64MontgomeryASIMD<modulus_2_52_minus_1_type>,
      false>(31);
  verify_modmul<
      sventt::UnsignedBinary64MontgomeryASIMD<modulus_2_52_plus_1_type>, false>(
      32);
}

#endif

} // namespace

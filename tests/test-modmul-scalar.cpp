// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2025 Yukimasa Sugizaki

#include <cstdint>
#include <random>
#include <type_traits>

#include <gtest/gtest.h>

#include <sventt/sventt.hpp>

namespace {

inline std::uint64_t mul_mod(const std::uint64_t a, const std::uint64_t b,
                             const std::uint64_t N) {
  return static_cast<unsigned __int128>(a) * b % N;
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
    const std::uint64_t a_rep{is_montgomery ? modmul_type::to_montgomery(a)
                                            : a};
    const std::uint64_t b_rep{is_montgomery ? modmul_type::to_montgomery(b)
                                            : b};

    if constexpr (is_montgomery) {
      EXPECT_EQ(modmul_type::from_montgomery(a_rep), a);
    }

    const std::uint64_t bp{modmul_type::precompute(b_rep)};
    EXPECT_EQ(modmul_type::reconstruct(bp), b_rep);

    const std::uint64_t expected_rep{
        is_montgomery ? modmul_type::to_montgomery(mul_mod(a, b, N))
                      : mul_mod(a, b, N)};
    EXPECT_EQ(modmul_type::multiply(a_rep, b_rep) % N, expected_rep);
    EXPECT_EQ(modmul_type::multiply(a_rep, b_rep, bp) % N, expected_rep);
  }

  EXPECT_EQ(modmul_type::reconstruct(modmul_type::precompute(UINT64_C(0))),
            UINT64_C(0));
  const std::uint64_t one{is_montgomery ? modmul_type::to_montgomery(1)
                                        : UINT64_C(1)};
  EXPECT_EQ(modmul_type::reconstruct(modmul_type::precompute(one)), one);
}

constexpr std::uint64_t modulus_62{UINT64_C(0x3a00'0000'0000'0001)};
constexpr std::uint64_t modulus_62_non_friendly{
    UINT64_C(0x3a00'0000'0004'8001)};
constexpr std::uint64_t modulus_63{UINT64_C(0x7fff'fff9'0000'0001)};

using modulus_62_type =
    sventt::Modulus::Layer<sventt::Modulus::ModulusValue<modulus_62> +
                           sventt::Modulus::Generator<3>>;
using modulus_62_non_friendly_type = sventt::Modulus::Layer<
    sventt::Modulus::ModulusValue<modulus_62_non_friendly> +
    sventt::Modulus::Generator<3>>;
using modulus_63_type =
    sventt::Modulus::Layer<sventt::Modulus::ModulusValue<modulus_63> +
                           sventt::Modulus::Generator<3>>;

} // namespace

TEST(FixedPoint64Scalar, Modulus62) {
  verify_modmul<sventt::FixedPoint64Scalar<modulus_62_type>, false>(
      modulus_62, UINT64_C(1));
}

TEST(FixedPoint64Scalar, Modulus63) {
  verify_modmul<sventt::FixedPoint64Scalar<modulus_63_type>, false>(
      modulus_63, UINT64_C(2));
}

TEST(PAdic64Scalar, Modulus62) {
  verify_modmul<sventt::PAdic64Scalar<modulus_62_type>, true>(modulus_62,
                                                              UINT64_C(3));
}

TEST(PAdic64Scalar, Modulus62NonFriendly) {
  verify_modmul<sventt::PAdic64Scalar<modulus_62_non_friendly_type>, true>(
      modulus_62_non_friendly, UINT64_C(4));
}

TEST(PAdic64Scalar, Modulus63) {
  verify_modmul<sventt::PAdic64Scalar<modulus_63_type>, true>(modulus_63,
                                                              UINT64_C(5));
}

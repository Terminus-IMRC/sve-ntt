// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2026 Yukimasa Sugizaki

#ifndef SVENTT_TESTS_MODMUL_BENCH_HPP_INCLUDED
#define SVENTT_TESTS_MODMUL_BENCH_HPP_INCLUDED

#include <cstdint>
#include <random>

#include <sventt/modulus.hpp>

namespace modmul_bench {

inline constexpr std::uint64_t seed{UINT64_C(12345)};

using modulus_62_type = sventt::Modulus::Layer<
    sventt::Modulus::ModulusValue<UINT64_C(0x3a00'0000'0000'0001)> +
    sventt::Modulus::Generator<UINT64_C(3)>>;
using modulus_63_type = sventt::Modulus::Layer<
    sventt::Modulus::ModulusValue<UINT64_C(0x7fff'ffff'ffff'ffe9)> +
    sventt::Modulus::Generator<UINT64_C(3)>>;
using modulus_64_type = sventt::Modulus::Layer<
    sventt::Modulus::ModulusValue<UINT64_C(0xffff'fc6e'8000'0001)> +
    sventt::Modulus::Generator<UINT64_C(3)>>;
using modulus_low32_one_type = sventt::Modulus::Layer<
    sventt::Modulus::ModulusValue<UINT64_C(0x7fff'fff9'0000'0001)> +
    sventt::Modulus::Generator<UINT64_C(3)>>;
using modulus_goldilocks_type = sventt::Modulus::Layer<
    sventt::Modulus::ModulusValue<UINT64_C(0xffff'ffff'0000'0001)> +
    sventt::Modulus::Generator<UINT64_C(3)>>;

inline std::uint64_t random_residue(std::default_random_engine &rng,
                                    const std::uint64_t N) {
  std::uniform_int_distribution<std::uint64_t> dist{UINT64_C(0), N - 1};
  return dist(rng);
}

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

} // namespace modmul_bench

#endif /* SVENTT_TESTS_MODMUL_BENCH_HPP_INCLUDED */

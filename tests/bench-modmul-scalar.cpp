// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2026 Yukimasa Sugizaki

#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>

#include <benchmark/benchmark.h>

#include <sventt/sventt.hpp>

#include "modmul-bench.hpp"

namespace {

enum class scalar_operation {
  precompute,
  multiply,
  multiply_precomputed,
};

template <class modmul_type>
void verify_scalar_modmul(const std::string &label) {
  using modulus_type = typename modmul_type::modulus_type;
  constexpr std::uint64_t N{modulus_type::get_modulus()};

  std::default_random_engine rng{modmul_bench::seed};

  for (std::uint64_t i{}; i < 64; ++i) {
    const std::uint64_t a{modmul_bench::random_residue(rng, N)};
    const std::uint64_t b{modmul_bench::random_residue(rng, N)};
    const std::uint64_t ar{modmul_type::to_montgomery(a)};
    const std::uint64_t br{modmul_type::to_montgomery(b)};

    const std::uint64_t expected{
        modmul_type::to_montgomery(modmul_bench::mul_mod(a, b, N))};
    const std::uint64_t bp{modmul_type::precompute(br)};
    if (modmul_type::multiply(ar, br, bp) % N != expected) {
      throw std::runtime_error{label + ": multiply with precomputation"};
    }
    if (modmul_type::multiply(ar, br) % N != expected) {
      throw std::runtime_error{label + ": multiply without precomputation"};
    }
  }

  std::cout << "Verified " << label << std::endl;
}

template <class modmul_type, scalar_operation operation>
void benchmark_scalar_operation(benchmark::State &state) {
  using modulus_type = typename modmul_type::modulus_type;
  constexpr std::uint64_t N{modulus_type::get_modulus()};
  constexpr std::uint64_t repetitions{64};

  std::default_random_engine rng{modmul_bench::seed};

  if constexpr (operation == scalar_operation::precompute) {
    std::uint64_t b{
        modmul_type::to_montgomery(modmul_bench::random_residue(rng, N))};
    benchmark::DoNotOptimize(b);
    for (auto _ : state) {
      for (std::uint64_t r{}; r < repetitions; ++r) {
        b = modmul_type::precompute(b);
      }
      benchmark::DoNotOptimize(b);
    }
  } else if constexpr (operation == scalar_operation::multiply) {
    std::uint64_t a{
        modmul_type::to_montgomery(modmul_bench::random_residue(rng, N))};
    std::uint64_t b{
        modmul_type::to_montgomery(modmul_bench::random_residue(rng, N))};
    benchmark::DoNotOptimize(a);
    benchmark::DoNotOptimize(b);
    for (auto _ : state) {
      for (std::uint64_t r{}; r < repetitions; ++r) {
        const std::uint64_t c{modmul_type::multiply(a, b)};
        a = b;
        b = c;
      }
      benchmark::DoNotOptimize(b);
    }
  } else {
    std::uint64_t a{
        modmul_type::to_montgomery(modmul_bench::random_residue(rng, N))};
    std::uint64_t b{
        modmul_type::to_montgomery(modmul_bench::random_residue(rng, N))};
    std::uint64_t bp{modmul_type::precompute(b)};
    benchmark::DoNotOptimize(a);
    benchmark::DoNotOptimize(b);
    benchmark::DoNotOptimize(bp);
    for (auto _ : state) {
      for (std::uint64_t r{}; r < repetitions; ++r) {
        a = modmul_type::multiply(a, b, bp);
      }
      benchmark::DoNotOptimize(a);
    }
  }

  state.SetItemsProcessed(state.iterations() * repetitions);
  state.counters["lanes"] = 1;
}

template <class modmul_type>
void register_scalar_modmul(const std::string &label) {
  verify_scalar_modmul<modmul_type>(label);

  const std::string prefix{"Scalar/" + label + "/"};
  benchmark::RegisterBenchmark(
      prefix + "precompute",
      benchmark_scalar_operation<modmul_type, scalar_operation::precompute>);
  benchmark::RegisterBenchmark(
      prefix + "multiply",
      benchmark_scalar_operation<modmul_type, scalar_operation::multiply>);
  benchmark::RegisterBenchmark(
      prefix + "multiply_precomputed",
      benchmark_scalar_operation<modmul_type,
                                 scalar_operation::multiply_precomputed>);
}

} // namespace

int main(int argc, char **argv) {
  benchmark::Initialize(&argc, argv);
  if (benchmark::ReportUnrecognizedArguments(argc, argv)) {
    return 1;
  }

  using namespace modmul_bench;

  /*
   * Scalar modmul classes expose only precompute and multiply, and their
   * raw products are reduced only modulo 2^64, so 64-bit moduli are omitted.
   */
  register_scalar_modmul<sventt::PAdic64Scalar<modulus_62_type>>(
      "PAdic64Scalar/62-bit");
  register_scalar_modmul<sventt::FixedPoint64Scalar<modulus_62_type>>(
      "FixedPoint64Scalar/62-bit");

  register_scalar_modmul<sventt::PAdic64Scalar<modulus_63_type>>(
      "PAdic64Scalar/63-bit");
  register_scalar_modmul<sventt::FixedPoint64Scalar<modulus_63_type>>(
      "FixedPoint64Scalar/63-bit");

  register_scalar_modmul<sventt::PAdic64Scalar<modulus_low32_one_type>>(
      "PAdic64Scalar/low32-one");
  register_scalar_modmul<sventt::FixedPoint64Scalar<modulus_low32_one_type>>(
      "FixedPoint64Scalar/low32-one");

  benchmark::RunSpecifiedBenchmarks();
  benchmark::Shutdown();
}

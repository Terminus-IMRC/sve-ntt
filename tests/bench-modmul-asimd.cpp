// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2026 Yukimasa Sugizaki

#include <array>
#include <cfenv>
#include <cstdint>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>

#include <benchmark/benchmark.h>

#include <sventt/sventt.hpp>

#include "modmul-bench.hpp"

namespace {

enum class asimd_operation {
  add,
  subtract,
  precompute,
  multiply,
  multiply_precomputed,
  multiply_normalize,
  multiply_normalize_precomputed,
  butterfly_forward,
  butterfly_forward_twiddle,
  butterfly_forward_two_twiddles,
  butterfly_inverse,
  butterfly_inverse_twiddle,
};

constexpr std::uint64_t lanes{2};

template <class modmul_type>
uint64x2_t random_rep_vector(std::mt19937_64 &rng) {
  using modulus_type = typename modmul_type::modulus_type;
  constexpr std::uint64_t N{modulus_type::get_modulus()};

  alignas(16) std::array<std::uint64_t, lanes> values;
  for (std::uint64_t &value : values) {
    value = modmul_type::to_montgomery(modmul_bench::random_residue(rng, N));
  }
  return sventt::asimd::load(values.data());
}

inline std::array<std::uint64_t, lanes> get_lanes(const uint64x2_t x) {
  alignas(16) std::array<std::uint64_t, lanes> values;
  sventt::asimd::store(values.data(), x);
  return values;
}

template <class modmul_type>
void verify_asimd_modmul(const std::string &label) {
  using modulus_type = typename modmul_type::modulus_type;
  constexpr std::uint64_t N{modulus_type::get_modulus()};

  std::mt19937_64 rng{modmul_bench::seed};

  const auto fail = [&label](const char *const operation,
                             const std::uint64_t lane) {
    std::ostringstream stream;
    stream << label << ": " << operation << " mismatch at lane " << lane;
    throw std::runtime_error{stream.str()};
  };

  for (std::uint64_t iteration{}; iteration < 32; ++iteration) {
    std::array<std::uint64_t, lanes> a, b, w, w0, w1;
    std::array<std::uint64_t, lanes> ar, br, wr, w0r, w1r;
    for (std::uint64_t lane{}; lane < lanes; ++lane) {
      a[lane] = modmul_bench::random_residue(rng, N);
      b[lane] = modmul_bench::random_residue(rng, N);
      w[lane] = modmul_bench::random_residue(rng, N);
      w0[lane] = modmul_bench::random_residue(rng, N);
      w1[lane] = modmul_bench::random_residue(rng, N);
      ar[lane] = modmul_type::to_montgomery(a[lane]);
      br[lane] = modmul_type::to_montgomery(b[lane]);
      wr[lane] = modmul_type::to_montgomery(w[lane]);
      w0r[lane] = modmul_type::to_montgomery(w0[lane]);
      w1r[lane] = modmul_type::to_montgomery(w1[lane]);
    }

    const uint64x2_t va{sventt::asimd::load(ar.data())};
    const uint64x2_t vb{sventt::asimd::load(br.data())};
    const uint64x2_t vw{sventt::asimd::load(wr.data())};
    const uint64x2_t vw0{sventt::asimd::load(w0r.data())};
    const uint64x2_t vw1{sventt::asimd::load(w1r.data())};
    const uint64x2_t vbp{modmul_type::precompute(vb)};
    const uint64x2_t vwp{modmul_type::precompute(vw)};
    const uint64x2_t vw0p{modmul_type::precompute(vw0)};
    const uint64x2_t vw1p{modmul_type::precompute(vw1)};

    {
      const auto actual{get_lanes(vwp)};
      for (std::uint64_t lane{}; lane < lanes; ++lane) {
        if (actual[lane] != modmul_type::precompute(wr[lane])) {
          fail("precompute", lane);
        }
      }
    }

    {
      const auto actual{get_lanes(modmul_type::add(va, vb))};
      const auto actual_sub{get_lanes(modmul_type::subtract(va, vb))};
      for (std::uint64_t lane{}; lane < lanes; ++lane) {
        const std::uint64_t expected_add{modmul_type::to_montgomery(
            modmul_bench::add_mod(a[lane], b[lane], N))};
        const std::uint64_t expected_sub{modmul_type::to_montgomery(
            modmul_bench::sub_mod(a[lane], b[lane], N))};
        if (actual[lane] != expected_add) {
          fail("add", lane);
        }
        if (actual_sub[lane] != expected_sub) {
          fail("subtract", lane);
        }
      }
    }

    {
      const auto actual{get_lanes(modmul_type::multiply(va, vb))};
      const auto actual_precomputed{
          get_lanes(modmul_type::multiply(va, vb, vbp))};
      const auto actual_normalized{
          get_lanes(modmul_type::multiply_normalize(va, vb))};
      const auto actual_normalized_precomputed{
          get_lanes(modmul_type::multiply_normalize(va, vb, vbp))};
      for (std::uint64_t lane{}; lane < lanes; ++lane) {
        const std::uint64_t expected{modmul_type::to_montgomery(
            modmul_bench::mul_mod(a[lane], b[lane], N))};
        if ((actual[lane] != expected && actual[lane] % N != expected)) {
          fail("multiply", lane);
        }
        if ((actual_precomputed[lane] != expected &&
             actual_precomputed[lane] % N != expected)) {
          fail("multiply_precomputed", lane);
        }
        if (actual_normalized[lane] != expected) {
          fail("multiply_normalize", lane);
        }
        if (actual_normalized_precomputed[lane] != expected) {
          fail("multiply_normalize_precomputed", lane);
        }
      }
    }

    {
      uint64x2_t x0{va}, x1{vb};
      modmul_type::butterfly_forward(x0, x1);
      const auto actual0{get_lanes(x0)};
      const auto actual1{get_lanes(x1)};
      for (std::uint64_t lane{}; lane < lanes; ++lane) {
        const std::uint64_t expected0{modmul_type::to_montgomery(
            modmul_bench::add_mod(a[lane], b[lane], N))};
        const std::uint64_t expected1{modmul_type::to_montgomery(
            modmul_bench::sub_mod(a[lane], b[lane], N))};
        if (actual0[lane] != expected0 || actual1[lane] != expected1) {
          fail("butterfly_forward", lane);
        }
      }
    }

    {
      uint64x2_t x0{va}, x1{vb};
      modmul_type::butterfly_forward(x0, x1, vw, vwp);
      const auto actual0{get_lanes(x0)};
      const auto actual1{get_lanes(x1)};
      for (std::uint64_t lane{}; lane < lanes; ++lane) {
        const std::uint64_t expected0{modmul_type::to_montgomery(
            modmul_bench::add_mod(a[lane], b[lane], N))};
        const std::uint64_t expected1{
            modmul_type::to_montgomery(modmul_bench::mul_mod(
                modmul_bench::sub_mod(a[lane], b[lane], N), w[lane], N))};
        if (actual0[lane] != expected0 || actual1[lane] != expected1) {
          fail("butterfly_forward_twiddle", lane);
        }
      }
    }

    {
      uint64x2_t x0{va}, x1{vb};
      modmul_type::butterfly_forward(x0, x1, vw0, vw0p, vw1, vw1p);
      const auto actual0{get_lanes(x0)};
      const auto actual1{get_lanes(x1)};
      for (std::uint64_t lane{}; lane < lanes; ++lane) {
        const std::uint64_t expected0{
            modmul_type::to_montgomery(modmul_bench::mul_mod(
                modmul_bench::add_mod(a[lane], b[lane], N), w0[lane], N))};
        const std::uint64_t expected1{
            modmul_type::to_montgomery(modmul_bench::mul_mod(
                modmul_bench::sub_mod(a[lane], b[lane], N), w1[lane], N))};
        if (actual0[lane] != expected0 || actual1[lane] != expected1) {
          fail("butterfly_forward_two_twiddles", lane);
        }
      }
    }

    {
      uint64x2_t x0{va}, x1{vb};
      modmul_type::butterfly_inverse(x0, x1);
      const auto actual0{get_lanes(x0)};
      const auto actual1{get_lanes(x1)};
      for (std::uint64_t lane{}; lane < lanes; ++lane) {
        const std::uint64_t expected0{modmul_type::to_montgomery(
            modmul_bench::add_mod(a[lane], b[lane], N))};
        const std::uint64_t expected1{modmul_type::to_montgomery(
            modmul_bench::sub_mod(a[lane], b[lane], N))};
        if (actual0[lane] != expected0 || actual1[lane] != expected1) {
          fail("butterfly_inverse", lane);
        }
      }
    }

    {
      uint64x2_t x0{va}, x1{vb};
      modmul_type::butterfly_inverse(x0, x1, vw, vwp);
      const auto actual0{get_lanes(x0)};
      const auto actual1{get_lanes(x1)};
      for (std::uint64_t lane{}; lane < lanes; ++lane) {
        const std::uint64_t bw{modmul_bench::mul_mod(b[lane], w[lane], N)};
        const std::uint64_t expected0{
            modmul_type::to_montgomery(modmul_bench::add_mod(a[lane], bw, N))};
        const std::uint64_t expected1{
            modmul_type::to_montgomery(modmul_bench::sub_mod(a[lane], bw, N))};
        if (actual0[lane] != expected0 || actual1[lane] != expected1) {
          fail("butterfly_inverse_twiddle", lane);
        }
      }
    }
  }

  std::cout << "Verified " << label << std::endl;
}

template <class modmul_type, asimd_operation operation>
void benchmark_asimd_operation(benchmark::State &state) {
  constexpr std::uint64_t repetitions{64};

  std::mt19937_64 rng{modmul_bench::seed};

  if constexpr (operation == asimd_operation::add) {
    uint64x2_t a{random_rep_vector<modmul_type>(rng)};
    const uint64x2_t b{random_rep_vector<modmul_type>(rng)};
    for (auto _ : state) {
      for (std::uint64_t r{}; r < repetitions; ++r) {
        a = modmul_type::add(a, b);
      }
      benchmark::DoNotOptimize(a);
    }
  } else if constexpr (operation == asimd_operation::subtract) {
    uint64x2_t a{random_rep_vector<modmul_type>(rng)};
    const uint64x2_t b{random_rep_vector<modmul_type>(rng)};
    for (auto _ : state) {
      for (std::uint64_t r{}; r < repetitions; ++r) {
        a = modmul_type::subtract(a, b);
      }
      benchmark::DoNotOptimize(a);
    }
  } else if constexpr (operation == asimd_operation::precompute) {
    uint64x2_t a{random_rep_vector<modmul_type>(rng)};
    for (auto _ : state) {
      for (std::uint64_t r{}; r < repetitions; ++r) {
        a = modmul_type::precompute(a);
      }
      benchmark::DoNotOptimize(a);
    }
  } else if constexpr (operation == asimd_operation::multiply) {
    uint64x2_t a{random_rep_vector<modmul_type>(rng)};
    uint64x2_t b{random_rep_vector<modmul_type>(rng)};
    for (auto _ : state) {
      for (std::uint64_t r{}; r < repetitions; ++r) {
        const uint64x2_t c{modmul_type::multiply(a, b)};
        a = b;
        b = c;
      }
      benchmark::DoNotOptimize(b);
    }
  } else if constexpr (operation == asimd_operation::multiply_precomputed) {
    uint64x2_t a{random_rep_vector<modmul_type>(rng)};
    const uint64x2_t b{random_rep_vector<modmul_type>(rng)};
    const uint64x2_t bp{modmul_type::precompute(b)};
    for (auto _ : state) {
      for (std::uint64_t r{}; r < repetitions; ++r) {
        a = modmul_type::multiply(a, b, bp);
      }
      benchmark::DoNotOptimize(a);
    }
  } else if constexpr (operation == asimd_operation::multiply_normalize) {
    uint64x2_t a{random_rep_vector<modmul_type>(rng)};
    uint64x2_t b{random_rep_vector<modmul_type>(rng)};
    for (auto _ : state) {
      for (std::uint64_t r{}; r < repetitions; ++r) {
        const uint64x2_t c{modmul_type::multiply_normalize(a, b)};
        a = b;
        b = c;
      }
      benchmark::DoNotOptimize(b);
    }
  } else if constexpr (operation ==
                       asimd_operation::multiply_normalize_precomputed) {
    uint64x2_t a{random_rep_vector<modmul_type>(rng)};
    const uint64x2_t b{random_rep_vector<modmul_type>(rng)};
    const uint64x2_t bp{modmul_type::precompute(b)};
    for (auto _ : state) {
      for (std::uint64_t r{}; r < repetitions; ++r) {
        a = modmul_type::multiply_normalize(a, b, bp);
      }
      benchmark::DoNotOptimize(a);
    }
  } else if constexpr (operation == asimd_operation::butterfly_forward) {
    uint64x2_t x0{random_rep_vector<modmul_type>(rng)};
    uint64x2_t x1{random_rep_vector<modmul_type>(rng)};
    for (auto _ : state) {
      for (std::uint64_t r{}; r < repetitions; ++r) {
        modmul_type::butterfly_forward(x0, x1);
      }
      benchmark::DoNotOptimize(x0);
      benchmark::DoNotOptimize(x1);
    }
  } else if constexpr (operation ==
                       asimd_operation::butterfly_forward_twiddle) {
    uint64x2_t x0{random_rep_vector<modmul_type>(rng)};
    uint64x2_t x1{random_rep_vector<modmul_type>(rng)};
    const uint64x2_t w{random_rep_vector<modmul_type>(rng)};
    const uint64x2_t wp{modmul_type::precompute(w)};
    for (auto _ : state) {
      for (std::uint64_t r{}; r < repetitions; ++r) {
        modmul_type::butterfly_forward(x0, x1, w, wp);
      }
      benchmark::DoNotOptimize(x0);
      benchmark::DoNotOptimize(x1);
    }
  } else if constexpr (operation ==
                       asimd_operation::butterfly_forward_two_twiddles) {
    uint64x2_t x0{random_rep_vector<modmul_type>(rng)};
    uint64x2_t x1{random_rep_vector<modmul_type>(rng)};
    const uint64x2_t w0{random_rep_vector<modmul_type>(rng)};
    const uint64x2_t w1{random_rep_vector<modmul_type>(rng)};
    const uint64x2_t w0p{modmul_type::precompute(w0)};
    const uint64x2_t w1p{modmul_type::precompute(w1)};
    for (auto _ : state) {
      for (std::uint64_t r{}; r < repetitions; ++r) {
        modmul_type::butterfly_forward(x0, x1, w0, w0p, w1, w1p);
      }
      benchmark::DoNotOptimize(x0);
      benchmark::DoNotOptimize(x1);
    }
  } else if constexpr (operation == asimd_operation::butterfly_inverse) {
    uint64x2_t x0{random_rep_vector<modmul_type>(rng)};
    uint64x2_t x1{random_rep_vector<modmul_type>(rng)};
    for (auto _ : state) {
      for (std::uint64_t r{}; r < repetitions; ++r) {
        modmul_type::butterfly_inverse(x0, x1);
      }
      benchmark::DoNotOptimize(x0);
      benchmark::DoNotOptimize(x1);
    }
  } else {
    uint64x2_t x0{random_rep_vector<modmul_type>(rng)};
    uint64x2_t x1{random_rep_vector<modmul_type>(rng)};
    const uint64x2_t w{random_rep_vector<modmul_type>(rng)};
    const uint64x2_t wp{modmul_type::precompute(w)};
    for (auto _ : state) {
      for (std::uint64_t r{}; r < repetitions; ++r) {
        modmul_type::butterfly_inverse(x0, x1, w, wp);
      }
      benchmark::DoNotOptimize(x0);
      benchmark::DoNotOptimize(x1);
    }
  }

  state.SetItemsProcessed(state.iterations() * repetitions);
  state.counters["lanes"] = lanes;
}

template <class modmul_type, bool has_precompute_cost = true>
void register_asimd_modmul(const std::string &label) {
  verify_asimd_modmul<modmul_type>(label);

  const std::string prefix{"ASIMD/" + label + "/"};
  benchmark::RegisterBenchmark(
      prefix + "add",
      benchmark_asimd_operation<modmul_type, asimd_operation::add>);
  benchmark::RegisterBenchmark(
      prefix + "subtract",
      benchmark_asimd_operation<modmul_type, asimd_operation::subtract>);
  if constexpr (has_precompute_cost) {
    benchmark::RegisterBenchmark(
        prefix + "precompute",
        benchmark_asimd_operation<modmul_type, asimd_operation::precompute>);
  }
  benchmark::RegisterBenchmark(
      prefix + "multiply",
      benchmark_asimd_operation<modmul_type, asimd_operation::multiply>);
  benchmark::RegisterBenchmark(
      prefix + "multiply_precomputed",
      benchmark_asimd_operation<modmul_type,
                                asimd_operation::multiply_precomputed>);
  benchmark::RegisterBenchmark(
      prefix + "multiply_normalize",
      benchmark_asimd_operation<modmul_type,
                                asimd_operation::multiply_normalize>);
  benchmark::RegisterBenchmark(
      prefix + "multiply_normalize_precomputed",
      benchmark_asimd_operation<
          modmul_type, asimd_operation::multiply_normalize_precomputed>);
  benchmark::RegisterBenchmark(
      prefix + "butterfly_forward",
      benchmark_asimd_operation<modmul_type,
                                asimd_operation::butterfly_forward>);
  benchmark::RegisterBenchmark(
      prefix + "butterfly_forward_twiddle",
      benchmark_asimd_operation<modmul_type,
                                asimd_operation::butterfly_forward_twiddle>);
  benchmark::RegisterBenchmark(
      prefix + "butterfly_forward_two_twiddles",
      benchmark_asimd_operation<
          modmul_type, asimd_operation::butterfly_forward_two_twiddles>);
  benchmark::RegisterBenchmark(
      prefix + "butterfly_inverse",
      benchmark_asimd_operation<modmul_type,
                                asimd_operation::butterfly_inverse>);
  benchmark::RegisterBenchmark(
      prefix + "butterfly_inverse_twiddle",
      benchmark_asimd_operation<modmul_type,
                                asimd_operation::butterfly_inverse_twiddle>);
}

} // namespace

int main(int argc, char **argv) {
  std::fesetround(FE_TOWARDZERO);
  benchmark::Initialize(&argc, argv);
  if (benchmark::ReportUnrecognizedArguments(argc, argv)) {
    return 1;
  }

  using namespace modmul_bench;

  register_asimd_modmul<sventt::FixedPoint64ASIMD<modulus_p52_type>>(
      "FixedPoint64ASIMD/52-bit");
  register_asimd_modmul<sventt::PAdic64ASIMD<modulus_p52_type>>(
      "PAdic64ASIMD/52-bit");
  register_asimd_modmul<sventt::UnsignedBinary64ShoupASIMD<modulus_p52_type>>(
      "UnsignedBinary64ShoupASIMD/52-bit");
  register_asimd_modmul<
      sventt::UnsignedBinary64MontgomeryASIMD<modulus_p52_type>>(
      "UnsignedBinary64MontgomeryASIMD/52-bit");

  register_asimd_modmul<sventt::PAdic64ASIMD<modulus_62_type>>(
      "PAdic64ASIMD/62-bit");
  register_asimd_modmul<sventt::FixedPoint64ASIMD<modulus_62_type>>(
      "FixedPoint64ASIMD/62-bit");
  register_asimd_modmul<sventt::PAdicInterleave64ASIMD<modulus_62_type>, false>(
      "PAdicInterleave64ASIMD/62-bit");

  register_asimd_modmul<sventt::PAdic64ASIMD<modulus_63_type>>(
      "PAdic64ASIMD/63-bit");
  register_asimd_modmul<sventt::FixedPoint64ASIMD<modulus_63_type>>(
      "FixedPoint64ASIMD/63-bit");

  register_asimd_modmul<sventt::PAdic64ASIMD<modulus_64_type>>(
      "PAdic64ASIMD/64-bit");

  register_asimd_modmul<sventt::PAdic64ASIMD<modulus_low32_one_type>>(
      "PAdic64ASIMD/low32-one");
  register_asimd_modmul<sventt::FixedPoint64ASIMD<modulus_low32_one_type>>(
      "FixedPoint64ASIMD/low32-one");
  register_asimd_modmul<sventt::PAdicInterleave64ASIMD<modulus_low32_one_type>,
                        false>("PAdicInterleave64ASIMD/low32-one");

  register_asimd_modmul<sventt::PAdic64ASIMD<modulus_goldilocks_type>>(
      "PAdic64ASIMD/Goldilocks-like");

  benchmark::RunSpecifiedBenchmarks();
  benchmark::Shutdown();
}

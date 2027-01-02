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

enum class avx512_operation {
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

constexpr std::uint64_t lanes{8};

template <class modmul_type> __m512i random_rep_vector(std::mt19937_64 &rng) {
  using modulus_type = typename modmul_type::modulus_type;
  constexpr std::uint64_t N{modulus_type::get_modulus()};

  alignas(64) std::array<std::uint64_t, lanes> values;
  for (std::uint64_t &value : values) {
    value = modmul_type::to_montgomery(modmul_bench::random_residue(rng, N));
  }
  return sventt::avx512::load(values.data());
}

inline std::array<std::uint64_t, lanes> get_lanes(const __m512i x) {
  alignas(64) std::array<std::uint64_t, lanes> values;
  sventt::avx512::store(values.data(), x);
  return values;
}

template <class modmul_type>
void verify_avx512_modmul(const std::string &label) {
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

    const __m512i va{sventt::avx512::load(ar.data())};
    const __m512i vb{sventt::avx512::load(br.data())};
    const __m512i vw{sventt::avx512::load(wr.data())};
    const __m512i vw0{sventt::avx512::load(w0r.data())};
    const __m512i vw1{sventt::avx512::load(w1r.data())};
    const __m512i vbp{modmul_type::precompute(vb)};
    const __m512i vwp{modmul_type::precompute(vw)};
    const __m512i vw0p{modmul_type::precompute(vw0)};
    const __m512i vw1p{modmul_type::precompute(vw1)};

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
      __m512i x0{va}, x1{vb};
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
      __m512i x0{va}, x1{vb};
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
      __m512i x0{va}, x1{vb};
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
      __m512i x0{va}, x1{vb};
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
      __m512i x0{va}, x1{vb};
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

template <class modmul_type, avx512_operation operation>
void benchmark_avx512_operation(benchmark::State &state) {
  constexpr std::uint64_t repetitions{64};

  std::mt19937_64 rng{modmul_bench::seed};

  if constexpr (operation == avx512_operation::add) {
    __m512i a{random_rep_vector<modmul_type>(rng)};
    const __m512i b{random_rep_vector<modmul_type>(rng)};
    for (auto _ : state) {
      for (std::uint64_t r{}; r < repetitions; ++r) {
        a = modmul_type::add(a, b);
      }
      benchmark::DoNotOptimize(a);
    }
  } else if constexpr (operation == avx512_operation::subtract) {
    __m512i a{random_rep_vector<modmul_type>(rng)};
    const __m512i b{random_rep_vector<modmul_type>(rng)};
    for (auto _ : state) {
      for (std::uint64_t r{}; r < repetitions; ++r) {
        a = modmul_type::subtract(a, b);
      }
      benchmark::DoNotOptimize(a);
    }
  } else if constexpr (operation == avx512_operation::precompute) {
    __m512i a{random_rep_vector<modmul_type>(rng)};
    for (auto _ : state) {
      for (std::uint64_t r{}; r < repetitions; ++r) {
        a = modmul_type::precompute(a);
      }
      benchmark::DoNotOptimize(a);
    }
  } else if constexpr (operation == avx512_operation::multiply) {
    __m512i a{random_rep_vector<modmul_type>(rng)};
    __m512i b{random_rep_vector<modmul_type>(rng)};
    for (auto _ : state) {
      for (std::uint64_t r{}; r < repetitions; ++r) {
        const __m512i c{modmul_type::multiply(a, b)};
        a = b;
        b = c;
      }
      benchmark::DoNotOptimize(b);
    }
  } else if constexpr (operation == avx512_operation::multiply_precomputed) {
    __m512i a{random_rep_vector<modmul_type>(rng)};
    const __m512i b{random_rep_vector<modmul_type>(rng)};
    const __m512i bp{modmul_type::precompute(b)};
    for (auto _ : state) {
      for (std::uint64_t r{}; r < repetitions; ++r) {
        a = modmul_type::multiply(a, b, bp);
      }
      benchmark::DoNotOptimize(a);
    }
  } else if constexpr (operation == avx512_operation::multiply_normalize) {
    __m512i a{random_rep_vector<modmul_type>(rng)};
    __m512i b{random_rep_vector<modmul_type>(rng)};
    for (auto _ : state) {
      for (std::uint64_t r{}; r < repetitions; ++r) {
        const __m512i c{modmul_type::multiply_normalize(a, b)};
        a = b;
        b = c;
      }
      benchmark::DoNotOptimize(b);
    }
  } else if constexpr (operation ==
                       avx512_operation::multiply_normalize_precomputed) {
    __m512i a{random_rep_vector<modmul_type>(rng)};
    const __m512i b{random_rep_vector<modmul_type>(rng)};
    const __m512i bp{modmul_type::precompute(b)};
    for (auto _ : state) {
      for (std::uint64_t r{}; r < repetitions; ++r) {
        a = modmul_type::multiply_normalize(a, b, bp);
      }
      benchmark::DoNotOptimize(a);
    }
  } else if constexpr (operation == avx512_operation::butterfly_forward) {
    __m512i x0{random_rep_vector<modmul_type>(rng)};
    __m512i x1{random_rep_vector<modmul_type>(rng)};
    for (auto _ : state) {
      for (std::uint64_t r{}; r < repetitions; ++r) {
        modmul_type::butterfly_forward(x0, x1);
      }
      benchmark::DoNotOptimize(x0);
      benchmark::DoNotOptimize(x1);
    }
  } else if constexpr (operation ==
                       avx512_operation::butterfly_forward_twiddle) {
    __m512i x0{random_rep_vector<modmul_type>(rng)};
    __m512i x1{random_rep_vector<modmul_type>(rng)};
    const __m512i w{random_rep_vector<modmul_type>(rng)};
    const __m512i wp{modmul_type::precompute(w)};
    for (auto _ : state) {
      for (std::uint64_t r{}; r < repetitions; ++r) {
        modmul_type::butterfly_forward(x0, x1, w, wp);
      }
      benchmark::DoNotOptimize(x0);
      benchmark::DoNotOptimize(x1);
    }
  } else if constexpr (operation ==
                       avx512_operation::butterfly_forward_two_twiddles) {
    __m512i x0{random_rep_vector<modmul_type>(rng)};
    __m512i x1{random_rep_vector<modmul_type>(rng)};
    const __m512i w0{random_rep_vector<modmul_type>(rng)};
    const __m512i w1{random_rep_vector<modmul_type>(rng)};
    const __m512i w0p{modmul_type::precompute(w0)};
    const __m512i w1p{modmul_type::precompute(w1)};
    for (auto _ : state) {
      for (std::uint64_t r{}; r < repetitions; ++r) {
        modmul_type::butterfly_forward(x0, x1, w0, w0p, w1, w1p);
      }
      benchmark::DoNotOptimize(x0);
      benchmark::DoNotOptimize(x1);
    }
  } else if constexpr (operation == avx512_operation::butterfly_inverse) {
    __m512i x0{random_rep_vector<modmul_type>(rng)};
    __m512i x1{random_rep_vector<modmul_type>(rng)};
    for (auto _ : state) {
      for (std::uint64_t r{}; r < repetitions; ++r) {
        modmul_type::butterfly_inverse(x0, x1);
      }
      benchmark::DoNotOptimize(x0);
      benchmark::DoNotOptimize(x1);
    }
  } else {
    __m512i x0{random_rep_vector<modmul_type>(rng)};
    __m512i x1{random_rep_vector<modmul_type>(rng)};
    const __m512i w{random_rep_vector<modmul_type>(rng)};
    const __m512i wp{modmul_type::precompute(w)};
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
void register_avx512_modmul(const std::string &label) {
  verify_avx512_modmul<modmul_type>(label);

  const std::string prefix{"AVX512/" + label + "/"};
  benchmark::RegisterBenchmark(
      prefix + "add",
      benchmark_avx512_operation<modmul_type, avx512_operation::add>);
  benchmark::RegisterBenchmark(
      prefix + "subtract",
      benchmark_avx512_operation<modmul_type, avx512_operation::subtract>);
  if constexpr (has_precompute_cost) {
    benchmark::RegisterBenchmark(
        prefix + "precompute",
        benchmark_avx512_operation<modmul_type, avx512_operation::precompute>);
  }
  benchmark::RegisterBenchmark(
      prefix + "multiply",
      benchmark_avx512_operation<modmul_type, avx512_operation::multiply>);
  benchmark::RegisterBenchmark(
      prefix + "multiply_precomputed",
      benchmark_avx512_operation<modmul_type,
                                 avx512_operation::multiply_precomputed>);
  benchmark::RegisterBenchmark(
      prefix + "multiply_normalize",
      benchmark_avx512_operation<modmul_type,
                                 avx512_operation::multiply_normalize>);
  benchmark::RegisterBenchmark(
      prefix + "multiply_normalize_precomputed",
      benchmark_avx512_operation<
          modmul_type, avx512_operation::multiply_normalize_precomputed>);
  benchmark::RegisterBenchmark(
      prefix + "butterfly_forward",
      benchmark_avx512_operation<modmul_type,
                                 avx512_operation::butterfly_forward>);
  benchmark::RegisterBenchmark(
      prefix + "butterfly_forward_twiddle",
      benchmark_avx512_operation<modmul_type,
                                 avx512_operation::butterfly_forward_twiddle>);
  benchmark::RegisterBenchmark(
      prefix + "butterfly_forward_two_twiddles",
      benchmark_avx512_operation<
          modmul_type, avx512_operation::butterfly_forward_two_twiddles>);
  benchmark::RegisterBenchmark(
      prefix + "butterfly_inverse",
      benchmark_avx512_operation<modmul_type,
                                 avx512_operation::butterfly_inverse>);
  benchmark::RegisterBenchmark(
      prefix + "butterfly_inverse_twiddle",
      benchmark_avx512_operation<modmul_type,
                                 avx512_operation::butterfly_inverse_twiddle>);
}

} // namespace

int main(int argc, char **argv) {
  std::fesetround(FE_TOWARDZERO);
  benchmark::Initialize(&argc, argv);
  if (benchmark::ReportUnrecognizedArguments(argc, argv)) {
    return 1;
  }

  using namespace modmul_bench;

  register_avx512_modmul<sventt::FixedPoint64AVX512<modulus_p52_type>>(
      "FixedPoint64AVX512/52-bit");
  register_avx512_modmul<sventt::PAdic64AVX512<modulus_p52_type>>(
      "PAdic64AVX512/52-bit");
  register_avx512_modmul<sventt::UnsignedBinary64ShoupAVX512<modulus_p52_type>>(
      "UnsignedBinary64ShoupAVX512/52-bit");
  register_avx512_modmul<
      sventt::UnsignedBinary64MontgomeryAVX512<modulus_p52_type>>(
      "UnsignedBinary64MontgomeryAVX512/52-bit");

  register_avx512_modmul<sventt::PAdic64AVX512<modulus_62_type>>(
      "PAdic64AVX512/62-bit");
  register_avx512_modmul<sventt::FixedPoint64AVX512<modulus_62_type>>(
      "FixedPoint64AVX512/62-bit");
  register_avx512_modmul<sventt::PAdicInterleave64AVX512<modulus_62_type>,
                         false>("PAdicInterleave64AVX512/62-bit");

  register_avx512_modmul<sventt::PAdic64AVX512<modulus_63_type>>(
      "PAdic64AVX512/63-bit");
  register_avx512_modmul<sventt::FixedPoint64AVX512<modulus_63_type>>(
      "FixedPoint64AVX512/63-bit");

  register_avx512_modmul<sventt::PAdic64AVX512<modulus_64_type>>(
      "PAdic64AVX512/64-bit");

  register_avx512_modmul<sventt::PAdic64AVX512<modulus_low32_one_type>>(
      "PAdic64AVX512/low32-one");
  register_avx512_modmul<sventt::FixedPoint64AVX512<modulus_low32_one_type>>(
      "FixedPoint64AVX512/low32-one");
  register_avx512_modmul<
      sventt::PAdicInterleave64AVX512<modulus_low32_one_type>, false>(
      "PAdicInterleave64AVX512/low32-one");

  register_avx512_modmul<sventt::PAdic64AVX512<modulus_goldilocks_type>>(
      "PAdic64AVX512/Goldilocks-like");

  benchmark::RunSpecifiedBenchmarks();
  benchmark::Shutdown();
}

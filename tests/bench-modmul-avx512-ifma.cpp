// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2026 Yukimasa Sugizaki

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>

#include <benchmark/benchmark.h>

#include <immintrin.h>

#include <sventt/sventt.hpp>

#include "modmul-bench.hpp"

namespace {

enum class ifma_operation {
  precompute,
  multiply_precomputed,
  multiply_normalize_precomputed,
  butterfly_forward_twiddle,
  butterfly_forward_two_twiddles,
};

constexpr std::uint64_t lanes{8};

template <class modmul_type>
__m512i random_rep_vector(std::default_random_engine &rng) {
  using modulus_type = typename modmul_type::modulus_type;
  constexpr std::uint64_t N{modulus_type::get_modulus()};

  alignas(64) std::array<std::uint64_t, lanes> values;
  std::uniform_int_distribution<std::uint64_t> dist{UINT64_C(0), N - 1};
  std::ranges::generate(
      values, [&rng, &dist] { return modmul_type::to_montgomery(dist(rng)); });
  return sventt::avx512::load(values.data());
}

inline std::array<std::uint64_t, lanes> get_lanes(const __m512i x) {
  alignas(64) std::array<std::uint64_t, lanes> values;
  sventt::avx512::store(values.data(), x);
  return values;
}

template <class modmul_type> void verify_modmul(const std::string &label) {
  using modulus_type = typename modmul_type::modulus_type;
  constexpr std::uint64_t N{modulus_type::get_modulus()};

  std::default_random_engine rng{modmul_bench::seed};
  std::uniform_int_distribution<std::uint64_t> dist{UINT64_C(0), N - 1};
  for (std::uint64_t iteration{}; iteration < 16; ++iteration) {
    std::array<std::uint64_t, lanes> a, b, w0, w1, ar, br, w0r, w1r;
    std::ranges::generate(a, [&rng, &dist] { return dist(rng); });
    std::ranges::generate(b, [&rng, &dist] { return dist(rng); });
    std::ranges::generate(w0, [&rng, &dist] { return dist(rng); });
    std::ranges::generate(w1, [&rng, &dist] { return dist(rng); });
    for (std::uint64_t lane{}; lane < lanes; ++lane) {
      ar[lane] = modmul_type::to_montgomery(a[lane]);
      br[lane] = modmul_type::to_montgomery(b[lane]);
      w0r[lane] = modmul_type::to_montgomery(w0[lane]);
      w1r[lane] = modmul_type::to_montgomery(w1[lane]);
    }
    const __m512i va{sventt::avx512::load(ar.data())};
    const __m512i vb{sventt::avx512::load(br.data())};
    const __m512i vw0{sventt::avx512::load(w0r.data())};
    const __m512i vw1{sventt::avx512::load(w1r.data())};
    const __m512i vw0p{modmul_type::precompute(vw0)};
    const __m512i vw1p{modmul_type::precompute(vw1)};
    const __m512i vbp{modmul_type::precompute(vb)};

    const auto al{a};
    const auto bl{b};
    const auto w0l{w0};
    const auto w1l{w1};

    const auto product{get_lanes(modmul_type::multiply(va, vb, vbp))};
    const auto product_n{
        get_lanes(modmul_type::multiply_normalize(va, vb, vbp))};
    const auto pre{get_lanes(modmul_type::precompute(vb))};
    for (std::uint64_t lane{}; lane < lanes; ++lane) {
      const std::uint64_t expected{modmul_type::to_montgomery(
          modmul_bench::mul_mod(al[lane], bl[lane], N))};
      if (product[lane] % N != expected) {
        throw std::runtime_error{label + ": multiply mismatch"};
      }
      if (product_n[lane] != expected) {
        throw std::runtime_error{label + ": multiply_normalize mismatch"};
      }
      if (pre[lane] != modmul_type::precompute(br[lane])) {
        throw std::runtime_error{label + ": precompute mismatch"};
      }
    }

    {
      __m512i x0{va}, x1{vb};
      modmul_type::butterfly_forward(x0, x1, vw0, vw0p);
      const auto y0{get_lanes(x0)};
      const auto y1{get_lanes(x1)};
      for (std::uint64_t lane{}; lane < lanes; ++lane) {
        const std::uint64_t expected0{modmul_type::to_montgomery(
            modmul_bench::add_mod(al[lane], bl[lane], N))};
        const std::uint64_t expected1{
            modmul_type::to_montgomery(modmul_bench::mul_mod(
                modmul_bench::sub_mod(al[lane], bl[lane], N), w0l[lane], N))};
        if (y0[lane] % N != expected0 || y1[lane] % N != expected1) {
          throw std::runtime_error{label + ": butterfly mismatch"};
        }
      }
    }
    {
      __m512i x0{va}, x1{vb};
      modmul_type::butterfly_forward(x0, x1, vw0, vw0p, vw1, vw1p);
      const auto y0{get_lanes(x0)};
      const auto y1{get_lanes(x1)};
      for (std::uint64_t lane{}; lane < lanes; ++lane) {
        const std::uint64_t expected0{
            modmul_type::to_montgomery(modmul_bench::mul_mod(
                modmul_bench::add_mod(al[lane], bl[lane], N), w0l[lane], N))};
        const std::uint64_t expected1{
            modmul_type::to_montgomery(modmul_bench::mul_mod(
                modmul_bench::sub_mod(al[lane], bl[lane], N), w1l[lane], N))};
        if (y0[lane] % N != expected0 || y1[lane] % N != expected1) {
          throw std::runtime_error{label + ": two-twiddle butterfly mismatch"};
        }
      }
    }
  }
  std::cout << "Verified " << label << std::endl;
}

template <class modmul_type, ifma_operation operation>
void benchmark_operation(benchmark::State &state) {
  constexpr std::uint64_t repetitions{64};
  std::default_random_engine rng{modmul_bench::seed};

  if constexpr (operation == ifma_operation::precompute) {
    __m512i a{random_rep_vector<modmul_type>(rng)};
    for (auto _ : state) {
      for (std::uint64_t r{}; r < repetitions; ++r) {
        a = modmul_type::precompute(a);
      }
      benchmark::DoNotOptimize(a);
    }
  } else if constexpr (operation == ifma_operation::multiply_precomputed) {
    __m512i a{random_rep_vector<modmul_type>(rng)};
    const __m512i b{random_rep_vector<modmul_type>(rng)};
    const __m512i bp{modmul_type::precompute(b)};
    for (auto _ : state) {
      for (std::uint64_t r{}; r < repetitions; ++r) {
        a = modmul_type::multiply(a, b, bp);
      }
      benchmark::DoNotOptimize(a);
    }
  } else if constexpr (operation ==
                       ifma_operation::multiply_normalize_precomputed) {
    __m512i a{random_rep_vector<modmul_type>(rng)};
    const __m512i b{random_rep_vector<modmul_type>(rng)};
    const __m512i bp{modmul_type::precompute(b)};
    for (auto _ : state) {
      for (std::uint64_t r{}; r < repetitions; ++r) {
        a = modmul_type::multiply_normalize(a, b, bp);
      }
      benchmark::DoNotOptimize(a);
    }
  } else if constexpr (operation == ifma_operation::butterfly_forward_twiddle) {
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
  } else {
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
  }

  state.SetItemsProcessed(state.iterations() * repetitions);
  state.counters["lanes"] = lanes;
}

template <class modmul_type>
void register_modmul(const std::string &label, const std::string &prefix) {
  verify_modmul<modmul_type>(label);

  const std::string base{prefix + "/" + label + "/"};
  benchmark::RegisterBenchmark(
      base + "precompute",
      benchmark_operation<modmul_type, ifma_operation::precompute>);
  benchmark::RegisterBenchmark(
      base + "multiply_precomputed",
      benchmark_operation<modmul_type, ifma_operation::multiply_precomputed>);
  benchmark::RegisterBenchmark(
      base + "multiply_normalize_precomputed",
      benchmark_operation<modmul_type,
                          ifma_operation::multiply_normalize_precomputed>);
  benchmark::RegisterBenchmark(
      base + "butterfly_forward_twiddle",
      benchmark_operation<modmul_type,
                          ifma_operation::butterfly_forward_twiddle>);
  benchmark::RegisterBenchmark(
      base + "butterfly_forward_two_twiddles",
      benchmark_operation<modmul_type,
                          ifma_operation::butterfly_forward_two_twiddles>);
}

enum class extended_operation {
  precompute,
  multiply_precomputed,
  multiply_extended,
};

template <class modmul_type, extended_operation operation>
void benchmark_extended(benchmark::State &state) {
  using modulus_type = typename modmul_type::modulus_type;
  constexpr std::uint64_t N{modulus_type::get_modulus()};
  constexpr std::uint64_t repetitions{64};
  std::default_random_engine rng{modmul_bench::seed};
  std::uniform_int_distribution<std::uint64_t> dist_t{UINT64_C(0), 2 * N - 1};
  std::uniform_int_distribution<std::uint64_t> dist_w{UINT64_C(0), N - 1};

  const auto random_t = [&rng, &dist_t]() {
    alignas(64) std::array<std::uint64_t, lanes> values;
    std::ranges::generate(values, [&rng, &dist_t] { return dist_t(rng); });
    return sventt::avx512::load(values.data());
  };
  const auto random_w = [&rng, &dist_w]() {
    alignas(64) std::array<std::uint64_t, lanes> values;
    std::ranges::generate(values, [&rng, &dist_w] { return dist_w(rng); });
    return sventt::avx512::load(values.data());
  };

  if constexpr (operation == extended_operation::precompute) {
    __m512i a{random_w()};
    for (auto _ : state) {
      for (std::uint64_t r{}; r < repetitions; ++r) {
        a = modmul_type::precompute(a);
      }
      benchmark::DoNotOptimize(a);
    }
  } else if constexpr (operation == extended_operation::multiply_precomputed) {
    __m512i t{random_t()};
    const __m512i w{random_w()};
    const __m512i wp{modmul_type::precompute(w)};
    for (auto _ : state) {
      for (std::uint64_t r{}; r < repetitions; ++r) {
        t = modmul_type::multiply(t, w, wp);
      }
      benchmark::DoNotOptimize(t);
    }
  } else {
    __m512i t1{random_t()};
    const __m512i t2{random_t()};
    const __m512i w1{random_w()};
    const __m512i w2{random_w()};
    const __m512i wp1{modmul_type::precompute(w1)};
    const __m512i wp2{modmul_type::precompute(w2)};
    for (auto _ : state) {
      for (std::uint64_t r{}; r < repetitions; ++r) {
        t1 = modmul_type::multiply_extended(t1, t2, w1, wp1, w2, wp2);
      }
      benchmark::DoNotOptimize(t1);
    }
  }

  state.SetItemsProcessed(state.iterations() * repetitions);
  state.counters["lanes"] = lanes;
}

template <class modmul_type>
void register_extended(const std::string &label, const std::string &prefix) {
  const std::string base{prefix + "/" + label + "/"};
  benchmark::RegisterBenchmark(
      base + "precompute",
      benchmark_extended<modmul_type, extended_operation::precompute>);
  benchmark::RegisterBenchmark(
      base + "multiply_precomputed",
      benchmark_extended<modmul_type,
                         extended_operation::multiply_precomputed>);
  benchmark::RegisterBenchmark(
      base + "multiply_extended",
      benchmark_extended<modmul_type, extended_operation::multiply_extended>);
}

template <class modulus_type> void register_width(const std::string &width) {
  using fixed_base = sventt::FixedPoint64AVX512<modulus_type>;
  using fixed_ifma = sventt::FixedPoint64AVX512IFMA<modulus_type>;
  using padic_base = sventt::PAdic64AVX512<modulus_type>;
  using padic_ifma = sventt::PAdic64AVX512IFMA<modulus_type>;
  using lazy_fixed_base = sventt::LazyFixedPoint64AVX512::Layer<
      sventt::LazyFixedPoint64AVX512::ModulusType<modulus_type>>;
  using lazy_fixed_ifma = sventt::LazyFixedPoint64AVX512IFMA::Layer<
      sventt::LazyFixedPoint64AVX512IFMA::ModulusType<modulus_type>>;
  using lazy_padic_base = sventt::LazyPAdic64AVX512::Layer<
      sventt::LazyPAdic64AVX512::ModulusType<modulus_type>>;
  using lazy_padic_ifma = sventt::LazyPAdic64AVX512IFMA::Layer<
      sventt::LazyPAdic64AVX512IFMA::ModulusType<modulus_type>>;
  using extended_base = sventt::ExtendedHarvey64AVX512<modulus_type>;

  register_modmul<fixed_base>("FixedPoint/baseline", width);
  register_modmul<fixed_ifma>("FixedPoint/ifma", width);
  register_modmul<padic_base>("PAdic/baseline", width);
  register_modmul<padic_ifma>("PAdic/ifma", width);
  register_modmul<lazy_fixed_base>("LazyFixedPoint/baseline", width);
  register_modmul<lazy_fixed_ifma>("LazyFixedPoint/ifma", width);
  register_modmul<lazy_padic_base>("LazyPAdic/baseline", width);
  register_modmul<lazy_padic_ifma>("LazyPAdic/ifma", width);

  register_extended<extended_base>("ExtendedHarvey/baseline", width);
  if constexpr (std::bit_width(modulus_type::get_modulus()) <= 51) {
    using extended_ifma = sventt::ExtendedHarvey64AVX512IFMA<modulus_type>;
    register_extended<extended_ifma>("ExtendedHarvey/ifma", width);
  }
}

} // namespace

int main(int argc, char **argv) {
  benchmark::Initialize(&argc, argv);
  if (benchmark::ReportUnrecognizedArguments(argc, argv)) {
    return 1;
  }

  using namespace sventt;

  register_width<sventt::Modulus::Layer<
      sventt::Modulus::ModulusValue<UINT64_C(0x0000'ffff'ffff'c001)> +
      sventt::Modulus::Generator<UINT64_C(5)>>>("48-bit");
  register_width<sventt::Modulus::Layer<
      sventt::Modulus::ModulusValue<UINT64_C(0x0001'ffff'ffff'9001)> +
      sventt::Modulus::Generator<UINT64_C(3)>>>("49-bit");
  register_width<sventt::Modulus::Layer<
      sventt::Modulus::ModulusValue<UINT64_C(0x0003'ffff'ffff'c001)> +
      sventt::Modulus::Generator<UINT64_C(11)>>>("50-bit");
  register_width<sventt::Modulus::Layer<
      sventt::Modulus::ModulusValue<UINT64_C(0x0007'ffff'ffff'5001)> +
      sventt::Modulus::Generator<UINT64_C(5)>>>("51-bit");
  register_width<sventt::Modulus::Layer<
      sventt::Modulus::ModulusValue<UINT64_C(0x000f'ffff'ffff'f001)> +
      sventt::Modulus::Generator<UINT64_C(19)>>>("52-bit");

  benchmark::RunSpecifiedBenchmarks();
  benchmark::Shutdown();
}

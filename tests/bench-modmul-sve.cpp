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

enum class sve_operation {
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

constexpr std::uint64_t lanes{sventt::cntd};

template <class modmul_type>
svuint64_t random_rep_vector(std::mt19937_64 &rng) {
  using modulus_type = typename modmul_type::modulus_type;
  constexpr std::uint64_t N{modulus_type::get_modulus()};

  alignas(64) std::array<std::uint64_t, 8> values{};
  for (std::uint64_t lane{}; lane < lanes; ++lane) {
    values[lane] =
        modmul_type::to_montgomery(modmul_bench::random_residue(rng, N));
  }

  const svbool_t ptrue{svptrue_b8()};
  return svld1_u64(ptrue, values.data());
}

inline std::array<std::uint64_t, 8> get_lanes(const svuint64_t x) {
  alignas(64) std::array<std::uint64_t, 8> values{};
  const svbool_t ptrue{svptrue_b8()};
  svst1_u64(ptrue, values.data(), x);
  return values;
}

inline void keep_sve(const svuint64_t x) {
  alignas(64) std::array<std::uint64_t, 8> sink{};
  const svbool_t ptrue{svptrue_b8()};
  svst1_u64(ptrue, sink.data(), x);
  benchmark::DoNotOptimize(sink);
}

template <class modmul_type, bool has_full_interface>
void verify_sve_modmul(const std::string &label) {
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
    std::array<std::uint64_t, 8> a{}, b{}, w{}, w0{}, w1{};
    std::array<std::uint64_t, 8> ar{}, br{}, wr{}, w0r{}, w1r{};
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

    const svbool_t ptrue{svptrue_b8()};
    const svuint64_t va{svld1_u64(ptrue, ar.data())};
    const svuint64_t vb{svld1_u64(ptrue, br.data())};
    const svuint64_t vbp{modmul_type::precompute(vb)};

    {
      const svuint64_t vw{svld1_u64(ptrue, wr.data())};
      const auto actual{get_lanes(modmul_type::precompute(vw))};
      for (std::uint64_t lane{}; lane < lanes; ++lane) {
        if (actual[lane] != modmul_type::precompute(wr[lane])) {
          fail("precompute", lane);
        }
      }
    }

    {
      const auto actual{get_lanes(modmul_type::multiply(va, vb))};
      const auto actual_precomputed{
          get_lanes(modmul_type::multiply(va, vb, vbp))};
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
      }
    }

    if constexpr (has_full_interface) {
      const svuint64_t vw{svld1_u64(ptrue, wr.data())};
      const svuint64_t vw0{svld1_u64(ptrue, w0r.data())};
      const svuint64_t vw1{svld1_u64(ptrue, w1r.data())};
      const svuint64_t vwp{modmul_type::precompute(vw)};
      const svuint64_t vw0p{modmul_type::precompute(vw0)};
      const svuint64_t vw1p{modmul_type::precompute(vw1)};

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
        const auto actual_normalized{
            get_lanes(modmul_type::multiply_normalize(va, vb))};
        const auto actual_normalized_precomputed{
            get_lanes(modmul_type::multiply_normalize(va, vb, vbp))};
        for (std::uint64_t lane{}; lane < lanes; ++lane) {
          const std::uint64_t expected{modmul_type::to_montgomery(
              modmul_bench::mul_mod(a[lane], b[lane], N))};
          if (actual_normalized[lane] != expected) {
            fail("multiply_normalize", lane);
          }
          if (actual_normalized_precomputed[lane] != expected) {
            fail("multiply_normalize_precomputed", lane);
          }
        }
      }

      {
        svuint64_t x0{va}, x1{vb};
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
        svuint64_t x0{va}, x1{vb};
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
        svuint64_t x0{va}, x1{vb};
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
        svuint64_t x0{va}, x1{vb};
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
        svuint64_t x0{va}, x1{vb};
        modmul_type::butterfly_inverse(x0, x1, vw, vwp);
        const auto actual0{get_lanes(x0)};
        const auto actual1{get_lanes(x1)};
        for (std::uint64_t lane{}; lane < lanes; ++lane) {
          const std::uint64_t bw{modmul_bench::mul_mod(b[lane], w[lane], N)};
          const std::uint64_t expected0{modmul_type::to_montgomery(
              modmul_bench::add_mod(a[lane], bw, N))};
          const std::uint64_t expected1{modmul_type::to_montgomery(
              modmul_bench::sub_mod(a[lane], bw, N))};
          if (actual0[lane] != expected0 || actual1[lane] != expected1) {
            fail("butterfly_inverse_twiddle", lane);
          }
        }
      }
    }
  }

  std::cout << "Verified " << label << std::endl;
}

template <class modmul_type, bool has_full_interface, sve_operation operation>
void benchmark_sve_operation(benchmark::State &state) {
  constexpr std::uint64_t repetitions{64};

  std::mt19937_64 rng{modmul_bench::seed};

  if constexpr (operation == sve_operation::precompute) {
    svuint64_t a{random_rep_vector<modmul_type>(rng)};
    for (auto _ : state) {
      for (std::uint64_t r{}; r < repetitions; ++r) {
        a = modmul_type::precompute(a);
      }
      keep_sve(a);
    }
  } else if constexpr (operation == sve_operation::multiply) {
    svuint64_t a{random_rep_vector<modmul_type>(rng)};
    svuint64_t b{random_rep_vector<modmul_type>(rng)};
    for (auto _ : state) {
      for (std::uint64_t r{}; r < repetitions; ++r) {
        const svuint64_t c{modmul_type::multiply(a, b)};
        a = b;
        b = c;
      }
      keep_sve(b);
    }
  } else if constexpr (operation == sve_operation::multiply_precomputed) {
    svuint64_t a{random_rep_vector<modmul_type>(rng)};
    const svuint64_t b{random_rep_vector<modmul_type>(rng)};
    const svuint64_t bp{modmul_type::precompute(b)};
    for (auto _ : state) {
      for (std::uint64_t r{}; r < repetitions; ++r) {
        a = modmul_type::multiply(a, b, bp);
      }
      keep_sve(a);
    }
  } else if constexpr (has_full_interface) {
    if constexpr (operation == sve_operation::add) {
      svuint64_t a{random_rep_vector<modmul_type>(rng)};
      const svuint64_t b{random_rep_vector<modmul_type>(rng)};
      for (auto _ : state) {
        for (std::uint64_t r{}; r < repetitions; ++r) {
          a = modmul_type::add(a, b);
        }
        keep_sve(a);
      }
    } else if constexpr (operation == sve_operation::subtract) {
      svuint64_t a{random_rep_vector<modmul_type>(rng)};
      const svuint64_t b{random_rep_vector<modmul_type>(rng)};
      for (auto _ : state) {
        for (std::uint64_t r{}; r < repetitions; ++r) {
          a = modmul_type::subtract(a, b);
        }
        keep_sve(a);
      }
    } else if constexpr (operation == sve_operation::multiply_normalize) {
      svuint64_t a{random_rep_vector<modmul_type>(rng)};
      svuint64_t b{random_rep_vector<modmul_type>(rng)};
      for (auto _ : state) {
        for (std::uint64_t r{}; r < repetitions; ++r) {
          const svuint64_t c{modmul_type::multiply_normalize(a, b)};
          a = b;
          b = c;
        }
        keep_sve(b);
      }
    } else if constexpr (operation ==
                         sve_operation::multiply_normalize_precomputed) {
      svuint64_t a{random_rep_vector<modmul_type>(rng)};
      const svuint64_t b{random_rep_vector<modmul_type>(rng)};
      const svuint64_t bp{modmul_type::precompute(b)};
      for (auto _ : state) {
        for (std::uint64_t r{}; r < repetitions; ++r) {
          a = modmul_type::multiply_normalize(a, b, bp);
        }
        keep_sve(a);
      }
    } else if constexpr (operation == sve_operation::butterfly_forward) {
      svuint64_t x0{random_rep_vector<modmul_type>(rng)};
      svuint64_t x1{random_rep_vector<modmul_type>(rng)};
      for (auto _ : state) {
        for (std::uint64_t r{}; r < repetitions; ++r) {
          modmul_type::butterfly_forward(x0, x1);
        }
        keep_sve(x0);
        keep_sve(x1);
      }
    } else if constexpr (operation ==
                         sve_operation::butterfly_forward_twiddle) {
      svuint64_t x0{random_rep_vector<modmul_type>(rng)};
      svuint64_t x1{random_rep_vector<modmul_type>(rng)};
      const svuint64_t w{random_rep_vector<modmul_type>(rng)};
      const svuint64_t wp{modmul_type::precompute(w)};
      for (auto _ : state) {
        for (std::uint64_t r{}; r < repetitions; ++r) {
          modmul_type::butterfly_forward(x0, x1, w, wp);
        }
        keep_sve(x0);
        keep_sve(x1);
      }
    } else if constexpr (operation ==
                         sve_operation::butterfly_forward_two_twiddles) {
      svuint64_t x0{random_rep_vector<modmul_type>(rng)};
      svuint64_t x1{random_rep_vector<modmul_type>(rng)};
      const svuint64_t w0{random_rep_vector<modmul_type>(rng)};
      const svuint64_t w1{random_rep_vector<modmul_type>(rng)};
      const svuint64_t w0p{modmul_type::precompute(w0)};
      const svuint64_t w1p{modmul_type::precompute(w1)};
      for (auto _ : state) {
        for (std::uint64_t r{}; r < repetitions; ++r) {
          modmul_type::butterfly_forward(x0, x1, w0, w0p, w1, w1p);
        }
        keep_sve(x0);
        keep_sve(x1);
      }
    } else if constexpr (operation == sve_operation::butterfly_inverse) {
      svuint64_t x0{random_rep_vector<modmul_type>(rng)};
      svuint64_t x1{random_rep_vector<modmul_type>(rng)};
      for (auto _ : state) {
        for (std::uint64_t r{}; r < repetitions; ++r) {
          modmul_type::butterfly_inverse(x0, x1);
        }
        keep_sve(x0);
        keep_sve(x1);
      }
    } else {
      svuint64_t x0{random_rep_vector<modmul_type>(rng)};
      svuint64_t x1{random_rep_vector<modmul_type>(rng)};
      const svuint64_t w{random_rep_vector<modmul_type>(rng)};
      const svuint64_t wp{modmul_type::precompute(w)};
      for (auto _ : state) {
        for (std::uint64_t r{}; r < repetitions; ++r) {
          modmul_type::butterfly_inverse(x0, x1, w, wp);
        }
        keep_sve(x0);
        keep_sve(x1);
      }
    }
  }

  state.SetItemsProcessed(state.iterations() * repetitions);
  state.counters["lanes"] = lanes;
}

template <class modmul_type, bool has_full_interface = true>
void register_sve_modmul(const std::string &label) {
  verify_sve_modmul<modmul_type, has_full_interface>(label);

  const std::string prefix{"SVE-" + std::to_string(lanes * 64) + "/" + label +
                           "/"};
  benchmark::RegisterBenchmark(
      prefix + "precompute",
      benchmark_sve_operation<modmul_type, has_full_interface,
                              sve_operation::precompute>);
  benchmark::RegisterBenchmark(
      prefix + "multiply",
      benchmark_sve_operation<modmul_type, has_full_interface,
                              sve_operation::multiply>);
  benchmark::RegisterBenchmark(
      prefix + "multiply_precomputed",
      benchmark_sve_operation<modmul_type, has_full_interface,
                              sve_operation::multiply_precomputed>);

  if constexpr (has_full_interface) {
    benchmark::RegisterBenchmark(
        prefix + "add", benchmark_sve_operation<modmul_type, has_full_interface,
                                                sve_operation::add>);
    benchmark::RegisterBenchmark(
        prefix + "subtract",
        benchmark_sve_operation<modmul_type, has_full_interface,
                                sve_operation::subtract>);
    benchmark::RegisterBenchmark(
        prefix + "multiply_normalize",
        benchmark_sve_operation<modmul_type, has_full_interface,
                                sve_operation::multiply_normalize>);
    benchmark::RegisterBenchmark(
        prefix + "multiply_normalize_precomputed",
        benchmark_sve_operation<modmul_type, has_full_interface,
                                sve_operation::multiply_normalize_precomputed>);
    benchmark::RegisterBenchmark(
        prefix + "butterfly_forward",
        benchmark_sve_operation<modmul_type, has_full_interface,
                                sve_operation::butterfly_forward>);
    benchmark::RegisterBenchmark(
        prefix + "butterfly_forward_twiddle",
        benchmark_sve_operation<modmul_type, has_full_interface,
                                sve_operation::butterfly_forward_twiddle>);
    benchmark::RegisterBenchmark(
        prefix + "butterfly_forward_two_twiddles",
        benchmark_sve_operation<modmul_type, has_full_interface,
                                sve_operation::butterfly_forward_two_twiddles>);
    benchmark::RegisterBenchmark(
        prefix + "butterfly_inverse",
        benchmark_sve_operation<modmul_type, has_full_interface,
                                sve_operation::butterfly_inverse>);
    benchmark::RegisterBenchmark(
        prefix + "butterfly_inverse_twiddle",
        benchmark_sve_operation<modmul_type, has_full_interface,
                                sve_operation::butterfly_inverse_twiddle>);
  }
}

} // namespace

int main(int argc, char **argv) {
  std::fesetround(FE_TOWARDZERO);
  benchmark::Initialize(&argc, argv);
  if (benchmark::ReportUnrecognizedArguments(argc, argv)) {
    return 1;
  }

  using namespace modmul_bench;

  register_sve_modmul<sventt::FixedPoint64SVE<modulus_p52_type>, false>(
      "FixedPoint64SVE/52-bit");
  register_sve_modmul<sventt::PAdic64SVE<modulus_p52_type>>(
      "PAdic64SVE/52-bit");
  register_sve_modmul<sventt::UnsignedBinary64ShoupSVE<modulus_p52_type>>(
      "UnsignedBinary64ShoupSVE/52-bit");
  register_sve_modmul<sventt::UnsignedBinary64MontgomerySVE<modulus_p52_type>>(
      "UnsignedBinary64MontgomerySVE/52-bit");

  register_sve_modmul<sventt::PAdic64SVE<modulus_62_type>>("PAdic64SVE/62-bit");
  register_sve_modmul<sventt::FixedPoint64SVE<modulus_62_type>, false>(
      "FixedPoint64SVE/62-bit");

  register_sve_modmul<sventt::PAdic64SVE<modulus_63_type>>("PAdic64SVE/63-bit");
  register_sve_modmul<sventt::FixedPoint64SVE<modulus_63_type>, false>(
      "FixedPoint64SVE/63-bit");

  register_sve_modmul<sventt::PAdic64SVE<modulus_64_type>>("PAdic64SVE/64-bit");

  register_sve_modmul<sventt::PAdic64SVE<modulus_low32_one_type>>(
      "PAdic64SVE/low32-one");
  register_sve_modmul<sventt::FixedPoint64SVE<modulus_low32_one_type>, false>(
      "FixedPoint64SVE/low32-one");

  register_sve_modmul<sventt::PAdic64SVE<modulus_goldilocks_type>>(
      "PAdic64SVE/Goldilocks-like");

  benchmark::RunSpecifiedBenchmarks();
  benchmark::Shutdown();
}

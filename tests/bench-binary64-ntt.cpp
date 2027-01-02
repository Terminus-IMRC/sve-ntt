// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2026 Yukimasa Sugizaki

#include <algorithm>
#include <cfenv>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include <benchmark/benchmark.h>

#include <sventt/sventt.hpp>

#include "ntt-reference.hpp"

#include BINARY64_NTT_TEST_CASE_FILE

namespace {

using ntt_type = sventt::NTT<kernel_type>;

constexpr std::uint64_t N{modulus_type::get_modulus()};

std::vector<std::uint64_t> make_input(void) {
  std::mt19937_64 rng{UINT64_C(0x243f'6a88'85a3'08d3)};
  std::uniform_int_distribution<std::uint64_t> distribution{0, N - 1};

  std::vector<std::uint64_t> canonical(m);
  for (std::uint64_t &x : canonical) {
    x = distribution(rng);
  }
  return canonical;
}

std::vector<std::uint64_t> encode(const std::vector<std::uint64_t> &canonical) {
  std::vector<std::uint64_t> encoded(canonical.size());
  for (std::size_t i{}; i < canonical.size(); ++i) {
    encoded[i] = modmul_type::to_operand(canonical[i]);
  }
  return encoded;
}

void verify_output(const std::vector<std::uint64_t> &actual,
                   const std::vector<std::uint64_t> &expected,
                   const char *const label) {
  for (std::size_t i{}; i < expected.size(); ++i) {
    const std::uint64_t value{modmul_type::from_operand(actual[i])};
    if (value != expected[i]) {
      throw std::runtime_error{
          std::string{label} + " mismatch at index " + std::to_string(i) +
          ": " + std::to_string(value) + " != " + std::to_string(expected[i])};
    }
  }
}

void verify_all(void) {
  const std::vector<std::uint64_t> canonical{make_input()};
  const std::vector<std::uint64_t> encoded{encode(canonical)};

  const NTTReference reference{m, N, modulus_type::get_generator()};
  std::vector<std::uint64_t> expected_forward(m), expected_inverse(m);
  reference.compute_forward(expected_forward.data(), canonical.data());
  reference.compute_inverse(expected_inverse.data(), canonical.data());

  const ntt_type ntt{true, true, false};
  std::vector<std::uint64_t> output(m);

  ntt.compute_forward(output.data(), encoded.data());
  verify_output(output, expected_forward, "forward out-of-place");

  ntt.compute_inverse(output.data(), encoded.data());
  verify_output(output, expected_inverse, "inverse out-of-place");

  std::vector<std::uint64_t> work{encoded};
  ntt.compute_forward(work.data());
  verify_output(work, expected_forward, "forward in-place");
  ntt.compute_inverse(work.data());
  verify_output(work, canonical, "forward-inverse round trip");

  work = encoded;
  ntt.compute_inverse(work.data());
  verify_output(work, expected_inverse, "inverse in-place");
  ntt.compute_forward(work.data());
  verify_output(work, canonical, "inverse-forward round trip");
}

void benchmark_forward_out_of_place(benchmark::State &state) {
  const std::vector<std::uint64_t> canonical{make_input()};
  const std::vector<std::uint64_t> encoded{encode(canonical)};
  std::vector<std::uint64_t> output(m);
  const ntt_type ntt{true, false, false};

  for (auto _ : state) {
    ntt.compute_forward(output.data(), encoded.data());
    benchmark::ClobberMemory();
  }
  state.SetItemsProcessed(state.iterations());
  state.counters["m"] = static_cast<double>(m);

  const NTTReference reference{m, N, modulus_type::get_generator()};
  std::vector<std::uint64_t> expected(m);
  reference.compute_forward(expected.data(), canonical.data());
  verify_output(output, expected, "benchmark forward");
}

void benchmark_inverse_out_of_place(benchmark::State &state) {
  const std::vector<std::uint64_t> canonical{make_input()};
  const std::vector<std::uint64_t> encoded{encode(canonical)};
  std::vector<std::uint64_t> output(m);
  const ntt_type ntt{false, true, false};

  for (auto _ : state) {
    ntt.compute_inverse(output.data(), encoded.data());
    benchmark::ClobberMemory();
  }
  state.SetItemsProcessed(state.iterations());
  state.counters["m"] = static_cast<double>(m);

  const NTTReference reference{m, N, modulus_type::get_generator()};
  std::vector<std::uint64_t> expected(m);
  reference.compute_inverse(expected.data(), canonical.data());
  verify_output(output, expected, "benchmark inverse");
}

void benchmark_forward_in_place(benchmark::State &state) {
  const std::vector<std::uint64_t> canonical{make_input()};
  std::vector<std::uint64_t> work{encode(canonical)};
  const ntt_type ntt{true, false, false};

  for (auto _ : state) {
    ntt.compute_forward(work.data());
    benchmark::ClobberMemory();
  }
  state.SetItemsProcessed(state.iterations());
  state.counters["m"] = static_cast<double>(m);

  std::vector<std::uint64_t> check{encode(canonical)};
  ntt.compute_forward(check.data());
  const NTTReference reference{m, N, modulus_type::get_generator()};
  std::vector<std::uint64_t> expected(m);
  reference.compute_forward(expected.data(), canonical.data());
  verify_output(check, expected, "benchmark forward in-place");
}

void benchmark_inverse_in_place(benchmark::State &state) {
  const std::vector<std::uint64_t> canonical{make_input()};
  std::vector<std::uint64_t> work{encode(canonical)};
  const ntt_type ntt{false, true, false};

  for (auto _ : state) {
    ntt.compute_inverse(work.data());
    benchmark::ClobberMemory();
  }
  state.SetItemsProcessed(state.iterations());
  state.counters["m"] = static_cast<double>(m);

  std::vector<std::uint64_t> check{encode(canonical)};
  ntt.compute_inverse(check.data());
  const NTTReference reference{m, N, modulus_type::get_generator()};
  std::vector<std::uint64_t> expected(m);
  reference.compute_inverse(expected.data(), canonical.data());
  verify_output(check, expected, "benchmark inverse in-place");
}

} // namespace

int main(int argc, char **argv) {
  const sventt::RoundingModeGuard rounding_guard{FE_TOWARDZERO};

  if (argc <= 1) {
    verify_all();
    std::cout << name << ": OK" << std::endl;
    return 0;
  }

  benchmark::Initialize(&argc, argv);
  if (benchmark::ReportUnrecognizedArguments(argc, argv)) {
    return 1;
  }

  benchmark::RegisterBenchmark("Forward, out-of-place, " + name,
                               benchmark_forward_out_of_place);
  benchmark::RegisterBenchmark("Inverse, out-of-place, " + name,
                               benchmark_inverse_out_of_place);
  benchmark::RegisterBenchmark("Forward, in-place, " + name,
                               benchmark_forward_in_place);
  benchmark::RegisterBenchmark("Inverse, in-place, " + name,
                               benchmark_inverse_in_place);

  benchmark::RunSpecifiedBenchmarks();
  benchmark::Shutdown();
}

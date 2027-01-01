// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2025 Yukimasa Sugizaki

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <omp.h>

#include <benchmark/benchmark.h>

#include <sventt/sventt.hpp>

#include "ntt-reference.hpp"
#include "utility.hpp"

static sventt::PageMemory<std::uint64_t>
allocate_buffer(const std::uint64_t m, const std::uint64_t num_buffers) {
  constexpr bool allocate_huge_pages{false};
  const std::uint64_t page_size =
      allocate_huge_pages ? (std::uint64_t{1} << 21) : (std::uint64_t{1} << 16);
  sventt::PageMemory<std::uint64_t> buffer{
      m * num_buffers, allocate_huge_pages ? sventt::MemoryOption::huge_pages
                                           : sventt::MemoryOption::normal};
/* TODO: Take the number of NUMA domains as an argument. */
#pragma omp parallel
  {
    sventt::touch_pages_cyclically(
        buffer.data(), sizeof(std::uint64_t) * buffer.size(), page_size, 4, 12,
        omp_get_thread_num() / 12, omp_get_thread_num() % 12);
  }
  return buffer;
}

template <class modulus_type>
static std::uint64_t initialize_input(std::uint64_t *const src,
                                      const std::uint64_t m,
                                      std::default_random_engine &gen) {
  const std::uint64_t start{std::uniform_int_distribution<std::uint64_t>{
      std::uint64_t{}, modulus_type::get_modulus() - m - 1}(gen)};
  iota_parallel(&src[0], &src[m], start);
  return start;
}

template <class kernel_type, bool is_inverse, bool do_verify>
static void benchmark_ntt(benchmark::State &state) {
  using ntt_type = sventt::NTT<kernel_type>;
  using modulus_type = ntt_type::modulus_type;
  const std::uint64_t m{ntt_type::get_m()};

  std::default_random_engine gen;

  constexpr std::uint64_t num_buffers{do_verify ? 3 : 2};
  sventt::PageMemory<std::uint64_t> buffer{allocate_buffer(m, num_buffers)};
  std::uint64_t *src{&buffer[m * 0]}, *dst{&buffer[m * 1]};
  initialize_input<modulus_type>(src, m, gen);
  memset_parallel(dst, 0x55, sizeof(std::uint64_t) * m);

  [[maybe_unused]] std::uint64_t *reference{};
  if constexpr (do_verify) {
    reference = &buffer[m * 2];
    memset_parallel(reference, 0xaa, sizeof(std::uint64_t) * m);

    const NTTReference ntt_ref{m, modulus_type::get_modulus(),
                               modulus_type::get_generator()};
    if constexpr (is_inverse) {
      ntt_ref.compute_inverse(reference, src);
    } else {
      ntt_ref.compute_forward(reference, src);
    }
  }

  const ntt_type ntt{sventt::MemoryOption::normal};

  for (auto _ : state) {
    benchmark::DoNotOptimize(src);
    benchmark::DoNotOptimize(dst);
    if constexpr (is_inverse) {
      ntt.compute_inverse(dst, src);
    } else {
      ntt.compute_forward(dst, src);
    }
    benchmark::ClobberMemory();
  }
  state.SetItemsProcessed(state.iterations());
  state.counters["m"] = m;

  if constexpr (do_verify) {
    for (std::uint64_t i{}; i < m; ++i) {
      if (dst[i] % modulus_type::get_modulus() != reference[i]) {
        throw std::runtime_error{"Mismatch at index " + std::to_string(i)};
      }
    }
  }
}

template <class kernel_type, bool is_inverse, bool do_verify>
static void benchmark_ntt_in_place(benchmark::State &state) {
  using ntt_type = sventt::NTT<kernel_type>;
  using modulus_type = ntt_type::modulus_type;
  const std::uint64_t m{ntt_type::get_m()};

  std::default_random_engine gen;

  constexpr std::uint64_t num_buffers{do_verify ? 2 : 1};
  sventt::PageMemory<std::uint64_t> buffer{allocate_buffer(m, num_buffers)};
  std::uint64_t *src{&buffer[m * 0]};
  const std::uint64_t start{initialize_input<modulus_type>(src, m, gen)};

  [[maybe_unused]] std::uint64_t *reference{};
  if constexpr (do_verify) {
    reference = &buffer[m * 1];
    memset_parallel(reference, 0xaa, sizeof(std::uint64_t) * m);

    const NTTReference ntt_ref{m, modulus_type::get_modulus(),
                               modulus_type::get_generator()};
    if constexpr (is_inverse) {
      ntt_ref.compute_inverse(reference, src);
    } else {
      ntt_ref.compute_forward(reference, src);
    }
  }

  const ntt_type ntt{sventt::MemoryOption::normal};

  for (auto _ : state) {
    benchmark::DoNotOptimize(src);
    if constexpr (is_inverse) {
      ntt.compute_inverse(src);
    } else {
      ntt.compute_forward(src);
    }
    benchmark::ClobberMemory();
  }
  state.SetItemsProcessed(state.iterations());
  state.counters["m"] = m;

  if constexpr (do_verify) {
    iota_parallel(&src[0], &src[m], start);
    if constexpr (is_inverse) {
      ntt.compute_inverse(src);
    } else {
      ntt.compute_forward(src);
    }
    for (std::uint64_t i{}; i < m; ++i) {
      if (src[i] % modulus_type::get_modulus() != reference[i]) {
        throw std::runtime_error{"Mismatch at index " + std::to_string(i)};
      }
    }
  }
}

#include NTT_TEST_CASE_FILE

int main(int argc, char *argv[]) {
  std::cout << "Built on " << __DATE__ << ' ' << __TIME__ << std::endl;

  {
    constexpr bool do_verify{m <= (std::uint64_t{1} << 16)};

    benchmark::RegisterBenchmark("Forward, out-of-place, " + name,
                                 benchmark_ntt<kernel_type, false, do_verify>);
    benchmark::RegisterBenchmark("Inverse, out-of-place, " + name,
                                 benchmark_ntt<kernel_type, true, do_verify>);

    benchmark::RegisterBenchmark(
        "Forward, in-place, " + name,
        benchmark_ntt_in_place<kernel_type, false, do_verify>);
    benchmark::RegisterBenchmark(
        "Inverse, in-place, " + name,
        benchmark_ntt_in_place<kernel_type, true, do_verify>);
  }

  benchmark::Initialize(&argc, argv);
  if (benchmark::ReportUnrecognizedArguments(argc, argv)) {
    throw std::invalid_argument{"Unrecognized arguments found"};
  }
  benchmark::RunSpecifiedBenchmarks();
  benchmark::Shutdown();
  return 0;
}

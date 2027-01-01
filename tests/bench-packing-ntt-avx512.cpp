// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2026 Yukimasa Sugizaki

#include <algorithm>
#include <bit>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include <sventt/sventt.hpp>

namespace {

constexpr std::uint64_t modulus_48{UINT64_C(0x0000'ffff'bc50'0001)};
constexpr std::uint64_t modulus_52{UINT64_C(0x000f'ffff'f790'0001)};
using modulus_48_type =
    sventt::Modulus::Layer<sventt::Modulus::ModulusValue<modulus_48> +
                           sventt::Modulus::Generator<3>>;
using modulus_52_type =
    sventt::Modulus::Layer<sventt::Modulus::ModulusValue<modulus_52> +
                           sventt::Modulus::Generator<3>>;

template <std::uint64_t m>
inline constexpr std::size_t log4m{std::countr_zero(m) / 2};

template <class modulus_type, class modmul_type, std::uint64_t m,
          std::size_t layer_index>
using iterative_radix4_layer = sventt::RadixFourAVX512::Layer<
    sventt::RadixFourAVX512::ModularMultiplier<modmul_type> +
    sventt::RadixFourAVX512::TransformLength<m> +
    sventt::RadixFourAVX512::StageLength<(m >> (2 * layer_index))> +
    sventt::RadixFourAVX512::InverseFactor<(
        layer_index + 1 == log4m<m>
            ? modulus_type::multiply(m,
                                     modmul_type::from_montgomery(UINT64_C(1)))
            : UINT64_C(1))> +
    sventt::RadixFourAVX512::TwiddleMode<(
        layer_index + 2 >= log4m<m>
            ? sventt::TwiddleTableMode::full
            : sventt::TwiddleTableMode::multiplier_only)>>;

template <class modulus_type, class modmul_type, std::uint64_t m,
          class sequence>
struct iterative_kernel_impl;

template <class modulus_type, class modmul_type, std::uint64_t m,
          std::size_t... indices>
struct iterative_kernel_impl<modulus_type, modmul_type, m,
                             std::index_sequence<indices...>> {
  using type = sventt::IterativeNTT::Layer<
      sventt::IterativeNTT::ModulusType<modulus_type> +
      sventt::IterativeNTT::TransformLength<m> +
      sventt::IterativeNTT::Layers<
          iterative_radix4_layer<modulus_type, modmul_type, m, indices>...>>;
};

template <class modulus_type, class modmul_type, std::uint64_t m>
using iterative_kernel =
    typename iterative_kernel_impl<modulus_type, modmul_type, m,
                                   std::make_index_sequence<log4m<m>>>::type;

struct measurement {
  double median_ns;
  double cv_percent;
};

template <class pass_type>
measurement measure(const pass_type &pass, const std::uint64_t target_ns,
                    const std::uint64_t repetitions) {
  pass();
  const auto estimate_start{std::chrono::steady_clock::now()};
  pass();
  const auto estimate_stop{std::chrono::steady_clock::now()};
  const double estimate_ns{std::max(
      1.0,
      std::chrono::duration<double, std::nano>(estimate_stop - estimate_start)
          .count())};
  const std::uint64_t inner{std::max<std::uint64_t>(
      1, static_cast<std::uint64_t>(std::ceil(target_ns / estimate_ns)))};

  std::vector<double> samples(repetitions);
  for (std::uint64_t repetition{}; repetition < repetitions; ++repetition) {
    const auto start{std::chrono::steady_clock::now()};
    for (std::uint64_t pass_index{}; pass_index < inner; ++pass_index) {
      pass();
    }
    const auto stop{std::chrono::steady_clock::now()};
    samples[repetition] =
        std::chrono::duration<double, std::nano>(stop - start).count() / inner;
  }

  double sum{};
  for (const double sample : samples) {
    sum += sample;
  }
  const double mean{sum / repetitions};
  double variance{};
  for (const double sample : samples) {
    variance += (sample - mean) * (sample - mean);
  }
  variance /= repetitions;

  std::sort(samples.begin(), samples.end());
  const double median{
      repetitions % 2 != 0
          ? samples[repetitions / 2]
          : (samples[repetitions / 2 - 1] + samples[repetitions / 2]) / 2};
  return {median, mean == 0 ? 0 : 100 * std::sqrt(variance) / mean};
}

void report(const char *const label, const char *const variant,
            const std::uint64_t m, const measurement &result) {
  std::printf("%-4s %-15s m=%7" PRIu64
              " median=%12.2f ns %9.3f us %8.3f Gval/s cv=%6.2f%%\n",
              label, variant, m, result.median_ns, result.median_ns / 1000,
              static_cast<double>(m) / result.median_ns, result.cv_percent);
}

template <class packing_type, class modulus_type, class modmul_type,
          std::uint64_t m>
void run_size(const char *const label, const std::uint64_t repetitions) {
  using kernel_type = iterative_kernel<modulus_type, modmul_type, m>;
  using modmul = modmul_type;
  constexpr std::uint64_t N{modulus_type::get_modulus()};

  const sventt::NTT<kernel_type> ntt{sventt::MemoryOption::normal};

  std::default_random_engine rng{m};
  std::uniform_int_distribution<std::uint64_t> dist{UINT64_C(0), N - 1};
  std::vector<std::uint64_t> a(m), b(m), out_normal(m), fa(m), fb(m);
  std::ranges::generate(a, [&rng, &dist] { return dist(rng); });
  std::ranges::generate(b, [&rng, &dist] { return dist(rng); });

  const std::uint64_t packed_bytes{packing_type::packed_bytes(m)};
  std::vector<std::byte> packed_a(packed_bytes), packed_b(packed_bytes),
      packed_out(packed_bytes);
  packing_type::pack(packed_a.data(), a.data(), m);
  packing_type::pack(packed_b.data(), b.data(), m);

  const auto pointwise_multiply = [&] {
    for (std::uint64_t i{}; i < m; i += sventt::avx512::cntd) {
      sventt::avx512::store(
          &fa[i], modmul::multiply_normalize(sventt::avx512::load(&fa[i]),
                                             sventt::avx512::load(&fb[i])));
    }
  };

  const auto normal_compute_pass = [&] {
    ntt.compute_forward(fa.data());
    ntt.compute_forward(fb.data());
    pointwise_multiply();
    ntt.compute_inverse(fa.data());
    asm volatile("" ::: "memory");
  };

  const auto normal_io_pass = [&] {
    std::memcpy(fa.data(), a.data(), m * sizeof(std::uint64_t));
    std::memcpy(fb.data(), b.data(), m * sizeof(std::uint64_t));
    std::memcpy(out_normal.data(), fa.data(), m * sizeof(std::uint64_t));
    asm volatile("" ::: "memory");
  };

  const auto normal_conv_pass = [&] {
    std::memcpy(fa.data(), a.data(), m * sizeof(std::uint64_t));
    std::memcpy(fb.data(), b.data(), m * sizeof(std::uint64_t));
    ntt.compute_forward(fa.data());
    ntt.compute_forward(fb.data());
    pointwise_multiply();
    ntt.compute_inverse(fa.data());
    std::memcpy(out_normal.data(), fa.data(), m * sizeof(std::uint64_t));
    asm volatile("" ::: "memory");
  };

  const auto packed_io_pass = [&] {
    packing_type::unpack(fa.data(), packed_a.data(), m);
    packing_type::unpack(fb.data(), packed_b.data(), m);
    packing_type::pack(packed_out.data(), fa.data(), m);
    asm volatile("" ::: "memory");
  };

  const auto packed_conv_pass = [&] {
    sventt::packing::convolution_packed<packing_type, modmul>(
        ntt, packed_out.data(), packed_a.data(), packed_b.data(), fa.data(),
        fb.data());
    asm volatile("" ::: "memory");
  };

  normal_conv_pass();
  packed_conv_pass();
  std::vector<std::uint64_t> packed_result(m);
  packing_type::unpack(packed_result.data(), packed_out.data(), m);
  for (std::uint64_t i{}; i < m; ++i) {
    if (out_normal[i] % N != packed_result[i] % N) {
      std::fprintf(stderr, "Mismatch at m=%" PRIu64 " index=%" PRIu64 "\n", m,
                   i);
      std::exit(1);
    }
  }

  constexpr std::uint64_t target_ns{5'000'000};
  const auto measure_variant = [&](const char *const variant,
                                   const auto &pass) {
    report(label, variant, m, measure(pass, target_ns, repetitions));
  };
  measure_variant("normal_compute", normal_compute_pass);
  measure_variant("normal_io", normal_io_pass);
  measure_variant("normal_conv", normal_conv_pass);
  measure_variant("packed_io", packed_io_pass);
  measure_variant("packed_conv", packed_conv_pass);
}

template <class packing_type, class modulus_type, class modmul_type>
void run_config(const char *const label, const std::uint64_t repetitions,
                const std::uint64_t max_log2) {
  if (max_log2 >= 12) {
    run_size<packing_type, modulus_type, modmul_type, std::uint64_t{1} << 12>(
        label, repetitions);
  }
  if (max_log2 >= 16) {
    run_size<packing_type, modulus_type, modmul_type, std::uint64_t{1} << 16>(
        label, repetitions);
  }
  if (max_log2 >= 20) {
    run_size<packing_type, modulus_type, modmul_type, std::uint64_t{1} << 20>(
        label, repetitions);
  }
}

} // namespace

int main(int argc, char *argv[]) {
  std::uint64_t repetitions{5};
  std::uint64_t max_log2{20};
  for (int i{1}; i < argc; ++i) {
    const std::string argument{argv[i]};
    if (argument == "--repetitions" && i + 1 < argc) {
      repetitions = std::stoull(argv[++i]);
    } else if (argument == "--max-log2" && i + 1 < argc) {
      max_log2 = std::stoull(argv[++i]);
    } else {
      std::fprintf(stderr, "Unknown or incomplete argument: %s\n", argv[i]);
      return 1;
    }
  }
  if (repetitions == 0 || max_log2 < 12 || max_log2 > 20) {
    return 1;
  }

  std::printf("Packing NTT/convolution I/O benchmark (medians over %" PRIu64
              " repetitions)\n",
              repetitions);
  run_config<sventt::Packing56AVX512, modulus_52_type,
             sventt::PAdic64AVX512IFMA<modulus_52_type>>("P52", repetitions,
                                                         max_log2);
  run_config<sventt::Packing48AVX512, modulus_48_type,
             sventt::PAdic64AVX512IFMA<modulus_48_type>>("P48", repetitions,
                                                         max_log2);
  return 0;
}

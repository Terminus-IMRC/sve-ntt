// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2026 Yukimasa Sugizaki

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include <sventt/sventt.hpp>

namespace {

using modulus_type = sventt::Modulus::Layer<
    sventt::Modulus::ModulusValue<UINT64_C(0x3a00'0000'0000'0001)> +
    sventt::Modulus::Generator<UINT64_C(3)>>;
constexpr std::uint64_t modulus_value{modulus_type::get_modulus()};

volatile std::uint64_t sink;

std::vector<std::uint64_t> random_vector(const std::uint64_t size,
                                         const std::uint64_t seed) {
  std::default_random_engine rng{seed};
  std::uniform_int_distribution<std::uint64_t> dist{UINT64_C(0),
                                                    modulus_value - 1};
  std::vector<std::uint64_t> values(size);
  std::ranges::generate(values, [&rng, &dist] { return dist(rng); });
  return values;
}

void expect_mod_equal(const std::string &label,
                      const std::vector<std::uint64_t> &actual,
                      const std::vector<std::uint64_t> &expected) {
  if (actual.size() != expected.size()) {
    throw std::runtime_error{label + ": size mismatch"};
  }
  for (std::size_t i{}; i < actual.size(); ++i) {
    if (actual[i] % modulus_value != expected[i] % modulus_value) {
      throw std::runtime_error{label + ": mismatch at index " +
                               std::to_string(i)};
    }
  }
}

template <class function_type>
double measure_calls_us(function_type &&function, const std::uint64_t calls) {
  const auto start{std::chrono::steady_clock::now()};
  for (std::uint64_t i{}; i < calls; ++i) {
    function();
  }
  const auto stop{std::chrono::steady_clock::now()};
  return std::chrono::duration<double, std::micro>(stop - start).count() /
         calls;
}

template <class old_function_type, class new_function_type>
void benchmark_pair(const std::string &label, old_function_type &&old_function,
                    new_function_type &&new_function,
                    const std::uint64_t iterations) {
  for (std::uint64_t i{}; i < 3; ++i) {
    old_function();
    new_function();
  }

  constexpr std::uint64_t rounds{5};
  std::vector<double> old_times, new_times;
  old_times.reserve(rounds);
  new_times.reserve(rounds);
  for (std::uint64_t round{}; round < rounds; ++round) {
    if (round % 2 == 0) {
      old_times.push_back(measure_calls_us(old_function, iterations));
      new_times.push_back(measure_calls_us(new_function, iterations));
    } else {
      new_times.push_back(measure_calls_us(new_function, iterations));
      old_times.push_back(measure_calls_us(old_function, iterations));
    }
  }
  std::sort(old_times.begin(), old_times.end());
  std::sort(new_times.begin(), new_times.end());
  const double old_median{old_times[rounds / 2]};
  const double new_median{new_times[rounds / 2]};
  std::printf("%-48s old=%9.2f us  new=%9.2f us  speedup=%6.3fx\n",
              label.c_str(), old_median, new_median, old_median / new_median);
}

template <class old_kernel_type, class new_kernel_type>
void benchmark_inverse_pair(const std::string &label,
                            const std::uint64_t iterations) {
  static_assert(old_kernel_type::get_m() == new_kernel_type::get_m());
  constexpr std::uint64_t m{old_kernel_type::get_m()};
  const sventt::NTT<old_kernel_type> old_ntt{sventt::MemoryOption::normal};
  const sventt::NTT<new_kernel_type> new_ntt{sventt::MemoryOption::normal};
  const std::vector<std::uint64_t> input{random_vector(m, 1234)};
  std::vector<std::uint64_t> old_output(m), new_output(m);

  old_ntt.compute_inverse(old_output.data(), input.data());
  new_ntt.compute_inverse(new_output.data(), input.data());
  expect_mod_equal(label, old_output, new_output);

  const auto old_run{[&] {
    old_ntt.compute_inverse(old_output.data(), input.data());
    sink = old_output[0];
  }};
  const auto new_run{[&] {
    new_ntt.compute_inverse(new_output.data(), input.data());
    sink = new_output[0];
  }};
  benchmark_pair(label, old_run, new_run, iterations);
}

template <class backend_type, class old_kernel_type, class new_kernel_type>
void benchmark_convolution_pair(const std::string &label,
                                const std::uint64_t iterations) {
  static_assert(old_kernel_type::get_m() == new_kernel_type::get_m());
  constexpr std::uint64_t m{old_kernel_type::get_m()};
  const sventt::NTT<old_kernel_type> old_ntt{sventt::MemoryOption::normal};
  const sventt::NTT<new_kernel_type> new_ntt{sventt::MemoryOption::normal};
  const std::vector<std::uint64_t> a{random_vector(m, 5678)};
  const std::vector<std::uint64_t> b{random_vector(m, 9012)};
  std::vector<std::uint64_t> old_output(m), new_output(m);

  backend_type::template convolve<old_kernel_type, true>(old_ntt, a, b,
                                                         old_output);
  backend_type::template convolve<new_kernel_type, false>(new_ntt, a, b,
                                                          new_output);
  expect_mod_equal(label, old_output, new_output);

  const auto old_run{[&] {
    backend_type::template convolve<old_kernel_type, true>(old_ntt, a, b,
                                                           old_output);
    sink = old_output[0];
  }};
  const auto new_run{[&] {
    backend_type::template convolve<new_kernel_type, false>(new_ntt, a, b,
                                                            new_output);
    sink = new_output[0];
  }};
  benchmark_pair(label, old_run, new_run, iterations);
}

#if defined(__AVX512F__)

struct avx512_backend_type {
  using modmul_type = sventt::PAdic64AVX512<modulus_type>;

  template <class kernel_type, bool separate_conversion>
  static void convolve(const sventt::NTT<kernel_type> &ntt,
                       const std::vector<std::uint64_t> &a,
                       const std::vector<std::uint64_t> &b,
                       std::vector<std::uint64_t> &output) {
    output = a;
    std::vector<std::uint64_t> fb{b};
    ntt.compute_forward(output.data());
    ntt.compute_forward(fb.data());
    for (std::size_t i{}; i < output.size(); i += 8) {
      sventt::avx512::store(&output[i], modmul_type::multiply_normalize(
                                            sventt::avx512::load(&output[i]),
                                            sventt::avx512::load(&fb[i])));
    }
    ntt.compute_inverse(output.data());
    if constexpr (separate_conversion) {
      for (std::size_t i{}; i < output.size(); i += 8) {
        sventt::avx512::store(
            &output[i],
            modmul_type::to_montgomery(sventt::avx512::load(&output[i])));
      }
    }
  }
};

constexpr std::uint64_t avx512_fourstep_m{std::uint64_t{1} << 15};
constexpr std::uint64_t avx512_fourstep_column_m{std::uint64_t{1} << 9};
constexpr std::uint64_t avx512_fourstep_row_m{std::uint64_t{1} << 6};

template <std::uint64_t inner_factor>
using avx512_fourstep_column_kernel = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type> +
    sventt::IterativeNTT::TransformLength<avx512_fourstep_column_m> +
    sventt::IterativeNTT::Layers<
        sventt::RadixEightAVX512::Layer<
            sventt::RadixEightAVX512::ModularMultiplier<
                avx512_backend_type::modmul_type> +
            sventt::RadixEightAVX512::TransformLength<
                avx512_fourstep_column_m> +
            sventt::RadixEightAVX512::StageLength<avx512_fourstep_column_m>>,
        sventt::RadixFourAVX512::Layer<
            sventt::RadixFourAVX512::ModularMultiplier<
                avx512_backend_type::modmul_type> +
            sventt::RadixFourAVX512::TransformLength<avx512_fourstep_column_m> +
            sventt::RadixFourAVX512::StageLength<std::uint64_t{1} << 6>>,
        sventt::RadixTwoAVX512::Layer<
            sventt::RadixTwoAVX512::ModularMultiplier<
                avx512_backend_type::modmul_type> +
            sventt::RadixTwoAVX512::TransformLength<avx512_fourstep_column_m> +
            sventt::RadixTwoAVX512::StageLength<std::uint64_t{1} << 4>>,
        sventt::RadixEightAVX512::Layer<
            sventt::RadixEightAVX512::ModularMultiplier<
                avx512_backend_type::modmul_type> +
            sventt::RadixEightAVX512::TransformLength<
                avx512_fourstep_column_m> +
            sventt::RadixEightAVX512::StageLength<std::uint64_t{1} << 3> +
            sventt::RadixEightAVX512::InverseFactor<inner_factor>>>>;

using avx512_fourstep_row_kernel = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type> +
    sventt::IterativeNTT::TransformLength<avx512_fourstep_row_m> +
    sventt::IterativeNTT::Layers<
        sventt::RadixEightAVX512::Layer<
            sventt::RadixEightAVX512::ModularMultiplier<
                avx512_backend_type::modmul_type> +
            sventt::RadixEightAVX512::TransformLength<avx512_fourstep_row_m> +
            sventt::RadixEightAVX512::StageLength<avx512_fourstep_row_m>>,
        sventt::RadixEightAVX512::Layer<
            sventt::RadixEightAVX512::ModularMultiplier<
                avx512_backend_type::modmul_type> +
            sventt::RadixEightAVX512::TransformLength<avx512_fourstep_row_m> +
            sventt::RadixEightAVX512::StageLength<std::uint64_t{1} << 3>>>>;

template <std::uint64_t inner_factor, std::uint64_t generic_factor>
using avx512_fourstep_kernel = sventt::RecursiveNTT::Layer<
    sventt::RecursiveNTT::ModulusType<modulus_type> +
    sventt::RecursiveNTT::TransformLength<avx512_fourstep_m> +
    sventt::RecursiveNTT::OuterLayer<sventt::GenericAVX512::Layer<
        sventt::GenericAVX512::ModularMultiplier<
            avx512_backend_type::modmul_type> +
        sventt::GenericAVX512::TransformLength<avx512_fourstep_m> +
        sventt::GenericAVX512::InnerKernel<
            avx512_fourstep_column_kernel<inner_factor>> +
        sventt::GenericAVX512::BufferPadding<8> +
        sventt::GenericAVX512::UnrollAmount<2> +
        sventt::GenericAVX512::Transposition<
            sventt::TransposeParallelAVX512InRegister::Layer<
                sventt::TransposeParallelAVX512InRegister::BlockRows<8> +
                sventt::TransposeParallelAVX512InRegister::BlockCols<64>>> +
        sventt::GenericAVX512::InverseFactor<generic_factor>>> +
    sventt::RecursiveNTT::InnerKernel<avx512_fourstep_row_kernel> +
    sventt::RecursiveNTT::SeparateTwiddle>;

constexpr std::uint64_t avx512_blocked_m{std::uint64_t{1} << 13};
constexpr std::uint64_t avx512_blocked_column_m{std::uint64_t{1} << 7};
constexpr std::uint64_t avx512_blocked_row_m{std::uint64_t{1} << 6};

template <std::uint64_t inner_factor>
using avx512_blocked_column_kernel = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type> +
    sventt::IterativeNTT::TransformLength<avx512_blocked_column_m> +
    sventt::IterativeNTT::Layers<
        sventt::RadixEightAVX512::Layer<
            sventt::RadixEightAVX512::ModularMultiplier<
                avx512_backend_type::modmul_type> +
            sventt::RadixEightAVX512::TransformLength<avx512_blocked_column_m> +
            sventt::RadixEightAVX512::StageLength<avx512_blocked_column_m>>,
        sventt::RadixFourAVX512::Layer<
            sventt::RadixFourAVX512::ModularMultiplier<
                avx512_backend_type::modmul_type> +
            sventt::RadixFourAVX512::TransformLength<avx512_blocked_column_m> +
            sventt::RadixFourAVX512::StageLength<std::uint64_t{1} << 4>>,
        sventt::RadixFourAVX512::Layer<
            sventt::RadixFourAVX512::ModularMultiplier<
                avx512_backend_type::modmul_type> +
            sventt::RadixFourAVX512::TransformLength<avx512_blocked_column_m> +
            sventt::RadixFourAVX512::StageLength<std::uint64_t{1} << 2> +
            sventt::RadixFourAVX512::InverseFactor<inner_factor>>>>;

using avx512_blocked_row_kernel = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type> +
    sventt::IterativeNTT::TransformLength<avx512_blocked_row_m> +
    sventt::IterativeNTT::Layers<
        sventt::RadixEightAVX512::Layer<
            sventt::RadixEightAVX512::ModularMultiplier<
                avx512_backend_type::modmul_type> +
            sventt::RadixEightAVX512::TransformLength<avx512_blocked_row_m> +
            sventt::RadixEightAVX512::StageLength<avx512_blocked_row_m>>,
        sventt::RadixEightAVX512::Layer<
            sventt::RadixEightAVX512::ModularMultiplier<
                avx512_backend_type::modmul_type> +
            sventt::RadixEightAVX512::TransformLength<avx512_blocked_row_m> +
            sventt::RadixEightAVX512::StageLength<std::uint64_t{1} << 3>>>>;

template <std::uint64_t inner_factor, std::uint64_t generic_factor>
using avx512_blocked_kernel = sventt::RecursiveNTT::Layer<
    sventt::RecursiveNTT::ModulusType<modulus_type> +
    sventt::RecursiveNTT::TransformLength<avx512_blocked_m> +
    sventt::RecursiveNTT::OuterLayer<sventt::BlockedGenericAVX512::Layer<
        sventt::BlockedGenericAVX512::ModularMultiplier<
            avx512_backend_type::modmul_type> +
        sventt::BlockedGenericAVX512::TransformLength<avx512_blocked_m> +
        sventt::BlockedGenericAVX512::InnerKernel<
            avx512_blocked_column_kernel<inner_factor>> +
        sventt::BlockedGenericAVX512::BlockPadding<8> +
        sventt::BlockedGenericAVX512::UnrollAmount<2> +
        sventt::BlockedGenericAVX512::BlockRows<64> +
        sventt::BlockedGenericAVX512::Transposition<
            sventt::TransposeAVX512InRegister::Layer<
                sventt::TransposeAVX512InRegister::BlockRows<8> +
                sventt::TransposeAVX512InRegister::BlockCols<64>>> +
        sventt::BlockedGenericAVX512::InverseFactor<generic_factor>>> +
    sventt::RecursiveNTT::InnerKernel<avx512_blocked_row_kernel> +
    sventt::RecursiveNTT::SeparateTwiddle>;

void run_avx512() {
  using backend = avx512_backend_type;
  constexpr std::uint64_t normal_product_factor{modulus_type::multiply(
      avx512_fourstep_m, backend::modmul_type::from_montgomery(1))};
  constexpr std::uint64_t blocked_normal_product_factor{modulus_type::multiply(
      avx512_blocked_m, backend::modmul_type::from_montgomery(1))};

  benchmark_inverse_pair<avx512_fourstep_kernel<avx512_fourstep_m, 1>,
                         avx512_fourstep_kernel<1, avx512_fourstep_m>>(
      "AVX-512 four-step inverse", 100);
  benchmark_convolution_pair<backend,
                             avx512_fourstep_kernel<avx512_fourstep_m, 1>,
                             avx512_fourstep_kernel<1, normal_product_factor>>(
      "AVX-512 four-step convolution", 50);
  benchmark_inverse_pair<avx512_blocked_kernel<avx512_blocked_m, 1>,
                         avx512_blocked_kernel<1, avx512_blocked_m>>(
      "AVX-512 blocked inverse", 100);
  benchmark_convolution_pair<
      backend, avx512_blocked_kernel<avx512_blocked_m, 1>,
      avx512_blocked_kernel<1, blocked_normal_product_factor>>(
      "AVX-512 blocked convolution", 50);
}

#endif

#if defined(__ARM_NEON)

struct asimd_backend_type {
  using modmul_type = sventt::PAdic64ASIMD<modulus_type>;

  template <class kernel_type, bool separate_conversion>
  static void convolve(const sventt::NTT<kernel_type> &ntt,
                       const std::vector<std::uint64_t> &a,
                       const std::vector<std::uint64_t> &b,
                       std::vector<std::uint64_t> &output) {
    output = a;
    std::vector<std::uint64_t> fb{b};
    ntt.compute_forward(output.data());
    ntt.compute_forward(fb.data());
    for (std::size_t i{}; i < output.size(); i += 2) {
      sventt::asimd::store(&output[i], modmul_type::multiply_normalize(
                                           sventt::asimd::load(&output[i]),
                                           sventt::asimd::load(&fb[i])));
    }
    ntt.compute_inverse(output.data());
    if constexpr (separate_conversion) {
      for (std::size_t i{}; i < output.size(); i += 2) {
        sventt::asimd::store(&output[i], modmul_type::to_montgomery(
                                             sventt::asimd::load(&output[i])));
      }
    }
  }
};

constexpr std::uint64_t asimd_fourstep_m{std::uint64_t{1} << 15};
constexpr std::uint64_t asimd_fourstep_column_m{std::uint64_t{1} << 9};
constexpr std::uint64_t asimd_fourstep_row_m{std::uint64_t{1} << 6};

template <std::uint64_t inner_factor>
using asimd_fourstep_column_kernel = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type> +
    sventt::IterativeNTT::TransformLength<asimd_fourstep_column_m> +
    sventt::IterativeNTT::Layers<
        sventt::RadixEightASIMD::Layer<
            sventt::RadixEightASIMD::ModularMultiplier<
                asimd_backend_type::modmul_type> +
            sventt::RadixEightASIMD::TransformLength<asimd_fourstep_column_m> +
            sventt::RadixEightASIMD::StageLength<asimd_fourstep_column_m>>,
        sventt::RadixFourASIMD::Layer<
            sventt::RadixFourASIMD::ModularMultiplier<
                asimd_backend_type::modmul_type> +
            sventt::RadixFourASIMD::TransformLength<asimd_fourstep_column_m> +
            sventt::RadixFourASIMD::StageLength<std::uint64_t{1} << 6>>,
        sventt::RadixTwoASIMD::Layer<
            sventt::RadixTwoASIMD::ModularMultiplier<
                asimd_backend_type::modmul_type> +
            sventt::RadixTwoASIMD::TransformLength<asimd_fourstep_column_m> +
            sventt::RadixTwoASIMD::StageLength<std::uint64_t{1} << 4>>,
        sventt::RadixEightASIMD::Layer<
            sventt::RadixEightASIMD::ModularMultiplier<
                asimd_backend_type::modmul_type> +
            sventt::RadixEightASIMD::TransformLength<asimd_fourstep_column_m> +
            sventt::RadixEightASIMD::StageLength<std::uint64_t{1} << 3> +
            sventt::RadixEightASIMD::InverseFactor<inner_factor>>>>;

using asimd_fourstep_row_kernel = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type> +
    sventt::IterativeNTT::TransformLength<asimd_fourstep_row_m> +
    sventt::IterativeNTT::Layers<
        sventt::RadixEightASIMD::Layer<
            sventt::RadixEightASIMD::ModularMultiplier<
                asimd_backend_type::modmul_type> +
            sventt::RadixEightASIMD::TransformLength<asimd_fourstep_row_m> +
            sventt::RadixEightASIMD::StageLength<asimd_fourstep_row_m>>,
        sventt::RadixEightASIMD::Layer<
            sventt::RadixEightASIMD::ModularMultiplier<
                asimd_backend_type::modmul_type> +
            sventt::RadixEightASIMD::TransformLength<asimd_fourstep_row_m> +
            sventt::RadixEightASIMD::StageLength<std::uint64_t{1} << 3>>>>;

template <std::uint64_t inner_factor, std::uint64_t generic_factor>
using asimd_fourstep_kernel = sventt::RecursiveNTT::Layer<
    sventt::RecursiveNTT::ModulusType<modulus_type> +
    sventt::RecursiveNTT::TransformLength<asimd_fourstep_m> +
    sventt::RecursiveNTT::OuterLayer<sventt::GenericASIMD::Layer<
        sventt::GenericASIMD::ModularMultiplier<
            asimd_backend_type::modmul_type> +
        sventt::GenericASIMD::TransformLength<asimd_fourstep_m> +
        sventt::GenericASIMD::InnerKernel<
            asimd_fourstep_column_kernel<inner_factor>> +
        sventt::GenericASIMD::BufferPadding<8> +
        sventt::GenericASIMD::UnrollAmount<2> +
        sventt::GenericASIMD::Transposition<
            sventt::TransposeParallelASIMDInRegister::Layer<
                sventt::TransposeParallelASIMDInRegister::BlockRows<8> +
                sventt::TransposeParallelASIMDInRegister::BlockCols<64>>> +
        sventt::GenericASIMD::InverseFactor<generic_factor>>> +
    sventt::RecursiveNTT::InnerKernel<asimd_fourstep_row_kernel> +
    sventt::RecursiveNTT::SeparateTwiddle>;

constexpr std::uint64_t asimd_blocked_m{std::uint64_t{1} << 13};
constexpr std::uint64_t asimd_blocked_column_m{std::uint64_t{1} << 7};
constexpr std::uint64_t asimd_blocked_row_m{std::uint64_t{1} << 6};

template <std::uint64_t inner_factor>
using asimd_blocked_column_kernel = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type> +
    sventt::IterativeNTT::TransformLength<asimd_blocked_column_m> +
    sventt::IterativeNTT::Layers<
        sventt::RadixEightASIMD::Layer<
            sventt::RadixEightASIMD::ModularMultiplier<
                asimd_backend_type::modmul_type> +
            sventt::RadixEightASIMD::TransformLength<asimd_blocked_column_m> +
            sventt::RadixEightASIMD::StageLength<asimd_blocked_column_m>>,
        sventt::RadixFourASIMD::Layer<
            sventt::RadixFourASIMD::ModularMultiplier<
                asimd_backend_type::modmul_type> +
            sventt::RadixFourASIMD::TransformLength<asimd_blocked_column_m> +
            sventt::RadixFourASIMD::StageLength<std::uint64_t{1} << 4>>,
        sventt::RadixFourASIMD::Layer<
            sventt::RadixFourASIMD::ModularMultiplier<
                asimd_backend_type::modmul_type> +
            sventt::RadixFourASIMD::TransformLength<asimd_blocked_column_m> +
            sventt::RadixFourASIMD::StageLength<std::uint64_t{1} << 2> +
            sventt::RadixFourASIMD::InverseFactor<inner_factor>>>>;

using asimd_blocked_row_kernel = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type> +
    sventt::IterativeNTT::TransformLength<asimd_blocked_row_m> +
    sventt::IterativeNTT::Layers<
        sventt::RadixEightASIMD::Layer<
            sventt::RadixEightASIMD::ModularMultiplier<
                asimd_backend_type::modmul_type> +
            sventt::RadixEightASIMD::TransformLength<asimd_blocked_row_m> +
            sventt::RadixEightASIMD::StageLength<asimd_blocked_row_m>>,
        sventt::RadixEightASIMD::Layer<
            sventt::RadixEightASIMD::ModularMultiplier<
                asimd_backend_type::modmul_type> +
            sventt::RadixEightASIMD::TransformLength<asimd_blocked_row_m> +
            sventt::RadixEightASIMD::StageLength<std::uint64_t{1} << 3>>>>;

template <std::uint64_t inner_factor, std::uint64_t generic_factor>
using asimd_blocked_kernel = sventt::RecursiveNTT::Layer<
    sventt::RecursiveNTT::ModulusType<modulus_type> +
    sventt::RecursiveNTT::TransformLength<asimd_blocked_m> +
    sventt::RecursiveNTT::OuterLayer<sventt::BlockedGenericASIMD::Layer<
        sventt::BlockedGenericASIMD::ModularMultiplier<
            asimd_backend_type::modmul_type> +
        sventt::BlockedGenericASIMD::TransformLength<asimd_blocked_m> +
        sventt::BlockedGenericASIMD::InnerKernel<
            asimd_blocked_column_kernel<inner_factor>> +
        sventt::BlockedGenericASIMD::BlockPadding<8> +
        sventt::BlockedGenericASIMD::UnrollAmount<2> +
        sventt::BlockedGenericASIMD::BlockRows<64> +
        sventt::BlockedGenericASIMD::Transposition<
            sventt::TransposeASIMDInRegister::Layer<
                sventt::TransposeASIMDInRegister::BlockRows<8> +
                sventt::TransposeASIMDInRegister::BlockCols<64>>> +
        sventt::BlockedGenericASIMD::InverseFactor<generic_factor>>> +
    sventt::RecursiveNTT::InnerKernel<asimd_blocked_row_kernel> +
    sventt::RecursiveNTT::SeparateTwiddle>;

void run_asimd() {
  using backend = asimd_backend_type;
  constexpr std::uint64_t normal_product_factor{modulus_type::multiply(
      asimd_fourstep_m, backend::modmul_type::from_montgomery(1))};
  constexpr std::uint64_t blocked_normal_product_factor{modulus_type::multiply(
      asimd_blocked_m, backend::modmul_type::from_montgomery(1))};

  benchmark_inverse_pair<asimd_fourstep_kernel<asimd_fourstep_m, 1>,
                         asimd_fourstep_kernel<1, asimd_fourstep_m>>(
      "ASIMD four-step inverse", 100);
  benchmark_convolution_pair<backend,
                             asimd_fourstep_kernel<asimd_fourstep_m, 1>,
                             asimd_fourstep_kernel<1, normal_product_factor>>(
      "ASIMD four-step convolution", 50);
  benchmark_inverse_pair<asimd_blocked_kernel<asimd_blocked_m, 1>,
                         asimd_blocked_kernel<1, asimd_blocked_m>>(
      "ASIMD blocked inverse", 100);
  benchmark_convolution_pair<
      backend, asimd_blocked_kernel<asimd_blocked_m, 1>,
      asimd_blocked_kernel<1, blocked_normal_product_factor>>(
      "ASIMD blocked convolution", 50);
}

#endif

#if defined(__ARM_FEATURE_SVE) && __ARM_FEATURE_SVE_BITS != 0

struct sve_backend_type {
  using modmul_type = sventt::PAdic64SVE<modulus_type>;

  template <class kernel_type, bool separate_conversion>
  static void convolve(const sventt::NTT<kernel_type> &ntt,
                       const std::vector<std::uint64_t> &a,
                       const std::vector<std::uint64_t> &b,
                       std::vector<std::uint64_t> &output) {
    constexpr std::uint64_t cntd{sventt::cntd};
    const svbool_t ptrue{svptrue_b8()};
    output = a;
    std::vector<std::uint64_t> fb{b};
    ntt.compute_forward(output.data());
    ntt.compute_forward(fb.data());
    for (std::size_t i{}; i < output.size(); i += cntd) {
      svst1(ptrue, &output[i],
            modmul_type::multiply_normalize(svld1(ptrue, &output[i]),
                                            svld1(ptrue, &fb[i])));
    }
    ntt.compute_inverse(output.data());
    if constexpr (separate_conversion) {
      for (std::size_t i{}; i < output.size(); i += cntd) {
        svst1(ptrue, &output[i],
              modmul_type::to_montgomery(svld1(ptrue, &output[i])));
      }
    }
  }
};

constexpr std::uint64_t sve_fourstep_m{std::uint64_t{1} << 15};
constexpr std::uint64_t sve_fourstep_column_m{std::uint64_t{1} << 9};
constexpr std::uint64_t sve_fourstep_row_m{std::uint64_t{1} << 6};

template <std::uint64_t inner_factor>
using sve_fourstep_column_kernel = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type> +
    sventt::IterativeNTT::TransformLength<sve_fourstep_column_m> +
    sventt::IterativeNTT::Layers<
        sventt::RadixEightSVE::Layer<
            sventt::RadixEightSVE::ModularMultiplier<
                sve_backend_type::modmul_type> +
            sventt::RadixEightSVE::TransformLength<sve_fourstep_column_m> +
            sventt::RadixEightSVE::StageLength<sve_fourstep_column_m>>,
        sventt::RadixFourSVE::Layer<
            sventt::RadixFourSVE::ModularMultiplier<
                sve_backend_type::modmul_type> +
            sventt::RadixFourSVE::TransformLength<sve_fourstep_column_m> +
            sventt::RadixFourSVE::StageLength<std::uint64_t{1} << 6>>,
        sventt::RadixTwoSVE::Layer<
            sventt::RadixTwoSVE::ModularMultiplier<
                sve_backend_type::modmul_type> +
            sventt::RadixTwoSVE::TransformLength<sve_fourstep_column_m> +
            sventt::RadixTwoSVE::StageLength<std::uint64_t{1} << 4>>,
        sventt::RadixEightSVE::Layer<
            sventt::RadixEightSVE::ModularMultiplier<
                sve_backend_type::modmul_type> +
            sventt::RadixEightSVE::TransformLength<sve_fourstep_column_m> +
            sventt::RadixEightSVE::StageLength<std::uint64_t{1} << 3> +
            sventt::RadixEightSVE::InverseFactor<inner_factor>>>>;

using sve_fourstep_row_kernel = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type> +
    sventt::IterativeNTT::TransformLength<sve_fourstep_row_m> +
    sventt::IterativeNTT::Layers<
        sventt::RadixEightSVE::Layer<
            sventt::RadixEightSVE::ModularMultiplier<
                sve_backend_type::modmul_type> +
            sventt::RadixEightSVE::TransformLength<sve_fourstep_row_m> +
            sventt::RadixEightSVE::StageLength<sve_fourstep_row_m>>,
        sventt::RadixEightSVE::Layer<
            sventt::RadixEightSVE::ModularMultiplier<
                sve_backend_type::modmul_type> +
            sventt::RadixEightSVE::TransformLength<sve_fourstep_row_m> +
            sventt::RadixEightSVE::StageLength<std::uint64_t{1} << 3>>>>;

template <std::uint64_t inner_factor, std::uint64_t generic_factor>
using sve_fourstep_kernel = sventt::RecursiveNTT::Layer<
    sventt::RecursiveNTT::ModulusType<modulus_type> +
    sventt::RecursiveNTT::TransformLength<sve_fourstep_m> +
    sventt::RecursiveNTT::OuterLayer<sventt::GenericSVE::Layer<
        sventt::GenericSVE::ModularMultiplier<sve_backend_type::modmul_type> +
        sventt::GenericSVE::TransformLength<sve_fourstep_m> +
        sventt::GenericSVE::InnerKernel<
            sve_fourstep_column_kernel<inner_factor>> +
        sventt::GenericSVE::BufferPadding<8> +
        sventt::GenericSVE::UnrollAmount<2> +
        sventt::GenericSVE::Transposition<
            sventt::TransposeParallelSVEInRegister::Layer<
                sventt::TransposeParallelSVEInRegister::BlockRows<8> +
                sventt::TransposeParallelSVEInRegister::BlockCols<64>>> +
        sventt::GenericSVE::InverseFactor<generic_factor>>> +
    sventt::RecursiveNTT::InnerKernel<sve_fourstep_row_kernel> +
    sventt::RecursiveNTT::SeparateTwiddle>;

constexpr std::uint64_t sve_blocked_m{std::uint64_t{1} << 13};
constexpr std::uint64_t sve_blocked_column_m{std::uint64_t{1} << 7};
constexpr std::uint64_t sve_blocked_row_m{std::uint64_t{1} << 6};

template <std::uint64_t inner_factor>
using sve_blocked_column_kernel = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type> +
    sventt::IterativeNTT::TransformLength<sve_blocked_column_m> +
    sventt::IterativeNTT::Layers<
        sventt::RadixEightSVE::Layer<
            sventt::RadixEightSVE::ModularMultiplier<
                sve_backend_type::modmul_type> +
            sventt::RadixEightSVE::TransformLength<sve_blocked_column_m> +
            sventt::RadixEightSVE::StageLength<sve_blocked_column_m>>,
        sventt::RadixFourSVE::Layer<
            sventt::RadixFourSVE::ModularMultiplier<
                sve_backend_type::modmul_type> +
            sventt::RadixFourSVE::TransformLength<sve_blocked_column_m> +
            sventt::RadixFourSVE::StageLength<std::uint64_t{1} << 4>>,
        sventt::RadixFourSVE::Layer<
            sventt::RadixFourSVE::ModularMultiplier<
                sve_backend_type::modmul_type> +
            sventt::RadixFourSVE::TransformLength<sve_blocked_column_m> +
            sventt::RadixFourSVE::StageLength<std::uint64_t{1} << 2> +
            sventt::RadixFourSVE::InverseFactor<inner_factor>>>>;

using sve_blocked_row_kernel = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type> +
    sventt::IterativeNTT::TransformLength<sve_blocked_row_m> +
    sventt::IterativeNTT::Layers<
        sventt::RadixEightSVE::Layer<
            sventt::RadixEightSVE::ModularMultiplier<
                sve_backend_type::modmul_type> +
            sventt::RadixEightSVE::TransformLength<sve_blocked_row_m> +
            sventt::RadixEightSVE::StageLength<sve_blocked_row_m>>,
        sventt::RadixEightSVE::Layer<
            sventt::RadixEightSVE::ModularMultiplier<
                sve_backend_type::modmul_type> +
            sventt::RadixEightSVE::TransformLength<sve_blocked_row_m> +
            sventt::RadixEightSVE::StageLength<std::uint64_t{1} << 3>>>>;

template <std::uint64_t inner_factor, std::uint64_t generic_factor>
using sve_blocked_kernel = sventt::RecursiveNTT::Layer<
    sventt::RecursiveNTT::ModulusType<modulus_type> +
    sventt::RecursiveNTT::TransformLength<sve_blocked_m> +
    sventt::RecursiveNTT::OuterLayer<sventt::BlockedGenericSVE::Layer<
        sventt::BlockedGenericSVE::ModularMultiplier<
            sve_backend_type::modmul_type> +
        sventt::BlockedGenericSVE::TransformLength<sve_blocked_m> +
        sventt::BlockedGenericSVE::InnerKernel<
            sve_blocked_column_kernel<inner_factor>> +
        sventt::BlockedGenericSVE::BlockPadding<8> +
        sventt::BlockedGenericSVE::UnrollAmount<2> +
        sventt::BlockedGenericSVE::BlockRows<64> +
        sventt::BlockedGenericSVE::Transposition<
            sventt::TransposeSVEInRegister::Layer<
                sventt::TransposeSVEInRegister::BlockRows<8> +
                sventt::TransposeSVEInRegister::BlockCols<64>>> +
        sventt::BlockedGenericSVE::InverseFactor<generic_factor>>> +
    sventt::RecursiveNTT::InnerKernel<sve_blocked_row_kernel> +
    sventt::RecursiveNTT::SeparateTwiddle>;

void run_sve() {
  using backend = sve_backend_type;
  const std::string prefix{"SVE-" + std::to_string(sventt::cntd * 64) +
                           "-bit "};
  constexpr std::uint64_t normal_product_factor{modulus_type::multiply(
      sve_fourstep_m, backend::modmul_type::from_montgomery(1))};
  constexpr std::uint64_t blocked_normal_product_factor{modulus_type::multiply(
      sve_blocked_m, backend::modmul_type::from_montgomery(1))};

  benchmark_inverse_pair<sve_fourstep_kernel<sve_fourstep_m, 1>,
                         sve_fourstep_kernel<1, sve_fourstep_m>>(
      prefix + "four-step inverse", 100);
  benchmark_convolution_pair<backend, sve_fourstep_kernel<sve_fourstep_m, 1>,
                             sve_fourstep_kernel<1, normal_product_factor>>(
      prefix + "four-step convolution", 50);
  benchmark_inverse_pair<sve_blocked_kernel<sve_blocked_m, 1>,
                         sve_blocked_kernel<1, sve_blocked_m>>(
      prefix + "blocked inverse", 100);
  benchmark_convolution_pair<
      backend, sve_blocked_kernel<sve_blocked_m, 1>,
      sve_blocked_kernel<1, blocked_normal_product_factor>>(
      prefix + "blocked convolution", 50);
}

#endif

} // namespace

int main() {
#if defined(__AVX512F__)
  run_avx512();
#endif
#if defined(__ARM_NEON)
  run_asimd();
#endif
#if defined(__ARM_FEATURE_SVE) && __ARM_FEATURE_SVE_BITS != 0
  run_sve();
#endif
}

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

using modulus_type =
    sventt::Modulus<UINT64_C(0x3a00'0000'0000'0001), UINT64_C(3)>;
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
  const sventt::NTT<old_kernel_type> old_ntt{false, true, false};
  const sventt::NTT<new_kernel_type> new_ntt{false, true, false};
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
  const sventt::NTT<old_kernel_type> old_ntt{true, true, false};
  const sventt::NTT<new_kernel_type> new_ntt{true, true, false};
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
using avx512_fourstep_column_kernel = sventt::IterativeNTT<
    modulus_type, avx512_fourstep_column_m,
    sventt::RadixEightAVX512Layer<avx512_backend_type::modmul_type,
                                  avx512_fourstep_column_m,
                                  avx512_fourstep_column_m>,
    sventt::RadixFourAVX512Layer<avx512_backend_type::modmul_type,
                                 avx512_fourstep_column_m,
                                 std::uint64_t{1} << 6>,
    sventt::RadixTwoAVX512Layer<avx512_backend_type::modmul_type,
                                avx512_fourstep_column_m,
                                std::uint64_t{1} << 4>,
    sventt::RadixEightAVX512Layer<avx512_backend_type::modmul_type,
                                  avx512_fourstep_column_m,
                                  std::uint64_t{1} << 3, inner_factor>>;

using avx512_fourstep_row_kernel = sventt::IterativeNTT<
    modulus_type, avx512_fourstep_row_m,
    sventt::RadixEightAVX512Layer<avx512_backend_type::modmul_type,
                                  avx512_fourstep_row_m, avx512_fourstep_row_m>,
    sventt::RadixEightAVX512Layer<avx512_backend_type::modmul_type,
                                  avx512_fourstep_row_m,
                                  std::uint64_t{1} << 3>>;

template <std::uint64_t inner_factor, std::uint64_t generic_factor>
using avx512_fourstep_kernel = sventt::RecursiveNTT<
    modulus_type, avx512_fourstep_m,
    sventt::GenericAVX512Layer<
        avx512_backend_type::modmul_type, avx512_fourstep_m,
        avx512_fourstep_column_kernel<inner_factor>, 8, 2,
        sventt::TransposeParallelAVX512InRegister<8, 64>, false,
        generic_factor>,
    avx512_fourstep_row_kernel, true>;

constexpr std::uint64_t avx512_blocked_m{std::uint64_t{1} << 13};
constexpr std::uint64_t avx512_blocked_column_m{std::uint64_t{1} << 7};
constexpr std::uint64_t avx512_blocked_row_m{std::uint64_t{1} << 6};

template <std::uint64_t inner_factor>
using avx512_blocked_column_kernel = sventt::IterativeNTT<
    modulus_type, avx512_blocked_column_m,
    sventt::RadixEightAVX512Layer<avx512_backend_type::modmul_type,
                                  avx512_blocked_column_m,
                                  avx512_blocked_column_m>,
    sventt::RadixFourAVX512Layer<avx512_backend_type::modmul_type,
                                 avx512_blocked_column_m,
                                 std::uint64_t{1} << 4>,
    sventt::RadixFourAVX512Layer<avx512_backend_type::modmul_type,
                                 avx512_blocked_column_m, std::uint64_t{1} << 2,
                                 inner_factor>>;

using avx512_blocked_row_kernel = sventt::IterativeNTT<
    modulus_type, avx512_blocked_row_m,
    sventt::RadixEightAVX512Layer<avx512_backend_type::modmul_type,
                                  avx512_blocked_row_m, avx512_blocked_row_m>,
    sventt::RadixEightAVX512Layer<avx512_backend_type::modmul_type,
                                  avx512_blocked_row_m, std::uint64_t{1} << 3>>;

template <std::uint64_t inner_factor, std::uint64_t generic_factor>
using avx512_blocked_kernel = sventt::RecursiveNTT<
    modulus_type, avx512_blocked_m,
    sventt::BlockedGenericAVX512Layer<
        avx512_backend_type::modmul_type, avx512_blocked_m,
        avx512_blocked_column_kernel<inner_factor>, 8, 2, 64,
        sventt::TransposeAVX512InRegister<8, 64>, generic_factor>,
    avx512_blocked_row_kernel, true>;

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
using asimd_fourstep_column_kernel = sventt::IterativeNTT<
    modulus_type, asimd_fourstep_column_m,
    sventt::RadixEightASIMDLayer<asimd_backend_type::modmul_type,
                                 asimd_fourstep_column_m,
                                 asimd_fourstep_column_m>,
    sventt::RadixFourASIMDLayer<asimd_backend_type::modmul_type,
                                asimd_fourstep_column_m, std::uint64_t{1} << 6>,
    sventt::RadixTwoASIMDLayer<asimd_backend_type::modmul_type,
                               asimd_fourstep_column_m, std::uint64_t{1} << 4>,
    sventt::RadixEightASIMDLayer<asimd_backend_type::modmul_type,
                                 asimd_fourstep_column_m, std::uint64_t{1} << 3,
                                 inner_factor>>;

using asimd_fourstep_row_kernel = sventt::IterativeNTT<
    modulus_type, asimd_fourstep_row_m,
    sventt::RadixEightASIMDLayer<asimd_backend_type::modmul_type,
                                 asimd_fourstep_row_m, asimd_fourstep_row_m>,
    sventt::RadixEightASIMDLayer<asimd_backend_type::modmul_type,
                                 asimd_fourstep_row_m, std::uint64_t{1} << 3>>;

template <std::uint64_t inner_factor, std::uint64_t generic_factor>
using asimd_fourstep_kernel = sventt::RecursiveNTT<
    modulus_type, asimd_fourstep_m,
    sventt::GenericASIMDLayer<asimd_backend_type::modmul_type, asimd_fourstep_m,
                              asimd_fourstep_column_kernel<inner_factor>, 8, 2,
                              sventt::TransposeParallelASIMDInRegister<8, 64>,
                              false, generic_factor>,
    asimd_fourstep_row_kernel, true>;

constexpr std::uint64_t asimd_blocked_m{std::uint64_t{1} << 13};
constexpr std::uint64_t asimd_blocked_column_m{std::uint64_t{1} << 7};
constexpr std::uint64_t asimd_blocked_row_m{std::uint64_t{1} << 6};

template <std::uint64_t inner_factor>
using asimd_blocked_column_kernel = sventt::IterativeNTT<
    modulus_type, asimd_blocked_column_m,
    sventt::RadixEightASIMDLayer<asimd_backend_type::modmul_type,
                                 asimd_blocked_column_m,
                                 asimd_blocked_column_m>,
    sventt::RadixFourASIMDLayer<asimd_backend_type::modmul_type,
                                asimd_blocked_column_m, std::uint64_t{1} << 4>,
    sventt::RadixFourASIMDLayer<asimd_backend_type::modmul_type,
                                asimd_blocked_column_m, std::uint64_t{1} << 2,
                                inner_factor>>;

using asimd_blocked_row_kernel = sventt::IterativeNTT<
    modulus_type, asimd_blocked_row_m,
    sventt::RadixEightASIMDLayer<asimd_backend_type::modmul_type,
                                 asimd_blocked_row_m, asimd_blocked_row_m>,
    sventt::RadixEightASIMDLayer<asimd_backend_type::modmul_type,
                                 asimd_blocked_row_m, std::uint64_t{1} << 3>>;

template <std::uint64_t inner_factor, std::uint64_t generic_factor>
using asimd_blocked_kernel = sventt::RecursiveNTT<
    modulus_type, asimd_blocked_m,
    sventt::BlockedGenericASIMDLayer<
        asimd_backend_type::modmul_type, asimd_blocked_m,
        asimd_blocked_column_kernel<inner_factor>, 8, 2, 64,
        sventt::TransposeASIMDInRegister<8, 64>, generic_factor>,
    asimd_blocked_row_kernel, true>;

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
using sve_fourstep_column_kernel = sventt::IterativeNTT<
    modulus_type, sve_fourstep_column_m,
    sventt::RadixEightSVELayer<sve_backend_type::modmul_type,
                               sve_fourstep_column_m, sve_fourstep_column_m>,
    sventt::RadixFourSVELayer<sve_backend_type::modmul_type,
                              sve_fourstep_column_m, std::uint64_t{1} << 6>,
    sventt::RadixTwoSVELayer<sve_backend_type::modmul_type,
                             sve_fourstep_column_m, std::uint64_t{1} << 4>,
    sventt::RadixEightSVELayer<sve_backend_type::modmul_type,
                               sve_fourstep_column_m, std::uint64_t{1} << 3,
                               inner_factor>>;

using sve_fourstep_row_kernel = sventt::IterativeNTT<
    modulus_type, sve_fourstep_row_m,
    sventt::RadixEightSVELayer<sve_backend_type::modmul_type,
                               sve_fourstep_row_m, sve_fourstep_row_m>,
    sventt::RadixEightSVELayer<sve_backend_type::modmul_type,
                               sve_fourstep_row_m, std::uint64_t{1} << 3>>;

template <std::uint64_t inner_factor, std::uint64_t generic_factor>
using sve_fourstep_kernel = sventt::RecursiveNTT<
    modulus_type, sve_fourstep_m,
    sventt::GenericSVELayer<sve_backend_type::modmul_type, sve_fourstep_m,
                            sve_fourstep_column_kernel<inner_factor>, 8, 2,
                            sventt::TransposeParallelSVEInRegister<8, 64>,
                            false, generic_factor>,
    sve_fourstep_row_kernel, true>;

constexpr std::uint64_t sve_blocked_m{std::uint64_t{1} << 13};
constexpr std::uint64_t sve_blocked_column_m{std::uint64_t{1} << 7};
constexpr std::uint64_t sve_blocked_row_m{std::uint64_t{1} << 6};

template <std::uint64_t inner_factor>
using sve_blocked_column_kernel = sventt::IterativeNTT<
    modulus_type, sve_blocked_column_m,
    sventt::RadixEightSVELayer<sve_backend_type::modmul_type,
                               sve_blocked_column_m, sve_blocked_column_m>,
    sventt::RadixFourSVELayer<sve_backend_type::modmul_type,
                              sve_blocked_column_m, std::uint64_t{1} << 4>,
    sventt::RadixFourSVELayer<sve_backend_type::modmul_type,
                              sve_blocked_column_m, std::uint64_t{1} << 2,
                              inner_factor>>;

using sve_blocked_row_kernel = sventt::IterativeNTT<
    modulus_type, sve_blocked_row_m,
    sventt::RadixEightSVELayer<sve_backend_type::modmul_type, sve_blocked_row_m,
                               sve_blocked_row_m>,
    sventt::RadixEightSVELayer<sve_backend_type::modmul_type, sve_blocked_row_m,
                               std::uint64_t{1} << 3>>;

template <std::uint64_t inner_factor, std::uint64_t generic_factor>
using sve_blocked_kernel = sventt::RecursiveNTT<
    modulus_type, sve_blocked_m,
    sventt::BlockedGenericSVELayer<sve_backend_type::modmul_type, sve_blocked_m,
                                   sve_blocked_column_kernel<inner_factor>, 8,
                                   2, 64, sventt::TransposeSVEInRegister<8, 64>,
                                   generic_factor>,
    sve_blocked_row_kernel, true>;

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

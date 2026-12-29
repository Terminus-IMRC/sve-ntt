// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2025 Yukimasa Sugizaki

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

#include <gtest/gtest.h>

#include <sventt/sventt.hpp>

namespace {

constexpr std::uint64_t modulus_value{UINT64_C(0x3a00'0000'0000'0001)};
using modulus_type = sventt::Modulus<modulus_value, 3>;

std::uint64_t add_mod(const std::uint64_t a, const std::uint64_t b) {
  const std::uint64_t c{a + b};
  return c >= modulus_value ? c - modulus_value : c;
}

std::uint64_t mul_mod(const std::uint64_t a, const std::uint64_t b) {
  return modulus_type::multiply(a, b);
}

std::vector<std::uint64_t> random_vector(const std::uint64_t size,
                                         const std::uint64_t seed) {
  std::mt19937_64 rng{seed};
  std::vector<std::uint64_t> values(size);
  for (std::uint64_t &value : values) {
    value = rng() % modulus_value;
  }
  return values;
}

std::vector<std::uint64_t>
cyclic_convolution(const std::vector<std::uint64_t> &a,
                   const std::vector<std::uint64_t> &b) {
  const std::size_t size{a.size()};
  std::vector<std::uint64_t> result(size);
  for (std::size_t i{}; i < size; ++i) {
    for (std::size_t j{}; j < size; ++j) {
      const std::size_t index{(i + j) % size};
      result[index] = add_mod(result[index], mul_mod(a[i], b[j]));
    }
  }
  return result;
}

using scalar_fixed_point = sventt::FixedPoint64Scalar<modulus_type>;
using scalar_padic = sventt::PAdic64Scalar<modulus_type>;

constexpr std::uint64_t scalar_m{std::uint64_t{1} << 10};

template <std::uint64_t inner_factor>
using scalar_column_kernel = sventt::IterativeNTT<
    modulus_type, std::uint64_t{64},
    sventt::RadixEightScalarLayer<scalar_padic, std::uint64_t{64},
                                  std::uint64_t{64}>,
    sventt::RadixEightScalarLayer<scalar_fixed_point, std::uint64_t{64},
                                  std::uint64_t{8}, inner_factor>>;

using scalar_row_kernel = sventt::IterativeNTT<
    modulus_type, std::uint64_t{16},
    sventt::RadixFourScalarLayer<scalar_fixed_point, std::uint64_t{16},
                                 std::uint64_t{16}>,
    sventt::RadixFourScalarLayer<scalar_padic, std::uint64_t{16},
                                 std::uint64_t{4}>>;

template <std::uint64_t inner_factor, std::uint64_t generic_factor>
using scalar_kernel = sventt::RecursiveNTT<
    modulus_type, scalar_m,
    sventt::GenericScalarLayer<scalar_padic, scalar_m,
                               scalar_column_kernel<inner_factor>,
                               generic_factor>,
    scalar_row_kernel, true>;

constexpr std::uint64_t scalar_montgomery_factor{
    modulus_type::multiply(scalar_m, scalar_padic::to_montgomery(1))};
constexpr std::uint64_t scalar_normal_product_factor{
    modulus_type::multiply(scalar_m, scalar_padic::from_montgomery(1))};

template <std::uint64_t inner_factor, std::uint64_t generic_factor>
using scalar_kernel_no_separate_twiddle = sventt::RecursiveNTT<
    modulus_type, scalar_m,
    sventt::GenericScalarLayer<scalar_padic, scalar_m,
                               scalar_column_kernel<inner_factor>,
                               generic_factor>,
    scalar_row_kernel, false>;

void expect_mod_equal(const std::vector<std::uint64_t> &actual,
                      const std::vector<std::uint64_t> &expected) {
  ASSERT_EQ(actual.size(), expected.size());
  for (std::size_t i{}; i < actual.size(); ++i) {
    EXPECT_EQ(actual[i] % modulus_value, expected[i]) << "i = " << i;
  }
}

template <class kernel_type>
void check_scalar_montgomery_round_trip(const std::uint64_t seed) {
  const sventt::NTT<kernel_type> ntt{true, true, false};
  const std::vector<std::uint64_t> input{
      random_vector(kernel_type::get_m(), seed)};
  std::vector<std::uint64_t> montgomery(input.size());
  for (std::size_t i{}; i < input.size(); ++i) {
    montgomery[i] = scalar_padic::to_montgomery(input[i]);
  }

  std::vector<std::uint64_t> result(input.size());
  ntt.compute_forward(result.data(), montgomery.data());
  ntt.compute_inverse(result.data());
  expect_mod_equal(result, input);
}

TEST(InverseFusion, ScalarGenericRoundTrip) {
  using kernel_type = scalar_kernel<1, scalar_m>;
  const sventt::NTT<kernel_type> ntt{true, true, false};
  const std::vector<std::uint64_t> input{random_vector(scalar_m, 1)};

  std::vector<std::uint64_t> spectrum(scalar_m), result(scalar_m);
  ntt.compute_forward(spectrum.data(), input.data());
  ntt.compute_inverse(result.data(), spectrum.data());
  expect_mod_equal(result, input);

  std::vector<std::uint64_t> in_place{input};
  ntt.compute_forward(in_place.data());
  ntt.compute_inverse(in_place.data());
  expect_mod_equal(in_place, input);
}

TEST(InverseFusion, ScalarGenericMontgomeryRoundTrip) {
  using kernel_type = scalar_kernel<1, scalar_montgomery_factor>;
  const sventt::NTT<kernel_type> ntt{true, true, false};
  const std::vector<std::uint64_t> input{random_vector(scalar_m, 2)};

  std::vector<std::uint64_t> montgomery(scalar_m);
  for (std::size_t i{}; i < input.size(); ++i) {
    montgomery[i] = scalar_padic::to_montgomery(input[i]);
  }

  std::vector<std::uint64_t> spectrum(scalar_m), result(scalar_m);
  ntt.compute_forward(spectrum.data(), montgomery.data());
  ntt.compute_inverse(result.data(), spectrum.data());
  expect_mod_equal(result, input);
}

TEST(InverseFusion, ScalarGenericSeparateTwiddleFalse) {
  using kernel_type = scalar_kernel_no_separate_twiddle<1, scalar_m>;
  const sventt::NTT<kernel_type> ntt{true, true, false};
  const std::vector<std::uint64_t> input{random_vector(scalar_m, 14)};
  std::vector<std::uint64_t> spectrum(scalar_m), result(scalar_m);
  ntt.compute_forward(spectrum.data(), input.data());
  ntt.compute_inverse(result.data(), spectrum.data());
  expect_mod_equal(result, input);
}

TEST(InverseFusion, ScalarRadixRepresentation) {
  constexpr std::uint64_t radix_two_factor{
      modulus_type::multiply(std::uint64_t{4}, scalar_padic::to_montgomery(1))};
  using radix_two_kernel = sventt::IterativeNTT<
      modulus_type, std::uint64_t{4},
      sventt::RadixTwoScalarLayer<scalar_padic, std::uint64_t{4},
                                  std::uint64_t{4}>,
      sventt::RadixTwoScalarLayer<scalar_padic, std::uint64_t{4},
                                  std::uint64_t{2}, radix_two_factor>>;
  check_scalar_montgomery_round_trip<radix_two_kernel>(15);

  constexpr std::uint64_t radix_four_factor{modulus_type::multiply(
      std::uint64_t{16}, scalar_padic::to_montgomery(1))};
  using radix_four_kernel = sventt::IterativeNTT<
      modulus_type, std::uint64_t{16},
      sventt::RadixFourScalarLayer<scalar_padic, std::uint64_t{16},
                                   std::uint64_t{16}>,
      sventt::RadixFourScalarLayer<scalar_padic, std::uint64_t{16},
                                   std::uint64_t{4}, radix_four_factor>>;
  check_scalar_montgomery_round_trip<radix_four_kernel>(16);

  constexpr std::uint64_t radix_eight_factor{modulus_type::multiply(
      std::uint64_t{64}, scalar_padic::to_montgomery(1))};
  using radix_eight_kernel = sventt::IterativeNTT<
      modulus_type, std::uint64_t{64},
      sventt::RadixEightScalarLayer<scalar_padic, std::uint64_t{64},
                                    std::uint64_t{64}>,
      sventt::RadixEightScalarLayer<scalar_padic, std::uint64_t{64},
                                    std::uint64_t{8}, radix_eight_factor>>;
  check_scalar_montgomery_round_trip<radix_eight_kernel>(17);
}

TEST(InverseFusion, ScalarConvolutionRepresentation) {
  const std::vector<std::uint64_t> a{random_vector(scalar_m, 3)};
  const std::vector<std::uint64_t> b{random_vector(scalar_m, 4)};
  const std::vector<std::uint64_t> expected{cyclic_convolution(a, b)};

  {
    using kernel_type = scalar_kernel<1, scalar_m>;
    const sventt::NTT<kernel_type> ntt{true, true, false};
    std::vector<std::uint64_t> fa{a}, fb{b};
    ntt.compute_forward(fa.data());
    ntt.compute_forward(fb.data());
    for (std::size_t i{}; i < scalar_m; ++i) {
      fa[i] = modulus_type::reduce(fa[i]);
      fb[i] = modulus_type::reduce(fb[i]);
      fa[i] = modulus_type::reduce(scalar_fixed_point::multiply(fa[i], fb[i]));
    }
    ntt.compute_inverse(fa.data());
    expect_mod_equal(fa, expected);
  }

  {
    using kernel_type = scalar_kernel<1, scalar_normal_product_factor>;
    const sventt::NTT<kernel_type> ntt{true, true, false};
    std::vector<std::uint64_t> fa{a}, fb{b};
    ntt.compute_forward(fa.data());
    ntt.compute_forward(fb.data());
    for (std::size_t i{}; i < scalar_m; ++i) {
      fa[i] = modulus_type::reduce(fa[i]);
      fb[i] = modulus_type::reduce(fb[i]);
      fa[i] = modulus_type::reduce(scalar_padic::multiply(fa[i], fb[i]));
    }
    ntt.compute_inverse(fa.data());
    expect_mod_equal(fa, expected);
  }
}

#if defined(__AVX2__)

using avx2_padic = sventt::PAdic64AVX2<modulus_type>;
using avx2_padic_friendly = sventt::MontgomeryFriendlyPAdic64AVX2<modulus_type>;
using avx2_padic_interleave =
    sventt::MontgomeryFriendlyPAdicInterleave64AVX2<modulus_type>;
using avx2_fixed_point = sventt::FixedPoint64AVX2<modulus_type>;

constexpr std::uint64_t avx2_m{std::uint64_t{1} << 11};
constexpr std::uint64_t avx2_column_m{std::uint64_t{1} << 6};

template <class modmul_type, std::uint64_t inner_factor>
using avx2_column_kernel = sventt::IterativeNTT<
    modulus_type, avx2_column_m,
    sventt::RadixEightAVX2Layer<modmul_type, avx2_column_m, avx2_column_m>,
    sventt::RadixEightAVX2Layer<modmul_type, avx2_column_m, std::uint64_t{8},
                                inner_factor>>;

template <class modmul_type>
using avx2_row_kernel =
    sventt::IterativeNTT<modulus_type, std::uint64_t{32},
                         sventt::RadixEightAVX2Layer<
                             modmul_type, std::uint64_t{32}, std::uint64_t{32}>,
                         sventt::RadixFourAVX2Layer<
                             modmul_type, std::uint64_t{32}, std::uint64_t{4}>>;

template <class modmul_type, std::uint64_t generic_factor>
using avx2_generic_kernel = sventt::RecursiveNTT<
    modulus_type, avx2_m,
    sventt::GenericAVX2Layer<
        modmul_type, avx2_m, avx2_column_kernel<modmul_type, 1>, 8, 2,
        sventt::TransposeParallelAVX2InRegister<8, 8>, false, generic_factor>,
    avx2_row_kernel<modmul_type>, true>;

template <class modmul_type, std::uint64_t generic_factor>
using avx2_blocked_kernel = sventt::RecursiveNTT<
    modulus_type, avx2_m,
    sventt::BlockedGenericAVX2Layer<
        modmul_type, avx2_m, avx2_column_kernel<modmul_type, 1>, 8, 2, 16,
        sventt::TransposeAVX2InRegister<8, 8>, generic_factor>,
    avx2_row_kernel<modmul_type>, true>;

template <class modmul_type, std::uint64_t generic_factor>
using avx2_generic_kernel_no_separate_twiddle = sventt::RecursiveNTT<
    modulus_type, avx2_m,
    sventt::GenericAVX2Layer<
        modmul_type, avx2_m, avx2_column_kernel<modmul_type, 1>, 8, 2,
        sventt::TransposeParallelAVX2InRegister<8, 8>, false, generic_factor>,
    avx2_row_kernel<modmul_type>, false>;

template <class kernel_type>
void check_avx2_montgomery_round_trip(const std::uint64_t seed) {
  constexpr std::uint64_t m{kernel_type::get_m()};
  const sventt::NTT<kernel_type> ntt{true, true, false};
  const std::vector<std::uint64_t> input{random_vector(m, seed)};
  std::vector<std::uint64_t> montgomery(m);
  for (std::size_t i{}; i < m; i += 4) {
    sventt::avx2::store(&montgomery[i], avx2_padic_friendly::to_montgomery(
                                            sventt::avx2::load(&input[i])));
  }

  std::vector<std::uint64_t> spectrum(m), result(m);
  ntt.compute_forward(spectrum.data(), montgomery.data());
  ntt.compute_inverse(result.data(), spectrum.data());
  expect_mod_equal(result, input);
}

template <class kernel_type>
void check_generic_round_trip(const std::uint64_t seed) {
  const sventt::NTT<kernel_type> ntt{true, true, false};
  const std::vector<std::uint64_t> input{random_vector(avx2_m, seed)};

  std::vector<std::uint64_t> spectrum(avx2_m), result(avx2_m);
  ntt.compute_forward(spectrum.data(), input.data());
  ntt.compute_inverse(result.data(), spectrum.data());
  expect_mod_equal(result, input);

  std::vector<std::uint64_t> in_place{input};
  ntt.compute_forward(in_place.data());
  ntt.compute_inverse(in_place.data());
  expect_mod_equal(in_place, input);
}

TEST(InverseFusion, AVX2GenericRoundTrip) {
  check_generic_round_trip<avx2_generic_kernel<avx2_padic, avx2_m>>(5);
  check_generic_round_trip<avx2_generic_kernel<avx2_padic_friendly, avx2_m>>(6);
  check_generic_round_trip<avx2_generic_kernel<avx2_fixed_point, avx2_m>>(7);
}

TEST(InverseFusion, AVX2BlockedRoundTrip) {
  check_generic_round_trip<avx2_blocked_kernel<avx2_padic, avx2_m>>(8);
  check_generic_round_trip<avx2_blocked_kernel<avx2_padic_friendly, avx2_m>>(9);
  check_generic_round_trip<avx2_blocked_kernel<avx2_fixed_point, avx2_m>>(10);
}

TEST(InverseFusion, AVX2GenericSeparateTwiddleFalse) {
  check_generic_round_trip<
      avx2_generic_kernel_no_separate_twiddle<avx2_padic_friendly, avx2_m>>(18);
}

TEST(InverseFusion, AVX2RadixRepresentation) {
  constexpr std::uint64_t radix_two_factor{modulus_type::multiply(
      std::uint64_t{16}, avx2_padic_friendly::to_montgomery(1))};
  using radix_two_kernel = sventt::IterativeNTT<
      modulus_type, std::uint64_t{16},
      sventt::RadixTwoAVX2Layer<avx2_padic_friendly, std::uint64_t{16},
                                std::uint64_t{16}>,
      sventt::RadixTwoAVX2Layer<avx2_padic_friendly, std::uint64_t{16},
                                std::uint64_t{8}>,
      sventt::RadixTwoAVX2Layer<avx2_padic_friendly, std::uint64_t{16},
                                std::uint64_t{4}>,
      sventt::RadixTwoAVX2Layer<avx2_padic_friendly, std::uint64_t{16},
                                std::uint64_t{2}, radix_two_factor>>;
  check_avx2_montgomery_round_trip<radix_two_kernel>(19);

  constexpr std::uint64_t radix_four_factor{modulus_type::multiply(
      std::uint64_t{16}, avx2_padic_friendly::to_montgomery(1))};
  using radix_four_kernel = sventt::IterativeNTT<
      modulus_type, std::uint64_t{16},
      sventt::RadixFourAVX2Layer<avx2_padic_friendly, std::uint64_t{16},
                                 std::uint64_t{16}>,
      sventt::RadixFourAVX2Layer<avx2_padic_friendly, std::uint64_t{16},
                                 std::uint64_t{4}, radix_four_factor>>;
  check_avx2_montgomery_round_trip<radix_four_kernel>(20);

  constexpr std::uint64_t radix_eight_factor{modulus_type::multiply(
      std::uint64_t{64}, avx2_padic_friendly::to_montgomery(1))};
  using radix_eight_kernel = sventt::IterativeNTT<
      modulus_type, std::uint64_t{64},
      sventt::RadixEightAVX2Layer<avx2_padic_friendly, std::uint64_t{64},
                                  std::uint64_t{64}>,
      sventt::RadixEightAVX2Layer<avx2_padic_friendly, std::uint64_t{64},
                                  std::uint64_t{8}, radix_eight_factor>>;
  check_avx2_montgomery_round_trip<radix_eight_kernel>(21);
}

template <class modmul_type>
void check_to_from_montgomery(const std::vector<std::uint64_t> &values) {
  const std::size_t padded{(values.size() + 3) / 4 * 4};
  std::vector<std::uint64_t> input(padded), montgomery(padded),
      round_trip(padded);
  std::copy(values.begin(), values.end(), input.begin());

  for (std::size_t i{}; i < padded; i += 4) {
    const __m256i v{sventt::avx2::load(&input[i])};
    const __m256i m{modmul_type::to_montgomery(v)};
    sventt::avx2::store(&montgomery[i], m);
    sventt::avx2::store(&round_trip[i], modmul_type::from_montgomery(m));
  }

  for (std::size_t i{}; i < values.size(); ++i) {
    EXPECT_EQ(montgomery[i], modmul_type::to_montgomery(values[i]))
        << "i = " << i;
    EXPECT_EQ(round_trip[i] % modulus_value, values[i]) << "i = " << i;
  }
}

TEST(InverseFusion, AVX2RepresentationConversion) {
  std::vector<std::uint64_t> values{0, 1, 2, modulus_value - 1};
  const std::vector<std::uint64_t> random{random_vector(32, 11)};
  values.insert(values.end(), random.begin(), random.end());

  check_to_from_montgomery<avx2_padic>(values);
  check_to_from_montgomery<avx2_padic_friendly>(values);
  check_to_from_montgomery<avx2_padic_interleave>(values);
  check_to_from_montgomery<avx2_fixed_point>(values);
}

template <class kernel_type>
void check_convolution(const std::vector<std::uint64_t> &a,
                       const std::vector<std::uint64_t> &b,
                       const std::vector<std::uint64_t> &expected) {
  const sventt::NTT<kernel_type> ntt{true, true, false};
  std::vector<std::uint64_t> fa{a}, fb{b};
  ntt.compute_forward(fa.data());
  ntt.compute_forward(fb.data());
  for (std::size_t i{}; i < fa.size(); i += 4) {
    const __m256i va{sventt::avx2::load(&fa[i])};
    const __m256i vb{sventt::avx2::load(&fb[i])};
    sventt::avx2::store(&fa[i],
                        avx2_padic_friendly::multiply_normalize(va, vb));
  }
  ntt.compute_inverse(fa.data());
  expect_mod_equal(fa, expected);
}

TEST(InverseFusion, AVX2Convolution) {
  const std::vector<std::uint64_t> a{random_vector(avx2_m, 12)};
  const std::vector<std::uint64_t> b{random_vector(avx2_m, 13)};
  const std::vector<std::uint64_t> expected{cyclic_convolution(a, b)};

  constexpr std::uint64_t normal_product_factor{
      modulus_type::multiply(avx2_m, avx2_padic_friendly::from_montgomery(1))};
  check_convolution<
      avx2_generic_kernel<avx2_padic_friendly, normal_product_factor>>(
      a, b, expected);
  check_convolution<
      avx2_blocked_kernel<avx2_padic_friendly, normal_product_factor>>(
      a, b, expected);

  constexpr std::uint64_t montgomery_factor{
      modulus_type::multiply(avx2_m, avx2_padic_friendly::to_montgomery(1))};
  const sventt::NTT<avx2_generic_kernel<avx2_padic_friendly, montgomery_factor>>
      ntt{true, true, false};
  const std::size_t padded{(avx2_m + 3) / 4 * 4};
  std::vector<std::uint64_t> fa(padded), fb(padded);
  std::copy(a.begin(), a.end(), fa.begin());
  std::copy(b.begin(), b.end(), fb.begin());
  for (std::size_t i{}; i < padded; i += 4) {
    sventt::avx2::store(
        &fa[i], avx2_padic_friendly::to_montgomery(sventt::avx2::load(&fa[i])));
    sventt::avx2::store(
        &fb[i], avx2_padic_friendly::to_montgomery(sventt::avx2::load(&fb[i])));
  }
  fa.resize(avx2_m);
  fb.resize(avx2_m);
  ntt.compute_forward(fa.data());
  ntt.compute_forward(fb.data());
  for (std::size_t i{}; i < avx2_m; i += 4) {
    sventt::avx2::store(
        &fa[i], avx2_padic_friendly::multiply_normalize(
                    sventt::avx2::load(&fa[i]), sventt::avx2::load(&fb[i])));
  }
  ntt.compute_inverse(fa.data());
  expect_mod_equal(fa, expected);
}

#endif

} // namespace

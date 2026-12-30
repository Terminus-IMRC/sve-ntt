// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2026 Yukimasa Sugizaki

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

#include <gtest/gtest.h>

#include <sventt/sventt.hpp>

#include "ntt-reference.hpp"

namespace {

constexpr std::uint64_t modulus_48{UINT64_C(0x0000'ffff'ffff'c001)};
constexpr std::uint64_t modulus_52{UINT64_C(0x000f'ffff'ffff'f001)};
using modulus_48_type = sventt::Modulus<modulus_48, 5>;
using modulus_52_type = sventt::Modulus<modulus_52, 19>;

template <class modulus_type, class modmul_type, std::uint64_t m>
using normalized_kernel = sventt::IterativeNTT<
    modulus_type, m, sventt::RadixFourAVX512Layer<modmul_type, m, m, 1, false>,
    sventt::RadixFourAVX512Layer<modmul_type, m, m / 4, 1, false>,
    sventt::RadixFourAVX512Layer<modmul_type, m, m / 16, 1, true>,
    sventt::RadixFourAVX512Layer<modmul_type, m, m / 64, m, true>>;

template <class modulus_type, class modmul_type, std::uint64_t m>
using convolution_kernel = sventt::IterativeNTT<
    modulus_type, m, sventt::RadixFourAVX512Layer<modmul_type, m, m, 1, false>,
    sventt::RadixFourAVX512Layer<modmul_type, m, m / 4, 1, false>,
    sventt::RadixFourAVX512Layer<modmul_type, m, m / 16, 1, true>,
    sventt::RadixFourAVX512Layer<
        modmul_type, m, m / 64,
        modulus_type::multiply(m, modmul_type::from_montgomery(UINT64_C(1))),
        true>>;

template <class packing_type, class modulus_type, class modmul_type>
void verify_ntt_io_and_convolution(const std::uint64_t seed) {
  using kernel_type = normalized_kernel<modulus_type, modmul_type, 256>;
  constexpr std::uint64_t m{kernel_type::get_m()};
  constexpr std::uint64_t N{modulus_type::get_modulus()};

  std::mt19937_64 rng{seed};
  std::vector<std::uint64_t> input(m), expected_forward(m), expected_inverse(m);
  for (std::uint64_t &value : input) {
    value = rng() % N;
  }

  const sventt::NTT<kernel_type> ntt{true, true, false};
  ntt.compute_forward(expected_forward.data(), input.data());
  ntt.compute_inverse(expected_inverse.data(), input.data());

  for (const std::uint64_t &value : expected_forward) {
    ASSERT_LT(value, N);
  }
  for (const std::uint64_t &value : expected_inverse) {
    ASSERT_LT(value, N);
  }

  const std::uint64_t packed_bytes{packing_type::packed_bytes(m)};
  std::vector<std::byte> packed_input(packed_bytes);
  packing_type::pack(packed_input.data(), input.data(), m);

  {
    std::vector<std::uint64_t> output(m, UINT64_C(0xdead'beef'dead'beef));
    sventt::packing::compute_forward_from_packed<packing_type>(
        ntt, output.data(), packed_input.data());
    EXPECT_EQ(output, expected_forward);
  }
  {
    std::vector<std::uint64_t> output(m, UINT64_C(0xdead'beef'dead'beef));
    sventt::packing::compute_inverse_from_packed<packing_type>(
        ntt, output.data(), packed_input.data());
    EXPECT_EQ(output, expected_inverse);
  }
  {
    std::vector<std::uint64_t> work(m);
    std::vector<std::byte> packed_output(packed_bytes);
    sventt::packing::compute_forward_to_packed<packing_type>(
        ntt, packed_output.data(), input.data(), work.data());
    std::vector<std::uint64_t> output(m);
    packing_type::unpack(output.data(), packed_output.data(), m);
    EXPECT_EQ(output, expected_forward);

    std::copy(input.begin(), input.end(), work.begin());
    sventt::packing::compute_forward_to_packed<packing_type>(
        ntt, packed_output.data(), work.data(), work.data());
    packing_type::unpack(output.data(), packed_output.data(), m);
    EXPECT_EQ(output, expected_forward);
  }
  {
    std::vector<std::uint64_t> work(m);
    std::vector<std::byte> packed_output(packed_bytes);
    sventt::packing::compute_inverse_to_packed<packing_type>(
        ntt, packed_output.data(), input.data(), work.data());
    std::vector<std::uint64_t> output(m);
    packing_type::unpack(output.data(), packed_output.data(), m);
    EXPECT_EQ(output, expected_inverse);

    std::copy(input.begin(), input.end(), work.begin());
    sventt::packing::compute_inverse_to_packed<packing_type>(
        ntt, packed_output.data(), work.data(), work.data());
    packing_type::unpack(output.data(), packed_output.data(), m);
    EXPECT_EQ(output, expected_inverse);
  }
  {
    std::vector<std::uint64_t> a(m), b(m), normal_product(m);
    for (std::uint64_t &value : a) {
      value = rng() % N;
    }
    for (std::uint64_t &value : b) {
      value = rng() % N;
    }

    using conv_kernel_type = convolution_kernel<modulus_type, modmul_type, m>;
    const sventt::NTT<conv_kernel_type> conv_ntt{true, true, false};
    normal_product = a;
    std::vector<std::uint64_t> fb{b};
    conv_ntt.compute_forward(normal_product.data());
    conv_ntt.compute_forward(fb.data());
    for (std::uint64_t i{}; i < m; i += sventt::avx512::cntd) {
      sventt::avx512::store(&normal_product[i],
                            modmul_type::multiply_normalize(
                                sventt::avx512::load(&normal_product[i]),
                                sventt::avx512::load(&fb[i])));
    }
    conv_ntt.compute_inverse(normal_product.data());

    const NTTReference reference{m, N, modulus_type::get_generator()};
    std::vector<std::uint64_t> ref_a(m), ref_b(m), ref_product(m);
    reference.compute_forward(ref_a.data(), a.data());
    reference.compute_forward(ref_b.data(), b.data());
    for (std::uint64_t i{}; i < m; ++i) {
      ref_product[i] = modulus_type::multiply(ref_a[i], ref_b[i]);
    }
    reference.compute_inverse(ref_product.data(), ref_product.data());

    std::vector<std::byte> packed_a(packed_bytes), packed_b(packed_bytes),
        packed_output(packed_bytes);
    packing_type::pack(packed_a.data(), a.data(), m);
    packing_type::pack(packed_b.data(), b.data(), m);

    std::vector<std::uint64_t> fa(m), fb_work(m);
    sventt::packing::convolution_packed<packing_type, modmul_type>(
        conv_ntt, packed_output.data(), packed_a.data(), packed_b.data(),
        fa.data(), fb_work.data());

    std::vector<std::uint64_t> output(m);
    packing_type::unpack(output.data(), packed_output.data(), m);
    EXPECT_EQ(output, normal_product);
    for (std::uint64_t i{}; i < m; ++i) {
      EXPECT_LT(output[i], N);
      EXPECT_EQ(output[i] % N, ref_product[i]) << "index " << i;
    }
  }
}

TEST(Packing56AVX512, NTTIOAndConvolution) {
  verify_ntt_io_and_convolution<sventt::Packing56AVX512, modulus_52_type,
                                sventt::PAdic64AVX512IFMA<modulus_52_type>>(
      1234);
}

TEST(Packing48AVX512, NTTIOAndConvolution) {
  verify_ntt_io_and_convolution<sventt::Packing48AVX512, modulus_48_type,
                                sventt::PAdic64AVX512IFMA<modulus_48_type>>(
      5678);
}

} // namespace

// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2026 Yukimasa Sugizaki

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <random>
#include <span>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>

#include <sventt/sventt.hpp>

#include "ntt-reference.hpp"

namespace {

constexpr std::uint64_t modulus_48{UINT64_C(0x0000'ffff'ffff'c001)};
constexpr std::uint64_t modulus_52{UINT64_C(0x000f'ffff'ffff'f001)};
using modulus_48_type =
    sventt::Modulus::Layer<sventt::Modulus::ModulusValue<modulus_48> +
                           sventt::Modulus::Generator<5>>;
using modulus_52_type =
    sventt::Modulus::Layer<sventt::Modulus::ModulusValue<modulus_52> +
                           sventt::Modulus::Generator<19>>;

template <class modmul_type, std::uint64_t m, std::uint64_t n,
          std::uint64_t inverse_factor = 1,
          sventt::TwiddleTableMode twiddle_mode =
              sventt::TwiddleTableMode::full,
          class column_packing_type = void, class twiddle_packing_type = void>
using radix_two_layer = sventt::RadixTwoAVX512::Layer<
    sventt::RadixTwoAVX512::ModularMultiplier<modmul_type> +
    sventt::RadixTwoAVX512::TransformLength<m> +
    sventt::RadixTwoAVX512::StageLength<n> +
    sventt::RadixTwoAVX512::InverseFactor<inverse_factor> +
    sventt::RadixTwoAVX512::TwiddleMode<twiddle_mode> +
    sventt::RadixTwoAVX512::ColumnPacking<column_packing_type> +
    sventt::RadixTwoAVX512::TwiddlePacking<twiddle_packing_type>>;

template <class modmul_type, std::uint64_t m, std::uint64_t n,
          std::uint64_t inverse_factor = 1,
          sventt::TwiddleTableMode twiddle_mode =
              sventt::TwiddleTableMode::full,
          class column_packing_type = void, class twiddle_packing_type = void>
using radix_four_layer = sventt::RadixFourAVX512::Layer<
    sventt::RadixFourAVX512::ModularMultiplier<modmul_type> +
    sventt::RadixFourAVX512::TransformLength<m> +
    sventt::RadixFourAVX512::StageLength<n> +
    sventt::RadixFourAVX512::InverseFactor<inverse_factor> +
    sventt::RadixFourAVX512::TwiddleMode<twiddle_mode> +
    sventt::RadixFourAVX512::ColumnPacking<column_packing_type> +
    sventt::RadixFourAVX512::TwiddlePacking<twiddle_packing_type>>;

template <class modmul_type, std::uint64_t m, std::uint64_t n,
          std::uint64_t inverse_factor = 1,
          sventt::TwiddleTableMode twiddle_mode =
              sventt::TwiddleTableMode::full,
          class column_packing_type = void, class twiddle_packing_type = void>
using radix_eight_layer = sventt::RadixEightAVX512::Layer<
    sventt::RadixEightAVX512::ModularMultiplier<modmul_type> +
    sventt::RadixEightAVX512::TransformLength<m> +
    sventt::RadixEightAVX512::StageLength<n> +
    sventt::RadixEightAVX512::InverseFactor<inverse_factor> +
    sventt::RadixEightAVX512::TwiddleMode<twiddle_mode> +
    sventt::RadixEightAVX512::ColumnPacking<column_packing_type> +
    sventt::RadixEightAVX512::TwiddlePacking<twiddle_packing_type>>;

template <class modmul_type, std::uint64_t m, std::uint64_t n,
          std::uint64_t inverse_factor = 1, class column_packing_type = void,
          class twiddle_packing_type = void>
using lazy_radix_two_layer = sventt::LazyRadixTwoAVX512::Layer<
    sventt::LazyRadixTwoAVX512::ModularMultiplier<modmul_type> +
    sventt::LazyRadixTwoAVX512::TransformLength<m> +
    sventt::LazyRadixTwoAVX512::StageLength<n> +
    sventt::LazyRadixTwoAVX512::InverseFactor<inverse_factor> +
    sventt::LazyRadixTwoAVX512::ColumnPacking<column_packing_type> +
    sventt::LazyRadixTwoAVX512::TwiddlePacking<twiddle_packing_type>>;

template <class modmul_type, std::uint64_t m, std::uint64_t n,
          std::uint64_t inverse_factor = 1, class column_packing_type = void,
          class twiddle_packing_type = void>
using lazy_radix_four_layer = sventt::LazyRadixFourAVX512::Layer<
    sventt::LazyRadixFourAVX512::ModularMultiplier<modmul_type> +
    sventt::LazyRadixFourAVX512::TransformLength<m> +
    sventt::LazyRadixFourAVX512::StageLength<n> +
    sventt::LazyRadixFourAVX512::InverseFactor<inverse_factor> +
    sventt::LazyRadixFourAVX512::ColumnPacking<column_packing_type> +
    sventt::LazyRadixFourAVX512::TwiddlePacking<twiddle_packing_type>>;

template <class modmul_type, std::uint64_t m, std::uint64_t n,
          std::uint64_t inverse_factor = 1, class column_packing_type = void,
          class twiddle_packing_type = void>
using lazy_radix_eight_layer = sventt::LazyRadixEightAVX512::Layer<
    sventt::LazyRadixEightAVX512::ModularMultiplier<modmul_type> +
    sventt::LazyRadixEightAVX512::TransformLength<m> +
    sventt::LazyRadixEightAVX512::StageLength<n> +
    sventt::LazyRadixEightAVX512::InverseFactor<inverse_factor> +
    sventt::LazyRadixEightAVX512::ColumnPacking<column_packing_type> +
    sventt::LazyRadixEightAVX512::TwiddlePacking<twiddle_packing_type>>;

template <class modulus_type, class modmul_type, std::uint64_t m>
using normalized_kernel = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type> +
    sventt::IterativeNTT::TransformLength<m> +
    sventt::IterativeNTT::Layers<
        radix_four_layer<modmul_type, m, m, 1,
                         sventt::TwiddleTableMode::multiplier_only>,
        radix_four_layer<modmul_type, m, m / 4, 1,
                         sventt::TwiddleTableMode::multiplier_only>,
        radix_four_layer<modmul_type, m, m / 16>,
        radix_four_layer<modmul_type, m, m / 64, m>>>;

template <class modulus_type, class modmul_type, std::uint64_t m>
using convolution_kernel = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type> +
    sventt::IterativeNTT::TransformLength<m> +
    sventt::IterativeNTT::Layers<
        radix_four_layer<modmul_type, m, m, 1,
                         sventt::TwiddleTableMode::multiplier_only>,
        radix_four_layer<modmul_type, m, m / 4, 1,
                         sventt::TwiddleTableMode::multiplier_only>,
        radix_four_layer<modmul_type, m, m / 16>,
        radix_four_layer<modmul_type, m, m / 64,
                         modulus_type::multiply(
                             m, modmul_type::from_montgomery(UINT64_C(1)))>>>;

template <class packing_type, class modulus_type, class modmul_type>
void verify_ntt_io_and_convolution(const std::uint64_t seed) {
  using kernel_type = normalized_kernel<modulus_type, modmul_type, 256>;
  constexpr std::uint64_t m{kernel_type::get_m()};
  constexpr std::uint64_t N{modulus_type::get_modulus()};

  std::default_random_engine rng{seed};
  std::uniform_int_distribution<std::uint64_t> dist{UINT64_C(0), N - 1};
  std::vector<std::uint64_t> input(m), expected_forward(m), expected_inverse(m);
  std::ranges::generate(input, [&rng, &dist] { return dist(rng); });

  const sventt::NTT<kernel_type> ntt{sventt::MemoryOption::normal};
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
    std::ranges::generate(a, [&rng, &dist] { return dist(rng); });
    std::ranges::generate(b, [&rng, &dist] { return dist(rng); });

    using conv_kernel_type = convolution_kernel<modulus_type, modmul_type, m>;
    const sventt::NTT<conv_kernel_type> conv_ntt{sventt::MemoryOption::normal};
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

template <class packing_type>
constexpr std::uint64_t packed_storage_bytes(const std::uint64_t count) {
  if constexpr (std::is_void_v<packing_type>) {
    return count * sizeof(std::uint64_t);
  } else {
    return packing_type::packed_bytes(count);
  }
}

template <class packing_type>
void pack_storage(std::byte *const dst, const std::uint64_t *const src,
                  const std::uint64_t count) {
  if constexpr (std::is_void_v<packing_type>) {
    std::ranges::copy(std::as_bytes(std::span{src, count}), dst);
  } else {
    packing_type::pack(dst, src, count);
  }
}

template <class packing_type>
void unpack_storage(std::uint64_t *const dst, const std::byte *const src,
                    const std::uint64_t count) {
  if constexpr (std::is_void_v<packing_type>) {
    std::ranges::copy(std::span{src, count * sizeof(std::uint64_t)},
                      std::as_writable_bytes(std::span{dst, count}).begin());
  } else {
    packing_type::unpack(dst, src, count);
  }
}

template <class modulus_type, class modmul_type, class column_packing_type,
          class twiddle_packing_type>
using packed_radix_two_kernel = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type> +
    sventt::IterativeNTT::TransformLength<64> +
    sventt::IterativeNTT::Layers<
        radix_two_layer<modmul_type, 64, 64, 1,
                        sventt::TwiddleTableMode::multiplier_only,
                        column_packing_type, twiddle_packing_type>,
        radix_two_layer<modmul_type, 64, 32, 1, sventt::TwiddleTableMode::full,
                        column_packing_type, twiddle_packing_type>,
        radix_two_layer<modmul_type, 64, 16, 1, sventt::TwiddleTableMode::full,
                        column_packing_type, twiddle_packing_type>,
        radix_two_layer<modmul_type, 64, 8, 1, sventt::TwiddleTableMode::full,
                        column_packing_type, twiddle_packing_type>,
        radix_two_layer<modmul_type, 64, 4, 1, sventt::TwiddleTableMode::full,
                        column_packing_type, twiddle_packing_type>,
        radix_two_layer<modmul_type, 64, 2, 64, sventt::TwiddleTableMode::full,
                        column_packing_type, twiddle_packing_type>>>;

template <class modulus_type, class modmul_type, class column_packing_type,
          class twiddle_packing_type>
using packed_radix_four_kernel = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type> +
    sventt::IterativeNTT::TransformLength<256> +
    sventt::IterativeNTT::Layers<
        radix_four_layer<modmul_type, 256, 256, 1,
                         sventt::TwiddleTableMode::multiplier_only,
                         column_packing_type, twiddle_packing_type>,
        radix_four_layer<modmul_type, 256, 64, 1,
                         sventt::TwiddleTableMode::multiplier_only,
                         column_packing_type, twiddle_packing_type>,
        radix_four_layer<modmul_type, 256, 16, 1,
                         sventt::TwiddleTableMode::full, column_packing_type,
                         twiddle_packing_type>,
        radix_four_layer<modmul_type, 256, 4, 256,
                         sventt::TwiddleTableMode::full, column_packing_type,
                         twiddle_packing_type>>>;

template <class modulus_type, class modmul_type, class column_packing_type,
          class twiddle_packing_type>
using packed_radix_eight_kernel = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type> +
    sventt::IterativeNTT::TransformLength<512> +
    sventt::IterativeNTT::Layers<
        radix_eight_layer<modmul_type, 512, 512, 1,
                          sventt::TwiddleTableMode::multiplier_only,
                          column_packing_type, twiddle_packing_type>,
        radix_eight_layer<modmul_type, 512, 64, 1,
                          sventt::TwiddleTableMode::full, column_packing_type,
                          twiddle_packing_type>,
        radix_eight_layer<modmul_type, 512, 8, 512,
                          sventt::TwiddleTableMode::full, column_packing_type,
                          twiddle_packing_type>>>;

template <class modulus_type, class modmul_type, class column_packing_type,
          class twiddle_packing_type>
using packed_lazy_radix_two_kernel = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type> +
    sventt::IterativeNTT::TransformLength<64> +
    sventt::IterativeNTT::Layers<
        lazy_radix_two_layer<modmul_type, 64, 64, 1, column_packing_type,
                             twiddle_packing_type>,
        lazy_radix_two_layer<modmul_type, 64, 32, 1, column_packing_type,
                             twiddle_packing_type>,
        lazy_radix_two_layer<modmul_type, 64, 16, 1, column_packing_type,
                             twiddle_packing_type>,
        lazy_radix_two_layer<modmul_type, 64, 8, 1, column_packing_type,
                             twiddle_packing_type>,
        lazy_radix_two_layer<modmul_type, 64, 4, 1, column_packing_type,
                             twiddle_packing_type>,
        lazy_radix_two_layer<modmul_type, 64, 2, 64, column_packing_type,
                             twiddle_packing_type>>>;

template <class modulus_type, class modmul_type, class column_packing_type,
          class twiddle_packing_type>
using packed_lazy_radix_four_kernel = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type> +
    sventt::IterativeNTT::TransformLength<256> +
    sventt::IterativeNTT::Layers<
        lazy_radix_four_layer<modmul_type, 256, 256, 1, column_packing_type,
                              twiddle_packing_type>,
        lazy_radix_four_layer<modmul_type, 256, 64, 1, column_packing_type,
                              twiddle_packing_type>,
        lazy_radix_four_layer<modmul_type, 256, 16, 1, column_packing_type,
                              twiddle_packing_type>,
        lazy_radix_four_layer<modmul_type, 256, 4, 256, column_packing_type,
                              twiddle_packing_type>>>;

template <class modulus_type, class modmul_type, class column_packing_type,
          class twiddle_packing_type>
using packed_lazy_radix_eight_kernel = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type> +
    sventt::IterativeNTT::TransformLength<512> +
    sventt::IterativeNTT::Layers<
        lazy_radix_eight_layer<modmul_type, 512, 512, 1, column_packing_type,
                               twiddle_packing_type>,
        lazy_radix_eight_layer<modmul_type, 512, 64, 1, column_packing_type,
                               twiddle_packing_type>,
        lazy_radix_eight_layer<modmul_type, 512, 8, 512, column_packing_type,
                               twiddle_packing_type>>>;

template <class plain_kernel_type, class packed_kernel_type,
          class column_packing_type>
void verify_packed_layers(const std::uint64_t seed) {
  using modulus_type = typename packed_kernel_type::modulus_type;
  constexpr std::uint64_t m{packed_kernel_type::get_m()};
  constexpr std::uint64_t N{modulus_type::get_modulus()};

  std::default_random_engine rng{seed};
  std::uniform_int_distribution<std::uint64_t> dist{UINT64_C(0), N - 1};
  std::vector<std::uint64_t> input(m), expected_forward(m), expected_inverse(m);
  std::ranges::generate(input, [&rng, &dist] { return dist(rng); });

  const sventt::NTT<plain_kernel_type> plain_ntt{sventt::MemoryOption::normal};
  plain_ntt.compute_forward(expected_forward.data(), input.data());
  plain_ntt.compute_inverse(expected_inverse.data(), input.data());

  const sventt::NTT<packed_kernel_type> ntt{sventt::MemoryOption::normal};

  std::vector<std::byte> packed_input(
      packed_storage_bytes<column_packing_type>(m));
  pack_storage<column_packing_type>(packed_input.data(), input.data(), m);

  std::vector<std::byte> packed_output(
      packed_storage_bytes<column_packing_type>(m));
  ntt.compute_forward(
      reinterpret_cast<std::uint64_t *>(packed_output.data()),
      reinterpret_cast<const std::uint64_t *>(packed_input.data()));

  std::vector<std::uint64_t> output(m);
  unpack_storage<column_packing_type>(output.data(), packed_output.data(), m);
  EXPECT_EQ(output, expected_forward);

  ntt.compute_inverse(
      reinterpret_cast<std::uint64_t *>(packed_output.data()),
      reinterpret_cast<const std::uint64_t *>(packed_input.data()));
  unpack_storage<column_packing_type>(output.data(), packed_output.data(), m);
  EXPECT_EQ(output, expected_inverse);

  std::vector<std::byte> inplace_input{packed_input};
  ntt.compute_forward(reinterpret_cast<std::uint64_t *>(inplace_input.data()));
  unpack_storage<column_packing_type>(output.data(), inplace_input.data(), m);
  EXPECT_EQ(output, expected_forward);

  inplace_input = packed_input;
  ntt.compute_inverse(reinterpret_cast<std::uint64_t *>(inplace_input.data()));
  unpack_storage<column_packing_type>(output.data(), inplace_input.data(), m);
  EXPECT_EQ(output, expected_inverse);
}

template <class modulus_type, class modmul_type, class column_packing_type,
          class twiddle_packing_type>
void verify_packed_radix_two_layers(const std::uint64_t seed) {
  verify_packed_layers<
      packed_radix_two_kernel<modulus_type, modmul_type, void, void>,
      packed_radix_two_kernel<modulus_type, modmul_type, column_packing_type,
                              twiddle_packing_type>,
      column_packing_type>(seed);
}

template <class modulus_type, class modmul_type, class column_packing_type,
          class twiddle_packing_type>
void verify_packed_radix_four_layers(const std::uint64_t seed) {
  verify_packed_layers<
      packed_radix_four_kernel<modulus_type, modmul_type, void, void>,
      packed_radix_four_kernel<modulus_type, modmul_type, column_packing_type,
                               twiddle_packing_type>,
      column_packing_type>(seed);
}

template <class modulus_type, class modmul_type, class column_packing_type,
          class twiddle_packing_type>
void verify_packed_radix_eight_layers(const std::uint64_t seed) {
  verify_packed_layers<
      packed_radix_eight_kernel<modulus_type, modmul_type, void, void>,
      packed_radix_eight_kernel<modulus_type, modmul_type, column_packing_type,
                                twiddle_packing_type>,
      column_packing_type>(seed);
}

template <class modulus_type, class modmul_type, class column_packing_type,
          class twiddle_packing_type>
void verify_packed_lazy_radix_two_layers(const std::uint64_t seed) {
  verify_packed_layers<
      packed_lazy_radix_two_kernel<modulus_type, modmul_type, void, void>,
      packed_lazy_radix_two_kernel<modulus_type, modmul_type,
                                   column_packing_type, twiddle_packing_type>,
      column_packing_type>(seed);
}

template <class modulus_type, class modmul_type, class column_packing_type,
          class twiddle_packing_type>
void verify_packed_lazy_radix_four_layers(const std::uint64_t seed) {
  verify_packed_layers<
      packed_lazy_radix_four_kernel<modulus_type, modmul_type, void, void>,
      packed_lazy_radix_four_kernel<modulus_type, modmul_type,
                                    column_packing_type, twiddle_packing_type>,
      column_packing_type>(seed);
}

template <class modulus_type, class modmul_type, class column_packing_type,
          class twiddle_packing_type>
void verify_packed_lazy_radix_eight_layers(const std::uint64_t seed) {
  verify_packed_layers<
      packed_lazy_radix_eight_kernel<modulus_type, modmul_type, void, void>,
      packed_lazy_radix_eight_kernel<modulus_type, modmul_type,
                                     column_packing_type, twiddle_packing_type>,
      column_packing_type>(seed);
}

TEST(Packing56AVX512, PackedRadixFourDataOnly) {
  verify_packed_radix_four_layers<modulus_52_type,
                                  sventt::PAdic64AVX512IFMA<modulus_52_type>,
                                  sventt::Packing56AVX512, void>(901);
}

TEST(Packing56AVX512, PackedRadixFourTwiddleOnly) {
  verify_packed_radix_four_layers<modulus_52_type,
                                  sventt::PAdic64AVX512IFMA<modulus_52_type>,
                                  void, sventt::Packing56AVX512>(902);
}

TEST(Packing56AVX512, PackedRadixFourBoth) {
  verify_packed_radix_four_layers<
      modulus_52_type, sventt::PAdic64AVX512IFMA<modulus_52_type>,
      sventt::Packing56AVX512, sventt::Packing56AVX512>(903);
}

TEST(Packing48AVX512, PackedRadixFourDataOnly) {
  verify_packed_radix_four_layers<modulus_48_type,
                                  sventt::PAdic64AVX512IFMA<modulus_48_type>,
                                  sventt::Packing48AVX512, void>(904);
}

TEST(Packing56AVX512, PackedRadixFourData48Twiddle56) {
  verify_packed_radix_four_layers<
      modulus_48_type, sventt::PAdic64AVX512IFMA<modulus_48_type>,
      sventt::Packing48AVX512, sventt::Packing56AVX512>(905);
}

TEST(Packing56AVX512, PackedLazyRadixFourBoth) {
  verify_packed_lazy_radix_four_layers<
      modulus_52_type,
      sventt::LazyPAdic64AVX512IFMA::Layer<
          sventt::LazyPAdic64AVX512IFMA::ModulusType<modulus_52_type>>,
      sventt::Packing56AVX512, sventt::Packing56AVX512>(906);
}

TEST(Packing56AVX512, PackedRadixTwoDataOnly) {
  verify_packed_radix_two_layers<modulus_52_type,
                                 sventt::PAdic64AVX512IFMA<modulus_52_type>,
                                 sventt::Packing56AVX512, void>(911);
}

TEST(Packing56AVX512, PackedRadixTwoTwiddleOnly) {
  verify_packed_radix_two_layers<modulus_52_type,
                                 sventt::PAdic64AVX512IFMA<modulus_52_type>,
                                 void, sventt::Packing56AVX512>(912);
}

TEST(Packing56AVX512, PackedRadixTwoBoth) {
  verify_packed_radix_two_layers<
      modulus_52_type, sventt::PAdic64AVX512IFMA<modulus_52_type>,
      sventt::Packing56AVX512, sventt::Packing56AVX512>(913);
}

TEST(Packing48AVX512, PackedRadixTwoDataOnly) {
  verify_packed_radix_two_layers<modulus_48_type,
                                 sventt::PAdic64AVX512IFMA<modulus_48_type>,
                                 sventt::Packing48AVX512, void>(914);
}

TEST(Packing56AVX512, PackedRadixTwoData48Twiddle56) {
  verify_packed_radix_two_layers<
      modulus_48_type, sventt::PAdic64AVX512IFMA<modulus_48_type>,
      sventt::Packing48AVX512, sventt::Packing56AVX512>(915);
}

TEST(Packing56AVX512, PackedLazyRadixTwoBoth) {
  verify_packed_lazy_radix_two_layers<
      modulus_52_type,
      sventt::LazyPAdic64AVX512IFMA::Layer<
          sventt::LazyPAdic64AVX512IFMA::ModulusType<modulus_52_type>>,
      sventt::Packing56AVX512, sventt::Packing56AVX512>(916);
}

TEST(Packing56AVX512, PackedRadixEightDataOnly) {
  verify_packed_radix_eight_layers<modulus_52_type,
                                   sventt::PAdic64AVX512IFMA<modulus_52_type>,
                                   sventt::Packing56AVX512, void>(921);
}

TEST(Packing56AVX512, PackedRadixEightTwiddleOnly) {
  verify_packed_radix_eight_layers<modulus_52_type,
                                   sventt::PAdic64AVX512IFMA<modulus_52_type>,
                                   void, sventt::Packing56AVX512>(922);
}

TEST(Packing56AVX512, PackedRadixEightBoth) {
  verify_packed_radix_eight_layers<
      modulus_52_type, sventt::PAdic64AVX512IFMA<modulus_52_type>,
      sventt::Packing56AVX512, sventt::Packing56AVX512>(923);
}

TEST(Packing48AVX512, PackedRadixEightDataOnly) {
  verify_packed_radix_eight_layers<modulus_48_type,
                                   sventt::PAdic64AVX512IFMA<modulus_48_type>,
                                   sventt::Packing48AVX512, void>(924);
}

TEST(Packing56AVX512, PackedRadixEightData48Twiddle56) {
  verify_packed_radix_eight_layers<
      modulus_48_type, sventt::PAdic64AVX512IFMA<modulus_48_type>,
      sventt::Packing48AVX512, sventt::Packing56AVX512>(925);
}

TEST(Packing56AVX512, PackedLazyRadixEightBoth) {
  verify_packed_lazy_radix_eight_layers<
      modulus_52_type,
      sventt::LazyPAdic64AVX512IFMA::Layer<
          sventt::LazyPAdic64AVX512IFMA::ModulusType<modulus_52_type>>,
      sventt::Packing56AVX512, sventt::Packing56AVX512>(926);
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

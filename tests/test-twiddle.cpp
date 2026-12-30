// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2025 Yukimasa Sugizaki

#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include <sventt/sventt.hpp>

#include "ntt-reference.hpp"

namespace {

using modulus_type =
    sventt::Modulus<UINT64_C(0x3a00'0000'0000'0001), UINT64_C(3)>;
constexpr std::uint64_t N{modulus_type::get_modulus()};

using scalar_padic_type = sventt::PAdic64Scalar<modulus_type>;
using scalar_fixed_type = sventt::FixedPoint64Scalar<modulus_type>;

#ifdef __AVX2__
template <class modmul_type, std::uint64_t M>
using InnerColumn128 = sventt::IterativeNTT<
    modulus_type, UINT64_C(128),
    sventt::RadixEightAVX2Layer<modmul_type, UINT64_C(128), UINT64_C(128)>,
    sventt::RadixFourAVX2Layer<modmul_type, UINT64_C(128), UINT64_C(16)>,
    sventt::RadixFourAVX2Layer<modmul_type, UINT64_C(128), UINT64_C(4), M>>;

template <class modmul_type>
using Row16AVX2 = sventt::IterativeNTT<
    modulus_type, UINT64_C(16),
    sventt::RadixFourAVX2Layer<modmul_type, UINT64_C(16), UINT64_C(16)>,
    sventt::RadixFourAVX2Layer<modmul_type, UINT64_C(16), UINT64_C(4)>>;

template <class modmul_type>
using Row64AVX2 = sventt::IterativeNTT<
    modulus_type, UINT64_C(64),
    sventt::RadixEightAVX2Layer<modmul_type, UINT64_C(64), UINT64_C(64)>,
    sventt::RadixEightAVX2Layer<modmul_type, UINT64_C(64), UINT64_C(8)>>;
#endif

#endif

template <std::uint64_t M>
using ScalarInnerColumn128 =
    sventt::IterativeNTT<modulus_type, UINT64_C(128),
                         sventt::RadixEightScalarLayer<
                             scalar_padic_type, UINT64_C(128), UINT64_C(128)>,
                         sventt::RadixFourScalarLayer<
                             scalar_fixed_type, UINT64_C(128), UINT64_C(16)>,
                         sventt::RadixFourScalarLayer<
                             scalar_padic_type, UINT64_C(128), UINT64_C(4), M>>;

using ScalarRow16 = sventt::IterativeNTT<
    modulus_type, UINT64_C(16),
    sventt::RadixFourScalarLayer<scalar_fixed_type, UINT64_C(16), UINT64_C(16)>,
    sventt::RadixFourScalarLayer<scalar_padic_type, UINT64_C(16), UINT64_C(4)>>;

template <class kernel_type> void verify_kernel(const char *const name) {
  using ntt_type = sventt::NTT<kernel_type>;
  constexpr std::uint64_t m{kernel_type::get_m()};

  std::vector<std::uint64_t> src(m), dst(m), reference(m);
  for (std::uint64_t i{}; i < m; ++i) {
    src[i] = (i * UINT64_C(0x9e37'79b9'7f4a'7c15) + 12345) % N;
  }

  const NTTReference ntt_ref{m, N, modulus_type::get_generator()};
  ntt_ref.compute_forward(reference.data(), src.data());

  const ntt_type ntt{true, true, false};
  ntt.compute_forward(dst.data(), src.data());
  for (std::uint64_t i{}; i < m; ++i) {
    ASSERT_EQ(dst[i] % N, reference[i]) << name << " forward index " << i;
  }

  ntt_ref.compute_inverse(reference.data(), src.data());
  ntt.compute_inverse(dst.data(), src.data());
  for (std::uint64_t i{}; i < m; ++i) {
    ASSERT_EQ(dst[i] % N, reference[i]) << name << " inverse index " << i;
  }
}

template <class modmul_type, sventt::TwiddleTableMode mode>
using ScalarKernel = sventt::RecursiveNTT<
    modulus_type, UINT64_C(1) << 11,
    sventt::GenericScalarLayer<modmul_type, UINT64_C(1) << 11,
                               ScalarInnerColumn128<UINT64_C(1) << 11>, 1,
                               false, mode>,
    ScalarRow16, true>;

template <class modmul_type, sventt::TwiddleTableMode mode, bool fuse>
using ScalarOuterInverseKernel = sventt::RecursiveNTT<
    modulus_type, UINT64_C(1) << 11,
    sventt::GenericScalarLayer<modmul_type, UINT64_C(1) << 11,
                               ScalarInnerColumn128<UINT64_C(1)>,
                               UINT64_C(1) << 11, fuse, mode>,
    ScalarRow16, false>;

#ifdef __AVX2__
using avx2_friendly_type = sventt::MontgomeryFriendlyPAdic64AVX2<modulus_type>;
using avx2_padic_type = sventt::PAdic64AVX2<modulus_type>;
using avx2_fixed_type = sventt::FixedPoint64AVX2<modulus_type>;

template <class modmul_type, sventt::TwiddleTableMode mode>
using AVX2Kernel = sventt::RecursiveNTT<
    modulus_type, UINT64_C(1) << 11,
    sventt::GenericAVX2Layer<modmul_type, UINT64_C(1) << 11,
                             InnerColumn128<modmul_type, UINT64_C(1) << 11>, 8,
                             2, sventt::TransposeParallelAVX2InRegister<8, 4>,
                             false, 1, false, mode>,
    Row16AVX2<modmul_type>, true>;

template <class modmul_type, sventt::TwiddleTableMode mode, bool fuse>
using AVX2OuterInverseKernel = sventt::RecursiveNTT<
    modulus_type, UINT64_C(1) << 11,
    sventt::GenericAVX2Layer<modmul_type, UINT64_C(1) << 11,
                             InnerColumn128<modmul_type, UINT64_C(1)>, 8, 2,
                             sventt::TransposeParallelAVX2InRegister<8, 4>,
                             false, UINT64_C(1) << 11, fuse, mode>,
    Row16AVX2<modmul_type>, false>;

template <class modmul_type, sventt::TwiddleTableMode mode>
using BlockedAVX2Kernel = sventt::RecursiveNTT<
    modulus_type, UINT64_C(1) << 13,
    sventt::BlockedGenericAVX2Layer<
        modmul_type, UINT64_C(1) << 13,
        InnerColumn128<modmul_type, UINT64_C(1) << 13>, 8, 2, 64,
        sventt::TransposeAVX2InRegister<8, 64>, 1, false, mode>,
    Row64AVX2<modmul_type>, true>;

template <class modmul_type, sventt::TwiddleTableMode mode>
using BlockedOuterInverseKernel = sventt::RecursiveNTT<
    modulus_type, UINT64_C(1) << 13,
    sventt::BlockedGenericAVX2Layer<
        modmul_type, UINT64_C(1) << 13,
        InnerColumn128<modmul_type, UINT64_C(1)>, 8, 2, 64,
        sventt::TransposeAVX2InRegister<8, 64>, UINT64_C(1) << 13, false, mode>,
    Row64AVX2<modmul_type>, false>;

template <class modmul_type, bool store_multiplier>
using AVX2RadixKernel = sventt::IterativeNTT<
    modulus_type, UINT64_C(2048),
    sventt::RadixEightAVX2Layer<modmul_type, UINT64_C(2048), UINT64_C(2048),
                                UINT64_C(1), true, store_multiplier>,
    sventt::RadixFourAVX2Layer<modmul_type, UINT64_C(2048), UINT64_C(256),
                               UINT64_C(1), true, store_multiplier>,
    sventt::RadixTwoAVX2Layer<modmul_type, UINT64_C(2048), UINT64_C(64),
                              UINT64_C(1), true, store_multiplier>,
    sventt::RadixEightAVX2Layer<modmul_type, UINT64_C(2048), UINT64_C(32),
                                UINT64_C(1), true, store_multiplier>,
    sventt::RadixFourAVX2Layer<modmul_type, UINT64_C(2048), UINT64_C(4),
                               UINT64_C(2048), true, store_multiplier>>;
#endif

} // namespace

TEST(TwiddleCompression, ScalarFull) {
  verify_kernel<
      ScalarKernel<scalar_padic_type, sventt::TwiddleTableMode::full>>(
      "scalar full");
}

TEST(TwiddleCompression, ScalarMultiplierOnly) {
  verify_kernel<ScalarKernel<scalar_padic_type,
                             sventt::TwiddleTableMode::multiplier_only>>(
      "scalar multiplier_only");
}

TEST(TwiddleCompression, ScalarPrecomputedOnly) {
  verify_kernel<ScalarKernel<scalar_padic_type,
                             sventt::TwiddleTableMode::precomputed_only>>(
      "scalar precomputed_only");
}

TEST(TwiddleCompression, ScalarRowFactor) {
  verify_kernel<
      ScalarKernel<scalar_padic_type, sventt::TwiddleTableMode::row_factor>>(
      "scalar row_factor");
}

TEST(TwiddleCompression, ScalarFixedPrecomputedOnly) {
  verify_kernel<ScalarKernel<scalar_fixed_type,
                             sventt::TwiddleTableMode::precomputed_only>>(
      "scalar fixed precomputed_only");
}

TEST(TwiddleCompression, ScalarOuterInverseFull) {
  verify_kernel<ScalarOuterInverseKernel<
      scalar_padic_type, sventt::TwiddleTableMode::full, false>>(
      "scalar outer inverse full");
}

TEST(TwiddleCompression, ScalarOuterInversePrecomputedOnly) {
  verify_kernel<ScalarOuterInverseKernel<
      scalar_padic_type, sventt::TwiddleTableMode::precomputed_only, false>>(
      "scalar outer inverse precomputed_only");
}

TEST(TwiddleCompression, ScalarOuterInverseFused) {
  verify_kernel<ScalarOuterInverseKernel<
      scalar_padic_type, sventt::TwiddleTableMode::row_factor, true>>(
      "scalar outer inverse fused");
}

#ifdef __AVX2__
TEST(TwiddleCompression, AVX2Full) {
  verify_kernel<AVX2Kernel<avx2_friendly_type, sventt::TwiddleTableMode::full>>(
      "avx2 full");
}

TEST(TwiddleCompression, AVX2MultiplierOnly) {
  verify_kernel<AVX2Kernel<avx2_friendly_type,
                           sventt::TwiddleTableMode::multiplier_only>>(
      "avx2 multiplier_only");
}

TEST(TwiddleCompression, AVX2PrecomputedOnly) {
  verify_kernel<AVX2Kernel<avx2_friendly_type,
                           sventt::TwiddleTableMode::precomputed_only>>(
      "avx2 precomputed_only");
}

TEST(TwiddleCompression, AVX2RowFactor) {
  verify_kernel<
      AVX2Kernel<avx2_friendly_type, sventt::TwiddleTableMode::row_factor>>(
      "avx2 row_factor");
}

TEST(TwiddleCompression, AVX2PadicPrecomputedOnly) {
  verify_kernel<
      AVX2Kernel<avx2_padic_type, sventt::TwiddleTableMode::precomputed_only>>(
      "avx2 padic precomputed_only");
}

TEST(TwiddleCompression, AVX2PadicMultiplierOnly) {
  verify_kernel<
      AVX2Kernel<avx2_padic_type, sventt::TwiddleTableMode::multiplier_only>>(
      "avx2 padic multiplier_only");
}

TEST(TwiddleCompression, AVX2FixedPrecomputedOnly) {
  verify_kernel<
      AVX2Kernel<avx2_fixed_type, sventt::TwiddleTableMode::precomputed_only>>(
      "avx2 fixed precomputed_only");
}

TEST(TwiddleCompression, BlockedPrecomputedOnly) {
  verify_kernel<BlockedAVX2Kernel<avx2_friendly_type,
                                  sventt::TwiddleTableMode::precomputed_only>>(
      "blocked precomputed_only");
}

TEST(TwiddleCompression, BlockedRowFactor) {
  verify_kernel<BlockedAVX2Kernel<avx2_friendly_type,
                                  sventt::TwiddleTableMode::row_factor>>(
      "blocked row_factor");
}

TEST(TwiddleCompression, RadixPrecomputedOnlyPadic) {
  verify_kernel<AVX2RadixKernel<avx2_padic_type, false>>(
      "radix precomputed_only padic");
}

TEST(TwiddleCompression, RadixPrecomputedOnlyFixed) {
  verify_kernel<AVX2RadixKernel<avx2_fixed_type, false>>(
      "radix precomputed_only fixed");
}

TEST(TwiddleCompression, RadixPrecomputedOnlyFriendly) {
  verify_kernel<AVX2RadixKernel<avx2_friendly_type, false>>(
      "radix precomputed_only friendly");
}

TEST(TwiddleCompression, AVX2OuterInversePrecomputedOnly) {
  verify_kernel<AVX2OuterInverseKernel<
      avx2_friendly_type, sventt::TwiddleTableMode::precomputed_only, false>>(
      "avx2 outer inverse precomputed_only");
}

TEST(TwiddleCompression, AVX2OuterInverseFused) {
  verify_kernel<AVX2OuterInverseKernel<avx2_friendly_type,
                                       sventt::TwiddleTableMode::full, true>>(
      "avx2 outer inverse fused");
}

TEST(TwiddleCompression, BlockedOuterInversePrecomputedOnly) {
  verify_kernel<BlockedOuterInverseKernel<
      avx2_friendly_type, sventt::TwiddleTableMode::precomputed_only>>(
      "blocked outer inverse precomputed_only");
}
#endif

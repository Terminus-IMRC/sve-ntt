// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2025 Yukimasa Sugizaki

#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include <sventt/sventt.hpp>

#include "ntt-reference.hpp"

namespace {

template <class Family, bool Enabled>
inline constexpr auto fuse_twiddle_option = [] {
  if constexpr (Enabled) {
    return Family::FuseTwiddle;
  } else {
    return sventt::OptionSet<>{};
  }
}();

template <class Family, bool StoreMultiplier>
inline constexpr auto radix_twiddle_option = [] {
  if constexpr (StoreMultiplier) {
    return Family::template TwiddleMode<sventt::TwiddleTableMode::full>;
  } else {
    return Family::template TwiddleMode<
        sventt::TwiddleTableMode::precomputed_only>;
  }
}();

using modulus_type = sventt::Modulus::Layer<
    sventt::Modulus::ModulusValue<UINT64_C(0x3a00'0000'0000'0001)> +
    sventt::Modulus::Generator<UINT64_C(3)>>;
constexpr std::uint64_t N{modulus_type::get_modulus()};

using scalar_padic_type = sventt::PAdic64Scalar<modulus_type>;
using scalar_fixed_type = sventt::FixedPoint64Scalar<modulus_type>;

#ifdef __AVX2__
template <class modmul_type, std::uint64_t M>
using InnerColumn128 = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type> +
    sventt::IterativeNTT::TransformLength<UINT64_C(128)> +
    sventt::IterativeNTT::Layers<
        sventt::RadixEightAVX2::Layer<
            sventt::RadixEightAVX2::ModularMultiplier<modmul_type> +
            sventt::RadixEightAVX2::TransformLength<UINT64_C(128)> +
            sventt::RadixEightAVX2::StageLength<UINT64_C(128)>>,
        sventt::RadixFourAVX2::Layer<
            sventt::RadixFourAVX2::ModularMultiplier<modmul_type> +
            sventt::RadixFourAVX2::TransformLength<UINT64_C(128)> +
            sventt::RadixFourAVX2::StageLength<UINT64_C(16)>>,
        sventt::RadixFourAVX2::Layer<
            sventt::RadixFourAVX2::ModularMultiplier<modmul_type> +
            sventt::RadixFourAVX2::TransformLength<UINT64_C(128)> +
            sventt::RadixFourAVX2::StageLength<UINT64_C(4)> +
            sventt::RadixFourAVX2::InverseFactor<M>>>>;

template <class modmul_type>
using Row16AVX2 = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type> +
    sventt::IterativeNTT::TransformLength<UINT64_C(16)> +
    sventt::IterativeNTT::Layers<
        sventt::RadixFourAVX2::Layer<
            sventt::RadixFourAVX2::ModularMultiplier<modmul_type> +
            sventt::RadixFourAVX2::TransformLength<UINT64_C(16)> +
            sventt::RadixFourAVX2::StageLength<UINT64_C(16)>>,
        sventt::RadixFourAVX2::Layer<
            sventt::RadixFourAVX2::ModularMultiplier<modmul_type> +
            sventt::RadixFourAVX2::TransformLength<UINT64_C(16)> +
            sventt::RadixFourAVX2::StageLength<UINT64_C(4)>>>>;

template <class modmul_type>
using Row64AVX2 = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type> +
    sventt::IterativeNTT::TransformLength<UINT64_C(64)> +
    sventt::IterativeNTT::Layers<
        sventt::RadixEightAVX2::Layer<
            sventt::RadixEightAVX2::ModularMultiplier<modmul_type> +
            sventt::RadixEightAVX2::TransformLength<UINT64_C(64)> +
            sventt::RadixEightAVX2::StageLength<UINT64_C(64)>>,
        sventt::RadixEightAVX2::Layer<
            sventt::RadixEightAVX2::ModularMultiplier<modmul_type> +
            sventt::RadixEightAVX2::TransformLength<UINT64_C(64)> +
            sventt::RadixEightAVX2::StageLength<UINT64_C(8)>>>>;
#endif

template <std::uint64_t M>
using ScalarInnerColumn128 = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type> +
    sventt::IterativeNTT::TransformLength<UINT64_C(128)> +
    sventt::IterativeNTT::Layers<
        sventt::RadixEightScalar::Layer<
            sventt::RadixEightScalar::ModularMultiplier<scalar_padic_type> +
            sventt::RadixEightScalar::TransformLength<UINT64_C(128)> +
            sventt::RadixEightScalar::StageLength<UINT64_C(128)>>,
        sventt::RadixFourScalar::Layer<
            sventt::RadixFourScalar::ModularMultiplier<scalar_fixed_type> +
            sventt::RadixFourScalar::TransformLength<UINT64_C(128)> +
            sventt::RadixFourScalar::StageLength<UINT64_C(16)>>,
        sventt::RadixFourScalar::Layer<
            sventt::RadixFourScalar::ModularMultiplier<scalar_padic_type> +
            sventt::RadixFourScalar::TransformLength<UINT64_C(128)> +
            sventt::RadixFourScalar::StageLength<UINT64_C(4)> +
            sventt::RadixFourScalar::InverseFactor<M>>>>;

using ScalarRow16 = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type> +
    sventt::IterativeNTT::TransformLength<UINT64_C(16)> +
    sventt::IterativeNTT::Layers<
        sventt::RadixFourScalar::Layer<
            sventt::RadixFourScalar::ModularMultiplier<scalar_fixed_type> +
            sventt::RadixFourScalar::TransformLength<UINT64_C(16)> +
            sventt::RadixFourScalar::StageLength<UINT64_C(16)>>,
        sventt::RadixFourScalar::Layer<
            sventt::RadixFourScalar::ModularMultiplier<scalar_padic_type> +
            sventt::RadixFourScalar::TransformLength<UINT64_C(16)> +
            sventt::RadixFourScalar::StageLength<UINT64_C(4)>>>>;

template <class kernel_type> void verify_kernel(const char *const name) {
  using ntt_type = sventt::NTT<kernel_type>;
  constexpr std::uint64_t m{kernel_type::get_m()};

  std::vector<std::uint64_t> src(m), dst(m), reference(m);
  for (std::uint64_t i{}; i < m; ++i) {
    src[i] = (i * UINT64_C(0x9e37'79b9'7f4a'7c15) + 12345) % N;
  }

  const NTTReference ntt_ref{m, N, modulus_type::get_generator()};
  ntt_ref.compute_forward(reference.data(), src.data());

  const ntt_type ntt{sventt::MemoryOption::normal};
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
using ScalarKernel = sventt::RecursiveNTT::Layer<
    sventt::RecursiveNTT::ModulusType<modulus_type> +
    sventt::RecursiveNTT::TransformLength<UINT64_C(1) << 11> +
    sventt::RecursiveNTT::OuterLayer<sventt::GenericScalar::Layer<
        sventt::GenericScalar::ModularMultiplier<modmul_type> +
        sventt::GenericScalar::TransformLength<UINT64_C(1) << 11> +
        sventt::GenericScalar::InnerKernel<
            ScalarInnerColumn128<UINT64_C(1) << 11>> +
        sventt::GenericScalar::InverseFactor<1> +
        sventt::GenericScalar::TwiddleMode<mode>>> +
    sventt::RecursiveNTT::InnerKernel<ScalarRow16> +
    sventt::RecursiveNTT::SeparateTwiddle>;

template <class modmul_type, sventt::TwiddleTableMode mode, bool fuse>
using ScalarOuterInverseKernel = sventt::RecursiveNTT::Layer<
    sventt::RecursiveNTT::ModulusType<modulus_type> +
    sventt::RecursiveNTT::TransformLength<UINT64_C(1) << 11> +
    sventt::RecursiveNTT::OuterLayer<sventt::GenericScalar::Layer<
        sventt::GenericScalar::ModularMultiplier<modmul_type> +
        sventt::GenericScalar::TransformLength<UINT64_C(1) << 11> +
        sventt::GenericScalar::InnerKernel<ScalarInnerColumn128<UINT64_C(1)>> +
        sventt::GenericScalar::InverseFactor<UINT64_C(1) << 11> +
        fuse_twiddle_option<sventt::GenericScalar, fuse> +
        sventt::GenericScalar::TwiddleMode<mode>>> +
    sventt::RecursiveNTT::InnerKernel<ScalarRow16>>;

#ifdef __AVX2__
using avx2_friendly_type = sventt::MontgomeryFriendlyPAdic64AVX2<modulus_type>;
using avx2_padic_type = sventt::PAdic64AVX2<modulus_type>;
using avx2_fixed_type = sventt::FixedPoint64AVX2<modulus_type>;

template <class modmul_type, sventt::TwiddleTableMode mode>
using AVX2Kernel = sventt::RecursiveNTT::Layer<
    sventt::RecursiveNTT::ModulusType<modulus_type> +
    sventt::RecursiveNTT::TransformLength<UINT64_C(1) << 11> +
    sventt::RecursiveNTT::OuterLayer<sventt::GenericAVX2::Layer<
        sventt::GenericAVX2::ModularMultiplier<modmul_type> +
        sventt::GenericAVX2::TransformLength<UINT64_C(1) << 11> +
        sventt::GenericAVX2::InnerKernel<
            InnerColumn128<modmul_type, UINT64_C(1) << 11>> +
        sventt::GenericAVX2::BufferPadding<8> +
        sventt::GenericAVX2::UnrollAmount<2> +
        sventt::GenericAVX2::Transposition<
            sventt::TransposeParallelAVX2InRegister::Layer<
                sventt::TransposeParallelAVX2InRegister::BlockRows<8> +
                sventt::TransposeParallelAVX2InRegister::BlockCols<4>>> +
        sventt::GenericAVX2::InverseFactor<1> +
        sventt::GenericAVX2::TwiddleMode<mode>>> +
    sventt::RecursiveNTT::InnerKernel<Row16AVX2<modmul_type>> +
    sventt::RecursiveNTT::SeparateTwiddle>;

template <class modmul_type, sventt::TwiddleTableMode mode, bool fuse>
using AVX2OuterInverseKernel = sventt::RecursiveNTT::Layer<
    sventt::RecursiveNTT::ModulusType<modulus_type> +
    sventt::RecursiveNTT::TransformLength<UINT64_C(1) << 11> +
    sventt::RecursiveNTT::OuterLayer<sventt::GenericAVX2::Layer<
        sventt::GenericAVX2::ModularMultiplier<modmul_type> +
        sventt::GenericAVX2::TransformLength<UINT64_C(1) << 11> +
        sventt::GenericAVX2::InnerKernel<
            InnerColumn128<modmul_type, UINT64_C(1)>> +
        sventt::GenericAVX2::BufferPadding<8> +
        sventt::GenericAVX2::UnrollAmount<2> +
        sventt::GenericAVX2::Transposition<
            sventt::TransposeParallelAVX2InRegister::Layer<
                sventt::TransposeParallelAVX2InRegister::BlockRows<8> +
                sventt::TransposeParallelAVX2InRegister::BlockCols<4>>> +
        sventt::GenericAVX2::InverseFactor<UINT64_C(1) << 11> +
        fuse_twiddle_option<sventt::GenericAVX2, fuse> +
        sventt::GenericAVX2::TwiddleMode<mode>>> +
    sventt::RecursiveNTT::InnerKernel<Row16AVX2<modmul_type>>>;

template <class modmul_type, sventt::TwiddleTableMode mode>
using BlockedAVX2Kernel = sventt::RecursiveNTT::Layer<
    sventt::RecursiveNTT::ModulusType<modulus_type> +
    sventt::RecursiveNTT::TransformLength<UINT64_C(1) << 13> +
    sventt::RecursiveNTT::OuterLayer<sventt::BlockedGenericAVX2::Layer<
        sventt::BlockedGenericAVX2::ModularMultiplier<modmul_type> +
        sventt::BlockedGenericAVX2::TransformLength<UINT64_C(1) << 13> +
        sventt::BlockedGenericAVX2::InnerKernel<
            InnerColumn128<modmul_type, UINT64_C(1) << 13>> +
        sventt::BlockedGenericAVX2::BlockPadding<8> +
        sventt::BlockedGenericAVX2::UnrollAmount<2> +
        sventt::BlockedGenericAVX2::BlockRows<64> +
        sventt::BlockedGenericAVX2::Transposition<
            sventt::TransposeAVX2InRegister::Layer<
                sventt::TransposeAVX2InRegister::BlockRows<8> +
                sventt::TransposeAVX2InRegister::BlockCols<64>>> +
        sventt::BlockedGenericAVX2::InverseFactor<1> +
        sventt::BlockedGenericAVX2::TwiddleMode<mode>>> +
    sventt::RecursiveNTT::InnerKernel<Row64AVX2<modmul_type>> +
    sventt::RecursiveNTT::SeparateTwiddle>;

template <class modmul_type, sventt::TwiddleTableMode mode>
using BlockedOuterInverseKernel = sventt::RecursiveNTT::Layer<
    sventt::RecursiveNTT::ModulusType<modulus_type> +
    sventt::RecursiveNTT::TransformLength<UINT64_C(1) << 13> +
    sventt::RecursiveNTT::OuterLayer<sventt::BlockedGenericAVX2::Layer<
        sventt::BlockedGenericAVX2::ModularMultiplier<modmul_type> +
        sventt::BlockedGenericAVX2::TransformLength<UINT64_C(1) << 13> +
        sventt::BlockedGenericAVX2::InnerKernel<
            InnerColumn128<modmul_type, UINT64_C(1)>> +
        sventt::BlockedGenericAVX2::BlockPadding<8> +
        sventt::BlockedGenericAVX2::UnrollAmount<2> +
        sventt::BlockedGenericAVX2::BlockRows<64> +
        sventt::BlockedGenericAVX2::Transposition<
            sventt::TransposeAVX2InRegister::Layer<
                sventt::TransposeAVX2InRegister::BlockRows<8> +
                sventt::TransposeAVX2InRegister::BlockCols<64>>> +
        sventt::BlockedGenericAVX2::InverseFactor<UINT64_C(1) << 13> +
        sventt::BlockedGenericAVX2::TwiddleMode<mode>>> +
    sventt::RecursiveNTT::InnerKernel<Row64AVX2<modmul_type>>>;

template <class modmul_type, bool store_multiplier>
using AVX2RadixKernel = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type> +
    sventt::IterativeNTT::TransformLength<UINT64_C(2048)> +
    sventt::IterativeNTT::Layers<
        sventt::RadixEightAVX2::Layer<
            sventt::RadixEightAVX2::ModularMultiplier<modmul_type> +
            sventt::RadixEightAVX2::TransformLength<UINT64_C(2048)> +
            sventt::RadixEightAVX2::StageLength<UINT64_C(2048)> +
            sventt::RadixEightAVX2::InverseFactor<UINT64_C(1)> +
            radix_twiddle_option<sventt::RadixEightAVX2, store_multiplier>>,
        sventt::RadixFourAVX2::Layer<
            sventt::RadixFourAVX2::ModularMultiplier<modmul_type> +
            sventt::RadixFourAVX2::TransformLength<UINT64_C(2048)> +
            sventt::RadixFourAVX2::StageLength<UINT64_C(256)> +
            sventt::RadixFourAVX2::InverseFactor<UINT64_C(1)> +
            radix_twiddle_option<sventt::RadixFourAVX2, store_multiplier>>,
        sventt::RadixTwoAVX2::Layer<
            sventt::RadixTwoAVX2::ModularMultiplier<modmul_type> +
            sventt::RadixTwoAVX2::TransformLength<UINT64_C(2048)> +
            sventt::RadixTwoAVX2::StageLength<UINT64_C(64)> +
            sventt::RadixTwoAVX2::InverseFactor<UINT64_C(1)> +
            radix_twiddle_option<sventt::RadixTwoAVX2, store_multiplier>>,
        sventt::RadixEightAVX2::Layer<
            sventt::RadixEightAVX2::ModularMultiplier<modmul_type> +
            sventt::RadixEightAVX2::TransformLength<UINT64_C(2048)> +
            sventt::RadixEightAVX2::StageLength<UINT64_C(32)> +
            sventt::RadixEightAVX2::InverseFactor<UINT64_C(1)> +
            radix_twiddle_option<sventt::RadixEightAVX2, store_multiplier>>,
        sventt::RadixFourAVX2::Layer<
            sventt::RadixFourAVX2::ModularMultiplier<modmul_type> +
            sventt::RadixFourAVX2::TransformLength<UINT64_C(2048)> +
            sventt::RadixFourAVX2::StageLength<UINT64_C(4)> +
            sventt::RadixFourAVX2::InverseFactor<UINT64_C(2048)> +
            radix_twiddle_option<sventt::RadixFourAVX2, store_multiplier>>>>;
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

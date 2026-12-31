// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2025 Yukimasa Sugizaki

#include <cstdint>
#include <random>
#include <vector>

#include <gtest/gtest.h>

#include <sventt/sventt.hpp>

#include "ntt-reference.hpp"

namespace {

template <class kernel_type> void check_kernel(void) {
  constexpr std::uint64_t m{kernel_type::get_m()};
  using modulus_type = typename kernel_type::modulus_type;
  constexpr std::uint64_t N{modulus_type::get_modulus()};
  constexpr std::uint64_t generator{modulus_type::get_generator()};

  std::default_random_engine gen{12345};
  std::uniform_int_distribution<std::uint64_t> dist{UINT64_C(0), N - 1};
  std::vector<std::uint64_t> src(m), dst(m), ref(m);
  std::generate(src.begin(), src.end(), [&gen, &dist] { return dist(gen); });

  const NTTReference reference{m, N, generator};
  const sventt::NTT<kernel_type> ntt{sventt::MemoryOption::normal};

  ntt.compute_forward(dst.data(), src.data());
  reference.compute_forward(ref.data(), src.data());
  for (std::uint64_t i{}; i < m; ++i) {
    ASSERT_EQ(dst[i] % N, ref[i]) << "forward out-of-place, i = " << i;
  }

  dst = src;
  ntt.compute_forward(dst.data());
  for (std::uint64_t i{}; i < m; ++i) {
    ASSERT_EQ(dst[i] % N, ref[i]) << "forward in-place, i = " << i;
  }

  ntt.compute_inverse(dst.data(), src.data());
  reference.compute_inverse(ref.data(), src.data());
  for (std::uint64_t i{}; i < m; ++i) {
    ASSERT_EQ(dst[i] % N, ref[i]) << "inverse out-of-place, i = " << i;
  }

  dst = src;
  ntt.compute_inverse(dst.data());
  for (std::uint64_t i{}; i < m; ++i) {
    ASSERT_EQ(dst[i] % N, ref[i]) << "inverse in-place, i = " << i;
  }
}

using modulus_friendly_type = sventt::Modulus::Layer<
    sventt::Modulus::ModulusValue<UINT64_C(0x3a00'0000'0000'0001)> +
    sventt::Modulus::Generator<UINT64_C(3)>>;
using modulus_nonfriendly_type = sventt::Modulus::Layer<
    sventt::Modulus::ModulusValue<UINT64_C(0x3a00'0000'0004'8001)> +
    sventt::Modulus::Generator<UINT64_C(3)>>;

using scalar_modmul_friendly_type =
    sventt::PAdic64Scalar<modulus_friendly_type>;
using scalar_modmul_nonfriendly_type =
    sventt::PAdic64Scalar<modulus_nonfriendly_type>;
using scalar_modmul_fixed_type =
    sventt::FixedPoint64Scalar<modulus_friendly_type>;

using scalar_friendly_column_kernel_type = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_friendly_type> +
    sventt::IterativeNTT::TransformLength<UINT64_C(64)> +
    sventt::IterativeNTT::Layers<
        sventt::RadixEightScalar::Layer<
            sventt::RadixEightScalar::ModularMultiplier<
                scalar_modmul_friendly_type> +
            sventt::RadixEightScalar::TransformLength<UINT64_C(64)> +
            sventt::RadixEightScalar::StageLength<UINT64_C(64)>>,
        sventt::RadixEightScalar::Layer<
            sventt::RadixEightScalar::ModularMultiplier<
                scalar_modmul_friendly_type> +
            sventt::RadixEightScalar::TransformLength<UINT64_C(64)> +
            sventt::RadixEightScalar::StageLength<UINT64_C(8)> +
            sventt::RadixEightScalar::InverseFactor<UINT64_C(1024)>>>>;

using scalar_friendly_row_kernel_type = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_friendly_type> +
    sventt::IterativeNTT::TransformLength<UINT64_C(16)> +
    sventt::IterativeNTT::Layers<
        sventt::RadixFourScalar::Layer<
            sventt::RadixFourScalar::ModularMultiplier<
                scalar_modmul_fixed_type> +
            sventt::RadixFourScalar::TransformLength<UINT64_C(16)> +
            sventt::RadixFourScalar::StageLength<UINT64_C(16)>>,
        sventt::RadixFourScalar::Layer<
            sventt::RadixFourScalar::ModularMultiplier<
                scalar_modmul_friendly_type> +
            sventt::RadixFourScalar::TransformLength<UINT64_C(16)> +
            sventt::RadixFourScalar::StageLength<UINT64_C(4)>>>>;

using scalar_friendly_kernel_type = sventt::RecursiveNTT::Layer<
    sventt::RecursiveNTT::ModulusType<modulus_friendly_type> +
    sventt::RecursiveNTT::TransformLength<UINT64_C(1024)> +
    sventt::RecursiveNTT::OuterLayer<sventt::GenericScalar::Layer<
        sventt::GenericScalar::ModularMultiplier<scalar_modmul_friendly_type> +
        sventt::GenericScalar::TransformLength<UINT64_C(1024)> +
        sventt::GenericScalar::InnerKernel<scalar_friendly_column_kernel_type> +
        sventt::GenericScalar::InverseFactor<1> +
        sventt::GenericScalar::FuseTwiddle>> +
    sventt::RecursiveNTT::InnerKernel<scalar_friendly_row_kernel_type>>;

using scalar_fixed_kernel_type = sventt::RecursiveNTT::Layer<
    sventt::RecursiveNTT::ModulusType<modulus_friendly_type> +
    sventt::RecursiveNTT::TransformLength<UINT64_C(1024)> +
    sventt::RecursiveNTT::OuterLayer<sventt::GenericScalar::Layer<
        sventt::GenericScalar::ModularMultiplier<scalar_modmul_fixed_type> +
        sventt::GenericScalar::TransformLength<UINT64_C(1024)> +
        sventt::GenericScalar::InnerKernel<scalar_friendly_column_kernel_type> +
        sventt::GenericScalar::InverseFactor<1> +
        sventt::GenericScalar::FuseTwiddle>> +
    sventt::RecursiveNTT::InnerKernel<scalar_friendly_row_kernel_type>>;

using scalar_nonfriendly_column_kernel_type = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_nonfriendly_type> +
    sventt::IterativeNTT::TransformLength<UINT64_C(256)> +
    sventt::IterativeNTT::Layers<
        sventt::RadixEightScalar::Layer<
            sventt::RadixEightScalar::ModularMultiplier<
                scalar_modmul_nonfriendly_type> +
            sventt::RadixEightScalar::TransformLength<UINT64_C(256)> +
            sventt::RadixEightScalar::StageLength<UINT64_C(256)>>,
        sventt::RadixFourScalar::Layer<
            sventt::RadixFourScalar::ModularMultiplier<
                scalar_modmul_nonfriendly_type> +
            sventt::RadixFourScalar::TransformLength<UINT64_C(256)> +
            sventt::RadixFourScalar::StageLength<UINT64_C(32)>>,
        sventt::RadixEightScalar::Layer<
            sventt::RadixEightScalar::ModularMultiplier<
                scalar_modmul_nonfriendly_type> +
            sventt::RadixEightScalar::TransformLength<UINT64_C(256)> +
            sventt::RadixEightScalar::StageLength<UINT64_C(8)> +
            sventt::RadixEightScalar::InverseFactor<UINT64_C(4096)>>>>;

using scalar_nonfriendly_row_kernel_type = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_nonfriendly_type> +
    sventt::IterativeNTT::TransformLength<UINT64_C(16)> +
    sventt::IterativeNTT::Layers<
        sventt::RadixFourScalar::Layer<
            sventt::RadixFourScalar::ModularMultiplier<
                scalar_modmul_nonfriendly_type> +
            sventt::RadixFourScalar::TransformLength<UINT64_C(16)> +
            sventt::RadixFourScalar::StageLength<UINT64_C(16)>>,
        sventt::RadixFourScalar::Layer<
            sventt::RadixFourScalar::ModularMultiplier<
                scalar_modmul_nonfriendly_type> +
            sventt::RadixFourScalar::TransformLength<UINT64_C(16)> +
            sventt::RadixFourScalar::StageLength<UINT64_C(4)>>>>;

using scalar_nonfriendly_kernel_type = sventt::RecursiveNTT::Layer<
    sventt::RecursiveNTT::ModulusType<modulus_nonfriendly_type> +
    sventt::RecursiveNTT::TransformLength<UINT64_C(4096)> +
    sventt::RecursiveNTT::OuterLayer<sventt::GenericScalar::Layer<
        sventt::GenericScalar::ModularMultiplier<
            scalar_modmul_nonfriendly_type> +
        sventt::GenericScalar::TransformLength<UINT64_C(4096)> +
        sventt::GenericScalar::InnerKernel<
            scalar_nonfriendly_column_kernel_type> +
        sventt::GenericScalar::InverseFactor<1> +
        sventt::GenericScalar::FuseTwiddle>> +
    sventt::RecursiveNTT::InnerKernel<scalar_nonfriendly_row_kernel_type>>;

TEST(Fusion, ScalarFriendly) { check_kernel<scalar_friendly_kernel_type>(); }

TEST(Fusion, ScalarFixedPoint) { check_kernel<scalar_fixed_kernel_type>(); }

TEST(Fusion, ScalarNonfriendly) {
  check_kernel<scalar_nonfriendly_kernel_type>();
}

#if defined(__AVX2__)

using avx2_modmul_friendly_type =
    sventt::MontgomeryFriendlyPAdic64AVX2<modulus_friendly_type>;
using avx2_modmul_nonfriendly_type =
    sventt::PAdic64AVX2<modulus_nonfriendly_type>;

using avx2_friendly_column_kernel_type = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_friendly_type> +
    sventt::IterativeNTT::TransformLength<UINT64_C(64)> +
    sventt::IterativeNTT::Layers<
        sventt::RadixEightAVX2::Layer<
            sventt::RadixEightAVX2::ModularMultiplier<
                avx2_modmul_friendly_type> +
            sventt::RadixEightAVX2::TransformLength<UINT64_C(64)> +
            sventt::RadixEightAVX2::StageLength<UINT64_C(64)>>,
        sventt::RadixEightAVX2::Layer<
            sventt::RadixEightAVX2::ModularMultiplier<
                avx2_modmul_friendly_type> +
            sventt::RadixEightAVX2::TransformLength<UINT64_C(64)> +
            sventt::RadixEightAVX2::StageLength<UINT64_C(8)> +
            sventt::RadixEightAVX2::InverseFactor<UINT64_C(2048)>>>>;

using avx2_friendly_row_kernel_type = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_friendly_type> +
    sventt::IterativeNTT::TransformLength<UINT64_C(32)> +
    sventt::IterativeNTT::Layers<
        sventt::RadixEightAVX2::Layer<
            sventt::RadixEightAVX2::ModularMultiplier<
                avx2_modmul_friendly_type> +
            sventt::RadixEightAVX2::TransformLength<UINT64_C(32)> +
            sventt::RadixEightAVX2::StageLength<UINT64_C(32)>>,
        sventt::RadixFourAVX2::Layer<
            sventt::RadixFourAVX2::ModularMultiplier<
                avx2_modmul_friendly_type> +
            sventt::RadixFourAVX2::TransformLength<UINT64_C(32)> +
            sventt::RadixFourAVX2::StageLength<UINT64_C(4)>>>>;

using avx2_friendly_generic_kernel_type = sventt::RecursiveNTT::Layer<
    sventt::RecursiveNTT::ModulusType<modulus_friendly_type> +
    sventt::RecursiveNTT::TransformLength<UINT64_C(2048)> +
    sventt::RecursiveNTT::OuterLayer<sventt::GenericAVX2::Layer<
        sventt::GenericAVX2::ModularMultiplier<avx2_modmul_friendly_type> +
        sventt::GenericAVX2::TransformLength<UINT64_C(2048)> +
        sventt::GenericAVX2::InnerKernel<avx2_friendly_column_kernel_type> +
        sventt::GenericAVX2::BufferPadding<UINT64_C(8)> +
        sventt::GenericAVX2::UnrollAmount<UINT64_C(2)> +
        sventt::GenericAVX2::Transposition<
            sventt::TransposeParallelAVX2InRegister::Layer<
                sventt::TransposeParallelAVX2InRegister::BlockRows<UINT64_C(
                    8)> +
                sventt::TransposeParallelAVX2InRegister::BlockCols<UINT64_C(
                    16)>>> +
        sventt::GenericAVX2::InverseFactor<1> +
        sventt::GenericAVX2::FuseTwiddle +
        sventt::GenericAVX2::TwiddleMode<sventt::TwiddleTableMode::full>>> +
    sventt::RecursiveNTT::InnerKernel<avx2_friendly_row_kernel_type>>;

using avx2_friendly_blocked_kernel_type = sventt::RecursiveNTT::Layer<
    sventt::RecursiveNTT::ModulusType<modulus_friendly_type> +
    sventt::RecursiveNTT::TransformLength<UINT64_C(2048)> +
    sventt::RecursiveNTT::OuterLayer<sventt::BlockedGenericAVX2::Layer<
        sventt::BlockedGenericAVX2::ModularMultiplier<
            avx2_modmul_friendly_type> +
        sventt::BlockedGenericAVX2::TransformLength<UINT64_C(2048)> +
        sventt::BlockedGenericAVX2::InnerKernel<
            avx2_friendly_column_kernel_type> +
        sventt::BlockedGenericAVX2::BlockPadding<UINT64_C(8)> +
        sventt::BlockedGenericAVX2::UnrollAmount<UINT64_C(2)> +
        sventt::BlockedGenericAVX2::BlockRows<UINT64_C(16)> +
        sventt::BlockedGenericAVX2::Transposition<
            sventt::TransposeAVX2InRegister::Layer<
                sventt::TransposeAVX2InRegister::BlockRows<UINT64_C(8)> +
                sventt::TransposeAVX2InRegister::BlockCols<UINT64_C(16)>>> +
        sventt::BlockedGenericAVX2::InverseFactor<1> +
        sventt::BlockedGenericAVX2::FuseTwiddle>> +
    sventt::RecursiveNTT::InnerKernel<avx2_friendly_row_kernel_type>>;

using avx2_nonfriendly_column_kernel_type = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_nonfriendly_type> +
    sventt::IterativeNTT::TransformLength<UINT64_C(64)> +
    sventt::IterativeNTT::Layers<
        sventt::RadixEightAVX2::Layer<
            sventt::RadixEightAVX2::ModularMultiplier<
                avx2_modmul_nonfriendly_type> +
            sventt::RadixEightAVX2::TransformLength<UINT64_C(64)> +
            sventt::RadixEightAVX2::StageLength<UINT64_C(64)>>,
        sventt::RadixEightAVX2::Layer<
            sventt::RadixEightAVX2::ModularMultiplier<
                avx2_modmul_nonfriendly_type> +
            sventt::RadixEightAVX2::TransformLength<UINT64_C(64)> +
            sventt::RadixEightAVX2::StageLength<UINT64_C(8)> +
            sventt::RadixEightAVX2::InverseFactor<UINT64_C(2048)>>>>;

using avx2_nonfriendly_row_kernel_type = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_nonfriendly_type> +
    sventt::IterativeNTT::TransformLength<UINT64_C(32)> +
    sventt::IterativeNTT::Layers<
        sventt::RadixEightAVX2::Layer<
            sventt::RadixEightAVX2::ModularMultiplier<
                avx2_modmul_nonfriendly_type> +
            sventt::RadixEightAVX2::TransformLength<UINT64_C(32)> +
            sventt::RadixEightAVX2::StageLength<UINT64_C(32)>>,
        sventt::RadixFourAVX2::Layer<
            sventt::RadixFourAVX2::ModularMultiplier<
                avx2_modmul_nonfriendly_type> +
            sventt::RadixFourAVX2::TransformLength<UINT64_C(32)> +
            sventt::RadixFourAVX2::StageLength<UINT64_C(4)>>>>;

using avx2_nonfriendly_blocked_kernel_type = sventt::RecursiveNTT::Layer<
    sventt::RecursiveNTT::ModulusType<modulus_nonfriendly_type> +
    sventt::RecursiveNTT::TransformLength<UINT64_C(2048)> +
    sventt::RecursiveNTT::OuterLayer<sventt::BlockedGenericAVX2::Layer<
        sventt::BlockedGenericAVX2::ModularMultiplier<
            avx2_modmul_nonfriendly_type> +
        sventt::BlockedGenericAVX2::TransformLength<UINT64_C(2048)> +
        sventt::BlockedGenericAVX2::InnerKernel<
            avx2_nonfriendly_column_kernel_type> +
        sventt::BlockedGenericAVX2::BlockPadding<UINT64_C(8)> +
        sventt::BlockedGenericAVX2::UnrollAmount<UINT64_C(2)> +
        sventt::BlockedGenericAVX2::BlockRows<UINT64_C(16)> +
        sventt::BlockedGenericAVX2::Transposition<
            sventt::TransposeAVX2InRegister::Layer<
                sventt::TransposeAVX2InRegister::BlockRows<UINT64_C(8)> +
                sventt::TransposeAVX2InRegister::BlockCols<UINT64_C(16)>>> +
        sventt::BlockedGenericAVX2::InverseFactor<1> +
        sventt::BlockedGenericAVX2::FuseTwiddle>> +
    sventt::RecursiveNTT::InnerKernel<avx2_nonfriendly_row_kernel_type>>;

TEST(Fusion, AVX2FriendlyGeneric) {
  check_kernel<avx2_friendly_generic_kernel_type>();
}

TEST(Fusion, AVX2FriendlyBlocked) {
  check_kernel<avx2_friendly_blocked_kernel_type>();
}

TEST(Fusion, AVX2NonfriendlyBlocked) {
  check_kernel<avx2_nonfriendly_blocked_kernel_type>();
}

#endif

#if defined(__ARM_NEON)

using asimd_modmul_friendly_type = sventt::PAdic64ASIMD<modulus_friendly_type>;
using asimd_modmul_nonfriendly_type =
    sventt::PAdic64ASIMD<modulus_nonfriendly_type>;

constexpr std::uint64_t asimd_m{std::uint64_t{1} << 13};

template <class modulus_type_, class modmul_type, std::uint64_t inverse_factor>
using asimd_column_kernel_type = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type_> +
    sventt::IterativeNTT::TransformLength<std::uint64_t{1} << 7> +
    sventt::IterativeNTT::Layers<
        sventt::RadixEightASIMD::Layer<
            sventt::RadixEightASIMD::ModularMultiplier<modmul_type> +
            sventt::RadixEightASIMD::TransformLength<std::uint64_t{1} << 7> +
            sventt::RadixEightASIMD::StageLength<std::uint64_t{1} << 7>>,
        sventt::RadixFourASIMD::Layer<
            sventt::RadixFourASIMD::ModularMultiplier<modmul_type> +
            sventt::RadixFourASIMD::TransformLength<std::uint64_t{1} << 7> +
            sventt::RadixFourASIMD::StageLength<std::uint64_t{1} << 4>>,
        sventt::RadixFourASIMD::Layer<
            sventt::RadixFourASIMD::ModularMultiplier<modmul_type> +
            sventt::RadixFourASIMD::TransformLength<std::uint64_t{1} << 7> +
            sventt::RadixFourASIMD::StageLength<std::uint64_t{1} << 2> +
            sventt::RadixFourASIMD::InverseFactor<inverse_factor>>>>;

template <class modulus_type_, class modmul_type>
using asimd_row_kernel_type = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type_> +
    sventt::IterativeNTT::TransformLength<std::uint64_t{1} << 6> +
    sventt::IterativeNTT::Layers<
        sventt::RadixEightASIMD::Layer<
            sventt::RadixEightASIMD::ModularMultiplier<modmul_type> +
            sventt::RadixEightASIMD::TransformLength<std::uint64_t{1} << 6> +
            sventt::RadixEightASIMD::StageLength<std::uint64_t{1} << 6>>,
        sventt::RadixEightASIMD::Layer<
            sventt::RadixEightASIMD::ModularMultiplier<modmul_type> +
            sventt::RadixEightASIMD::TransformLength<std::uint64_t{1} << 6> +
            sventt::RadixEightASIMD::StageLength<std::uint64_t{1} << 3>>>>;

using asimd_friendly_column_kernel_type =
    asimd_column_kernel_type<modulus_friendly_type, asimd_modmul_friendly_type,
                             asimd_m>;
using asimd_friendly_column_no_scale_kernel_type =
    asimd_column_kernel_type<modulus_friendly_type, asimd_modmul_friendly_type,
                             1>;
using asimd_friendly_row_kernel_type =
    asimd_row_kernel_type<modulus_friendly_type, asimd_modmul_friendly_type>;

using asimd_friendly_generic_kernel_type = sventt::RecursiveNTT::Layer<
    sventt::RecursiveNTT::ModulusType<modulus_friendly_type> +
    sventt::RecursiveNTT::TransformLength<asimd_m> +
    sventt::RecursiveNTT::OuterLayer<sventt::GenericASIMD::Layer<
        sventt::GenericASIMD::ModularMultiplier<asimd_modmul_friendly_type> +
        sventt::GenericASIMD::TransformLength<asimd_m> +
        sventt::GenericASIMD::InnerKernel<asimd_friendly_column_kernel_type> +
        sventt::GenericASIMD::BufferPadding<8> +
        sventt::GenericASIMD::UnrollAmount<2> +
        sventt::GenericASIMD::Transposition<
            sventt::TransposeParallelASIMDInRegister::Layer<
                sventt::TransposeParallelASIMDInRegister::BlockRows<8> +
                sventt::TransposeParallelASIMDInRegister::BlockCols<64>>> +
        sventt::GenericASIMD::InverseFactor<1> +
        sventt::GenericASIMD::FuseTwiddle +
        sventt::GenericASIMD::TwiddleMode<sventt::TwiddleTableMode::full>>> +
    sventt::RecursiveNTT::InnerKernel<asimd_friendly_row_kernel_type>>;

using asimd_friendly_generic_inverse_factor_kernel_type =
    sventt::RecursiveNTT::Layer<
        sventt::RecursiveNTT::ModulusType<modulus_friendly_type> +
        sventt::RecursiveNTT::TransformLength<asimd_m> +
        sventt::RecursiveNTT::OuterLayer<sventt::GenericASIMD::Layer<
            sventt::GenericASIMD::ModularMultiplier<
                asimd_modmul_friendly_type> +
            sventt::GenericASIMD::TransformLength<asimd_m> +
            sventt::GenericASIMD::InnerKernel<
                asimd_friendly_column_no_scale_kernel_type> +
            sventt::GenericASIMD::BufferPadding<8> +
            sventt::GenericASIMD::UnrollAmount<2> +
            sventt::GenericASIMD::Transposition<
                sventt::TransposeParallelASIMDInRegister::Layer<
                    sventt::TransposeParallelASIMDInRegister::BlockRows<8> +
                    sventt::TransposeParallelASIMDInRegister::BlockCols<64>>> +
            sventt::GenericASIMD::InverseFactor<asimd_m> +
            sventt::GenericASIMD::FuseTwiddle +
            sventt::GenericASIMD::TwiddleMode<
                sventt::TwiddleTableMode::full>>> +
        sventt::RecursiveNTT::InnerKernel<asimd_friendly_row_kernel_type>>;

using asimd_friendly_blocked_kernel_type = sventt::RecursiveNTT::Layer<
    sventt::RecursiveNTT::ModulusType<modulus_friendly_type> +
    sventt::RecursiveNTT::TransformLength<asimd_m> +
    sventt::RecursiveNTT::OuterLayer<sventt::BlockedGenericASIMD::Layer<
        sventt::BlockedGenericASIMD::ModularMultiplier<
            asimd_modmul_friendly_type> +
        sventt::BlockedGenericASIMD::TransformLength<asimd_m> +
        sventt::BlockedGenericASIMD::InnerKernel<
            asimd_friendly_column_kernel_type> +
        sventt::BlockedGenericASIMD::BlockPadding<8> +
        sventt::BlockedGenericASIMD::UnrollAmount<2> +
        sventt::BlockedGenericASIMD::BlockRows<64> +
        sventt::BlockedGenericASIMD::Transposition<
            sventt::TransposeASIMDInRegister::Layer<
                sventt::TransposeASIMDInRegister::BlockRows<8> +
                sventt::TransposeASIMDInRegister::BlockCols<64>>> +
        sventt::BlockedGenericASIMD::InverseFactor<1> +
        sventt::BlockedGenericASIMD::FuseTwiddle +
        sventt::BlockedGenericASIMD::TwiddleMode<
            sventt::TwiddleTableMode::full>>> +
    sventt::RecursiveNTT::InnerKernel<asimd_friendly_row_kernel_type>>;

using asimd_nonfriendly_column_kernel_type =
    asimd_column_kernel_type<modulus_nonfriendly_type,
                             asimd_modmul_nonfriendly_type, asimd_m>;
using asimd_nonfriendly_row_kernel_type =
    asimd_row_kernel_type<modulus_nonfriendly_type,
                          asimd_modmul_nonfriendly_type>;
using asimd_nonfriendly_blocked_kernel_type = sventt::RecursiveNTT::Layer<
    sventt::RecursiveNTT::ModulusType<modulus_nonfriendly_type> +
    sventt::RecursiveNTT::TransformLength<asimd_m> +
    sventt::RecursiveNTT::OuterLayer<sventt::BlockedGenericASIMD::Layer<
        sventt::BlockedGenericASIMD::ModularMultiplier<
            asimd_modmul_nonfriendly_type> +
        sventt::BlockedGenericASIMD::TransformLength<asimd_m> +
        sventt::BlockedGenericASIMD::InnerKernel<
            asimd_nonfriendly_column_kernel_type> +
        sventt::BlockedGenericASIMD::BlockPadding<8> +
        sventt::BlockedGenericASIMD::UnrollAmount<2> +
        sventt::BlockedGenericASIMD::BlockRows<64> +
        sventt::BlockedGenericASIMD::Transposition<
            sventt::TransposeASIMDInRegister::Layer<
                sventt::TransposeASIMDInRegister::BlockRows<8> +
                sventt::TransposeASIMDInRegister::BlockCols<64>>> +
        sventt::BlockedGenericASIMD::InverseFactor<1> +
        sventt::BlockedGenericASIMD::FuseTwiddle +
        sventt::BlockedGenericASIMD::TwiddleMode<
            sventt::TwiddleTableMode::full>>> +
    sventt::RecursiveNTT::InnerKernel<asimd_nonfriendly_row_kernel_type>>;

TEST(Fusion, ASIMDFriendlyGeneric) {
  check_kernel<asimd_friendly_generic_kernel_type>();
}

TEST(Fusion, ASIMDFriendlyGenericInverseFactor) {
  check_kernel<asimd_friendly_generic_inverse_factor_kernel_type>();
}

TEST(Fusion, ASIMDFriendlyBlocked) {
  check_kernel<asimd_friendly_blocked_kernel_type>();
}

TEST(Fusion, ASIMDNonfriendlyBlocked) {
  check_kernel<asimd_nonfriendly_blocked_kernel_type>();
}

#endif

#if defined(__ARM_FEATURE_SVE) && __ARM_FEATURE_SVE_BITS != 0

using sve_modmul_friendly_type = sventt::PAdic64SVE<modulus_friendly_type>;
using sve_modmul_nonfriendly_type =
    sventt::PAdic64SVE<modulus_nonfriendly_type>;

constexpr std::uint64_t sve_m{std::uint64_t{1} << 13};

template <class modulus_type_, class modmul_type, std::uint64_t inverse_factor>
using sve_column_kernel_type = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type_> +
    sventt::IterativeNTT::TransformLength<std::uint64_t{1} << 7> +
    sventt::IterativeNTT::Layers<
        sventt::RadixEightSVE::Layer<
            sventt::RadixEightSVE::ModularMultiplier<modmul_type> +
            sventt::RadixEightSVE::TransformLength<std::uint64_t{1} << 7> +
            sventt::RadixEightSVE::StageLength<std::uint64_t{1} << 7>>,
        sventt::RadixTwoSVE::Layer<
            sventt::RadixTwoSVE::ModularMultiplier<modmul_type> +
            sventt::RadixTwoSVE::TransformLength<std::uint64_t{1} << 7> +
            sventt::RadixTwoSVE::StageLength<std::uint64_t{1} << 4>>,
        sventt::RadixTwoSVE::Layer<
            sventt::RadixTwoSVE::ModularMultiplier<modmul_type> +
            sventt::RadixTwoSVE::TransformLength<std::uint64_t{1} << 7> +
            sventt::RadixTwoSVE::StageLength<std::uint64_t{1} << 3>>,
        sventt::RadixFourSVE::Layer<
            sventt::RadixFourSVE::ModularMultiplier<modmul_type> +
            sventt::RadixFourSVE::TransformLength<std::uint64_t{1} << 7> +
            sventt::RadixFourSVE::StageLength<std::uint64_t{1} << 2> +
            sventt::RadixFourSVE::InverseFactor<inverse_factor>>>>;

template <class modulus_type_, class modmul_type>
using sve_row_kernel_type = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type_> +
    sventt::IterativeNTT::TransformLength<std::uint64_t{1} << 6> +
    sventt::IterativeNTT::Layers<
        sventt::RadixEightSVE::Layer<
            sventt::RadixEightSVE::ModularMultiplier<modmul_type> +
            sventt::RadixEightSVE::TransformLength<std::uint64_t{1} << 6> +
            sventt::RadixEightSVE::StageLength<std::uint64_t{1} << 6>>,
        sventt::RadixEightSVE::Layer<
            sventt::RadixEightSVE::ModularMultiplier<modmul_type> +
            sventt::RadixEightSVE::TransformLength<std::uint64_t{1} << 6> +
            sventt::RadixEightSVE::StageLength<std::uint64_t{1} << 3>>>>;

using sve_friendly_column_kernel_type =
    sve_column_kernel_type<modulus_friendly_type, sve_modmul_friendly_type,
                           sve_m>;
using sve_friendly_column_no_scale_kernel_type =
    sve_column_kernel_type<modulus_friendly_type, sve_modmul_friendly_type, 1>;
using sve_friendly_row_kernel_type =
    sve_row_kernel_type<modulus_friendly_type, sve_modmul_friendly_type>;

using sve_friendly_generic_kernel_type = sventt::RecursiveNTT::Layer<
    sventt::RecursiveNTT::ModulusType<modulus_friendly_type> +
    sventt::RecursiveNTT::TransformLength<sve_m> +
    sventt::RecursiveNTT::OuterLayer<sventt::GenericSVE::Layer<
        sventt::GenericSVE::ModularMultiplier<sve_modmul_friendly_type> +
        sventt::GenericSVE::TransformLength<sve_m> +
        sventt::GenericSVE::InnerKernel<sve_friendly_column_kernel_type> +
        sventt::GenericSVE::BufferPadding<8> +
        sventt::GenericSVE::UnrollAmount<2> +
        sventt::GenericSVE::Transposition<
            sventt::TransposeParallelSVEInRegister::Layer<
                sventt::TransposeParallelSVEInRegister::BlockRows<8> +
                sventt::TransposeParallelSVEInRegister::BlockCols<64>>> +
        sventt::GenericSVE::InverseFactor<1> + sventt::GenericSVE::FuseTwiddle +
        sventt::GenericSVE::TwiddleMode<sventt::TwiddleTableMode::full>>> +
    sventt::RecursiveNTT::InnerKernel<sve_friendly_row_kernel_type>>;

using sve_friendly_generic_inverse_factor_kernel_type =
    sventt::RecursiveNTT::Layer<
        sventt::RecursiveNTT::ModulusType<modulus_friendly_type> +
        sventt::RecursiveNTT::TransformLength<sve_m> +
        sventt::RecursiveNTT::OuterLayer<sventt::GenericSVE::Layer<
            sventt::GenericSVE::ModularMultiplier<sve_modmul_friendly_type> +
            sventt::GenericSVE::TransformLength<sve_m> +
            sventt::GenericSVE::InnerKernel<
                sve_friendly_column_no_scale_kernel_type> +
            sventt::GenericSVE::BufferPadding<8> +
            sventt::GenericSVE::UnrollAmount<2> +
            sventt::GenericSVE::Transposition<
                sventt::TransposeParallelSVEInRegister::Layer<
                    sventt::TransposeParallelSVEInRegister::BlockRows<8> +
                    sventt::TransposeParallelSVEInRegister::BlockCols<64>>> +
            sventt::GenericSVE::InverseFactor<sve_m> +
            sventt::GenericSVE::FuseTwiddle +
            sventt::GenericSVE::TwiddleMode<sventt::TwiddleTableMode::full>>> +
        sventt::RecursiveNTT::InnerKernel<sve_friendly_row_kernel_type>>;

using sve_friendly_blocked_kernel_type = sventt::RecursiveNTT::Layer<
    sventt::RecursiveNTT::ModulusType<modulus_friendly_type> +
    sventt::RecursiveNTT::TransformLength<sve_m> +
    sventt::RecursiveNTT::OuterLayer<sventt::BlockedGenericSVE::Layer<
        sventt::BlockedGenericSVE::ModularMultiplier<sve_modmul_friendly_type> +
        sventt::BlockedGenericSVE::TransformLength<sve_m> +
        sventt::BlockedGenericSVE::InnerKernel<
            sve_friendly_column_kernel_type> +
        sventt::BlockedGenericSVE::BlockPadding<8> +
        sventt::BlockedGenericSVE::UnrollAmount<2> +
        sventt::BlockedGenericSVE::BlockRows<64> +
        sventt::BlockedGenericSVE::Transposition<
            sventt::TransposeSVEInRegister::Layer<
                sventt::TransposeSVEInRegister::BlockRows<8> +
                sventt::TransposeSVEInRegister::BlockCols<64>>> +
        sventt::BlockedGenericSVE::InverseFactor<1> +
        sventt::BlockedGenericSVE::FuseTwiddle +
        sventt::BlockedGenericSVE::TwiddleMode<
            sventt::TwiddleTableMode::full>>> +
    sventt::RecursiveNTT::InnerKernel<sve_friendly_row_kernel_type>>;

using sve_nonfriendly_column_kernel_type =
    sve_column_kernel_type<modulus_nonfriendly_type,
                           sve_modmul_nonfriendly_type, sve_m>;
using sve_nonfriendly_row_kernel_type =
    sve_row_kernel_type<modulus_nonfriendly_type, sve_modmul_nonfriendly_type>;
using sve_nonfriendly_blocked_kernel_type = sventt::RecursiveNTT::Layer<
    sventt::RecursiveNTT::ModulusType<modulus_nonfriendly_type> +
    sventt::RecursiveNTT::TransformLength<sve_m> +
    sventt::RecursiveNTT::OuterLayer<sventt::BlockedGenericSVE::Layer<
        sventt::BlockedGenericSVE::ModularMultiplier<
            sve_modmul_nonfriendly_type> +
        sventt::BlockedGenericSVE::TransformLength<sve_m> +
        sventt::BlockedGenericSVE::InnerKernel<
            sve_nonfriendly_column_kernel_type> +
        sventt::BlockedGenericSVE::BlockPadding<8> +
        sventt::BlockedGenericSVE::UnrollAmount<2> +
        sventt::BlockedGenericSVE::BlockRows<64> +
        sventt::BlockedGenericSVE::Transposition<
            sventt::TransposeSVEInRegister::Layer<
                sventt::TransposeSVEInRegister::BlockRows<8> +
                sventt::TransposeSVEInRegister::BlockCols<64>>> +
        sventt::BlockedGenericSVE::InverseFactor<1> +
        sventt::BlockedGenericSVE::FuseTwiddle +
        sventt::BlockedGenericSVE::TwiddleMode<
            sventt::TwiddleTableMode::full>>> +
    sventt::RecursiveNTT::InnerKernel<sve_nonfriendly_row_kernel_type>>;

TEST(Fusion, SVEFriendlyGeneric) {
  check_kernel<sve_friendly_generic_kernel_type>();
}

TEST(Fusion, SVEFriendlyGenericInverseFactor) {
  check_kernel<sve_friendly_generic_inverse_factor_kernel_type>();
}

TEST(Fusion, SVEFriendlyBlocked) {
  check_kernel<sve_friendly_blocked_kernel_type>();
}

TEST(Fusion, SVENonfriendlyBlocked) {
  check_kernel<sve_nonfriendly_blocked_kernel_type>();
}

#endif

#if defined(__AVX512F__)

using avx512_modmul_friendly_type =
    sventt::PAdic64AVX512<modulus_friendly_type>;
using avx512_modmul_nonfriendly_type =
    sventt::PAdic64AVX512<modulus_nonfriendly_type>;

constexpr std::uint64_t avx512_m{std::uint64_t{1} << 13};

template <class modulus_type_, class modmul_type, std::uint64_t inverse_factor>
using avx512_column_kernel_type = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type_> +
    sventt::IterativeNTT::TransformLength<std::uint64_t{1} << 7> +
    sventt::IterativeNTT::Layers<
        sventt::RadixEightAVX512::Layer<
            sventt::RadixEightAVX512::ModularMultiplier<modmul_type> +
            sventt::RadixEightAVX512::TransformLength<std::uint64_t{1} << 7> +
            sventt::RadixEightAVX512::StageLength<std::uint64_t{1} << 7>>,
        sventt::RadixFourAVX512::Layer<
            sventt::RadixFourAVX512::ModularMultiplier<modmul_type> +
            sventt::RadixFourAVX512::TransformLength<std::uint64_t{1} << 7> +
            sventt::RadixFourAVX512::StageLength<std::uint64_t{1} << 4>>,
        sventt::RadixFourAVX512::Layer<
            sventt::RadixFourAVX512::ModularMultiplier<modmul_type> +
            sventt::RadixFourAVX512::TransformLength<std::uint64_t{1} << 7> +
            sventt::RadixFourAVX512::StageLength<std::uint64_t{1} << 2> +
            sventt::RadixFourAVX512::InverseFactor<inverse_factor>>>>;

template <class modulus_type_, class modmul_type>
using avx512_row_kernel_type = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type_> +
    sventt::IterativeNTT::TransformLength<std::uint64_t{1} << 6> +
    sventt::IterativeNTT::Layers<
        sventt::RadixEightAVX512::Layer<
            sventt::RadixEightAVX512::ModularMultiplier<modmul_type> +
            sventt::RadixEightAVX512::TransformLength<std::uint64_t{1} << 6> +
            sventt::RadixEightAVX512::StageLength<std::uint64_t{1} << 6>>,
        sventt::RadixEightAVX512::Layer<
            sventt::RadixEightAVX512::ModularMultiplier<modmul_type> +
            sventt::RadixEightAVX512::TransformLength<std::uint64_t{1} << 6> +
            sventt::RadixEightAVX512::StageLength<std::uint64_t{1} << 3>>>>;

using avx512_friendly_column_kernel_type =
    avx512_column_kernel_type<modulus_friendly_type,
                              avx512_modmul_friendly_type, avx512_m>;
using avx512_friendly_column_no_scale_kernel_type =
    avx512_column_kernel_type<modulus_friendly_type,
                              avx512_modmul_friendly_type, 1>;
using avx512_friendly_row_kernel_type =
    avx512_row_kernel_type<modulus_friendly_type, avx512_modmul_friendly_type>;

using avx512_friendly_generic_kernel_type = sventt::RecursiveNTT::Layer<
    sventt::RecursiveNTT::ModulusType<modulus_friendly_type> +
    sventt::RecursiveNTT::TransformLength<avx512_m> +
    sventt::RecursiveNTT::OuterLayer<sventt::GenericAVX512::Layer<
        sventt::GenericAVX512::ModularMultiplier<avx512_modmul_friendly_type> +
        sventt::GenericAVX512::TransformLength<avx512_m> +
        sventt::GenericAVX512::InnerKernel<avx512_friendly_column_kernel_type> +
        sventt::GenericAVX512::BufferPadding<8> +
        sventt::GenericAVX512::UnrollAmount<2> +
        sventt::GenericAVX512::Transposition<
            sventt::TransposeParallelAVX512InRegister::Layer<
                sventt::TransposeParallelAVX512InRegister::BlockRows<8> +
                sventt::TransposeParallelAVX512InRegister::BlockCols<64>>> +
        sventt::GenericAVX512::InverseFactor<1> +
        sventt::GenericAVX512::FuseTwiddle +
        sventt::GenericAVX512::TwiddleMode<sventt::TwiddleTableMode::full>>> +
    sventt::RecursiveNTT::InnerKernel<avx512_friendly_row_kernel_type>>;

using avx512_friendly_generic_inverse_factor_kernel_type =
    sventt::RecursiveNTT::Layer<
        sventt::RecursiveNTT::ModulusType<modulus_friendly_type> +
        sventt::RecursiveNTT::TransformLength<avx512_m> +
        sventt::RecursiveNTT::OuterLayer<sventt::GenericAVX512::Layer<
            sventt::GenericAVX512::ModularMultiplier<
                avx512_modmul_friendly_type> +
            sventt::GenericAVX512::TransformLength<avx512_m> +
            sventt::GenericAVX512::InnerKernel<
                avx512_friendly_column_no_scale_kernel_type> +
            sventt::GenericAVX512::BufferPadding<8> +
            sventt::GenericAVX512::UnrollAmount<2> +
            sventt::GenericAVX512::Transposition<
                sventt::TransposeParallelAVX512InRegister::Layer<
                    sventt::TransposeParallelAVX512InRegister::BlockRows<8> +
                    sventt::TransposeParallelAVX512InRegister::BlockCols<64>>> +
            sventt::GenericAVX512::InverseFactor<avx512_m> +
            sventt::GenericAVX512::FuseTwiddle +
            sventt::GenericAVX512::TwiddleMode<
                sventt::TwiddleTableMode::full>>> +
        sventt::RecursiveNTT::InnerKernel<avx512_friendly_row_kernel_type>>;

using avx512_friendly_blocked_kernel_type = sventt::RecursiveNTT::Layer<
    sventt::RecursiveNTT::ModulusType<modulus_friendly_type> +
    sventt::RecursiveNTT::TransformLength<avx512_m> +
    sventt::RecursiveNTT::OuterLayer<sventt::BlockedGenericAVX512::Layer<
        sventt::BlockedGenericAVX512::ModularMultiplier<
            avx512_modmul_friendly_type> +
        sventt::BlockedGenericAVX512::TransformLength<avx512_m> +
        sventt::BlockedGenericAVX512::InnerKernel<
            avx512_friendly_column_kernel_type> +
        sventt::BlockedGenericAVX512::BlockPadding<8> +
        sventt::BlockedGenericAVX512::UnrollAmount<2> +
        sventt::BlockedGenericAVX512::BlockRows<64> +
        sventt::BlockedGenericAVX512::Transposition<
            sventt::TransposeAVX512InRegister::Layer<
                sventt::TransposeAVX512InRegister::BlockRows<8> +
                sventt::TransposeAVX512InRegister::BlockCols<64>>> +
        sventt::BlockedGenericAVX512::InverseFactor<1> +
        sventt::BlockedGenericAVX512::FuseTwiddle +
        sventt::BlockedGenericAVX512::TwiddleMode<
            sventt::TwiddleTableMode::full>>> +
    sventt::RecursiveNTT::InnerKernel<avx512_friendly_row_kernel_type>>;

using avx512_nonfriendly_column_kernel_type =
    avx512_column_kernel_type<modulus_nonfriendly_type,
                              avx512_modmul_nonfriendly_type, avx512_m>;
using avx512_nonfriendly_row_kernel_type =
    avx512_row_kernel_type<modulus_nonfriendly_type,
                           avx512_modmul_nonfriendly_type>;
using avx512_nonfriendly_blocked_kernel_type = sventt::RecursiveNTT::Layer<
    sventt::RecursiveNTT::ModulusType<modulus_nonfriendly_type> +
    sventt::RecursiveNTT::TransformLength<avx512_m> +
    sventt::RecursiveNTT::OuterLayer<sventt::BlockedGenericAVX512::Layer<
        sventt::BlockedGenericAVX512::ModularMultiplier<
            avx512_modmul_nonfriendly_type> +
        sventt::BlockedGenericAVX512::TransformLength<avx512_m> +
        sventt::BlockedGenericAVX512::InnerKernel<
            avx512_nonfriendly_column_kernel_type> +
        sventt::BlockedGenericAVX512::BlockPadding<8> +
        sventt::BlockedGenericAVX512::UnrollAmount<2> +
        sventt::BlockedGenericAVX512::BlockRows<64> +
        sventt::BlockedGenericAVX512::Transposition<
            sventt::TransposeAVX512InRegister::Layer<
                sventt::TransposeAVX512InRegister::BlockRows<8> +
                sventt::TransposeAVX512InRegister::BlockCols<64>>> +
        sventt::BlockedGenericAVX512::InverseFactor<1> +
        sventt::BlockedGenericAVX512::FuseTwiddle +
        sventt::BlockedGenericAVX512::TwiddleMode<
            sventt::TwiddleTableMode::full>>> +
    sventt::RecursiveNTT::InnerKernel<avx512_nonfriendly_row_kernel_type>>;

TEST(Fusion, AVX512FriendlyGeneric) {
  check_kernel<avx512_friendly_generic_kernel_type>();
}

TEST(Fusion, AVX512FriendlyGenericInverseFactor) {
  check_kernel<avx512_friendly_generic_inverse_factor_kernel_type>();
}

TEST(Fusion, AVX512FriendlyBlocked) {
  check_kernel<avx512_friendly_blocked_kernel_type>();
}

TEST(Fusion, AVX512NonfriendlyBlocked) {
  check_kernel<avx512_nonfriendly_blocked_kernel_type>();
}

#endif

} // namespace

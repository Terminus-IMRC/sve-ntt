// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2025 Yukimasa Sugizaki

#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include <sventt/sventt.hpp>

#include "ntt-reference.hpp"

namespace {

using modulus_type = sventt::Modulus::Layer<
    sventt::Modulus::ModulusValue<UINT64_C(0x3a00'0000'0000'0001)> +
    sventt::Modulus::Generator<UINT64_C(3)>>;
constexpr std::uint64_t N{modulus_type::get_modulus()};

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

#if defined(__ARM_NEON)
using asimd_padic_type = sventt::PAdic64ASIMD<modulus_type>;
using asimd_fixed_type = sventt::FixedPoint64ASIMD<modulus_type>;
using asimd_interleave_type = sventt::PAdicInterleave64ASIMD<modulus_type>;

template <class modmul_type, std::uint64_t M>
using InnerColumn128ASIMD = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type> +
    sventt::IterativeNTT::TransformLength<UINT64_C(128)> +
    sventt::IterativeNTT::Layers<
        sventt::RadixEightASIMD::Layer<
            sventt::RadixEightASIMD::ModularMultiplier<modmul_type> +
            sventt::RadixEightASIMD::TransformLength<UINT64_C(128)> +
            sventt::RadixEightASIMD::StageLength<UINT64_C(128)>>,
        sventt::RadixFourASIMD::Layer<
            sventt::RadixFourASIMD::ModularMultiplier<modmul_type> +
            sventt::RadixFourASIMD::TransformLength<UINT64_C(128)> +
            sventt::RadixFourASIMD::StageLength<UINT64_C(16)>>,
        sventt::RadixFourASIMD::Layer<
            sventt::RadixFourASIMD::ModularMultiplier<modmul_type> +
            sventt::RadixFourASIMD::TransformLength<UINT64_C(128)> +
            sventt::RadixFourASIMD::StageLength<UINT64_C(4)> +
            sventt::RadixFourASIMD::InverseFactor<M>>>>;

template <class modmul_type>
using Row64ASIMD = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type> +
    sventt::IterativeNTT::TransformLength<UINT64_C(64)> +
    sventt::IterativeNTT::Layers<
        sventt::RadixEightASIMD::Layer<
            sventt::RadixEightASIMD::ModularMultiplier<modmul_type> +
            sventt::RadixEightASIMD::TransformLength<UINT64_C(64)> +
            sventt::RadixEightASIMD::StageLength<UINT64_C(64)>>,
        sventt::RadixEightASIMD::Layer<
            sventt::RadixEightASIMD::ModularMultiplier<modmul_type> +
            sventt::RadixEightASIMD::TransformLength<UINT64_C(64)> +
            sventt::RadixEightASIMD::StageLength<UINT64_C(8)>>>>;

template <class modmul_type, sventt::TwiddleTableMode mode>
using ASIMDGenericKernel = sventt::RecursiveNTT::Layer<
    sventt::RecursiveNTT::ModulusType<modulus_type> +
    sventt::RecursiveNTT::TransformLength<UINT64_C(1) << 13> +
    sventt::RecursiveNTT::OuterLayer<sventt::GenericASIMD::Layer<
        sventt::GenericASIMD::ModularMultiplier<modmul_type> +
        sventt::GenericASIMD::TransformLength<UINT64_C(1) << 13> +
        sventt::GenericASIMD::InnerKernel<
            InnerColumn128ASIMD<modmul_type, UINT64_C(1) << 13>> +
        sventt::GenericASIMD::BufferPadding<8> +
        sventt::GenericASIMD::UnrollAmount<2> +
        sventt::GenericASIMD::Transposition<
            sventt::TransposeParallelASIMDInRegister::Layer<
                sventt::TransposeParallelASIMDInRegister::BlockRows<8> +
                sventt::TransposeParallelASIMDInRegister::BlockCols<64>>> +
        sventt::GenericASIMD::InverseFactor<1> +
        sventt::GenericASIMD::TwiddleMode<mode>>> +
    sventt::RecursiveNTT::InnerKernel<Row64ASIMD<modmul_type>> +
    sventt::RecursiveNTT::SeparateTwiddle>;

template <class modmul_type, sventt::TwiddleTableMode mode>
using ASIMDBlockedKernel = sventt::RecursiveNTT::Layer<
    sventt::RecursiveNTT::ModulusType<modulus_type> +
    sventt::RecursiveNTT::TransformLength<UINT64_C(1) << 13> +
    sventt::RecursiveNTT::OuterLayer<sventt::BlockedGenericASIMD::Layer<
        sventt::BlockedGenericASIMD::ModularMultiplier<modmul_type> +
        sventt::BlockedGenericASIMD::TransformLength<UINT64_C(1) << 13> +
        sventt::BlockedGenericASIMD::InnerKernel<
            InnerColumn128ASIMD<modmul_type, UINT64_C(1) << 13>> +
        sventt::BlockedGenericASIMD::BlockPadding<8> +
        sventt::BlockedGenericASIMD::UnrollAmount<2> +
        sventt::BlockedGenericASIMD::BlockRows<64> +
        sventt::BlockedGenericASIMD::Transposition<
            sventt::TransposeASIMDInRegister::Layer<
                sventt::TransposeASIMDInRegister::BlockRows<8> +
                sventt::TransposeASIMDInRegister::BlockCols<64>>> +
        sventt::BlockedGenericASIMD::InverseFactor<1> +
        sventt::BlockedGenericASIMD::TwiddleMode<mode>>> +
    sventt::RecursiveNTT::InnerKernel<Row64ASIMD<modmul_type>> +
    sventt::RecursiveNTT::SeparateTwiddle>;

template <class modmul_type, sventt::TwiddleTableMode mode>
using ASIMDOuterInverseKernel = sventt::RecursiveNTT::Layer<
    sventt::RecursiveNTT::ModulusType<modulus_type> +
    sventt::RecursiveNTT::TransformLength<UINT64_C(1) << 13> +
    sventt::RecursiveNTT::OuterLayer<sventt::GenericASIMD::Layer<
        sventt::GenericASIMD::ModularMultiplier<modmul_type> +
        sventt::GenericASIMD::TransformLength<UINT64_C(1) << 13> +
        sventt::GenericASIMD::InnerKernel<
            InnerColumn128ASIMD<modmul_type, UINT64_C(1)>> +
        sventt::GenericASIMD::BufferPadding<8> +
        sventt::GenericASIMD::UnrollAmount<2> +
        sventt::GenericASIMD::Transposition<
            sventt::TransposeParallelASIMDInRegister::Layer<
                sventt::TransposeParallelASIMDInRegister::BlockRows<8> +
                sventt::TransposeParallelASIMDInRegister::BlockCols<64>>> +
        sventt::GenericASIMD::InverseFactor<UINT64_C(1) << 13> +
        sventt::GenericASIMD::TwiddleMode<mode>>> +
    sventt::RecursiveNTT::InnerKernel<Row64ASIMD<modmul_type>>>;

template <class modmul_type>
using ASIMDRadixKernel = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type> +
    sventt::IterativeNTT::TransformLength<UINT64_C(2048)> +
    sventt::IterativeNTT::Layers<
        sventt::RadixTwoASIMD::Layer<
            sventt::RadixTwoASIMD::ModularMultiplier<modmul_type> +
            sventt::RadixTwoASIMD::TransformLength<UINT64_C(2048)> +
            sventt::RadixTwoASIMD::StageLength<UINT64_C(2048)> +
            sventt::RadixTwoASIMD::InverseFactor<UINT64_C(1)> +
            sventt::RadixTwoASIMD::TwiddleMode<
                sventt::TwiddleTableMode::precomputed_only>>,
        sventt::RadixEightASIMD::Layer<
            sventt::RadixEightASIMD::ModularMultiplier<modmul_type> +
            sventt::RadixEightASIMD::TransformLength<UINT64_C(2048)> +
            sventt::RadixEightASIMD::StageLength<UINT64_C(1024)> +
            sventt::RadixEightASIMD::InverseFactor<UINT64_C(1)> +
            sventt::RadixEightASIMD::TwiddleMode<
                sventt::TwiddleTableMode::precomputed_only>>,
        sventt::RadixEightASIMD::Layer<
            sventt::RadixEightASIMD::ModularMultiplier<modmul_type> +
            sventt::RadixEightASIMD::TransformLength<UINT64_C(2048)> +
            sventt::RadixEightASIMD::StageLength<UINT64_C(128)> +
            sventt::RadixEightASIMD::InverseFactor<UINT64_C(1)> +
            sventt::RadixEightASIMD::TwiddleMode<
                sventt::TwiddleTableMode::precomputed_only>>,
        sventt::RadixFourASIMD::Layer<
            sventt::RadixFourASIMD::ModularMultiplier<modmul_type> +
            sventt::RadixFourASIMD::TransformLength<UINT64_C(2048)> +
            sventt::RadixFourASIMD::StageLength<UINT64_C(16)> +
            sventt::RadixFourASIMD::InverseFactor<UINT64_C(1)> +
            sventt::RadixFourASIMD::TwiddleMode<
                sventt::TwiddleTableMode::precomputed_only>>,
        sventt::RadixFourASIMD::Layer<
            sventt::RadixFourASIMD::ModularMultiplier<modmul_type> +
            sventt::RadixFourASIMD::TransformLength<UINT64_C(2048)> +
            sventt::RadixFourASIMD::StageLength<UINT64_C(4)> +
            sventt::RadixFourASIMD::InverseFactor<UINT64_C(2048)> +
            sventt::RadixFourASIMD::TwiddleMode<
                sventt::TwiddleTableMode::precomputed_only>>>>;

template <class modmul_type>
using ASIMDRadixEightLastKernel = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type> +
    sventt::IterativeNTT::TransformLength<UINT64_C(4096)> +
    sventt::IterativeNTT::Layers<
        sventt::RadixTwoASIMD::Layer<
            sventt::RadixTwoASIMD::ModularMultiplier<modmul_type> +
            sventt::RadixTwoASIMD::TransformLength<UINT64_C(4096)> +
            sventt::RadixTwoASIMD::StageLength<UINT64_C(4096)> +
            sventt::RadixTwoASIMD::InverseFactor<UINT64_C(1)> +
            sventt::RadixTwoASIMD::TwiddleMode<
                sventt::TwiddleTableMode::precomputed_only>>,
        sventt::RadixFourASIMD::Layer<
            sventt::RadixFourASIMD::ModularMultiplier<modmul_type> +
            sventt::RadixFourASIMD::TransformLength<UINT64_C(4096)> +
            sventt::RadixFourASIMD::StageLength<UINT64_C(2048)> +
            sventt::RadixFourASIMD::InverseFactor<UINT64_C(1)> +
            sventt::RadixFourASIMD::TwiddleMode<
                sventt::TwiddleTableMode::precomputed_only>>,
        sventt::RadixEightASIMD::Layer<
            sventt::RadixEightASIMD::ModularMultiplier<modmul_type> +
            sventt::RadixEightASIMD::TransformLength<UINT64_C(4096)> +
            sventt::RadixEightASIMD::StageLength<UINT64_C(512)> +
            sventt::RadixEightASIMD::InverseFactor<UINT64_C(1)> +
            sventt::RadixEightASIMD::TwiddleMode<
                sventt::TwiddleTableMode::precomputed_only>>,
        sventt::RadixEightASIMD::Layer<
            sventt::RadixEightASIMD::ModularMultiplier<modmul_type> +
            sventt::RadixEightASIMD::TransformLength<UINT64_C(4096)> +
            sventt::RadixEightASIMD::StageLength<UINT64_C(64)> +
            sventt::RadixEightASIMD::InverseFactor<UINT64_C(1)> +
            sventt::RadixEightASIMD::TwiddleMode<
                sventt::TwiddleTableMode::precomputed_only>>,
        sventt::RadixEightASIMD::Layer<
            sventt::RadixEightASIMD::ModularMultiplier<modmul_type> +
            sventt::RadixEightASIMD::TransformLength<UINT64_C(4096)> +
            sventt::RadixEightASIMD::StageLength<UINT64_C(8)> +
            sventt::RadixEightASIMD::InverseFactor<UINT64_C(4096)> +
            sventt::RadixEightASIMD::TwiddleMode<
                sventt::TwiddleTableMode::precomputed_only>>>>;
#endif

#if defined(__ARM_FEATURE_SVE) && __ARM_FEATURE_SVE_BITS != 0
using sve_padic_type = sventt::PAdic64SVE<modulus_type>;
using sve_fixed_type = sventt::FixedPoint64SVE<modulus_type>;

template <class modmul_type, std::uint64_t M>
using InnerColumn128SVE = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type> +
    sventt::IterativeNTT::TransformLength<UINT64_C(128)> +
    sventt::IterativeNTT::Layers<
        sventt::RadixEightSVE::Layer<
            sventt::RadixEightSVE::ModularMultiplier<modmul_type> +
            sventt::RadixEightSVE::TransformLength<UINT64_C(128)> +
            sventt::RadixEightSVE::StageLength<UINT64_C(128)>>,
        sventt::RadixFourSVE::Layer<
            sventt::RadixFourSVE::ModularMultiplier<modmul_type> +
            sventt::RadixFourSVE::TransformLength<UINT64_C(128)> +
            sventt::RadixFourSVE::StageLength<UINT64_C(16)>>,
        sventt::RadixFourSVE::Layer<
            sventt::RadixFourSVE::ModularMultiplier<modmul_type> +
            sventt::RadixFourSVE::TransformLength<UINT64_C(128)> +
            sventt::RadixFourSVE::StageLength<UINT64_C(4)> +
            sventt::RadixFourSVE::InverseFactor<M>>>>;

template <class modmul_type>
using Row64SVE = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type> +
    sventt::IterativeNTT::TransformLength<UINT64_C(64)> +
    sventt::IterativeNTT::Layers<
        sventt::RadixEightSVE::Layer<
            sventt::RadixEightSVE::ModularMultiplier<modmul_type> +
            sventt::RadixEightSVE::TransformLength<UINT64_C(64)> +
            sventt::RadixEightSVE::StageLength<UINT64_C(64)>>,
        sventt::RadixEightSVE::Layer<
            sventt::RadixEightSVE::ModularMultiplier<modmul_type> +
            sventt::RadixEightSVE::TransformLength<UINT64_C(64)> +
            sventt::RadixEightSVE::StageLength<UINT64_C(8)>>>>;

template <class modmul_type, sventt::TwiddleTableMode mode>
using SVEGenericKernel = sventt::RecursiveNTT::Layer<
    sventt::RecursiveNTT::ModulusType<modulus_type> +
    sventt::RecursiveNTT::TransformLength<UINT64_C(1) << 13> +
    sventt::RecursiveNTT::OuterLayer<sventt::GenericSVE::Layer<
        sventt::GenericSVE::ModularMultiplier<modmul_type> +
        sventt::GenericSVE::TransformLength<UINT64_C(1) << 13> +
        sventt::GenericSVE::InnerKernel<
            InnerColumn128SVE<modmul_type, UINT64_C(1) << 13>> +
        sventt::GenericSVE::BufferPadding<8> +
        sventt::GenericSVE::UnrollAmount<2> +
        sventt::GenericSVE::Transposition<
            sventt::TransposeParallelSVEInRegister::Layer<
                sventt::TransposeParallelSVEInRegister::BlockRows<8> +
                sventt::TransposeParallelSVEInRegister::BlockCols<64>>> +
        sventt::GenericSVE::InverseFactor<1> +
        sventt::GenericSVE::TwiddleMode<mode>>> +
    sventt::RecursiveNTT::InnerKernel<Row64SVE<modmul_type>> +
    sventt::RecursiveNTT::SeparateTwiddle>;

template <class modmul_type, sventt::TwiddleTableMode mode>
using SVEOuterInverseKernel = sventt::RecursiveNTT::Layer<
    sventt::RecursiveNTT::ModulusType<modulus_type> +
    sventt::RecursiveNTT::TransformLength<UINT64_C(1) << 13> +
    sventt::RecursiveNTT::OuterLayer<sventt::GenericSVE::Layer<
        sventt::GenericSVE::ModularMultiplier<modmul_type> +
        sventt::GenericSVE::TransformLength<UINT64_C(1) << 13> +
        sventt::GenericSVE::InnerKernel<
            InnerColumn128SVE<modmul_type, UINT64_C(1)>> +
        sventt::GenericSVE::BufferPadding<8> +
        sventt::GenericSVE::UnrollAmount<2> +
        sventt::GenericSVE::Transposition<
            sventt::TransposeParallelSVEInRegister::Layer<
                sventt::TransposeParallelSVEInRegister::BlockRows<8> +
                sventt::TransposeParallelSVEInRegister::BlockCols<64>>> +
        sventt::GenericSVE::InverseFactor<UINT64_C(1) << 13> +
        sventt::GenericSVE::TwiddleMode<mode>>> +
    sventt::RecursiveNTT::InnerKernel<Row64SVE<modmul_type>>>;

template <class modmul_type, sventt::TwiddleTableMode mode>
using SVEBlockedKernel = sventt::RecursiveNTT::Layer<
    sventt::RecursiveNTT::ModulusType<modulus_type> +
    sventt::RecursiveNTT::TransformLength<UINT64_C(1) << 13> +
    sventt::RecursiveNTT::OuterLayer<sventt::BlockedGenericSVE::Layer<
        sventt::BlockedGenericSVE::ModularMultiplier<modmul_type> +
        sventt::BlockedGenericSVE::TransformLength<UINT64_C(1) << 13> +
        sventt::BlockedGenericSVE::InnerKernel<
            InnerColumn128SVE<modmul_type, UINT64_C(1) << 13>> +
        sventt::BlockedGenericSVE::BlockPadding<8> +
        sventt::BlockedGenericSVE::UnrollAmount<2> +
        sventt::BlockedGenericSVE::BlockRows<64> +
        sventt::BlockedGenericSVE::Transposition<
            sventt::TransposeSVEInRegister::Layer<
                sventt::TransposeSVEInRegister::BlockRows<8> +
                sventt::TransposeSVEInRegister::BlockCols<64>>> +
        sventt::BlockedGenericSVE::InverseFactor<1> +
        sventt::BlockedGenericSVE::TwiddleMode<mode>>> +
    sventt::RecursiveNTT::InnerKernel<Row64SVE<modmul_type>> +
    sventt::RecursiveNTT::SeparateTwiddle>;

template <class modmul_type>
using SVERadixKernel = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type> +
    sventt::IterativeNTT::TransformLength<UINT64_C(2048)> +
    sventt::IterativeNTT::Layers<
        sventt::RadixTwoSVE::Layer<
            sventt::RadixTwoSVE::ModularMultiplier<modmul_type> +
            sventt::RadixTwoSVE::TransformLength<UINT64_C(2048)> +
            sventt::RadixTwoSVE::StageLength<UINT64_C(2048)> +
            sventt::RadixTwoSVE::InverseFactor<UINT64_C(1)> +
            sventt::RadixTwoSVE::TwiddleMode<
                sventt::TwiddleTableMode::precomputed_only>>,
        sventt::RadixEightSVE::Layer<
            sventt::RadixEightSVE::ModularMultiplier<modmul_type> +
            sventt::RadixEightSVE::TransformLength<UINT64_C(2048)> +
            sventt::RadixEightSVE::StageLength<UINT64_C(1024)> +
            sventt::RadixEightSVE::InverseFactor<UINT64_C(1)> +
            sventt::RadixEightSVE::TwiddleMode<
                sventt::TwiddleTableMode::precomputed_only>>,
        sventt::RadixEightSVE::Layer<
            sventt::RadixEightSVE::ModularMultiplier<modmul_type> +
            sventt::RadixEightSVE::TransformLength<UINT64_C(2048)> +
            sventt::RadixEightSVE::StageLength<UINT64_C(128)> +
            sventt::RadixEightSVE::InverseFactor<UINT64_C(1)> +
            sventt::RadixEightSVE::TwiddleMode<
                sventt::TwiddleTableMode::precomputed_only>>,
        sventt::RadixFourSVE::Layer<
            sventt::RadixFourSVE::ModularMultiplier<modmul_type> +
            sventt::RadixFourSVE::TransformLength<UINT64_C(2048)> +
            sventt::RadixFourSVE::StageLength<UINT64_C(16)> +
            sventt::RadixFourSVE::InverseFactor<UINT64_C(1)> +
            sventt::RadixFourSVE::TwiddleMode<
                sventt::TwiddleTableMode::precomputed_only>>,
        sventt::RadixFourSVE::Layer<
            sventt::RadixFourSVE::ModularMultiplier<modmul_type> +
            sventt::RadixFourSVE::TransformLength<UINT64_C(2048)> +
            sventt::RadixFourSVE::StageLength<UINT64_C(4)> +
            sventt::RadixFourSVE::InverseFactor<UINT64_C(2048)> +
            sventt::RadixFourSVE::TwiddleMode<
                sventt::TwiddleTableMode::precomputed_only>>>>;

template <class modmul_type>
using SVERadixEightLastKernel = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type> +
    sventt::IterativeNTT::TransformLength<UINT64_C(4096)> +
    sventt::IterativeNTT::Layers<
        sventt::RadixTwoSVE::Layer<
            sventt::RadixTwoSVE::ModularMultiplier<modmul_type> +
            sventt::RadixTwoSVE::TransformLength<UINT64_C(4096)> +
            sventt::RadixTwoSVE::StageLength<UINT64_C(4096)> +
            sventt::RadixTwoSVE::InverseFactor<UINT64_C(1)> +
            sventt::RadixTwoSVE::TwiddleMode<
                sventt::TwiddleTableMode::precomputed_only>>,
        sventt::RadixFourSVE::Layer<
            sventt::RadixFourSVE::ModularMultiplier<modmul_type> +
            sventt::RadixFourSVE::TransformLength<UINT64_C(4096)> +
            sventt::RadixFourSVE::StageLength<UINT64_C(2048)> +
            sventt::RadixFourSVE::InverseFactor<UINT64_C(1)> +
            sventt::RadixFourSVE::TwiddleMode<
                sventt::TwiddleTableMode::precomputed_only>>,
        sventt::RadixEightSVE::Layer<
            sventt::RadixEightSVE::ModularMultiplier<modmul_type> +
            sventt::RadixEightSVE::TransformLength<UINT64_C(4096)> +
            sventt::RadixEightSVE::StageLength<UINT64_C(512)> +
            sventt::RadixEightSVE::InverseFactor<UINT64_C(1)> +
            sventt::RadixEightSVE::TwiddleMode<
                sventt::TwiddleTableMode::precomputed_only>>,
        sventt::RadixEightSVE::Layer<
            sventt::RadixEightSVE::ModularMultiplier<modmul_type> +
            sventt::RadixEightSVE::TransformLength<UINT64_C(4096)> +
            sventt::RadixEightSVE::StageLength<UINT64_C(64)> +
            sventt::RadixEightSVE::InverseFactor<UINT64_C(1)> +
            sventt::RadixEightSVE::TwiddleMode<
                sventt::TwiddleTableMode::precomputed_only>>,
        sventt::RadixEightSVE::Layer<
            sventt::RadixEightSVE::ModularMultiplier<modmul_type> +
            sventt::RadixEightSVE::TransformLength<UINT64_C(4096)> +
            sventt::RadixEightSVE::StageLength<UINT64_C(8)> +
            sventt::RadixEightSVE::InverseFactor<UINT64_C(4096)> +
            sventt::RadixEightSVE::TwiddleMode<
                sventt::TwiddleTableMode::precomputed_only>>>>;

template <class modmul_type> void verify_reconstruct_sve() {
  constexpr std::uint64_t cntd{sventt::cntd};
  const svbool_t ptrue{svptrue_b8()};
  std::vector<std::uint64_t> values(cntd);

  for (std::uint64_t b :
       {UINT64_C(0), UINT64_C(1), UINT64_C(2), UINT64_C(3), N - 2, N - 1}) {
    const std::uint64_t b_rep{modmul_type::to_montgomery(b)};
    for (std::uint64_t i{}; i < cntd; ++i) {
      values[i] = b_rep;
    }
    const svuint64_t vb{svld1(ptrue, values.data())};
    const svuint64_t vbp{modmul_type::precompute(vb)};
    const svuint64_t recovered{modmul_type::reconstruct(vbp)};
    std::vector<std::uint64_t> out(cntd);
    svst1(ptrue, out.data(), recovered);
    for (std::uint64_t i{}; i < cntd; ++i) {
      EXPECT_EQ(out[i], b_rep);
    }
    EXPECT_EQ(modmul_type::reconstruct(modmul_type::precompute(b_rep)), b_rep);
  }
}

TEST(SVEReconstruct, PAdic64) { verify_reconstruct_sve<sve_padic_type>(); }
TEST(SVEReconstruct, FixedPoint64) { verify_reconstruct_sve<sve_fixed_type>(); }
#endif

#if defined(__AVX512F__)
using avx512_padic_type = sventt::PAdic64AVX512<modulus_type>;
using avx512_fixed_type = sventt::FixedPoint64AVX512<modulus_type>;
using avx512_interleave_type = sventt::PAdicInterleave64AVX512<modulus_type>;

template <class modmul_type, std::uint64_t M>
using InnerColumn128AVX512 = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type> +
    sventt::IterativeNTT::TransformLength<UINT64_C(128)> +
    sventt::IterativeNTT::Layers<
        sventt::RadixEightAVX512::Layer<
            sventt::RadixEightAVX512::ModularMultiplier<modmul_type> +
            sventt::RadixEightAVX512::TransformLength<UINT64_C(128)> +
            sventt::RadixEightAVX512::StageLength<UINT64_C(128)>>,
        sventt::RadixFourAVX512::Layer<
            sventt::RadixFourAVX512::ModularMultiplier<modmul_type> +
            sventt::RadixFourAVX512::TransformLength<UINT64_C(128)> +
            sventt::RadixFourAVX512::StageLength<UINT64_C(16)>>,
        sventt::RadixFourAVX512::Layer<
            sventt::RadixFourAVX512::ModularMultiplier<modmul_type> +
            sventt::RadixFourAVX512::TransformLength<UINT64_C(128)> +
            sventt::RadixFourAVX512::StageLength<UINT64_C(4)> +
            sventt::RadixFourAVX512::InverseFactor<M>>>>;

template <class modmul_type>
using Row64AVX512 = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type> +
    sventt::IterativeNTT::TransformLength<UINT64_C(64)> +
    sventt::IterativeNTT::Layers<
        sventt::RadixEightAVX512::Layer<
            sventt::RadixEightAVX512::ModularMultiplier<modmul_type> +
            sventt::RadixEightAVX512::TransformLength<UINT64_C(64)> +
            sventt::RadixEightAVX512::StageLength<UINT64_C(64)>>,
        sventt::RadixEightAVX512::Layer<
            sventt::RadixEightAVX512::ModularMultiplier<modmul_type> +
            sventt::RadixEightAVX512::TransformLength<UINT64_C(64)> +
            sventt::RadixEightAVX512::StageLength<UINT64_C(8)>>>>;

template <class modmul_type, sventt::TwiddleTableMode mode>
using AVX512GenericKernel = sventt::RecursiveNTT::Layer<
    sventt::RecursiveNTT::ModulusType<modulus_type> +
    sventt::RecursiveNTT::TransformLength<UINT64_C(1) << 13> +
    sventt::RecursiveNTT::OuterLayer<sventt::GenericAVX512::Layer<
        sventt::GenericAVX512::ModularMultiplier<modmul_type> +
        sventt::GenericAVX512::TransformLength<UINT64_C(1) << 13> +
        sventt::GenericAVX512::InnerKernel<
            InnerColumn128AVX512<modmul_type, UINT64_C(1) << 13>> +
        sventt::GenericAVX512::BufferPadding<8> +
        sventt::GenericAVX512::UnrollAmount<2> +
        sventt::GenericAVX512::Transposition<
            sventt::TransposeParallelAVX512InRegister::Layer<
                sventt::TransposeParallelAVX512InRegister::BlockRows<8> +
                sventt::TransposeParallelAVX512InRegister::BlockCols<64>>> +
        sventt::GenericAVX512::InverseFactor<1> +
        sventt::GenericAVX512::TwiddleMode<mode>>> +
    sventt::RecursiveNTT::InnerKernel<Row64AVX512<modmul_type>> +
    sventt::RecursiveNTT::SeparateTwiddle>;

template <class modmul_type, sventt::TwiddleTableMode mode>
using AVX512BlockedKernel = sventt::RecursiveNTT::Layer<
    sventt::RecursiveNTT::ModulusType<modulus_type> +
    sventt::RecursiveNTT::TransformLength<UINT64_C(1) << 13> +
    sventt::RecursiveNTT::OuterLayer<sventt::BlockedGenericAVX512::Layer<
        sventt::BlockedGenericAVX512::ModularMultiplier<modmul_type> +
        sventt::BlockedGenericAVX512::TransformLength<UINT64_C(1) << 13> +
        sventt::BlockedGenericAVX512::InnerKernel<
            InnerColumn128AVX512<modmul_type, UINT64_C(1) << 13>> +
        sventt::BlockedGenericAVX512::BlockPadding<8> +
        sventt::BlockedGenericAVX512::UnrollAmount<2> +
        sventt::BlockedGenericAVX512::BlockRows<64> +
        sventt::BlockedGenericAVX512::Transposition<
            sventt::TransposeAVX512InRegister::Layer<
                sventt::TransposeAVX512InRegister::BlockRows<8> +
                sventt::TransposeAVX512InRegister::BlockCols<64>>> +
        sventt::BlockedGenericAVX512::InverseFactor<1> +
        sventt::BlockedGenericAVX512::TwiddleMode<mode>>> +
    sventt::RecursiveNTT::InnerKernel<Row64AVX512<modmul_type>> +
    sventt::RecursiveNTT::SeparateTwiddle>;

template <class modmul_type, sventt::TwiddleTableMode mode>
using AVX512OuterInverseKernel = sventt::RecursiveNTT::Layer<
    sventt::RecursiveNTT::ModulusType<modulus_type> +
    sventt::RecursiveNTT::TransformLength<UINT64_C(1) << 13> +
    sventt::RecursiveNTT::OuterLayer<sventt::GenericAVX512::Layer<
        sventt::GenericAVX512::ModularMultiplier<modmul_type> +
        sventt::GenericAVX512::TransformLength<UINT64_C(1) << 13> +
        sventt::GenericAVX512::InnerKernel<
            InnerColumn128AVX512<modmul_type, UINT64_C(1)>> +
        sventt::GenericAVX512::BufferPadding<8> +
        sventt::GenericAVX512::UnrollAmount<2> +
        sventt::GenericAVX512::Transposition<
            sventt::TransposeParallelAVX512InRegister::Layer<
                sventt::TransposeParallelAVX512InRegister::BlockRows<8> +
                sventt::TransposeParallelAVX512InRegister::BlockCols<64>>> +
        sventt::GenericAVX512::InverseFactor<UINT64_C(1) << 13> +
        sventt::GenericAVX512::TwiddleMode<mode>>> +
    sventt::RecursiveNTT::InnerKernel<Row64AVX512<modmul_type>>>;

template <class modmul_type>
using AVX512RadixKernel = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type> +
    sventt::IterativeNTT::TransformLength<UINT64_C(2048)> +
    sventt::IterativeNTT::Layers<
        sventt::RadixTwoAVX512::Layer<
            sventt::RadixTwoAVX512::ModularMultiplier<modmul_type> +
            sventt::RadixTwoAVX512::TransformLength<UINT64_C(2048)> +
            sventt::RadixTwoAVX512::StageLength<UINT64_C(2048)> +
            sventt::RadixTwoAVX512::InverseFactor<UINT64_C(1)> +
            sventt::RadixTwoAVX512::TwiddleMode<
                sventt::TwiddleTableMode::precomputed_only>>,
        sventt::RadixEightAVX512::Layer<
            sventt::RadixEightAVX512::ModularMultiplier<modmul_type> +
            sventt::RadixEightAVX512::TransformLength<UINT64_C(2048)> +
            sventt::RadixEightAVX512::StageLength<UINT64_C(1024)> +
            sventt::RadixEightAVX512::InverseFactor<UINT64_C(1)> +
            sventt::RadixEightAVX512::TwiddleMode<
                sventt::TwiddleTableMode::precomputed_only>>,
        sventt::RadixEightAVX512::Layer<
            sventt::RadixEightAVX512::ModularMultiplier<modmul_type> +
            sventt::RadixEightAVX512::TransformLength<UINT64_C(2048)> +
            sventt::RadixEightAVX512::StageLength<UINT64_C(128)> +
            sventt::RadixEightAVX512::InverseFactor<UINT64_C(1)> +
            sventt::RadixEightAVX512::TwiddleMode<
                sventt::TwiddleTableMode::precomputed_only>>,
        sventt::RadixFourAVX512::Layer<
            sventt::RadixFourAVX512::ModularMultiplier<modmul_type> +
            sventt::RadixFourAVX512::TransformLength<UINT64_C(2048)> +
            sventt::RadixFourAVX512::StageLength<UINT64_C(16)> +
            sventt::RadixFourAVX512::InverseFactor<UINT64_C(1)> +
            sventt::RadixFourAVX512::TwiddleMode<
                sventt::TwiddleTableMode::precomputed_only>>,
        sventt::RadixFourAVX512::Layer<
            sventt::RadixFourAVX512::ModularMultiplier<modmul_type> +
            sventt::RadixFourAVX512::TransformLength<UINT64_C(2048)> +
            sventt::RadixFourAVX512::StageLength<UINT64_C(4)> +
            sventt::RadixFourAVX512::InverseFactor<UINT64_C(2048)> +
            sventt::RadixFourAVX512::TwiddleMode<
                sventt::TwiddleTableMode::precomputed_only>>>>;

template <class modmul_type>
using AVX512RadixEightLastKernel = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type> +
    sventt::IterativeNTT::TransformLength<UINT64_C(4096)> +
    sventt::IterativeNTT::Layers<
        sventt::RadixTwoAVX512::Layer<
            sventt::RadixTwoAVX512::ModularMultiplier<modmul_type> +
            sventt::RadixTwoAVX512::TransformLength<UINT64_C(4096)> +
            sventt::RadixTwoAVX512::StageLength<UINT64_C(4096)> +
            sventt::RadixTwoAVX512::InverseFactor<UINT64_C(1)> +
            sventt::RadixTwoAVX512::TwiddleMode<
                sventt::TwiddleTableMode::precomputed_only>>,
        sventt::RadixFourAVX512::Layer<
            sventt::RadixFourAVX512::ModularMultiplier<modmul_type> +
            sventt::RadixFourAVX512::TransformLength<UINT64_C(4096)> +
            sventt::RadixFourAVX512::StageLength<UINT64_C(2048)> +
            sventt::RadixFourAVX512::InverseFactor<UINT64_C(1)> +
            sventt::RadixFourAVX512::TwiddleMode<
                sventt::TwiddleTableMode::precomputed_only>>,
        sventt::RadixEightAVX512::Layer<
            sventt::RadixEightAVX512::ModularMultiplier<modmul_type> +
            sventt::RadixEightAVX512::TransformLength<UINT64_C(4096)> +
            sventt::RadixEightAVX512::StageLength<UINT64_C(512)> +
            sventt::RadixEightAVX512::InverseFactor<UINT64_C(1)> +
            sventt::RadixEightAVX512::TwiddleMode<
                sventt::TwiddleTableMode::precomputed_only>>,
        sventt::RadixEightAVX512::Layer<
            sventt::RadixEightAVX512::ModularMultiplier<modmul_type> +
            sventt::RadixEightAVX512::TransformLength<UINT64_C(4096)> +
            sventt::RadixEightAVX512::StageLength<UINT64_C(64)> +
            sventt::RadixEightAVX512::InverseFactor<UINT64_C(1)> +
            sventt::RadixEightAVX512::TwiddleMode<
                sventt::TwiddleTableMode::precomputed_only>>,
        sventt::RadixEightAVX512::Layer<
            sventt::RadixEightAVX512::ModularMultiplier<modmul_type> +
            sventt::RadixEightAVX512::TransformLength<UINT64_C(4096)> +
            sventt::RadixEightAVX512::StageLength<UINT64_C(8)> +
            sventt::RadixEightAVX512::InverseFactor<UINT64_C(4096)> +
            sventt::RadixEightAVX512::TwiddleMode<
                sventt::TwiddleTableMode::precomputed_only>>>>;
#endif

} // namespace

#ifdef __ARM_NEON
TEST(TwiddleCompressionISA, ASIMDFull) {
  verify_kernel<
      ASIMDGenericKernel<asimd_padic_type, sventt::TwiddleTableMode::full>>(
      "asimd full");
}
TEST(TwiddleCompressionISA, ASIMDMultiplierOnly) {
  verify_kernel<ASIMDGenericKernel<asimd_padic_type,
                                   sventt::TwiddleTableMode::multiplier_only>>(
      "asimd multiplier_only");
}
TEST(TwiddleCompressionISA, ASIMDPrecomputedOnly) {
  verify_kernel<ASIMDGenericKernel<asimd_padic_type,
                                   sventt::TwiddleTableMode::precomputed_only>>(
      "asimd precomputed_only");
}
TEST(TwiddleCompressionISA, ASIMDRowFactor) {
  verify_kernel<ASIMDGenericKernel<asimd_padic_type,
                                   sventt::TwiddleTableMode::row_factor>>(
      "asimd row_factor");
}
TEST(TwiddleCompressionISA, ASIMDFixedPrecomputedOnly) {
  verify_kernel<ASIMDGenericKernel<asimd_fixed_type,
                                   sventt::TwiddleTableMode::precomputed_only>>(
      "asimd fixed precomputed_only");
}
TEST(TwiddleCompressionISA, ASIMDInterleaveMultiplierOnly) {
  verify_kernel<ASIMDGenericKernel<asimd_interleave_type,
                                   sventt::TwiddleTableMode::multiplier_only>>(
      "asimd interleave multiplier_only");
}
TEST(TwiddleCompressionISA, ASIMDBlockedPrecomputedOnly) {
  verify_kernel<ASIMDBlockedKernel<asimd_padic_type,
                                   sventt::TwiddleTableMode::precomputed_only>>(
      "asimd blocked precomputed_only");
}
TEST(TwiddleCompressionISA, ASIMDOuterInversePrecomputedOnly) {
  verify_kernel<ASIMDOuterInverseKernel<
      asimd_padic_type, sventt::TwiddleTableMode::precomputed_only>>(
      "asimd outer inverse precomputed_only");
}
TEST(TwiddleCompressionISA, ASIMDRadixCompressed) {
  verify_kernel<ASIMDRadixKernel<asimd_padic_type>>("asimd radix compressed");
}
TEST(TwiddleCompressionISA, ASIMDRadixEightLastCompressed) {
  verify_kernel<ASIMDRadixEightLastKernel<asimd_padic_type>>(
      "asimd radix-eight-last compressed");
}
#endif

#ifdef __ARM_FEATURE_SVE
#if __ARM_FEATURE_SVE_BITS != 0
TEST(TwiddleCompressionISA, SVEFull) {
  verify_kernel<
      SVEGenericKernel<sve_padic_type, sventt::TwiddleTableMode::full>>(
      "sve full");
}
TEST(TwiddleCompressionISA, SVEMultiplierOnly) {
  verify_kernel<SVEGenericKernel<sve_padic_type,
                                 sventt::TwiddleTableMode::multiplier_only>>(
      "sve multiplier_only");
}
TEST(TwiddleCompressionISA, SVEPrecomputedOnly) {
  verify_kernel<SVEGenericKernel<sve_padic_type,
                                 sventt::TwiddleTableMode::precomputed_only>>(
      "sve precomputed_only");
}
TEST(TwiddleCompressionISA, SVERowFactor) {
  verify_kernel<
      SVEGenericKernel<sve_padic_type, sventt::TwiddleTableMode::row_factor>>(
      "sve row_factor");
}
TEST(TwiddleCompressionISA, SVEBlockedPrecomputedOnly) {
  verify_kernel<SVEBlockedKernel<sve_padic_type,
                                 sventt::TwiddleTableMode::precomputed_only>>(
      "sve blocked precomputed_only");
}
TEST(TwiddleCompressionISA, SVEOuterInversePrecomputedOnly) {
  verify_kernel<SVEOuterInverseKernel<
      sve_padic_type, sventt::TwiddleTableMode::precomputed_only>>(
      "sve outer inverse precomputed_only");
}
TEST(TwiddleCompressionISA, SVERadixCompressed) {
  verify_kernel<SVERadixKernel<sve_padic_type>>("sve radix compressed");
}
TEST(TwiddleCompressionISA, SVERadixEightLastCompressed) {
  verify_kernel<SVERadixEightLastKernel<sve_padic_type>>(
      "sve radix-eight-last compressed");
}
#endif
#endif

#ifdef __AVX512F__
TEST(TwiddleCompressionISA, AVX512Full) {
  verify_kernel<
      AVX512GenericKernel<avx512_padic_type, sventt::TwiddleTableMode::full>>(
      "avx512 full");
}
TEST(TwiddleCompressionISA, AVX512MultiplierOnly) {
  verify_kernel<AVX512GenericKernel<avx512_padic_type,
                                    sventt::TwiddleTableMode::multiplier_only>>(
      "avx512 multiplier_only");
}
TEST(TwiddleCompressionISA, AVX512PrecomputedOnly) {
  verify_kernel<AVX512GenericKernel<
      avx512_padic_type, sventt::TwiddleTableMode::precomputed_only>>(
      "avx512 precomputed_only");
}
TEST(TwiddleCompressionISA, AVX512RowFactor) {
  verify_kernel<AVX512GenericKernel<avx512_padic_type,
                                    sventt::TwiddleTableMode::row_factor>>(
      "avx512 row_factor");
}
TEST(TwiddleCompressionISA, AVX512FixedPrecomputedOnly) {
  verify_kernel<AVX512GenericKernel<
      avx512_fixed_type, sventt::TwiddleTableMode::precomputed_only>>(
      "avx512 fixed precomputed_only");
}
TEST(TwiddleCompressionISA, AVX512InterleaveMultiplierOnly) {
  verify_kernel<AVX512GenericKernel<avx512_interleave_type,
                                    sventt::TwiddleTableMode::multiplier_only>>(
      "avx512 interleave multiplier_only");
}
TEST(TwiddleCompressionISA, AVX512BlockedPrecomputedOnly) {
  verify_kernel<AVX512BlockedKernel<
      avx512_padic_type, sventt::TwiddleTableMode::precomputed_only>>(
      "avx512 blocked precomputed_only");
}
TEST(TwiddleCompressionISA, AVX512OuterInversePrecomputedOnly) {
  verify_kernel<AVX512OuterInverseKernel<
      avx512_padic_type, sventt::TwiddleTableMode::precomputed_only>>(
      "avx512 outer inverse precomputed_only");
}
TEST(TwiddleCompressionISA, AVX512RadixCompressed) {
  verify_kernel<AVX512RadixKernel<avx512_padic_type>>(
      "avx512 radix compressed");
}
TEST(TwiddleCompressionISA, AVX512RadixEightLastCompressed) {
  verify_kernel<AVX512RadixEightLastKernel<avx512_padic_type>>(
      "avx512 radix-eight-last compressed");
}
#endif

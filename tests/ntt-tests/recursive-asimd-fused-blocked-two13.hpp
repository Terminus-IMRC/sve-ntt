// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2025 Yukimasa Sugizaki

using modulus_type = sventt::Modulus::Layer<
    sventt::Modulus::ModulusValue<UINT64_C(0x3a00'0000'0000'0001)> +
    sventt::Modulus::Generator<UINT64_C(3)>>;

using modmul_type = sventt::PAdic64ASIMD<modulus_type>;

constexpr std::uint64_t m{std::uint64_t{1} << 13};

using inner_column_kernel_type = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type> +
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
            sventt::RadixFourASIMD::InverseFactor<m>>>>;

using inner_row_kernel_type = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type> +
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

using kernel_type = sventt::RecursiveNTT::Layer<
    sventt::RecursiveNTT::ModulusType<modulus_type> +
    sventt::RecursiveNTT::TransformLength<m> +
    sventt::RecursiveNTT::OuterLayer<sventt::BlockedGenericASIMD::Layer<
        sventt::BlockedGenericASIMD::ModularMultiplier<modmul_type> +
        sventt::BlockedGenericASIMD::TransformLength<m> +
        sventt::BlockedGenericASIMD::InnerKernel<inner_column_kernel_type> +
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
    sventt::RecursiveNTT::InnerKernel<inner_row_kernel_type>>;

const std::string name{"recursive, ASIMD, blocked four-step, fused twiddle"};

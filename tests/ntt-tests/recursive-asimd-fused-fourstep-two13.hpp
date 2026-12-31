// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2025 Yukimasa Sugizaki

using modulus_type = sventt::Modulus::Layer<
    sventt::Modulus::ModulusValue<UINT64_C(0x3a00'0000'0000'0001)> +
    sventt::Modulus::Generator<UINT64_C(3)>>;

using modmul_type = sventt::PAdic64ASIMD<modulus_type>;

constexpr std::uint64_t m{std::uint64_t{1} << 15};

using inner_column_kernel_type = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type> +
    sventt::IterativeNTT::TransformLength<std::uint64_t{1} << 9> +
    sventt::IterativeNTT::Layers<
        sventt::RadixEightASIMD::Layer<
            sventt::RadixEightASIMD::ModularMultiplier<modmul_type> +
            sventt::RadixEightASIMD::TransformLength<std::uint64_t{1} << 9> +
            sventt::RadixEightASIMD::StageLength<std::uint64_t{1} << 9>>,
        sventt::RadixFourASIMD::Layer<
            sventt::RadixFourASIMD::ModularMultiplier<modmul_type> +
            sventt::RadixFourASIMD::TransformLength<std::uint64_t{1} << 9> +
            sventt::RadixFourASIMD::StageLength<std::uint64_t{1} << 6>>,
        sventt::RadixTwoASIMD::Layer<
            sventt::RadixTwoASIMD::ModularMultiplier<modmul_type> +
            sventt::RadixTwoASIMD::TransformLength<std::uint64_t{1} << 9> +
            sventt::RadixTwoASIMD::StageLength<std::uint64_t{1} << 4>>,
        sventt::RadixEightASIMD::Layer<
            sventt::RadixEightASIMD::ModularMultiplier<modmul_type> +
            sventt::RadixEightASIMD::TransformLength<std::uint64_t{1} << 9> +
            sventt::RadixEightASIMD::StageLength<std::uint64_t{1} << 3> +
            sventt::RadixEightASIMD::InverseFactor<m>>>>;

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
    sventt::RecursiveNTT::OuterLayer<sventt::GenericASIMD::Layer<
        sventt::GenericASIMD::ModularMultiplier<modmul_type> +
        sventt::GenericASIMD::TransformLength<m> +
        sventt::GenericASIMD::InnerKernel<inner_column_kernel_type> +
        sventt::GenericASIMD::BufferPadding<8> +
        sventt::GenericASIMD::UnrollAmount<2> +
        sventt::GenericASIMD::Transposition<
            sventt::TransposeParallelASIMDInRegister::Layer<
                sventt::TransposeParallelASIMDInRegister::BlockRows<8> +
                sventt::TransposeParallelASIMDInRegister::BlockCols<64>>> +
        sventt::GenericASIMD::InverseFactor<1> +
        sventt::GenericASIMD::FuseTwiddle +
        sventt::GenericASIMD::TwiddleMode<sventt::TwiddleTableMode::full>>> +
    sventt::RecursiveNTT::InnerKernel<inner_row_kernel_type>>;

const std::string name{"recursive, ASIMD, four-step, fused twiddle"};

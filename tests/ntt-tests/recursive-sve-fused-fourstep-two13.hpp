// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2025 Yukimasa Sugizaki

using modulus_type = sventt::Modulus::Layer<
    sventt::Modulus::ModulusValue<UINT64_C(0x3a00'0000'0000'0001)> +
    sventt::Modulus::Generator<UINT64_C(3)>>;

using modmul_type = sventt::PAdic64SVE<modulus_type>;

constexpr std::uint64_t m{std::uint64_t{1} << 15};

using inner_column_kernel_type = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type> +
    sventt::IterativeNTT::TransformLength<std::uint64_t{1} << 9> +
    sventt::IterativeNTT::Layers<
        sventt::RadixEightSVE::Layer<
            sventt::RadixEightSVE::ModularMultiplier<modmul_type> +
            sventt::RadixEightSVE::TransformLength<std::uint64_t{1} << 9> +
            sventt::RadixEightSVE::StageLength<std::uint64_t{1} << 9>>,
        sventt::RadixFourSVE::Layer<
            sventt::RadixFourSVE::ModularMultiplier<modmul_type> +
            sventt::RadixFourSVE::TransformLength<std::uint64_t{1} << 9> +
            sventt::RadixFourSVE::StageLength<std::uint64_t{1} << 6>>,
        sventt::RadixTwoSVE::Layer<
            sventt::RadixTwoSVE::ModularMultiplier<modmul_type> +
            sventt::RadixTwoSVE::TransformLength<std::uint64_t{1} << 9> +
            sventt::RadixTwoSVE::StageLength<std::uint64_t{1} << 4>>,
        sventt::RadixEightSVE::Layer<
            sventt::RadixEightSVE::ModularMultiplier<modmul_type> +
            sventt::RadixEightSVE::TransformLength<std::uint64_t{1} << 9> +
            sventt::RadixEightSVE::StageLength<std::uint64_t{1} << 3> +
            sventt::RadixEightSVE::InverseFactor<m>>>>;

using inner_row_kernel_type = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type> +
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

using kernel_type = sventt::RecursiveNTT::Layer<
    sventt::RecursiveNTT::ModulusType<modulus_type> +
    sventt::RecursiveNTT::TransformLength<m> +
    sventt::RecursiveNTT::OuterLayer<sventt::GenericSVE::Layer<
        sventt::GenericSVE::ModularMultiplier<modmul_type> +
        sventt::GenericSVE::TransformLength<m> +
        sventt::GenericSVE::InnerKernel<inner_column_kernel_type> +
        sventt::GenericSVE::BufferPadding<8> +
        sventt::GenericSVE::UnrollAmount<2> +
        sventt::GenericSVE::Transposition<
            sventt::TransposeParallelSVEInRegister::Layer<
                sventt::TransposeParallelSVEInRegister::BlockRows<8> +
                sventt::TransposeParallelSVEInRegister::BlockCols<64>>> +
        sventt::GenericSVE::InverseFactor<1> + sventt::GenericSVE::FuseTwiddle +
        sventt::GenericSVE::TwiddleMode<sventt::TwiddleTableMode::full>>> +
    sventt::RecursiveNTT::InnerKernel<inner_row_kernel_type>>;

const std::string name{"recursive, SVE, four-step, fused twiddle"};

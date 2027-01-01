// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2025 Yukimasa Sugizaki

using modulus_type = sventt::Modulus::Layer<
    sventt::Modulus::ModulusValue<UINT64_C(0x3a00'0000'0000'0001)> +
    sventt::Modulus::Generator<UINT64_C(3)>>;

using modmul_type = sventt::PAdic64SVE<modulus_type>;

constexpr std::uint64_t m{std::uint64_t{1} << 13};

using inner_column_kernel_type = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type> +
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
            sventt::RadixFourSVE::InverseFactor<m>>>>;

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
    sventt::RecursiveNTT::OuterLayer<sventt::BlockedGenericSVE::Layer<
        sventt::BlockedGenericSVE::ModularMultiplier<modmul_type> +
        sventt::BlockedGenericSVE::TransformLength<m> +
        sventt::BlockedGenericSVE::InnerKernel<inner_column_kernel_type> +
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
    sventt::RecursiveNTT::InnerKernel<inner_row_kernel_type>>;

const std::string name{"recursive, SVE, blocked four-step, fused twiddle"};

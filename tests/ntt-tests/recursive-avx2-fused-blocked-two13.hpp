// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2025 Yukimasa Sugizaki

using modulus_type = sventt::Modulus::Layer<
    sventt::Modulus::ModulusValue<UINT64_C(0x3a00'0000'0000'0001)> +
    sventt::Modulus::Generator<UINT64_C(3)>>;

using modmul_type = sventt::MontgomeryFriendlyPAdic64AVX2<modulus_type>;

constexpr std::uint64_t m{std::uint64_t{1} << 13};

using inner_column_kernel_type = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type> +
    sventt::IterativeNTT::TransformLength<std::uint64_t{1} << 7> +
    sventt::IterativeNTT::Layers<
        sventt::RadixEightAVX2::Layer<
            sventt::RadixEightAVX2::ModularMultiplier<modmul_type> +
            sventt::RadixEightAVX2::TransformLength<std::uint64_t{1} << 7> +
            sventt::RadixEightAVX2::StageLength<std::uint64_t{1} << 7>>,
        sventt::RadixFourAVX2::Layer<
            sventt::RadixFourAVX2::ModularMultiplier<modmul_type> +
            sventt::RadixFourAVX2::TransformLength<std::uint64_t{1} << 7> +
            sventt::RadixFourAVX2::StageLength<std::uint64_t{1} << 4>>,
        sventt::RadixFourAVX2::Layer<
            sventt::RadixFourAVX2::ModularMultiplier<modmul_type> +
            sventt::RadixFourAVX2::TransformLength<std::uint64_t{1} << 7> +
            sventt::RadixFourAVX2::StageLength<std::uint64_t{1} << 2> +
            sventt::RadixFourAVX2::InverseFactor<m>>>>;

using inner_row_kernel_type = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type> +
    sventt::IterativeNTT::TransformLength<std::uint64_t{1} << 6> +
    sventt::IterativeNTT::Layers<
        sventt::RadixEightAVX2::Layer<
            sventt::RadixEightAVX2::ModularMultiplier<modmul_type> +
            sventt::RadixEightAVX2::TransformLength<std::uint64_t{1} << 6> +
            sventt::RadixEightAVX2::StageLength<std::uint64_t{1} << 6>>,
        sventt::RadixEightAVX2::Layer<
            sventt::RadixEightAVX2::ModularMultiplier<modmul_type> +
            sventt::RadixEightAVX2::TransformLength<std::uint64_t{1} << 6> +
            sventt::RadixEightAVX2::StageLength<std::uint64_t{1} << 3>>>>;

using kernel_type = sventt::RecursiveNTT::Layer<
    sventt::RecursiveNTT::ModulusType<modulus_type> +
    sventt::RecursiveNTT::TransformLength<m> +
    sventt::RecursiveNTT::OuterLayer<sventt::BlockedGenericAVX2::Layer<
        sventt::BlockedGenericAVX2::ModularMultiplier<modmul_type> +
        sventt::BlockedGenericAVX2::TransformLength<m> +
        sventt::BlockedGenericAVX2::InnerKernel<inner_column_kernel_type> +
        sventt::BlockedGenericAVX2::BlockPadding<8> +
        sventt::BlockedGenericAVX2::UnrollAmount<2> +
        sventt::BlockedGenericAVX2::BlockRows<64> +
        sventt::BlockedGenericAVX2::Transposition<
            sventt::TransposeAVX2InRegister::Layer<
                sventt::TransposeAVX2InRegister::BlockRows<8> +
                sventt::TransposeAVX2InRegister::BlockCols<64>>> +
        sventt::BlockedGenericAVX2::InverseFactor<1> +
        sventt::BlockedGenericAVX2::FuseTwiddle>> +
    sventt::RecursiveNTT::InnerKernel<inner_row_kernel_type>>;

const std::string name{"recursive, AVX2, blocked four-step, fused twiddle"};

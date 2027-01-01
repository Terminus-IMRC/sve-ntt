// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2025 Yukimasa Sugizaki

using modulus_type = sventt::Modulus::Layer<
    sventt::Modulus::ModulusValue<UINT64_C(0x3a00'0000'0000'0001)> +
    sventt::Modulus::Generator<UINT64_C(3)>>;

using modmul_type = sventt::PAdic64AVX512<modulus_type>;

constexpr std::uint64_t m{std::uint64_t{1} << 13};

using inner_column_kernel_type = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type> +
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
            sventt::RadixFourAVX512::InverseFactor<m>>>>;

using inner_row_kernel_type = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type> +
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

using kernel_type = sventt::RecursiveNTT::Layer<
    sventt::RecursiveNTT::ModulusType<modulus_type> +
    sventt::RecursiveNTT::TransformLength<m> +
    sventt::RecursiveNTT::OuterLayer<sventt::BlockedGenericAVX512::Layer<
        sventt::BlockedGenericAVX512::ModularMultiplier<modmul_type> +
        sventt::BlockedGenericAVX512::TransformLength<m> +
        sventt::BlockedGenericAVX512::InnerKernel<inner_column_kernel_type> +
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
    sventt::RecursiveNTT::InnerKernel<inner_row_kernel_type>>;

const std::string name{"recursive, AVX-512, blocked four-step, fused twiddle"};

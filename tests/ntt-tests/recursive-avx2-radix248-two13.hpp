// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2025 Yukimasa Sugizaki

using modulus_type = sventt::Modulus::Layer<
    sventt::Modulus::ModulusValue<UINT64_C(0x3a00'0000'0000'0001)> +
    sventt::Modulus::Generator<UINT64_C(3)>>;

using modmul_type = sventt::MontgomeryFriendlyPAdic64AVX2<modulus_type>;

constexpr std::uint64_t m{std::uint64_t{1} << 13};

using inner_inner_kernel_type = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type> +
    sventt::IterativeNTT::TransformLength<std::uint64_t{1} << 9> +
    sventt::IterativeNTT::Layers<
        sventt::RadixEightAVX2::Layer<
            sventt::RadixEightAVX2::ModularMultiplier<modmul_type> +
            sventt::RadixEightAVX2::TransformLength<std::uint64_t{1} << 9> +
            sventt::RadixEightAVX2::StageLength<std::uint64_t{1} << 9> +
            sventt::RadixEightAVX2::InverseFactor<1>>,
        sventt::RadixFourAVX2::Layer<
            sventt::RadixFourAVX2::ModularMultiplier<modmul_type> +
            sventt::RadixFourAVX2::TransformLength<std::uint64_t{1} << 9> +
            sventt::RadixFourAVX2::StageLength<std::uint64_t{1} << 6> +
            sventt::RadixFourAVX2::InverseFactor<1>>,
        sventt::RadixTwoAVX2::Layer<
            sventt::RadixTwoAVX2::ModularMultiplier<modmul_type> +
            sventt::RadixTwoAVX2::TransformLength<std::uint64_t{1} << 9> +
            sventt::RadixTwoAVX2::StageLength<std::uint64_t{1} << 4> +
            sventt::RadixTwoAVX2::InverseFactor<1> +
            sventt::RadixTwoAVX2::TwiddleMode<
                sventt::TwiddleTableMode::multiplier_only>>,
        sventt::RadixEightAVX2::Layer<
            sventt::RadixEightAVX2::ModularMultiplier<modmul_type> +
            sventt::RadixEightAVX2::TransformLength<std::uint64_t{1} << 9> +
            sventt::RadixEightAVX2::StageLength<std::uint64_t{1} << 3> +
            sventt::RadixEightAVX2::InverseFactor<m> +
            sventt::RadixEightAVX2::TwiddleMode<
                sventt::TwiddleTableMode::multiplier_only>>>>;

using inner_kernel_type = sventt::RecursiveNTT::Layer<
    sventt::RecursiveNTT::ModulusType<modulus_type> +
    sventt::RecursiveNTT::TransformLength<std::uint64_t{1} << 10> +
    sventt::RecursiveNTT::OuterLayer<sventt::RadixTwoAVX2::Layer<
        sventt::RadixTwoAVX2::ModularMultiplier<modmul_type> +
        sventt::RadixTwoAVX2::TransformLength<std::uint64_t{1} << 10> +
        sventt::RadixTwoAVX2::StageLength<std::uint64_t{1} << 10> +
        sventt::RadixTwoAVX2::InverseFactor<1> +
        sventt::RadixTwoAVX2::TwiddleMode<
            sventt::TwiddleTableMode::multiplier_only>>> +
    sventt::RecursiveNTT::InnerKernel<inner_inner_kernel_type>>;

using kernel_type = sventt::RecursiveNTT::Layer<
    sventt::RecursiveNTT::ModulusType<modulus_type> +
    sventt::RecursiveNTT::TransformLength<m> +
    sventt::RecursiveNTT::OuterLayer<sventt::RadixEightAVX2::Layer<
        sventt::RadixEightAVX2::ModularMultiplier<modmul_type> +
        sventt::RadixEightAVX2::TransformLength<m> +
        sventt::RadixEightAVX2::StageLength<m> +
        sventt::RadixEightAVX2::InverseFactor<1>>> +
    sventt::RecursiveNTT::InnerKernel<inner_kernel_type>>;

const std::string name{"recursive, AVX2, radix-2,4,8"};

// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2025 Yukimasa Sugizaki

using modulus_type = sventt::Modulus::Layer<
    sventt::Modulus::ModulusValue<UINT64_C(0x3a00'0000'0000'0001)> +
    sventt::Modulus::Generator<UINT64_C(3)>>;

using modmul_type = sventt::PAdic64SVE<modulus_type>;

constexpr std::uint64_t m{std::uint64_t{1} << 13};

using inner_inner_kernel_type = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type> +
    sventt::IterativeNTT::TransformLength<std::uint64_t{1} << 9> +
    sventt::IterativeNTT::Layers<
        sventt::RadixEightSVE::Layer<
            sventt::RadixEightSVE::ModularMultiplier<modmul_type> +
            sventt::RadixEightSVE::TransformLength<std::uint64_t{1} << 9> +
            sventt::RadixEightSVE::StageLength<std::uint64_t{1} << 9> +
            sventt::RadixEightSVE::InverseFactor<1>>,
        sventt::RadixFourSVE::Layer<
            sventt::RadixFourSVE::ModularMultiplier<modmul_type> +
            sventt::RadixFourSVE::TransformLength<std::uint64_t{1} << 9> +
            sventt::RadixFourSVE::StageLength<std::uint64_t{1} << 6> +
            sventt::RadixFourSVE::InverseFactor<1>>,
        sventt::RadixTwoSVE::Layer<
            sventt::RadixTwoSVE::ModularMultiplier<modmul_type> +
            sventt::RadixTwoSVE::TransformLength<std::uint64_t{1} << 9> +
            sventt::RadixTwoSVE::StageLength<std::uint64_t{1} << 4> +
            sventt::RadixTwoSVE::InverseFactor<1> +
            sventt::RadixTwoSVE::TwiddleMode<
                sventt::TwiddleTableMode::multiplier_only>>,
        sventt::RadixEightSVE::Layer<
            sventt::RadixEightSVE::ModularMultiplier<modmul_type> +
            sventt::RadixEightSVE::TransformLength<std::uint64_t{1} << 9> +
            sventt::RadixEightSVE::StageLength<std::uint64_t{1} << 3> +
            sventt::RadixEightSVE::InverseFactor<m> +
            sventt::RadixEightSVE::TwiddleMode<
                sventt::TwiddleTableMode::multiplier_only>>>>;

using inner_kernel_type = sventt::RecursiveNTT::Layer<
    sventt::RecursiveNTT::ModulusType<modulus_type> +
    sventt::RecursiveNTT::TransformLength<std::uint64_t{1} << 10> +
    sventt::RecursiveNTT::OuterLayer<sventt::RadixTwoSVE::Layer<
        sventt::RadixTwoSVE::ModularMultiplier<modmul_type> +
        sventt::RadixTwoSVE::TransformLength<std::uint64_t{1} << 10> +
        sventt::RadixTwoSVE::StageLength<std::uint64_t{1} << 10> +
        sventt::RadixTwoSVE::InverseFactor<1> +
        sventt::RadixTwoSVE::TwiddleMode<
            sventt::TwiddleTableMode::multiplier_only>>> +
    sventt::RecursiveNTT::InnerKernel<inner_inner_kernel_type>>;

using kernel_type = sventt::RecursiveNTT::Layer<
    sventt::RecursiveNTT::ModulusType<modulus_type> +
    sventt::RecursiveNTT::TransformLength<m> +
    sventt::RecursiveNTT::OuterLayer<sventt::RadixEightSVE::Layer<
        sventt::RadixEightSVE::ModularMultiplier<modmul_type> +
        sventt::RadixEightSVE::TransformLength<m> +
        sventt::RadixEightSVE::StageLength<m> +
        sventt::RadixEightSVE::InverseFactor<1>>> +
    sventt::RecursiveNTT::InnerKernel<inner_kernel_type>>;

const std::string name{"recursive, SVE, radix-2,4,8"};

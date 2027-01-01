// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2025 Yukimasa Sugizaki

using modulus_type = sventt::Modulus::Layer<
    sventt::Modulus::ModulusValue<UINT64_C(0x3a00'0000'0000'0001)> +
    sventt::Modulus::Generator<UINT64_C(3)>>;

using modmul_type = sventt::PAdic64ASIMD<modulus_type>;

constexpr std::uint64_t m{std::uint64_t{1} << 13};

using inner_inner_kernel_type = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type> +
    sventt::IterativeNTT::TransformLength<std::uint64_t{1} << 9> +
    sventt::IterativeNTT::Layers<
        sventt::RadixEightASIMD::Layer<
            sventt::RadixEightASIMD::ModularMultiplier<modmul_type> +
            sventt::RadixEightASIMD::TransformLength<std::uint64_t{1} << 9> +
            sventt::RadixEightASIMD::StageLength<std::uint64_t{1} << 9> +
            sventt::RadixEightASIMD::InverseFactor<1>>,
        sventt::RadixFourASIMD::Layer<
            sventt::RadixFourASIMD::ModularMultiplier<modmul_type> +
            sventt::RadixFourASIMD::TransformLength<std::uint64_t{1} << 9> +
            sventt::RadixFourASIMD::StageLength<std::uint64_t{1} << 6> +
            sventt::RadixFourASIMD::InverseFactor<1>>,
        sventt::RadixTwoASIMD::Layer<
            sventt::RadixTwoASIMD::ModularMultiplier<modmul_type> +
            sventt::RadixTwoASIMD::TransformLength<std::uint64_t{1} << 9> +
            sventt::RadixTwoASIMD::StageLength<std::uint64_t{1} << 4> +
            sventt::RadixTwoASIMD::InverseFactor<1> +
            sventt::RadixTwoASIMD::TwiddleMode<
                sventt::TwiddleTableMode::multiplier_only>>,
        sventt::RadixEightASIMD::Layer<
            sventt::RadixEightASIMD::ModularMultiplier<modmul_type> +
            sventt::RadixEightASIMD::TransformLength<std::uint64_t{1} << 9> +
            sventt::RadixEightASIMD::StageLength<std::uint64_t{1} << 3> +
            sventt::RadixEightASIMD::InverseFactor<m> +
            sventt::RadixEightASIMD::TwiddleMode<
                sventt::TwiddleTableMode::multiplier_only>>>>;

using inner_kernel_type = sventt::RecursiveNTT::Layer<
    sventt::RecursiveNTT::ModulusType<modulus_type> +
    sventt::RecursiveNTT::TransformLength<std::uint64_t{1} << 10> +
    sventt::RecursiveNTT::OuterLayer<sventt::RadixTwoASIMD::Layer<
        sventt::RadixTwoASIMD::ModularMultiplier<modmul_type> +
        sventt::RadixTwoASIMD::TransformLength<std::uint64_t{1} << 10> +
        sventt::RadixTwoASIMD::StageLength<std::uint64_t{1} << 10> +
        sventt::RadixTwoASIMD::InverseFactor<1> +
        sventt::RadixTwoASIMD::TwiddleMode<
            sventt::TwiddleTableMode::multiplier_only>>> +
    sventt::RecursiveNTT::InnerKernel<inner_inner_kernel_type>>;

using kernel_type = sventt::RecursiveNTT::Layer<
    sventt::RecursiveNTT::ModulusType<modulus_type> +
    sventt::RecursiveNTT::TransformLength<m> +
    sventt::RecursiveNTT::OuterLayer<sventt::RadixEightASIMD::Layer<
        sventt::RadixEightASIMD::ModularMultiplier<modmul_type> +
        sventt::RadixEightASIMD::TransformLength<m> +
        sventt::RadixEightASIMD::StageLength<m> +
        sventt::RadixEightASIMD::InverseFactor<1>>> +
    sventt::RecursiveNTT::InnerKernel<inner_kernel_type>>;

const std::string name{"recursive, ASIMD, radix-2,4,8"};

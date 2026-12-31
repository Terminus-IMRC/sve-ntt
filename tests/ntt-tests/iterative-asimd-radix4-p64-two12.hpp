// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2026 Yukimasa Sugizaki

using modulus_type = sventt::Modulus::Layer<
    sventt::Modulus::ModulusValue<UINT64_C(0xffff'fc6e'8000'0001)> +
    sventt::Modulus::Generator<UINT64_C(3)>>;

using modmul_type = sventt::PAdic64ASIMD<modulus_type>;

constexpr std::uint64_t m{std::uint64_t{1} << 12};

using kernel_type = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type> +
    sventt::IterativeNTT::TransformLength<m> +
    sventt::IterativeNTT::Layers<
        sventt::RadixFourASIMD::Layer<
            sventt::RadixFourASIMD::ModularMultiplier<modmul_type> +
            sventt::RadixFourASIMD::TransformLength<m> +
            sventt::RadixFourASIMD::StageLength<std::uint64_t{1} << 12> +
            sventt::RadixFourASIMD::InverseFactor<1> +
            sventt::RadixFourASIMD::TwiddleMode<
                sventt::TwiddleTableMode::multiplier_only>>,
        sventt::RadixFourASIMD::Layer<
            sventt::RadixFourASIMD::ModularMultiplier<modmul_type> +
            sventt::RadixFourASIMD::TransformLength<m> +
            sventt::RadixFourASIMD::StageLength<std::uint64_t{1} << 10> +
            sventt::RadixFourASIMD::InverseFactor<1> +
            sventt::RadixFourASIMD::TwiddleMode<
                sventt::TwiddleTableMode::multiplier_only>>,
        sventt::RadixFourASIMD::Layer<
            sventt::RadixFourASIMD::ModularMultiplier<modmul_type> +
            sventt::RadixFourASIMD::TransformLength<m> +
            sventt::RadixFourASIMD::StageLength<std::uint64_t{1} << 8> +
            sventt::RadixFourASIMD::InverseFactor<1> +
            sventt::RadixFourASIMD::TwiddleMode<
                sventt::TwiddleTableMode::multiplier_only>>,
        sventt::RadixFourASIMD::Layer<
            sventt::RadixFourASIMD::ModularMultiplier<modmul_type> +
            sventt::RadixFourASIMD::TransformLength<m> +
            sventt::RadixFourASIMD::StageLength<std::uint64_t{1} << 6> +
            sventt::RadixFourASIMD::InverseFactor<1> +
            sventt::RadixFourASIMD::TwiddleMode<
                sventt::TwiddleTableMode::multiplier_only>>,
        sventt::RadixFourASIMD::Layer<
            sventt::RadixFourASIMD::ModularMultiplier<modmul_type> +
            sventt::RadixFourASIMD::TransformLength<m> +
            sventt::RadixFourASIMD::StageLength<std::uint64_t{1} << 4> +
            sventt::RadixFourASIMD::InverseFactor<1>>,
        sventt::RadixFourASIMD::Layer<
            sventt::RadixFourASIMD::ModularMultiplier<modmul_type> +
            sventt::RadixFourASIMD::TransformLength<m> +
            sventt::RadixFourASIMD::StageLength<std::uint64_t{1} << 2> +
            sventt::RadixFourASIMD::InverseFactor<m>>>>;

const std::string name{"iterative, ASIMD, radix-4, P64"};

// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2025 Yukimasa Sugizaki

using modulus_type = sventt::Modulus::Layer<
    sventt::Modulus::ModulusValue<UINT64_C(0x3a00'0000'0000'0001)> +
    sventt::Modulus::Generator<UINT64_C(3)>>;

using modmul_type = sventt::PAdic64SVE<modulus_type>;

constexpr std::uint64_t m{std::uint64_t{1} << 10};

using kernel_type = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type> +
    sventt::IterativeNTT::TransformLength<m> +
    sventt::IterativeNTT::Layers<
        sventt::RadixTwoSVE::Layer<
            sventt::RadixTwoSVE::ModularMultiplier<modmul_type> +
            sventt::RadixTwoSVE::TransformLength<m> +
            sventt::RadixTwoSVE::StageLength<std::uint64_t{1} << 10> +
            sventt::RadixTwoSVE::InverseFactor<1>>,
        sventt::RadixTwoSVE::Layer<
            sventt::RadixTwoSVE::ModularMultiplier<modmul_type> +
            sventt::RadixTwoSVE::TransformLength<m> +
            sventt::RadixTwoSVE::StageLength<std::uint64_t{1} << 9> +
            sventt::RadixTwoSVE::InverseFactor<1> +
            sventt::RadixTwoSVE::TwiddleMode<
                sventt::TwiddleTableMode::multiplier_only>>,
        sventt::RadixTwoSVE::Layer<
            sventt::RadixTwoSVE::ModularMultiplier<modmul_type> +
            sventt::RadixTwoSVE::TransformLength<m> +
            sventt::RadixTwoSVE::StageLength<std::uint64_t{1} << 8> +
            sventt::RadixTwoSVE::InverseFactor<1>>,
        sventt::RadixTwoSVE::Layer<
            sventt::RadixTwoSVE::ModularMultiplier<modmul_type> +
            sventt::RadixTwoSVE::TransformLength<m> +
            sventt::RadixTwoSVE::StageLength<std::uint64_t{1} << 7> +
            sventt::RadixTwoSVE::InverseFactor<1> +
            sventt::RadixTwoSVE::TwiddleMode<
                sventt::TwiddleTableMode::multiplier_only>>,
        sventt::RadixTwoSVE::Layer<
            sventt::RadixTwoSVE::ModularMultiplier<modmul_type> +
            sventt::RadixTwoSVE::TransformLength<m> +
            sventt::RadixTwoSVE::StageLength<std::uint64_t{1} << 6> +
            sventt::RadixTwoSVE::InverseFactor<1> +
            sventt::RadixTwoSVE::TwiddleMode<
                sventt::TwiddleTableMode::multiplier_only>>,
        sventt::RadixTwoSVE::Layer<
            sventt::RadixTwoSVE::ModularMultiplier<modmul_type> +
            sventt::RadixTwoSVE::TransformLength<m> +
            sventt::RadixTwoSVE::StageLength<std::uint64_t{1} << 5> +
            sventt::RadixTwoSVE::InverseFactor<1> +
            sventt::RadixTwoSVE::TwiddleMode<
                sventt::TwiddleTableMode::multiplier_only>>,
        sventt::RadixTwoSVE::Layer<
            sventt::RadixTwoSVE::ModularMultiplier<modmul_type> +
            sventt::RadixTwoSVE::TransformLength<m> +
            sventt::RadixTwoSVE::StageLength<std::uint64_t{1} << 4> +
            sventt::RadixTwoSVE::InverseFactor<1>>,
        sventt::RadixTwoSVE::Layer<
            sventt::RadixTwoSVE::ModularMultiplier<modmul_type> +
            sventt::RadixTwoSVE::TransformLength<m> +
            sventt::RadixTwoSVE::StageLength<std::uint64_t{1} << 3> +
            sventt::RadixTwoSVE::InverseFactor<1>>,
        sventt::RadixTwoSVE::Layer<
            sventt::RadixTwoSVE::ModularMultiplier<modmul_type> +
            sventt::RadixTwoSVE::TransformLength<m> +
            sventt::RadixTwoSVE::StageLength<std::uint64_t{1} << 2> +
            sventt::RadixTwoSVE::InverseFactor<1>>,
        sventt::RadixTwoSVE::Layer<
            sventt::RadixTwoSVE::ModularMultiplier<modmul_type> +
            sventt::RadixTwoSVE::TransformLength<m> +
            sventt::RadixTwoSVE::StageLength<std::uint64_t{1} << 1> +
            sventt::RadixTwoSVE::InverseFactor<m> +
            sventt::RadixTwoSVE::TwiddleMode<
                sventt::TwiddleTableMode::multiplier_only>>>>;

const std::string name{"iterative, SVE, radix-2"};

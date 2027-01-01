// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2026 Yukimasa Sugizaki

using modulus_type = sventt::Modulus::Layer<
    sventt::Modulus::ModulusValue<UINT64_C(0xffff'fc6e'8000'0001)> +
    sventt::Modulus::Generator<UINT64_C(3)>>;

using modmul_type = sventt::PAdic64SVE<modulus_type>;

constexpr std::uint64_t m{std::uint64_t{1} << 12};

using kernel_type = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type> +
    sventt::IterativeNTT::TransformLength<m> +
    sventt::IterativeNTT::Layers<
        sventt::RadixFourSVE::Layer<
            sventt::RadixFourSVE::ModularMultiplier<modmul_type> +
            sventt::RadixFourSVE::TransformLength<m> +
            sventt::RadixFourSVE::StageLength<std::uint64_t{1} << 12> +
            sventt::RadixFourSVE::InverseFactor<1> +
            sventt::RadixFourSVE::TwiddleMode<
                sventt::TwiddleTableMode::multiplier_only>>,
        sventt::RadixFourSVE::Layer<
            sventt::RadixFourSVE::ModularMultiplier<modmul_type> +
            sventt::RadixFourSVE::TransformLength<m> +
            sventt::RadixFourSVE::StageLength<std::uint64_t{1} << 10> +
            sventt::RadixFourSVE::InverseFactor<1> +
            sventt::RadixFourSVE::TwiddleMode<
                sventt::TwiddleTableMode::multiplier_only>>,
        sventt::RadixFourSVE::Layer<
            sventt::RadixFourSVE::ModularMultiplier<modmul_type> +
            sventt::RadixFourSVE::TransformLength<m> +
            sventt::RadixFourSVE::StageLength<std::uint64_t{1} << 8> +
            sventt::RadixFourSVE::InverseFactor<1> +
            sventt::RadixFourSVE::TwiddleMode<
                sventt::TwiddleTableMode::multiplier_only>>,
        sventt::RadixFourSVE::Layer<
            sventt::RadixFourSVE::ModularMultiplier<modmul_type> +
            sventt::RadixFourSVE::TransformLength<m> +
            sventt::RadixFourSVE::StageLength<std::uint64_t{1} << 6> +
            sventt::RadixFourSVE::InverseFactor<1> +
            sventt::RadixFourSVE::TwiddleMode<
                sventt::TwiddleTableMode::multiplier_only>>,
        sventt::RadixFourSVE::Layer<
            sventt::RadixFourSVE::ModularMultiplier<modmul_type> +
            sventt::RadixFourSVE::TransformLength<m> +
            sventt::RadixFourSVE::StageLength<std::uint64_t{1} << 4> +
            sventt::RadixFourSVE::InverseFactor<1>>,
        sventt::RadixFourSVE::Layer<
            sventt::RadixFourSVE::ModularMultiplier<modmul_type> +
            sventt::RadixFourSVE::TransformLength<m> +
            sventt::RadixFourSVE::StageLength<std::uint64_t{1} << 2> +
            sventt::RadixFourSVE::InverseFactor<m>>>>;

const std::string name{"iterative, SVE, radix-4, P64"};

// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2025 Yukimasa Sugizaki

using modulus_type = sventt::Modulus::Layer<
    sventt::Modulus::ModulusValue<UINT64_C(0x7fff'fff9'0000'0001)> +
    sventt::Modulus::Generator<UINT64_C(3)>>;

using modmul_type = sventt::MontgomeryFriendlyPAdic64AVX2<modulus_type>;

constexpr std::uint64_t m{std::uint64_t{1} << 12};

using kernel_type = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type> +
    sventt::IterativeNTT::TransformLength<m> +
    sventt::IterativeNTT::Layers<
        sventt::RadixFourAVX2::Layer<
            sventt::RadixFourAVX2::ModularMultiplier<modmul_type> +
            sventt::RadixFourAVX2::TransformLength<m> +
            sventt::RadixFourAVX2::StageLength<std::uint64_t{1} << 12> +
            sventt::RadixFourAVX2::InverseFactor<1> +
            sventt::RadixFourAVX2::TwiddleMode<
                sventt::TwiddleTableMode::multiplier_only>>,
        sventt::RadixFourAVX2::Layer<
            sventt::RadixFourAVX2::ModularMultiplier<modmul_type> +
            sventt::RadixFourAVX2::TransformLength<m> +
            sventt::RadixFourAVX2::StageLength<std::uint64_t{1} << 10> +
            sventt::RadixFourAVX2::InverseFactor<1> +
            sventt::RadixFourAVX2::TwiddleMode<
                sventt::TwiddleTableMode::multiplier_only>>,
        sventt::RadixFourAVX2::Layer<
            sventt::RadixFourAVX2::ModularMultiplier<modmul_type> +
            sventt::RadixFourAVX2::TransformLength<m> +
            sventt::RadixFourAVX2::StageLength<std::uint64_t{1} << 8> +
            sventt::RadixFourAVX2::InverseFactor<1> +
            sventt::RadixFourAVX2::TwiddleMode<
                sventt::TwiddleTableMode::multiplier_only>>,
        sventt::RadixFourAVX2::Layer<
            sventt::RadixFourAVX2::ModularMultiplier<modmul_type> +
            sventt::RadixFourAVX2::TransformLength<m> +
            sventt::RadixFourAVX2::StageLength<std::uint64_t{1} << 6> +
            sventt::RadixFourAVX2::InverseFactor<1> +
            sventt::RadixFourAVX2::TwiddleMode<
                sventt::TwiddleTableMode::multiplier_only>>,
        sventt::RadixFourAVX2::Layer<
            sventt::RadixFourAVX2::ModularMultiplier<modmul_type> +
            sventt::RadixFourAVX2::TransformLength<m> +
            sventt::RadixFourAVX2::StageLength<std::uint64_t{1} << 4> +
            sventt::RadixFourAVX2::InverseFactor<1>>,
        sventt::RadixFourAVX2::Layer<
            sventt::RadixFourAVX2::ModularMultiplier<modmul_type> +
            sventt::RadixFourAVX2::TransformLength<m> +
            sventt::RadixFourAVX2::StageLength<std::uint64_t{1} << 2> +
            sventt::RadixFourAVX2::InverseFactor<m>>>>;

const std::string name{"iterative, AVX2, radix-4, MF63"};

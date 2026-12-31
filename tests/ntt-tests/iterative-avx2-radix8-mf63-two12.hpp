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
        sventt::RadixEightAVX2::Layer<
            sventt::RadixEightAVX2::ModularMultiplier<modmul_type> +
            sventt::RadixEightAVX2::TransformLength<m> +
            sventt::RadixEightAVX2::StageLength<std::uint64_t{1} << 12> +
            sventt::RadixEightAVX2::InverseFactor<1> +
            sventt::RadixEightAVX2::TwiddleMode<
                sventt::TwiddleTableMode::multiplier_only>>,
        sventt::RadixEightAVX2::Layer<
            sventt::RadixEightAVX2::ModularMultiplier<modmul_type> +
            sventt::RadixEightAVX2::TransformLength<m> +
            sventt::RadixEightAVX2::StageLength<std::uint64_t{1} << 9> +
            sventt::RadixEightAVX2::InverseFactor<1>>,
        sventt::RadixEightAVX2::Layer<
            sventt::RadixEightAVX2::ModularMultiplier<modmul_type> +
            sventt::RadixEightAVX2::TransformLength<m> +
            sventt::RadixEightAVX2::StageLength<std::uint64_t{1} << 6> +
            sventt::RadixEightAVX2::InverseFactor<1> +
            sventt::RadixEightAVX2::TwiddleMode<
                sventt::TwiddleTableMode::multiplier_only>>,
        sventt::RadixEightAVX2::Layer<
            sventt::RadixEightAVX2::ModularMultiplier<modmul_type> +
            sventt::RadixEightAVX2::TransformLength<m> +
            sventt::RadixEightAVX2::StageLength<std::uint64_t{1} << 3> +
            sventt::RadixEightAVX2::InverseFactor<m>>>>;

const std::string name{"iterative, AVX2, radix-8, MF63"};

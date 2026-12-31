// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2026 Yukimasa Sugizaki

using modulus_type = sventt::Modulus::Layer<
    sventt::Modulus::ModulusValue<UINT64_C(0x0003'ffff'ffff'c001)> +
    sventt::Modulus::Generator<UINT64_C(11)>>;

using modmul_type = sventt::PAdic64AVX512IFMA<modulus_type>;

constexpr std::uint64_t m{std::uint64_t{1} << 12};

using kernel_type = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type> +
    sventt::IterativeNTT::TransformLength<m> +
    sventt::IterativeNTT::Layers<
        sventt::RadixFourAVX512::Layer<
            sventt::RadixFourAVX512::ModularMultiplier<modmul_type> +
            sventt::RadixFourAVX512::TransformLength<m> +
            sventt::RadixFourAVX512::StageLength<std::uint64_t{1} << 12> +
            sventt::RadixFourAVX512::InverseFactor<1> +
            sventt::RadixFourAVX512::TwiddleMode<
                sventt::TwiddleTableMode::multiplier_only>>,
        sventt::RadixFourAVX512::Layer<
            sventt::RadixFourAVX512::ModularMultiplier<modmul_type> +
            sventt::RadixFourAVX512::TransformLength<m> +
            sventt::RadixFourAVX512::StageLength<std::uint64_t{1} << 10> +
            sventt::RadixFourAVX512::InverseFactor<1> +
            sventt::RadixFourAVX512::TwiddleMode<
                sventt::TwiddleTableMode::multiplier_only>>,
        sventt::RadixFourAVX512::Layer<
            sventt::RadixFourAVX512::ModularMultiplier<modmul_type> +
            sventt::RadixFourAVX512::TransformLength<m> +
            sventt::RadixFourAVX512::StageLength<std::uint64_t{1} << 8> +
            sventt::RadixFourAVX512::InverseFactor<1> +
            sventt::RadixFourAVX512::TwiddleMode<
                sventt::TwiddleTableMode::multiplier_only>>,
        sventt::RadixFourAVX512::Layer<
            sventt::RadixFourAVX512::ModularMultiplier<modmul_type> +
            sventt::RadixFourAVX512::TransformLength<m> +
            sventt::RadixFourAVX512::StageLength<std::uint64_t{1} << 6> +
            sventt::RadixFourAVX512::InverseFactor<1> +
            sventt::RadixFourAVX512::TwiddleMode<
                sventt::TwiddleTableMode::multiplier_only>>,
        sventt::RadixFourAVX512::Layer<
            sventt::RadixFourAVX512::ModularMultiplier<modmul_type> +
            sventt::RadixFourAVX512::TransformLength<m> +
            sventt::RadixFourAVX512::StageLength<std::uint64_t{1} << 4> +
            sventt::RadixFourAVX512::InverseFactor<1>>,
        sventt::RadixFourAVX512::Layer<
            sventt::RadixFourAVX512::ModularMultiplier<modmul_type> +
            sventt::RadixFourAVX512::TransformLength<m> +
            sventt::RadixFourAVX512::StageLength<std::uint64_t{1} << 2> +
            sventt::RadixFourAVX512::InverseFactor<m>>>>;

const std::string name{"iterative, AVX-512 IFMA, radix-4, P50"};

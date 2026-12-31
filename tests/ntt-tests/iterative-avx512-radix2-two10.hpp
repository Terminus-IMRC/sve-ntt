// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2025 Yukimasa Sugizaki

using modulus_type = sventt::Modulus::Layer<
    sventt::Modulus::ModulusValue<UINT64_C(0x3a00'0000'0000'0001)> +
    sventt::Modulus::Generator<UINT64_C(3)>>;

using modmul_type = sventt::PAdic64AVX512<modulus_type>;

constexpr std::uint64_t m{std::uint64_t{1} << 10};

using kernel_type = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type> +
    sventt::IterativeNTT::TransformLength<m> +
    sventt::IterativeNTT::Layers<
        sventt::RadixTwoAVX512::Layer<
            sventt::RadixTwoAVX512::ModularMultiplier<modmul_type> +
            sventt::RadixTwoAVX512::TransformLength<m> +
            sventt::RadixTwoAVX512::StageLength<std::uint64_t{1} << 10> +
            sventt::RadixTwoAVX512::InverseFactor<1>>,
        sventt::RadixTwoAVX512::Layer<
            sventt::RadixTwoAVX512::ModularMultiplier<modmul_type> +
            sventt::RadixTwoAVX512::TransformLength<m> +
            sventt::RadixTwoAVX512::StageLength<std::uint64_t{1} << 9> +
            sventt::RadixTwoAVX512::InverseFactor<1> +
            sventt::RadixTwoAVX512::TwiddleMode<
                sventt::TwiddleTableMode::multiplier_only>>,
        sventt::RadixTwoAVX512::Layer<
            sventt::RadixTwoAVX512::ModularMultiplier<modmul_type> +
            sventt::RadixTwoAVX512::TransformLength<m> +
            sventt::RadixTwoAVX512::StageLength<std::uint64_t{1} << 8> +
            sventt::RadixTwoAVX512::InverseFactor<1>>,
        sventt::RadixTwoAVX512::Layer<
            sventt::RadixTwoAVX512::ModularMultiplier<modmul_type> +
            sventt::RadixTwoAVX512::TransformLength<m> +
            sventt::RadixTwoAVX512::StageLength<std::uint64_t{1} << 7> +
            sventt::RadixTwoAVX512::InverseFactor<1> +
            sventt::RadixTwoAVX512::TwiddleMode<
                sventt::TwiddleTableMode::multiplier_only>>,
        sventt::RadixTwoAVX512::Layer<
            sventt::RadixTwoAVX512::ModularMultiplier<modmul_type> +
            sventt::RadixTwoAVX512::TransformLength<m> +
            sventt::RadixTwoAVX512::StageLength<std::uint64_t{1} << 6> +
            sventt::RadixTwoAVX512::InverseFactor<1> +
            sventt::RadixTwoAVX512::TwiddleMode<
                sventt::TwiddleTableMode::multiplier_only>>,
        sventt::RadixTwoAVX512::Layer<
            sventt::RadixTwoAVX512::ModularMultiplier<modmul_type> +
            sventt::RadixTwoAVX512::TransformLength<m> +
            sventt::RadixTwoAVX512::StageLength<std::uint64_t{1} << 5> +
            sventt::RadixTwoAVX512::InverseFactor<1> +
            sventt::RadixTwoAVX512::TwiddleMode<
                sventt::TwiddleTableMode::multiplier_only>>,
        sventt::RadixTwoAVX512::Layer<
            sventt::RadixTwoAVX512::ModularMultiplier<modmul_type> +
            sventt::RadixTwoAVX512::TransformLength<m> +
            sventt::RadixTwoAVX512::StageLength<std::uint64_t{1} << 4> +
            sventt::RadixTwoAVX512::InverseFactor<1>>,
        sventt::RadixTwoAVX512::Layer<
            sventt::RadixTwoAVX512::ModularMultiplier<modmul_type> +
            sventt::RadixTwoAVX512::TransformLength<m> +
            sventt::RadixTwoAVX512::StageLength<std::uint64_t{1} << 3> +
            sventt::RadixTwoAVX512::InverseFactor<1>>,
        sventt::RadixTwoAVX512::Layer<
            sventt::RadixTwoAVX512::ModularMultiplier<modmul_type> +
            sventt::RadixTwoAVX512::TransformLength<m> +
            sventt::RadixTwoAVX512::StageLength<std::uint64_t{1} << 2> +
            sventt::RadixTwoAVX512::InverseFactor<1>>,
        sventt::RadixTwoAVX512::Layer<
            sventt::RadixTwoAVX512::ModularMultiplier<modmul_type> +
            sventt::RadixTwoAVX512::TransformLength<m> +
            sventt::RadixTwoAVX512::StageLength<std::uint64_t{1} << 1> +
            sventt::RadixTwoAVX512::InverseFactor<m> +
            sventt::RadixTwoAVX512::TwiddleMode<
                sventt::TwiddleTableMode::multiplier_only>>>>;

const std::string name{"iterative, AVX-512, radix-2"};

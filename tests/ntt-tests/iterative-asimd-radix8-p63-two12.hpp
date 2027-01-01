// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2026 Yukimasa Sugizaki

using modulus_type = sventt::Modulus::Layer<
    sventt::Modulus::ModulusValue<UINT64_C(0x7fff'fff9'0000'0001)> +
    sventt::Modulus::Generator<UINT64_C(3)>>;

using modmul_type = sventt::PAdic64ASIMD<modulus_type>;

constexpr std::uint64_t m{std::uint64_t{1} << 12};

using kernel_type = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type> +
    sventt::IterativeNTT::TransformLength<m> +
    sventt::IterativeNTT::Layers<
        sventt::RadixEightASIMD::Layer<
            sventt::RadixEightASIMD::ModularMultiplier<modmul_type> +
            sventt::RadixEightASIMD::TransformLength<m> +
            sventt::RadixEightASIMD::StageLength<std::uint64_t{1} << 12> +
            sventt::RadixEightASIMD::InverseFactor<1> +
            sventt::RadixEightASIMD::TwiddleMode<
                sventt::TwiddleTableMode::multiplier_only>>,
        sventt::RadixEightASIMD::Layer<
            sventt::RadixEightASIMD::ModularMultiplier<modmul_type> +
            sventt::RadixEightASIMD::TransformLength<m> +
            sventt::RadixEightASIMD::StageLength<std::uint64_t{1} << 9> +
            sventt::RadixEightASIMD::InverseFactor<1>>,
        sventt::RadixEightASIMD::Layer<
            sventt::RadixEightASIMD::ModularMultiplier<modmul_type> +
            sventt::RadixEightASIMD::TransformLength<m> +
            sventt::RadixEightASIMD::StageLength<std::uint64_t{1} << 6> +
            sventt::RadixEightASIMD::InverseFactor<1> +
            sventt::RadixEightASIMD::TwiddleMode<
                sventt::TwiddleTableMode::multiplier_only>>,
        sventt::RadixEightASIMD::Layer<
            sventt::RadixEightASIMD::ModularMultiplier<modmul_type> +
            sventt::RadixEightASIMD::TransformLength<m> +
            sventt::RadixEightASIMD::StageLength<std::uint64_t{1} << 3> +
            sventt::RadixEightASIMD::InverseFactor<m>>>>;

const std::string name{"iterative, ASIMD, radix-8, P63"};

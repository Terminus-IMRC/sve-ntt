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
        sventt::RadixEightSVE::Layer<
            sventt::RadixEightSVE::ModularMultiplier<modmul_type> +
            sventt::RadixEightSVE::TransformLength<m> +
            sventt::RadixEightSVE::StageLength<std::uint64_t{1} << 12> +
            sventt::RadixEightSVE::InverseFactor<1> +
            sventt::RadixEightSVE::TwiddleMode<
                sventt::TwiddleTableMode::multiplier_only>>,
        sventt::RadixEightSVE::Layer<
            sventt::RadixEightSVE::ModularMultiplier<modmul_type> +
            sventt::RadixEightSVE::TransformLength<m> +
            sventt::RadixEightSVE::StageLength<std::uint64_t{1} << 9> +
            sventt::RadixEightSVE::InverseFactor<1>>,
        sventt::RadixEightSVE::Layer<
            sventt::RadixEightSVE::ModularMultiplier<modmul_type> +
            sventt::RadixEightSVE::TransformLength<m> +
            sventt::RadixEightSVE::StageLength<std::uint64_t{1} << 6> +
            sventt::RadixEightSVE::InverseFactor<1> +
            sventt::RadixEightSVE::TwiddleMode<
                sventt::TwiddleTableMode::multiplier_only>>,
        sventt::RadixEightSVE::Layer<
            sventt::RadixEightSVE::ModularMultiplier<modmul_type> +
            sventt::RadixEightSVE::TransformLength<m> +
            sventt::RadixEightSVE::StageLength<std::uint64_t{1} << 3> +
            sventt::RadixEightSVE::InverseFactor<m>>>>;

const std::string name{"iterative, SVE, radix-8, P64"};

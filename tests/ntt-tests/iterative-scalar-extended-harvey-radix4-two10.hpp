// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2025 Yukimasa Sugizaki

using modulus_type = sventt::Modulus::Layer<
    sventt::Modulus::ModulusValue<UINT64_C(0x3a00'0000'0000'0001)> +
    sventt::Modulus::Generator<UINT64_C(3)>>;

using modmul_type = sventt::ExtendedHarvey64Scalar<modulus_type>;

constexpr std::uint64_t m{std::uint64_t{1} << 10};

using kernel_type = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type> +
    sventt::IterativeNTT::TransformLength<m> +
    sventt::IterativeNTT::Layers<
        sventt::RadixFourExtendedHarveyScalar::Layer<
            sventt::RadixFourExtendedHarveyScalar::ModularMultiplier<
                modmul_type> +
            sventt::RadixFourExtendedHarveyScalar::TransformLength<m> +
            sventt::RadixFourExtendedHarveyScalar::StageLength<std::uint64_t{1}
                                                               << 10>>,
        sventt::RadixFourExtendedHarveyScalar::Layer<
            sventt::RadixFourExtendedHarveyScalar::ModularMultiplier<
                modmul_type> +
            sventt::RadixFourExtendedHarveyScalar::TransformLength<m> +
            sventt::RadixFourExtendedHarveyScalar::StageLength<std::uint64_t{1}
                                                               << 8>>,
        sventt::RadixFourExtendedHarveyScalar::Layer<
            sventt::RadixFourExtendedHarveyScalar::ModularMultiplier<
                modmul_type> +
            sventt::RadixFourExtendedHarveyScalar::TransformLength<m> +
            sventt::RadixFourExtendedHarveyScalar::StageLength<std::uint64_t{1}
                                                               << 6>>,
        sventt::RadixFourExtendedHarveyScalar::Layer<
            sventt::RadixFourExtendedHarveyScalar::ModularMultiplier<
                modmul_type> +
            sventt::RadixFourExtendedHarveyScalar::TransformLength<m> +
            sventt::RadixFourExtendedHarveyScalar::StageLength<std::uint64_t{1}
                                                               << 4>>,
        sventt::RadixFourExtendedHarveyScalar::Layer<
            sventt::RadixFourExtendedHarveyScalar::ModularMultiplier<
                modmul_type> +
            sventt::RadixFourExtendedHarveyScalar::TransformLength<m> +
            sventt::RadixFourExtendedHarveyScalar::StageLength<std::uint64_t{1}
                                                               << 2> +
            sventt::RadixFourExtendedHarveyScalar::InverseFactor<m>>>>;

const std::string name{"iterative, scalar, radix-4, extended Harvey"};

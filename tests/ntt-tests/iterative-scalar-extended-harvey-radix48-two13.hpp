// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2025 Yukimasa Sugizaki

using modulus_type = sventt::Modulus::Layer<
    sventt::Modulus::ModulusValue<UINT64_C(0x3a00'0000'0000'0001)> +
    sventt::Modulus::Generator<UINT64_C(3)>>;

using modmul_type = sventt::ExtendedHarvey64Scalar<modulus_type>;

constexpr std::uint64_t m{std::uint64_t{1} << 13};

using kernel_type = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type> +
    sventt::IterativeNTT::TransformLength<m> +
    sventt::IterativeNTT::Layers<
        sventt::RadixFourExtendedHarveyScalar::Layer<
            sventt::RadixFourExtendedHarveyScalar::ModularMultiplier<
                modmul_type> +
            sventt::RadixFourExtendedHarveyScalar::TransformLength<m> +
            sventt::RadixFourExtendedHarveyScalar::StageLength<std::uint64_t{1}
                                                               << 13>>,
        sventt::RadixFourExtendedHarveyScalar::Layer<
            sventt::RadixFourExtendedHarveyScalar::ModularMultiplier<
                modmul_type> +
            sventt::RadixFourExtendedHarveyScalar::TransformLength<m> +
            sventt::RadixFourExtendedHarveyScalar::StageLength<std::uint64_t{1}
                                                               << 11>>,
        sventt::RadixEightExtendedHarveyScalar::Layer<
            sventt::RadixEightExtendedHarveyScalar::ModularMultiplier<
                modmul_type> +
            sventt::RadixEightExtendedHarveyScalar::TransformLength<m> +
            sventt::RadixEightExtendedHarveyScalar::StageLength<std::uint64_t{1}
                                                                << 9>>,
        sventt::RadixEightExtendedHarveyScalar::Layer<
            sventt::RadixEightExtendedHarveyScalar::ModularMultiplier<
                modmul_type> +
            sventt::RadixEightExtendedHarveyScalar::TransformLength<m> +
            sventt::RadixEightExtendedHarveyScalar::StageLength<std::uint64_t{1}
                                                                << 6>>,
        sventt::RadixEightExtendedHarveyScalar::Layer<
            sventt::RadixEightExtendedHarveyScalar::ModularMultiplier<
                modmul_type> +
            sventt::RadixEightExtendedHarveyScalar::TransformLength<m> +
            sventt::RadixEightExtendedHarveyScalar::StageLength<std::uint64_t{1}
                                                                << 3> +
            sventt::RadixEightExtendedHarveyScalar::InverseFactor<m>>>>;

const std::string name{"iterative, scalar, radix-4/8, extended Harvey"};

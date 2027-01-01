// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2025 Yukimasa Sugizaki

using modulus_type = sventt::Modulus::Layer<
    sventt::Modulus::ModulusValue<UINT64_C(0x3a00'0000'0000'0001)> +
    sventt::Modulus::Generator<UINT64_C(3)>>;

using modmul_type = sventt::ExtendedHarvey64ASIMD<modulus_type>;

constexpr std::uint64_t m{std::uint64_t{1} << 12};

using kernel_type = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type> +
    sventt::IterativeNTT::TransformLength<m> +
    sventt::IterativeNTT::Layers<
        sventt::RadixEightExtendedHarveyASIMD::Layer<
            sventt::RadixEightExtendedHarveyASIMD::ModularMultiplier<
                modmul_type> +
            sventt::RadixEightExtendedHarveyASIMD::TransformLength<m> +
            sventt::RadixEightExtendedHarveyASIMD::StageLength<std::uint64_t{1}
                                                               << 12>>,
        sventt::RadixEightExtendedHarveyASIMD::Layer<
            sventt::RadixEightExtendedHarveyASIMD::ModularMultiplier<
                modmul_type> +
            sventt::RadixEightExtendedHarveyASIMD::TransformLength<m> +
            sventt::RadixEightExtendedHarveyASIMD::StageLength<std::uint64_t{1}
                                                               << 9>>,
        sventt::RadixEightExtendedHarveyASIMD::Layer<
            sventt::RadixEightExtendedHarveyASIMD::ModularMultiplier<
                modmul_type> +
            sventt::RadixEightExtendedHarveyASIMD::TransformLength<m> +
            sventt::RadixEightExtendedHarveyASIMD::StageLength<std::uint64_t{1}
                                                               << 6>>,
        sventt::RadixEightExtendedHarveyASIMD::Layer<
            sventt::RadixEightExtendedHarveyASIMD::ModularMultiplier<
                modmul_type> +
            sventt::RadixEightExtendedHarveyASIMD::TransformLength<m> +
            sventt::RadixEightExtendedHarveyASIMD::StageLength<std::uint64_t{1}
                                                               << 3> +
            sventt::RadixEightExtendedHarveyASIMD::InverseFactor<m>>>>;

const std::string name{"iterative, ASIMD, radix-8, extended Harvey"};

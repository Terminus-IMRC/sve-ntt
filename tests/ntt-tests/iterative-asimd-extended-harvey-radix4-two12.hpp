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
        sventt::RadixFourExtendedHarveyASIMD::Layer<
            sventt::RadixFourExtendedHarveyASIMD::ModularMultiplier<
                modmul_type> +
            sventt::RadixFourExtendedHarveyASIMD::TransformLength<m> +
            sventt::RadixFourExtendedHarveyASIMD::StageLength<std::uint64_t{1}
                                                              << 12>>,
        sventt::RadixFourExtendedHarveyASIMD::Layer<
            sventt::RadixFourExtendedHarveyASIMD::ModularMultiplier<
                modmul_type> +
            sventt::RadixFourExtendedHarveyASIMD::TransformLength<m> +
            sventt::RadixFourExtendedHarveyASIMD::StageLength<std::uint64_t{1}
                                                              << 10>>,
        sventt::RadixFourExtendedHarveyASIMD::Layer<
            sventt::RadixFourExtendedHarveyASIMD::ModularMultiplier<
                modmul_type> +
            sventt::RadixFourExtendedHarveyASIMD::TransformLength<m> +
            sventt::RadixFourExtendedHarveyASIMD::StageLength<std::uint64_t{1}
                                                              << 8>>,
        sventt::RadixFourExtendedHarveyASIMD::Layer<
            sventt::RadixFourExtendedHarveyASIMD::ModularMultiplier<
                modmul_type> +
            sventt::RadixFourExtendedHarveyASIMD::TransformLength<m> +
            sventt::RadixFourExtendedHarveyASIMD::StageLength<std::uint64_t{1}
                                                              << 6>>,
        sventt::RadixFourExtendedHarveyASIMD::Layer<
            sventt::RadixFourExtendedHarveyASIMD::ModularMultiplier<
                modmul_type> +
            sventt::RadixFourExtendedHarveyASIMD::TransformLength<m> +
            sventt::RadixFourExtendedHarveyASIMD::StageLength<std::uint64_t{1}
                                                              << 4>>,
        sventt::RadixFourExtendedHarveyASIMD::Layer<
            sventt::RadixFourExtendedHarveyASIMD::ModularMultiplier<
                modmul_type> +
            sventt::RadixFourExtendedHarveyASIMD::TransformLength<m> +
            sventt::RadixFourExtendedHarveyASIMD::StageLength<std::uint64_t{1}
                                                              << 2> +
            sventt::RadixFourExtendedHarveyASIMD::InverseFactor<m>>>>;

const std::string name{"iterative, ASIMD, radix-4, extended Harvey"};

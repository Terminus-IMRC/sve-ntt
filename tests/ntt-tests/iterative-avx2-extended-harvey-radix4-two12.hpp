// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2025 Yukimasa Sugizaki

using modulus_type = sventt::Modulus::Layer<
    sventt::Modulus::ModulusValue<UINT64_C(0x3a00'0000'0000'0001)> +
    sventt::Modulus::Generator<UINT64_C(3)>>;

using modmul_type = sventt::ExtendedHarvey64AVX2<modulus_type>;

constexpr std::uint64_t m{std::uint64_t{1} << 12};

using kernel_type = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type> +
    sventt::IterativeNTT::TransformLength<m> +
    sventt::IterativeNTT::Layers<
        sventt::RadixFourExtendedHarveyAVX2::Layer<
            sventt::RadixFourExtendedHarveyAVX2::ModularMultiplier<
                modmul_type> +
            sventt::RadixFourExtendedHarveyAVX2::TransformLength<m> +
            sventt::RadixFourExtendedHarveyAVX2::StageLength<std::uint64_t{1}
                                                             << 12>>,
        sventt::RadixFourExtendedHarveyAVX2::Layer<
            sventt::RadixFourExtendedHarveyAVX2::ModularMultiplier<
                modmul_type> +
            sventt::RadixFourExtendedHarveyAVX2::TransformLength<m> +
            sventt::RadixFourExtendedHarveyAVX2::StageLength<std::uint64_t{1}
                                                             << 10>>,
        sventt::RadixFourExtendedHarveyAVX2::Layer<
            sventt::RadixFourExtendedHarveyAVX2::ModularMultiplier<
                modmul_type> +
            sventt::RadixFourExtendedHarveyAVX2::TransformLength<m> +
            sventt::RadixFourExtendedHarveyAVX2::StageLength<std::uint64_t{1}
                                                             << 8>>,
        sventt::RadixFourExtendedHarveyAVX2::Layer<
            sventt::RadixFourExtendedHarveyAVX2::ModularMultiplier<
                modmul_type> +
            sventt::RadixFourExtendedHarveyAVX2::TransformLength<m> +
            sventt::RadixFourExtendedHarveyAVX2::StageLength<std::uint64_t{1}
                                                             << 6>>,
        sventt::RadixFourExtendedHarveyAVX2::Layer<
            sventt::RadixFourExtendedHarveyAVX2::ModularMultiplier<
                modmul_type> +
            sventt::RadixFourExtendedHarveyAVX2::TransformLength<m> +
            sventt::RadixFourExtendedHarveyAVX2::StageLength<std::uint64_t{1}
                                                             << 4>>,
        sventt::RadixFourExtendedHarveyAVX2::Layer<
            sventt::RadixFourExtendedHarveyAVX2::ModularMultiplier<
                modmul_type> +
            sventt::RadixFourExtendedHarveyAVX2::TransformLength<m> +
            sventt::RadixFourExtendedHarveyAVX2::StageLength<std::uint64_t{1}
                                                             << 2> +
            sventt::RadixFourExtendedHarveyAVX2::InverseFactor<m>>>>;

const std::string name{"iterative, AVX2, radix-4, extended Harvey"};

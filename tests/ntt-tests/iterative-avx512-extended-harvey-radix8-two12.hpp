// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2025 Yukimasa Sugizaki

using modulus_type = sventt::Modulus::Layer<
    sventt::Modulus::ModulusValue<UINT64_C(0x3a00'0000'0000'0001)> +
    sventt::Modulus::Generator<UINT64_C(3)>>;

using modmul_type = sventt::ExtendedHarvey64AVX512<modulus_type>;

constexpr std::uint64_t m{std::uint64_t{1} << 12};

using kernel_type = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type> +
    sventt::IterativeNTT::TransformLength<m> +
    sventt::IterativeNTT::Layers<
        sventt::RadixEightExtendedHarveyAVX512::Layer<
            sventt::RadixEightExtendedHarveyAVX512::ModularMultiplier<
                modmul_type> +
            sventt::RadixEightExtendedHarveyAVX512::TransformLength<m> +
            sventt::RadixEightExtendedHarveyAVX512::StageLength<std::uint64_t{1}
                                                                << 12>>,
        sventt::RadixEightExtendedHarveyAVX512::Layer<
            sventt::RadixEightExtendedHarveyAVX512::ModularMultiplier<
                modmul_type> +
            sventt::RadixEightExtendedHarveyAVX512::TransformLength<m> +
            sventt::RadixEightExtendedHarveyAVX512::StageLength<std::uint64_t{1}
                                                                << 9>>,
        sventt::RadixEightExtendedHarveyAVX512::Layer<
            sventt::RadixEightExtendedHarveyAVX512::ModularMultiplier<
                modmul_type> +
            sventt::RadixEightExtendedHarveyAVX512::TransformLength<m> +
            sventt::RadixEightExtendedHarveyAVX512::StageLength<std::uint64_t{1}
                                                                << 6>>,
        sventt::RadixEightExtendedHarveyAVX512::Layer<
            sventt::RadixEightExtendedHarveyAVX512::ModularMultiplier<
                modmul_type> +
            sventt::RadixEightExtendedHarveyAVX512::TransformLength<m> +
            sventt::RadixEightExtendedHarveyAVX512::StageLength<std::uint64_t{1}
                                                                << 3> +
            sventt::RadixEightExtendedHarveyAVX512::InverseFactor<m>>>>;

const std::string name{"iterative, AVX512, radix-8, extended Harvey"};

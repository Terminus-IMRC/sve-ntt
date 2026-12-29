// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2025 Yukimasa Sugizaki

using modulus_type =
    sventt::Modulus<UINT64_C(0x3a00'0000'0000'0001), UINT64_C(3)>;

using modmul_type = sventt::ExtendedHarvey64AVX2<modulus_type>;

constexpr std::uint64_t m{std::uint64_t{1} << 13};

using kernel_type = sventt::IterativeNTT<
    modulus_type, m,
    sventt::RadixFourExtendedHarveyAVX2Layer<modmul_type, m,
                                             std::uint64_t{1} << 13>,
    sventt::RadixFourExtendedHarveyAVX2Layer<modmul_type, m,
                                             std::uint64_t{1} << 11>,
    sventt::RadixEightExtendedHarveyAVX2Layer<modmul_type, m,
                                              std::uint64_t{1} << 9>,
    sventt::RadixEightExtendedHarveyAVX2Layer<modmul_type, m,
                                              std::uint64_t{1} << 6>,
    sventt::RadixEightExtendedHarveyAVX2Layer<modmul_type, m,
                                              std::uint64_t{1} << 3, m>>;

const std::string name{"iterative, AVX2, radix-4/8, extended Harvey"};

// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2025 Yukimasa Sugizaki

using modulus_type =
    sventt::Modulus<UINT64_C(0x3a00'0000'0000'0001), UINT64_C(3)>;

using modmul_type = sventt::ExtendedHarvey64Scalar<modulus_type>;

constexpr std::uint64_t m{std::uint64_t{1} << 10};

using kernel_type = sventt::IterativeNTT<
    modulus_type, m,
    sventt::RadixFourExtendedHarveyScalarLayer<modmul_type, m,
                                               std::uint64_t{1} << 10>,
    sventt::RadixFourExtendedHarveyScalarLayer<modmul_type, m,
                                               std::uint64_t{1} << 8>,
    sventt::RadixFourExtendedHarveyScalarLayer<modmul_type, m,
                                               std::uint64_t{1} << 6>,
    sventt::RadixFourExtendedHarveyScalarLayer<modmul_type, m,
                                               std::uint64_t{1} << 4>,
    sventt::RadixFourExtendedHarveyScalarLayer<modmul_type, m,
                                               std::uint64_t{1} << 2, m>>;

const std::string name{"iterative, scalar, radix-4, extended Harvey"};

// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2026 Yukimasa Sugizaki

using modulus_type =
    sventt::Modulus<UINT64_C(0x000f'ffff'f300'0001), UINT64_C(11)>;

using modmul_type = sventt::UnsignedBinary64MontgomeryAVX2<modulus_type>;

constexpr std::uint64_t m{std::uint64_t{1} << 12};

using kernel_type = sventt::IterativeNTT<
    modulus_type, m,
    sventt::RadixEightAVX2Layer<modmul_type, m, std::uint64_t{1} << 12, 1,
                                 true>,
    sventt::RadixFourAVX2Layer<modmul_type, m, std::uint64_t{1} << 9, 1,
                                false>,
    sventt::RadixTwoAVX2Layer<modmul_type, m, std::uint64_t{1} << 7, 1,
                               true>,
    sventt::RadixEightAVX2Layer<modmul_type, m, std::uint64_t{1} << 6, 1,
                                 false>,
    sventt::RadixEightAVX2Layer<modmul_type, m, std::uint64_t{1} << 3, m,
                                 true>>;

const std::string name{"iterative, AVX2, binary64 montgomery, radix-2,4,8"};

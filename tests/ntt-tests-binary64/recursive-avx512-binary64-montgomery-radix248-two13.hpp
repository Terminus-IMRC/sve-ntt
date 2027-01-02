// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2026 Yukimasa Sugizaki

using modulus_type =
    sventt::Modulus<UINT64_C(0x000f'ffff'f300'0001), UINT64_C(11)>;

using modmul_type = sventt::UnsignedBinary64MontgomeryAVX512<modulus_type>;

constexpr std::uint64_t m{std::uint64_t{1} << 13};

using inner_inner_kernel_type = sventt::IterativeNTT<
    modulus_type, std::uint64_t{1} << 9,
    sventt::RadixEightAVX512Layer<modmul_type, std::uint64_t{1} << 9,
                                  std::uint64_t{1} << 9, 1, true>,
    sventt::RadixFourAVX512Layer<modmul_type, std::uint64_t{1} << 9,
                                 std::uint64_t{1} << 6, 1, true>,
    sventt::RadixTwoAVX512Layer<modmul_type, std::uint64_t{1} << 9,
                                std::uint64_t{1} << 4, 1, false>,
    sventt::RadixEightAVX512Layer<modmul_type, std::uint64_t{1} << 9,
                                  std::uint64_t{1} << 3, m, false>>;

using inner_kernel_type = sventt::RecursiveNTT<
    modulus_type, std::uint64_t{1} << 10,
    sventt::RadixTwoAVX512Layer<modmul_type, std::uint64_t{1} << 10,
                                std::uint64_t{1} << 10, 1, false>,
    inner_inner_kernel_type, false>;

using kernel_type = sventt::RecursiveNTT<
    modulus_type, m, sventt::RadixEightAVX512Layer<modmul_type, m, m, 1, true>,
    inner_kernel_type, false>;

const std::string name{"recursive, AVX-512, binary64 montgomery, radix-2,4,8"};

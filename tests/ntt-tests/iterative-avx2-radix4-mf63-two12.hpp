// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2025 Yukimasa Sugizaki

using modulus_type =
    sventt::Modulus<UINT64_C(0x7fff'fff9'0000'0001), UINT64_C(3)>;

using modmul_type = sventt::MontgomeryFriendlyPAdic64AVX2<modulus_type>;

constexpr std::uint64_t m{std::uint64_t{1} << 12};

using kernel_type = sventt::IterativeNTT<
    modulus_type, m,
    sventt::RadixFourAVX2Layer<modmul_type, m, std::uint64_t{1} << 12, 1,
                               false>,
    sventt::RadixFourAVX2Layer<modmul_type, m, std::uint64_t{1} << 10, 1,
                               false>,
    sventt::RadixFourAVX2Layer<modmul_type, m, std::uint64_t{1} << 8, 1, false>,
    sventt::RadixFourAVX2Layer<modmul_type, m, std::uint64_t{1} << 6, 1, false>,
    sventt::RadixFourAVX2Layer<modmul_type, m, std::uint64_t{1} << 4, 1, true>,
    sventt::RadixFourAVX2Layer<modmul_type, m, std::uint64_t{1} << 2, m, true>>;

const std::string name{"iterative, AVX2, radix-4, MF63"};

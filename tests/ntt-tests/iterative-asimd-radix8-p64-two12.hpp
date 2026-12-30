// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2026 Yukimasa Sugizaki

using modulus_type =
    sventt::Modulus<UINT64_C(0xffff'fc6e'8000'0001), UINT64_C(3)>;

using modmul_type = sventt::PAdic64ASIMD<modulus_type>;

constexpr std::uint64_t m{std::uint64_t{1} << 12};

using kernel_type = sventt::IterativeNTT<
    modulus_type, m,
    sventt::RadixEightASIMDLayer<modmul_type, m, std::uint64_t{1} << 12, 1,
                                 false>,
    sventt::RadixEightASIMDLayer<modmul_type, m, std::uint64_t{1} << 9, 1,
                                 true>,
    sventt::RadixEightASIMDLayer<modmul_type, m, std::uint64_t{1} << 6, 1,
                                 false>,
    sventt::RadixEightASIMDLayer<modmul_type, m, std::uint64_t{1} << 3, m,
                                 true>>;

const std::string name{"iterative, ASIMD, radix-8, P64"};

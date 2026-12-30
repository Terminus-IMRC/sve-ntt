// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2026 Yukimasa Sugizaki

using modulus_type =
    sventt::Modulus<UINT64_C(0x7fff'fff9'0000'0001), UINT64_C(3)>;

using modmul_type = sventt::PAdic64AVX512<modulus_type>;

constexpr std::uint64_t m{std::uint64_t{1} << 12};

using kernel_type = sventt::IterativeNTT<
    modulus_type, m,
    sventt::RadixEightAVX512Layer<modmul_type, m, std::uint64_t{1} << 12, 1,
                                  false>,
    sventt::RadixEightAVX512Layer<modmul_type, m, std::uint64_t{1} << 9, 1,
                                  true>,
    sventt::RadixEightAVX512Layer<modmul_type, m, std::uint64_t{1} << 6, 1,
                                  false>,
    sventt::RadixEightAVX512Layer<modmul_type, m, std::uint64_t{1} << 3, m,
                                  true>>;

const std::string name{"iterative, AVX-512, radix-8, P63"};

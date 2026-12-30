// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2026 Yukimasa Sugizaki

using modulus_type =
    sventt::Modulus<UINT64_C(0x0003'ffff'ffff'c001), UINT64_C(11)>;

using modmul_type = sventt::LazyPAdic64AVX512IFMA<modulus_type>;

constexpr std::uint64_t m{std::uint64_t{1} << 12};

using kernel_type = sventt::IterativeNTT<
    modulus_type, m,
    sventt::LazyRadixFourAVX512Layer<modmul_type, m, std::uint64_t{1} << 12, 1,
                                     true>,
    sventt::LazyRadixFourAVX512Layer<modmul_type, m, std::uint64_t{1} << 10, 1,
                                     true>,
    sventt::LazyRadixFourAVX512Layer<modmul_type, m, std::uint64_t{1} << 8, 1,
                                     true>,
    sventt::LazyRadixFourAVX512Layer<modmul_type, m, std::uint64_t{1} << 6, 1,
                                     true>,
    sventt::LazyRadixFourAVX512Layer<modmul_type, m, std::uint64_t{1} << 4, 1,
                                     true>,
    sventt::LazyRadixFourAVX512Layer<modmul_type, m, std::uint64_t{1} << 2, m,
                                     true>>;

const std::string name{"iterative, AVX-512 IFMA, lazy radix-4, P50"};

// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2025 Yukimasa Sugizaki

using modulus_type =
    sventt::Modulus<UINT64_C(0x3a00'0000'0000'0001), UINT64_C(3)>;

using modmul_type = sventt::PAdic64AVX512<modulus_type>;

constexpr std::uint64_t m{std::uint64_t{1} << 13};

using inner_column_kernel_type = sventt::IterativeNTT<
    modulus_type, std::uint64_t{1} << 7,
    sventt::RadixEightAVX512Layer<modmul_type, std::uint64_t{1} << 7,
                                  std::uint64_t{1} << 7>,
    sventt::RadixFourAVX512Layer<modmul_type, std::uint64_t{1} << 7,
                                 std::uint64_t{1} << 4>,
    sventt::RadixFourAVX512Layer<modmul_type, std::uint64_t{1} << 7,
                                 std::uint64_t{1} << 2, m>>;

using inner_row_kernel_type = sventt::IterativeNTT<
    modulus_type, std::uint64_t{1} << 6,
    sventt::RadixEightAVX512Layer<modmul_type, std::uint64_t{1} << 6,
                                  std::uint64_t{1} << 6>,
    sventt::RadixEightAVX512Layer<modmul_type, std::uint64_t{1} << 6,
                                  std::uint64_t{1} << 3>>;

using kernel_type =
    sventt::RecursiveNTT<modulus_type, m,
                         sventt::BlockedGenericAVX512Layer<
                             modmul_type, m, inner_column_kernel_type, 8, 2, 64,
                             sventt::TransposeAVX512InRegister<8, 64>, 1, true,
                             sventt::TwiddleTableMode::full>,
                         inner_row_kernel_type, false>;

const std::string name{"recursive, AVX-512, blocked four-step, fused twiddle"};

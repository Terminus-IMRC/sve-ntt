// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2025 Yukimasa Sugizaki

using modulus_type =
    sventt::Modulus<UINT64_C(0x3a00'0000'0000'0001), UINT64_C(3)>;

using modmul_type = sventt::PAdic64ASIMD<modulus_type>;

constexpr std::uint64_t m{std::uint64_t{1} << 15};

using inner_column_kernel_type = sventt::IterativeNTT<
    modulus_type, std::uint64_t{1} << 9,
    sventt::RadixEightASIMDLayer<modmul_type, std::uint64_t{1} << 9,
                                 std::uint64_t{1} << 9>,
    sventt::RadixFourASIMDLayer<modmul_type, std::uint64_t{1} << 9,
                                std::uint64_t{1} << 6>,
    sventt::RadixTwoASIMDLayer<modmul_type, std::uint64_t{1} << 9,
                               std::uint64_t{1} << 4>,
    sventt::RadixEightASIMDLayer<modmul_type, std::uint64_t{1} << 9,
                                 std::uint64_t{1} << 3, m>>;

using inner_row_kernel_type = sventt::IterativeNTT<
    modulus_type, std::uint64_t{1} << 6,
    sventt::RadixEightASIMDLayer<modmul_type, std::uint64_t{1} << 6,
                                 std::uint64_t{1} << 6>,
    sventt::RadixEightASIMDLayer<modmul_type, std::uint64_t{1} << 6,
                                 std::uint64_t{1} << 3>>;

using kernel_type = sventt::RecursiveNTT<
    modulus_type, m,
    sventt::GenericASIMDLayer<modmul_type, m, inner_column_kernel_type, 8, 2,
                              sventt::TransposeParallelASIMDInRegister<8, 64>,
                              false, 1, true, sventt::TwiddleTableMode::full>,
    inner_row_kernel_type, false>;

const std::string name{"recursive, ASIMD, four-step, fused twiddle"};

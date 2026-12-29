// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2025 Yukimasa Sugizaki

using modulus_type =
    sventt::Modulus<UINT64_C(0x3a00'0000'0004'8001), UINT64_C(3)>;

using modmul_type = sventt::PAdic64Scalar<modulus_type>;

constexpr std::uint64_t m{std::uint64_t{1} << 12};

using inner_column_kernel_type = sventt::IterativeNTT<
    modulus_type, std::uint64_t{1} << 8,
    sventt::RadixEightScalarLayer<modmul_type, std::uint64_t{1} << 8,
                                  std::uint64_t{1} << 8>,
    sventt::RadixFourScalarLayer<modmul_type, std::uint64_t{1} << 8,
                                 std::uint64_t{1} << 5>,
    sventt::RadixEightScalarLayer<modmul_type, std::uint64_t{1} << 8,
                                  std::uint64_t{1} << 3, m>>;

using inner_row_kernel_type = sventt::IterativeNTT<
    modulus_type, std::uint64_t{1} << 4,
    sventt::RadixFourScalarLayer<modmul_type, std::uint64_t{1} << 4,
                                 std::uint64_t{1} << 4>,
    sventt::RadixFourScalarLayer<modmul_type, std::uint64_t{1} << 4,
                                 std::uint64_t{1} << 2>>;

using kernel_type =
    sventt::RecursiveNTT<modulus_type, m,
                         sventt::GenericScalarLayer<
                             modmul_type, m, inner_column_kernel_type, 1, true>,
                         inner_row_kernel_type, false>;

const std::string name{
    "recursive, scalar, four-step, non-friendly, fused twiddle"};

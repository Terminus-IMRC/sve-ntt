// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2025 Yukimasa Sugizaki

using modulus_type = sventt::Modulus::Layer<
    sventt::Modulus::ModulusValue<UINT64_C(0x3a00'0000'0000'0001)> +
    sventt::Modulus::Generator<UINT64_C(3)>>;

constexpr std::uint64_t m{std::uint64_t{1} << 13};

using inner_column_kernel_type = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type> +
    sventt::IterativeNTT::TransformLength<std::uint64_t{1} << 9> +
    sventt::IterativeNTT::Layers<
        sventt::RadixEightScalar::Layer<
            sventt::RadixEightScalar::ModularMultiplier<
                sventt::PAdic64Scalar<modulus_type>> +
            sventt::RadixEightScalar::TransformLength<std::uint64_t{1} << 9> +
            sventt::RadixEightScalar::StageLength<std::uint64_t{1} << 9>>,
        sventt::RadixFourScalar::Layer<
            sventt::RadixFourScalar::ModularMultiplier<
                sventt::FixedPoint64Scalar<modulus_type>> +
            sventt::RadixFourScalar::TransformLength<std::uint64_t{1} << 9> +
            sventt::RadixFourScalar::StageLength<std::uint64_t{1} << 6>>,
        sventt::RadixTwoScalar::Layer<
            sventt::RadixTwoScalar::ModularMultiplier<
                sventt::PAdic64Scalar<modulus_type>> +
            sventt::RadixTwoScalar::TransformLength<std::uint64_t{1} << 9> +
            sventt::RadixTwoScalar::StageLength<std::uint64_t{1} << 4>>,
        sventt::RadixEightScalar::Layer<
            sventt::RadixEightScalar::ModularMultiplier<
                sventt::FixedPoint64Scalar<modulus_type>> +
            sventt::RadixEightScalar::TransformLength<std::uint64_t{1} << 9> +
            sventt::RadixEightScalar::StageLength<std::uint64_t{1} << 3> +
            sventt::RadixEightScalar::InverseFactor<m>>>>;

using inner_row_kernel_type = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type> +
    sventt::IterativeNTT::TransformLength<std::uint64_t{1} << 4> +
    sventt::IterativeNTT::Layers<
        sventt::RadixFourScalar::Layer<
            sventt::RadixFourScalar::ModularMultiplier<
                sventt::FixedPoint64Scalar<modulus_type>> +
            sventt::RadixFourScalar::TransformLength<std::uint64_t{1} << 4> +
            sventt::RadixFourScalar::StageLength<std::uint64_t{1} << 4>>,
        sventt::RadixFourScalar::Layer<
            sventt::RadixFourScalar::ModularMultiplier<
                sventt::PAdic64Scalar<modulus_type>> +
            sventt::RadixFourScalar::TransformLength<std::uint64_t{1} << 4> +
            sventt::RadixFourScalar::StageLength<std::uint64_t{1} << 2>>>>;

using kernel_type = sventt::RecursiveNTT::Layer<
    sventt::RecursiveNTT::ModulusType<modulus_type> +
    sventt::RecursiveNTT::TransformLength<m> +
    sventt::RecursiveNTT::OuterLayer<sventt::GenericScalar::Layer<
        sventt::GenericScalar::ModularMultiplier<
            sventt::PAdic64Scalar<modulus_type>> +
        sventt::GenericScalar::TransformLength<m> +
        sventt::GenericScalar::InnerKernel<inner_column_kernel_type> +
        sventt::GenericScalar::InverseFactor<1> +
        sventt::GenericScalar::FuseTwiddle>> +
    sventt::RecursiveNTT::InnerKernel<inner_row_kernel_type>>;

const std::string name{"recursive, scalar, four-step, fused twiddle"};

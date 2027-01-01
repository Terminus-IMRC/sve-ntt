// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2025 Yukimasa Sugizaki

using modulus_type = sventt::Modulus::Layer<
    sventt::Modulus::ModulusValue<UINT64_C(0x3a00'0000'0000'0001)> +
    sventt::Modulus::Generator<UINT64_C(3)>>;

constexpr std::uint64_t m{std::uint64_t{1} << 5};

using inner_kernel_type = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type> +
    sventt::IterativeNTT::TransformLength<std::uint64_t{1} << 4> +
    sventt::IterativeNTT::Layers<
        sventt::RadixTwoScalar::Layer<
            sventt::RadixTwoScalar::ModularMultiplier<
                sventt::PAdic64Scalar<modulus_type>> +
            sventt::RadixTwoScalar::TransformLength<std::uint64_t{1} << 4> +
            sventt::RadixTwoScalar::StageLength<std::uint64_t{1} << 4>>,
        sventt::RadixTwoScalar::Layer<
            sventt::RadixTwoScalar::ModularMultiplier<
                sventt::FixedPoint64Scalar<modulus_type>> +
            sventt::RadixTwoScalar::TransformLength<std::uint64_t{1} << 4> +
            sventt::RadixTwoScalar::StageLength<std::uint64_t{1} << 3>>,
        sventt::RadixTwoScalar::Layer<
            sventt::RadixTwoScalar::ModularMultiplier<
                sventt::FixedPoint64Scalar<modulus_type>> +
            sventt::RadixTwoScalar::TransformLength<std::uint64_t{1} << 4> +
            sventt::RadixTwoScalar::StageLength<std::uint64_t{1} << 2>>,
        sventt::RadixTwoScalar::Layer<
            sventt::RadixTwoScalar::ModularMultiplier<
                sventt::PAdic64Scalar<modulus_type>> +
            sventt::RadixTwoScalar::TransformLength<std::uint64_t{1} << 4> +
            sventt::RadixTwoScalar::StageLength<std::uint64_t{1} << 1> +
            sventt::RadixTwoScalar::InverseFactor<m>>>>;

using kernel_type = sventt::RecursiveNTT::Layer<
    sventt::RecursiveNTT::ModulusType<modulus_type> +
    sventt::RecursiveNTT::TransformLength<m> +
    sventt::RecursiveNTT::OuterLayer<sventt::RadixTwoScalar::Layer<
        sventt::RadixTwoScalar::ModularMultiplier<
            sventt::FixedPoint64Scalar<modulus_type>> +
        sventt::RadixTwoScalar::TransformLength<m> +
        sventt::RadixTwoScalar::StageLength<m>>> +
    sventt::RecursiveNTT::InnerKernel<inner_kernel_type>>;

const std::string name{"recursive, scalar, radix-2"};

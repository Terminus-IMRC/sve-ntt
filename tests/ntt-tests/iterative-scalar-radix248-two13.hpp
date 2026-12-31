// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2025 Yukimasa Sugizaki

using modulus_type = sventt::Modulus::Layer<
    sventt::Modulus::ModulusValue<UINT64_C(0x3a00'0000'0000'0001)> +
    sventt::Modulus::Generator<UINT64_C(3)>>;

constexpr std::uint64_t m{std::uint64_t{1} << 13};

using kernel_type = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type> +
    sventt::IterativeNTT::TransformLength<m> +
    sventt::IterativeNTT::Layers<
        sventt::RadixFourScalar::Layer<
            sventt::RadixFourScalar::ModularMultiplier<
                sventt::FixedPoint64Scalar<modulus_type>> +
            sventt::RadixFourScalar::TransformLength<m> +
            sventt::RadixFourScalar::StageLength<std::uint64_t{1} << 13>>,
        sventt::RadixFourScalar::Layer<
            sventt::RadixFourScalar::ModularMultiplier<
                sventt::FixedPoint64Scalar<modulus_type>> +
            sventt::RadixFourScalar::TransformLength<m> +
            sventt::RadixFourScalar::StageLength<std::uint64_t{1} << 11>>,
        sventt::RadixEightScalar::Layer<
            sventt::RadixEightScalar::ModularMultiplier<
                sventt::PAdic64Scalar<modulus_type>> +
            sventt::RadixEightScalar::TransformLength<m> +
            sventt::RadixEightScalar::StageLength<std::uint64_t{1} << 9>>,
        sventt::RadixFourScalar::Layer<
            sventt::RadixFourScalar::ModularMultiplier<
                sventt::PAdic64Scalar<modulus_type>> +
            sventt::RadixFourScalar::TransformLength<m> +
            sventt::RadixFourScalar::StageLength<std::uint64_t{1} << 6>>,
        sventt::RadixTwoScalar::Layer<
            sventt::RadixTwoScalar::ModularMultiplier<
                sventt::FixedPoint64Scalar<modulus_type>> +
            sventt::RadixTwoScalar::TransformLength<m> +
            sventt::RadixTwoScalar::StageLength<std::uint64_t{1} << 4>>,
        sventt::RadixEightScalar::Layer<
            sventt::RadixEightScalar::ModularMultiplier<
                sventt::PAdic64Scalar<modulus_type>> +
            sventt::RadixEightScalar::TransformLength<m> +
            sventt::RadixEightScalar::StageLength<std::uint64_t{1} << 3> +
            sventt::RadixEightScalar::InverseFactor<m>>>>;

const std::string name{"iterative, scalar, radix-2,4,8"};

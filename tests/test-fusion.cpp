// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2025 Yukimasa Sugizaki

#include <cstdint>
#include <random>
#include <vector>

#include <gtest/gtest.h>

#include <sventt/sventt.hpp>

#include "ntt-reference.hpp"

namespace {

template <class kernel_type> void check_kernel(void) {
  constexpr std::uint64_t m{kernel_type::get_m()};
  using modulus_type = typename kernel_type::modulus_type;
  constexpr std::uint64_t N{modulus_type::get_modulus()};
  constexpr std::uint64_t generator{modulus_type::get_generator()};

  std::default_random_engine gen{12345};
  std::uniform_int_distribution<std::uint64_t> dist{UINT64_C(0), N - 1};
  std::vector<std::uint64_t> src(m), dst(m), ref(m);
  std::generate(src.begin(), src.end(), [&gen, &dist] { return dist(gen); });

  const NTTReference reference{m, N, generator};
  const sventt::NTT<kernel_type> ntt{true, true, false};

  ntt.compute_forward(dst.data(), src.data());
  reference.compute_forward(ref.data(), src.data());
  for (std::uint64_t i{}; i < m; ++i) {
    ASSERT_EQ(dst[i] % N, ref[i]) << "forward out-of-place, i = " << i;
  }

  dst = src;
  ntt.compute_forward(dst.data());
  for (std::uint64_t i{}; i < m; ++i) {
    ASSERT_EQ(dst[i] % N, ref[i]) << "forward in-place, i = " << i;
  }

  ntt.compute_inverse(dst.data(), src.data());
  reference.compute_inverse(ref.data(), src.data());
  for (std::uint64_t i{}; i < m; ++i) {
    ASSERT_EQ(dst[i] % N, ref[i]) << "inverse out-of-place, i = " << i;
  }

  dst = src;
  ntt.compute_inverse(dst.data());
  for (std::uint64_t i{}; i < m; ++i) {
    ASSERT_EQ(dst[i] % N, ref[i]) << "inverse in-place, i = " << i;
  }
}

using modulus_friendly_type =
    sventt::Modulus<UINT64_C(0x3a00'0000'0000'0001), UINT64_C(3)>;
using modulus_nonfriendly_type =
    sventt::Modulus<UINT64_C(0x3a00'0000'0004'8001), UINT64_C(3)>;

using scalar_modmul_friendly_type =
    sventt::PAdic64Scalar<modulus_friendly_type>;
using scalar_modmul_nonfriendly_type =
    sventt::PAdic64Scalar<modulus_nonfriendly_type>;
using scalar_modmul_fixed_type =
    sventt::FixedPoint64Scalar<modulus_friendly_type>;

using scalar_friendly_column_kernel_type = sventt::IterativeNTT<
    modulus_friendly_type, UINT64_C(64),
    sventt::RadixEightScalarLayer<scalar_modmul_friendly_type, UINT64_C(64),
                                  UINT64_C(64)>,
    sventt::RadixEightScalarLayer<scalar_modmul_friendly_type, UINT64_C(64),
                                  UINT64_C(8), UINT64_C(1024)>>;

using scalar_friendly_row_kernel_type = sventt::IterativeNTT<
    modulus_friendly_type, UINT64_C(16),
    sventt::RadixFourScalarLayer<scalar_modmul_fixed_type, UINT64_C(16),
                                 UINT64_C(16)>,
    sventt::RadixFourScalarLayer<scalar_modmul_friendly_type, UINT64_C(16),
                                 UINT64_C(4)>>;

using scalar_friendly_kernel_type = sventt::RecursiveNTT<
    modulus_friendly_type, UINT64_C(1024),
    sventt::GenericScalarLayer<scalar_modmul_friendly_type, UINT64_C(1024),
                               scalar_friendly_column_kernel_type, 1, true>,
    scalar_friendly_row_kernel_type, false>;

using scalar_fixed_kernel_type = sventt::RecursiveNTT<
    modulus_friendly_type, UINT64_C(1024),
    sventt::GenericScalarLayer<scalar_modmul_fixed_type, UINT64_C(1024),
                               scalar_friendly_column_kernel_type, 1, true>,
    scalar_friendly_row_kernel_type, false>;

using scalar_nonfriendly_column_kernel_type = sventt::IterativeNTT<
    modulus_nonfriendly_type, UINT64_C(256),
    sventt::RadixEightScalarLayer<scalar_modmul_nonfriendly_type, UINT64_C(256),
                                  UINT64_C(256)>,
    sventt::RadixFourScalarLayer<scalar_modmul_nonfriendly_type, UINT64_C(256),
                                 UINT64_C(32)>,
    sventt::RadixEightScalarLayer<scalar_modmul_nonfriendly_type, UINT64_C(256),
                                  UINT64_C(8), UINT64_C(4096)>>;

using scalar_nonfriendly_row_kernel_type = sventt::IterativeNTT<
    modulus_nonfriendly_type, UINT64_C(16),
    sventt::RadixFourScalarLayer<scalar_modmul_nonfriendly_type, UINT64_C(16),
                                 UINT64_C(16)>,
    sventt::RadixFourScalarLayer<scalar_modmul_nonfriendly_type, UINT64_C(16),
                                 UINT64_C(4)>>;

using scalar_nonfriendly_kernel_type = sventt::RecursiveNTT<
    modulus_nonfriendly_type, UINT64_C(4096),
    sventt::GenericScalarLayer<scalar_modmul_nonfriendly_type, UINT64_C(4096),
                               scalar_nonfriendly_column_kernel_type, 1, true>,
    scalar_nonfriendly_row_kernel_type, false>;

TEST(Fusion, ScalarFriendly) { check_kernel<scalar_friendly_kernel_type>(); }

TEST(Fusion, ScalarFixedPoint) { check_kernel<scalar_fixed_kernel_type>(); }

TEST(Fusion, ScalarNonfriendly) {
  check_kernel<scalar_nonfriendly_kernel_type>();
}

#if defined(__AVX2__)

using avx2_modmul_friendly_type =
    sventt::MontgomeryFriendlyPAdic64AVX2<modulus_friendly_type>;
using avx2_modmul_nonfriendly_type =
    sventt::PAdic64AVX2<modulus_nonfriendly_type>;

using avx2_friendly_column_kernel_type = sventt::IterativeNTT<
    modulus_friendly_type, UINT64_C(64),
    sventt::RadixEightAVX2Layer<avx2_modmul_friendly_type, UINT64_C(64),
                                UINT64_C(64)>,
    sventt::RadixEightAVX2Layer<avx2_modmul_friendly_type, UINT64_C(64),
                                UINT64_C(8), UINT64_C(2048)>>;

using avx2_friendly_row_kernel_type = sventt::IterativeNTT<
    modulus_friendly_type, UINT64_C(32),
    sventt::RadixEightAVX2Layer<avx2_modmul_friendly_type, UINT64_C(32),
                                UINT64_C(32)>,
    sventt::RadixFourAVX2Layer<avx2_modmul_friendly_type, UINT64_C(32),
                               UINT64_C(4)>>;

using avx2_friendly_generic_kernel_type = sventt::RecursiveNTT<
    modulus_friendly_type, UINT64_C(2048),
    sventt::GenericAVX2Layer<
        avx2_modmul_friendly_type, UINT64_C(2048),
        avx2_friendly_column_kernel_type, UINT64_C(8), UINT64_C(2),
        sventt::TransposeParallelAVX2InRegister<UINT64_C(8), UINT64_C(16)>,
        false, 1, true>,
    avx2_friendly_row_kernel_type, false>;

using avx2_friendly_blocked_kernel_type = sventt::RecursiveNTT<
    modulus_friendly_type, UINT64_C(2048),
    sventt::BlockedGenericAVX2Layer<
        avx2_modmul_friendly_type, UINT64_C(2048),
        avx2_friendly_column_kernel_type, UINT64_C(8), UINT64_C(2),
        UINT64_C(16),
        sventt::TransposeAVX2InRegister<UINT64_C(8), UINT64_C(16)>, 1, true>,
    avx2_friendly_row_kernel_type, false>;

using avx2_nonfriendly_column_kernel_type = sventt::IterativeNTT<
    modulus_nonfriendly_type, UINT64_C(64),
    sventt::RadixEightAVX2Layer<avx2_modmul_nonfriendly_type, UINT64_C(64),
                                UINT64_C(64)>,
    sventt::RadixEightAVX2Layer<avx2_modmul_nonfriendly_type, UINT64_C(64),
                                UINT64_C(8), UINT64_C(2048)>>;

using avx2_nonfriendly_row_kernel_type = sventt::IterativeNTT<
    modulus_nonfriendly_type, UINT64_C(32),
    sventt::RadixEightAVX2Layer<avx2_modmul_nonfriendly_type, UINT64_C(32),
                                UINT64_C(32)>,
    sventt::RadixFourAVX2Layer<avx2_modmul_nonfriendly_type, UINT64_C(32),
                               UINT64_C(4)>>;

using avx2_nonfriendly_blocked_kernel_type = sventt::RecursiveNTT<
    modulus_nonfriendly_type, UINT64_C(2048),
    sventt::BlockedGenericAVX2Layer<
        avx2_modmul_nonfriendly_type, UINT64_C(2048),
        avx2_nonfriendly_column_kernel_type, UINT64_C(8), UINT64_C(2),
        UINT64_C(16),
        sventt::TransposeAVX2InRegister<UINT64_C(8), UINT64_C(16)>, 1, true>,
    avx2_nonfriendly_row_kernel_type, false>;

TEST(Fusion, AVX2FriendlyGeneric) {
  check_kernel<avx2_friendly_generic_kernel_type>();
}

TEST(Fusion, AVX2FriendlyBlocked) {
  check_kernel<avx2_friendly_blocked_kernel_type>();
}

TEST(Fusion, AVX2NonfriendlyBlocked) {
  check_kernel<avx2_nonfriendly_blocked_kernel_type>();
}

#endif

} // namespace

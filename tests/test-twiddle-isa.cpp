// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2025 Yukimasa Sugizaki

#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include <sventt/sventt.hpp>

#include "ntt-reference.hpp"

namespace {

using modulus_type =
    sventt::Modulus<UINT64_C(0x3a00'0000'0000'0001), UINT64_C(3)>;
constexpr std::uint64_t N{modulus_type::get_modulus()};

template <class kernel_type> void verify_kernel(const char *const name) {
  using ntt_type = sventt::NTT<kernel_type>;
  constexpr std::uint64_t m{kernel_type::get_m()};

  std::vector<std::uint64_t> src(m), dst(m), reference(m);
  for (std::uint64_t i{}; i < m; ++i) {
    src[i] = (i * UINT64_C(0x9e37'79b9'7f4a'7c15) + 12345) % N;
  }

  const NTTReference ntt_ref{m, N, modulus_type::get_generator()};
  ntt_ref.compute_forward(reference.data(), src.data());

  const ntt_type ntt{true, true, false};
  ntt.compute_forward(dst.data(), src.data());
  for (std::uint64_t i{}; i < m; ++i) {
    ASSERT_EQ(dst[i] % N, reference[i]) << name << " forward index " << i;
  }

  ntt_ref.compute_inverse(reference.data(), src.data());
  ntt.compute_inverse(dst.data(), src.data());
  for (std::uint64_t i{}; i < m; ++i) {
    ASSERT_EQ(dst[i] % N, reference[i]) << name << " inverse index " << i;
  }
}

#if defined(__ARM_NEON)
using asimd_padic_type = sventt::PAdic64ASIMD<modulus_type>;
using asimd_fixed_type = sventt::FixedPoint64ASIMD<modulus_type>;
using asimd_interleave_type = sventt::PAdicInterleave64ASIMD<modulus_type>;

template <class modmul_type, std::uint64_t M>
using InnerColumn128ASIMD = sventt::IterativeNTT<
    modulus_type, UINT64_C(128),
    sventt::RadixEightASIMDLayer<modmul_type, UINT64_C(128), UINT64_C(128)>,
    sventt::RadixFourASIMDLayer<modmul_type, UINT64_C(128), UINT64_C(16)>,
    sventt::RadixFourASIMDLayer<modmul_type, UINT64_C(128), UINT64_C(4), M>>;

template <class modmul_type>
using Row64ASIMD = sventt::IterativeNTT<
    modulus_type, UINT64_C(64),
    sventt::RadixEightASIMDLayer<modmul_type, UINT64_C(64), UINT64_C(64)>,
    sventt::RadixEightASIMDLayer<modmul_type, UINT64_C(64), UINT64_C(8)>>;

template <class modmul_type, sventt::TwiddleTableMode mode>
using ASIMDGenericKernel = sventt::RecursiveNTT<
    modulus_type, UINT64_C(1) << 13,
    sventt::GenericASIMDLayer<
        modmul_type, UINT64_C(1) << 13,
        InnerColumn128ASIMD<modmul_type, UINT64_C(1) << 13>, 8, 2,
        sventt::TransposeParallelASIMDInRegister<8, 64>, false, 1, false, mode>,
    Row64ASIMD<modmul_type>, true>;

template <class modmul_type, sventt::TwiddleTableMode mode>
using ASIMDBlockedKernel = sventt::RecursiveNTT<
    modulus_type, UINT64_C(1) << 13,
    sventt::BlockedGenericASIMDLayer<
        modmul_type, UINT64_C(1) << 13,
        InnerColumn128ASIMD<modmul_type, UINT64_C(1) << 13>, 8, 2, 64,
        sventt::TransposeASIMDInRegister<8, 64>, 1, false, mode>,
    Row64ASIMD<modmul_type>, true>;

template <class modmul_type, sventt::TwiddleTableMode mode>
using ASIMDOuterInverseKernel =
    sventt::RecursiveNTT<modulus_type, UINT64_C(1) << 13,
                         sventt::GenericASIMDLayer<
                             modmul_type, UINT64_C(1) << 13,
                             InnerColumn128ASIMD<modmul_type, UINT64_C(1)>, 8,
                             2, sventt::TransposeParallelASIMDInRegister<8, 64>,
                             false, UINT64_C(1) << 13, false, mode>,
                         Row64ASIMD<modmul_type>, false>;

template <class modmul_type>
using ASIMDRadixKernel = sventt::IterativeNTT<
    modulus_type, UINT64_C(2048),
    sventt::RadixTwoASIMDLayer<modmul_type, UINT64_C(2048), UINT64_C(2048),
                               UINT64_C(1), true, false>,
    sventt::RadixEightASIMDLayer<modmul_type, UINT64_C(2048), UINT64_C(1024),
                                 UINT64_C(1), true, false>,
    sventt::RadixEightASIMDLayer<modmul_type, UINT64_C(2048), UINT64_C(128),
                                 UINT64_C(1), true, false>,
    sventt::RadixFourASIMDLayer<modmul_type, UINT64_C(2048), UINT64_C(16),
                                UINT64_C(1), true, false>,
    sventt::RadixFourASIMDLayer<modmul_type, UINT64_C(2048), UINT64_C(4),
                                UINT64_C(2048), true, false>>;

template <class modmul_type>
using ASIMDRadixEightLastKernel = sventt::IterativeNTT<
    modulus_type, UINT64_C(4096),
    sventt::RadixTwoASIMDLayer<modmul_type, UINT64_C(4096), UINT64_C(4096),
                               UINT64_C(1), true, false>,
    sventt::RadixFourASIMDLayer<modmul_type, UINT64_C(4096), UINT64_C(2048),
                                UINT64_C(1), true, false>,
    sventt::RadixEightASIMDLayer<modmul_type, UINT64_C(4096), UINT64_C(512),
                                 UINT64_C(1), true, false>,
    sventt::RadixEightASIMDLayer<modmul_type, UINT64_C(4096), UINT64_C(64),
                                 UINT64_C(1), true, false>,
    sventt::RadixEightASIMDLayer<modmul_type, UINT64_C(4096), UINT64_C(8),
                                 UINT64_C(4096), true, false>>;
#endif

#if defined(__ARM_FEATURE_SVE) && __ARM_FEATURE_SVE_BITS != 0
using sve_padic_type = sventt::PAdic64SVE<modulus_type>;
using sve_fixed_type = sventt::FixedPoint64SVE<modulus_type>;

template <class modmul_type, std::uint64_t M>
using InnerColumn128SVE = sventt::IterativeNTT<
    modulus_type, UINT64_C(128),
    sventt::RadixEightSVELayer<modmul_type, UINT64_C(128), UINT64_C(128)>,
    sventt::RadixFourSVELayer<modmul_type, UINT64_C(128), UINT64_C(16)>,
    sventt::RadixFourSVELayer<modmul_type, UINT64_C(128), UINT64_C(4), M>>;

template <class modmul_type>
using Row64SVE = sventt::IterativeNTT<
    modulus_type, UINT64_C(64),
    sventt::RadixEightSVELayer<modmul_type, UINT64_C(64), UINT64_C(64)>,
    sventt::RadixEightSVELayer<modmul_type, UINT64_C(64), UINT64_C(8)>>;

template <class modmul_type, sventt::TwiddleTableMode mode>
using SVEGenericKernel = sventt::RecursiveNTT<
    modulus_type, UINT64_C(1) << 13,
    sventt::GenericSVELayer<modmul_type, UINT64_C(1) << 13,
                            InnerColumn128SVE<modmul_type, UINT64_C(1) << 13>,
                            8, 2, sventt::TransposeParallelSVEInRegister<8, 64>,
                            false, 1, false, mode>,
    Row64SVE<modmul_type>, true>;

template <class modmul_type, sventt::TwiddleTableMode mode>
using SVEOuterInverseKernel = sventt::RecursiveNTT<
    modulus_type, UINT64_C(1) << 13,
    sventt::GenericSVELayer<modmul_type, UINT64_C(1) << 13,
                            InnerColumn128SVE<modmul_type, UINT64_C(1)>, 8, 2,
                            sventt::TransposeParallelSVEInRegister<8, 64>,
                            false, UINT64_C(1) << 13, false, mode>,
    Row64SVE<modmul_type>, false>;

template <class modmul_type, sventt::TwiddleTableMode mode>
using SVEBlockedKernel = sventt::RecursiveNTT<
    modulus_type, UINT64_C(1) << 13,
    sventt::BlockedGenericSVELayer<
        modmul_type, UINT64_C(1) << 13,
        InnerColumn128SVE<modmul_type, UINT64_C(1) << 13>, 8, 2, 64,
        sventt::TransposeSVEInRegister<8, 64>, 1, false, mode>,
    Row64SVE<modmul_type>, true>;

template <class modmul_type>
using SVERadixKernel = sventt::IterativeNTT<
    modulus_type, UINT64_C(2048),
    sventt::RadixTwoSVELayer<modmul_type, UINT64_C(2048), UINT64_C(2048),
                             UINT64_C(1), true, false>,
    sventt::RadixEightSVELayer<modmul_type, UINT64_C(2048), UINT64_C(1024),
                               UINT64_C(1), true, false>,
    sventt::RadixEightSVELayer<modmul_type, UINT64_C(2048), UINT64_C(128),
                               UINT64_C(1), true, false>,
    sventt::RadixFourSVELayer<modmul_type, UINT64_C(2048), UINT64_C(16),
                              UINT64_C(1), true, false>,
    sventt::RadixFourSVELayer<modmul_type, UINT64_C(2048), UINT64_C(4),
                              UINT64_C(2048), true, false>>;

template <class modmul_type>
using SVERadixEightLastKernel = sventt::IterativeNTT<
    modulus_type, UINT64_C(4096),
    sventt::RadixTwoSVELayer<modmul_type, UINT64_C(4096), UINT64_C(4096),
                             UINT64_C(1), true, false>,
    sventt::RadixFourSVELayer<modmul_type, UINT64_C(4096), UINT64_C(2048),
                              UINT64_C(1), true, false>,
    sventt::RadixEightSVELayer<modmul_type, UINT64_C(4096), UINT64_C(512),
                               UINT64_C(1), true, false>,
    sventt::RadixEightSVELayer<modmul_type, UINT64_C(4096), UINT64_C(64),
                               UINT64_C(1), true, false>,
    sventt::RadixEightSVELayer<modmul_type, UINT64_C(4096), UINT64_C(8),
                               UINT64_C(4096), true, false>>;

template <class modmul_type> void verify_reconstruct_sve() {
  constexpr std::uint64_t cntd{sventt::cntd};
  const svbool_t ptrue{svptrue_b8()};
  std::vector<std::uint64_t> values(cntd);

  for (std::uint64_t b :
       {UINT64_C(0), UINT64_C(1), UINT64_C(2), UINT64_C(3), N - 2, N - 1}) {
    const std::uint64_t b_rep{modmul_type::to_montgomery(b)};
    for (std::uint64_t i{}; i < cntd; ++i) {
      values[i] = b_rep;
    }
    const svuint64_t vb{svld1(ptrue, values.data())};
    const svuint64_t vbp{modmul_type::precompute(vb)};
    const svuint64_t recovered{modmul_type::reconstruct(vbp)};
    std::vector<std::uint64_t> out(cntd);
    svst1(ptrue, out.data(), recovered);
    for (std::uint64_t i{}; i < cntd; ++i) {
      EXPECT_EQ(out[i], b_rep);
    }
    EXPECT_EQ(modmul_type::reconstruct(modmul_type::precompute(b_rep)), b_rep);
  }
}

TEST(SVEReconstruct, PAdic64) { verify_reconstruct_sve<sve_padic_type>(); }
TEST(SVEReconstruct, FixedPoint64) { verify_reconstruct_sve<sve_fixed_type>(); }
#endif

#if defined(__AVX512F__)
using avx512_padic_type = sventt::PAdic64AVX512<modulus_type>;
using avx512_fixed_type = sventt::FixedPoint64AVX512<modulus_type>;
using avx512_interleave_type = sventt::PAdicInterleave64AVX512<modulus_type>;

template <class modmul_type, std::uint64_t M>
using InnerColumn128AVX512 = sventt::IterativeNTT<
    modulus_type, UINT64_C(128),
    sventt::RadixEightAVX512Layer<modmul_type, UINT64_C(128), UINT64_C(128)>,
    sventt::RadixFourAVX512Layer<modmul_type, UINT64_C(128), UINT64_C(16)>,
    sventt::RadixFourAVX512Layer<modmul_type, UINT64_C(128), UINT64_C(4), M>>;

template <class modmul_type>
using Row64AVX512 = sventt::IterativeNTT<
    modulus_type, UINT64_C(64),
    sventt::RadixEightAVX512Layer<modmul_type, UINT64_C(64), UINT64_C(64)>,
    sventt::RadixEightAVX512Layer<modmul_type, UINT64_C(64), UINT64_C(8)>>;

template <class modmul_type, sventt::TwiddleTableMode mode>
using AVX512GenericKernel = sventt::RecursiveNTT<
    modulus_type, UINT64_C(1) << 13,
    sventt::GenericAVX512Layer<
        modmul_type, UINT64_C(1) << 13,
        InnerColumn128AVX512<modmul_type, UINT64_C(1) << 13>, 8, 2,
        sventt::TransposeParallelAVX512InRegister<8, 64>, false, 1, false,
        mode>,
    Row64AVX512<modmul_type>, true>;

template <class modmul_type, sventt::TwiddleTableMode mode>
using AVX512BlockedKernel = sventt::RecursiveNTT<
    modulus_type, UINT64_C(1) << 13,
    sventt::BlockedGenericAVX512Layer<
        modmul_type, UINT64_C(1) << 13,
        InnerColumn128AVX512<modmul_type, UINT64_C(1) << 13>, 8, 2, 64,
        sventt::TransposeAVX512InRegister<8, 64>, 1, false, mode>,
    Row64AVX512<modmul_type>, true>;

template <class modmul_type, sventt::TwiddleTableMode mode>
using AVX512OuterInverseKernel = sventt::RecursiveNTT<
    modulus_type, UINT64_C(1) << 13,
    sventt::GenericAVX512Layer<modmul_type, UINT64_C(1) << 13,
                               InnerColumn128AVX512<modmul_type, UINT64_C(1)>,
                               8, 2,
                               sventt::TransposeParallelAVX512InRegister<8, 64>,
                               false, UINT64_C(1) << 13, false, mode>,
    Row64AVX512<modmul_type>, false>;

template <class modmul_type>
using AVX512RadixKernel = sventt::IterativeNTT<
    modulus_type, UINT64_C(2048),
    sventt::RadixTwoAVX512Layer<modmul_type, UINT64_C(2048), UINT64_C(2048),
                                UINT64_C(1), true, false>,
    sventt::RadixEightAVX512Layer<modmul_type, UINT64_C(2048), UINT64_C(1024),
                                  UINT64_C(1), true, false>,
    sventt::RadixEightAVX512Layer<modmul_type, UINT64_C(2048), UINT64_C(128),
                                  UINT64_C(1), true, false>,
    sventt::RadixFourAVX512Layer<modmul_type, UINT64_C(2048), UINT64_C(16),
                                 UINT64_C(1), true, false>,
    sventt::RadixFourAVX512Layer<modmul_type, UINT64_C(2048), UINT64_C(4),
                                 UINT64_C(2048), true, false>>;

template <class modmul_type>
using AVX512RadixEightLastKernel = sventt::IterativeNTT<
    modulus_type, UINT64_C(4096),
    sventt::RadixTwoAVX512Layer<modmul_type, UINT64_C(4096), UINT64_C(4096),
                                UINT64_C(1), true, false>,
    sventt::RadixFourAVX512Layer<modmul_type, UINT64_C(4096), UINT64_C(2048),
                                 UINT64_C(1), true, false>,
    sventt::RadixEightAVX512Layer<modmul_type, UINT64_C(4096), UINT64_C(512),
                                  UINT64_C(1), true, false>,
    sventt::RadixEightAVX512Layer<modmul_type, UINT64_C(4096), UINT64_C(64),
                                  UINT64_C(1), true, false>,
    sventt::RadixEightAVX512Layer<modmul_type, UINT64_C(4096), UINT64_C(8),
                                  UINT64_C(4096), true, false>>;
#endif

} // namespace

#ifdef __ARM_NEON
TEST(TwiddleCompressionISA, ASIMDFull) {
  verify_kernel<
      ASIMDGenericKernel<asimd_padic_type, sventt::TwiddleTableMode::full>>(
      "asimd full");
}
TEST(TwiddleCompressionISA, ASIMDMultiplierOnly) {
  verify_kernel<ASIMDGenericKernel<asimd_padic_type,
                                   sventt::TwiddleTableMode::multiplier_only>>(
      "asimd multiplier_only");
}
TEST(TwiddleCompressionISA, ASIMDPrecomputedOnly) {
  verify_kernel<ASIMDGenericKernel<asimd_padic_type,
                                   sventt::TwiddleTableMode::precomputed_only>>(
      "asimd precomputed_only");
}
TEST(TwiddleCompressionISA, ASIMDRowFactor) {
  verify_kernel<ASIMDGenericKernel<asimd_padic_type,
                                   sventt::TwiddleTableMode::row_factor>>(
      "asimd row_factor");
}
TEST(TwiddleCompressionISA, ASIMDFixedPrecomputedOnly) {
  verify_kernel<ASIMDGenericKernel<asimd_fixed_type,
                                   sventt::TwiddleTableMode::precomputed_only>>(
      "asimd fixed precomputed_only");
}
TEST(TwiddleCompressionISA, ASIMDInterleaveMultiplierOnly) {
  verify_kernel<ASIMDGenericKernel<asimd_interleave_type,
                                   sventt::TwiddleTableMode::multiplier_only>>(
      "asimd interleave multiplier_only");
}
TEST(TwiddleCompressionISA, ASIMDBlockedPrecomputedOnly) {
  verify_kernel<ASIMDBlockedKernel<asimd_padic_type,
                                   sventt::TwiddleTableMode::precomputed_only>>(
      "asimd blocked precomputed_only");
}
TEST(TwiddleCompressionISA, ASIMDOuterInversePrecomputedOnly) {
  verify_kernel<ASIMDOuterInverseKernel<
      asimd_padic_type, sventt::TwiddleTableMode::precomputed_only>>(
      "asimd outer inverse precomputed_only");
}
TEST(TwiddleCompressionISA, ASIMDRadixCompressed) {
  verify_kernel<ASIMDRadixKernel<asimd_padic_type>>("asimd radix compressed");
}
TEST(TwiddleCompressionISA, ASIMDRadixEightLastCompressed) {
  verify_kernel<ASIMDRadixEightLastKernel<asimd_padic_type>>(
      "asimd radix-eight-last compressed");
}
#endif

#ifdef __ARM_FEATURE_SVE
#if __ARM_FEATURE_SVE_BITS != 0
TEST(TwiddleCompressionISA, SVEFull) {
  verify_kernel<
      SVEGenericKernel<sve_padic_type, sventt::TwiddleTableMode::full>>(
      "sve full");
}
TEST(TwiddleCompressionISA, SVEMultiplierOnly) {
  verify_kernel<SVEGenericKernel<sve_padic_type,
                                 sventt::TwiddleTableMode::multiplier_only>>(
      "sve multiplier_only");
}
TEST(TwiddleCompressionISA, SVEPrecomputedOnly) {
  verify_kernel<SVEGenericKernel<sve_padic_type,
                                 sventt::TwiddleTableMode::precomputed_only>>(
      "sve precomputed_only");
}
TEST(TwiddleCompressionISA, SVERowFactor) {
  verify_kernel<
      SVEGenericKernel<sve_padic_type, sventt::TwiddleTableMode::row_factor>>(
      "sve row_factor");
}
TEST(TwiddleCompressionISA, SVEBlockedPrecomputedOnly) {
  verify_kernel<SVEBlockedKernel<sve_padic_type,
                                 sventt::TwiddleTableMode::precomputed_only>>(
      "sve blocked precomputed_only");
}
TEST(TwiddleCompressionISA, SVEOuterInversePrecomputedOnly) {
  verify_kernel<SVEOuterInverseKernel<
      sve_padic_type, sventt::TwiddleTableMode::precomputed_only>>(
      "sve outer inverse precomputed_only");
}
TEST(TwiddleCompressionISA, SVERadixCompressed) {
  verify_kernel<SVERadixKernel<sve_padic_type>>("sve radix compressed");
}
TEST(TwiddleCompressionISA, SVERadixEightLastCompressed) {
  verify_kernel<SVERadixEightLastKernel<sve_padic_type>>(
      "sve radix-eight-last compressed");
}
#endif
#endif

#ifdef __AVX512F__
TEST(TwiddleCompressionISA, AVX512Full) {
  verify_kernel<
      AVX512GenericKernel<avx512_padic_type, sventt::TwiddleTableMode::full>>(
      "avx512 full");
}
TEST(TwiddleCompressionISA, AVX512MultiplierOnly) {
  verify_kernel<AVX512GenericKernel<avx512_padic_type,
                                    sventt::TwiddleTableMode::multiplier_only>>(
      "avx512 multiplier_only");
}
TEST(TwiddleCompressionISA, AVX512PrecomputedOnly) {
  verify_kernel<AVX512GenericKernel<
      avx512_padic_type, sventt::TwiddleTableMode::precomputed_only>>(
      "avx512 precomputed_only");
}
TEST(TwiddleCompressionISA, AVX512RowFactor) {
  verify_kernel<AVX512GenericKernel<avx512_padic_type,
                                    sventt::TwiddleTableMode::row_factor>>(
      "avx512 row_factor");
}
TEST(TwiddleCompressionISA, AVX512FixedPrecomputedOnly) {
  verify_kernel<AVX512GenericKernel<
      avx512_fixed_type, sventt::TwiddleTableMode::precomputed_only>>(
      "avx512 fixed precomputed_only");
}
TEST(TwiddleCompressionISA, AVX512InterleaveMultiplierOnly) {
  verify_kernel<AVX512GenericKernel<avx512_interleave_type,
                                    sventt::TwiddleTableMode::multiplier_only>>(
      "avx512 interleave multiplier_only");
}
TEST(TwiddleCompressionISA, AVX512BlockedPrecomputedOnly) {
  verify_kernel<AVX512BlockedKernel<
      avx512_padic_type, sventt::TwiddleTableMode::precomputed_only>>(
      "avx512 blocked precomputed_only");
}
TEST(TwiddleCompressionISA, AVX512OuterInversePrecomputedOnly) {
  verify_kernel<AVX512OuterInverseKernel<
      avx512_padic_type, sventt::TwiddleTableMode::precomputed_only>>(
      "avx512 outer inverse precomputed_only");
}
TEST(TwiddleCompressionISA, AVX512RadixCompressed) {
  verify_kernel<AVX512RadixKernel<avx512_padic_type>>(
      "avx512 radix compressed");
}
TEST(TwiddleCompressionISA, AVX512RadixEightLastCompressed) {
  verify_kernel<AVX512RadixEightLastKernel<avx512_padic_type>>(
      "avx512 radix-eight-last compressed");
}
#endif

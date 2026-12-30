// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2026 Yukimasa Sugizaki

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include <sventt/sventt.hpp>

namespace {

using modulus_62_type =
    sventt::Modulus<UINT64_C(0x3a00'0000'0000'0001), UINT64_C(3)>;
using modulus_62_non_friendly_type =
    sventt::Modulus<UINT64_C(0x3a00'0000'0004'8001), UINT64_C(3)>;
using modulus_63_type =
    sventt::Modulus<UINT64_C(0x7fff'fff9'0000'0001), UINT64_C(3)>;

using fixed_scalar_62 = sventt::FixedPoint64Scalar<modulus_62_type>;
using padic_scalar_62 = sventt::PAdic64Scalar<modulus_62_type>;
using lazy_fixed_scalar_62 = sventt::LazyFixedPoint64Scalar<modulus_62_type>;
using lazy_padic_scalar_62 = sventt::LazyPAdic64Scalar<modulus_62_type>;

template <std::uint64_t m, std::uint64_t n, std::uint64_t factor = 1>
using baseline_scalar_r2 =
    sventt::RadixTwoScalarLayer<fixed_scalar_62, m, n, factor>;
template <std::uint64_t m, std::uint64_t n, std::uint64_t factor = 1>
using baseline_scalar_r2p =
    sventt::RadixTwoScalarLayer<padic_scalar_62, m, n, factor>;
template <std::uint64_t m, std::uint64_t n, std::uint64_t factor = 1>
using lazy_scalar_r2 =
    sventt::LazyRadixTwoScalarLayer<lazy_fixed_scalar_62, m, n, factor>;
template <std::uint64_t m, std::uint64_t n, std::uint64_t factor = 1>
using lazy_scalar_r2p =
    sventt::LazyRadixTwoScalarLayer<lazy_padic_scalar_62, m, n, factor>;

template <std::uint64_t m, std::uint64_t n, std::uint64_t factor = 1>
using baseline_scalar_r4 =
    sventt::RadixFourScalarLayer<fixed_scalar_62, m, n, factor>;
template <std::uint64_t m, std::uint64_t n, std::uint64_t factor = 1>
using baseline_scalar_r4p =
    sventt::RadixFourScalarLayer<padic_scalar_62, m, n, factor>;
template <std::uint64_t m, std::uint64_t n, std::uint64_t factor = 1>
using lazy_scalar_r4 =
    sventt::LazyRadixFourScalarLayer<lazy_fixed_scalar_62, m, n, factor>;
template <std::uint64_t m, std::uint64_t n, std::uint64_t factor = 1>
using lazy_scalar_r4p =
    sventt::LazyRadixFourScalarLayer<lazy_padic_scalar_62, m, n, factor>;

template <std::uint64_t m, std::uint64_t n, std::uint64_t factor = 1>
using baseline_scalar_r8 =
    sventt::RadixEightScalarLayer<fixed_scalar_62, m, n, factor>;
template <std::uint64_t m, std::uint64_t n, std::uint64_t factor = 1>
using baseline_scalar_r8p =
    sventt::RadixEightScalarLayer<padic_scalar_62, m, n, factor>;
template <std::uint64_t m, std::uint64_t n, std::uint64_t factor = 1>
using lazy_scalar_r8 =
    sventt::LazyRadixEightScalarLayer<lazy_fixed_scalar_62, m, n, factor>;
template <std::uint64_t m, std::uint64_t n, std::uint64_t factor = 1>
using lazy_scalar_r8p =
    sventt::LazyRadixEightScalarLayer<lazy_padic_scalar_62, m, n, factor>;

constexpr std::uint64_t scalar_m{std::uint64_t{1} << 12};

using scalar_baseline_r2 = sventt::IterativeNTT<
    modulus_62_type, scalar_m,
    baseline_scalar_r2<scalar_m, std::uint64_t{1} << 12>,
    baseline_scalar_r2p<scalar_m, std::uint64_t{1} << 11>,
    baseline_scalar_r2<scalar_m, std::uint64_t{1} << 10>,
    baseline_scalar_r2p<scalar_m, std::uint64_t{1} << 9>,
    baseline_scalar_r2<scalar_m, std::uint64_t{1} << 8>,
    baseline_scalar_r2p<scalar_m, std::uint64_t{1} << 7>,
    baseline_scalar_r2<scalar_m, std::uint64_t{1} << 6>,
    baseline_scalar_r2p<scalar_m, std::uint64_t{1} << 5>,
    baseline_scalar_r2<scalar_m, std::uint64_t{1} << 4>,
    baseline_scalar_r2p<scalar_m, std::uint64_t{1} << 3>,
    baseline_scalar_r2<scalar_m, std::uint64_t{1} << 2>,
    baseline_scalar_r2p<scalar_m, std::uint64_t{1} << 1, scalar_m>>;

using scalar_lazy_r2 = sventt::IterativeNTT<
    modulus_62_type, scalar_m, lazy_scalar_r2<scalar_m, std::uint64_t{1} << 12>,
    lazy_scalar_r2p<scalar_m, std::uint64_t{1} << 11>,
    lazy_scalar_r2<scalar_m, std::uint64_t{1} << 10>,
    lazy_scalar_r2p<scalar_m, std::uint64_t{1} << 9>,
    lazy_scalar_r2<scalar_m, std::uint64_t{1} << 8>,
    lazy_scalar_r2p<scalar_m, std::uint64_t{1} << 7>,
    lazy_scalar_r2<scalar_m, std::uint64_t{1} << 6>,
    lazy_scalar_r2p<scalar_m, std::uint64_t{1} << 5>,
    lazy_scalar_r2<scalar_m, std::uint64_t{1} << 4>,
    lazy_scalar_r2p<scalar_m, std::uint64_t{1} << 3>,
    lazy_scalar_r2<scalar_m, std::uint64_t{1} << 2>,
    lazy_scalar_r2p<scalar_m, std::uint64_t{1} << 1, scalar_m>>;

using scalar_baseline_r4 = sventt::IterativeNTT<
    modulus_62_type, scalar_m,
    baseline_scalar_r4<scalar_m, std::uint64_t{1} << 12>,
    baseline_scalar_r4p<scalar_m, std::uint64_t{1} << 10>,
    baseline_scalar_r4<scalar_m, std::uint64_t{1} << 8>,
    baseline_scalar_r4p<scalar_m, std::uint64_t{1} << 6>,
    baseline_scalar_r4<scalar_m, std::uint64_t{1} << 4>,
    baseline_scalar_r4p<scalar_m, std::uint64_t{1} << 2, scalar_m>>;

using scalar_lazy_r4 = sventt::IterativeNTT<
    modulus_62_type, scalar_m, lazy_scalar_r4<scalar_m, std::uint64_t{1} << 12>,
    lazy_scalar_r4p<scalar_m, std::uint64_t{1} << 10>,
    lazy_scalar_r4<scalar_m, std::uint64_t{1} << 8>,
    lazy_scalar_r4p<scalar_m, std::uint64_t{1} << 6>,
    lazy_scalar_r4<scalar_m, std::uint64_t{1} << 4>,
    lazy_scalar_r4p<scalar_m, std::uint64_t{1} << 2, scalar_m>>;

using scalar_baseline_r8 = sventt::IterativeNTT<
    modulus_62_type, scalar_m,
    baseline_scalar_r8<scalar_m, std::uint64_t{1} << 12>,
    baseline_scalar_r8p<scalar_m, std::uint64_t{1} << 9>,
    baseline_scalar_r8<scalar_m, std::uint64_t{1} << 6>,
    baseline_scalar_r8p<scalar_m, std::uint64_t{1} << 3, scalar_m>>;

using scalar_lazy_r8 = sventt::IterativeNTT<
    modulus_62_type, scalar_m, lazy_scalar_r8<scalar_m, std::uint64_t{1} << 12>,
    lazy_scalar_r8p<scalar_m, std::uint64_t{1} << 9>,
    lazy_scalar_r8<scalar_m, std::uint64_t{1} << 6>,
    lazy_scalar_r8p<scalar_m, std::uint64_t{1} << 3, scalar_m>>;

#ifdef __AVX2__

using base_friendly_62 = sventt::MontgomeryFriendlyPAdic64AVX2<modulus_62_type>;
using lazy_friendly_62 =
    sventt::LazyMontgomeryFriendlyPAdic64AVX2<modulus_62_type>;
using base_friendly_63 = sventt::MontgomeryFriendlyPAdic64AVX2<modulus_63_type>;
using lazy_friendly_63 =
    sventt::LazyMontgomeryFriendlyPAdic64AVX2<modulus_63_type>;

template <class modmul_type, std::uint64_t m, std::uint64_t n,
          std::uint64_t factor = 1>
using avx2_r2 = sventt::RadixTwoAVX2Layer<modmul_type, m, n, factor, true>;
template <class modmul_type, std::uint64_t m, std::uint64_t n,
          std::uint64_t factor = 1>
using avx2_r4 = sventt::RadixFourAVX2Layer<modmul_type, m, n, factor, true>;
template <class modmul_type, std::uint64_t m, std::uint64_t n,
          std::uint64_t factor = 1>
using avx2_r8 = sventt::RadixEightAVX2Layer<modmul_type, m, n, factor, true>;

template <class modmul_type>
using avx2_r2_m14 = sventt::IterativeNTT<
    modulus_62_type, std::uint64_t{1} << 14,
    avx2_r2<modmul_type, std::uint64_t{1} << 14, std::uint64_t{1} << 14>,
    avx2_r2<modmul_type, std::uint64_t{1} << 14, std::uint64_t{1} << 13>,
    avx2_r2<modmul_type, std::uint64_t{1} << 14, std::uint64_t{1} << 12>,
    avx2_r2<modmul_type, std::uint64_t{1} << 14, std::uint64_t{1} << 11>,
    avx2_r2<modmul_type, std::uint64_t{1} << 14, std::uint64_t{1} << 10>,
    avx2_r2<modmul_type, std::uint64_t{1} << 14, std::uint64_t{1} << 9>,
    avx2_r2<modmul_type, std::uint64_t{1} << 14, std::uint64_t{1} << 8>,
    avx2_r2<modmul_type, std::uint64_t{1} << 14, std::uint64_t{1} << 7>,
    avx2_r2<modmul_type, std::uint64_t{1} << 14, std::uint64_t{1} << 6>,
    avx2_r2<modmul_type, std::uint64_t{1} << 14, std::uint64_t{1} << 5>,
    avx2_r2<modmul_type, std::uint64_t{1} << 14, std::uint64_t{1} << 4>,
    avx2_r2<modmul_type, std::uint64_t{1} << 14, std::uint64_t{1} << 3>,
    avx2_r2<modmul_type, std::uint64_t{1} << 14, std::uint64_t{1} << 2>,
    avx2_r2<modmul_type, std::uint64_t{1} << 14, std::uint64_t{1} << 1,
            std::uint64_t{1} << 14>>;

template <class modmul_type>
using avx2_r4_m12 = sventt::IterativeNTT<
    modulus_62_type, std::uint64_t{1} << 12,
    avx2_r4<modmul_type, std::uint64_t{1} << 12, std::uint64_t{1} << 12>,
    avx2_r4<modmul_type, std::uint64_t{1} << 12, std::uint64_t{1} << 10>,
    avx2_r4<modmul_type, std::uint64_t{1} << 12, std::uint64_t{1} << 8>,
    avx2_r4<modmul_type, std::uint64_t{1} << 12, std::uint64_t{1} << 6>,
    avx2_r4<modmul_type, std::uint64_t{1} << 12, std::uint64_t{1} << 4>,
    avx2_r4<modmul_type, std::uint64_t{1} << 12, std::uint64_t{1} << 2,
            std::uint64_t{1} << 12>>;

template <class modmul_type>
using avx2_r8_m12 = sventt::IterativeNTT<
    modulus_62_type, std::uint64_t{1} << 12,
    avx2_r8<modmul_type, std::uint64_t{1} << 12, std::uint64_t{1} << 12>,
    avx2_r8<modmul_type, std::uint64_t{1} << 12, std::uint64_t{1} << 9>,
    avx2_r8<modmul_type, std::uint64_t{1} << 12, std::uint64_t{1} << 6>,
    avx2_r8<modmul_type, std::uint64_t{1} << 12, std::uint64_t{1} << 3,
            std::uint64_t{1} << 12>>;

using avx2_baseline_r2_m14 = avx2_r2_m14<base_friendly_62>;
using avx2_lazy_r2_m14 = avx2_r2_m14<lazy_friendly_62>;
using avx2_baseline_r4_m12 = avx2_r4_m12<base_friendly_62>;
using avx2_lazy_r4_m12 = avx2_r4_m12<lazy_friendly_62>;
using avx2_baseline_r8_m12 = avx2_r8_m12<base_friendly_62>;
using avx2_lazy_r8_m12 = avx2_r8_m12<lazy_friendly_62>;

template <class modmul_type>
using avx2_r2_nf_m12 = sventt::IterativeNTT<
    modulus_62_non_friendly_type, std::uint64_t{1} << 12,
    avx2_r2<modmul_type, std::uint64_t{1} << 12, std::uint64_t{1} << 12>,
    avx2_r2<modmul_type, std::uint64_t{1} << 12, std::uint64_t{1} << 11>,
    avx2_r2<modmul_type, std::uint64_t{1} << 12, std::uint64_t{1} << 10>,
    avx2_r2<modmul_type, std::uint64_t{1} << 12, std::uint64_t{1} << 9>,
    avx2_r2<modmul_type, std::uint64_t{1} << 12, std::uint64_t{1} << 8>,
    avx2_r2<modmul_type, std::uint64_t{1} << 12, std::uint64_t{1} << 7>,
    avx2_r2<modmul_type, std::uint64_t{1} << 12, std::uint64_t{1} << 6>,
    avx2_r2<modmul_type, std::uint64_t{1} << 12, std::uint64_t{1} << 5>,
    avx2_r2<modmul_type, std::uint64_t{1} << 12, std::uint64_t{1} << 4>,
    avx2_r2<modmul_type, std::uint64_t{1} << 12, std::uint64_t{1} << 3>,
    avx2_r2<modmul_type, std::uint64_t{1} << 12, std::uint64_t{1} << 2>,
    avx2_r2<modmul_type, std::uint64_t{1} << 12, std::uint64_t{1} << 1,
            std::uint64_t{1} << 12>>;

using avx2_baseline_padic_nf =
    avx2_r2_nf_m12<sventt::PAdic64AVX2<modulus_62_non_friendly_type>>;
using avx2_lazy_padic_nf =
    avx2_r2_nf_m12<sventt::LazyPAdic64AVX2<modulus_62_non_friendly_type>>;

using avx2_baseline_fixed =
    avx2_r2_nf_m12<sventt::FixedPoint64AVX2<modulus_62_non_friendly_type>>;
using avx2_lazy_fixed =
    avx2_r2_nf_m12<sventt::LazyFixedPoint64AVX2<modulus_62_non_friendly_type>>;

using avx2_63_baseline_r2 = sventt::IterativeNTT<
    modulus_63_type, std::uint64_t{1} << 12,
    avx2_r2<base_friendly_63, std::uint64_t{1} << 12, std::uint64_t{1} << 12>,
    avx2_r2<base_friendly_63, std::uint64_t{1} << 12, std::uint64_t{1} << 11>,
    avx2_r2<base_friendly_63, std::uint64_t{1} << 12, std::uint64_t{1} << 10>,
    avx2_r2<base_friendly_63, std::uint64_t{1} << 12, std::uint64_t{1} << 9>,
    avx2_r2<base_friendly_63, std::uint64_t{1} << 12, std::uint64_t{1} << 8>,
    avx2_r2<base_friendly_63, std::uint64_t{1} << 12, std::uint64_t{1} << 7>,
    avx2_r2<base_friendly_63, std::uint64_t{1} << 12, std::uint64_t{1} << 6>,
    avx2_r2<base_friendly_63, std::uint64_t{1} << 12, std::uint64_t{1} << 5>,
    avx2_r2<base_friendly_63, std::uint64_t{1} << 12, std::uint64_t{1} << 4>,
    avx2_r2<base_friendly_63, std::uint64_t{1} << 12, std::uint64_t{1} << 3>,
    avx2_r2<base_friendly_63, std::uint64_t{1} << 12, std::uint64_t{1} << 2>,
    avx2_r2<base_friendly_63, std::uint64_t{1} << 12, std::uint64_t{1} << 1,
            std::uint64_t{1} << 12>>;

using avx2_63_lazy_r2 = sventt::IterativeNTT<
    modulus_63_type, std::uint64_t{1} << 12,
    avx2_r2<lazy_friendly_63, std::uint64_t{1} << 12, std::uint64_t{1} << 12>,
    avx2_r2<lazy_friendly_63, std::uint64_t{1} << 12, std::uint64_t{1} << 11>,
    avx2_r2<lazy_friendly_63, std::uint64_t{1} << 12, std::uint64_t{1} << 10>,
    avx2_r2<lazy_friendly_63, std::uint64_t{1} << 12, std::uint64_t{1} << 9>,
    avx2_r2<lazy_friendly_63, std::uint64_t{1} << 12, std::uint64_t{1} << 8>,
    avx2_r2<lazy_friendly_63, std::uint64_t{1} << 12, std::uint64_t{1} << 7>,
    avx2_r2<lazy_friendly_63, std::uint64_t{1} << 12, std::uint64_t{1} << 6>,
    avx2_r2<lazy_friendly_63, std::uint64_t{1} << 12, std::uint64_t{1} << 5>,
    avx2_r2<lazy_friendly_63, std::uint64_t{1} << 12, std::uint64_t{1} << 4>,
    avx2_r2<lazy_friendly_63, std::uint64_t{1} << 12, std::uint64_t{1} << 3>,
    avx2_r2<lazy_friendly_63, std::uint64_t{1} << 12, std::uint64_t{1} << 2>,
    avx2_r2<lazy_friendly_63, std::uint64_t{1} << 12, std::uint64_t{1} << 1,
            std::uint64_t{1} << 12>>;

#endif

#ifdef __AVX512F__

using base_padic_avx512_62 = sventt::PAdic64AVX512<modulus_62_type>;
using lazy_padic_avx512_62 = sventt::LazyPAdic64AVX512<modulus_62_type>;
using base_padic_avx512_63 = sventt::PAdic64AVX512<modulus_63_type>;
using lazy_padic_avx512_63 = sventt::LazyPAdic64AVX512<modulus_63_type>;
using base_interleave_avx512_62 =
    sventt::PAdicInterleave64AVX512<modulus_62_type>;
using lazy_interleave_avx512_62 =
    sventt::LazyPAdicInterleave64AVX512<modulus_62_type>;
using base_fixed_avx512_nf =
    sventt::FixedPoint64AVX512<modulus_62_non_friendly_type>;
using lazy_fixed_avx512_nf =
    sventt::LazyFixedPoint64AVX512<modulus_62_non_friendly_type>;

template <class modmul_type, std::uint64_t m, std::uint64_t n,
          std::uint64_t factor = 1>
using avx512_r2 = sventt::RadixTwoAVX512Layer<modmul_type, m, n, factor, true>;
template <class modmul_type, std::uint64_t m, std::uint64_t n,
          std::uint64_t factor = 1>
using avx512_r4 = sventt::RadixFourAVX512Layer<modmul_type, m, n, factor, true>;
template <class modmul_type, std::uint64_t m, std::uint64_t n,
          std::uint64_t factor = 1>
using avx512_r8 =
    sventt::RadixEightAVX512Layer<modmul_type, m, n, factor, true>;

template <class modulus_type, class modmul_type>
using avx512_r2_m12 = sventt::IterativeNTT<
    modulus_type, std::uint64_t{1} << 12,
    avx512_r2<modmul_type, std::uint64_t{1} << 12, std::uint64_t{1} << 12>,
    avx512_r2<modmul_type, std::uint64_t{1} << 12, std::uint64_t{1} << 11>,
    avx512_r2<modmul_type, std::uint64_t{1} << 12, std::uint64_t{1} << 10>,
    avx512_r2<modmul_type, std::uint64_t{1} << 12, std::uint64_t{1} << 9>,
    avx512_r2<modmul_type, std::uint64_t{1} << 12, std::uint64_t{1} << 8>,
    avx512_r2<modmul_type, std::uint64_t{1} << 12, std::uint64_t{1} << 7>,
    avx512_r2<modmul_type, std::uint64_t{1} << 12, std::uint64_t{1} << 6>,
    avx512_r2<modmul_type, std::uint64_t{1} << 12, std::uint64_t{1} << 5>,
    avx512_r2<modmul_type, std::uint64_t{1} << 12, std::uint64_t{1} << 4>,
    avx512_r2<modmul_type, std::uint64_t{1} << 12, std::uint64_t{1} << 3>,
    avx512_r2<modmul_type, std::uint64_t{1} << 12, std::uint64_t{1} << 2>,
    avx512_r2<modmul_type, std::uint64_t{1} << 12, std::uint64_t{1} << 1,
              std::uint64_t{1} << 12>>;

template <class modulus_type, class modmul_type>
using avx512_r4_m12 = sventt::IterativeNTT<
    modulus_type, std::uint64_t{1} << 12,
    avx512_r4<modmul_type, std::uint64_t{1} << 12, std::uint64_t{1} << 12>,
    avx512_r4<modmul_type, std::uint64_t{1} << 12, std::uint64_t{1} << 10>,
    avx512_r4<modmul_type, std::uint64_t{1} << 12, std::uint64_t{1} << 8>,
    avx512_r4<modmul_type, std::uint64_t{1} << 12, std::uint64_t{1} << 6>,
    avx512_r4<modmul_type, std::uint64_t{1} << 12, std::uint64_t{1} << 4>,
    avx512_r4<modmul_type, std::uint64_t{1} << 12, std::uint64_t{1} << 2,
              std::uint64_t{1} << 12>>;

template <class modulus_type, class modmul_type>
using avx512_r8_m12 = sventt::IterativeNTT<
    modulus_type, std::uint64_t{1} << 12,
    avx512_r8<modmul_type, std::uint64_t{1} << 12, std::uint64_t{1} << 12>,
    avx512_r8<modmul_type, std::uint64_t{1} << 12, std::uint64_t{1} << 9>,
    avx512_r8<modmul_type, std::uint64_t{1} << 12, std::uint64_t{1} << 6>,
    avx512_r8<modmul_type, std::uint64_t{1} << 12, std::uint64_t{1} << 3,
              std::uint64_t{1} << 12>>;

using avx512_base_r2_62 = avx512_r2_m12<modulus_62_type, base_padic_avx512_62>;
using avx512_lazy_r2_62 = avx512_r2_m12<modulus_62_type, lazy_padic_avx512_62>;
using avx512_base_r4_62 = avx512_r4_m12<modulus_62_type, base_padic_avx512_62>;
using avx512_lazy_r4_62 = avx512_r4_m12<modulus_62_type, lazy_padic_avx512_62>;
using avx512_base_r8_62 = avx512_r8_m12<modulus_62_type, base_padic_avx512_62>;
using avx512_lazy_r8_62 = avx512_r8_m12<modulus_62_type, lazy_padic_avx512_62>;
using avx512_base_r2_63 = avx512_r2_m12<modulus_63_type, base_padic_avx512_63>;
using avx512_lazy_r2_63 = avx512_r2_m12<modulus_63_type, lazy_padic_avx512_63>;
using avx512_base_interleave_62 =
    avx512_r2_m12<modulus_62_type, base_interleave_avx512_62>;
using avx512_lazy_interleave_62 =
    avx512_r2_m12<modulus_62_type, lazy_interleave_avx512_62>;
using avx512_base_fixed_nf =
    avx512_r2_m12<modulus_62_non_friendly_type, base_fixed_avx512_nf>;
using avx512_lazy_fixed_nf =
    avx512_r2_m12<modulus_62_non_friendly_type, lazy_fixed_avx512_nf>;

#endif

#ifdef __ARM_FEATURE_SVE

using base_padic_sve_62 = sventt::PAdic64SVE<modulus_62_type>;
using lazy_padic_sve_62 = sventt::LazyPAdic64SVE<modulus_62_type>;
using base_padic_sve_63 = sventt::PAdic64SVE<modulus_63_type>;
using lazy_padic_sve_63 = sventt::LazyPAdic64SVE<modulus_63_type>;

template <class modmul_type, std::uint64_t m, std::uint64_t n,
          std::uint64_t factor = 1>
using sve_r2 = sventt::RadixTwoSVELayer<modmul_type, m, n, factor, true>;
template <class modmul_type, std::uint64_t m, std::uint64_t n,
          std::uint64_t factor = 1>
using sve_r4 = sventt::RadixFourSVELayer<modmul_type, m, n, factor, true>;
template <class modmul_type, std::uint64_t m, std::uint64_t n,
          std::uint64_t factor = 1>
using sve_r8 = sventt::RadixEightSVELayer<modmul_type, m, n, factor, true>;

template <class modulus_type, class modmul_type>
using sve_r2_m12 = sventt::IterativeNTT<
    modulus_type, std::uint64_t{1} << 12,
    sve_r2<modmul_type, std::uint64_t{1} << 12, std::uint64_t{1} << 12>,
    sve_r2<modmul_type, std::uint64_t{1} << 12, std::uint64_t{1} << 11>,
    sve_r2<modmul_type, std::uint64_t{1} << 12, std::uint64_t{1} << 10>,
    sve_r2<modmul_type, std::uint64_t{1} << 12, std::uint64_t{1} << 9>,
    sve_r2<modmul_type, std::uint64_t{1} << 12, std::uint64_t{1} << 8>,
    sve_r2<modmul_type, std::uint64_t{1} << 12, std::uint64_t{1} << 7>,
    sve_r2<modmul_type, std::uint64_t{1} << 12, std::uint64_t{1} << 6>,
    sve_r2<modmul_type, std::uint64_t{1} << 12, std::uint64_t{1} << 5>,
    sve_r2<modmul_type, std::uint64_t{1} << 12, std::uint64_t{1} << 4>,
    sve_r2<modmul_type, std::uint64_t{1} << 12, std::uint64_t{1} << 3>,
    sve_r2<modmul_type, std::uint64_t{1} << 12, std::uint64_t{1} << 2>,
    sve_r2<modmul_type, std::uint64_t{1} << 12, std::uint64_t{1} << 1,
           std::uint64_t{1} << 12>>;

template <class modulus_type, class modmul_type>
using sve_r4_m12 = sventt::IterativeNTT<
    modulus_type, std::uint64_t{1} << 12,
    sve_r4<modmul_type, std::uint64_t{1} << 12, std::uint64_t{1} << 12>,
    sve_r4<modmul_type, std::uint64_t{1} << 12, std::uint64_t{1} << 10>,
    sve_r4<modmul_type, std::uint64_t{1} << 12, std::uint64_t{1} << 8>,
    sve_r4<modmul_type, std::uint64_t{1} << 12, std::uint64_t{1} << 6>,
    sve_r4<modmul_type, std::uint64_t{1} << 12, std::uint64_t{1} << 4>,
    sve_r4<modmul_type, std::uint64_t{1} << 12, std::uint64_t{1} << 2,
           std::uint64_t{1} << 12>>;

template <class modulus_type, class modmul_type>
using sve_r8_m12 = sventt::IterativeNTT<
    modulus_type, std::uint64_t{1} << 12,
    sve_r8<modmul_type, std::uint64_t{1} << 12, std::uint64_t{1} << 12>,
    sve_r8<modmul_type, std::uint64_t{1} << 12, std::uint64_t{1} << 9>,
    sve_r8<modmul_type, std::uint64_t{1} << 12, std::uint64_t{1} << 6>,
    sve_r8<modmul_type, std::uint64_t{1} << 12, std::uint64_t{1} << 3,
           std::uint64_t{1} << 12>>;

using sve_base_r2_62 = sve_r2_m12<modulus_62_type, base_padic_sve_62>;
using sve_lazy_r2_62 = sve_r2_m12<modulus_62_type, lazy_padic_sve_62>;
using sve_base_r4_62 = sve_r4_m12<modulus_62_type, base_padic_sve_62>;
using sve_lazy_r4_62 = sve_r4_m12<modulus_62_type, lazy_padic_sve_62>;
using sve_base_r8_62 = sve_r8_m12<modulus_62_type, base_padic_sve_62>;
using sve_lazy_r8_62 = sve_r8_m12<modulus_62_type, lazy_padic_sve_62>;
using sve_base_r2_63 = sve_r2_m12<modulus_63_type, base_padic_sve_63>;
using sve_lazy_r2_63 = sve_r2_m12<modulus_63_type, lazy_padic_sve_63>;

#endif

#ifdef __ARM_NEON

using base_padic_asimd_62 = sventt::PAdic64ASIMD<modulus_62_type>;
using lazy_padic_asimd_62 = sventt::LazyPAdic64ASIMD<modulus_62_type>;
using base_padic_asimd_63 = sventt::PAdic64ASIMD<modulus_63_type>;
using lazy_padic_asimd_63 = sventt::LazyPAdic64ASIMD<modulus_63_type>;
using base_padic_asimd_nf = sventt::PAdic64ASIMD<modulus_62_non_friendly_type>;
using lazy_padic_asimd_nf =
    sventt::LazyPAdic64ASIMD<modulus_62_non_friendly_type>;
using base_fixed_asimd_nf =
    sventt::FixedPoint64ASIMD<modulus_62_non_friendly_type>;
using lazy_fixed_asimd_nf =
    sventt::LazyFixedPoint64ASIMD<modulus_62_non_friendly_type>;

template <class modmul_type, std::uint64_t m, std::uint64_t n,
          std::uint64_t factor = 1>
using asimd_r2 = sventt::RadixTwoASIMDLayer<modmul_type, m, n, factor, true>;
template <class modmul_type, std::uint64_t m, std::uint64_t n,
          std::uint64_t factor = 1>
using asimd_r4 = sventt::RadixFourASIMDLayer<modmul_type, m, n, factor, true>;
template <class modmul_type, std::uint64_t m, std::uint64_t n,
          std::uint64_t factor = 1>
using asimd_r8 = sventt::RadixEightASIMDLayer<modmul_type, m, n, factor, true>;

template <class modulus_type, class modmul_type>
using asimd_r2_m12 = sventt::IterativeNTT<
    modulus_type, std::uint64_t{1} << 12,
    asimd_r2<modmul_type, std::uint64_t{1} << 12, std::uint64_t{1} << 12>,
    asimd_r2<modmul_type, std::uint64_t{1} << 12, std::uint64_t{1} << 11>,
    asimd_r2<modmul_type, std::uint64_t{1} << 12, std::uint64_t{1} << 10>,
    asimd_r2<modmul_type, std::uint64_t{1} << 12, std::uint64_t{1} << 9>,
    asimd_r2<modmul_type, std::uint64_t{1} << 12, std::uint64_t{1} << 8>,
    asimd_r2<modmul_type, std::uint64_t{1} << 12, std::uint64_t{1} << 7>,
    asimd_r2<modmul_type, std::uint64_t{1} << 12, std::uint64_t{1} << 6>,
    asimd_r2<modmul_type, std::uint64_t{1} << 12, std::uint64_t{1} << 5>,
    asimd_r2<modmul_type, std::uint64_t{1} << 12, std::uint64_t{1} << 4>,
    asimd_r2<modmul_type, std::uint64_t{1} << 12, std::uint64_t{1} << 3>,
    asimd_r2<modmul_type, std::uint64_t{1} << 12, std::uint64_t{1} << 2>,
    asimd_r2<modmul_type, std::uint64_t{1} << 12, std::uint64_t{1} << 1,
             std::uint64_t{1} << 12>>;

template <class modulus_type, class modmul_type>
using asimd_r4_m12 = sventt::IterativeNTT<
    modulus_type, std::uint64_t{1} << 12,
    asimd_r4<modmul_type, std::uint64_t{1} << 12, std::uint64_t{1} << 12>,
    asimd_r4<modmul_type, std::uint64_t{1} << 12, std::uint64_t{1} << 10>,
    asimd_r4<modmul_type, std::uint64_t{1} << 12, std::uint64_t{1} << 8>,
    asimd_r4<modmul_type, std::uint64_t{1} << 12, std::uint64_t{1} << 6>,
    asimd_r4<modmul_type, std::uint64_t{1} << 12, std::uint64_t{1} << 4>,
    asimd_r4<modmul_type, std::uint64_t{1} << 12, std::uint64_t{1} << 2,
             std::uint64_t{1} << 12>>;

template <class modulus_type, class modmul_type>
using asimd_r8_m12 = sventt::IterativeNTT<
    modulus_type, std::uint64_t{1} << 12,
    asimd_r8<modmul_type, std::uint64_t{1} << 12, std::uint64_t{1} << 12>,
    asimd_r8<modmul_type, std::uint64_t{1} << 12, std::uint64_t{1} << 9>,
    asimd_r8<modmul_type, std::uint64_t{1} << 12, std::uint64_t{1} << 6>,
    asimd_r8<modmul_type, std::uint64_t{1} << 12, std::uint64_t{1} << 3,
             std::uint64_t{1} << 12>>;

using asimd_base_r2_62 = asimd_r2_m12<modulus_62_type, base_padic_asimd_62>;
using asimd_lazy_r2_62 = asimd_r2_m12<modulus_62_type, lazy_padic_asimd_62>;
using asimd_base_r4_62 = asimd_r4_m12<modulus_62_type, base_padic_asimd_62>;
using asimd_lazy_r4_62 = asimd_r4_m12<modulus_62_type, lazy_padic_asimd_62>;
using asimd_base_r8_62 = asimd_r8_m12<modulus_62_type, base_padic_asimd_62>;
using asimd_lazy_r8_62 = asimd_r8_m12<modulus_62_type, lazy_padic_asimd_62>;
using asimd_base_r2_63 = asimd_r2_m12<modulus_63_type, base_padic_asimd_63>;
using asimd_lazy_r2_63 = asimd_r2_m12<modulus_63_type, lazy_padic_asimd_63>;
using asimd_base_r2_nf =
    asimd_r2_m12<modulus_62_non_friendly_type, base_padic_asimd_nf>;
using asimd_lazy_r2_nf =
    asimd_r2_m12<modulus_62_non_friendly_type, lazy_padic_asimd_nf>;
using asimd_base_fixed_nf =
    asimd_r2_m12<modulus_62_non_friendly_type, base_fixed_asimd_nf>;
using asimd_lazy_fixed_nf =
    asimd_r2_m12<modulus_62_non_friendly_type, lazy_fixed_asimd_nf>;

#endif

template <class kernel_type, bool is_inverse>
double measure_once(const sventt::NTT<kernel_type> &ntt,
                    std::uint64_t *const dst, const std::uint64_t *const src,
                    const std::uint64_t iterations) {
  const auto start{std::chrono::steady_clock::now()};
  for (std::uint64_t i{}; i < iterations; ++i) {
    if constexpr (is_inverse) {
      ntt.compute_inverse(dst, src);
    } else {
      ntt.compute_forward(dst, src);
    }
    asm volatile("" : : : "memory");
  }
  const auto end{std::chrono::steady_clock::now()};
  return std::chrono::duration<double, std::nano>(end - start).count() /
         static_cast<double>(iterations);
}

template <class baseline_kernel, class lazy_kernel, bool is_inverse>
void compare_kernels(const std::string &name, const std::uint64_t iterations) {
  using modulus_type = typename baseline_kernel::modulus_type;
  constexpr std::uint64_t N{modulus_type::get_modulus()};
  constexpr std::uint64_t m{baseline_kernel::get_m()};
  static_assert(lazy_kernel::get_m() == m);

  std::vector<std::uint64_t> src(m), dst_baseline(m), dst_lazy(m);
  std::uint64_t state{UINT64_C(0x1234'5678'9abc'def0)};
  for (auto &x : src) {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    x = state % N;
  }

  const sventt::NTT<baseline_kernel> baseline{!is_inverse, is_inverse, false};
  const sventt::NTT<lazy_kernel> lazy{!is_inverse, is_inverse, false};

  if constexpr (is_inverse) {
    baseline.compute_inverse(dst_baseline.data(), src.data());
    lazy.compute_inverse(dst_lazy.data(), src.data());
  } else {
    baseline.compute_forward(dst_baseline.data(), src.data());
    lazy.compute_forward(dst_lazy.data(), src.data());
  }
  for (std::uint64_t i{}; i < m; ++i) {
    if (dst_baseline[i] % N != dst_lazy[i] % N) {
      throw std::runtime_error{"benchmark outputs differ"};
    }
  }

  constexpr std::uint64_t rounds{9};
  std::vector<double> baseline_times(rounds), lazy_times(rounds);
  for (std::uint64_t round{}; round < rounds; ++round) {
    if (round % 2 == 0) {
      baseline_times[round] = measure_once<baseline_kernel, is_inverse>(
          baseline, dst_baseline.data(), src.data(), iterations);
      lazy_times[round] = measure_once<lazy_kernel, is_inverse>(
          lazy, dst_lazy.data(), src.data(), iterations);
    } else {
      lazy_times[round] = measure_once<lazy_kernel, is_inverse>(
          lazy, dst_lazy.data(), src.data(), iterations);
      baseline_times[round] = measure_once<baseline_kernel, is_inverse>(
          baseline, dst_baseline.data(), src.data(), iterations);
    }
  }

  const auto median = [](std::vector<double> &values) {
    std::sort(values.begin(), values.end());
    return values[values.size() / 2];
  };
  const double baseline_ns{median(baseline_times)};
  const double lazy_ns{median(lazy_times)};
  std::cout << std::fixed << std::setprecision(2) << name << ", m=" << m << ", "
            << (is_inverse ? "inverse" : "forward")
            << ", baseline_ns=" << baseline_ns << ", lazy_ns=" << lazy_ns
            << ", speedup=" << (baseline_ns / lazy_ns) << '\n';
}

} // namespace

int main() {
  compare_kernels<scalar_baseline_r2, scalar_lazy_r2, false>("scalar-62 r2",
                                                             200);
  compare_kernels<scalar_baseline_r2, scalar_lazy_r2, true>("scalar-62 r2",
                                                            200);
  compare_kernels<scalar_baseline_r4, scalar_lazy_r4, false>("scalar-62 r4",
                                                             200);
  compare_kernels<scalar_baseline_r4, scalar_lazy_r4, true>("scalar-62 r4",
                                                            200);
  compare_kernels<scalar_baseline_r8, scalar_lazy_r8, false>("scalar-62 r8",
                                                             200);
  compare_kernels<scalar_baseline_r8, scalar_lazy_r8, true>("scalar-62 r8",
                                                            200);

#ifdef __AVX2__
  compare_kernels<avx2_baseline_r2_m14, avx2_lazy_r2_m14, false>("avx2-62 r2",
                                                                 100);
  compare_kernels<avx2_baseline_r2_m14, avx2_lazy_r2_m14, true>("avx2-62 r2",
                                                                100);
  compare_kernels<avx2_baseline_r4_m12, avx2_lazy_r4_m12, false>("avx2-62 r4",
                                                                 200);
  compare_kernels<avx2_baseline_r4_m12, avx2_lazy_r4_m12, true>("avx2-62 r4",
                                                                200);
  compare_kernels<avx2_baseline_r8_m12, avx2_lazy_r8_m12, false>("avx2-62 r8",
                                                                 200);
  compare_kernels<avx2_baseline_r8_m12, avx2_lazy_r8_m12, true>("avx2-62 r8",
                                                                200);
  compare_kernels<avx2_63_baseline_r2, avx2_63_lazy_r2, false>("avx2-63 r2",
                                                               200);
  compare_kernels<avx2_63_baseline_r2, avx2_63_lazy_r2, true>("avx2-63 r2",
                                                              200);
  compare_kernels<avx2_baseline_padic_nf, avx2_lazy_padic_nf, false>(
      "avx2-62 nonfriendly padic r2", 200);
  compare_kernels<avx2_baseline_padic_nf, avx2_lazy_padic_nf, true>(
      "avx2-62 nonfriendly padic r2", 200);
  compare_kernels<avx2_baseline_fixed, avx2_lazy_fixed, false>(
      "avx2-62 nonfriendly fixed r2", 200);
  compare_kernels<avx2_baseline_fixed, avx2_lazy_fixed, true>(
      "avx2-62 nonfriendly fixed r2", 200);
#endif

#ifdef __AVX512F__
  compare_kernels<avx512_base_r2_62, avx512_lazy_r2_62, false>("avx512-62 r2",
                                                               100);
  compare_kernels<avx512_base_r2_62, avx512_lazy_r2_62, true>("avx512-62 r2",
                                                              100);
  compare_kernels<avx512_base_r4_62, avx512_lazy_r4_62, false>("avx512-62 r4",
                                                               200);
  compare_kernels<avx512_base_r4_62, avx512_lazy_r4_62, true>("avx512-62 r4",
                                                              200);
  compare_kernels<avx512_base_r8_62, avx512_lazy_r8_62, false>("avx512-62 r8",
                                                               200);
  compare_kernels<avx512_base_r8_62, avx512_lazy_r8_62, true>("avx512-62 r8",
                                                              200);
  compare_kernels<avx512_base_r2_63, avx512_lazy_r2_63, false>("avx512-63 r2",
                                                               200);
  compare_kernels<avx512_base_r2_63, avx512_lazy_r2_63, true>("avx512-63 r2",
                                                              200);
  compare_kernels<avx512_base_interleave_62, avx512_lazy_interleave_62, false>(
      "avx512-62 interleave r2", 100);
  compare_kernels<avx512_base_interleave_62, avx512_lazy_interleave_62, true>(
      "avx512-62 interleave r2", 100);
  compare_kernels<avx512_base_fixed_nf, avx512_lazy_fixed_nf, false>(
      "avx512-62 nonfriendly fixed r2", 100);
  compare_kernels<avx512_base_fixed_nf, avx512_lazy_fixed_nf, true>(
      "avx512-62 nonfriendly fixed r2", 100);
#endif

#ifdef __ARM_FEATURE_SVE
  compare_kernels<sve_base_r2_62, sve_lazy_r2_62, false>("sve-62 r2", 100);
  compare_kernels<sve_base_r2_62, sve_lazy_r2_62, true>("sve-62 r2", 100);
  compare_kernels<sve_base_r4_62, sve_lazy_r4_62, false>("sve-62 r4", 200);
  compare_kernels<sve_base_r4_62, sve_lazy_r4_62, true>("sve-62 r4", 200);
  compare_kernels<sve_base_r8_62, sve_lazy_r8_62, false>("sve-62 r8", 200);
  compare_kernels<sve_base_r8_62, sve_lazy_r8_62, true>("sve-62 r8", 200);
  compare_kernels<sve_base_r2_63, sve_lazy_r2_63, false>("sve-63 r2", 200);
  compare_kernels<sve_base_r2_63, sve_lazy_r2_63, true>("sve-63 r2", 200);
#endif

#ifdef __ARM_NEON
  compare_kernels<asimd_base_r2_62, asimd_lazy_r2_62, false>("asimd-62 r2",
                                                             100);
  compare_kernels<asimd_base_r2_62, asimd_lazy_r2_62, true>("asimd-62 r2", 100);
  compare_kernels<asimd_base_r4_62, asimd_lazy_r4_62, false>("asimd-62 r4",
                                                             200);
  compare_kernels<asimd_base_r4_62, asimd_lazy_r4_62, true>("asimd-62 r4", 200);
  compare_kernels<asimd_base_r8_62, asimd_lazy_r8_62, false>("asimd-62 r8",
                                                             200);
  compare_kernels<asimd_base_r8_62, asimd_lazy_r8_62, true>("asimd-62 r8", 200);
  compare_kernels<asimd_base_r2_63, asimd_lazy_r2_63, false>("asimd-63 r2",
                                                             200);
  compare_kernels<asimd_base_r2_63, asimd_lazy_r2_63, true>("asimd-63 r2", 200);
  compare_kernels<asimd_base_r2_nf, asimd_lazy_r2_nf, false>(
      "asimd-62 nonfriendly padic r2", 200);
  compare_kernels<asimd_base_r2_nf, asimd_lazy_r2_nf, true>(
      "asimd-62 nonfriendly padic r2", 200);
  compare_kernels<asimd_base_fixed_nf, asimd_lazy_fixed_nf, false>(
      "asimd-62 nonfriendly fixed r2", 200);
  compare_kernels<asimd_base_fixed_nf, asimd_lazy_fixed_nf, true>(
      "asimd-62 nonfriendly fixed r2", 200);
#endif
}

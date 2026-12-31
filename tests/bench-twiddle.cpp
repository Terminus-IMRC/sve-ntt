// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2025 Yukimasa Sugizaki

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <vector>

#include <omp.h>

#include <sventt/sventt.hpp>

namespace {

template <class Family, bool Enabled>
inline constexpr auto fuse_twiddle_option = [] {
  if constexpr (Enabled) {
    return Family::FuseTwiddle;
  } else {
    return sventt::OptionSet<>{};
  }
}();

template <class Family, bool StoreMultiplier>
inline constexpr auto radix_twiddle_option = [] {
  if constexpr (StoreMultiplier) {
    return Family::template TwiddleMode<sventt::TwiddleTableMode::full>;
  } else {
    return Family::template TwiddleMode<
        sventt::TwiddleTableMode::precomputed_only>;
  }
}();

using modulus_type = sventt::Modulus::Layer<
    sventt::Modulus::ModulusValue<UINT64_C(0x3a00'0000'0000'0001)> +
    sventt::Modulus::Generator<UINT64_C(3)>>;
constexpr std::uint64_t N{modulus_type::get_modulus()};
volatile std::uint64_t sink;

template <class kernel_type, bool is_inverse>
void measure(const char *const label, const char *const mode) {
  using ntt_type = sventt::NTT<kernel_type>;
  constexpr std::uint64_t m{kernel_type::get_m()};

  sventt::PageMemory<std::uint64_t> buffer{m * 2, sventt::MemoryOption::normal};
  std::uint64_t *const src{buffer.data()};
  std::uint64_t *const dst{buffer.data() + m};
  for (std::uint64_t i{}; i < m; ++i) {
    src[i] = i % N;
  }

  const ntt_type ntt{sventt::MemoryOption::normal};
  const auto run{[&]() {
    if constexpr (is_inverse) {
      ntt.compute_inverse(dst, src);
    } else {
      ntt.compute_forward(dst, src);
    }
  }};

  run();
  run();
  sink ^= dst[0];

  using clock = std::chrono::steady_clock;
  const auto time_run{[&](const std::uint64_t iters) {
    const auto start{clock::now()};
    for (std::uint64_t i{}; i < iters; ++i) {
      run();
    }
    const auto stop{clock::now()};
    return std::chrono::duration<double>(stop - start).count() / iters;
  }};

  const double estimate{time_run(1)};
  std::uint64_t iters{1};
  if (estimate > 0.0) {
    const double scaled{0.12 / estimate};
    if (scaled >= 1.0) {
      iters = std::max<std::uint64_t>(
          1,
          std::min<std::uint64_t>(1000000, static_cast<std::uint64_t>(scaled)));
    }
  }

  std::vector<double> samples;
  for (int rep{}; rep < 3; ++rep) {
    samples.push_back(time_run(iters));
  }
  std::sort(samples.begin(), samples.end());
  const double seconds{samples[samples.size() / 2]};
  std::printf("BENCH,%s,%s,%s,%llu,%.6f,%.2f\n", label, mode,
              is_inverse ? "inverse" : "forward",
              static_cast<unsigned long long>(m), seconds * 1e9,
              seconds * 1e9 / static_cast<double>(m));
}

template <class kernel_type>
void measure_both(const char *const label, const char *const mode) {
  measure<kernel_type, false>(label, mode);
  measure<kernel_type, true>(label, mode);
}

#if defined(BENCH_TWIDDLE_ASIMD)
using asimd_padic_type = sventt::PAdic64ASIMD<modulus_type>;
using asimd_fixed_type = sventt::FixedPoint64ASIMD<modulus_type>;
using asimd_interleave_type = sventt::PAdicInterleave64ASIMD<modulus_type>;

template <class modmul_type, std::uint64_t M>
using ASIMDInnerColumn = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type> +
    sventt::IterativeNTT::TransformLength<UINT64_C(128)> +
    sventt::IterativeNTT::Layers<
        sventt::RadixEightASIMD::Layer<
            sventt::RadixEightASIMD::ModularMultiplier<modmul_type> +
            sventt::RadixEightASIMD::TransformLength<UINT64_C(128)> +
            sventt::RadixEightASIMD::StageLength<UINT64_C(128)>>,
        sventt::RadixFourASIMD::Layer<
            sventt::RadixFourASIMD::ModularMultiplier<modmul_type> +
            sventt::RadixFourASIMD::TransformLength<UINT64_C(128)> +
            sventt::RadixFourASIMD::StageLength<UINT64_C(16)>>,
        sventt::RadixFourASIMD::Layer<
            sventt::RadixFourASIMD::ModularMultiplier<modmul_type> +
            sventt::RadixFourASIMD::TransformLength<UINT64_C(128)> +
            sventt::RadixFourASIMD::StageLength<UINT64_C(4)> +
            sventt::RadixFourASIMD::InverseFactor<M>>>>;

template <class modmul_type>
using ASIMDRow16 = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type> +
    sventt::IterativeNTT::TransformLength<UINT64_C(16)> +
    sventt::IterativeNTT::Layers<
        sventt::RadixFourASIMD::Layer<
            sventt::RadixFourASIMD::ModularMultiplier<modmul_type> +
            sventt::RadixFourASIMD::TransformLength<UINT64_C(16)> +
            sventt::RadixFourASIMD::StageLength<UINT64_C(16)>>,
        sventt::RadixFourASIMD::Layer<
            sventt::RadixFourASIMD::ModularMultiplier<modmul_type> +
            sventt::RadixFourASIMD::TransformLength<UINT64_C(16)> +
            sventt::RadixFourASIMD::StageLength<UINT64_C(4)>>>>;

template <class modmul_type>
using ASIMDRow64 = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type> +
    sventt::IterativeNTT::TransformLength<UINT64_C(64)> +
    sventt::IterativeNTT::Layers<
        sventt::RadixEightASIMD::Layer<
            sventt::RadixEightASIMD::ModularMultiplier<modmul_type> +
            sventt::RadixEightASIMD::TransformLength<UINT64_C(64)> +
            sventt::RadixEightASIMD::StageLength<UINT64_C(64)>>,
        sventt::RadixEightASIMD::Layer<
            sventt::RadixEightASIMD::ModularMultiplier<modmul_type> +
            sventt::RadixEightASIMD::TransformLength<UINT64_C(64)> +
            sventt::RadixEightASIMD::StageLength<UINT64_C(8)>>>>;

template <class modmul_type>
using ASIMDRow256 = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type> +
    sventt::IterativeNTT::TransformLength<UINT64_C(256)> +
    sventt::IterativeNTT::Layers<
        sventt::RadixFourASIMD::Layer<
            sventt::RadixFourASIMD::ModularMultiplier<modmul_type> +
            sventt::RadixFourASIMD::TransformLength<UINT64_C(256)> +
            sventt::RadixFourASIMD::StageLength<UINT64_C(256)>>,
        sventt::RadixFourASIMD::Layer<
            sventt::RadixFourASIMD::ModularMultiplier<modmul_type> +
            sventt::RadixFourASIMD::TransformLength<UINT64_C(256)> +
            sventt::RadixFourASIMD::StageLength<UINT64_C(64)>>,
        sventt::RadixFourASIMD::Layer<
            sventt::RadixFourASIMD::ModularMultiplier<modmul_type> +
            sventt::RadixFourASIMD::TransformLength<UINT64_C(256)> +
            sventt::RadixFourASIMD::StageLength<UINT64_C(16)>>,
        sventt::RadixFourASIMD::Layer<
            sventt::RadixFourASIMD::ModularMultiplier<modmul_type> +
            sventt::RadixFourASIMD::TransformLength<UINT64_C(256)> +
            sventt::RadixFourASIMD::StageLength<UINT64_C(4)>>>>;

template <class modmul_type>
using ASIMDRow1024 = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type> +
    sventt::IterativeNTT::TransformLength<UINT64_C(1024)> +
    sventt::IterativeNTT::Layers<
        sventt::RadixFourASIMD::Layer<
            sventt::RadixFourASIMD::ModularMultiplier<modmul_type> +
            sventt::RadixFourASIMD::TransformLength<UINT64_C(1024)> +
            sventt::RadixFourASIMD::StageLength<UINT64_C(1024)>>,
        sventt::RadixFourASIMD::Layer<
            sventt::RadixFourASIMD::ModularMultiplier<modmul_type> +
            sventt::RadixFourASIMD::TransformLength<UINT64_C(1024)> +
            sventt::RadixFourASIMD::StageLength<UINT64_C(256)>>,
        sventt::RadixFourASIMD::Layer<
            sventt::RadixFourASIMD::ModularMultiplier<modmul_type> +
            sventt::RadixFourASIMD::TransformLength<UINT64_C(1024)> +
            sventt::RadixFourASIMD::StageLength<UINT64_C(64)>>,
        sventt::RadixFourASIMD::Layer<
            sventt::RadixFourASIMD::ModularMultiplier<modmul_type> +
            sventt::RadixFourASIMD::TransformLength<UINT64_C(1024)> +
            sventt::RadixFourASIMD::StageLength<UINT64_C(16)>>,
        sventt::RadixFourASIMD::Layer<
            sventt::RadixFourASIMD::ModularMultiplier<modmul_type> +
            sventt::RadixFourASIMD::TransformLength<UINT64_C(1024)> +
            sventt::RadixFourASIMD::StageLength<UINT64_C(4)>>>>;

template <class modmul_type>
using ASIMDRow8192 = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type> +
    sventt::IterativeNTT::TransformLength<UINT64_C(8192)> +
    sventt::IterativeNTT::Layers<
        sventt::RadixFourASIMD::Layer<
            sventt::RadixFourASIMD::ModularMultiplier<modmul_type> +
            sventt::RadixFourASIMD::TransformLength<UINT64_C(8192)> +
            sventt::RadixFourASIMD::StageLength<UINT64_C(8192)>>,
        sventt::RadixFourASIMD::Layer<
            sventt::RadixFourASIMD::ModularMultiplier<modmul_type> +
            sventt::RadixFourASIMD::TransformLength<UINT64_C(8192)> +
            sventt::RadixFourASIMD::StageLength<UINT64_C(2048)>>,
        sventt::RadixFourASIMD::Layer<
            sventt::RadixFourASIMD::ModularMultiplier<modmul_type> +
            sventt::RadixFourASIMD::TransformLength<UINT64_C(8192)> +
            sventt::RadixFourASIMD::StageLength<UINT64_C(512)>>,
        sventt::RadixFourASIMD::Layer<
            sventt::RadixFourASIMD::ModularMultiplier<modmul_type> +
            sventt::RadixFourASIMD::TransformLength<UINT64_C(8192)> +
            sventt::RadixFourASIMD::StageLength<UINT64_C(128)>>,
        sventt::RadixFourASIMD::Layer<
            sventt::RadixFourASIMD::ModularMultiplier<modmul_type> +
            sventt::RadixFourASIMD::TransformLength<UINT64_C(8192)> +
            sventt::RadixFourASIMD::StageLength<UINT64_C(32)>>,
        sventt::RadixEightASIMD::Layer<
            sventt::RadixEightASIMD::ModularMultiplier<modmul_type> +
            sventt::RadixEightASIMD::TransformLength<UINT64_C(8192)> +
            sventt::RadixEightASIMD::StageLength<UINT64_C(8)>>>>;

template <class modmul_type, std::uint64_t M> struct ASIMDRowMap;
template <class modmul_type> struct ASIMDRowMap<modmul_type, UINT64_C(2048)> {
  using type = ASIMDRow16<modmul_type>;
};
template <class modmul_type> struct ASIMDRowMap<modmul_type, UINT64_C(8192)> {
  using type = ASIMDRow64<modmul_type>;
};
template <class modmul_type> struct ASIMDRowMap<modmul_type, UINT64_C(32768)> {
  using type = ASIMDRow256<modmul_type>;
};
template <class modmul_type> struct ASIMDRowMap<modmul_type, UINT64_C(131072)> {
  using type = ASIMDRow1024<modmul_type>;
};
template <class modmul_type>
struct ASIMDRowMap<modmul_type, UINT64_C(1048576)> {
  using type = ASIMDRow8192<modmul_type>;
};

template <class modmul_type, std::uint64_t M, sventt::TwiddleTableMode mode>
using ASIMDGenericKernel = sventt::RecursiveNTT::Layer<
    sventt::RecursiveNTT::ModulusType<modulus_type> +
    sventt::RecursiveNTT::TransformLength<M> +
    sventt::RecursiveNTT::OuterLayer<sventt::GenericASIMD::Layer<
        sventt::GenericASIMD::ModularMultiplier<modmul_type> +
        sventt::GenericASIMD::TransformLength<M> +
        sventt::GenericASIMD::InnerKernel<ASIMDInnerColumn<modmul_type, M>> +
        sventt::GenericASIMD::BufferPadding<8> +
        sventt::GenericASIMD::UnrollAmount<2> +
        sventt::GenericASIMD::Transposition<
            sventt::TransposeParallelASIMDInRegister::Layer<
                sventt::TransposeParallelASIMDInRegister::BlockRows<8> +
                sventt::TransposeParallelASIMDInRegister::BlockCols<16>>> +
        sventt::GenericASIMD::InverseFactor<1> +
        sventt::GenericASIMD::TwiddleMode<mode>>> +
    sventt::RecursiveNTT::InnerKernel<
        typename ASIMDRowMap<modmul_type, M>::type> +
    sventt::RecursiveNTT::SeparateTwiddle>;

template <class modmul_type, std::uint64_t M, bool store_multiplier>
using ASIMDRadixKernel = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type> +
    sventt::IterativeNTT::TransformLength<M> +
    sventt::IterativeNTT::Layers<
        sventt::RadixEightASIMD::Layer<
            sventt::RadixEightASIMD::ModularMultiplier<modmul_type> +
            sventt::RadixEightASIMD::TransformLength<M> +
            sventt::RadixEightASIMD::StageLength<M> +
            sventt::RadixEightASIMD::InverseFactor<1> +
            radix_twiddle_option<sventt::RadixEightASIMD, store_multiplier>>,
        sventt::RadixEightASIMD::Layer<
            sventt::RadixEightASIMD::ModularMultiplier<modmul_type> +
            sventt::RadixEightASIMD::TransformLength<M> +
            sventt::RadixEightASIMD::StageLength<UINT64_C(4096)> +
            sventt::RadixEightASIMD::InverseFactor<1> +
            radix_twiddle_option<sventt::RadixEightASIMD, store_multiplier>>,
        sventt::RadixEightASIMD::Layer<
            sventt::RadixEightASIMD::ModularMultiplier<modmul_type> +
            sventt::RadixEightASIMD::TransformLength<M> +
            sventt::RadixEightASIMD::StageLength<UINT64_C(512)> +
            sventt::RadixEightASIMD::InverseFactor<1> +
            radix_twiddle_option<sventt::RadixEightASIMD, store_multiplier>>,
        sventt::RadixEightASIMD::Layer<
            sventt::RadixEightASIMD::ModularMultiplier<modmul_type> +
            sventt::RadixEightASIMD::TransformLength<M> +
            sventt::RadixEightASIMD::StageLength<UINT64_C(64)> +
            sventt::RadixEightASIMD::InverseFactor<1> +
            radix_twiddle_option<sventt::RadixEightASIMD, store_multiplier>>,
        sventt::RadixEightASIMD::Layer<
            sventt::RadixEightASIMD::ModularMultiplier<modmul_type> +
            sventt::RadixEightASIMD::TransformLength<M> +
            sventt::RadixEightASIMD::StageLength<UINT64_C(8)> +
            sventt::RadixEightASIMD::InverseFactor<M> +
            radix_twiddle_option<sventt::RadixEightASIMD, store_multiplier>>>>;

template <class modmul_type, sventt::TwiddleTableMode mode>
void run_asimd_generic(const char *const label, const char *const mode_name) {
  measure_both<ASIMDGenericKernel<modmul_type, UINT64_C(2048), mode>>(
      label, mode_name);
  measure_both<ASIMDGenericKernel<modmul_type, UINT64_C(8192), mode>>(
      label, mode_name);
  measure_both<ASIMDGenericKernel<modmul_type, UINT64_C(32768), mode>>(
      label, mode_name);
  measure_both<ASIMDGenericKernel<modmul_type, UINT64_C(131072), mode>>(
      label, mode_name);
  measure_both<ASIMDGenericKernel<modmul_type, UINT64_C(1048576), mode>>(
      label, mode_name);
}

template <class modmul_type, sventt::TwiddleTableMode mode>
void run_asimd_selected(const char *const label, const char *const mode_name) {
  measure_both<ASIMDGenericKernel<modmul_type, UINT64_C(8192), mode>>(
      label, mode_name);
  measure_both<ASIMDGenericKernel<modmul_type, UINT64_C(1048576), mode>>(
      label, mode_name);
}

void run_asimd() {
  run_asimd_generic<asimd_padic_type, sventt::TwiddleTableMode::full>(
      "asimd-padic", "full");
  run_asimd_generic<asimd_padic_type,
                    sventt::TwiddleTableMode::multiplier_only>(
      "asimd-padic", "multiplier_only");
  run_asimd_generic<asimd_padic_type,
                    sventt::TwiddleTableMode::precomputed_only>(
      "asimd-padic", "precomputed_only");
  run_asimd_generic<asimd_padic_type, sventt::TwiddleTableMode::row_factor>(
      "asimd-padic", "row_factor");

  run_asimd_selected<asimd_fixed_type, sventt::TwiddleTableMode::full>(
      "asimd-fixed", "full");
  run_asimd_selected<asimd_fixed_type,
                     sventt::TwiddleTableMode::multiplier_only>(
      "asimd-fixed", "multiplier_only");
  run_asimd_selected<asimd_fixed_type,
                     sventt::TwiddleTableMode::precomputed_only>(
      "asimd-fixed", "precomputed_only");

  run_asimd_selected<asimd_interleave_type,
                     sventt::TwiddleTableMode::row_factor>("asimd-interleave",
                                                           "row_factor");
  run_asimd_selected<asimd_interleave_type,
                     sventt::TwiddleTableMode::multiplier_only>(
      "asimd-interleave", "multiplier_only");

  measure_both<ASIMDRadixKernel<asimd_padic_type, UINT64_C(32768), true>>(
      "asimd-radix-padic", "full");
  measure_both<ASIMDRadixKernel<asimd_padic_type, UINT64_C(32768), false>>(
      "asimd-radix-padic", "compressed");
  measure_both<ASIMDRadixKernel<asimd_fixed_type, UINT64_C(32768), true>>(
      "asimd-radix-fixed", "full");
  measure_both<ASIMDRadixKernel<asimd_fixed_type, UINT64_C(32768), false>>(
      "asimd-radix-fixed", "compressed");
}
#endif

#if defined(BENCH_TWIDDLE_SVE)
using sve_padic_type = sventt::PAdic64SVE<modulus_type>;

template <class modmul_type, std::uint64_t M>
using SVEInnerColumn = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type> +
    sventt::IterativeNTT::TransformLength<UINT64_C(128)> +
    sventt::IterativeNTT::Layers<
        sventt::RadixEightSVE::Layer<
            sventt::RadixEightSVE::ModularMultiplier<modmul_type> +
            sventt::RadixEightSVE::TransformLength<UINT64_C(128)> +
            sventt::RadixEightSVE::StageLength<UINT64_C(128)>>,
        sventt::RadixFourSVE::Layer<
            sventt::RadixFourSVE::ModularMultiplier<modmul_type> +
            sventt::RadixFourSVE::TransformLength<UINT64_C(128)> +
            sventt::RadixFourSVE::StageLength<UINT64_C(16)>>,
        sventt::RadixFourSVE::Layer<
            sventt::RadixFourSVE::ModularMultiplier<modmul_type> +
            sventt::RadixFourSVE::TransformLength<UINT64_C(128)> +
            sventt::RadixFourSVE::StageLength<UINT64_C(4)> +
            sventt::RadixFourSVE::InverseFactor<M>>>>;

template <class modmul_type>
using SVERow64 = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type> +
    sventt::IterativeNTT::TransformLength<UINT64_C(64)> +
    sventt::IterativeNTT::Layers<
        sventt::RadixEightSVE::Layer<
            sventt::RadixEightSVE::ModularMultiplier<modmul_type> +
            sventt::RadixEightSVE::TransformLength<UINT64_C(64)> +
            sventt::RadixEightSVE::StageLength<UINT64_C(64)>>,
        sventt::RadixEightSVE::Layer<
            sventt::RadixEightSVE::ModularMultiplier<modmul_type> +
            sventt::RadixEightSVE::TransformLength<UINT64_C(64)> +
            sventt::RadixEightSVE::StageLength<UINT64_C(8)>>>>;

template <class modmul_type>
using SVERow256 = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type> +
    sventt::IterativeNTT::TransformLength<UINT64_C(256)> +
    sventt::IterativeNTT::Layers<
        sventt::RadixFourSVE::Layer<
            sventt::RadixFourSVE::ModularMultiplier<modmul_type> +
            sventt::RadixFourSVE::TransformLength<UINT64_C(256)> +
            sventt::RadixFourSVE::StageLength<UINT64_C(256)>>,
        sventt::RadixFourSVE::Layer<
            sventt::RadixFourSVE::ModularMultiplier<modmul_type> +
            sventt::RadixFourSVE::TransformLength<UINT64_C(256)> +
            sventt::RadixFourSVE::StageLength<UINT64_C(64)>>,
        sventt::RadixFourSVE::Layer<
            sventt::RadixFourSVE::ModularMultiplier<modmul_type> +
            sventt::RadixFourSVE::TransformLength<UINT64_C(256)> +
            sventt::RadixFourSVE::StageLength<UINT64_C(16)>>,
        sventt::RadixFourSVE::Layer<
            sventt::RadixFourSVE::ModularMultiplier<modmul_type> +
            sventt::RadixFourSVE::TransformLength<UINT64_C(256)> +
            sventt::RadixFourSVE::StageLength<UINT64_C(4)>>>>;

template <class modmul_type>
using SVERow1024 = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type> +
    sventt::IterativeNTT::TransformLength<UINT64_C(1024)> +
    sventt::IterativeNTT::Layers<
        sventt::RadixFourSVE::Layer<
            sventt::RadixFourSVE::ModularMultiplier<modmul_type> +
            sventt::RadixFourSVE::TransformLength<UINT64_C(1024)> +
            sventt::RadixFourSVE::StageLength<UINT64_C(1024)>>,
        sventt::RadixFourSVE::Layer<
            sventt::RadixFourSVE::ModularMultiplier<modmul_type> +
            sventt::RadixFourSVE::TransformLength<UINT64_C(1024)> +
            sventt::RadixFourSVE::StageLength<UINT64_C(256)>>,
        sventt::RadixFourSVE::Layer<
            sventt::RadixFourSVE::ModularMultiplier<modmul_type> +
            sventt::RadixFourSVE::TransformLength<UINT64_C(1024)> +
            sventt::RadixFourSVE::StageLength<UINT64_C(64)>>,
        sventt::RadixFourSVE::Layer<
            sventt::RadixFourSVE::ModularMultiplier<modmul_type> +
            sventt::RadixFourSVE::TransformLength<UINT64_C(1024)> +
            sventt::RadixFourSVE::StageLength<UINT64_C(16)>>,
        sventt::RadixFourSVE::Layer<
            sventt::RadixFourSVE::ModularMultiplier<modmul_type> +
            sventt::RadixFourSVE::TransformLength<UINT64_C(1024)> +
            sventt::RadixFourSVE::StageLength<UINT64_C(4)>>>>;

template <class modmul_type>
using SVERow8192 = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type> +
    sventt::IterativeNTT::TransformLength<UINT64_C(8192)> +
    sventt::IterativeNTT::Layers<
        sventt::RadixFourSVE::Layer<
            sventt::RadixFourSVE::ModularMultiplier<modmul_type> +
            sventt::RadixFourSVE::TransformLength<UINT64_C(8192)> +
            sventt::RadixFourSVE::StageLength<UINT64_C(8192)>>,
        sventt::RadixFourSVE::Layer<
            sventt::RadixFourSVE::ModularMultiplier<modmul_type> +
            sventt::RadixFourSVE::TransformLength<UINT64_C(8192)> +
            sventt::RadixFourSVE::StageLength<UINT64_C(2048)>>,
        sventt::RadixFourSVE::Layer<
            sventt::RadixFourSVE::ModularMultiplier<modmul_type> +
            sventt::RadixFourSVE::TransformLength<UINT64_C(8192)> +
            sventt::RadixFourSVE::StageLength<UINT64_C(512)>>,
        sventt::RadixFourSVE::Layer<
            sventt::RadixFourSVE::ModularMultiplier<modmul_type> +
            sventt::RadixFourSVE::TransformLength<UINT64_C(8192)> +
            sventt::RadixFourSVE::StageLength<UINT64_C(128)>>,
        sventt::RadixFourSVE::Layer<
            sventt::RadixFourSVE::ModularMultiplier<modmul_type> +
            sventt::RadixFourSVE::TransformLength<UINT64_C(8192)> +
            sventt::RadixFourSVE::StageLength<UINT64_C(32)>>,
        sventt::RadixEightSVE::Layer<
            sventt::RadixEightSVE::ModularMultiplier<modmul_type> +
            sventt::RadixEightSVE::TransformLength<UINT64_C(8192)> +
            sventt::RadixEightSVE::StageLength<UINT64_C(8)>>>>;

template <class modmul_type, std::uint64_t M> struct SVERowMap;
template <class modmul_type> struct SVERowMap<modmul_type, UINT64_C(8192)> {
  using type = SVERow64<modmul_type>;
};
template <class modmul_type> struct SVERowMap<modmul_type, UINT64_C(32768)> {
  using type = SVERow256<modmul_type>;
};
template <class modmul_type> struct SVERowMap<modmul_type, UINT64_C(131072)> {
  using type = SVERow1024<modmul_type>;
};
template <class modmul_type> struct SVERowMap<modmul_type, UINT64_C(1048576)> {
  using type = SVERow8192<modmul_type>;
};

template <class modmul_type, std::uint64_t M, sventt::TwiddleTableMode mode>
using SVEGenericKernel = sventt::RecursiveNTT::Layer<
    sventt::RecursiveNTT::ModulusType<modulus_type> +
    sventt::RecursiveNTT::TransformLength<M> +
    sventt::RecursiveNTT::OuterLayer<sventt::GenericSVE::Layer<
        sventt::GenericSVE::ModularMultiplier<modmul_type> +
        sventt::GenericSVE::TransformLength<M> +
        sventt::GenericSVE::InnerKernel<SVEInnerColumn<modmul_type, M>> +
        sventt::GenericSVE::BufferPadding<8> +
        sventt::GenericSVE::UnrollAmount<2> +
        sventt::GenericSVE::Transposition<
            sventt::TransposeParallelSVEInRegister::Layer<
                sventt::TransposeParallelSVEInRegister::BlockRows<8> +
                sventt::TransposeParallelSVEInRegister::BlockCols<64>>> +
        sventt::GenericSVE::InverseFactor<1> +
        sventt::GenericSVE::TwiddleMode<mode>>> +
    sventt::RecursiveNTT::InnerKernel<
        typename SVERowMap<modmul_type, M>::type> +
    sventt::RecursiveNTT::SeparateTwiddle>;

template <class modmul_type, std::uint64_t M, bool store_multiplier>
using SVERadixKernel = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type> +
    sventt::IterativeNTT::TransformLength<M> +
    sventt::IterativeNTT::Layers<
        sventt::RadixEightSVE::Layer<
            sventt::RadixEightSVE::ModularMultiplier<modmul_type> +
            sventt::RadixEightSVE::TransformLength<M> +
            sventt::RadixEightSVE::StageLength<M> +
            sventt::RadixEightSVE::InverseFactor<1> +
            radix_twiddle_option<sventt::RadixEightSVE, store_multiplier>>,
        sventt::RadixEightSVE::Layer<
            sventt::RadixEightSVE::ModularMultiplier<modmul_type> +
            sventt::RadixEightSVE::TransformLength<M> +
            sventt::RadixEightSVE::StageLength<UINT64_C(4096)> +
            sventt::RadixEightSVE::InverseFactor<1> +
            radix_twiddle_option<sventt::RadixEightSVE, store_multiplier>>,
        sventt::RadixEightSVE::Layer<
            sventt::RadixEightSVE::ModularMultiplier<modmul_type> +
            sventt::RadixEightSVE::TransformLength<M> +
            sventt::RadixEightSVE::StageLength<UINT64_C(512)> +
            sventt::RadixEightSVE::InverseFactor<1> +
            radix_twiddle_option<sventt::RadixEightSVE, store_multiplier>>,
        sventt::RadixEightSVE::Layer<
            sventt::RadixEightSVE::ModularMultiplier<modmul_type> +
            sventt::RadixEightSVE::TransformLength<M> +
            sventt::RadixEightSVE::StageLength<UINT64_C(64)> +
            sventt::RadixEightSVE::InverseFactor<1> +
            radix_twiddle_option<sventt::RadixEightSVE, store_multiplier>>,
        sventt::RadixEightSVE::Layer<
            sventt::RadixEightSVE::ModularMultiplier<modmul_type> +
            sventt::RadixEightSVE::TransformLength<M> +
            sventt::RadixEightSVE::StageLength<UINT64_C(8)> +
            sventt::RadixEightSVE::InverseFactor<M> +
            radix_twiddle_option<sventt::RadixEightSVE, store_multiplier>>>>;

template <sventt::TwiddleTableMode mode>
void run_sve_mode(const char *const mode_name) {
  measure_both<SVEGenericKernel<sve_padic_type, UINT64_C(8192), mode>>(
      "sve-padic", mode_name);
  measure_both<SVEGenericKernel<sve_padic_type, UINT64_C(32768), mode>>(
      "sve-padic", mode_name);
  measure_both<SVEGenericKernel<sve_padic_type, UINT64_C(131072), mode>>(
      "sve-padic", mode_name);
  measure_both<SVEGenericKernel<sve_padic_type, UINT64_C(1048576), mode>>(
      "sve-padic", mode_name);
}

void run_sve() {
  run_sve_mode<sventt::TwiddleTableMode::full>("full");
  run_sve_mode<sventt::TwiddleTableMode::multiplier_only>("multiplier_only");
  run_sve_mode<sventt::TwiddleTableMode::precomputed_only>("precomputed_only");
  run_sve_mode<sventt::TwiddleTableMode::row_factor>("row_factor");
  measure_both<SVERadixKernel<sve_padic_type, UINT64_C(32768), true>>(
      "sve-radix-padic", "full");
  measure_both<SVERadixKernel<sve_padic_type, UINT64_C(32768), false>>(
      "sve-radix-padic", "compressed");
}
#endif

#if defined(BENCH_TWIDDLE_AVX512)
using avx512_padic_type = sventt::PAdic64AVX512<modulus_type>;
using avx512_fixed_type = sventt::FixedPoint64AVX512<modulus_type>;
using avx512_interleave_type = sventt::PAdicInterleave64AVX512<modulus_type>;

template <class modmul_type, std::uint64_t M>
using AVX512InnerColumn = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type> +
    sventt::IterativeNTT::TransformLength<UINT64_C(128)> +
    sventt::IterativeNTT::Layers<
        sventt::RadixEightAVX512::Layer<
            sventt::RadixEightAVX512::ModularMultiplier<modmul_type> +
            sventt::RadixEightAVX512::TransformLength<UINT64_C(128)> +
            sventt::RadixEightAVX512::StageLength<UINT64_C(128)>>,
        sventt::RadixFourAVX512::Layer<
            sventt::RadixFourAVX512::ModularMultiplier<modmul_type> +
            sventt::RadixFourAVX512::TransformLength<UINT64_C(128)> +
            sventt::RadixFourAVX512::StageLength<UINT64_C(16)>>,
        sventt::RadixFourAVX512::Layer<
            sventt::RadixFourAVX512::ModularMultiplier<modmul_type> +
            sventt::RadixFourAVX512::TransformLength<UINT64_C(128)> +
            sventt::RadixFourAVX512::StageLength<UINT64_C(4)> +
            sventt::RadixFourAVX512::InverseFactor<M>>>>;

template <class modmul_type>
using AVX512Row64 = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type> +
    sventt::IterativeNTT::TransformLength<UINT64_C(64)> +
    sventt::IterativeNTT::Layers<
        sventt::RadixEightAVX512::Layer<
            sventt::RadixEightAVX512::ModularMultiplier<modmul_type> +
            sventt::RadixEightAVX512::TransformLength<UINT64_C(64)> +
            sventt::RadixEightAVX512::StageLength<UINT64_C(64)>>,
        sventt::RadixEightAVX512::Layer<
            sventt::RadixEightAVX512::ModularMultiplier<modmul_type> +
            sventt::RadixEightAVX512::TransformLength<UINT64_C(64)> +
            sventt::RadixEightAVX512::StageLength<UINT64_C(8)>>>>;

template <class modmul_type>
using AVX512Row256 = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type> +
    sventt::IterativeNTT::TransformLength<UINT64_C(256)> +
    sventt::IterativeNTT::Layers<
        sventt::RadixFourAVX512::Layer<
            sventt::RadixFourAVX512::ModularMultiplier<modmul_type> +
            sventt::RadixFourAVX512::TransformLength<UINT64_C(256)> +
            sventt::RadixFourAVX512::StageLength<UINT64_C(256)>>,
        sventt::RadixFourAVX512::Layer<
            sventt::RadixFourAVX512::ModularMultiplier<modmul_type> +
            sventt::RadixFourAVX512::TransformLength<UINT64_C(256)> +
            sventt::RadixFourAVX512::StageLength<UINT64_C(64)>>,
        sventt::RadixFourAVX512::Layer<
            sventt::RadixFourAVX512::ModularMultiplier<modmul_type> +
            sventt::RadixFourAVX512::TransformLength<UINT64_C(256)> +
            sventt::RadixFourAVX512::StageLength<UINT64_C(16)>>,
        sventt::RadixFourAVX512::Layer<
            sventt::RadixFourAVX512::ModularMultiplier<modmul_type> +
            sventt::RadixFourAVX512::TransformLength<UINT64_C(256)> +
            sventt::RadixFourAVX512::StageLength<UINT64_C(4)>>>>;

template <class modmul_type>
using AVX512Row1024 = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type> +
    sventt::IterativeNTT::TransformLength<UINT64_C(1024)> +
    sventt::IterativeNTT::Layers<
        sventt::RadixFourAVX512::Layer<
            sventt::RadixFourAVX512::ModularMultiplier<modmul_type> +
            sventt::RadixFourAVX512::TransformLength<UINT64_C(1024)> +
            sventt::RadixFourAVX512::StageLength<UINT64_C(1024)>>,
        sventt::RadixFourAVX512::Layer<
            sventt::RadixFourAVX512::ModularMultiplier<modmul_type> +
            sventt::RadixFourAVX512::TransformLength<UINT64_C(1024)> +
            sventt::RadixFourAVX512::StageLength<UINT64_C(256)>>,
        sventt::RadixFourAVX512::Layer<
            sventt::RadixFourAVX512::ModularMultiplier<modmul_type> +
            sventt::RadixFourAVX512::TransformLength<UINT64_C(1024)> +
            sventt::RadixFourAVX512::StageLength<UINT64_C(64)>>,
        sventt::RadixFourAVX512::Layer<
            sventt::RadixFourAVX512::ModularMultiplier<modmul_type> +
            sventt::RadixFourAVX512::TransformLength<UINT64_C(1024)> +
            sventt::RadixFourAVX512::StageLength<UINT64_C(16)>>,
        sventt::RadixFourAVX512::Layer<
            sventt::RadixFourAVX512::ModularMultiplier<modmul_type> +
            sventt::RadixFourAVX512::TransformLength<UINT64_C(1024)> +
            sventt::RadixFourAVX512::StageLength<UINT64_C(4)>>>>;

template <class modmul_type>
using AVX512Row8192 = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type> +
    sventt::IterativeNTT::TransformLength<UINT64_C(8192)> +
    sventt::IterativeNTT::Layers<
        sventt::RadixFourAVX512::Layer<
            sventt::RadixFourAVX512::ModularMultiplier<modmul_type> +
            sventt::RadixFourAVX512::TransformLength<UINT64_C(8192)> +
            sventt::RadixFourAVX512::StageLength<UINT64_C(8192)>>,
        sventt::RadixFourAVX512::Layer<
            sventt::RadixFourAVX512::ModularMultiplier<modmul_type> +
            sventt::RadixFourAVX512::TransformLength<UINT64_C(8192)> +
            sventt::RadixFourAVX512::StageLength<UINT64_C(2048)>>,
        sventt::RadixFourAVX512::Layer<
            sventt::RadixFourAVX512::ModularMultiplier<modmul_type> +
            sventt::RadixFourAVX512::TransformLength<UINT64_C(8192)> +
            sventt::RadixFourAVX512::StageLength<UINT64_C(512)>>,
        sventt::RadixFourAVX512::Layer<
            sventt::RadixFourAVX512::ModularMultiplier<modmul_type> +
            sventt::RadixFourAVX512::TransformLength<UINT64_C(8192)> +
            sventt::RadixFourAVX512::StageLength<UINT64_C(128)>>,
        sventt::RadixFourAVX512::Layer<
            sventt::RadixFourAVX512::ModularMultiplier<modmul_type> +
            sventt::RadixFourAVX512::TransformLength<UINT64_C(8192)> +
            sventt::RadixFourAVX512::StageLength<UINT64_C(32)>>,
        sventt::RadixEightAVX512::Layer<
            sventt::RadixEightAVX512::ModularMultiplier<modmul_type> +
            sventt::RadixEightAVX512::TransformLength<UINT64_C(8192)> +
            sventt::RadixEightAVX512::StageLength<UINT64_C(8)>>>>;

template <class modmul_type, std::uint64_t M> struct AVX512RowMap;
template <class modmul_type> struct AVX512RowMap<modmul_type, UINT64_C(8192)> {
  using type = AVX512Row64<modmul_type>;
};
template <class modmul_type> struct AVX512RowMap<modmul_type, UINT64_C(32768)> {
  using type = AVX512Row256<modmul_type>;
};
template <class modmul_type>
struct AVX512RowMap<modmul_type, UINT64_C(131072)> {
  using type = AVX512Row1024<modmul_type>;
};
template <class modmul_type>
struct AVX512RowMap<modmul_type, UINT64_C(1048576)> {
  using type = AVX512Row8192<modmul_type>;
};

template <class modmul_type, std::uint64_t M, sventt::TwiddleTableMode mode>
using AVX512GenericKernel = sventt::RecursiveNTT::Layer<
    sventt::RecursiveNTT::ModulusType<modulus_type> +
    sventt::RecursiveNTT::TransformLength<M> +
    sventt::RecursiveNTT::OuterLayer<sventt::GenericAVX512::Layer<
        sventt::GenericAVX512::ModularMultiplier<modmul_type> +
        sventt::GenericAVX512::TransformLength<M> +
        sventt::GenericAVX512::InnerKernel<AVX512InnerColumn<modmul_type, M>> +
        sventt::GenericAVX512::BufferPadding<8> +
        sventt::GenericAVX512::UnrollAmount<2> +
        sventt::GenericAVX512::Transposition<
            sventt::TransposeParallelAVX512InRegister::Layer<
                sventt::TransposeParallelAVX512InRegister::BlockRows<8> +
                sventt::TransposeParallelAVX512InRegister::BlockCols<64>>> +
        sventt::GenericAVX512::InverseFactor<1> +
        sventt::GenericAVX512::TwiddleMode<mode>>> +
    sventt::RecursiveNTT::InnerKernel<
        typename AVX512RowMap<modmul_type, M>::type> +
    sventt::RecursiveNTT::SeparateTwiddle>;

template <class modmul_type, std::uint64_t M, bool store_multiplier>
using AVX512RadixKernel = sventt::IterativeNTT::Layer<
    sventt::IterativeNTT::ModulusType<modulus_type> +
    sventt::IterativeNTT::TransformLength<M> +
    sventt::IterativeNTT::Layers<
        sventt::RadixEightAVX512::Layer<
            sventt::RadixEightAVX512::ModularMultiplier<modmul_type> +
            sventt::RadixEightAVX512::TransformLength<M> +
            sventt::RadixEightAVX512::StageLength<M> +
            sventt::RadixEightAVX512::InverseFactor<1> +
            radix_twiddle_option<sventt::RadixEightAVX512, store_multiplier>>,
        sventt::RadixEightAVX512::Layer<
            sventt::RadixEightAVX512::ModularMultiplier<modmul_type> +
            sventt::RadixEightAVX512::TransformLength<M> +
            sventt::RadixEightAVX512::StageLength<UINT64_C(4096)> +
            sventt::RadixEightAVX512::InverseFactor<1> +
            radix_twiddle_option<sventt::RadixEightAVX512, store_multiplier>>,
        sventt::RadixEightAVX512::Layer<
            sventt::RadixEightAVX512::ModularMultiplier<modmul_type> +
            sventt::RadixEightAVX512::TransformLength<M> +
            sventt::RadixEightAVX512::StageLength<UINT64_C(512)> +
            sventt::RadixEightAVX512::InverseFactor<1> +
            radix_twiddle_option<sventt::RadixEightAVX512, store_multiplier>>,
        sventt::RadixEightAVX512::Layer<
            sventt::RadixEightAVX512::ModularMultiplier<modmul_type> +
            sventt::RadixEightAVX512::TransformLength<M> +
            sventt::RadixEightAVX512::StageLength<UINT64_C(64)> +
            sventt::RadixEightAVX512::InverseFactor<1> +
            radix_twiddle_option<sventt::RadixEightAVX512, store_multiplier>>,
        sventt::RadixEightAVX512::Layer<
            sventt::RadixEightAVX512::ModularMultiplier<modmul_type> +
            sventt::RadixEightAVX512::TransformLength<M> +
            sventt::RadixEightAVX512::StageLength<UINT64_C(8)> +
            sventt::RadixEightAVX512::InverseFactor<M> +
            radix_twiddle_option<sventt::RadixEightAVX512, store_multiplier>>>>;

template <class modmul_type, sventt::TwiddleTableMode mode>
void run_avx512_generic(const char *const label, const char *const mode_name) {
  measure_both<AVX512GenericKernel<modmul_type, UINT64_C(8192), mode>>(
      label, mode_name);
  measure_both<AVX512GenericKernel<modmul_type, UINT64_C(32768), mode>>(
      label, mode_name);
  measure_both<AVX512GenericKernel<modmul_type, UINT64_C(131072), mode>>(
      label, mode_name);
  measure_both<AVX512GenericKernel<modmul_type, UINT64_C(1048576), mode>>(
      label, mode_name);
}

template <class modmul_type, sventt::TwiddleTableMode mode>
void run_avx512_selected(const char *const label, const char *const mode_name) {
  measure_both<AVX512GenericKernel<modmul_type, UINT64_C(8192), mode>>(
      label, mode_name);
  measure_both<AVX512GenericKernel<modmul_type, UINT64_C(1048576), mode>>(
      label, mode_name);
}

void run_avx512() {
  run_avx512_generic<avx512_padic_type, sventt::TwiddleTableMode::full>(
      "avx512-padic", "full");
  run_avx512_generic<avx512_padic_type,
                     sventt::TwiddleTableMode::multiplier_only>(
      "avx512-padic", "multiplier_only");
  run_avx512_generic<avx512_padic_type,
                     sventt::TwiddleTableMode::precomputed_only>(
      "avx512-padic", "precomputed_only");
  run_avx512_generic<avx512_padic_type, sventt::TwiddleTableMode::row_factor>(
      "avx512-padic", "row_factor");

  run_avx512_selected<avx512_fixed_type, sventt::TwiddleTableMode::full>(
      "avx512-fixed", "full");
  run_avx512_selected<avx512_fixed_type,
                      sventt::TwiddleTableMode::multiplier_only>(
      "avx512-fixed", "multiplier_only");
  run_avx512_selected<avx512_fixed_type,
                      sventt::TwiddleTableMode::precomputed_only>(
      "avx512-fixed", "precomputed_only");
  run_avx512_selected<avx512_fixed_type, sventt::TwiddleTableMode::row_factor>(
      "avx512-fixed", "row_factor");

  run_avx512_selected<avx512_interleave_type,
                      sventt::TwiddleTableMode::row_factor>("avx512-interleave",
                                                            "row_factor");
  run_avx512_selected<avx512_interleave_type,
                      sventt::TwiddleTableMode::multiplier_only>(
      "avx512-interleave", "multiplier_only");

  measure_both<AVX512RadixKernel<avx512_padic_type, UINT64_C(32768), true>>(
      "avx512-radix-padic", "full");
  measure_both<AVX512RadixKernel<avx512_padic_type, UINT64_C(32768), false>>(
      "avx512-radix-padic", "compressed");
  measure_both<AVX512RadixKernel<avx512_fixed_type, UINT64_C(32768), true>>(
      "avx512-radix-fixed", "full");
  measure_both<AVX512RadixKernel<avx512_fixed_type, UINT64_C(32768), false>>(
      "avx512-radix-fixed", "compressed");
}
#endif

} // namespace

int main() {
#if defined(BENCH_TWIDDLE_ASIMD)
  run_asimd();
#endif
#if defined(BENCH_TWIDDLE_SVE)
  run_sve();
#endif
#if defined(BENCH_TWIDDLE_AVX512)
  run_avx512();
#endif
}

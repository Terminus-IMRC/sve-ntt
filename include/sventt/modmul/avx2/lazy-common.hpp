// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2026 Yukimasa Sugizaki

#ifndef SVENTT_MODMUL_AVX2_LAZY_COMMON_HPP_INCLUDED
#define SVENTT_MODMUL_AVX2_LAZY_COMMON_HPP_INCLUDED

#include <cstdint>

#include <immintrin.h>

#include "sventt/common/avx2.hpp"
#include "sventt/lazy.hpp"

namespace sventt {
namespace avx2 {
namespace lazy {

template <class modulus_type>
[[gnu::always_inline]] inline __m256i reduce_modulus(const __m256i x) noexcept {
  constexpr std::uint64_t N{modulus_type::get_modulus()};
  const __m256i Nvec{set1(N)};
  const __m256i t{_mm256_sub_epi64(x, Nvec)};
  const __m256i mask{_mm256_cmpgt_epi64(_mm256_setzero_si256(), t)};
  return _mm256_add_epi64(t, _mm256_and_si256(mask, Nvec));
}

template <class modmul_type>
[[gnu::always_inline]] inline __m256i reduce_bound(const __m256i x) noexcept {
  using modulus_type = typename modmul_type::modulus_type;
  constexpr std::uint64_t step{
      sventt::lazy::get_bound_modulus<modulus_type>(modmul_type::get_bound())};
  static_assert(step < (UINT64_C(1) << 63));
  const __m256i offset{set1(step)};
  const __m256i t{_mm256_sub_epi64(x, offset)};
  const __m256i mask{_mm256_cmpgt_epi64(_mm256_setzero_si256(), t)};
  return _mm256_add_epi64(t, _mm256_and_si256(mask, offset));
}

template <class modmul_type>
[[gnu::always_inline]] inline void butterfly_forward(__m256i &x0,
                                                     __m256i &x1) noexcept {
  using modulus_type = typename modmul_type::modulus_type;
  constexpr std::uint64_t step{
      sventt::lazy::get_bound_modulus<modulus_type>(modmul_type::get_bound())};
  const __m256i offset{set1(step)};

  const __m256i sum{_mm256_add_epi64(x0, x1)};
  const __m256i diff{_mm256_add_epi64(_mm256_sub_epi64(x0, x1), offset)};

  x0 = reduce_bound<modmul_type>(sum);
  x1 = reduce_bound<modmul_type>(diff);
}

template <class modmul_type>
[[gnu::always_inline]] inline void
butterfly_forward(__m256i &x0, __m256i &x1, const __m256i w,
                  const __m256i wp) noexcept {
  using modulus_type = typename modmul_type::modulus_type;
  constexpr std::uint64_t bound{modmul_type::get_bound()};
  constexpr std::uint64_t step{
      sventt::lazy::get_bound_modulus<modulus_type>(bound)};
  const __m256i offset{set1(step)};

  const __m256i sum{_mm256_add_epi64(x0, x1)};
  const __m256i diff{_mm256_add_epi64(_mm256_sub_epi64(x0, x1), offset)};

  __m256i y0{reduce_bound<modmul_type>(sum)};
  __m256i y1{modmul_type::multiply_lazy(diff, w, wp)};
  if constexpr (bound < 2) {
    y1 = reduce_bound<modmul_type>(y1);
  }

  x0 = y0;
  x1 = y1;
}

template <class modmul_type>
[[gnu::always_inline]] inline void
butterfly_forward(__m256i &x0, __m256i &x1, const __m256i w0, const __m256i w0p,
                  const __m256i w1, const __m256i w1p) noexcept {
  using modulus_type = typename modmul_type::modulus_type;
  constexpr std::uint64_t bound{modmul_type::get_bound()};
  constexpr std::uint64_t step{
      sventt::lazy::get_bound_modulus<modulus_type>(bound)};
  const __m256i offset{set1(step)};

  const __m256i sum{_mm256_add_epi64(x0, x1)};
  const __m256i diff{_mm256_add_epi64(_mm256_sub_epi64(x0, x1), offset)};

  __m256i y0{modmul_type::multiply_lazy(sum, w0, w0p)};
  __m256i y1{modmul_type::multiply_lazy(diff, w1, w1p)};
  if constexpr (bound < 2) {
    y0 = reduce_bound<modmul_type>(y0);
    y1 = reduce_bound<modmul_type>(y1);
  }

  x0 = y0;
  x1 = y1;
}

template <class modmul_type>
[[gnu::always_inline]] inline void butterfly_inverse(__m256i &x0,
                                                     __m256i &x1) noexcept {
  butterfly_forward<modmul_type>(x0, x1);
}

template <class modmul_type>
[[gnu::always_inline]] inline void
butterfly_inverse(__m256i &x0, __m256i &x1, const __m256i w,
                  const __m256i wp) noexcept {
  constexpr std::uint64_t bound{modmul_type::get_bound()};

  x1 = modmul_type::multiply_lazy(x1, w, wp);
  if constexpr (bound < 2) {
    x1 = reduce_bound<modmul_type>(x1);
  }

  butterfly_forward<modmul_type>(x0, x1);
}

} // namespace lazy
} // namespace avx2
} // namespace sventt

#endif /* SVENTT_MODMUL_AVX2_LAZY_COMMON_HPP_INCLUDED */

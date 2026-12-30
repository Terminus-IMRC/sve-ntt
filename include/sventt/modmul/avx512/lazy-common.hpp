// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2026 Yukimasa Sugizaki

#ifndef SVENTT_MODMUL_AVX512_LAZY_COMMON_HPP_INCLUDED
#define SVENTT_MODMUL_AVX512_LAZY_COMMON_HPP_INCLUDED

#include <cstdint>

#include <immintrin.h>

#include "sventt/common/avx512.hpp"
#include "sventt/lazy.hpp"

namespace sventt {
namespace avx512 {
namespace lazy {

template <class modulus_type>
[[gnu::always_inline]] inline __m512i reduce_modulus(const __m512i x) noexcept {
  constexpr std::uint64_t N{modulus_type::get_modulus()};
  const __m512i Nvec{set1(N)};
  return _mm512_min_epu64(x, _mm512_sub_epi64(x, Nvec));
}

template <class modmul_type>
[[gnu::always_inline]] inline __m512i reduce_bound(const __m512i x) noexcept {
  using modulus_type = typename modmul_type::modulus_type;
  constexpr std::uint64_t step{
      sventt::lazy::get_bound_modulus<modulus_type>(modmul_type::get_bound())};
  const __m512i offset{set1(step)};
  return _mm512_min_epu64(x, _mm512_sub_epi64(x, offset));
}

template <class modmul_type>
[[gnu::always_inline]] inline void butterfly_forward(__m512i &x0,
                                                     __m512i &x1) noexcept {
  using modulus_type = typename modmul_type::modulus_type;
  constexpr std::uint64_t step{
      sventt::lazy::get_bound_modulus<modulus_type>(modmul_type::get_bound())};
  const __m512i offset{set1(step)};

  const __m512i sum{_mm512_add_epi64(x0, x1)};
  const __m512i diff{_mm512_add_epi64(_mm512_sub_epi64(x0, x1), offset)};

  x0 = reduce_bound<modmul_type>(sum);
  x1 = reduce_bound<modmul_type>(diff);
}

template <class modmul_type>
[[gnu::always_inline]] inline void
butterfly_forward(__m512i &x0, __m512i &x1, const __m512i w,
                  const __m512i wp) noexcept {
  using modulus_type = typename modmul_type::modulus_type;
  constexpr std::uint64_t bound{modmul_type::get_bound()};
  constexpr std::uint64_t step{
      sventt::lazy::get_bound_modulus<modulus_type>(bound)};
  const __m512i offset{set1(step)};

  const __m512i sum{_mm512_add_epi64(x0, x1)};
  const __m512i diff{_mm512_add_epi64(_mm512_sub_epi64(x0, x1), offset)};

  __m512i y0{reduce_bound<modmul_type>(sum)};
  __m512i y1{modmul_type::multiply_lazy(diff, w, wp)};
  if constexpr (bound < 2) {
    y1 = reduce_bound<modmul_type>(y1);
  }

  x0 = y0;
  x1 = y1;
}

template <class modmul_type>
[[gnu::always_inline]] inline void
butterfly_forward(__m512i &x0, __m512i &x1, const __m512i w0, const __m512i w0p,
                  const __m512i w1, const __m512i w1p) noexcept {
  using modulus_type = typename modmul_type::modulus_type;
  constexpr std::uint64_t bound{modmul_type::get_bound()};
  constexpr std::uint64_t step{
      sventt::lazy::get_bound_modulus<modulus_type>(bound)};
  const __m512i offset{set1(step)};

  const __m512i sum{_mm512_add_epi64(x0, x1)};
  const __m512i diff{_mm512_add_epi64(_mm512_sub_epi64(x0, x1), offset)};

  __m512i y0{modmul_type::multiply_lazy(sum, w0, w0p)};
  __m512i y1{modmul_type::multiply_lazy(diff, w1, w1p)};
  if constexpr (bound < 2) {
    y0 = reduce_bound<modmul_type>(y0);
    y1 = reduce_bound<modmul_type>(y1);
  }

  x0 = y0;
  x1 = y1;
}

template <class modmul_type>
[[gnu::always_inline]] inline void butterfly_inverse(__m512i &x0,
                                                     __m512i &x1) noexcept {
  butterfly_forward<modmul_type>(x0, x1);
}

template <class modmul_type>
[[gnu::always_inline]] inline void
butterfly_inverse(__m512i &x0, __m512i &x1, const __m512i w,
                  const __m512i wp) noexcept {
  constexpr std::uint64_t bound{modmul_type::get_bound()};

  x1 = modmul_type::multiply_lazy(x1, w, wp);
  if constexpr (bound < 2) {
    x1 = reduce_bound<modmul_type>(x1);
  }

  butterfly_forward<modmul_type>(x0, x1);
}

} // namespace lazy
} // namespace avx512
} // namespace sventt

#endif /* SVENTT_MODMUL_AVX512_LAZY_COMMON_HPP_INCLUDED */

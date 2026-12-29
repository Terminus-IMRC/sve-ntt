// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2026 Yukimasa Sugizaki

#ifndef SVENTT_MODMUL_AVX2_LAZY_P_ADIC_64_HPP_INCLUDED
#define SVENTT_MODMUL_AVX2_LAZY_P_ADIC_64_HPP_INCLUDED

#include <cstdint>

#include <immintrin.h>

#include "sventt/common/avx2.hpp"
#include "sventt/lazy.hpp"
#include "sventt/modmul/avx2/lazy-common.hpp"

namespace sventt {

template <class modulus_type_> class LazyPAdic64AVX2 {

public:
  using modulus_type = modulus_type_;
  static constexpr bool is_lazy = true;

private:
  static constexpr std::uint64_t N{modulus_type::get_modulus()};
  static constexpr std::uint64_t N_inv{modulus_type::get_montgomery_inverse()};

  static_assert(lazy::supports_modulus<modulus_type>(),
                "Lazy modmul requires an odd modulus with bit width <= 63");

public:
  static constexpr std::uint64_t get_bound(void) {
    return lazy::get_default_bound<modulus_type>();
  }

  static constexpr std::uint64_t to_montgomery(const std::uint64_t b) {
    return modulus_type::multiply(b, -N);
  }

  static constexpr std::uint64_t from_montgomery(const std::uint64_t b) {
    return modulus_type::multiply(b, modulus_type::invert(-N));
  }

  static __m256i from_montgomery(const __m256i b) noexcept {
    const __m256i Nvec{avx2::set1(N)};
    const __m256i q{avx2::mullo_epu64(b, avx2::set1(N_inv))};
    const __m256i qN1{avx2::mulhi_epu64(q, Nvec)};
    return _mm256_sub_epi64(Nvec, qN1);
  }

  static constexpr std::uint64_t precompute(const std::uint64_t b) {
    return b * N_inv;
  }

  [[gnu::always_inline]] static inline __m256i
  precompute(const __m256i b) noexcept {
    return avx2::mullo_epu64(b, avx2::set1(N_inv));
  }

  [[gnu::always_inline]] static inline __m256i
  multiply_lazy(const __m256i a, const __m256i b, const __m256i bp) noexcept {
    const __m256i Nvec{avx2::set1(N)};
    const __m256i q{avx2::mullo_epu64(a, bp)};
    const __m256i ab1{avx2::mulhi_epu64(a, b)};
    const __m256i qN1{avx2::mulhi_epu64(q, Nvec)};
    return _mm256_add_epi64(_mm256_sub_epi64(ab1, qN1), Nvec);
  }

  template <bool do_correction = true>
  static __m256i multiply(const __m256i a, const __m256i b) noexcept {
    return multiply(a, b, precompute(b));
  }

  static __m256i multiply(const __m256i a, const __m256i b,
                          const __m256i bp) noexcept {
    return multiply_lazy(a, b, bp);
  }

  [[gnu::always_inline]] static inline __m256i
  multiply_normalize(const __m256i a, const __m256i b,
                     const __m256i bp) noexcept {
    return avx2::lazy::reduce_modulus<modulus_type>(multiply_lazy(a, b, bp));
  }

  [[gnu::always_inline]] static inline __m256i
  multiply_normalize(const __m256i a, const __m256i b) noexcept {
    return multiply_normalize(a, b, precompute(b));
  }

  [[gnu::always_inline]] static inline void
  butterfly_forward(__m256i &x0, __m256i &x1) noexcept {
    avx2::lazy::butterfly_forward<LazyPAdic64AVX2>(x0, x1);
  }

  [[gnu::always_inline]] static inline void
  butterfly_forward(__m256i &x0, __m256i &x1, const __m256i w,
                    const __m256i wp) noexcept {
    avx2::lazy::butterfly_forward<LazyPAdic64AVX2>(x0, x1, w, wp);
  }

  [[gnu::always_inline]] static inline void
  butterfly_forward(__m256i &x0, __m256i &x1, const __m256i w0,
                    const __m256i w0p, const __m256i w1,
                    const __m256i w1p) noexcept {
    avx2::lazy::butterfly_forward<LazyPAdic64AVX2>(x0, x1, w0, w0p, w1, w1p);
  }

  [[gnu::always_inline]] static inline void
  butterfly_inverse(__m256i &x0, __m256i &x1) noexcept {
    avx2::lazy::butterfly_inverse<LazyPAdic64AVX2>(x0, x1);
  }

  [[gnu::always_inline]] static inline void
  butterfly_inverse(__m256i &x0, __m256i &x1, const __m256i w,
                    const __m256i wp) noexcept {
    avx2::lazy::butterfly_inverse<LazyPAdic64AVX2>(x0, x1, w, wp);
  }
};

} // namespace sventt

#endif /* SVENTT_MODMUL_AVX2_LAZY_P_ADIC_64_HPP_INCLUDED */

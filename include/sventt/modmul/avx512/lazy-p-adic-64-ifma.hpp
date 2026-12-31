// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2026 Yukimasa Sugizaki

#ifndef SVENTT_MODMUL_AVX512_LAZY_P_ADIC_64_IFMA_HPP_INCLUDED
#define SVENTT_MODMUL_AVX512_LAZY_P_ADIC_64_IFMA_HPP_INCLUDED

#include <cstdint>

#include <immintrin.h>

#include "sventt/common/avx512-ifma.hpp"
#include "sventt/modmul/avx512/lazy-common-ifma.hpp"
#include "sventt/modmul/avx512/lazy-common.hpp"
#include "sventt/modmul/avx512/p-adic-64-ifma.hpp"
#include "sventt/options.hpp"

namespace sventt {

struct LazyPAdic64AVX512IFMA : option::LazyModmulMixin {
  template <auto Options = OptionSet{}> class Layer {
    static_assert(
        validate_options_v<Options, LazyPAdic64AVX512IFMA::option_keys>,
        "invalid option passed to LazyPAdic64AVX512IFMA");

  public:
    using modulus_type = option_type_t<Options, option_key::ModulusType>;
    static constexpr std::uint64_t bound{
        option_value_or<Options, option_key::LazyBound,
                        avx512::lazy_ifma::get_bound<modulus_type>()>};
    static_assert(bound >= 1 &&
                      (bound == 1 || static_cast<unsigned __int128>(2) * bound *
                                             modulus_type::get_modulus() <=
                                         avx512::ifma_modulus_limit),
                  "Lazy IFMA bound must fit the 52-bit operand range");
    static constexpr bool is_lazy = true;

  private:
    static constexpr std::uint64_t N{modulus_type::get_modulus()};

    static_assert(
        avx512::lazy_ifma::supports_modulus<modulus_type>(),
        "Lazy AVX-512 IFMA modmul requires an odd modulus below 2^52");

  public:
    static constexpr std::uint64_t get_bound(void) { return bound; }

    static constexpr std::uint64_t to_montgomery(const std::uint64_t b) {
      return PAdic64AVX512IFMA<modulus_type>::to_montgomery(b);
    }

    static constexpr std::uint64_t from_montgomery(const std::uint64_t b) {
      return PAdic64AVX512IFMA<modulus_type>::from_montgomery(b);
    }

    static __m512i to_montgomery(const __m512i b) noexcept {
      return PAdic64AVX512IFMA<modulus_type>::to_montgomery(b);
    }

    static __m512i from_montgomery(const __m512i b) noexcept {
      return PAdic64AVX512IFMA<modulus_type>::from_montgomery(b);
    }

    static constexpr std::uint64_t precompute(const std::uint64_t b) noexcept {
      return PAdic64AVX512IFMA<modulus_type>::precompute(b);
    }

    static __m512i precompute(const __m512i b) noexcept {
      return PAdic64AVX512IFMA<modulus_type>::precompute(b);
    }

    static constexpr std::uint64_t
    reconstruct(const std::uint64_t bp) noexcept {
      return PAdic64AVX512IFMA<modulus_type>::reconstruct(bp);
    }

    static __m512i reconstruct(const __m512i bp) noexcept {
      return PAdic64AVX512IFMA<modulus_type>::reconstruct(bp);
    }

    [[gnu::always_inline]] static inline __m512i
    multiply_lazy(const __m512i a, const __m512i b, const __m512i bp) noexcept {
      __m512i reduced_a{a};
      if constexpr (!avx512::lazy_ifma::inputs_fit_ifma<modulus_type>(bound)) {
        const __m512i Nvec{avx512::set1(N)};
        reduced_a = _mm512_min_epu64(a, _mm512_sub_epi64(a, Nvec));
      }
      return PAdic64AVX512IFMA<modulus_type>::multiply_lazy(reduced_a, b, bp);
    }

    template <PrecomputeMode = PrecomputeMode::exact>
    static __m512i multiply(const __m512i a, const __m512i b) noexcept {
      return multiply(a, b, precompute(b));
    }

    static __m512i multiply(const __m512i a, const __m512i b,
                            const __m512i bp) noexcept {
      return multiply_lazy(a, b, bp);
    }

    [[gnu::always_inline]] static inline __m512i
    multiply_normalize(const __m512i a, const __m512i b,
                       const __m512i bp) noexcept {
      return avx512::lazy::reduce_modulus<modulus_type>(
          multiply_lazy(a, b, bp));
    }

    [[gnu::always_inline]] static inline __m512i
    multiply_normalize(const __m512i a, const __m512i b) noexcept {
      return multiply_normalize(a, b, precompute(b));
    }

    [[gnu::always_inline]] static inline void
    butterfly_forward(__m512i &x0, __m512i &x1) noexcept {
      avx512::lazy::butterfly_forward<Layer>(x0, x1);
    }

    [[gnu::always_inline]] static inline void
    butterfly_forward(__m512i &x0, __m512i &x1, const __m512i w,
                      const __m512i wp) noexcept {
      avx512::lazy::butterfly_forward<Layer>(x0, x1, w, wp);
    }

    [[gnu::always_inline]] static inline void
    butterfly_forward(__m512i &x0, __m512i &x1, const __m512i w0,
                      const __m512i w0p, const __m512i w1,
                      const __m512i w1p) noexcept {
      avx512::lazy::butterfly_forward<Layer>(x0, x1, w0, w0p, w1, w1p);
    }

    [[gnu::always_inline]] static inline void
    butterfly_inverse(__m512i &x0, __m512i &x1) noexcept {
      avx512::lazy::butterfly_inverse<Layer>(x0, x1);
    }

    [[gnu::always_inline]] static inline void
    butterfly_inverse(__m512i &x0, __m512i &x1, const __m512i w,
                      const __m512i wp) noexcept {
      avx512::lazy::butterfly_inverse<Layer>(x0, x1, w, wp);
    }
  };
};

} // namespace sventt

#endif /* SVENTT_MODMUL_AVX512_LAZY_P_ADIC_64_IFMA_HPP_INCLUDED */

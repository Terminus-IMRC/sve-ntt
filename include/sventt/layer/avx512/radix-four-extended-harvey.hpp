// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2025 Yukimasa Sugizaki

#ifndef SVENTT_LAYER_AVX512_RADIX_FOUR_EXTENDED_HARVEY_HPP_INCLUDED
#define SVENTT_LAYER_AVX512_RADIX_FOUR_EXTENDED_HARVEY_HPP_INCLUDED

#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include <immintrin.h>

#include "sventt/common/avx512.hpp"
#include "sventt/options.hpp"

namespace sventt {

/*
 * Radix-four layer using redundant representatives in [0, 2N). Forward and
 * inverse butterflies combine two products before one quotient estimate.
 * Every layer emits [0, 2N); the final forward layer and the final inverse
 * layer reduce their outputs into [0, N).
 */
struct RadixFourExtendedHarveyAVX512 : option::ExtendedHarveyMixin {
  template <auto Options = OptionSet{}> class Layer {
    static_assert(
        validate_options_v<Options, RadixFourExtendedHarveyAVX512::option_keys>,
        "invalid option passed to RadixFourExtendedHarveyAVX512");

  public:
    using modmul_type = option_type_t<Options, option_key::ModularMultiplier>;
    using modulus_type = typename modmul_type::modulus_type;
    static constexpr std::uint64_t m{
        option_value<Options, option_key::TransformLength>};
    static constexpr std::uint64_t n{
        option_value<Options, option_key::StageLength>};
    static constexpr std::uint64_t inverse_factor{
        option_value_or<Options, option_key::InverseFactor, UINT64_C(1)>};

  private:
    static constexpr std::uint64_t cntd{avx512::cntd};
    static constexpr std::uint64_t N{modulus_type::get_modulus()};
    static constexpr std::uint64_t radix{4};
    static constexpr bool needs_scaling{n == radix && inverse_factor != 1};

    struct twiddle_pair {
      __m512i w, wp;
    };

    template <class vector_type>
    static void push_scalar_twiddle(vector_type &aux, const std::uint64_t w) {
      aux.push_back(w);
      aux.push_back(modmul_type::precompute(w));
    }

    static twiddle_pair load_scalar_twiddle(const std::byte *&aux) {
      twiddle_pair twiddle;
      twiddle.w =
          avx512::set1(pointer_utility::get_and_advance<std::uint64_t>(aux));
      twiddle.wp =
          avx512::set1(pointer_utility::get_and_advance<std::uint64_t>(aux));
      return twiddle;
    }

    static void radix4_forward(__m512i &q0, __m512i &q1, __m512i &q2,
                               __m512i &q3, const twiddle_pair *const w) {
      const __m512i sum_even{modmul_type::add_mod_2N(q0, q2)};
      const __m512i sum_odd{modmul_type::add_mod_2N(q1, q3)};
      const __m512i difference_even{modmul_type::subtract_mod_2N(q0, q2)};
      const __m512i difference_odd{modmul_type::subtract_mod_2N(q1, q3)};

      const __m512i r0{modmul_type::add_mod_2N(sum_even, sum_odd)};
      const __m512i r1{modmul_type::multiply(
          modmul_type::subtract_mod_2N(sum_even, sum_odd), w[0].w, w[0].wp)};
      const __m512i r2{modmul_type::multiply_extended(
          difference_even, difference_odd, w[1].w, w[1].wp, w[2].w, w[2].wp)};
      const __m512i r3{modmul_type::multiply_extended(
          difference_even, difference_odd, w[3].w, w[3].wp, w[4].w, w[4].wp)};

      q0 = r0;
      q1 = r1;
      q2 = r2;
      q3 = r3;
    }

    template <bool do_scale>
    static void radix4_inverse(__m512i &q0, __m512i &q1, __m512i &q2,
                               __m512i &q3, const twiddle_pair *const w,
                               const twiddle_pair &scale) {
      __m512i base{q0};
      if constexpr (do_scale) {
        base = modmul_type::multiply(q0, scale.w, scale.wp);
      }

      const __m512i term1{modmul_type::multiply(q1, w[0].w, w[0].wp)};
      const __m512i term2{modmul_type::multiply_extended(
          q2, q3, w[1].w, w[1].wp, w[3].w, w[3].wp)};
      const __m512i term3{modmul_type::multiply_extended(
          q2, q3, w[2].w, w[2].wp, w[4].w, w[4].wp)};

      const __m512i sum{modmul_type::add_mod_2N(base, term1)};
      const __m512i difference{modmul_type::subtract_mod_2N(base, term1)};

      q0 = modmul_type::add_mod_2N(sum, term2);
      q1 = modmul_type::add_mod_2N(difference, term3);
      q2 = modmul_type::subtract_mod_2N(sum, term2);
      q3 = modmul_type::subtract_mod_2N(difference, term3);
    }

    template <class vector_type>
    static void push_forward_block(vector_type &aux,
                                   std::uint64_t *const omega_i,
                                   const std::uint64_t omega_n,
                                   const std::uint64_t omega_n2,
                                   const std::uint64_t omega_n3,
                                   const std::uint64_t omega_n4) {
      constexpr std::uint64_t block{cntd};
      std::uint64_t w[5][block];
      for (std::uint64_t lane{}; lane < block; ++lane) {
        w[0][lane] = omega_i[1];
        w[1][lane] = omega_i[0];
        w[2][lane] = modulus_type::multiply(omega_i[0], omega_n4);
        w[3][lane] = omega_i[2];
        w[4][lane] = N - modulus_type::multiply(omega_i[2], omega_n4);
        omega_i[0] = modulus_type::multiply(omega_i[0], omega_n);
        omega_i[1] = modulus_type::multiply(omega_i[1], omega_n2);
        omega_i[2] = modulus_type::multiply(omega_i[2], omega_n3);
      }
      for (std::uint64_t seq{}; seq < 5; ++seq) {
        for (std::uint64_t lane{}; lane < block; ++lane) {
          aux.push_back(w[seq][lane]);
        }
        for (std::uint64_t lane{}; lane < block; ++lane) {
          aux.push_back(modmul_type::precompute(w[seq][lane]));
        }
      }
    }

    template <class vector_type>
    static void push_inverse_block(vector_type &aux,
                                   std::uint64_t *const omega_i,
                                   const std::uint64_t omega_n,
                                   const std::uint64_t omega_n2,
                                   const std::uint64_t omega_n3,
                                   const std::uint64_t omega_n4,
                                   const std::uint64_t scale) {
      constexpr std::uint64_t block{cntd};
      std::uint64_t w[5][block];
      for (std::uint64_t lane{}; lane < block; ++lane) {
        w[0][lane] = omega_i[1];
        w[1][lane] = omega_i[0];
        w[2][lane] = modulus_type::multiply(omega_i[0], omega_n4);
        w[3][lane] = omega_i[2];
        w[4][lane] = N - modulus_type::multiply(omega_i[2], omega_n4);
        for (std::uint64_t seq{}; seq < 5; ++seq) {
          w[seq][lane] = modulus_type::multiply(w[seq][lane], scale);
        }
        omega_i[0] = modulus_type::multiply(omega_i[0], omega_n);
        omega_i[1] = modulus_type::multiply(omega_i[1], omega_n2);
        omega_i[2] = modulus_type::multiply(omega_i[2], omega_n3);
      }
      for (std::uint64_t seq{}; seq < 5; ++seq) {
        for (std::uint64_t lane{}; lane < block; ++lane) {
          aux.push_back(w[seq][lane]);
        }
        for (std::uint64_t lane{}; lane < block; ++lane) {
          aux.push_back(modmul_type::precompute(w[seq][lane]));
        }
      }
    }

    static void load_vector_twiddles(const std::uint64_t *&p,
                                     twiddle_pair *const w) {
      for (std::uint64_t seq{}; seq < 5; ++seq) {
        w[seq].w = avx512::load(&p[0]);
        p += cntd;
        w[seq].wp = avx512::load(&p[0]);
        p += cntd;
      }
    }

    static void load_zipped_twiddles(const std::byte *&aux,
                                     twiddle_pair *const w) {
      for (std::uint64_t seq{}; seq < 5; ++seq) {
        const __m512i packed{
            avx512::load(reinterpret_cast<const std::uint64_t *>(aux))};
        aux += cntd * sizeof(std::uint64_t);
        w[seq].w = avx512::zip1(packed, packed);
        w[seq].wp = avx512::zip2(packed, packed);
      }
    }

  public:
    static constexpr std::uint64_t get_radix(void) { return radix; }

    static constexpr std::uint64_t get_m(void) { return m; }

    static constexpr std::uint64_t get_n(void) { return n; }

    static_assert(n >= radix);
    static_assert(inverse_factor == 1 || n == radix,
                  "Multiplying by inverse factor in intermediate layer is not "
                  "supported");

    template <class vector_type> static void prepare_forward(vector_type &aux) {
      const std::uint64_t omega_n{modulus_type::get_root_forward(n)};
      const std::uint64_t omega_n2{modulus_type::multiply(omega_n, omega_n)};
      const std::uint64_t omega_n3{modulus_type::multiply(omega_n2, omega_n)};
      const std::uint64_t omega_n4{modulus_type::get_root_forward(4)};

      if constexpr (n / 4 >= cntd) {
        std::uint64_t omega_i[3]{1, 1, 1};
        for (std::uint64_t i{}; i < n / 4; i += cntd) {
          push_forward_block(aux, omega_i, omega_n, omega_n2, omega_n3,
                             omega_n4);
        }
      } else if constexpr (n == radix) {
        if (m < cntd * 4) {
          throw std::invalid_argument{"AVX-512 vector length is too large"};
        }
        const std::uint64_t w[5]{1, 1, omega_n4, 1, N - omega_n4};
        for (std::uint64_t seq{}; seq < 5; ++seq) {
          push_scalar_twiddle(aux, w[seq]);
        }
      } else if constexpr (n == 16 && cntd == 8) {
        if (m < cntd * 4) {
          throw std::invalid_argument{"AVX-512 vector length is too large"};
        }
        const std::uint64_t omega_n_1{modulus_type::get_root_forward(16)};
        const std::uint64_t omega_n_2{
            modulus_type::multiply(omega_n_1, omega_n_1)};
        const std::uint64_t omega_n_3{
            modulus_type::multiply(omega_n_2, omega_n_1)};
        std::uint64_t omega_i[3]{1, 1, 1};
        std::uint64_t w[5][4];
        for (std::uint64_t i{}; i < 4; ++i) {
          w[0][i] = omega_i[1];
          w[1][i] = omega_i[0];
          w[2][i] = modulus_type::multiply(omega_i[0], omega_n4);
          w[3][i] = omega_i[2];
          w[4][i] = N - modulus_type::multiply(omega_i[2], omega_n4);
          omega_i[0] = modulus_type::multiply(omega_i[0], omega_n_1);
          omega_i[1] = modulus_type::multiply(omega_i[1], omega_n_2);
          omega_i[2] = modulus_type::multiply(omega_i[2], omega_n_3);
        }
        for (std::uint64_t seq{}; seq < 5; ++seq) {
          for (std::uint64_t i{}; i < 4; ++i) {
            aux.push_back(w[seq][i]);
          }
          for (std::uint64_t i{}; i < 4; ++i) {
            aux.push_back(modmul_type::precompute(w[seq][i]));
          }
        }
      } else {
        throw std::invalid_argument{"Unsupported AVX-512 vector length"};
      }
    }

    static void compute_forward(std::uint64_t *const dst,
                                const std::uint64_t *const src,
                                const std::byte *&aux_arg) {
      if constexpr (n / 4 >= cntd) {
        const std::uint64_t *const aux_table{
            reinterpret_cast<const std::uint64_t *>(aux_arg)};
        for (std::uint64_t j{}; j < m; j += n) {
          const std::uint64_t *p{aux_table};
          for (std::uint64_t i{}; i < n / 4; i += cntd) {
            twiddle_pair w[5];
            load_vector_twiddles(p, w);

            __m512i x0{avx512::load(&src[i + j + n / 4 * 0])};
            __m512i x1{avx512::load(&src[i + j + n / 4 * 1])};
            __m512i x2{avx512::load(&src[i + j + n / 4 * 2])};
            __m512i x3{avx512::load(&src[i + j + n / 4 * 3])};

            radix4_forward(x0, x1, x2, x3, w);

            avx512::store(&dst[i + j + n / 4 * 0], x0);
            avx512::store(&dst[i + j + n / 4 * 1], x1);
            avx512::store(&dst[i + j + n / 4 * 2], x2);
            avx512::store(&dst[i + j + n / 4 * 3], x3);
          }
        }
        aux_arg = reinterpret_cast<const std::byte *>(&aux_table[(n / 4) * 10]);
      } else if constexpr (n == radix) {
        twiddle_pair w[5];
        for (std::uint64_t seq{}; seq < 5; ++seq) {
          w[seq] = load_scalar_twiddle(aux_arg);
        }

        for (std::uint64_t j{}; j < m; j += cntd * 4) {
          __m512i x0, x1, x2, x3;
          avx512::load_and_deinterleave<1>(x0, x1, x2, x3, &src[j]);

          radix4_forward(x0, x1, x2, x3, w);

          x0 = modmul_type::reduce_mod_N(x0);
          x1 = modmul_type::reduce_mod_N(x1);
          x2 = modmul_type::reduce_mod_N(x2);
          x3 = modmul_type::reduce_mod_N(x3);

          avx512::interleave_and_store<2>(&dst[j], x0, x1, x2, x3);
        }
      } else if constexpr (n == 16 && cntd == 8) {
        twiddle_pair w[5];
        load_zipped_twiddles(aux_arg, w);

        for (std::uint64_t j{}; j < m; j += cntd * 4) {
          __m512i x0{avx512::load(&src[j + cntd * 0])};
          __m512i x1{avx512::load(&src[j + cntd * 1])};
          __m512i x2{avx512::load(&src[j + cntd * 2])};
          __m512i x3{avx512::load(&src[j + cntd * 3])};

          __m512i y0{avx512::zip1(x0, x2)};
          __m512i y1{avx512::zip1(x1, x3)};
          __m512i y2{avx512::zip2(x0, x2)};
          __m512i y3{avx512::zip2(x1, x3)};

          radix4_forward(y0, y2, y1, y3, w);

          x0 = avx512::uzp1(y0, y2);
          x1 = avx512::uzp1(y1, y3);
          x2 = avx512::uzp2(y0, y2);
          x3 = avx512::uzp2(y1, y3);

          avx512::store(&dst[j + cntd * 0], x0);
          avx512::store(&dst[j + cntd * 1], x1);
          avx512::store(&dst[j + cntd * 2], x2);
          avx512::store(&dst[j + cntd * 3], x3);
        }
      } else {
        throw std::invalid_argument{"Unsupported AVX-512 vector length"};
      }
    }

    static void compute_forward(std::uint64_t *const dst,
                                const std::byte *&aux) {
      compute_forward(dst, dst, aux);
    }

    template <class vector_type> static void prepare_inverse(vector_type &aux) {
      std::uint64_t scale{1};
      if constexpr (needs_scaling) {
        scale = modulus_type::invert(inverse_factor);
        push_scalar_twiddle(aux, scale);
      }

      const std::uint64_t omega_n{modulus_type::get_root_inverse(n)};
      const std::uint64_t omega_n2{modulus_type::multiply(omega_n, omega_n)};
      const std::uint64_t omega_n3{modulus_type::multiply(omega_n2, omega_n)};
      const std::uint64_t omega_n4{modulus_type::get_root_inverse(4)};

      if constexpr (n / 4 >= cntd) {
        std::uint64_t omega_i[3]{1, 1, 1};
        for (std::uint64_t i{}; i < n / 4; i += cntd) {
          push_inverse_block(aux, omega_i, omega_n, omega_n2, omega_n3,
                             omega_n4, scale);
        }
      } else if constexpr (n == radix) {
        if (m < cntd * 4) {
          throw std::invalid_argument{"AVX-512 vector length is too large"};
        }
        std::uint64_t w[5]{1, 1, omega_n4, 1, N - omega_n4};
        if constexpr (needs_scaling) {
          for (std::uint64_t &value : w) {
            value = modulus_type::multiply(value, scale);
          }
        }
        for (std::uint64_t seq{}; seq < 5; ++seq) {
          push_scalar_twiddle(aux, w[seq]);
        }
      } else if constexpr (n == 16 && cntd == 8) {
        if (m < cntd * 4) {
          throw std::invalid_argument{"AVX-512 vector length is too large"};
        }
        const std::uint64_t omega_n_1{modulus_type::get_root_inverse(16)};
        const std::uint64_t omega_n_2{
            modulus_type::multiply(omega_n_1, omega_n_1)};
        const std::uint64_t omega_n_3{
            modulus_type::multiply(omega_n_2, omega_n_1)};
        std::uint64_t omega_i[3]{1, 1, 1};
        std::uint64_t w[5][4];
        for (std::uint64_t i{}; i < 4; ++i) {
          w[0][i] = omega_i[1];
          w[1][i] = omega_i[0];
          w[2][i] = modulus_type::multiply(omega_i[0], omega_n4);
          w[3][i] = omega_i[2];
          w[4][i] = N - modulus_type::multiply(omega_i[2], omega_n4);
          omega_i[0] = modulus_type::multiply(omega_i[0], omega_n_1);
          omega_i[1] = modulus_type::multiply(omega_i[1], omega_n_2);
          omega_i[2] = modulus_type::multiply(omega_i[2], omega_n_3);
        }
        for (std::uint64_t seq{}; seq < 5; ++seq) {
          for (std::uint64_t i{}; i < 4; ++i) {
            aux.push_back(w[seq][i]);
          }
          for (std::uint64_t i{}; i < 4; ++i) {
            aux.push_back(modmul_type::precompute(w[seq][i]));
          }
        }
      } else {
        throw std::invalid_argument{"Unsupported AVX-512 vector length"};
      }
    }

    static void compute_inverse(std::uint64_t *const dst,
                                const std::uint64_t *const src,
                                const std::byte *&aux_arg) {
      if constexpr (n / 4 >= cntd) {
        const std::uint64_t *const aux_table{
            reinterpret_cast<const std::uint64_t *>(aux_arg)};
        twiddle_pair scale{_mm512_setzero_si512(), _mm512_setzero_si512()};

        for (std::uint64_t j{}; j < m; j += n) {
          const std::uint64_t *p{aux_table};
          for (std::uint64_t i{}; i < n / 4; i += cntd) {
            twiddle_pair w[5];
            load_vector_twiddles(p, w);

            __m512i x0{avx512::load(&src[i + j + n / 4 * 0])};
            __m512i x1{avx512::load(&src[i + j + n / 4 * 1])};
            __m512i x2{avx512::load(&src[i + j + n / 4 * 2])};
            __m512i x3{avx512::load(&src[i + j + n / 4 * 3])};

            radix4_inverse<false>(x0, x1, x2, x3, w, scale);

            if constexpr (n == m) {
              x0 = modmul_type::reduce_mod_N(x0);
              x1 = modmul_type::reduce_mod_N(x1);
              x2 = modmul_type::reduce_mod_N(x2);
              x3 = modmul_type::reduce_mod_N(x3);
            }

            avx512::store(&dst[i + j + n / 4 * 0], x0);
            avx512::store(&dst[i + j + n / 4 * 1], x1);
            avx512::store(&dst[i + j + n / 4 * 2], x2);
            avx512::store(&dst[i + j + n / 4 * 3], x3);
          }
        }
        aux_arg = reinterpret_cast<const std::byte *>(&aux_table[(n / 4) * 10]);
      } else if constexpr (n == radix) {
        twiddle_pair scale{_mm512_setzero_si512(), _mm512_setzero_si512()};
        if constexpr (needs_scaling) {
          scale = load_scalar_twiddle(aux_arg);
        }
        twiddle_pair w[5];
        for (std::uint64_t seq{}; seq < 5; ++seq) {
          w[seq] = load_scalar_twiddle(aux_arg);
        }

        for (std::uint64_t j{}; j < m; j += cntd * 4) {
          __m512i x0, x1, x2, x3;
          avx512::load_and_deinterleave<1>(x0, x1, x2, x3, &src[j]);

          radix4_inverse<needs_scaling>(x0, x1, x2, x3, w, scale);

          if constexpr (n == m) {
            x0 = modmul_type::reduce_mod_N(x0);
            x1 = modmul_type::reduce_mod_N(x1);
            x2 = modmul_type::reduce_mod_N(x2);
            x3 = modmul_type::reduce_mod_N(x3);
          }

          avx512::interleave_and_store<2>(&dst[j], x0, x1, x2, x3);
        }
      } else if constexpr (n == 16 && cntd == 8) {
        twiddle_pair scale{_mm512_setzero_si512(), _mm512_setzero_si512()};
        twiddle_pair w[5];
        load_zipped_twiddles(aux_arg, w);

        for (std::uint64_t j{}; j < m; j += cntd * 4) {
          __m512i x0{avx512::load(&src[j + cntd * 0])};
          __m512i x1{avx512::load(&src[j + cntd * 1])};
          __m512i x2{avx512::load(&src[j + cntd * 2])};
          __m512i x3{avx512::load(&src[j + cntd * 3])};

          __m512i y0{avx512::zip1(x0, x2)};
          __m512i y1{avx512::zip1(x1, x3)};
          __m512i y2{avx512::zip2(x0, x2)};
          __m512i y3{avx512::zip2(x1, x3)};

          radix4_inverse<false>(y0, y2, y1, y3, w, scale);

          x0 = avx512::uzp1(y0, y2);
          x1 = avx512::uzp1(y1, y3);
          x2 = avx512::uzp2(y0, y2);
          x3 = avx512::uzp2(y1, y3);

          if constexpr (n == m) {
            x0 = modmul_type::reduce_mod_N(x0);
            x1 = modmul_type::reduce_mod_N(x1);
            x2 = modmul_type::reduce_mod_N(x2);
            x3 = modmul_type::reduce_mod_N(x3);
          }

          avx512::store(&dst[j + cntd * 0], x0);
          avx512::store(&dst[j + cntd * 1], x1);
          avx512::store(&dst[j + cntd * 2], x2);
          avx512::store(&dst[j + cntd * 3], x3);
        }
      } else {
        throw std::invalid_argument{"Unsupported AVX-512 vector length"};
      }
    }

    static void compute_inverse(std::uint64_t *const dst,
                                const std::byte *&aux) {
      compute_inverse(dst, dst, aux);
    }
  };
};

} // namespace sventt

#endif /* SVENTT_LAYER_AVX512_RADIX_FOUR_EXTENDED_HARVEY_HPP_INCLUDED */

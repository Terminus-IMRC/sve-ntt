// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2025 Yukimasa Sugizaki

#ifndef SVENTT_LAYER_SVE_RADIX_FOUR_EXTENDED_HARVEY_HPP_INCLUDED
#define SVENTT_LAYER_SVE_RADIX_FOUR_EXTENDED_HARVEY_HPP_INCLUDED

#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include <arm_sve.h>

#include "sventt/common/sve.hpp"
#include "sventt/options.hpp"
#include "sventt/transposition/sve/common.hpp"

namespace sventt {

/*
 * Radix-four layer using redundant representatives in [0, 2N). Forward and
 * inverse butterflies combine two products before one quotient estimate.
 * Every layer emits [0, 2N); the final forward layer and the final inverse
 * layer reduce their outputs into [0, N).
 */
struct RadixFourExtendedHarveySVE : option::ExtendedHarveyMixin {
  template <auto Options = OptionSet{}> class Layer {
    static_assert(
        validate_options_v<Options, RadixFourExtendedHarveySVE::option_keys>,
        "invalid option passed to RadixFourExtendedHarveySVE");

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
    static constexpr std::uint64_t cntd{sventt::cntd};
    static constexpr std::uint64_t N{modulus_type::get_modulus()};
    static constexpr std::uint64_t radix{4};
    static constexpr bool needs_scaling{n == radix && inverse_factor != 1};

    template <class vector_type>
    static void push_scalar_twiddle(vector_type &aux, const std::uint64_t w) {
      aux.push_back(w);
      aux.push_back(modmul_type::precompute(w));
    }

    static void load_scalar_twiddle(const std::byte *&aux, svuint64_t &w,
                                    svuint64_t &wp) {
      w = svdup_u64(pointer_utility::get_and_advance<std::uint64_t>(aux));
      wp = svdup_u64(pointer_utility::get_and_advance<std::uint64_t>(aux));
    }

    static void load_vector_twiddle(const std::uint64_t *&p, svuint64_t &w,
                                    svuint64_t &wp) {
      const svbool_t ptrue{svptrue_b8()};
      w = svld1(ptrue, &p[0]);
      wp = svld1(ptrue, &p[cntd]);
      p += cntd * 2;
    }

    static void load_zipped_twiddle(const std::byte *&aux, svuint64_t &w,
                                    svuint64_t &wp) {
      const svbool_t ptrue{svptrue_b8()};
      const svuint64_t packed{
          svld1(ptrue, reinterpret_cast<const std::uint64_t *>(aux))};
      aux += cntd * sizeof(std::uint64_t);
      w = svzip1(packed, packed);
      wp = svzip2(packed, packed);
    }

    static void radix4_forward(svuint64_t &q0, svuint64_t &q1, svuint64_t &q2,
                               svuint64_t &q3, const svuint64_t w0,
                               const svuint64_t wp0, const svuint64_t w1,
                               const svuint64_t wp1, const svuint64_t w2,
                               const svuint64_t wp2, const svuint64_t w3,
                               const svuint64_t wp3, const svuint64_t w4,
                               const svuint64_t wp4) {
      const svuint64_t sum_even{modmul_type::add_mod_2N(q0, q2)};
      const svuint64_t sum_odd{modmul_type::add_mod_2N(q1, q3)};
      const svuint64_t difference_even{modmul_type::subtract_mod_2N(q0, q2)};
      const svuint64_t difference_odd{modmul_type::subtract_mod_2N(q1, q3)};

      const svuint64_t r0{modmul_type::add_mod_2N(sum_even, sum_odd)};
      const svuint64_t r1{modmul_type::multiply(
          modmul_type::subtract_mod_2N(sum_even, sum_odd), w0, wp0)};
      const svuint64_t r2{modmul_type::multiply_extended(
          difference_even, difference_odd, w1, wp1, w2, wp2)};
      const svuint64_t r3{modmul_type::multiply_extended(
          difference_even, difference_odd, w3, wp3, w4, wp4)};

      q0 = r0;
      q1 = r1;
      q2 = r2;
      q3 = r3;
    }

    template <bool do_scale>
    static void radix4_inverse(svuint64_t &q0, svuint64_t &q1, svuint64_t &q2,
                               svuint64_t &q3, const svuint64_t w0,
                               const svuint64_t wp0, const svuint64_t w1,
                               const svuint64_t wp1, const svuint64_t w2,
                               const svuint64_t wp2, const svuint64_t w3,
                               const svuint64_t wp3, const svuint64_t w4,
                               const svuint64_t wp4, const svuint64_t scale_w,
                               const svuint64_t scale_wp) {
      svuint64_t base{q0};
      if constexpr (do_scale) {
        base = modmul_type::multiply(q0, scale_w, scale_wp);
      }

      const svuint64_t term1{modmul_type::multiply(q1, w0, wp0)};
      const svuint64_t term2{
          modmul_type::multiply_extended(q2, q3, w1, wp1, w3, wp3)};
      const svuint64_t term3{
          modmul_type::multiply_extended(q2, q3, w2, wp2, w4, wp4)};

      const svuint64_t sum{modmul_type::add_mod_2N(base, term1)};
      const svuint64_t difference{modmul_type::subtract_mod_2N(base, term1)};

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
          throw std::invalid_argument{"SVE vector length is too large"};
        }
        const std::uint64_t w[5]{1, 1, omega_n4, 1, N - omega_n4};
        for (std::uint64_t seq{}; seq < 5; ++seq) {
          push_scalar_twiddle(aux, w[seq]);
        }
      } else if constexpr (n == 16 && cntd == 8) {
        if (m < cntd * 4) {
          throw std::invalid_argument{"SVE vector length is too large"};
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
        throw std::invalid_argument{"Unsupported SVE vector length"};
      }
    }

    static void compute_forward(std::uint64_t *const dst,
                                const std::uint64_t *const src,
                                const std::byte *&aux_arg) {
      if constexpr (n / 4 >= cntd) {
        const std::uint64_t *const aux_table{
            reinterpret_cast<const std::uint64_t *>(aux_arg)};
        const svbool_t ptrue{svptrue_b8()};
        for (std::uint64_t j{}; j < m; j += n) {
          const std::uint64_t *p{aux_table};
          for (std::uint64_t i{}; i < n / 4; i += cntd) {
            svuint64_t w0, wp0, w1, wp1, w2, wp2, w3, wp3, w4, wp4;
            load_vector_twiddle(p, w0, wp0);
            load_vector_twiddle(p, w1, wp1);
            load_vector_twiddle(p, w2, wp2);
            load_vector_twiddle(p, w3, wp3);
            load_vector_twiddle(p, w4, wp4);

            svuint64_t x0{svld1(ptrue, &src[i + j + n / 4 * 0])};
            svuint64_t x1{svld1(ptrue, &src[i + j + n / 4 * 1])};
            svuint64_t x2{svld1(ptrue, &src[i + j + n / 4 * 2])};
            svuint64_t x3{svld1(ptrue, &src[i + j + n / 4 * 3])};

            radix4_forward(x0, x1, x2, x3, w0, wp0, w1, wp1, w2, wp2, w3, wp3,
                           w4, wp4);

            svst1(ptrue, &dst[i + j + n / 4 * 0], x0);
            svst1(ptrue, &dst[i + j + n / 4 * 1], x1);
            svst1(ptrue, &dst[i + j + n / 4 * 2], x2);
            svst1(ptrue, &dst[i + j + n / 4 * 3], x3);
          }
        }
        aux_arg = reinterpret_cast<const std::byte *>(&aux_table[(n / 4) * 10]);
      } else if constexpr (n == radix) {
        svuint64_t w0, wp0, w1, wp1, w2, wp2, w3, wp3, w4, wp4;
        load_scalar_twiddle(aux_arg, w0, wp0);
        load_scalar_twiddle(aux_arg, w1, wp1);
        load_scalar_twiddle(aux_arg, w2, wp2);
        load_scalar_twiddle(aux_arg, w3, wp3);
        load_scalar_twiddle(aux_arg, w4, wp4);

        for (std::uint64_t j{}; j < m; j += cntd * 4) {
          svuint64_t x0, x1, x2, x3;
          load_and_deinterleave<1>(x0, x1, x2, x3, &src[j]);

          radix4_forward(x0, x1, x2, x3, w0, wp0, w1, wp1, w2, wp2, w3, wp3, w4,
                         wp4);

          x0 = modmul_type::reduce_mod_N(x0);
          x1 = modmul_type::reduce_mod_N(x1);
          x2 = modmul_type::reduce_mod_N(x2);
          x3 = modmul_type::reduce_mod_N(x3);

          interleave_and_store<2>(&dst[j], x0, x1, x2, x3);
        }
      } else if constexpr (n == 16 && cntd == 8) {
        svuint64_t w0, wp0, w1, wp1, w2, wp2, w3, wp3, w4, wp4;
        load_zipped_twiddle(aux_arg, w0, wp0);
        load_zipped_twiddle(aux_arg, w1, wp1);
        load_zipped_twiddle(aux_arg, w2, wp2);
        load_zipped_twiddle(aux_arg, w3, wp3);
        load_zipped_twiddle(aux_arg, w4, wp4);
        const svbool_t ptrue{svptrue_b8()};

        for (std::uint64_t j{}; j < m; j += cntd * 4) {
          svuint64_t x0{svld1(ptrue, &src[j + cntd * 0])};
          svuint64_t x1{svld1(ptrue, &src[j + cntd * 1])};
          svuint64_t x2{svld1(ptrue, &src[j + cntd * 2])};
          svuint64_t x3{svld1(ptrue, &src[j + cntd * 3])};

          svuint64_t y0{svzip1(x0, x2)};
          svuint64_t y1{svzip1(x1, x3)};
          svuint64_t y2{svzip2(x0, x2)};
          svuint64_t y3{svzip2(x1, x3)};

          radix4_forward(y0, y2, y1, y3, w0, wp0, w1, wp1, w2, wp2, w3, wp3, w4,
                         wp4);

          x0 = svuzp1(y0, y2);
          x1 = svuzp1(y1, y3);
          x2 = svuzp2(y0, y2);
          x3 = svuzp2(y1, y3);

          svst1(ptrue, &dst[j + cntd * 0], x0);
          svst1(ptrue, &dst[j + cntd * 1], x1);
          svst1(ptrue, &dst[j + cntd * 2], x2);
          svst1(ptrue, &dst[j + cntd * 3], x3);
        }
      } else {
        throw std::invalid_argument{"Unsupported SVE vector length"};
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
          throw std::invalid_argument{"SVE vector length is too large"};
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
          throw std::invalid_argument{"SVE vector length is too large"};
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
        throw std::invalid_argument{"Unsupported SVE vector length"};
      }
    }

    static void compute_inverse(std::uint64_t *const dst,
                                const std::uint64_t *const src,
                                const std::byte *&aux_arg) {
      if constexpr (n / 4 >= cntd) {
        const std::uint64_t *const aux_table{
            reinterpret_cast<const std::uint64_t *>(aux_arg)};
        const svbool_t ptrue{svptrue_b8()};
        const svuint64_t zero{svdup_u64(0)};

        for (std::uint64_t j{}; j < m; j += n) {
          const std::uint64_t *p{aux_table};
          for (std::uint64_t i{}; i < n / 4; i += cntd) {
            svuint64_t w0, wp0, w1, wp1, w2, wp2, w3, wp3, w4, wp4;
            load_vector_twiddle(p, w0, wp0);
            load_vector_twiddle(p, w1, wp1);
            load_vector_twiddle(p, w2, wp2);
            load_vector_twiddle(p, w3, wp3);
            load_vector_twiddle(p, w4, wp4);

            svuint64_t x0{svld1(ptrue, &src[i + j + n / 4 * 0])};
            svuint64_t x1{svld1(ptrue, &src[i + j + n / 4 * 1])};
            svuint64_t x2{svld1(ptrue, &src[i + j + n / 4 * 2])};
            svuint64_t x3{svld1(ptrue, &src[i + j + n / 4 * 3])};

            radix4_inverse<false>(x0, x1, x2, x3, w0, wp0, w1, wp1, w2, wp2, w3,
                                  wp3, w4, wp4, zero, zero);

            if constexpr (n == m) {
              x0 = modmul_type::reduce_mod_N(x0);
              x1 = modmul_type::reduce_mod_N(x1);
              x2 = modmul_type::reduce_mod_N(x2);
              x3 = modmul_type::reduce_mod_N(x3);
            }

            svst1(ptrue, &dst[i + j + n / 4 * 0], x0);
            svst1(ptrue, &dst[i + j + n / 4 * 1], x1);
            svst1(ptrue, &dst[i + j + n / 4 * 2], x2);
            svst1(ptrue, &dst[i + j + n / 4 * 3], x3);
          }
        }
        aux_arg = reinterpret_cast<const std::byte *>(&aux_table[(n / 4) * 10]);
      } else if constexpr (n == radix) {
        svuint64_t scale_w{svdup_u64(0)}, scale_wp{svdup_u64(0)};
        if constexpr (needs_scaling) {
          load_scalar_twiddle(aux_arg, scale_w, scale_wp);
        }
        svuint64_t w0, wp0, w1, wp1, w2, wp2, w3, wp3, w4, wp4;
        load_scalar_twiddle(aux_arg, w0, wp0);
        load_scalar_twiddle(aux_arg, w1, wp1);
        load_scalar_twiddle(aux_arg, w2, wp2);
        load_scalar_twiddle(aux_arg, w3, wp3);
        load_scalar_twiddle(aux_arg, w4, wp4);

        for (std::uint64_t j{}; j < m; j += cntd * 4) {
          svuint64_t x0, x1, x2, x3;
          load_and_deinterleave<1>(x0, x1, x2, x3, &src[j]);

          radix4_inverse<needs_scaling>(x0, x1, x2, x3, w0, wp0, w1, wp1, w2,
                                        wp2, w3, wp3, w4, wp4, scale_w,
                                        scale_wp);

          if constexpr (n == m) {
            x0 = modmul_type::reduce_mod_N(x0);
            x1 = modmul_type::reduce_mod_N(x1);
            x2 = modmul_type::reduce_mod_N(x2);
            x3 = modmul_type::reduce_mod_N(x3);
          }

          interleave_and_store<2>(&dst[j], x0, x1, x2, x3);
        }
      } else if constexpr (n == 16 && cntd == 8) {
        const svuint64_t zero{svdup_u64(0)};
        svuint64_t w0, wp0, w1, wp1, w2, wp2, w3, wp3, w4, wp4;
        load_zipped_twiddle(aux_arg, w0, wp0);
        load_zipped_twiddle(aux_arg, w1, wp1);
        load_zipped_twiddle(aux_arg, w2, wp2);
        load_zipped_twiddle(aux_arg, w3, wp3);
        load_zipped_twiddle(aux_arg, w4, wp4);
        const svbool_t ptrue{svptrue_b8()};

        for (std::uint64_t j{}; j < m; j += cntd * 4) {
          svuint64_t x0{svld1(ptrue, &src[j + cntd * 0])};
          svuint64_t x1{svld1(ptrue, &src[j + cntd * 1])};
          svuint64_t x2{svld1(ptrue, &src[j + cntd * 2])};
          svuint64_t x3{svld1(ptrue, &src[j + cntd * 3])};

          svuint64_t y0{svzip1(x0, x2)};
          svuint64_t y1{svzip1(x1, x3)};
          svuint64_t y2{svzip2(x0, x2)};
          svuint64_t y3{svzip2(x1, x3)};

          radix4_inverse<false>(y0, y2, y1, y3, w0, wp0, w1, wp1, w2, wp2, w3,
                                wp3, w4, wp4, zero, zero);

          x0 = svuzp1(y0, y2);
          x1 = svuzp1(y1, y3);
          x2 = svuzp2(y0, y2);
          x3 = svuzp2(y1, y3);

          if constexpr (n == m) {
            x0 = modmul_type::reduce_mod_N(x0);
            x1 = modmul_type::reduce_mod_N(x1);
            x2 = modmul_type::reduce_mod_N(x2);
            x3 = modmul_type::reduce_mod_N(x3);
          }

          svst1(ptrue, &dst[j + cntd * 0], x0);
          svst1(ptrue, &dst[j + cntd * 1], x1);
          svst1(ptrue, &dst[j + cntd * 2], x2);
          svst1(ptrue, &dst[j + cntd * 3], x3);
        }
      } else {
        throw std::invalid_argument{"Unsupported SVE vector length"};
      }
    }

    static void compute_inverse(std::uint64_t *const dst,
                                const std::byte *&aux) {
      compute_inverse(dst, dst, aux);
    }
  };
};

} // namespace sventt

#endif /* SVENTT_LAYER_SVE_RADIX_FOUR_EXTENDED_HARVEY_HPP_INCLUDED */

// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2025 Yukimasa Sugizaki

#ifndef SVENTT_LAYER_SVE_RADIX_EIGHT_EXTENDED_HARVEY_HPP_INCLUDED
#define SVENTT_LAYER_SVE_RADIX_EIGHT_EXTENDED_HARVEY_HPP_INCLUDED

#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include <arm_sve.h>

#include "sventt/common/sve.hpp"
#include "sventt/options.hpp"
#include "sventt/transposition/sve/common.hpp"

namespace sventt {

/*
 * Radix-eight layer using redundant representatives in [0, 2N). It consists
 * of two radix-four extended Harvey butterflies followed by one lazy
 * Gentleman-Sande butterfly. Every layer emits [0, 2N); the final forward
 * layer and the final inverse layer reduce their outputs into [0, N).
 */
struct RadixEightExtendedHarveySVE : option::ExtendedHarveyMixin {
  template <auto Options = OptionSet{}> class Layer {
    static_assert(
        validate_options_v<Options, RadixEightExtendedHarveySVE::option_keys>,
        "invalid option passed to RadixEightExtendedHarveySVE");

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
    static constexpr std::uint64_t radix{8};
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

    static void stage3_forward(svuint64_t &even, svuint64_t &odd,
                               const svuint64_t w, const svuint64_t wp) {
      const svuint64_t sum{modmul_type::add_mod_2N(even, odd)};
      const svuint64_t difference{modmul_type::multiply(
          modmul_type::subtract_mod_2N(even, odd), w, wp)};
      even = sum;
      odd = difference;
    }

    static void stage3_inverse(svuint64_t &even, svuint64_t &odd,
                               const svuint64_t w, const svuint64_t wp) {
      const svuint64_t product{modmul_type::multiply(odd, w, wp)};
      const svuint64_t sum{modmul_type::add_mod_2N(even, product)};
      const svuint64_t difference{modmul_type::subtract_mod_2N(even, product)};
      even = sum;
      odd = difference;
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

      q0 = modmul_type::add_mod_2N(sum_even, sum_odd);
      q1 = modmul_type::multiply(
          modmul_type::subtract_mod_2N(sum_even, sum_odd), w0, wp0);
      q2 = modmul_type::multiply_extended(difference_even, difference_odd, w1,
                                          wp1, w2, wp2);
      q3 = modmul_type::multiply_extended(difference_even, difference_odd, w3,
                                          wp3, w4, wp4);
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

    static void compute_forward_twiddles(
        std::uint64_t *const dst, const std::uint64_t *const src,
        const std::uint64_t i, const std::uint64_t j, const svuint64_t w0,
        const svuint64_t wp0, const svuint64_t w1, const svuint64_t wp1,
        const svuint64_t w2, const svuint64_t wp2, const svuint64_t w3,
        const svuint64_t wp3, const svuint64_t w4, const svuint64_t wp4,
        const svuint64_t w5, const svuint64_t wp5, const svuint64_t w6,
        const svuint64_t wp6, const svuint64_t w7, const svuint64_t wp7,
        const svuint64_t w8, const svuint64_t wp8, const svuint64_t w9,
        const svuint64_t wp9, const svuint64_t w10, const svuint64_t wp10) {
      const svbool_t ptrue{svptrue_b8()};

      svuint64_t x0{svld1(ptrue, &src[i + j + n / 8 * 0])};
      svuint64_t x1{svld1(ptrue, &src[i + j + n / 8 * 1])};
      svuint64_t x2{svld1(ptrue, &src[i + j + n / 8 * 2])};
      svuint64_t x3{svld1(ptrue, &src[i + j + n / 8 * 3])};
      svuint64_t x4{svld1(ptrue, &src[i + j + n / 8 * 4])};
      svuint64_t x5{svld1(ptrue, &src[i + j + n / 8 * 5])};
      svuint64_t x6{svld1(ptrue, &src[i + j + n / 8 * 6])};
      svuint64_t x7{svld1(ptrue, &src[i + j + n / 8 * 7])};

      radix4_forward(x0, x2, x4, x6, w0, wp0, w1, wp1, w2, wp2, w3, wp3, w4,
                     wp4);
      radix4_forward(x1, x3, x5, x7, w5, wp5, w6, wp6, w7, wp7, w8, wp8, w9,
                     wp9);

      stage3_forward(x0, x1, w10, wp10);
      stage3_forward(x2, x3, w10, wp10);
      stage3_forward(x4, x5, w10, wp10);
      stage3_forward(x6, x7, w10, wp10);

      svst1(ptrue, &dst[i + j + n / 8 * 0], x0);
      svst1(ptrue, &dst[i + j + n / 8 * 1], x1);
      svst1(ptrue, &dst[i + j + n / 8 * 2], x2);
      svst1(ptrue, &dst[i + j + n / 8 * 3], x3);
      svst1(ptrue, &dst[i + j + n / 8 * 4], x4);
      svst1(ptrue, &dst[i + j + n / 8 * 5], x5);
      svst1(ptrue, &dst[i + j + n / 8 * 6], x6);
      svst1(ptrue, &dst[i + j + n / 8 * 7], x7);
    }

    static void compute_inverse_twiddles(
        std::uint64_t *const dst, const std::uint64_t *const src,
        const std::uint64_t i, const std::uint64_t j, const svuint64_t w0,
        const svuint64_t wp0, const svuint64_t w1, const svuint64_t wp1,
        const svuint64_t w2, const svuint64_t wp2, const svuint64_t w3,
        const svuint64_t wp3, const svuint64_t w4, const svuint64_t wp4,
        const svuint64_t w5, const svuint64_t wp5, const svuint64_t w6,
        const svuint64_t wp6, const svuint64_t w7, const svuint64_t wp7,
        const svuint64_t w8, const svuint64_t wp8, const svuint64_t w9,
        const svuint64_t wp9, const svuint64_t w10, const svuint64_t wp10,
        const svuint64_t scale_w, const svuint64_t scale_wp) {
      const svbool_t ptrue{svptrue_b8()};

      svuint64_t x0{svld1(ptrue, &src[i + j + n / 8 * 0])};
      svuint64_t x1{svld1(ptrue, &src[i + j + n / 8 * 1])};
      svuint64_t x2{svld1(ptrue, &src[i + j + n / 8 * 2])};
      svuint64_t x3{svld1(ptrue, &src[i + j + n / 8 * 3])};
      svuint64_t x4{svld1(ptrue, &src[i + j + n / 8 * 4])};
      svuint64_t x5{svld1(ptrue, &src[i + j + n / 8 * 5])};
      svuint64_t x6{svld1(ptrue, &src[i + j + n / 8 * 6])};
      svuint64_t x7{svld1(ptrue, &src[i + j + n / 8 * 7])};

      stage3_inverse(x0, x1, w10, wp10);
      stage3_inverse(x2, x3, w10, wp10);
      stage3_inverse(x4, x5, w10, wp10);
      stage3_inverse(x6, x7, w10, wp10);

      radix4_inverse<false>(x0, x2, x4, x6, w0, wp0, w1, wp1, w2, wp2, w3, wp3,
                            w4, wp4, scale_w, scale_wp);
      radix4_inverse<false>(x1, x3, x5, x7, w5, wp5, w6, wp6, w7, wp7, w8, wp8,
                            w9, wp9, scale_w, scale_wp);

      if constexpr (n == m) {
        x0 = modmul_type::reduce_mod_N(x0);
        x1 = modmul_type::reduce_mod_N(x1);
        x2 = modmul_type::reduce_mod_N(x2);
        x3 = modmul_type::reduce_mod_N(x3);
        x4 = modmul_type::reduce_mod_N(x4);
        x5 = modmul_type::reduce_mod_N(x5);
        x6 = modmul_type::reduce_mod_N(x6);
        x7 = modmul_type::reduce_mod_N(x7);
      }

      svst1(ptrue, &dst[i + j + n / 8 * 0], x0);
      svst1(ptrue, &dst[i + j + n / 8 * 1], x1);
      svst1(ptrue, &dst[i + j + n / 8 * 2], x2);
      svst1(ptrue, &dst[i + j + n / 8 * 3], x3);
      svst1(ptrue, &dst[i + j + n / 8 * 4], x4);
      svst1(ptrue, &dst[i + j + n / 8 * 5], x5);
      svst1(ptrue, &dst[i + j + n / 8 * 6], x6);
      svst1(ptrue, &dst[i + j + n / 8 * 7], x7);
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
      const std::uint64_t omega_n8{modulus_type::get_root_forward(8)};
      const std::uint64_t omega_n8_3{modulus_type::multiply(
          modulus_type::multiply(omega_n8, omega_n8), omega_n8)};
      const std::uint64_t omega_n2_2{
          modulus_type::multiply(omega_n2, omega_n2)};

      if constexpr (n / 8 >= cntd) {
        std::uint64_t omega_i{1}, omega_2i{1}, omega_3i{1}, omega_4i{1};
        for (std::uint64_t i{}; i < n / 8; i += cntd) {
          std::uint64_t w[11][cntd];
          for (std::uint64_t lane{}; lane < cntd; ++lane) {
            w[0][lane] = omega_2i;
            w[1][lane] = omega_i;
            w[2][lane] = modulus_type::multiply(omega_i, omega_n4);
            w[3][lane] = omega_3i;
            w[4][lane] = N - modulus_type::multiply(omega_3i, omega_n4);
            w[5][lane] = modulus_type::multiply(omega_2i, omega_n4);
            w[6][lane] = modulus_type::multiply(omega_i, omega_n8);
            w[7][lane] = modulus_type::multiply(w[6][lane], omega_n4);
            w[8][lane] = modulus_type::multiply(omega_3i, omega_n8_3);
            w[9][lane] = N - modulus_type::multiply(w[8][lane], omega_n4);
            w[10][lane] = omega_4i;
            omega_i = modulus_type::multiply(omega_i, omega_n);
            omega_2i = modulus_type::multiply(omega_2i, omega_n2);
            omega_3i = modulus_type::multiply(omega_3i, omega_n3);
            omega_4i = modulus_type::multiply(omega_4i, omega_n2_2);
          }
          for (std::uint64_t seq{}; seq < 11; ++seq) {
            for (std::uint64_t lane{}; lane < cntd; ++lane) {
              aux.push_back(w[seq][lane]);
            }
            for (std::uint64_t lane{}; lane < cntd; ++lane) {
              aux.push_back(modmul_type::precompute(w[seq][lane]));
            }
          }
        }
      } else if constexpr (n == radix) {
        if (m < cntd * 8) {
          throw std::invalid_argument{"SVE vector length is too large"};
        }
        const std::uint64_t w[11]{
            1,
            1,
            omega_n4,
            1,
            N - omega_n4,
            omega_n4,
            omega_n8,
            modulus_type::multiply(omega_n8, omega_n4),
            omega_n8_3,
            N - modulus_type::multiply(omega_n8_3, omega_n4),
            1,
        };
        for (std::uint64_t seq{}; seq < 11; ++seq) {
          push_scalar_twiddle(aux, w[seq]);
        }
      } else {
        throw std::invalid_argument{"Unsupported SVE vector length"};
      }
    }

    static void compute_forward(std::uint64_t *const dst,
                                const std::uint64_t *const src,
                                const std::byte *&aux_arg) {
      if constexpr (n / 8 >= cntd) {
        const std::uint64_t *const aux_table{
            reinterpret_cast<const std::uint64_t *>(aux_arg)};
        for (std::uint64_t j{}; j < m; j += n) {
          const std::uint64_t *p{aux_table};
          for (std::uint64_t i{}; i < n / 8; i += cntd) {
            svuint64_t w0, wp0, w1, wp1, w2, wp2, w3, wp3, w4, wp4, w5, wp5, w6,
                wp6, w7, wp7, w8, wp8, w9, wp9, w10, wp10;
            load_vector_twiddle(p, w0, wp0);
            load_vector_twiddle(p, w1, wp1);
            load_vector_twiddle(p, w2, wp2);
            load_vector_twiddle(p, w3, wp3);
            load_vector_twiddle(p, w4, wp4);
            load_vector_twiddle(p, w5, wp5);
            load_vector_twiddle(p, w6, wp6);
            load_vector_twiddle(p, w7, wp7);
            load_vector_twiddle(p, w8, wp8);
            load_vector_twiddle(p, w9, wp9);
            load_vector_twiddle(p, w10, wp10);

            compute_forward_twiddles(dst, src, i, j, w0, wp0, w1, wp1, w2, wp2,
                                     w3, wp3, w4, wp4, w5, wp5, w6, wp6, w7,
                                     wp7, w8, wp8, w9, wp9, w10, wp10);
          }
        }
        aux_arg = reinterpret_cast<const std::byte *>(&aux_table[(n / 8) * 22]);
      } else if constexpr (n == radix) {
        svuint64_t w0, wp0, w1, wp1, w2, wp2, w3, wp3, w4, wp4, w5, wp5, w6,
            wp6, w7, wp7, w8, wp8, w9, wp9, w10, wp10;
        load_scalar_twiddle(aux_arg, w0, wp0);
        load_scalar_twiddle(aux_arg, w1, wp1);
        load_scalar_twiddle(aux_arg, w2, wp2);
        load_scalar_twiddle(aux_arg, w3, wp3);
        load_scalar_twiddle(aux_arg, w4, wp4);
        load_scalar_twiddle(aux_arg, w5, wp5);
        load_scalar_twiddle(aux_arg, w6, wp6);
        load_scalar_twiddle(aux_arg, w7, wp7);
        load_scalar_twiddle(aux_arg, w8, wp8);
        load_scalar_twiddle(aux_arg, w9, wp9);
        load_scalar_twiddle(aux_arg, w10, wp10);

        for (std::uint64_t j{}; j < m; j += cntd * 8) {
          svuint64_t x0, x1, x2, x3, x4, x5, x6, x7;
          load_and_deinterleave<2>(x0, x1, x2, x3, x4, x5, x6, x7, &src[j]);

          radix4_forward(x0, x2, x4, x6, w0, wp0, w1, wp1, w2, wp2, w3, wp3, w4,
                         wp4);
          radix4_forward(x1, x3, x5, x7, w5, wp5, w6, wp6, w7, wp7, w8, wp8, w9,
                         wp9);

          stage3_forward(x0, x1, w10, wp10);
          stage3_forward(x2, x3, w10, wp10);
          stage3_forward(x4, x5, w10, wp10);
          stage3_forward(x6, x7, w10, wp10);

          x0 = modmul_type::reduce_mod_N(x0);
          x1 = modmul_type::reduce_mod_N(x1);
          x2 = modmul_type::reduce_mod_N(x2);
          x3 = modmul_type::reduce_mod_N(x3);
          x4 = modmul_type::reduce_mod_N(x4);
          x5 = modmul_type::reduce_mod_N(x5);
          x6 = modmul_type::reduce_mod_N(x6);
          x7 = modmul_type::reduce_mod_N(x7);

          interleave_and_store<3>(&dst[j], x0, x1, x2, x3, x4, x5, x6, x7);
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
      const std::uint64_t omega_n8{modulus_type::get_root_inverse(8)};
      const std::uint64_t omega_n8_3{modulus_type::multiply(
          modulus_type::multiply(omega_n8, omega_n8), omega_n8)};
      const std::uint64_t omega_n2_2{
          modulus_type::multiply(omega_n2, omega_n2)};

      if constexpr (n / 8 >= cntd) {
        std::uint64_t omega_i{1}, omega_2i{1}, omega_3i{1}, omega_4i{1};
        for (std::uint64_t i{}; i < n / 8; i += cntd) {
          std::uint64_t w[11][cntd];
          for (std::uint64_t lane{}; lane < cntd; ++lane) {
            w[0][lane] = omega_2i;
            w[1][lane] = omega_i;
            w[2][lane] = modulus_type::multiply(omega_i, omega_n4);
            w[3][lane] = omega_3i;
            w[4][lane] = N - modulus_type::multiply(omega_3i, omega_n4);
            w[5][lane] = modulus_type::multiply(omega_2i, omega_n4);
            w[6][lane] = modulus_type::multiply(omega_i, omega_n8);
            w[7][lane] = modulus_type::multiply(w[6][lane], omega_n4);
            w[8][lane] = modulus_type::multiply(omega_3i, omega_n8_3);
            w[9][lane] = N - modulus_type::multiply(w[8][lane], omega_n4);
            w[10][lane] = omega_4i;
            omega_i = modulus_type::multiply(omega_i, omega_n);
            omega_2i = modulus_type::multiply(omega_2i, omega_n2);
            omega_3i = modulus_type::multiply(omega_3i, omega_n3);
            omega_4i = modulus_type::multiply(omega_4i, omega_n2_2);
          }
          for (std::uint64_t seq{}; seq < 11; ++seq) {
            for (std::uint64_t lane{}; lane < cntd; ++lane) {
              aux.push_back(w[seq][lane]);
            }
            for (std::uint64_t lane{}; lane < cntd; ++lane) {
              aux.push_back(modmul_type::precompute(w[seq][lane]));
            }
          }
        }
      } else if constexpr (n == radix) {
        if (m < cntd * 8) {
          throw std::invalid_argument{"SVE vector length is too large"};
        }
        std::uint64_t w[11]{
            1,
            1,
            omega_n4,
            1,
            N - omega_n4,
            omega_n4,
            omega_n8,
            modulus_type::multiply(omega_n8, omega_n4),
            omega_n8_3,
            N - modulus_type::multiply(omega_n8_3, omega_n4),
            1,
        };
        if constexpr (needs_scaling) {
          for (std::uint64_t seq{}; seq < 10; ++seq) {
            w[seq] = modulus_type::multiply(w[seq], scale);
          }
        }
        for (std::uint64_t seq{}; seq < 11; ++seq) {
          push_scalar_twiddle(aux, w[seq]);
        }
      } else {
        throw std::invalid_argument{"Unsupported SVE vector length"};
      }
    }

    static void compute_inverse(std::uint64_t *const dst,
                                const std::uint64_t *const src,
                                const std::byte *&aux_arg) {
      if constexpr (n / 8 >= cntd) {
        const std::uint64_t *const aux_table{
            reinterpret_cast<const std::uint64_t *>(aux_arg)};
        const svuint64_t zero{svdup_u64(0)};

        for (std::uint64_t j{}; j < m; j += n) {
          const std::uint64_t *p{aux_table};
          for (std::uint64_t i{}; i < n / 8; i += cntd) {
            svuint64_t w0, wp0, w1, wp1, w2, wp2, w3, wp3, w4, wp4, w5, wp5, w6,
                wp6, w7, wp7, w8, wp8, w9, wp9, w10, wp10;
            load_vector_twiddle(p, w0, wp0);
            load_vector_twiddle(p, w1, wp1);
            load_vector_twiddle(p, w2, wp2);
            load_vector_twiddle(p, w3, wp3);
            load_vector_twiddle(p, w4, wp4);
            load_vector_twiddle(p, w5, wp5);
            load_vector_twiddle(p, w6, wp6);
            load_vector_twiddle(p, w7, wp7);
            load_vector_twiddle(p, w8, wp8);
            load_vector_twiddle(p, w9, wp9);
            load_vector_twiddle(p, w10, wp10);

            compute_inverse_twiddles(
                dst, src, i, j, w0, wp0, w1, wp1, w2, wp2, w3, wp3, w4, wp4, w5,
                wp5, w6, wp6, w7, wp7, w8, wp8, w9, wp9, w10, wp10, zero, zero);
          }
        }
        aux_arg = reinterpret_cast<const std::byte *>(&aux_table[(n / 8) * 22]);
      } else if constexpr (n == radix) {
        svuint64_t scale_w{svdup_u64(0)}, scale_wp{svdup_u64(0)};
        if constexpr (needs_scaling) {
          load_scalar_twiddle(aux_arg, scale_w, scale_wp);
        }
        svuint64_t w0, wp0, w1, wp1, w2, wp2, w3, wp3, w4, wp4, w5, wp5, w6,
            wp6, w7, wp7, w8, wp8, w9, wp9, w10, wp10;
        load_scalar_twiddle(aux_arg, w0, wp0);
        load_scalar_twiddle(aux_arg, w1, wp1);
        load_scalar_twiddle(aux_arg, w2, wp2);
        load_scalar_twiddle(aux_arg, w3, wp3);
        load_scalar_twiddle(aux_arg, w4, wp4);
        load_scalar_twiddle(aux_arg, w5, wp5);
        load_scalar_twiddle(aux_arg, w6, wp6);
        load_scalar_twiddle(aux_arg, w7, wp7);
        load_scalar_twiddle(aux_arg, w8, wp8);
        load_scalar_twiddle(aux_arg, w9, wp9);
        load_scalar_twiddle(aux_arg, w10, wp10);

        for (std::uint64_t j{}; j < m; j += cntd * 8) {
          svuint64_t x0, x1, x2, x3, x4, x5, x6, x7;
          load_and_deinterleave<2>(x0, x1, x2, x3, x4, x5, x6, x7, &src[j]);

          stage3_inverse(x0, x1, w10, wp10);
          stage3_inverse(x2, x3, w10, wp10);
          stage3_inverse(x4, x5, w10, wp10);
          stage3_inverse(x6, x7, w10, wp10);

          radix4_inverse<needs_scaling>(x0, x2, x4, x6, w0, wp0, w1, wp1, w2,
                                        wp2, w3, wp3, w4, wp4, scale_w,
                                        scale_wp);
          radix4_inverse<needs_scaling>(x1, x3, x5, x7, w5, wp5, w6, wp6, w7,
                                        wp7, w8, wp8, w9, wp9, scale_w,
                                        scale_wp);

          if constexpr (n == m) {
            x0 = modmul_type::reduce_mod_N(x0);
            x1 = modmul_type::reduce_mod_N(x1);
            x2 = modmul_type::reduce_mod_N(x2);
            x3 = modmul_type::reduce_mod_N(x3);
            x4 = modmul_type::reduce_mod_N(x4);
            x5 = modmul_type::reduce_mod_N(x5);
            x6 = modmul_type::reduce_mod_N(x6);
            x7 = modmul_type::reduce_mod_N(x7);
          }

          interleave_and_store<3>(&dst[j], x0, x1, x2, x3, x4, x5, x6, x7);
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

#endif /* SVENTT_LAYER_SVE_RADIX_EIGHT_EXTENDED_HARVEY_HPP_INCLUDED */

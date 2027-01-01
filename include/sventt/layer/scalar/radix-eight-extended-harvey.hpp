// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2025 Yukimasa Sugizaki

#ifndef SVENTT_LAYER_SCALAR_RADIX_EIGHT_EXTENDED_HARVEY_HPP_INCLUDED
#define SVENTT_LAYER_SCALAR_RADIX_EIGHT_EXTENDED_HARVEY_HPP_INCLUDED

#include <cstddef>
#include <cstdint>

#include "sventt/options.hpp"
#include "sventt/vector.hpp"

namespace sventt {

/*
 * Radix-eight layer using redundant representatives in [0, 2N). It consists
 * of two radix-four extended Harvey butterflies followed by one lazy
 * Gentleman-Sande butterfly. Every layer emits [0, 2N); the final forward
 * layer and the final inverse layer reduce their outputs into [0, N).
 */
struct RadixEightExtendedHarveyScalar : option::ExtendedHarveyMixin {
  template <auto Options = OptionSet{}> class Layer {
    static_assert(validate_options_v<
                      Options, RadixEightExtendedHarveyScalar::option_keys>,
                  "invalid option passed to RadixEightExtendedHarveyScalar");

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
    static constexpr std::uint64_t N{modulus_type::get_modulus()};
    static constexpr std::uint64_t radix{8};
    static constexpr bool needs_scaling{n == radix && inverse_factor != 1};

    struct twiddle_pair {
      std::uint64_t w, wp;
    };

    template <class vector_type>
    static void push_twiddle(vector_type &aux, const std::uint64_t w) {
      aux.push_back(w);
      aux.push_back(modmul_type::precompute(w));
    }

    static twiddle_pair load_twiddle(const std::byte *&aux) {
      twiddle_pair twiddle;
      twiddle.w = pointer_utility::get_and_advance<std::uint64_t>(aux);
      twiddle.wp = pointer_utility::get_and_advance<std::uint64_t>(aux);
      return twiddle;
    }

    static void radix4_forward(std::uint64_t &q0, std::uint64_t &q1,
                               std::uint64_t &q2, std::uint64_t &q3,
                               const twiddle_pair *const w) {
      const std::uint64_t sum_even{modmul_type::add_mod_2N(q0, q2)};
      const std::uint64_t sum_odd{modmul_type::add_mod_2N(q1, q3)};
      const std::uint64_t difference_even{modmul_type::subtract_mod_2N(q0, q2)};
      const std::uint64_t difference_odd{modmul_type::subtract_mod_2N(q1, q3)};

      q0 = modmul_type::add_mod_2N(sum_even, sum_odd);
      q1 = modmul_type::multiply(
          modmul_type::subtract_mod_2N(sum_even, sum_odd), w[0].w, w[0].wp);
      q2 = modmul_type::multiply_extended(difference_even, difference_odd,
                                          w[1].w, w[1].wp, w[2].w, w[2].wp);
      q3 = modmul_type::multiply_extended(difference_even, difference_odd,
                                          w[3].w, w[3].wp, w[4].w, w[4].wp);
    }

    template <bool do_scale>
    static void radix4_inverse(std::uint64_t &q0, std::uint64_t &q1,
                               std::uint64_t &q2, std::uint64_t &q3,
                               const twiddle_pair *const w,
                               const twiddle_pair &scale) {
      std::uint64_t base{q0};
      if constexpr (do_scale) {
        base = modmul_type::multiply(q0, scale.w, scale.wp);
      }

      const std::uint64_t term1{modmul_type::multiply(q1, w[0].w, w[0].wp)};
      const std::uint64_t term2{modmul_type::multiply_extended(
          q2, q3, w[1].w, w[1].wp, w[3].w, w[3].wp)};
      const std::uint64_t term3{modmul_type::multiply_extended(
          q2, q3, w[2].w, w[2].wp, w[4].w, w[4].wp)};

      const std::uint64_t sum{modmul_type::add_mod_2N(base, term1)};
      const std::uint64_t difference{modmul_type::subtract_mod_2N(base, term1)};

      q0 = modmul_type::add_mod_2N(sum, term2);
      q1 = modmul_type::add_mod_2N(difference, term3);
      q2 = modmul_type::subtract_mod_2N(sum, term2);
      q3 = modmul_type::subtract_mod_2N(difference, term3);
    }

  public:
    static constexpr std::uint64_t get_radix(void) { return radix; }

    static constexpr std::uint64_t get_m(void) { return m; }

    static constexpr std::uint64_t get_n(void) { return n; }

    static_assert(n >= get_radix());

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

      std::uint64_t omega_i{1}, omega_2i{1}, omega_3i{1}, omega_4i{1};
      for (std::uint64_t i{}; i < n / 8; ++i) {
        const std::uint64_t even_w1{omega_2i};
        const std::uint64_t even_w2{omega_i};
        const std::uint64_t even_w3{modulus_type::multiply(omega_i, omega_n4)};
        const std::uint64_t even_w4{omega_3i};
        const std::uint64_t even_w5{N -
                                    modulus_type::multiply(omega_3i, omega_n4)};

        const std::uint64_t odd_w1{modulus_type::multiply(omega_2i, omega_n4)};
        const std::uint64_t odd_w2{modulus_type::multiply(omega_i, omega_n8)};
        const std::uint64_t odd_w3{modulus_type::multiply(odd_w2, omega_n4)};
        const std::uint64_t odd_w4{
            modulus_type::multiply(omega_3i, omega_n8_3)};
        const std::uint64_t odd_w5{N -
                                   modulus_type::multiply(odd_w4, omega_n4)};

        push_twiddle(aux, even_w1);
        push_twiddle(aux, even_w2);
        push_twiddle(aux, even_w3);
        push_twiddle(aux, even_w4);
        push_twiddle(aux, even_w5);
        push_twiddle(aux, odd_w1);
        push_twiddle(aux, odd_w2);
        push_twiddle(aux, odd_w3);
        push_twiddle(aux, odd_w4);
        push_twiddle(aux, odd_w5);
        push_twiddle(aux, omega_4i);

        omega_i = modulus_type::multiply(omega_i, omega_n);
        omega_2i = modulus_type::multiply(omega_2i, omega_n2);
        omega_3i = modulus_type::multiply(omega_3i, omega_n3);
        omega_4i = modulus_type::multiply(omega_4i, omega_n2_2);
      }
    }

    static void compute_forward(std::uint64_t *const dst,
                                const std::uint64_t *const src,
                                const std::byte *&aux) {
      for (std::uint64_t i{}; i < n / 8; ++i) {
        const twiddle_pair w[11]{
            load_twiddle(aux), load_twiddle(aux), load_twiddle(aux),
            load_twiddle(aux), load_twiddle(aux), load_twiddle(aux),
            load_twiddle(aux), load_twiddle(aux), load_twiddle(aux),
            load_twiddle(aux), load_twiddle(aux)};

        for (std::uint64_t j{}; j < m; j += n) {
          std::uint64_t x0{src[i + j + n / 8 * 0]};
          std::uint64_t x1{src[i + j + n / 8 * 1]};
          std::uint64_t x2{src[i + j + n / 8 * 2]};
          std::uint64_t x3{src[i + j + n / 8 * 3]};
          std::uint64_t x4{src[i + j + n / 8 * 4]};
          std::uint64_t x5{src[i + j + n / 8 * 5]};
          std::uint64_t x6{src[i + j + n / 8 * 6]};
          std::uint64_t x7{src[i + j + n / 8 * 7]};

          radix4_forward(x0, x2, x4, x6, &w[0]);
          radix4_forward(x1, x3, x5, x7, &w[5]);

          const auto stage3{[&](std::uint64_t &even, std::uint64_t &odd) {
            const std::uint64_t sum{modmul_type::add_mod_2N(even, odd)};
            const std::uint64_t difference{modmul_type::multiply(
                modmul_type::subtract_mod_2N(even, odd), w[10].w, w[10].wp)};
            even = sum;
            odd = difference;
          }};
          stage3(x0, x1);
          stage3(x2, x3);
          stage3(x4, x5);
          stage3(x6, x7);

          if constexpr (n == radix) {
            x0 = modmul_type::reduce_mod_N(x0);
            x1 = modmul_type::reduce_mod_N(x1);
            x2 = modmul_type::reduce_mod_N(x2);
            x3 = modmul_type::reduce_mod_N(x3);
            x4 = modmul_type::reduce_mod_N(x4);
            x5 = modmul_type::reduce_mod_N(x5);
            x6 = modmul_type::reduce_mod_N(x6);
            x7 = modmul_type::reduce_mod_N(x7);
          }

          dst[i + j + n / 8 * 0] = x0;
          dst[i + j + n / 8 * 1] = x1;
          dst[i + j + n / 8 * 2] = x2;
          dst[i + j + n / 8 * 3] = x3;
          dst[i + j + n / 8 * 4] = x4;
          dst[i + j + n / 8 * 5] = x5;
          dst[i + j + n / 8 * 6] = x6;
          dst[i + j + n / 8 * 7] = x7;
        }
      }
    }

    static void compute_forward(std::uint64_t *const dst,
                                const std::byte *&aux) {
      compute_forward(dst, dst, aux);
    }

    template <class vector_type> static void prepare_inverse(vector_type &aux) {
      if constexpr (n != radix) {
        static_assert(inverse_factor == 1);
      }

      std::uint64_t scale{1};
      if constexpr (needs_scaling) {
        scale = modulus_type::invert(inverse_factor);
        push_twiddle(aux, scale);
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

      std::uint64_t omega_i{1}, omega_2i{1}, omega_3i{1}, omega_4i{1};
      for (std::uint64_t i{}; i < n / 8; ++i) {
        std::uint64_t even_w1{omega_2i};
        std::uint64_t even_w2{omega_i};
        std::uint64_t even_w3{modulus_type::multiply(omega_i, omega_n4)};
        std::uint64_t even_w4{omega_3i};
        std::uint64_t even_w5{N - modulus_type::multiply(omega_3i, omega_n4)};

        std::uint64_t odd_w1{modulus_type::multiply(omega_2i, omega_n4)};
        std::uint64_t odd_w2{modulus_type::multiply(omega_i, omega_n8)};
        std::uint64_t odd_w3{modulus_type::multiply(odd_w2, omega_n4)};
        std::uint64_t odd_w4{modulus_type::multiply(omega_3i, omega_n8_3)};
        std::uint64_t odd_w5{N - modulus_type::multiply(odd_w4, omega_n4)};

        if constexpr (needs_scaling) {
          even_w1 = modulus_type::multiply(even_w1, scale);
          even_w2 = modulus_type::multiply(even_w2, scale);
          even_w3 = modulus_type::multiply(even_w3, scale);
          even_w4 = modulus_type::multiply(even_w4, scale);
          even_w5 = modulus_type::multiply(even_w5, scale);
          odd_w1 = modulus_type::multiply(odd_w1, scale);
          odd_w2 = modulus_type::multiply(odd_w2, scale);
          odd_w3 = modulus_type::multiply(odd_w3, scale);
          odd_w4 = modulus_type::multiply(odd_w4, scale);
          odd_w5 = modulus_type::multiply(odd_w5, scale);
        }

        push_twiddle(aux, even_w1);
        push_twiddle(aux, even_w2);
        push_twiddle(aux, even_w3);
        push_twiddle(aux, even_w4);
        push_twiddle(aux, even_w5);
        push_twiddle(aux, odd_w1);
        push_twiddle(aux, odd_w2);
        push_twiddle(aux, odd_w3);
        push_twiddle(aux, odd_w4);
        push_twiddle(aux, odd_w5);
        push_twiddle(aux, omega_4i);

        omega_i = modulus_type::multiply(omega_i, omega_n);
        omega_2i = modulus_type::multiply(omega_2i, omega_n2);
        omega_3i = modulus_type::multiply(omega_3i, omega_n3);
        omega_4i = modulus_type::multiply(omega_4i, omega_n2_2);
      }
    }

    static void compute_inverse(std::uint64_t *const dst,
                                const std::uint64_t *const src,
                                const std::byte *&aux) {
      twiddle_pair scale{1, modmul_type::precompute(1)};
      if constexpr (needs_scaling) {
        scale = load_twiddle(aux);
      }

      for (std::uint64_t i{}; i < n / 8; ++i) {
        const twiddle_pair w[11]{
            load_twiddle(aux), load_twiddle(aux), load_twiddle(aux),
            load_twiddle(aux), load_twiddle(aux), load_twiddle(aux),
            load_twiddle(aux), load_twiddle(aux), load_twiddle(aux),
            load_twiddle(aux), load_twiddle(aux)};

        for (std::uint64_t j{}; j < m; j += n) {
          std::uint64_t x0{src[i + j + n / 8 * 0]};
          std::uint64_t x1{src[i + j + n / 8 * 1]};
          std::uint64_t x2{src[i + j + n / 8 * 2]};
          std::uint64_t x3{src[i + j + n / 8 * 3]};
          std::uint64_t x4{src[i + j + n / 8 * 4]};
          std::uint64_t x5{src[i + j + n / 8 * 5]};
          std::uint64_t x6{src[i + j + n / 8 * 6]};
          std::uint64_t x7{src[i + j + n / 8 * 7]};

          const auto undo_stage3{[&](std::uint64_t &even, std::uint64_t &odd) {
            const std::uint64_t product{
                modmul_type::multiply(odd, w[10].w, w[10].wp)};
            const std::uint64_t sum{modmul_type::add_mod_2N(even, product)};
            const std::uint64_t difference{
                modmul_type::subtract_mod_2N(even, product)};
            even = sum;
            odd = difference;
          }};
          undo_stage3(x0, x1);
          undo_stage3(x2, x3);
          undo_stage3(x4, x5);
          undo_stage3(x6, x7);

          radix4_inverse<needs_scaling>(x0, x2, x4, x6, &w[0], scale);
          radix4_inverse<needs_scaling>(x1, x3, x5, x7, &w[5], scale);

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

          dst[i + j + n / 8 * 0] = x0;
          dst[i + j + n / 8 * 1] = x1;
          dst[i + j + n / 8 * 2] = x2;
          dst[i + j + n / 8 * 3] = x3;
          dst[i + j + n / 8 * 4] = x4;
          dst[i + j + n / 8 * 5] = x5;
          dst[i + j + n / 8 * 6] = x6;
          dst[i + j + n / 8 * 7] = x7;
        }
      }
    }

    static void compute_inverse(std::uint64_t *const dst,
                                const std::byte *&aux) {
      compute_inverse(dst, dst, aux);
    }
  };
};

} // namespace sventt

#endif /* SVENTT_LAYER_SCALAR_RADIX_EIGHT_EXTENDED_HARVEY_HPP_INCLUDED */

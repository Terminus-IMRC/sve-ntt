// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2025 Yukimasa Sugizaki

#ifndef SVENTT_LAYER_SCALAR_RADIX_FOUR_EXTENDED_HARVEY_HPP_INCLUDED
#define SVENTT_LAYER_SCALAR_RADIX_FOUR_EXTENDED_HARVEY_HPP_INCLUDED

#include <cstddef>
#include <cstdint>

#include "sventt/options.hpp"
#include "sventt/vector.hpp"

namespace sventt {

/*
 * Radix-four layer using redundant representatives in [0, 2N). Forward and
 * inverse butterflies combine two products before one quotient estimate.
 * Every layer emits [0, 2N); the final forward layer and the final inverse
 * layer reduce their outputs into [0, N).
 */
struct RadixFourExtendedHarveyScalar : option::ExtendedHarveyMixin {
  template <auto Options = OptionSet{}> class Layer {
    static_assert(
        validate_options_v<Options, RadixFourExtendedHarveyScalar::option_keys>,
        "invalid option passed to RadixFourExtendedHarveyScalar");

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
    static constexpr std::uint64_t radix{4};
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

      const std::uint64_t r0{modmul_type::add_mod_2N(sum_even, sum_odd)};
      const std::uint64_t r1{modmul_type::multiply(
          modmul_type::subtract_mod_2N(sum_even, sum_odd), w[0].w, w[0].wp)};
      const std::uint64_t r2{modmul_type::multiply_extended(
          difference_even, difference_odd, w[1].w, w[1].wp, w[2].w, w[2].wp)};
      const std::uint64_t r3{modmul_type::multiply_extended(
          difference_even, difference_odd, w[3].w, w[3].wp, w[4].w, w[4].wp)};

      q0 = r0;
      q1 = r1;
      q2 = r2;
      q3 = r3;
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

    static_assert(n >= radix);

    template <class vector_type> static void prepare_forward(vector_type &aux) {
      const std::uint64_t omega_n{modulus_type::get_root_forward(n)};
      const std::uint64_t omega_n2{modulus_type::multiply(omega_n, omega_n)};
      const std::uint64_t omega_n3{modulus_type::multiply(omega_n2, omega_n)};
      const std::uint64_t omega_n4{modulus_type::get_root_forward(4)};

      std::uint64_t omega_i{1}, omega_2i{1}, omega_3i{1};
      for (std::uint64_t i{}; i < n / 4; ++i) {
        const std::uint64_t w1{omega_2i};
        const std::uint64_t w2{omega_i};
        const std::uint64_t w3{modulus_type::multiply(omega_i, omega_n4)};
        const std::uint64_t w4{omega_3i};
        const std::uint64_t w5{N - modulus_type::multiply(omega_3i, omega_n4)};

        push_twiddle(aux, w1);
        push_twiddle(aux, w2);
        push_twiddle(aux, w3);
        push_twiddle(aux, w4);
        push_twiddle(aux, w5);

        omega_i = modulus_type::multiply(omega_i, omega_n);
        omega_2i = modulus_type::multiply(omega_2i, omega_n2);
        omega_3i = modulus_type::multiply(omega_3i, omega_n3);
      }
    }

    static void compute_forward(std::uint64_t *const dst,
                                const std::uint64_t *const src,
                                const std::byte *&aux) {
      for (std::uint64_t i{}; i < n / 4; ++i) {
        const twiddle_pair w[5]{load_twiddle(aux), load_twiddle(aux),
                                load_twiddle(aux), load_twiddle(aux),
                                load_twiddle(aux)};

        for (std::uint64_t j{}; j < m; j += n) {
          std::uint64_t q0{src[i + j + n / 4 * 0]};
          std::uint64_t q1{src[i + j + n / 4 * 1]};
          std::uint64_t q2{src[i + j + n / 4 * 2]};
          std::uint64_t q3{src[i + j + n / 4 * 3]};

          radix4_forward(q0, q1, q2, q3, w);

          if constexpr (n == radix) {
            q0 = modmul_type::reduce_mod_N(q0);
            q1 = modmul_type::reduce_mod_N(q1);
            q2 = modmul_type::reduce_mod_N(q2);
            q3 = modmul_type::reduce_mod_N(q3);
          }

          dst[i + j + n / 4 * 0] = q0;
          dst[i + j + n / 4 * 1] = q1;
          dst[i + j + n / 4 * 2] = q2;
          dst[i + j + n / 4 * 3] = q3;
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

      std::uint64_t omega_i{1}, omega_2i{1}, omega_3i{1};
      for (std::uint64_t i{}; i < n / 4; ++i) {
        std::uint64_t w1{omega_2i};
        std::uint64_t w2{omega_i};
        std::uint64_t w3{modulus_type::multiply(omega_i, omega_n4)};
        std::uint64_t w4{omega_3i};
        std::uint64_t w5{N - modulus_type::multiply(omega_3i, omega_n4)};

        if constexpr (needs_scaling) {
          w1 = modulus_type::multiply(w1, scale);
          w2 = modulus_type::multiply(w2, scale);
          w3 = modulus_type::multiply(w3, scale);
          w4 = modulus_type::multiply(w4, scale);
          w5 = modulus_type::multiply(w5, scale);
        }

        push_twiddle(aux, w1);
        push_twiddle(aux, w2);
        push_twiddle(aux, w3);
        push_twiddle(aux, w4);
        push_twiddle(aux, w5);

        omega_i = modulus_type::multiply(omega_i, omega_n);
        omega_2i = modulus_type::multiply(omega_2i, omega_n2);
        omega_3i = modulus_type::multiply(omega_3i, omega_n3);
      }
    }

    static void compute_inverse(std::uint64_t *const dst,
                                const std::uint64_t *const src,
                                const std::byte *&aux) {
      twiddle_pair scale{1, modmul_type::precompute(1)};
      if constexpr (needs_scaling) {
        scale = load_twiddle(aux);
      }

      for (std::uint64_t i{}; i < n / 4; ++i) {
        const twiddle_pair w[5]{load_twiddle(aux), load_twiddle(aux),
                                load_twiddle(aux), load_twiddle(aux),
                                load_twiddle(aux)};

        for (std::uint64_t j{}; j < m; j += n) {
          std::uint64_t q0{src[i + j + n / 4 * 0]};
          std::uint64_t q1{src[i + j + n / 4 * 1]};
          std::uint64_t q2{src[i + j + n / 4 * 2]};
          std::uint64_t q3{src[i + j + n / 4 * 3]};

          radix4_inverse<needs_scaling>(q0, q1, q2, q3, w, scale);

          if constexpr (n == m) {
            q0 = modmul_type::reduce_mod_N(q0);
            q1 = modmul_type::reduce_mod_N(q1);
            q2 = modmul_type::reduce_mod_N(q2);
            q3 = modmul_type::reduce_mod_N(q3);
          }

          dst[i + j + n / 4 * 0] = q0;
          dst[i + j + n / 4 * 1] = q1;
          dst[i + j + n / 4 * 2] = q2;
          dst[i + j + n / 4 * 3] = q3;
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

#endif /* SVENTT_LAYER_SCALAR_RADIX_FOUR_EXTENDED_HARVEY_HPP_INCLUDED */

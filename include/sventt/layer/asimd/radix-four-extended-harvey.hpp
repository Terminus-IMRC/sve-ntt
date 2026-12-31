// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2025 Yukimasa Sugizaki

#ifndef SVENTT_LAYER_ASIMD_RADIX_FOUR_EXTENDED_HARVEY_HPP_INCLUDED
#define SVENTT_LAYER_ASIMD_RADIX_FOUR_EXTENDED_HARVEY_HPP_INCLUDED

#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include <arm_neon.h>

#include "sventt/common/asimd.hpp"
#include "sventt/options.hpp"

namespace sventt {

/*
 * Radix-four layer using redundant representatives in [0, 2N). Forward and
 * inverse butterflies combine two products before one quotient estimate.
 * Every layer emits [0, 2N); the final forward layer and the final inverse
 * layer reduce their outputs into [0, N).
 */
struct RadixFourExtendedHarveyASIMD : option::ExtendedHarveyMixin {
  template <auto Options = OptionSet{}> class Layer {
    static_assert(
        validate_options_v<Options, RadixFourExtendedHarveyASIMD::option_keys>,
        "invalid option passed to RadixFourExtendedHarveyASIMD");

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
    static constexpr std::uint64_t cntd{asimd::cntd};
    static constexpr std::uint64_t N{modulus_type::get_modulus()};
    static constexpr std::uint64_t radix{4};
    static constexpr bool needs_scaling{n == radix && inverse_factor != 1};

    struct twiddle_pair {
      uint64x2_t w, wp;
    };

    template <class vector_type>
    static void push_scalar_twiddle(vector_type &aux, const std::uint64_t w) {
      aux.push_back(w);
      aux.push_back(modmul_type::precompute(w));
    }

    static twiddle_pair load_scalar_twiddle(const std::byte *&aux) {
      twiddle_pair twiddle;
      twiddle.w =
          asimd::set1(pointer_utility::get_and_advance<std::uint64_t>(aux));
      twiddle.wp =
          asimd::set1(pointer_utility::get_and_advance<std::uint64_t>(aux));
      return twiddle;
    }

    static void radix4_forward(uint64x2_t &q0, uint64x2_t &q1, uint64x2_t &q2,
                               uint64x2_t &q3, const twiddle_pair *const w) {
      const uint64x2_t sum_even{modmul_type::add_mod_2N(q0, q2)};
      const uint64x2_t sum_odd{modmul_type::add_mod_2N(q1, q3)};
      const uint64x2_t difference_even{modmul_type::subtract_mod_2N(q0, q2)};
      const uint64x2_t difference_odd{modmul_type::subtract_mod_2N(q1, q3)};

      const uint64x2_t r0{modmul_type::add_mod_2N(sum_even, sum_odd)};
      const uint64x2_t r1{modmul_type::multiply(
          modmul_type::subtract_mod_2N(sum_even, sum_odd), w[0].w, w[0].wp)};
      const uint64x2_t r2{modmul_type::multiply_extended(
          difference_even, difference_odd, w[1].w, w[1].wp, w[2].w, w[2].wp)};
      const uint64x2_t r3{modmul_type::multiply_extended(
          difference_even, difference_odd, w[3].w, w[3].wp, w[4].w, w[4].wp)};

      q0 = r0;
      q1 = r1;
      q2 = r2;
      q3 = r3;
    }

    template <bool do_scale>
    static void radix4_inverse(uint64x2_t &q0, uint64x2_t &q1, uint64x2_t &q2,
                               uint64x2_t &q3, const twiddle_pair *const w,
                               const twiddle_pair &scale) {
      uint64x2_t base{q0};
      if constexpr (do_scale) {
        base = modmul_type::multiply(q0, scale.w, scale.wp);
      }

      const uint64x2_t term1{modmul_type::multiply(q1, w[0].w, w[0].wp)};
      const uint64x2_t term2{modmul_type::multiply_extended(
          q2, q3, w[1].w, w[1].wp, w[3].w, w[3].wp)};
      const uint64x2_t term3{modmul_type::multiply_extended(
          q2, q3, w[2].w, w[2].wp, w[4].w, w[4].wp)};

      const uint64x2_t sum{modmul_type::add_mod_2N(base, term1)};
      const uint64x2_t difference{modmul_type::subtract_mod_2N(base, term1)};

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

      if constexpr (n / 4 >= cntd) {
        std::uint64_t omega_i{1}, omega_2i{1}, omega_3i{1};
        for (std::uint64_t i{}; i < n / 4; i += cntd) {
          std::uint64_t w[5][cntd];
          for (std::uint64_t lane{}; lane < cntd; ++lane) {
            w[0][lane] = omega_2i;
            w[1][lane] = omega_i;
            w[2][lane] = modulus_type::multiply(omega_i, omega_n4);
            w[3][lane] = omega_3i;
            w[4][lane] = N - modulus_type::multiply(omega_3i, omega_n4);
            omega_i = modulus_type::multiply(omega_i, omega_n);
            omega_2i = modulus_type::multiply(omega_2i, omega_n2);
            omega_3i = modulus_type::multiply(omega_3i, omega_n3);
          }
          for (std::uint64_t seq{}; seq < 5; ++seq) {
            for (std::uint64_t lane{}; lane < cntd; ++lane) {
              aux.push_back(w[seq][lane]);
            }
            for (std::uint64_t lane{}; lane < cntd; ++lane) {
              aux.push_back(modmul_type::precompute(w[seq][lane]));
            }
          }
        }
      } else if constexpr (n == radix) {
        if (m < cntd * 4) {
          throw std::invalid_argument{"ASIMD vector length is too large"};
        }
        const std::uint64_t w[5]{
            1, 1, omega_n4, 1, N - omega_n4,
        };
        for (std::uint64_t seq{}; seq < 5; ++seq) {
          push_scalar_twiddle(aux, w[seq]);
        }
      } else {
        throw std::invalid_argument{"Unsupported ASIMD vector length"};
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
            for (std::uint64_t seq{}; seq < 5; ++seq) {
              w[seq].w = asimd::load(p);
              p += cntd;
              w[seq].wp = asimd::load(p);
              p += cntd;
            }

            uint64x2_t x0{asimd::load(&src[i + j + n / 4 * 0])};
            uint64x2_t x1{asimd::load(&src[i + j + n / 4 * 1])};
            uint64x2_t x2{asimd::load(&src[i + j + n / 4 * 2])};
            uint64x2_t x3{asimd::load(&src[i + j + n / 4 * 3])};

            radix4_forward(x0, x1, x2, x3, w);

            asimd::store(&dst[i + j + n / 4 * 0], x0);
            asimd::store(&dst[i + j + n / 4 * 1], x1);
            asimd::store(&dst[i + j + n / 4 * 2], x2);
            asimd::store(&dst[i + j + n / 4 * 3], x3);
          }
        }
        aux_arg = reinterpret_cast<const std::byte *>(aux_table + (n / 4) * 10);
      } else if constexpr (n == radix) {
        twiddle_pair w[5];
        for (std::uint64_t seq{}; seq < 5; ++seq) {
          w[seq] = load_scalar_twiddle(aux_arg);
        }

        for (std::uint64_t j{}; j < m; j += cntd * 4) {
          uint64x2_t x0, x1, x2, x3;
          asimd::load_and_deinterleave<1>(x0, x1, x2, x3, &src[j]);

          radix4_forward(x0, x1, x2, x3, w);

          x0 = modmul_type::reduce_mod_N(x0);
          x1 = modmul_type::reduce_mod_N(x1);
          x2 = modmul_type::reduce_mod_N(x2);
          x3 = modmul_type::reduce_mod_N(x3);

          asimd::interleave_and_store<2>(&dst[j], x0, x1, x2, x3);
        }
      } else {
        throw std::invalid_argument{"Unsupported ASIMD vector length"};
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
        push_scalar_twiddle(aux, scale);
      }

      const std::uint64_t omega_n{modulus_type::get_root_inverse(n)};
      const std::uint64_t omega_n2{modulus_type::multiply(omega_n, omega_n)};
      const std::uint64_t omega_n3{modulus_type::multiply(omega_n2, omega_n)};
      const std::uint64_t omega_n4{modulus_type::get_root_inverse(4)};

      if constexpr (n / 4 >= cntd) {
        std::uint64_t omega_i{1}, omega_2i{1}, omega_3i{1};
        for (std::uint64_t i{}; i < n / 4; i += cntd) {
          std::uint64_t w[5][cntd];
          for (std::uint64_t lane{}; lane < cntd; ++lane) {
            w[0][lane] = omega_2i;
            w[1][lane] = omega_i;
            w[2][lane] = modulus_type::multiply(omega_i, omega_n4);
            w[3][lane] = omega_3i;
            w[4][lane] = N - modulus_type::multiply(omega_3i, omega_n4);
            omega_i = modulus_type::multiply(omega_i, omega_n);
            omega_2i = modulus_type::multiply(omega_2i, omega_n2);
            omega_3i = modulus_type::multiply(omega_3i, omega_n3);
          }
          for (std::uint64_t seq{}; seq < 5; ++seq) {
            for (std::uint64_t lane{}; lane < cntd; ++lane) {
              aux.push_back(w[seq][lane]);
            }
            for (std::uint64_t lane{}; lane < cntd; ++lane) {
              aux.push_back(modmul_type::precompute(w[seq][lane]));
            }
          }
        }
      } else if constexpr (n == radix) {
        if (m < cntd * 4) {
          throw std::invalid_argument{"ASIMD vector length is too large"};
        }
        std::uint64_t w[5]{
            1, 1, omega_n4, 1, N - omega_n4,
        };
        if constexpr (needs_scaling) {
          for (std::uint64_t &value : w) {
            value = modulus_type::multiply(value, scale);
          }
        }
        for (std::uint64_t seq{}; seq < 5; ++seq) {
          push_scalar_twiddle(aux, w[seq]);
        }
      } else {
        throw std::invalid_argument{"Unsupported ASIMD vector length"};
      }
    }

    static void compute_inverse(std::uint64_t *const dst,
                                const std::uint64_t *const src,
                                const std::byte *&aux_arg) {
      if constexpr (n / 4 >= cntd) {
        const std::uint64_t *const aux_table{
            reinterpret_cast<const std::uint64_t *>(aux_arg)};
        twiddle_pair scale{vdupq_n_u64(0), vdupq_n_u64(0)};

        for (std::uint64_t j{}; j < m; j += n) {
          const std::uint64_t *p{aux_table};
          for (std::uint64_t i{}; i < n / 4; i += cntd) {
            twiddle_pair w[5];
            for (std::uint64_t seq{}; seq < 5; ++seq) {
              w[seq].w = asimd::load(p);
              p += cntd;
              w[seq].wp = asimd::load(p);
              p += cntd;
            }

            uint64x2_t x0{asimd::load(&src[i + j + n / 4 * 0])};
            uint64x2_t x1{asimd::load(&src[i + j + n / 4 * 1])};
            uint64x2_t x2{asimd::load(&src[i + j + n / 4 * 2])};
            uint64x2_t x3{asimd::load(&src[i + j + n / 4 * 3])};

            radix4_inverse<false>(x0, x1, x2, x3, w, scale);

            if constexpr (n == m) {
              x0 = modmul_type::reduce_mod_N(x0);
              x1 = modmul_type::reduce_mod_N(x1);
              x2 = modmul_type::reduce_mod_N(x2);
              x3 = modmul_type::reduce_mod_N(x3);
            }

            asimd::store(&dst[i + j + n / 4 * 0], x0);
            asimd::store(&dst[i + j + n / 4 * 1], x1);
            asimd::store(&dst[i + j + n / 4 * 2], x2);
            asimd::store(&dst[i + j + n / 4 * 3], x3);
          }
        }
        aux_arg = reinterpret_cast<const std::byte *>(aux_table + (n / 4) * 10);
      } else if constexpr (n == radix) {
        twiddle_pair scale{vdupq_n_u64(0), vdupq_n_u64(0)};
        if constexpr (needs_scaling) {
          scale = load_scalar_twiddle(aux_arg);
        }
        twiddle_pair w[5];
        for (std::uint64_t seq{}; seq < 5; ++seq) {
          w[seq] = load_scalar_twiddle(aux_arg);
        }

        for (std::uint64_t j{}; j < m; j += cntd * 4) {
          uint64x2_t x0, x1, x2, x3;
          asimd::load_and_deinterleave<1>(x0, x1, x2, x3, &src[j]);

          radix4_inverse<needs_scaling>(x0, x1, x2, x3, w, scale);

          if constexpr (n == m) {
            x0 = modmul_type::reduce_mod_N(x0);
            x1 = modmul_type::reduce_mod_N(x1);
            x2 = modmul_type::reduce_mod_N(x2);
            x3 = modmul_type::reduce_mod_N(x3);
          }

          asimd::interleave_and_store<2>(&dst[j], x0, x1, x2, x3);
        }
      } else {
        throw std::invalid_argument{"Unsupported ASIMD vector length"};
      }
    }

    static void compute_inverse(std::uint64_t *const dst,
                                const std::byte *&aux) {
      compute_inverse(dst, dst, aux);
    }
  };
};

} // namespace sventt

#endif /* SVENTT_LAYER_ASIMD_RADIX_FOUR_EXTENDED_HARVEY_HPP_INCLUDED */

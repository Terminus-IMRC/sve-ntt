// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2025 Yukimasa Sugizaki

#ifndef SVENTT_MODULUS_HPP_INCLUDED
#define SVENTT_MODULUS_HPP_INCLUDED

#include <bit>
#include <cstdint>
#include <stdexcept>

#include "sventt/options.hpp"

namespace sventt {

/* Note: Assuming the modulus is prime. */
struct Modulus : option::ModulusMixin {

  template <auto Options = OptionSet{}> class Layer {

    static_assert(validate_options_v<Options, Modulus::option_keys>,
                  "invalid option passed to Modulus");

  public:
    static constexpr std::uint64_t modulus{
        option_value<Options, option_key::ModulusValue>};
    static constexpr std::uint64_t generator{
        option_value_or<Options, option_key::Generator, UINT64_C(0)>};

    struct shoup_inverse_type {
      std::uint64_t modulus_inverse_lo, modulus_inverse_hi;
    };

    static constexpr std::uint64_t get_modulus(void) { return modulus; }

    static constexpr std::uint64_t get_generator(void) { return generator; }

    static constexpr shoup_inverse_type get_shoup_inverse(void) {
      const unsigned __int128 modulus_inverse{
          std::has_single_bit(modulus)
              ? (unsigned __int128){1} << (128 - std::countr_zero(modulus))
              : ~(unsigned __int128){} / modulus};
      return {
          .modulus_inverse_lo = static_cast<std::uint64_t>(modulus_inverse),
          .modulus_inverse_hi =
              static_cast<std::uint64_t>(modulus_inverse >> 64),
      };
    }

    static constexpr std::uint64_t get_montgomery_inverse(void) {
      /*
       * A variant of the Newton-Raphson method that reuses the product of the
       * modulus and its inverse, similar to the Goldschmidt division
       * algorithm. It keeps the number of arithmetic operations the same
       * while making pipelining more likely at the cost of increased register
       * usage.
       */
      std::uint64_t num, den, t;
      num = (modulus * 3) ^ 2; /* 5 */
      den = num * modulus;
      t = 2 - den;
      num *= t; /* 10 */
      den *= t;
      t = 2 - den;
      num *= t; /* 20 */
      den *= t;
      t = 2 - den;
      num *= t; /* 40 */
      den *= t;
      t = 2 - den;
      num *= t; /* 64 */
      return num;
    }

    static constexpr std::uint64_t reduce(const std::uint64_t a) {
      return a % modulus;
    }

    static constexpr std::uint64_t negate(const std::uint64_t a) {
      return subtract(0, a);
    }

    static constexpr std::uint64_t add(std::uint64_t a, std::uint64_t b) {
      a = reduce(a);
      b = reduce(b);
      return (a < modulus - b) ? (a + b) : (a + b - modulus);
    }

    static constexpr std::uint64_t subtract(std::uint64_t a, std::uint64_t b) {
      a = reduce(a);
      b = reduce(b);
      return (a >= b) ? (a - b) : (a - b + modulus);
    }

    static constexpr std::uint64_t multiply(const std::uint64_t a,
                                            const std::uint64_t b) {
      return a * static_cast<unsigned __int128>(b) % modulus;
    }

    static constexpr std::uint64_t divide(const std::uint64_t a,
                                          const std::uint64_t b) {
      return multiply(a, invert(b));
    }

    static constexpr std::uint64_t power(std::uint64_t a, std::uint64_t e) {
      std::uint64_t b{1};
      for (; e; e >>= 1) {
        if (e & 1) {
          b = multiply(b, a);
        }
        a = multiply(a, a);
      }
      return b;
    }

    static constexpr std::uint64_t invert(const std::uint64_t a) {
      return power(a, modulus - 2);
    }

    static constexpr std::uint64_t get_root_forward(const std::uint64_t order)
      requires(generator != 0)
    {
      if ((modulus - 1) % order != 0) {
        throw std::invalid_argument{"the field has no such root"};
      }
      return power(generator, (modulus - 1) / order);
    }

    static constexpr std::uint64_t get_root_inverse(const std::uint64_t order)
      requires(generator != 0)
    {
      if ((modulus - 1) % order != 0) {
        throw std::invalid_argument{"the field has no such root"};
      }
      return power(generator,
                   Modulus::Layer<Modulus::ModulusValue<modulus - 1>>::multiply(
                       (modulus - 1) / order, modulus - 2));
    }
  };
};

} // namespace sventt

#endif /* SVENTT_MODULUS_HPP_INCLUDED */

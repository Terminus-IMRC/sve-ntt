// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2026 Yukimasa Sugizaki

#ifndef SVENTT_MODMUL_BINARY64_COMMON_HPP_INCLUDED
#define SVENTT_MODMUL_BINARY64_COMMON_HPP_INCLUDED

#include <bit>
#include <cmath>
#include <cstdint>

/*
 * Binary64 modular multiplication classes implement the implicit
 * round-to-integral variants of unsigned Shoup and Montgomery multiplication
 * from Sugizaki and Takahashi (IEEE TETC 2025).  They require the current
 * floating-point rounding mode to be round-toward-zero (FE_TOWARDZERO), and
 * the translation unit must not be compiled with -ffast-math.
 *
 * Elements in NTT data arrays are stored as the bit patterns of binary64
 * numbers representing canonical residues.  Use to_operand and from_operand
 * to convert between canonical uint64_t residues and the stored
 * representation.
 */

namespace sventt {

namespace binary64 {

inline constexpr std::uint64_t significand_bits{53};
inline constexpr std::uint64_t radix{std::uint64_t{1} << significand_bits};
inline constexpr std::uint64_t radix_mask{radix - 1};
inline constexpr double rounding_constant{0x1p52};

constexpr double integer_to_double(const std::uint64_t x) noexcept {
  if (x == 0) {
    return 0.;
  }
  const unsigned msb{static_cast<unsigned>(std::bit_width(x) - 1)};
  const std::uint64_t significand{x << (52 - msb)};
  const std::uint64_t exponent{static_cast<std::uint64_t>(1023 + msb) << 52};
  const std::uint64_t bits{exponent |
                           (significand & ((UINT64_C(1) << 52) - 1))};
  return std::bit_cast<double>(bits);
}

constexpr std::uint64_t encode_integer(const std::uint64_t x) noexcept {
  return std::bit_cast<std::uint64_t>(integer_to_double(x));
}

constexpr std::uint64_t
double_bits_to_integer(const std::uint64_t bits) noexcept {
  const std::uint64_t exponent{(bits >> 52) & UINT64_C(0x7ff)};
  if (exponent == 0) {
    return 0;
  }
  const std::uint64_t significand{(bits & ((UINT64_C(1) << 52) - 1)) |
                                  (UINT64_C(1) << 52)};
  const int shift{static_cast<int>(exponent) - 1023 - 52};
  if (shift >= 0) {
    return significand << shift;
  }
  return significand >> -shift;
}

inline constexpr std::uint64_t
decode_integer(const std::uint64_t bits) noexcept {
  return double_bits_to_integer(bits);
}

} // namespace binary64

template <class modulus_type_> class UnsignedBinary64ShoupBase {

public:
  using modulus_type = modulus_type_;

  static constexpr std::uint64_t N{modulus_type::get_modulus()};
  static constexpr double N_double{binary64::integer_to_double(N)};

  static_assert(N >= 1);
  static_assert(N <= (UINT64_C(1) << 52));

  static constexpr std::uint64_t to_operand(const std::uint64_t a) noexcept {
    return binary64::encode_integer(a);
  }

  static constexpr std::uint64_t from_operand(const std::uint64_t a) noexcept {
    return binary64::decode_integer(a);
  }

  static constexpr std::uint64_t
  to_multiplicand(const std::uint64_t b) noexcept {
    return binary64::encode_integer(b);
  }

  static constexpr std::uint64_t to_montgomery(const std::uint64_t b) noexcept {
    return binary64::encode_integer(b);
  }

  static constexpr std::uint64_t
  from_montgomery(const std::uint64_t b) noexcept {
    return binary64::decode_integer(b);
  }

  static std::uint64_t precompute(const std::uint64_t b) noexcept {
    const double bd{std::bit_cast<double>(b)};
    return std::bit_cast<std::uint64_t>(bd / N_double);
  }

  static std::uint64_t reconstruct(const std::uint64_t bp) noexcept {
    const double bpd{std::bit_cast<double>(bp)};
    return std::bit_cast<std::uint64_t>(std::floor(bpd * N_double + 0.5));
  }
};

template <class modulus_type_> class UnsignedBinary64MontgomeryBase {

public:
  using modulus_type = modulus_type_;

  static constexpr std::uint64_t N{modulus_type::get_modulus()};
  static constexpr double N_double{binary64::integer_to_double(N)};
  static constexpr std::uint64_t R{binary64::radix};
  static constexpr std::uint64_t R_mask{binary64::radix_mask};
  static constexpr std::uint64_t N_inv{modulus_type::get_montgomery_inverse() &
                                       R_mask};
  static constexpr double N_inv_scaled{binary64::integer_to_double(N_inv) *
                                       0x1p-53};
  static constexpr std::uint64_t R_mod_N{R % N};

  static_assert(N >= 3);
  static_assert(N % 2 == 1);
  static_assert(N <= (UINT64_C(1) << 52) + 1);

  static constexpr std::uint64_t to_operand(const std::uint64_t a) noexcept {
    return binary64::encode_integer(a);
  }

  static constexpr std::uint64_t from_operand(const std::uint64_t a) noexcept {
    return binary64::decode_integer(a);
  }

  static constexpr std::uint64_t to_montgomery(const std::uint64_t b) noexcept {
    return binary64::encode_integer(modulus_type::multiply(b, R_mod_N));
  }

  static constexpr std::uint64_t
  from_montgomery(const std::uint64_t b) noexcept {
    constexpr std::uint64_t R_inv{modulus_type::invert(R_mod_N)};
    return modulus_type::multiply(binary64::decode_integer(b), R_inv);
  }

  static std::uint64_t precompute(const std::uint64_t b) noexcept {
    const double bd{std::bit_cast<double>(b)};
    const double bp1{std::fma(bd, N_inv_scaled, binary64::rounding_constant) -
                     binary64::rounding_constant};
    const double bp0{std::fma(bd, N_inv_scaled, -bp1)};
    return std::bit_cast<std::uint64_t>(bp0);
  }

  static std::uint64_t reconstruct(const std::uint64_t bp) noexcept {
    const double bpd{std::bit_cast<double>(bp)};
    const std::uint64_t numerator{
        static_cast<std::uint64_t>(bpd * static_cast<double>(R))};
    const std::uint64_t b{(numerator * N) & R_mask};
    return binary64::encode_integer(b);
  }
};

} // namespace sventt

#endif /* SVENTT_MODMUL_BINARY64_COMMON_HPP_INCLUDED */

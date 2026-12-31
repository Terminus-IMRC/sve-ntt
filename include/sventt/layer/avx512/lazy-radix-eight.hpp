// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2026 Yukimasa Sugizaki

#ifndef SVENTT_LAYER_AVX512_LAZY_RADIX_EIGHT_HPP_INCLUDED
#define SVENTT_LAYER_AVX512_LAZY_RADIX_EIGHT_HPP_INCLUDED

#include <cstdint>

#include "sventt/layer/avx512/radix-eight.hpp"

namespace sventt {

template <class modmul_type_, std::uint64_t m, std::uint64_t n,
          std::uint64_t inverse_factor = 1, bool store_precomputation = true,
          class column_packing_type = void, class twiddle_packing_type = void>
class LazyRadixEightAVX512Layer
    : public RadixEightAVX512Layer<modmul_type_, m, n, inverse_factor,
                                   store_precomputation, true,
                                   column_packing_type, twiddle_packing_type> {

public:
  using modmul_type = modmul_type_;
  using modulus_type = typename modmul_type::modulus_type;

  static_assert(modmul_type::is_lazy);

  static constexpr std::uint64_t get_bound(void) {
    return modmul_type::get_bound();
  }
};

} // namespace sventt

#endif /* SVENTT_LAYER_AVX512_LAZY_RADIX_EIGHT_HPP_INCLUDED */

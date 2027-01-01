// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2026 Yukimasa Sugizaki

#ifndef SVENTT_LAYER_AVX512_LAZY_RADIX_EIGHT_HPP_INCLUDED
#define SVENTT_LAYER_AVX512_LAZY_RADIX_EIGHT_HPP_INCLUDED

#include <cstdint>

#include "sventt/layer/avx512/radix-eight.hpp"
#include "sventt/options.hpp"

namespace sventt {

struct LazyRadixEightAVX512 : option::AVX512RadixVectorMixin {
  template <auto Options = OptionSet{}>
  class Layer
      : public RadixEightAVX512::Layer<
            filter_options_v<Options, LazyRadixEightAVX512::option_keys>> {
    static_assert(
        validate_options_v<Options, LazyRadixEightAVX512::option_keys>,
        "invalid option passed to LazyRadixEightAVX512");

  public:
    using modmul_type = option_type_t<Options, option_key::ModularMultiplier>;
    using modulus_type = typename modmul_type::modulus_type;

    static constexpr TwiddleTableMode twiddle_mode{
        option_value_or<Options, option_key::TwiddleMode,
                        TwiddleTableMode::full>};

    static_assert(twiddle_mode == TwiddleTableMode::full ||
                      twiddle_mode == TwiddleTableMode::multiplier_only,
                  "Lazy radix layer supports full or multiplier_only "
                  "twiddle mode");
    static_assert(modmul_type::is_lazy);

    static constexpr std::uint64_t get_bound(void) {
      return modmul_type::get_bound();
    }
  };
};

} // namespace sventt

#endif /* SVENTT_LAYER_AVX512_LAZY_RADIX_EIGHT_HPP_INCLUDED */

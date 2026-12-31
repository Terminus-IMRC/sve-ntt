// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2026 Yukimasa Sugizaki

#ifndef SVENTT_LAYER_ASIMD_LAZY_RADIX_EIGHT_HPP_INCLUDED
#define SVENTT_LAYER_ASIMD_LAZY_RADIX_EIGHT_HPP_INCLUDED

#include <cstdint>

#include "sventt/layer/asimd/radix-eight.hpp"
#include "sventt/options.hpp"

namespace sventt {

struct LazyRadixEightASIMD : option::LazyRadixVectorMixin {
  template <auto Options = OptionSet{}>
  class Layer
      : public RadixEightASIMD::Layer<
            filter_options_v<Options, LazyRadixEightASIMD::option_keys>> {
    static_assert(validate_options_v<Options, LazyRadixEightASIMD::option_keys>,
                  "invalid option passed to LazyRadixEightASIMD");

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

#endif /* SVENTT_LAYER_ASIMD_LAZY_RADIX_EIGHT_HPP_INCLUDED */

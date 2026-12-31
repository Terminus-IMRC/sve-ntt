// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2025 Yukimasa Sugizaki

#ifndef SVENTT_LAYER_ASIMD_RADIX_TWO_HPP_INCLUDED
#define SVENTT_LAYER_ASIMD_RADIX_TWO_HPP_INCLUDED

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include <arm_neon.h>

#include "sventt/common/asimd.hpp"
#include "sventt/options.hpp"

namespace sventt {

struct RadixTwoASIMD : option::RadixVectorMixin {
  template <auto Options = OptionSet{}> class Layer {
    static_assert(validate_options_v<Options, RadixTwoASIMD::option_keys>,
                  "invalid option passed to RadixTwoASIMD");

  public:
    using modmul_type = option_type_t<Options, option_key::ModularMultiplier>;
    using modulus_type = typename modmul_type::modulus_type;
    static constexpr std::uint64_t m{
        option_value<Options, option_key::TransformLength>};
    static constexpr std::uint64_t n{
        option_value<Options, option_key::StageLength>};
    static constexpr std::uint64_t inverse_factor{
        option_value_or<Options, option_key::InverseFactor, UINT64_C(1)>};
    static constexpr TwiddleTableMode twiddle_mode{
        option_value_or<Options, option_key::TwiddleMode,
                        TwiddleTableMode::full>};
    static_assert(twiddle_mode == TwiddleTableMode::full ||
                      twiddle_mode == TwiddleTableMode::precomputed_only ||
                      twiddle_mode == TwiddleTableMode::multiplier_only,
                  "Radix layer does not support row_factor twiddle mode");
    static constexpr bool store_precomputation{
        twiddle_mode == TwiddleTableMode::full ||
        twiddle_mode == TwiddleTableMode::precomputed_only};
    static constexpr bool store_multiplier{
        twiddle_mode == TwiddleTableMode::full ||
        twiddle_mode == TwiddleTableMode::multiplier_only};

  private:
    static constexpr std::uint64_t cntd{asimd::cntd};

  public:
    static constexpr std::uint64_t get_radix(void) { return 2; }

    static constexpr std::uint64_t get_m(void) { return m; }

    static constexpr std::uint64_t get_n(void) { return n; }

    static_assert(n >= get_radix());
    static_assert(inverse_factor == 1 || n == get_radix(),
                  "Multiplying by inverse factor in intermediate layer is not "
                  "supported");
    static_assert(store_precomputation || store_multiplier);

    template <class vector_type> static void prepare_forward(vector_type &aux) {
      const auto precompute{
          [&](const std::uint64_t num_elements, std::uint64_t &omega,
              const std::uint64_t factor, const bool precompute_precompute) {
            std::vector<std::uint64_t> v;
            for (std::uint64_t i{}; i < num_elements; ++i) {
              v.push_back(modmul_type::to_montgomery(omega));
              if (store_multiplier || !store_precomputation ||
                  num_elements != cntd) {
                aux.push_back(v.back());
              }
              omega = modulus_type::multiply(omega, factor);
            }
            if (precompute_precompute) {
              for (std::uint64_t i{}; i < num_elements; ++i) {
                aux.push_back(modmul_type::precompute(v.at(i)));
              }
            }
          }};

      if (n / 2 >= cntd) {
        if (!store_precomputation) {
          for (std::uint64_t omega :
               {modulus_type::get_root_forward(n / cntd)}) {
            precompute(1, omega, {}, true);
          }
        }

        const std::uint64_t omega_n{modulus_type::get_root_forward(n)};
        std::uint64_t omega_n_i{1};
        for (std::uint64_t i{}; i < n / 2; i += cntd) {
          if (i == 0 || store_precomputation) {
            precompute(cntd, omega_n_i, omega_n, store_precomputation);
          }
        }
      } else if (n == 2) {
        if (m < cntd * 2) {
          throw std::invalid_argument{"ASIMD vector length is too large"};
        }
      } else {
        throw std::invalid_argument{"Unsupported ASIMD vector length"};
      }
    }

    static void compute_forward(std::uint64_t *const dst,
                                const std::uint64_t *const src,
                                const std::byte *&aux_arg) {
      const std::uint64_t *aux{
          reinterpret_cast<const std::uint64_t *>(aux_arg)};

      const auto load_or_precompute{
          [&](uint64x2_t &w, uint64x2_t &wp, const bool do_initialize,
              const uint64x2_t factor, const uint64x2_t factor_precomp) {
            if constexpr (store_precomputation) {
              if constexpr (store_multiplier) {
                w = asimd::load((aux) + cntd * (0));
                wp = asimd::load((aux) + cntd * (1));
                aux += cntd * 2;
              } else {
                wp = asimd::load(aux);
                aux += cntd;
                w = modmul_type::reconstruct(wp);
              }
            } else {
              if (do_initialize) {
                w = asimd::load((aux) + cntd * (0));
                aux += cntd * 1;
              } else {
                w = modmul_type::multiply_normalize(w, factor, factor_precomp);
              }
              wp = modmul_type::precompute(w);
            }
          }};

      /* If the stride of butterflies is large enough for vector length... */
      if constexpr (n / 2 >= cntd) {
        uint64x2_t omega_n_cntd{}, omega_n_cntd_precomp{};
        if constexpr (!store_precomputation) {
          asimd::broadcast_and_advance(omega_n_cntd, omega_n_cntd_precomp, aux);
        }

        uint64x2_t omega_n_i, omega_n_i_precomp;
        for (std::uint64_t i{}; i < n / 2; i += cntd) {
          load_or_precompute(omega_n_i, omega_n_i_precomp, i == 0, omega_n_cntd,
                             omega_n_cntd_precomp);

          for (std::uint64_t j{}; j < m; j += n) {
            uint64x2_t x0, x1;
            x0 = asimd::load(&src[i + j + n / 2 * 0]);
            x1 = asimd::load(&src[i + j + n / 2 * 1]);

            modmul_type::butterfly_forward(x0, x1, omega_n_i,
                                           omega_n_i_precomp);

            asimd::store(&dst[i + j + n / 2 * 0], x0);
            asimd::store(&dst[i + j + n / 2 * 1], x1);
          }
        }
      } else if constexpr (n == 2) {
        for (std::uint64_t j{}; j < m; j += cntd * 2) {
          uint64x2_t x0, x1;
          asimd::load_and_deinterleave<0>(x0, x1, &src[j]);

          modmul_type::butterfly_forward(x0, x1);

          asimd::interleave_and_store<1>(&dst[j], x0, x1);
        }
      } else {
        throw std::invalid_argument{"Unsupported ASIMD vector length"};
      }

      aux_arg = reinterpret_cast<const std::byte *>(aux);
    }

    static void compute_forward(std::uint64_t *const dst,
                                const std::byte *&aux) {
      compute_forward(dst, dst, aux);
    }

    template <class vector_type> static void prepare_inverse(vector_type &aux) {
      const auto precompute{
          [&](const std::uint64_t num_elements, std::uint64_t &omega,
              const std::uint64_t factor, const bool precompute_precompute) {
            std::vector<std::uint64_t> v;
            for (std::uint64_t i{}; i < num_elements; ++i) {
              v.push_back(modmul_type::to_montgomery(omega));
              if (store_multiplier || !store_precomputation ||
                  num_elements != cntd) {
                aux.push_back(v.back());
              }
              omega = modulus_type::multiply(omega, factor);
            }
            if (precompute_precompute) {
              for (std::uint64_t i{}; i < num_elements; ++i) {
                aux.push_back(modmul_type::precompute(v.at(i)));
              }
            }
          }};

      if (n / 2 >= cntd) {
        if (!store_precomputation) {
          for (std::uint64_t omega : {
                   modulus_type::get_root_inverse(n / cntd),
               }) {
            precompute(1, omega, {}, true);
          }
        }

        const std::uint64_t omega_n{modulus_type::get_root_inverse(n)};
        std::uint64_t omega_n_i{1};
        for (std::uint64_t i{}; i < n / 2; i += cntd) {
          if (i == 0 || store_precomputation) {
            precompute(cntd, omega_n_i, omega_n, store_precomputation);
          }
        }
      } else if (n == 2) {
        if (m < cntd * 2) {
          throw std::invalid_argument{"ASIMD vector length is too large"};
        }
        if constexpr (inverse_factor != 1) {
          std::uint64_t m_inv{modulus_type::invert(inverse_factor)};
          precompute(1, m_inv, {}, true);
        }
      } else {
        throw std::invalid_argument{"Unsupported ASIMD vector length"};
      }
    }

    static void compute_inverse(std::uint64_t *const dst,
                                const std::uint64_t *const src,
                                const std::byte *&aux_arg) {
      const std::uint64_t *aux{
          reinterpret_cast<const std::uint64_t *>(aux_arg)};

      const auto load_or_precompute{
          [&](uint64x2_t &w, uint64x2_t &wp, const bool do_initialize,
              const uint64x2_t factor, const uint64x2_t factor_precomp) {
            if constexpr (store_precomputation) {
              if constexpr (store_multiplier) {
                w = asimd::load((aux) + cntd * (0));
                wp = asimd::load((aux) + cntd * (1));
                aux += cntd * 2;
              } else {
                wp = asimd::load(aux);
                aux += cntd;
                w = modmul_type::reconstruct(wp);
              }
            } else {
              if (do_initialize) {
                w = asimd::load((aux) + cntd * (0));
                aux += cntd * 1;
              } else {
                w = modmul_type::multiply_normalize(w, factor, factor_precomp);
              }
              wp = modmul_type::precompute(w);
            }
          }};

      if constexpr (n / 2 >= cntd) {
        uint64x2_t omega_n_cntd{}, omega_n_cntd_precomp{};
        if constexpr (!store_precomputation) {
          asimd::broadcast_and_advance(omega_n_cntd, omega_n_cntd_precomp, aux);
        }

        uint64x2_t omega_n_i, omega_n_i_precomp;
        for (std::uint64_t i{}; i < n / 2; i += cntd) {
          load_or_precompute(omega_n_i, omega_n_i_precomp, i == 0, omega_n_cntd,
                             omega_n_cntd_precomp);

          for (std::uint64_t j{}; j < m; j += n) {
            uint64x2_t x0, x1;
            x0 = asimd::load(&src[i + j + n / 2 * 0]);
            x1 = asimd::load(&src[i + j + n / 2 * 1]);

            modmul_type::butterfly_inverse(x0, x1, omega_n_i,
                                           omega_n_i_precomp);

            asimd::store(&dst[i + j + n / 2 * 0], x0);
            asimd::store(&dst[i + j + n / 2 * 1], x1);
          }
        }
      } else if constexpr (n == 2) {
        if constexpr (inverse_factor == 1) {
          for (std::uint64_t j{}; j < m; j += cntd * 2) {
            uint64x2_t x0, x1;
            asimd::load_and_deinterleave<0>(x0, x1, &src[j]);

            modmul_type::butterfly_inverse(x0, x1);

            asimd::interleave_and_store<1>(&dst[j], x0, x1);
          }
        } else {
          uint64x2_t m_inv, m_inv_precomp;
          asimd::broadcast_and_advance(m_inv, m_inv_precomp, aux);

          for (std::uint64_t j{}; j < m; j += cntd * 2) {
            uint64x2_t x0, x1;
            asimd::load_and_deinterleave<0>(x0, x1, &src[j]);

            modmul_type::butterfly_forward(x0, x1, m_inv, m_inv_precomp, m_inv,
                                           m_inv_precomp);

            asimd::interleave_and_store<1>(&dst[j], x0, x1);
          }
        }
      } else {
        throw std::invalid_argument{"Unsupported ASIMD vector length"};
      }

      aux_arg = reinterpret_cast<const std::byte *>(aux);
    }

    static void compute_inverse(std::uint64_t *const dst,
                                const std::byte *&aux) {
      compute_inverse(dst, dst, aux);
    }
  };
};

} // namespace sventt

#endif /* SVENTT_LAYER_ASIMD_RADIX_TWO_HPP_INCLUDED */

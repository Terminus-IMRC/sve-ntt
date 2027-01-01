// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2025 Yukimasa Sugizaki

#ifndef SVENTT_LAYER_AVX512_RADIX_EIGHT_HPP_INCLUDED
#define SVENTT_LAYER_AVX512_RADIX_EIGHT_HPP_INCLUDED

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include <immintrin.h>

#include "sventt/common/avx512.hpp"
#include "sventt/layer/avx512/packing.hpp"
#include "sventt/options.hpp"

namespace sventt {

struct RadixEightAVX512 : option::AVX512RadixVectorMixin {
  template <auto Options = OptionSet{}> class Layer {
    static_assert(validate_options_v<Options, RadixEightAVX512::option_keys>,
                  "invalid option passed to RadixEightAVX512");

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
    using column_packing_type =
        option_type_or_t<Options, option_key::ColumnPacking, void>;
    using twiddle_packing_type =
        option_type_or_t<Options, option_key::TwiddlePacking, void>;

  private:
    static constexpr std::uint64_t cntd{avx512::cntd};
    using packing_access = avx512::layer_packing::Access<column_packing_type,
                                                         twiddle_packing_type>;

    /*
     * Without stored precomputation, load or update each twiddle vector once
     * per tile of j blocks instead of repeating the work for every block. Cap
     * the tile footprint so both source and destination tiles stay close to the
     * level-one data cache.
     */
    static constexpr std::uint64_t get_j_tile(void) noexcept {
      if constexpr (store_precomputation) {
        return 1;
      } else if (m % n != 0) {
        return 1;
      } else {
        std::uint64_t tile{8};
        while (tile > 1 && (n > 2048 / tile || (m / n) % tile != 0)) {
          tile /= 2;
        }
        return tile;
      }
    }

  public:
    static constexpr std::uint64_t get_radix(void) { return 8; }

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
            std::vector<std::uint64_t> values;
            for (std::uint64_t i{}; i < num_elements; ++i) {
              v.push_back(modmul_type::to_montgomery(omega));
              if (store_multiplier || !store_precomputation ||
                  num_elements != cntd) {
                values.push_back(v.back());
              }
              omega = modulus_type::multiply(omega, factor);
            }
            if (precompute_precompute) {
              for (std::uint64_t i{}; i < num_elements; ++i) {
                values.push_back(modmul_type::precompute(v.at(i)));
              }
            }
            packing_access::append_twiddle_values(aux, values);
          }};

      const std::uint64_t omega81{modulus_type::get_root_forward(8)},
          omega82{modulus_type::get_root_forward(4)},
          omega83{modulus_type::multiply(omega81, omega82)};
      if (n / 8 >= cntd) {
        if (!store_precomputation) {
          std::vector<std::uint64_t> values;
          for (const std::uint64_t omega : {
                   modulus_type::get_root_forward(n / cntd),
                   modulus_type::get_root_forward(n / 2 / cntd),
                   modulus_type::get_root_forward(n / 4 / cntd),
               }) {
            const std::uint64_t w{modmul_type::to_montgomery(omega)};
            values.push_back(w);
            values.push_back(modmul_type::precompute(w));
          }
          packing_access::append_twiddle_values(aux, values);
        }

        const std::uint64_t omega_n_1{modulus_type::get_root_forward(n)},
            omega_n_2{modulus_type::get_root_forward(n / 2)},
            omega_n_4{modulus_type::get_root_forward(n / 4)};
        std::uint64_t omega_n_1i_n80{1}, omega_n_1i_n81{omega81},
            omega_n_1i_n82{omega82}, omega_n_1i_n83{omega83}, omega_n_2i_n40{1},
            omega_n_2i_n41{omega82}, omega_n_4i_n20{1};
        for (std::uint64_t i{}; i < n / 8; i += cntd) {
          if (i == 0 || store_precomputation) {
            precompute(cntd, omega_n_1i_n80, omega_n_1, store_precomputation);
            precompute(cntd, omega_n_1i_n81, omega_n_1, store_precomputation);
            precompute(cntd, omega_n_1i_n82, omega_n_1, store_precomputation);
            precompute(cntd, omega_n_1i_n83, omega_n_1, store_precomputation);
            precompute(cntd, omega_n_2i_n40, omega_n_2, store_precomputation);
            precompute(cntd, omega_n_2i_n41, omega_n_2, store_precomputation);
            precompute(cntd, omega_n_4i_n20, omega_n_4, store_precomputation);
          }
        }
      } else if (n == 8) {
        if (m < cntd * 8) {
          throw std::invalid_argument{"AVX-512 vector length is too large"};
        }
        std::uint64_t omega{omega81};
        std::vector<std::uint64_t> values;
        for (std::uint64_t i{}; i < 3; ++i) {
          const std::uint64_t w{modmul_type::to_montgomery(omega)};
          values.push_back(w);
          values.push_back(modmul_type::precompute(w));
          omega = modulus_type::multiply(omega, omega81);
        }
        packing_access::append_twiddle_values(aux, values);
      } else {
        throw std::invalid_argument{"Unsupported AVX-512 vector length"};
      }
    }

    static void compute_forward(std::uint64_t *const dst,
                                const std::uint64_t *const src,
                                const std::byte *&aux_arg) {
      const std::byte *aux{aux_arg};

      const auto load_or_precompute{
          [&](__m512i &w, __m512i &wp, const bool do_initialize,
              const __m512i factor, const __m512i factor_precomp) {
            if constexpr (store_precomputation) {
              if constexpr (store_multiplier) {
                w = packing_access::load_twiddle(aux);
                wp = packing_access::load_twiddle(aux);
              } else {
                wp = packing_access::load_twiddle(aux);
                w = modmul_type::reconstruct(wp);
              }
            } else {
              if (do_initialize) {
                w = packing_access::load_twiddle(aux);
              } else {
                w = modmul_type::multiply_normalize(w, factor, factor_precomp);
              }
              wp = modmul_type::precompute(w);
            }
          }};

      if constexpr (n / 8 >= cntd) {
        __m512i omega_n_cntd{}, omega_n_cntd_precomp{}, omega_n_2cntd{},
            omega_n_2cntd_precomp{}, omega_n_4cntd{}, omega_n_4cntd_precomp{};
        if constexpr (!store_precomputation) {
          packing_access::broadcast_twiddle(
              aux, omega_n_cntd, omega_n_cntd_precomp, omega_n_2cntd,
              omega_n_2cntd_precomp, omega_n_4cntd, omega_n_4cntd_precomp);
        }
        if constexpr (store_precomputation) {
          const std::byte *const aux_orig{aux};
          for (std::uint64_t j{}; j < m; j += n) {
            aux = aux_orig;

            __m512i omega_n_1i_n80, omega_n_1i_n80_precomp, omega_n_1i_n81,
                omega_n_1i_n81_precomp, omega_n_1i_n82, omega_n_1i_n82_precomp,
                omega_n_1i_n83, omega_n_1i_n83_precomp, omega_n_2i_n40,
                omega_n_2i_n40_precomp, omega_n_2i_n41, omega_n_2i_n41_precomp,
                omega_n_4i_n20, omega_n_4i_n20_precomp;
            for (std::uint64_t i{}; i < n / 8; i += cntd) {
              __m512i x0, x1, x2, x3, x4, x5, x6, x7;
              x0 = packing_access::load_column(src, i + j + n / 8 * 0);
              x1 = packing_access::load_column(src, i + j + n / 8 * 1);
              x2 = packing_access::load_column(src, i + j + n / 8 * 2);
              x3 = packing_access::load_column(src, i + j + n / 8 * 3);
              x4 = packing_access::load_column(src, i + j + n / 8 * 4);
              x5 = packing_access::load_column(src, i + j + n / 8 * 5);
              x6 = packing_access::load_column(src, i + j + n / 8 * 6);
              x7 = packing_access::load_column(src, i + j + n / 8 * 7);

              load_or_precompute(omega_n_1i_n80, omega_n_1i_n80_precomp, i == 0,
                                 omega_n_cntd, omega_n_cntd_precomp);
              load_or_precompute(omega_n_1i_n81, omega_n_1i_n81_precomp, i == 0,
                                 omega_n_cntd, omega_n_cntd_precomp);
              load_or_precompute(omega_n_1i_n82, omega_n_1i_n82_precomp, i == 0,
                                 omega_n_cntd, omega_n_cntd_precomp);
              load_or_precompute(omega_n_1i_n83, omega_n_1i_n83_precomp, i == 0,
                                 omega_n_cntd, omega_n_cntd_precomp);

              modmul_type::butterfly_forward(x0, x4, omega_n_1i_n80,
                                             omega_n_1i_n80_precomp);
              modmul_type::butterfly_forward(x1, x5, omega_n_1i_n81,
                                             omega_n_1i_n81_precomp);
              modmul_type::butterfly_forward(x2, x6, omega_n_1i_n82,
                                             omega_n_1i_n82_precomp);
              modmul_type::butterfly_forward(x3, x7, omega_n_1i_n83,
                                             omega_n_1i_n83_precomp);

              load_or_precompute(omega_n_2i_n40, omega_n_2i_n40_precomp, i == 0,
                                 omega_n_2cntd, omega_n_2cntd_precomp);
              load_or_precompute(omega_n_2i_n41, omega_n_2i_n41_precomp, i == 0,
                                 omega_n_2cntd, omega_n_2cntd_precomp);

              modmul_type::butterfly_forward(x0, x2, omega_n_2i_n40,
                                             omega_n_2i_n40_precomp);
              modmul_type::butterfly_forward(x1, x3, omega_n_2i_n41,
                                             omega_n_2i_n41_precomp);
              modmul_type::butterfly_forward(x4, x6, omega_n_2i_n40,
                                             omega_n_2i_n40_precomp);
              modmul_type::butterfly_forward(x5, x7, omega_n_2i_n41,
                                             omega_n_2i_n41_precomp);

              load_or_precompute(omega_n_4i_n20, omega_n_4i_n20_precomp, i == 0,
                                 omega_n_4cntd, omega_n_4cntd_precomp);

              modmul_type::butterfly_forward(x0, x1, omega_n_4i_n20,
                                             omega_n_4i_n20_precomp);
              modmul_type::butterfly_forward(x2, x3, omega_n_4i_n20,
                                             omega_n_4i_n20_precomp);
              modmul_type::butterfly_forward(x4, x5, omega_n_4i_n20,
                                             omega_n_4i_n20_precomp);
              modmul_type::butterfly_forward(x6, x7, omega_n_4i_n20,
                                             omega_n_4i_n20_precomp);

              packing_access::store_column(dst, i + j + n / 8 * 0, x0);
              packing_access::store_column(dst, i + j + n / 8 * 1, x1);
              packing_access::store_column(dst, i + j + n / 8 * 2, x2);
              packing_access::store_column(dst, i + j + n / 8 * 3, x3);
              packing_access::store_column(dst, i + j + n / 8 * 4, x4);
              packing_access::store_column(dst, i + j + n / 8 * 5, x5);
              packing_access::store_column(dst, i + j + n / 8 * 6, x6);
              packing_access::store_column(dst, i + j + n / 8 * 7, x7);
            }
          }

        } else {
          constexpr std::uint64_t j_tile{get_j_tile()};
          const std::byte *const aux_orig{aux};

          /* Update each twiddle before loading the data vectors for the tile.
           */
          for (std::uint64_t j_base{}; j_base < m; j_base += n * j_tile) {
            aux = aux_orig;

            __m512i omega_n_1i_n80, omega_n_1i_n80_precomp, omega_n_1i_n81,
                omega_n_1i_n81_precomp, omega_n_1i_n82, omega_n_1i_n82_precomp,
                omega_n_1i_n83, omega_n_1i_n83_precomp, omega_n_2i_n40,
                omega_n_2i_n40_precomp, omega_n_2i_n41, omega_n_2i_n41_precomp,
                omega_n_4i_n20, omega_n_4i_n20_precomp;
            for (std::uint64_t i{}; i < n / 8; i += cntd) {
              load_or_precompute(omega_n_1i_n80, omega_n_1i_n80_precomp, i == 0,
                                 omega_n_cntd, omega_n_cntd_precomp);
              load_or_precompute(omega_n_1i_n81, omega_n_1i_n81_precomp, i == 0,
                                 omega_n_cntd, omega_n_cntd_precomp);
              load_or_precompute(omega_n_1i_n82, omega_n_1i_n82_precomp, i == 0,
                                 omega_n_cntd, omega_n_cntd_precomp);
              load_or_precompute(omega_n_1i_n83, omega_n_1i_n83_precomp, i == 0,
                                 omega_n_cntd, omega_n_cntd_precomp);
              load_or_precompute(omega_n_2i_n40, omega_n_2i_n40_precomp, i == 0,
                                 omega_n_2cntd, omega_n_2cntd_precomp);
              load_or_precompute(omega_n_2i_n41, omega_n_2i_n41_precomp, i == 0,
                                 omega_n_2cntd, omega_n_2cntd_precomp);
              load_or_precompute(omega_n_4i_n20, omega_n_4i_n20_precomp, i == 0,
                                 omega_n_4cntd, omega_n_4cntd_precomp);

              for (std::uint64_t j{j_base}; j < j_base + n * j_tile; j += n) {
                __m512i x0, x1, x2, x3, x4, x5, x6, x7;
                x0 = packing_access::load_column(src, i + j + n / 8 * 0);
                x1 = packing_access::load_column(src, i + j + n / 8 * 1);
                x2 = packing_access::load_column(src, i + j + n / 8 * 2);
                x3 = packing_access::load_column(src, i + j + n / 8 * 3);
                x4 = packing_access::load_column(src, i + j + n / 8 * 4);
                x5 = packing_access::load_column(src, i + j + n / 8 * 5);
                x6 = packing_access::load_column(src, i + j + n / 8 * 6);
                x7 = packing_access::load_column(src, i + j + n / 8 * 7);

                modmul_type::butterfly_forward(x0, x4, omega_n_1i_n80,
                                               omega_n_1i_n80_precomp);
                modmul_type::butterfly_forward(x1, x5, omega_n_1i_n81,
                                               omega_n_1i_n81_precomp);
                modmul_type::butterfly_forward(x2, x6, omega_n_1i_n82,
                                               omega_n_1i_n82_precomp);
                modmul_type::butterfly_forward(x3, x7, omega_n_1i_n83,
                                               omega_n_1i_n83_precomp);
                modmul_type::butterfly_forward(x0, x2, omega_n_2i_n40,
                                               omega_n_2i_n40_precomp);
                modmul_type::butterfly_forward(x1, x3, omega_n_2i_n41,
                                               omega_n_2i_n41_precomp);
                modmul_type::butterfly_forward(x4, x6, omega_n_2i_n40,
                                               omega_n_2i_n40_precomp);
                modmul_type::butterfly_forward(x5, x7, omega_n_2i_n41,
                                               omega_n_2i_n41_precomp);
                modmul_type::butterfly_forward(x0, x1, omega_n_4i_n20,
                                               omega_n_4i_n20_precomp);
                modmul_type::butterfly_forward(x2, x3, omega_n_4i_n20,
                                               omega_n_4i_n20_precomp);
                modmul_type::butterfly_forward(x4, x5, omega_n_4i_n20,
                                               omega_n_4i_n20_precomp);
                modmul_type::butterfly_forward(x6, x7, omega_n_4i_n20,
                                               omega_n_4i_n20_precomp);

                packing_access::store_column(dst, i + j + n / 8 * 0, x0);
                packing_access::store_column(dst, i + j + n / 8 * 1, x1);
                packing_access::store_column(dst, i + j + n / 8 * 2, x2);
                packing_access::store_column(dst, i + j + n / 8 * 3, x3);
                packing_access::store_column(dst, i + j + n / 8 * 4, x4);
                packing_access::store_column(dst, i + j + n / 8 * 5, x5);
                packing_access::store_column(dst, i + j + n / 8 * 6, x6);
                packing_access::store_column(dst, i + j + n / 8 * 7, x7);
              }
            }
          }
        }
      } else if constexpr (n == 8) {
        __m512i omega81, omega81_precomp, omega82, omega82_precomp, omega83,
            omega83_precomp;
        packing_access::broadcast_twiddle(aux, omega81, omega81_precomp,
                                          omega82, omega82_precomp, omega83,
                                          omega83_precomp);

        for (std::uint64_t j{}; j < m; j += cntd * 8) {
          __m512i x0, x1, x2, x3, x4, x5, x6, x7;
          packing_access::template load_and_deinterleave_columns<2>(
              src, j, x0, x1, x2, x3, x4, x5, x6, x7);

          modmul_type::butterfly_forward(x0, x4);
          modmul_type::butterfly_forward(x1, x5, omega81, omega81_precomp);
          modmul_type::butterfly_forward(x2, x6, omega82, omega82_precomp);
          modmul_type::butterfly_forward(x3, x7, omega83, omega83_precomp);

          modmul_type::butterfly_forward(x0, x2);
          modmul_type::butterfly_forward(x1, x3, omega82, omega82_precomp);
          modmul_type::butterfly_forward(x4, x6);
          modmul_type::butterfly_forward(x5, x7, omega82, omega82_precomp);

          modmul_type::butterfly_forward(x0, x1);
          modmul_type::butterfly_forward(x2, x3);
          modmul_type::butterfly_forward(x4, x5);
          modmul_type::butterfly_forward(x6, x7);

          packing_access::template interleave_and_store_columns<3>(
              dst, j, x0, x1, x2, x3, x4, x5, x6, x7);
        }
      } else {
        throw std::invalid_argument{"Unsupported AVX-512 vector length"};
      }

      aux_arg = aux;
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
            std::vector<std::uint64_t> values;
            for (std::uint64_t i{}; i < num_elements; ++i) {
              v.push_back(modmul_type::to_montgomery(omega));
              if (store_multiplier || !store_precomputation ||
                  num_elements != cntd) {
                values.push_back(v.back());
              }
              omega = modulus_type::multiply(omega, factor);
            }
            if (precompute_precompute) {
              for (std::uint64_t i{}; i < num_elements; ++i) {
                values.push_back(modmul_type::precompute(v.at(i)));
              }
            }
            packing_access::append_twiddle_values(aux, values);
          }};

      const std::uint64_t omega81{modulus_type::get_root_inverse(8)},
          omega82{modulus_type::get_root_inverse(4)},
          omega83{modulus_type::multiply(omega81, omega82)};
      if (n / 8 >= cntd) {
        if (!store_precomputation) {
          std::vector<std::uint64_t> values;
          for (const std::uint64_t omega : {
                   modulus_type::get_root_inverse(n / 4 / cntd),
                   modulus_type::get_root_inverse(n / 2 / cntd),
                   modulus_type::get_root_inverse(n / cntd),
               }) {
            const std::uint64_t w{modmul_type::to_montgomery(omega)};
            values.push_back(w);
            values.push_back(modmul_type::precompute(w));
          }
          packing_access::append_twiddle_values(aux, values);
        }

        const std::uint64_t omega_n_1{modulus_type::get_root_inverse(n)},
            omega_n_2{modulus_type::get_root_inverse(n / 2)},
            omega_n_4{modulus_type::get_root_inverse(n / 4)};
        std::uint64_t omega_n_1i_n80{1}, omega_n_1i_n81{omega81},
            omega_n_1i_n82{omega82}, omega_n_1i_n83{omega83}, omega_n_2i_n40{1},
            omega_n_2i_n41{omega82}, omega_n_4i_n20{1};
        for (std::uint64_t i{}; i < n / 8; i += cntd) {
          if (i == 0 || store_precomputation) {
            precompute(cntd, omega_n_4i_n20, omega_n_4, store_precomputation);
            precompute(cntd, omega_n_2i_n40, omega_n_2, store_precomputation);
            precompute(cntd, omega_n_2i_n41, omega_n_2, store_precomputation);
            precompute(cntd, omega_n_1i_n80, omega_n_1, store_precomputation);
            precompute(cntd, omega_n_1i_n81, omega_n_1, store_precomputation);
            precompute(cntd, omega_n_1i_n82, omega_n_1, store_precomputation);
            precompute(cntd, omega_n_1i_n83, omega_n_1, store_precomputation);
          }
        }
      } else if (n == 8) {
        if (m < cntd * 8) {
          throw std::invalid_argument{"AVX-512 vector length is too large"};
        }
        if (inverse_factor == 1) {
          std::vector<std::uint64_t> values;
          for (const std::uint64_t omega : {omega81, omega82, omega83}) {
            const std::uint64_t w{modmul_type::to_montgomery(omega)};
            values.push_back(w);
            values.push_back(modmul_type::precompute(w));
          }
          packing_access::append_twiddle_values(aux, values);
        } else {
          const std::uint64_t m_inv{modulus_type::invert(inverse_factor)};
          std::vector<std::uint64_t> values;
          for (const std::uint64_t omega :
               {m_inv, omega81, modulus_type::multiply(omega82, m_inv),
                omega83}) {
            const std::uint64_t w{modmul_type::to_montgomery(omega)};
            values.push_back(w);
            values.push_back(modmul_type::precompute(w));
          }
          packing_access::append_twiddle_values(aux, values);
        }
      } else {
        throw std::invalid_argument{"Unsupported AVX-512 vector length"};
      }
    }

    static void compute_inverse(std::uint64_t *const dst,
                                const std::uint64_t *const src,
                                const std::byte *&aux_arg) {
      const std::byte *aux{aux_arg};

      const auto load_or_precompute{
          [&](__m512i &w, __m512i &wp, const bool do_initialize,
              const __m512i factor, const __m512i factor_precomp) {
            if constexpr (store_precomputation) {
              if constexpr (store_multiplier) {
                w = packing_access::load_twiddle(aux);
                wp = packing_access::load_twiddle(aux);
              } else {
                wp = packing_access::load_twiddle(aux);
                w = modmul_type::reconstruct(wp);
              }
            } else {
              if (do_initialize) {
                w = packing_access::load_twiddle(aux);
              } else {
                w = modmul_type::multiply_normalize(w, factor, factor_precomp);
              }
              wp = modmul_type::precompute(w);
            }
          }};

      if constexpr (n / 8 >= cntd) {
        __m512i omega_n_cntd{}, omega_n_cntd_precomp{}, omega_n_2cntd{},
            omega_n_2cntd_precomp{}, omega_n_4cntd{}, omega_n_4cntd_precomp{};
        if constexpr (!store_precomputation) {
          packing_access::broadcast_twiddle(
              aux, omega_n_4cntd, omega_n_4cntd_precomp, omega_n_2cntd,
              omega_n_2cntd_precomp, omega_n_cntd, omega_n_cntd_precomp);
        }
        if constexpr (store_precomputation) {
          const std::byte *const aux_orig{aux};
          for (std::uint64_t j{}; j < m; j += n) {
            aux = aux_orig;

            __m512i omega_n_1i_n80, omega_n_1i_n80_precomp, omega_n_1i_n81,
                omega_n_1i_n81_precomp, omega_n_1i_n82, omega_n_1i_n82_precomp,
                omega_n_1i_n83, omega_n_1i_n83_precomp, omega_n_2i_n40,
                omega_n_2i_n40_precomp, omega_n_2i_n41, omega_n_2i_n41_precomp,
                omega_n_4i_n20, omega_n_4i_n20_precomp;
            for (std::uint64_t i{}; i < n / 8; i += cntd) {
              __m512i x0, x1, x2, x3, x4, x5, x6, x7;
              x0 = packing_access::load_column(src, i + j + n / 8 * 0);
              x1 = packing_access::load_column(src, i + j + n / 8 * 1);
              x2 = packing_access::load_column(src, i + j + n / 8 * 2);
              x3 = packing_access::load_column(src, i + j + n / 8 * 3);
              x4 = packing_access::load_column(src, i + j + n / 8 * 4);
              x5 = packing_access::load_column(src, i + j + n / 8 * 5);
              x6 = packing_access::load_column(src, i + j + n / 8 * 6);
              x7 = packing_access::load_column(src, i + j + n / 8 * 7);

              load_or_precompute(omega_n_4i_n20, omega_n_4i_n20_precomp, i == 0,
                                 omega_n_4cntd, omega_n_4cntd_precomp);

              modmul_type::butterfly_inverse(x0, x1, omega_n_4i_n20,
                                             omega_n_4i_n20_precomp);
              modmul_type::butterfly_inverse(x2, x3, omega_n_4i_n20,
                                             omega_n_4i_n20_precomp);
              modmul_type::butterfly_inverse(x4, x5, omega_n_4i_n20,
                                             omega_n_4i_n20_precomp);
              modmul_type::butterfly_inverse(x6, x7, omega_n_4i_n20,
                                             omega_n_4i_n20_precomp);

              load_or_precompute(omega_n_2i_n40, omega_n_2i_n40_precomp, i == 0,
                                 omega_n_2cntd, omega_n_2cntd_precomp);
              load_or_precompute(omega_n_2i_n41, omega_n_2i_n41_precomp, i == 0,
                                 omega_n_2cntd, omega_n_2cntd_precomp);

              modmul_type::butterfly_inverse(x0, x2, omega_n_2i_n40,
                                             omega_n_2i_n40_precomp);
              modmul_type::butterfly_inverse(x1, x3, omega_n_2i_n41,
                                             omega_n_2i_n41_precomp);
              modmul_type::butterfly_inverse(x4, x6, omega_n_2i_n40,
                                             omega_n_2i_n40_precomp);
              modmul_type::butterfly_inverse(x5, x7, omega_n_2i_n41,
                                             omega_n_2i_n41_precomp);

              load_or_precompute(omega_n_1i_n80, omega_n_1i_n80_precomp, i == 0,
                                 omega_n_cntd, omega_n_cntd_precomp);
              load_or_precompute(omega_n_1i_n81, omega_n_1i_n81_precomp, i == 0,
                                 omega_n_cntd, omega_n_cntd_precomp);
              load_or_precompute(omega_n_1i_n82, omega_n_1i_n82_precomp, i == 0,
                                 omega_n_cntd, omega_n_cntd_precomp);
              load_or_precompute(omega_n_1i_n83, omega_n_1i_n83_precomp, i == 0,
                                 omega_n_cntd, omega_n_cntd_precomp);

              modmul_type::butterfly_inverse(x0, x4, omega_n_1i_n80,
                                             omega_n_1i_n80_precomp);
              modmul_type::butterfly_inverse(x1, x5, omega_n_1i_n81,
                                             omega_n_1i_n81_precomp);
              modmul_type::butterfly_inverse(x2, x6, omega_n_1i_n82,
                                             omega_n_1i_n82_precomp);
              modmul_type::butterfly_inverse(x3, x7, omega_n_1i_n83,
                                             omega_n_1i_n83_precomp);

              packing_access::store_column(dst, i + j + n / 8 * 0, x0);
              packing_access::store_column(dst, i + j + n / 8 * 1, x1);
              packing_access::store_column(dst, i + j + n / 8 * 2, x2);
              packing_access::store_column(dst, i + j + n / 8 * 3, x3);
              packing_access::store_column(dst, i + j + n / 8 * 4, x4);
              packing_access::store_column(dst, i + j + n / 8 * 5, x5);
              packing_access::store_column(dst, i + j + n / 8 * 6, x6);
              packing_access::store_column(dst, i + j + n / 8 * 7, x7);
            }
          }

        } else {
          constexpr std::uint64_t j_tile{get_j_tile()};
          const std::byte *const aux_orig{aux};

          /* Update each twiddle before loading the data vectors for the tile.
           */
          for (std::uint64_t j_base{}; j_base < m; j_base += n * j_tile) {
            aux = aux_orig;

            __m512i omega_n_1i_n80, omega_n_1i_n80_precomp, omega_n_1i_n81,
                omega_n_1i_n81_precomp, omega_n_1i_n82, omega_n_1i_n82_precomp,
                omega_n_1i_n83, omega_n_1i_n83_precomp, omega_n_2i_n40,
                omega_n_2i_n40_precomp, omega_n_2i_n41, omega_n_2i_n41_precomp,
                omega_n_4i_n20, omega_n_4i_n20_precomp;
            for (std::uint64_t i{}; i < n / 8; i += cntd) {
              load_or_precompute(omega_n_4i_n20, omega_n_4i_n20_precomp, i == 0,
                                 omega_n_4cntd, omega_n_4cntd_precomp);
              load_or_precompute(omega_n_2i_n40, omega_n_2i_n40_precomp, i == 0,
                                 omega_n_2cntd, omega_n_2cntd_precomp);
              load_or_precompute(omega_n_2i_n41, omega_n_2i_n41_precomp, i == 0,
                                 omega_n_2cntd, omega_n_2cntd_precomp);
              load_or_precompute(omega_n_1i_n80, omega_n_1i_n80_precomp, i == 0,
                                 omega_n_cntd, omega_n_cntd_precomp);
              load_or_precompute(omega_n_1i_n81, omega_n_1i_n81_precomp, i == 0,
                                 omega_n_cntd, omega_n_cntd_precomp);
              load_or_precompute(omega_n_1i_n82, omega_n_1i_n82_precomp, i == 0,
                                 omega_n_cntd, omega_n_cntd_precomp);
              load_or_precompute(omega_n_1i_n83, omega_n_1i_n83_precomp, i == 0,
                                 omega_n_cntd, omega_n_cntd_precomp);

              for (std::uint64_t j{j_base}; j < j_base + n * j_tile; j += n) {
                __m512i x0, x1, x2, x3, x4, x5, x6, x7;
                x0 = packing_access::load_column(src, i + j + n / 8 * 0);
                x1 = packing_access::load_column(src, i + j + n / 8 * 1);
                x2 = packing_access::load_column(src, i + j + n / 8 * 2);
                x3 = packing_access::load_column(src, i + j + n / 8 * 3);
                x4 = packing_access::load_column(src, i + j + n / 8 * 4);
                x5 = packing_access::load_column(src, i + j + n / 8 * 5);
                x6 = packing_access::load_column(src, i + j + n / 8 * 6);
                x7 = packing_access::load_column(src, i + j + n / 8 * 7);

                modmul_type::butterfly_inverse(x0, x1, omega_n_4i_n20,
                                               omega_n_4i_n20_precomp);
                modmul_type::butterfly_inverse(x2, x3, omega_n_4i_n20,
                                               omega_n_4i_n20_precomp);
                modmul_type::butterfly_inverse(x4, x5, omega_n_4i_n20,
                                               omega_n_4i_n20_precomp);
                modmul_type::butterfly_inverse(x6, x7, omega_n_4i_n20,
                                               omega_n_4i_n20_precomp);
                modmul_type::butterfly_inverse(x0, x2, omega_n_2i_n40,
                                               omega_n_2i_n40_precomp);
                modmul_type::butterfly_inverse(x1, x3, omega_n_2i_n41,
                                               omega_n_2i_n41_precomp);
                modmul_type::butterfly_inverse(x4, x6, omega_n_2i_n40,
                                               omega_n_2i_n40_precomp);
                modmul_type::butterfly_inverse(x5, x7, omega_n_2i_n41,
                                               omega_n_2i_n41_precomp);
                modmul_type::butterfly_inverse(x0, x4, omega_n_1i_n80,
                                               omega_n_1i_n80_precomp);
                modmul_type::butterfly_inverse(x1, x5, omega_n_1i_n81,
                                               omega_n_1i_n81_precomp);
                modmul_type::butterfly_inverse(x2, x6, omega_n_1i_n82,
                                               omega_n_1i_n82_precomp);
                modmul_type::butterfly_inverse(x3, x7, omega_n_1i_n83,
                                               omega_n_1i_n83_precomp);

                packing_access::store_column(dst, i + j + n / 8 * 0, x0);
                packing_access::store_column(dst, i + j + n / 8 * 1, x1);
                packing_access::store_column(dst, i + j + n / 8 * 2, x2);
                packing_access::store_column(dst, i + j + n / 8 * 3, x3);
                packing_access::store_column(dst, i + j + n / 8 * 4, x4);
                packing_access::store_column(dst, i + j + n / 8 * 5, x5);
                packing_access::store_column(dst, i + j + n / 8 * 6, x6);
                packing_access::store_column(dst, i + j + n / 8 * 7, x7);
              }
            }
          }
        }
      } else if constexpr (n == 8) {
        if constexpr (inverse_factor == 1) {
          __m512i omega81, omega81_precomp, omega82, omega82_precomp, omega83,
              omega83_precomp;
          packing_access::broadcast_twiddle(aux, omega81, omega81_precomp,
                                            omega82, omega82_precomp, omega83,
                                            omega83_precomp);

          for (std::uint64_t j{}; j < m; j += cntd * 8) {
            __m512i x0, x1, x2, x3, x4, x5, x6, x7;
            packing_access::template load_and_deinterleave_columns<2>(
                src, j, x0, x1, x2, x3, x4, x5, x6, x7);

            modmul_type::butterfly_forward(x0, x1);
            modmul_type::butterfly_forward(x2, x3, omega82, omega82_precomp);
            modmul_type::butterfly_forward(x4, x5);
            modmul_type::butterfly_forward(x6, x7, omega82, omega82_precomp);

            modmul_type::butterfly_forward(x0, x2);
            modmul_type::butterfly_forward(x1, x3);
            modmul_type::butterfly_forward(x4, x6, omega82, omega82_precomp);
            modmul_type::butterfly_forward(x5, x7, omega81, omega81_precomp,
                                           omega83, omega83_precomp);

            modmul_type::butterfly_forward(x0, x4);
            modmul_type::butterfly_forward(x1, x5);
            modmul_type::butterfly_forward(x2, x6);
            modmul_type::butterfly_forward(x3, x7);

            packing_access::template interleave_and_store_columns<3>(
                dst, j, x0, x1, x2, x3, x4, x5, x6, x7);
          }
        } else {
          __m512i m_inv, m_inv_precomp, omega81, omega81_precomp, omega82_m_inv,
              omega82_m_inv_precomp, omega83, omega83_precomp;
          packing_access::broadcast_twiddle(
              aux, m_inv, m_inv_precomp, omega81, omega81_precomp,
              omega82_m_inv, omega82_m_inv_precomp, omega83, omega83_precomp);

          for (std::uint64_t j{}; j < m; j += cntd * 8) {
            __m512i x0, x1, x2, x3, x4, x5, x6, x7;
            packing_access::template load_and_deinterleave_columns<2>(
                src, j, x0, x1, x2, x3, x4, x5, x6, x7);

            modmul_type::butterfly_forward(x0, x1, m_inv, m_inv_precomp);
            modmul_type::butterfly_forward(x2, x3, omega82_m_inv,
                                           omega82_m_inv_precomp);
            modmul_type::butterfly_forward(x4, x5, m_inv, m_inv_precomp);
            modmul_type::butterfly_forward(x6, x7, omega82_m_inv,
                                           omega82_m_inv_precomp);

            modmul_type::butterfly_forward(x0, x2, m_inv, m_inv_precomp, m_inv,
                                           m_inv_precomp);
            modmul_type::butterfly_forward(x1, x3);
            modmul_type::butterfly_forward(x4, x6, m_inv, m_inv_precomp,
                                           omega82_m_inv,
                                           omega82_m_inv_precomp);
            modmul_type::butterfly_forward(x5, x7, omega81, omega81_precomp,
                                           omega83, omega83_precomp);

            modmul_type::butterfly_forward(x0, x4);
            modmul_type::butterfly_forward(x1, x5);
            modmul_type::butterfly_forward(x2, x6);
            modmul_type::butterfly_forward(x3, x7);

            packing_access::template interleave_and_store_columns<3>(
                dst, j, x0, x1, x2, x3, x4, x5, x6, x7);
          }
        }
      } else {
        throw std::invalid_argument{"Unsupported AVX-512 vector length"};
      }

      aux_arg = aux;
    }

    static void compute_inverse(std::uint64_t *const dst,
                                const std::byte *&aux) {
      compute_inverse(dst, dst, aux);
    }
  };
};

} // namespace sventt

#endif /* SVENTT_LAYER_AVX512_RADIX_EIGHT_HPP_INCLUDED */

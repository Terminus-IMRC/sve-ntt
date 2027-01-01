// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2025 Yukimasa Sugizaki

#ifndef SVENTT_LAYER_AVX512_RADIX_FOUR_HPP_INCLUDED
#define SVENTT_LAYER_AVX512_RADIX_FOUR_HPP_INCLUDED

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include <immintrin.h>

#include "sventt/common/avx512.hpp"
#include "sventt/layer/avx512/packing.hpp"
#include "sventt/options.hpp"

namespace sventt {

/*
 * Optional column_packing_type and twiddle_packing_type apply packed formats
 * to the eight-value vectors of src/dst and to eight-value twiddle chunks in
 * auxiliary storage. Both default to void (plain 64-bit vectors).
 */
struct RadixFourAVX512 : option::AVX512RadixVectorMixin {
  template <auto Options = OptionSet{}> class Layer {
    static_assert(validate_options_v<Options, RadixFourAVX512::option_keys>,
                  "invalid option passed to RadixFourAVX512");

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
    static constexpr bool twiddle_packed{!std::is_void_v<twiddle_packing_type>};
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
    static constexpr std::uint64_t get_radix(void) { return 4; }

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

      const std::uint64_t omega_n41{modulus_type::get_root_forward(4)};
      const std::uint64_t omega_n_1{modulus_type::get_root_forward(n)},
          omega_n_2{modulus_type::get_root_forward(n / 2)};
      if (n / 4 >= cntd) {
        if (!store_precomputation) {
          if constexpr (twiddle_packed) {
            std::vector<std::uint64_t> values;
            for (const std::uint64_t omega : {
                     modulus_type::get_root_forward(n / cntd),
                     modulus_type::get_root_forward(n / 2 / cntd),
                 }) {
              const std::uint64_t w{modmul_type::to_montgomery(omega)};
              values.push_back(w);
              values.push_back(modmul_type::precompute(w));
            }
            packing_access::append_twiddle_values(aux, values);
          } else {
            for (std::uint64_t omega : {
                     modulus_type::get_root_forward(n / cntd),
                     modulus_type::get_root_forward(n / 2 / cntd),
                 }) {
              precompute(1, omega, {}, true);
            }
          }
        }

        std::uint64_t omega_n_1i_n40{1}, omega_n_1i_n41{omega_n41},
            omega_n_2i_n20{1};
        for (std::uint64_t i{}; i < n / 4; i += cntd) {
          if (i == 0 || store_precomputation) {
            precompute(cntd, omega_n_1i_n40, omega_n_1, store_precomputation);
            precompute(cntd, omega_n_1i_n41, omega_n_1, store_precomputation);
            precompute(cntd, omega_n_2i_n20, omega_n_2, store_precomputation);
          }
        }
      } else if (n == 4) {
        if (m < cntd * 4) {
          throw std::invalid_argument{"AVX-512 vector length is too large"};
        }
        std::uint64_t omega_n_1i{omega_n_1};
        precompute(1, omega_n_1i, {}, true);
      } else if (n == 16) {
        if (m < cntd * 4) {
          throw std::invalid_argument{"AVX-512 vector length is too large"};
        }
        std::uint64_t omega_n_1i_n40{1};
        precompute(4, omega_n_1i_n40, omega_n_1, true);
        std::uint64_t omega_n_1i_n41{omega_n41};
        precompute(4, omega_n_1i_n41, omega_n_1, true);
        std::uint64_t omega_2i_n20{1};
        precompute(4, omega_2i_n20, omega_n_2, true);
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

      if constexpr (n / 4 >= cntd) {
        __m512i omega_n_cntd{}, omega_n_cntd_precomp{}, omega_n_2cntd{},
            omega_n_2cntd_precomp{};
        if constexpr (!store_precomputation) {
          packing_access::broadcast_twiddle(aux, omega_n_cntd,
                                            omega_n_cntd_precomp, omega_n_2cntd,
                                            omega_n_2cntd_precomp);
        }
        if constexpr (store_precomputation) {
          const std::byte *const aux_orig{aux};
          for (std::uint64_t j{}; j < m; j += n) {
            aux = aux_orig;

            __m512i omega_n_1i_n40, omega_n_1i_n40_precomp, omega_n_1i_n41,
                omega_n_1i_n41_precomp, omega_n_2i_n20, omega_n_2i_n20_precomp;
            for (std::uint64_t i{}; i < n / 4; i += cntd) {
              __m512i x0, x1, x2, x3;
              x0 = packing_access::load_column(src, i + j + n / 4 * 0);
              x1 = packing_access::load_column(src, i + j + n / 4 * 1);
              x2 = packing_access::load_column(src, i + j + n / 4 * 2);
              x3 = packing_access::load_column(src, i + j + n / 4 * 3);

              load_or_precompute(omega_n_1i_n40, omega_n_1i_n40_precomp, i == 0,
                                 omega_n_cntd, omega_n_cntd_precomp);
              load_or_precompute(omega_n_1i_n41, omega_n_1i_n41_precomp, i == 0,
                                 omega_n_cntd, omega_n_cntd_precomp);

              modmul_type::butterfly_forward(x0, x2, omega_n_1i_n40,
                                             omega_n_1i_n40_precomp);
              modmul_type::butterfly_forward(x1, x3, omega_n_1i_n41,
                                             omega_n_1i_n41_precomp);

              load_or_precompute(omega_n_2i_n20, omega_n_2i_n20_precomp, i == 0,
                                 omega_n_2cntd, omega_n_2cntd_precomp);

              modmul_type::butterfly_forward(x0, x1, omega_n_2i_n20,
                                             omega_n_2i_n20_precomp);
              modmul_type::butterfly_forward(x2, x3, omega_n_2i_n20,
                                             omega_n_2i_n20_precomp);

              packing_access::store_column(dst, i + j + n / 4 * 0, x0);
              packing_access::store_column(dst, i + j + n / 4 * 1, x1);
              packing_access::store_column(dst, i + j + n / 4 * 2, x2);
              packing_access::store_column(dst, i + j + n / 4 * 3, x3);
            }
          }

        } else {
          constexpr std::uint64_t j_tile{get_j_tile()};
          const std::byte *const aux_orig{aux};

          /* Update each twiddle before loading the data vectors for the tile.
           */
          for (std::uint64_t j_base{}; j_base < m; j_base += n * j_tile) {
            aux = aux_orig;

            __m512i omega_n_1i_n40, omega_n_1i_n40_precomp, omega_n_1i_n41,
                omega_n_1i_n41_precomp, omega_n_2i_n20, omega_n_2i_n20_precomp;
            for (std::uint64_t i{}; i < n / 4; i += cntd) {
              load_or_precompute(omega_n_1i_n40, omega_n_1i_n40_precomp, i == 0,
                                 omega_n_cntd, omega_n_cntd_precomp);
              load_or_precompute(omega_n_1i_n41, omega_n_1i_n41_precomp, i == 0,
                                 omega_n_cntd, omega_n_cntd_precomp);
              load_or_precompute(omega_n_2i_n20, omega_n_2i_n20_precomp, i == 0,
                                 omega_n_2cntd, omega_n_2cntd_precomp);

              for (std::uint64_t j{j_base}; j < j_base + n * j_tile; j += n) {
                __m512i x0, x1, x2, x3;
                x0 = packing_access::load_column(src, i + j + n / 4 * 0);
                x1 = packing_access::load_column(src, i + j + n / 4 * 1);
                x2 = packing_access::load_column(src, i + j + n / 4 * 2);
                x3 = packing_access::load_column(src, i + j + n / 4 * 3);

                modmul_type::butterfly_forward(x0, x2, omega_n_1i_n40,
                                               omega_n_1i_n40_precomp);
                modmul_type::butterfly_forward(x1, x3, omega_n_1i_n41,
                                               omega_n_1i_n41_precomp);
                modmul_type::butterfly_forward(x0, x1, omega_n_2i_n20,
                                               omega_n_2i_n20_precomp);
                modmul_type::butterfly_forward(x2, x3, omega_n_2i_n20,
                                               omega_n_2i_n20_precomp);

                packing_access::store_column(dst, i + j + n / 4 * 0, x0);
                packing_access::store_column(dst, i + j + n / 4 * 1, x1);
                packing_access::store_column(dst, i + j + n / 4 * 2, x2);
                packing_access::store_column(dst, i + j + n / 4 * 3, x3);
              }
            }
          }
        }
      } else if constexpr (n == 4) {
        __m512i omega41, omega41_precomp;
        packing_access::broadcast_twiddle(aux, omega41, omega41_precomp);

        for (std::uint64_t j{}; j < m; j += cntd * 4) {
          __m512i x0, x1, x2, x3;
          x0 = packing_access::load_column(src, j + cntd * 0);
          x1 = packing_access::load_column(src, j + cntd * 1);
          x2 = packing_access::load_column(src, j + cntd * 2);
          x3 = packing_access::load_column(src, j + cntd * 3);
          avx512::deinterleave(x0, x1, x2, x3);

          modmul_type::butterfly_forward(x0, x2);
          modmul_type::butterfly_forward(x1, x3, omega41, omega41_precomp);

          modmul_type::butterfly_forward(x0, x1);
          modmul_type::butterfly_forward(x2, x3);

          avx512::interleave(x0, x1, x2, x3);
          packing_access::store_column(dst, j + cntd * 0, x0);
          packing_access::store_column(dst, j + cntd * 1, x1);
          packing_access::store_column(dst, j + cntd * 2, x2);
          packing_access::store_column(dst, j + cntd * 3, x3);
        }
      } else if constexpr (n == 16) {
        __m512i omega_i, omega_i_precomp, omega_i_n4, omega_i_n4_precomp,
            omega_2i, omega_2i_precomp;
        if constexpr (cntd == 8) {
          omega_i = packing_access::load_twiddle(aux);
          omega_i_precomp = avx512::zip2(omega_i, omega_i);
          omega_i = avx512::zip1(omega_i, omega_i);

          omega_i_n4 = packing_access::load_twiddle(aux);
          omega_i_n4_precomp = avx512::zip2(omega_i_n4, omega_i_n4);
          omega_i_n4 = avx512::zip1(omega_i_n4, omega_i_n4);

          omega_2i = packing_access::load_twiddle(aux);
          omega_2i_precomp = avx512::zip2(omega_2i, omega_2i);
          omega_2i = avx512::zip1(omega_2i, omega_2i);
        } else {
          throw std::invalid_argument{"Unsupported AVX-512 vector length"};
        }

        for (std::uint64_t j{}; j < m; j += cntd * 4) {
          __m512i x0, x1, x2, x3;
          __m512i y0, y1, y2, y3;

          /*
           * 0:  0  1  2  3  4  5  6  7
           * 1:  8  9 10 11 12 13 14 15
           * 2: 16 17 18 19 20 21 22 23
           * 3: 24 25 26 27 28 29 30 31
           */
          x0 = packing_access::load_column(src, j + cntd * 0);
          x1 = packing_access::load_column(src, j + cntd * 1);
          x2 = packing_access::load_column(src, j + cntd * 2);
          x3 = packing_access::load_column(src, j + cntd * 3);

          /*
           * 0:  0 16  1 17  2 18  3 19
           * 1:  8 24  9 25 10 26 11 27
           * 2:  4 20  5 21  6 22  7 23
           * 3: 12 28 13 29 14 30 15 31
           */
          y0 = avx512::zip1(x0, x2);
          y1 = avx512::zip1(x1, x3);
          y2 = avx512::zip2(x0, x2);
          y3 = avx512::zip2(x1, x3);

          modmul_type::butterfly_forward(y0, y1, omega_i, omega_i_precomp);
          modmul_type::butterfly_forward(y2, y3, omega_i_n4,
                                         omega_i_n4_precomp);

          modmul_type::butterfly_forward(y0, y2, omega_2i, omega_2i_precomp);
          modmul_type::butterfly_forward(y1, y3, omega_2i, omega_2i_precomp);

          /*
           * 0:  0  1  2  3  4  5  6  7
           * 1:  8  9 10 11 12 13 14 15
           * 2: 16 17 18 19 20 21 22 23
           * 3: 24 25 26 27 28 29 30 31
           */
          x0 = avx512::uzp1(y0, y2);
          x1 = avx512::uzp1(y1, y3);
          x2 = avx512::uzp2(y0, y2);
          x3 = avx512::uzp2(y1, y3);

          packing_access::store_column(dst, j + cntd * 0, x0);
          packing_access::store_column(dst, j + cntd * 1, x1);
          packing_access::store_column(dst, j + cntd * 2, x2);
          packing_access::store_column(dst, j + cntd * 3, x3);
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

      const std::uint64_t omega_n41{modulus_type::get_root_inverse(4)};
      const std::uint64_t omega_n_1{modulus_type::get_root_inverse(n)},
          omega_n_2{modulus_type::get_root_inverse(n / 2)};
      if (n / 4 >= cntd) {
        if (!store_precomputation) {
          if constexpr (twiddle_packed) {
            std::vector<std::uint64_t> values;
            for (const std::uint64_t omega : {
                     modulus_type::get_root_inverse(n / cntd),
                     modulus_type::get_root_inverse(n / 2 / cntd),
                 }) {
              const std::uint64_t w{modmul_type::to_montgomery(omega)};
              values.push_back(w);
              values.push_back(modmul_type::precompute(w));
            }
            packing_access::append_twiddle_values(aux, values);
          } else {
            for (std::uint64_t omega : {
                     modulus_type::get_root_inverse(n / cntd),
                     modulus_type::get_root_inverse(n / 2 / cntd),
                 }) {
              precompute(1, omega, {}, true);
            }
          }
        }

        std::uint64_t omega_n_1i_n40{1}, omega_n_1i_n41{omega_n41},
            omega_n_2i_n20{1};
        for (std::uint64_t i{}; i < n / 4; i += cntd) {
          if (i == 0 || store_precomputation) {
            precompute(cntd, omega_n_2i_n20, omega_n_2, store_precomputation);
            precompute(cntd, omega_n_1i_n40, omega_n_1, store_precomputation);
            precompute(cntd, omega_n_1i_n41, omega_n_1, store_precomputation);
          }
        }
      } else if (n == 4) {
        if (m < cntd * 4) {
          throw std::invalid_argument{"AVX-512 vector length is too large"};
        }
        if constexpr (inverse_factor == 1) {
          std::uint64_t omega_n_1i{omega_n_1};
          precompute(1, omega_n_1i, {}, true);
        } else {
          const std::uint64_t m_inv{modulus_type::invert(inverse_factor)};
          if constexpr (twiddle_packed) {
            const std::uint64_t w0{modmul_type::to_montgomery(m_inv)};
            const std::uint64_t w1{modmul_type::to_montgomery(
                modulus_type::multiply(omega_n_1, m_inv))};
            const std::vector<std::uint64_t> values{
                w0, modmul_type::precompute(w0), w1,
                modmul_type::precompute(w1)};
            packing_access::append_twiddle_values(aux, values);
          } else {
            std::uint64_t m_inv_i{m_inv};
            precompute(1, m_inv_i, {}, true);
            std::uint64_t omega_n_1i_m_inv{
                modulus_type::multiply(omega_n_1, m_inv)};
            precompute(1, omega_n_1i_m_inv, {}, true);
          }
        }
      } else if (n == 16) {
        if (m < cntd * 4) {
          throw std::invalid_argument{"AVX-512 vector length is too large"};
        }
        std::uint64_t omega_n_1i_n40{1};
        precompute(4, omega_n_1i_n40, omega_n_1, true);
        std::uint64_t omega_n_1i_n41{omega_n41};
        precompute(4, omega_n_1i_n41, omega_n_1, true);
        std::uint64_t omega_2i_n20{1};
        precompute(4, omega_2i_n20, omega_n_2, true);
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

      if constexpr (n / 4 >= cntd) {
        __m512i omega_n_cntd{}, omega_n_cntd_precomp{}, omega_n_2cntd{},
            omega_n_2cntd_precomp{};
        if constexpr (!store_precomputation) {
          packing_access::broadcast_twiddle(aux, omega_n_cntd,
                                            omega_n_cntd_precomp, omega_n_2cntd,
                                            omega_n_2cntd_precomp);
        }
        if constexpr (store_precomputation) {
          const std::byte *const aux_orig{aux};
          for (std::uint64_t j{}; j < m; j += n) {
            aux = aux_orig;

            __m512i omega_n_1i_n40, omega_n_1i_n40_precomp, omega_n_1i_n41,
                omega_n_1i_n41_precomp, omega_n_2i_n20, omega_n_2i_n20_precomp;
            for (std::uint64_t i{}; i < n / 4; i += cntd) {
              __m512i x0, x1, x2, x3;
              x0 = packing_access::load_column(src, i + j + n / 4 * 0);
              x1 = packing_access::load_column(src, i + j + n / 4 * 1);
              x2 = packing_access::load_column(src, i + j + n / 4 * 2);
              x3 = packing_access::load_column(src, i + j + n / 4 * 3);

              load_or_precompute(omega_n_2i_n20, omega_n_2i_n20_precomp, i == 0,
                                 omega_n_2cntd, omega_n_2cntd_precomp);

              modmul_type::butterfly_inverse(x0, x1, omega_n_2i_n20,
                                             omega_n_2i_n20_precomp);
              modmul_type::butterfly_inverse(x2, x3, omega_n_2i_n20,
                                             omega_n_2i_n20_precomp);

              load_or_precompute(omega_n_1i_n40, omega_n_1i_n40_precomp, i == 0,
                                 omega_n_cntd, omega_n_cntd_precomp);
              load_or_precompute(omega_n_1i_n41, omega_n_1i_n41_precomp, i == 0,
                                 omega_n_cntd, omega_n_cntd_precomp);

              modmul_type::butterfly_inverse(x0, x2, omega_n_1i_n40,
                                             omega_n_1i_n40_precomp);
              modmul_type::butterfly_inverse(x1, x3, omega_n_1i_n41,
                                             omega_n_1i_n41_precomp);

              packing_access::store_column(dst, i + j + n / 4 * 0, x0);
              packing_access::store_column(dst, i + j + n / 4 * 1, x1);
              packing_access::store_column(dst, i + j + n / 4 * 2, x2);
              packing_access::store_column(dst, i + j + n / 4 * 3, x3);
            }
          }

        } else {
          constexpr std::uint64_t j_tile{get_j_tile()};
          const std::byte *const aux_orig{aux};

          /* Update each twiddle before loading the data vectors for the tile.
           */
          for (std::uint64_t j_base{}; j_base < m; j_base += n * j_tile) {
            aux = aux_orig;

            __m512i omega_n_1i_n40, omega_n_1i_n40_precomp, omega_n_1i_n41,
                omega_n_1i_n41_precomp, omega_n_2i_n20, omega_n_2i_n20_precomp;
            for (std::uint64_t i{}; i < n / 4; i += cntd) {
              load_or_precompute(omega_n_2i_n20, omega_n_2i_n20_precomp, i == 0,
                                 omega_n_2cntd, omega_n_2cntd_precomp);
              load_or_precompute(omega_n_1i_n40, omega_n_1i_n40_precomp, i == 0,
                                 omega_n_cntd, omega_n_cntd_precomp);
              load_or_precompute(omega_n_1i_n41, omega_n_1i_n41_precomp, i == 0,
                                 omega_n_cntd, omega_n_cntd_precomp);

              for (std::uint64_t j{j_base}; j < j_base + n * j_tile; j += n) {
                __m512i x0, x1, x2, x3;
                x0 = packing_access::load_column(src, i + j + n / 4 * 0);
                x1 = packing_access::load_column(src, i + j + n / 4 * 1);
                x2 = packing_access::load_column(src, i + j + n / 4 * 2);
                x3 = packing_access::load_column(src, i + j + n / 4 * 3);

                modmul_type::butterfly_inverse(x0, x1, omega_n_2i_n20,
                                               omega_n_2i_n20_precomp);
                modmul_type::butterfly_inverse(x2, x3, omega_n_2i_n20,
                                               omega_n_2i_n20_precomp);
                modmul_type::butterfly_inverse(x0, x2, omega_n_1i_n40,
                                               omega_n_1i_n40_precomp);
                modmul_type::butterfly_inverse(x1, x3, omega_n_1i_n41,
                                               omega_n_1i_n41_precomp);

                packing_access::store_column(dst, i + j + n / 4 * 0, x0);
                packing_access::store_column(dst, i + j + n / 4 * 1, x1);
                packing_access::store_column(dst, i + j + n / 4 * 2, x2);
                packing_access::store_column(dst, i + j + n / 4 * 3, x3);
              }
            }
          }
        }
      } else if constexpr (n == 4) {
        if constexpr (inverse_factor == 1) {
          __m512i omega41, omega41_precomp;
          packing_access::broadcast_twiddle(aux, omega41, omega41_precomp);

          for (std::uint64_t j{}; j < m; j += cntd * 4) {
            __m512i x0, x1, x2, x3;
            x0 = packing_access::load_column(src, j + cntd * 0);
            x1 = packing_access::load_column(src, j + cntd * 1);
            x2 = packing_access::load_column(src, j + cntd * 2);
            x3 = packing_access::load_column(src, j + cntd * 3);
            avx512::deinterleave(x0, x1, x2, x3);

            modmul_type::butterfly_forward(x0, x1);
            modmul_type::butterfly_forward(x2, x3, omega41, omega41_precomp);

            modmul_type::butterfly_forward(x0, x2);
            modmul_type::butterfly_forward(x1, x3);

            avx512::interleave(x0, x1, x2, x3);
            packing_access::store_column(dst, j + cntd * 0, x0);
            packing_access::store_column(dst, j + cntd * 1, x1);
            packing_access::store_column(dst, j + cntd * 2, x2);
            packing_access::store_column(dst, j + cntd * 3, x3);
          }
        } else {
          __m512i m_inv, m_inv_precomp, omega41_m_inv, omega41_m_inv_precomp;
          packing_access::broadcast_twiddle(
              aux, m_inv, m_inv_precomp, omega41_m_inv, omega41_m_inv_precomp);

          for (std::uint64_t j{}; j < m; j += cntd * 4) {
            __m512i x0, x1, x2, x3;
            x0 = packing_access::load_column(src, j + cntd * 0);
            x1 = packing_access::load_column(src, j + cntd * 1);
            x2 = packing_access::load_column(src, j + cntd * 2);
            x3 = packing_access::load_column(src, j + cntd * 3);
            avx512::deinterleave(x0, x1, x2, x3);

            modmul_type::butterfly_forward(x0, x1, m_inv, m_inv_precomp);
            modmul_type::butterfly_forward(x2, x3, omega41_m_inv,
                                           omega41_m_inv_precomp);

            modmul_type::butterfly_forward(x0, x2, m_inv, m_inv_precomp, m_inv,
                                           m_inv_precomp);
            modmul_type::butterfly_forward(x1, x3);

            avx512::interleave(x0, x1, x2, x3);
            packing_access::store_column(dst, j + cntd * 0, x0);
            packing_access::store_column(dst, j + cntd * 1, x1);
            packing_access::store_column(dst, j + cntd * 2, x2);
            packing_access::store_column(dst, j + cntd * 3, x3);
          }
        }
      } else if constexpr (n == 16) {
        __m512i omega_i, omega_i_precomp, omega_i_n4, omega_i_n4_precomp,
            omega_2i, omega_2i_precomp;
        if constexpr (cntd == 8) {
          omega_i = packing_access::load_twiddle(aux);
          omega_i_precomp = avx512::zip2(omega_i, omega_i);
          omega_i = avx512::zip1(omega_i, omega_i);

          omega_i_n4 = packing_access::load_twiddle(aux);
          omega_i_n4_precomp = avx512::zip2(omega_i_n4, omega_i_n4);
          omega_i_n4 = avx512::zip1(omega_i_n4, omega_i_n4);

          omega_2i = packing_access::load_twiddle(aux);
          omega_2i_precomp = avx512::zip2(omega_2i, omega_2i);
          omega_2i = avx512::zip1(omega_2i, omega_2i);
        } else {
          throw std::invalid_argument{"Unsupported AVX-512 vector length"};
        }

        for (std::uint64_t j{}; j < m; j += cntd * 4) {
          __m512i x0, x1, x2, x3;
          __m512i y0, y1, y2, y3;

          /*
           * 0:  0  1  2  3  4  5  6  7
           * 1:  8  9 10 11 12 13 14 15
           * 2: 16 17 18 19 20 21 22 23
           * 3: 24 25 26 27 28 29 30 31
           */
          x0 = packing_access::load_column(src, j + cntd * 0);
          x1 = packing_access::load_column(src, j + cntd * 1);
          x2 = packing_access::load_column(src, j + cntd * 2);
          x3 = packing_access::load_column(src, j + cntd * 3);

          /*
           * 0:  0 16  1 17  2 18  3 19
           * 1:  8 24  9 25 10 26 11 27
           * 2:  4 20  5 21  6 22  7 23
           * 3: 12 28 13 29 14 30 15 31
           */
          y0 = avx512::zip1(x0, x2);
          y1 = avx512::zip1(x1, x3);
          y2 = avx512::zip2(x0, x2);
          y3 = avx512::zip2(x1, x3);

          modmul_type::butterfly_inverse(y0, y2, omega_2i, omega_2i_precomp);
          modmul_type::butterfly_inverse(y1, y3, omega_2i, omega_2i_precomp);

          modmul_type::butterfly_inverse(y0, y1, omega_i, omega_i_precomp);
          modmul_type::butterfly_inverse(y2, y3, omega_i_n4,
                                         omega_i_n4_precomp);

          /*
           * 0:  0  1  2  3  4  5  6  7
           * 1:  8  9 10 11 12 13 14 15
           * 2: 16 17 18 19 20 21 22 23
           * 3: 24 25 26 27 28 29 30 31
           */
          x0 = avx512::uzp1(y0, y2);
          x1 = avx512::uzp1(y1, y3);
          x2 = avx512::uzp2(y0, y2);
          x3 = avx512::uzp2(y1, y3);

          packing_access::store_column(dst, j + cntd * 0, x0);
          packing_access::store_column(dst, j + cntd * 1, x1);
          packing_access::store_column(dst, j + cntd * 2, x2);
          packing_access::store_column(dst, j + cntd * 3, x3);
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

#endif /* SVENTT_LAYER_AVX512_RADIX_FOUR_HPP_INCLUDED */

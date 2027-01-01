// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2025 Yukimasa Sugizaki

#ifndef SVENTT_LAYER_AVX512_RADIX_TWO_HPP_INCLUDED
#define SVENTT_LAYER_AVX512_RADIX_TWO_HPP_INCLUDED

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include <immintrin.h>

#include "sventt/common/avx512.hpp"
#include "sventt/layer/avx512/packing.hpp"
#include "sventt/options.hpp"

namespace sventt {

struct RadixTwoAVX512 : option::AVX512RadixVectorMixin {
  template <auto Options = OptionSet{}> class Layer {
    static_assert(validate_options_v<Options, RadixTwoAVX512::option_keys>,
                  "invalid option passed to RadixTwoAVX512");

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
          throw std::invalid_argument{"AVX-512 vector length is too large"};
        }
      } else if (n == 4) {
        if (m < cntd * 4) {
          throw std::invalid_argument{"AVX-512 vector length is too large"};
        }
        const std::uint64_t omega_n{modulus_type::get_root_forward(n)};
        std::uint64_t omega_n_i{omega_n};
        precompute(1, omega_n_i, {}, true);
      } else if (n == 8) {
        if (m < cntd * 8) {
          throw std::invalid_argument{"AVX-512 vector length is too large"};
        }
        const std::uint64_t omega_n{modulus_type::get_root_forward(n)};
        std::uint64_t omega_n_i{omega_n};
        std::vector<std::uint64_t> values;
        for (std::uint64_t i{}; i < 3; ++i) {
          const std::uint64_t w{modmul_type::to_montgomery(omega_n_i)};
          values.push_back(w);
          values.push_back(modmul_type::precompute(w));
          omega_n_i = modulus_type::multiply(omega_n_i, omega_n);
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

      /* If the stride of butterflies is large enough for vector length... */
      if constexpr (n / 2 >= cntd) {
        __m512i omega_n_cntd{}, omega_n_cntd_precomp{};
        if constexpr (!store_precomputation) {
          packing_access::broadcast_twiddle(aux, omega_n_cntd,
                                            omega_n_cntd_precomp);
        }

        const std::byte *const aux_orig{aux};
        for (std::uint64_t j{}; j < m; j += n) {
          aux = aux_orig;

          __m512i omega_n_i, omega_n_i_precomp;
          for (std::uint64_t i{}; i < n / 2; i += cntd) {
            __m512i x0, x1;
            x0 = packing_access::load_column(src, i + j + n / 2 * 0);
            x1 = packing_access::load_column(src, i + j + n / 2 * 1);

            load_or_precompute(omega_n_i, omega_n_i_precomp, i == 0,
                               omega_n_cntd, omega_n_cntd_precomp);

            modmul_type::butterfly_forward(x0, x1, omega_n_i,
                                           omega_n_i_precomp);

            packing_access::store_column(dst, i + j + n / 2 * 0, x0);
            packing_access::store_column(dst, i + j + n / 2 * 1, x1);
          }
        }
      } else if constexpr (n == 2) {
        for (std::uint64_t j{}; j < m; j += cntd * 2) {
          __m512i x0, x1;
          packing_access::template load_and_deinterleave_columns<0>(src, j, x0,
                                                                    x1);

          modmul_type::butterfly_forward(x0, x1);

          packing_access::template interleave_and_store_columns<1>(dst, j, x0,
                                                                   x1);
        }
      } else if constexpr (n == 4) {
        __m512i omega_n_1, omega_n_1_precomp;
        packing_access::broadcast_twiddle(aux, omega_n_1, omega_n_1_precomp);

        for (std::uint64_t j{}; j < m; j += cntd * 4) {
          __m512i x0, x1, x2, x3;
          packing_access::template load_and_deinterleave_columns<1>(src, j, x0,
                                                                    x1, x2, x3);

          modmul_type::butterfly_forward(x0, x2);
          modmul_type::butterfly_forward(x1, x3, omega_n_1, omega_n_1_precomp);

          packing_access::template interleave_and_store_columns<2>(dst, j, x0,
                                                                   x1, x2, x3);
        }
      } else if constexpr (n == 8) {
        __m512i omega_n_1, omega_n_1_precomp, omega_n_2, omega_n_2_precomp,
            omega_n_3, omega_n_3_precomp;
        packing_access::broadcast_twiddle(aux, omega_n_1, omega_n_1_precomp,
                                          omega_n_2, omega_n_2_precomp,
                                          omega_n_3, omega_n_3_precomp);

        for (std::uint64_t j{}; j < m; j += cntd * 8) {
          __m512i x0, x1, x2, x3, x4, x5, x6, x7;
          packing_access::template load_and_deinterleave_columns<1>(
              src, j, x0, x1, x2, x3, x4, x5, x6, x7);

          modmul_type::butterfly_forward(x0, x4);
          modmul_type::butterfly_forward(x1, x5, omega_n_1, omega_n_1_precomp);
          modmul_type::butterfly_forward(x2, x6, omega_n_2, omega_n_2_precomp);
          modmul_type::butterfly_forward(x3, x7, omega_n_3, omega_n_3_precomp);

          packing_access::template interleave_and_store_columns<2>(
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
          throw std::invalid_argument{"AVX-512 vector length is too large"};
        }
        if constexpr (inverse_factor != 1) {
          std::uint64_t m_inv{modulus_type::invert(inverse_factor)};
          precompute(1, m_inv, {}, true);
        }
      } else if (n == 4) {
        if (m < cntd * 4) {
          throw std::invalid_argument{"AVX-512 vector length is too large"};
        }
        const std::uint64_t omega_n{modulus_type::get_root_inverse(n)};
        std::uint64_t omega_n_i{omega_n};
        precompute(1, omega_n_i, {}, true);
      } else if (n == 8) {
        if (m < cntd * 8) {
          throw std::invalid_argument{"AVX-512 vector length is too large"};
        }
        const std::uint64_t omega_n{modulus_type::get_root_inverse(n)};
        std::uint64_t omega_n_i{omega_n};
        std::vector<std::uint64_t> values;
        for (std::uint64_t i{}; i < 3; ++i) {
          const std::uint64_t w{modmul_type::to_montgomery(omega_n_i)};
          values.push_back(w);
          values.push_back(modmul_type::precompute(w));
          omega_n_i = modulus_type::multiply(omega_n_i, omega_n);
        }
        packing_access::append_twiddle_values(aux, values);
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

      if constexpr (n / 2 >= cntd) {
        __m512i omega_n_cntd{}, omega_n_cntd_precomp{};
        if constexpr (!store_precomputation) {
          packing_access::broadcast_twiddle(aux, omega_n_cntd,
                                            omega_n_cntd_precomp);
        }

        const std::byte *const aux_orig{aux};
        for (std::uint64_t j{}; j < m; j += n) {
          aux = aux_orig;

          __m512i omega_n_i, omega_n_i_precomp;
          for (std::uint64_t i{}; i < n / 2; i += cntd) {
            __m512i x0, x1;
            x0 = packing_access::load_column(src, i + j + n / 2 * 0);
            x1 = packing_access::load_column(src, i + j + n / 2 * 1);

            load_or_precompute(omega_n_i, omega_n_i_precomp, i == 0,
                               omega_n_cntd, omega_n_cntd_precomp);

            modmul_type::butterfly_inverse(x0, x1, omega_n_i,
                                           omega_n_i_precomp);

            packing_access::store_column(dst, i + j + n / 2 * 0, x0);
            packing_access::store_column(dst, i + j + n / 2 * 1, x1);
          }
        }
      } else if constexpr (n == 2) {
        if constexpr (inverse_factor == 1) {
          for (std::uint64_t j{}; j < m; j += cntd * 2) {
            __m512i x0, x1;
            packing_access::template load_and_deinterleave_columns<0>(src, j,
                                                                      x0, x1);

            modmul_type::butterfly_inverse(x0, x1);

            packing_access::template interleave_and_store_columns<1>(dst, j, x0,
                                                                     x1);
          }
        } else {
          __m512i m_inv, m_inv_precomp;
          packing_access::broadcast_twiddle(aux, m_inv, m_inv_precomp);

          for (std::uint64_t j{}; j < m; j += cntd * 2) {
            __m512i x0, x1;
            packing_access::template load_and_deinterleave_columns<0>(src, j,
                                                                      x0, x1);

            modmul_type::butterfly_forward(x0, x1, m_inv, m_inv_precomp, m_inv,
                                           m_inv_precomp);

            packing_access::template interleave_and_store_columns<1>(dst, j, x0,
                                                                     x1);
          }
        }
      } else if constexpr (n == 4) {
        __m512i omega_n_1, omega_n_1_precomp;
        packing_access::broadcast_twiddle(aux, omega_n_1, omega_n_1_precomp);

        for (std::uint64_t j{}; j < m; j += cntd * 4) {
          __m512i x0, x1, x2, x3;
          packing_access::template load_and_deinterleave_columns<1>(src, j, x0,
                                                                    x1, x2, x3);

          modmul_type::butterfly_inverse(x0, x2);
          modmul_type::butterfly_inverse(x1, x3, omega_n_1, omega_n_1_precomp);

          packing_access::template interleave_and_store_columns<2>(dst, j, x0,
                                                                   x1, x2, x3);
        }
      } else if constexpr (n == 8) {
        __m512i omega_n_1, omega_n_1_precomp, omega_n_2, omega_n_2_precomp,
            omega_n_3, omega_n_3_precomp;
        packing_access::broadcast_twiddle(aux, omega_n_1, omega_n_1_precomp,
                                          omega_n_2, omega_n_2_precomp,
                                          omega_n_3, omega_n_3_precomp);

        for (std::uint64_t j{}; j < m; j += cntd * 8) {
          __m512i x0, x1, x2, x3, x4, x5, x6, x7;
          packing_access::template load_and_deinterleave_columns<1>(
              src, j, x0, x1, x2, x3, x4, x5, x6, x7);

          modmul_type::butterfly_inverse(x0, x4);
          modmul_type::butterfly_inverse(x1, x5, omega_n_1, omega_n_1_precomp);
          modmul_type::butterfly_inverse(x2, x6, omega_n_2, omega_n_2_precomp);
          modmul_type::butterfly_inverse(x3, x7, omega_n_3, omega_n_3_precomp);

          packing_access::template interleave_and_store_columns<2>(
              dst, j, x0, x1, x2, x3, x4, x5, x6, x7);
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

#endif /* SVENTT_LAYER_AVX512_RADIX_TWO_HPP_INCLUDED */

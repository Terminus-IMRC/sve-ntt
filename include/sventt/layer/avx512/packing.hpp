// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2026 Yukimasa Sugizaki

#ifndef SVENTT_LAYER_AVX512_PACKING_HPP_INCLUDED
#define SVENTT_LAYER_AVX512_PACKING_HPP_INCLUDED

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <vector>

#include <immintrin.h>

#include "sventt/common/avx512.hpp"

namespace sventt {
namespace avx512 {
namespace layer_packing {

template <class column_packing_type, class twiddle_packing_type> struct Access {
  static inline __m512i load_column(const std::uint64_t *const src,
                                    const std::uint64_t index) noexcept {
    if constexpr (std::is_void_v<column_packing_type>) {
      return load(&src[index]);
    } else {
      const std::uint64_t offset{(index / cntd) *
                                 column_packing_type::vector_packed_bytes};
      return column_packing_type::load_vector(
          reinterpret_cast<const std::byte *>(src) + offset);
    }
  }

  static inline void store_column(std::uint64_t *const dst,
                                  const std::uint64_t index,
                                  const __m512i x) noexcept {
    if constexpr (std::is_void_v<column_packing_type>) {
      store(&dst[index], x);
    } else {
      const std::uint64_t offset{(index / cntd) *
                                 column_packing_type::vector_packed_bytes};
      column_packing_type::store_vector(
          reinterpret_cast<std::byte *>(dst) + offset, x);
    }
  }

  static inline __m512i load_twiddle(const std::byte *&aux) noexcept {
    if constexpr (std::is_void_v<twiddle_packing_type>) {
      const __m512i x{load(reinterpret_cast<const std::uint64_t *>(aux))};
      aux += cntd * sizeof(std::uint64_t);
      return x;
    } else {
      const __m512i x{twiddle_packing_type::load_vector(aux)};
      aux += twiddle_packing_type::vector_packed_bytes;
      return x;
    }
  }

  template <class... vector_types>
  static inline void broadcast_twiddle(const std::byte *&aux,
                                       vector_types &...xs) noexcept {
    if constexpr (std::is_void_v<twiddle_packing_type>) {
      const auto *const values{reinterpret_cast<const std::uint64_t *>(aux)};
      std::uint64_t i{};
      ((xs = set1(values[i++])), ...);
      aux += i * sizeof(std::uint64_t);
    } else {
      const __m512i chunk{twiddle_packing_type::load_vector(aux)};
      aux += twiddle_packing_type::vector_packed_bytes;
      alignas(64) std::uint64_t lanes[cntd];
      store(lanes, chunk);
      std::uint64_t i{};
      ((xs = set1(lanes[i++])), ...);
    }
  }

  template <class vector_type>
  static void append_twiddle_values(vector_type &aux,
                                    const std::vector<std::uint64_t> &values) {
    if constexpr (std::is_void_v<twiddle_packing_type>) {
      for (const std::uint64_t value : values) {
        aux.push_back(value);
      }
    } else {
      const std::uint64_t padded_count{(values.size() + cntd - 1) / cntd *
                                       cntd};
      constexpr std::uint64_t word_count{
          twiddle_packing_type::vector_packed_bytes / sizeof(std::uint64_t)};
      for (std::uint64_t base{}; base < padded_count; base += cntd) {
        alignas(64) std::uint64_t lanes[cntd]{};
        for (std::uint64_t i{}; i < cntd && base + i < values.size(); ++i) {
          lanes[i] = values[base + i];
        }

        alignas(64) std::array<std::byte, 64> bytes{};
        twiddle_packing_type::store_vector(bytes.data(), load(lanes));
        const auto words{std::bit_cast<std::array<std::uint64_t, 8>>(bytes)};
        for (std::uint64_t word{}; word < word_count; ++word) {
          aux.push_back(words[word]);
        }
      }
    }
  }

  template <std::uint64_t num_shuffle_stages, class... vector_types>
  static inline void
  load_and_deinterleave_columns(const std::uint64_t *const src,
                                const std::uint64_t index,
                                vector_types &...xs) noexcept {
    if constexpr (std::is_void_v<column_packing_type>) {
      load_and_deinterleave<num_shuffle_stages>(xs..., &src[index]);
    } else {
      std::uint64_t i{};
      ((xs = load_column(src, index + cntd * i++)), ...);
      deinterleave(xs...);
    }
  }

  template <std::uint64_t num_shuffle_stages, class... vector_types>
  static inline void
  interleave_and_store_columns(std::uint64_t *const dst,
                               const std::uint64_t index,
                               vector_types &...xs) noexcept {
    if constexpr (std::is_void_v<column_packing_type>) {
      interleave_and_store<num_shuffle_stages>(&dst[index], xs...);
    } else {
      interleave(xs...);
      std::uint64_t i{};
      ((store_column(dst, index + cntd * i++, xs)), ...);
    }
  }
};

} // namespace layer_packing
} // namespace avx512
} // namespace sventt

#endif /* SVENTT_LAYER_AVX512_PACKING_HPP_INCLUDED */

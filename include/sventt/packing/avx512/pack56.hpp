// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2026 Yukimasa Sugizaki

#ifndef SVENTT_PACKING_AVX512_PACK56_HPP_INCLUDED
#define SVENTT_PACKING_AVX512_PACK56_HPP_INCLUDED

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

#include <immintrin.h>

namespace sventt {
namespace avx512 {
namespace packing_detail {

inline constexpr std::uint64_t pack56_store_mask{(UINT64_C(1) << 56) - 1};
inline constexpr std::uint64_t unpack56_keep_mask{
    UINT64_C(0x7f7f'7f7f'7f7f'7f7f)};

inline constexpr std::array<std::uint8_t, 64> make_pack56_index(void) {
  std::array<std::uint8_t, 64> index{};
  for (std::uint64_t dst_byte{}; dst_byte < 56; ++dst_byte) {
    index[dst_byte] = dst_byte + dst_byte / 7;
  }
  return index;
}

inline constexpr std::array<std::uint8_t, 64> make_unpack56_index(void) {
  std::array<std::uint8_t, 64> index{};
  for (std::uint64_t lane{}; lane < 8; ++lane) {
    for (std::uint64_t byte{}; byte < 7; ++byte) {
      index[lane * 8 + byte] = lane * 7 + byte;
    }
  }
  return index;
}

alignas(64) inline constexpr std::array<std::uint8_t, 64> pack56_index{
    make_pack56_index()};
alignas(64) inline constexpr std::array<std::uint8_t, 64> unpack56_index{
    make_unpack56_index()};

} // namespace packing_detail
} // namespace avx512

/*
 * Packs eight unsigned 56-bit values into seven contiguous 64-bit words and
 * unpacks them back. Each value is stored as seven little-endian bytes, so the
 * packed buffer has no padding between values. Bits 63:56 of an input value
 * are ignored, and the high byte of every unpacked value is zero.
 *
 * Buffers are treated as byte arrays and may be unaligned. Group operations
 * read and write exactly bytes_per_group bytes per group. The count-based
 * operations store a whole padded final group: unused input lanes are packed
 * as zero, and unpack writes only count values. Input and output buffers must
 * not overlap.
 */
class Packing56AVX512 {

public:
  static constexpr std::uint64_t values_per_group{8};
  static constexpr std::uint64_t words_per_group{7};
  static constexpr std::uint64_t bytes_per_group{56};

  static constexpr std::uint64_t
  num_groups(const std::uint64_t count) noexcept {
    return (count + values_per_group - 1) / values_per_group;
  }

  static constexpr std::uint64_t
  packed_words(const std::uint64_t count) noexcept {
    return num_groups(count) * words_per_group;
  }

  static constexpr std::uint64_t
  packed_bytes(const std::uint64_t count) noexcept {
    return num_groups(count) * bytes_per_group;
  }

  static inline __m512i pack_vector(const __m512i x) noexcept {
    const __m512i index{
        _mm512_load_si512(avx512::packing_detail::pack56_index.data())};
    return _mm512_permutexvar_epi8(index, x);
  }

  static inline __m512i unpack_vector(const __m512i x) noexcept {
    const __m512i index{
        _mm512_load_si512(avx512::packing_detail::unpack56_index.data())};
    const __mmask64 keep_mask{avx512::packing_detail::unpack56_keep_mask};
    return _mm512_maskz_permutexvar_epi8(keep_mask, index, x);
  }

  static inline void pack_group(std::byte *const dst,
                                const std::uint64_t *const src) noexcept {
    const __m512i x{_mm512_loadu_si512(src)};
    const __m512i packed{pack_vector(x)};
    const __mmask64 store_mask{avx512::packing_detail::pack56_store_mask};
    _mm512_mask_storeu_epi8(dst, store_mask, packed);
  }

  static inline void pack_group(std::uint64_t *const dst,
                                const std::uint64_t *const src) noexcept {
    pack_group(reinterpret_cast<std::byte *>(dst), src);
  }

  static inline void unpack_group(std::uint64_t *const dst,
                                  const std::byte *const src) noexcept {
    const __mmask64 load_mask{avx512::packing_detail::pack56_store_mask};
    const __m512i packed{_mm512_maskz_loadu_epi8(load_mask, src)};
    _mm512_storeu_si512(dst, unpack_vector(packed));
  }

  static inline void unpack_group(std::uint64_t *const dst,
                                  const std::uint64_t *const src) noexcept {
    unpack_group(dst, reinterpret_cast<const std::byte *>(src));
  }

  static inline void pack_groups(std::byte *const dst,
                                 const std::uint64_t *const src,
                                 const std::uint64_t num_groups) noexcept {
    for (std::uint64_t group{}; group < num_groups; ++group) {
      pack_group(&dst[group * bytes_per_group], &src[group * values_per_group]);
    }
  }

  static inline void pack_groups(std::uint64_t *const dst,
                                 const std::uint64_t *const src,
                                 const std::uint64_t num_groups) noexcept {
    pack_groups(reinterpret_cast<std::byte *>(dst), src, num_groups);
  }

  static inline void unpack_groups(std::uint64_t *const dst,
                                   const std::byte *const src,
                                   const std::uint64_t num_groups) noexcept {
    for (std::uint64_t group{}; group < num_groups; ++group) {
      unpack_group(&dst[group * values_per_group],
                   &src[group * bytes_per_group]);
    }
  }

  static inline void unpack_groups(std::uint64_t *const dst,
                                   const std::uint64_t *const src,
                                   const std::uint64_t num_groups) noexcept {
    unpack_groups(dst, reinterpret_cast<const std::byte *>(src), num_groups);
  }

  static inline void pack(std::byte *const dst, const std::uint64_t *const src,
                          const std::uint64_t count) noexcept {
    const std::uint64_t groups{count / values_per_group};
    pack_groups(dst, src, groups);

    const std::uint64_t tail{count % values_per_group};
    if (tail != 0) {
      std::array<std::uint64_t, values_per_group> last{};
      std::copy_n(&src[groups * values_per_group], tail, last.begin());
      pack_group(&dst[groups * bytes_per_group], last.data());
    }
  }

  static inline void pack(std::uint64_t *const dst,
                          const std::uint64_t *const src,
                          const std::uint64_t count) noexcept {
    pack(reinterpret_cast<std::byte *>(dst), src, count);
  }

  static inline void unpack(std::uint64_t *const dst,
                            const std::byte *const src,
                            const std::uint64_t count) noexcept {
    const std::uint64_t groups{count / values_per_group};
    unpack_groups(dst, src, groups);

    const std::uint64_t tail{count % values_per_group};
    if (tail != 0) {
      std::array<std::uint64_t, values_per_group> last{};
      unpack_group(last.data(), &src[groups * bytes_per_group]);
      std::copy_n(last.begin(), tail, &dst[groups * values_per_group]);
    }
  }

  static inline void unpack(std::uint64_t *const dst,
                            const std::uint64_t *const src,
                            const std::uint64_t count) noexcept {
    unpack(dst, reinterpret_cast<const std::byte *>(src), count);
  }
};

} // namespace sventt

#endif /* SVENTT_PACKING_AVX512_PACK56_HPP_INCLUDED */

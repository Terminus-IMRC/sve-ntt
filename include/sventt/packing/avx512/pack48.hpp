// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2026 Yukimasa Sugizaki

#ifndef SVENTT_PACKING_AVX512_PACK48_HPP_INCLUDED
#define SVENTT_PACKING_AVX512_PACK48_HPP_INCLUDED

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

#include <immintrin.h>

namespace sventt {
namespace avx512 {
namespace packing_detail {

inline constexpr std::uint64_t pack48_store_mask24{(UINT64_C(1) << 24) - 1};
inline constexpr std::uint64_t pack48_store_mask48{(UINT64_C(1) << 48) - 1};
inline constexpr std::uint32_t unpack48_keep_mask32{UINT32_C(0x3f3f'3f3f)};
inline constexpr std::uint64_t unpack48_keep_mask64{
    UINT64_C(0x3f3f'3f3f'3f3f'3f3f)};

inline constexpr std::array<std::uint8_t, 32> make_pack48_index4(void) {
  std::array<std::uint8_t, 32> index{};
  for (std::uint64_t word{}; word < 3; ++word) {
    for (std::uint64_t byte{}; byte < 6; ++byte) {
      index[word * 8 + byte] = word * 8 + byte;
    }
    for (std::uint64_t byte{}; byte < 2; ++byte) {
      index[word * 8 + 6 + byte] = 24 + word * 2 + byte;
    }
  }
  return index;
}

inline constexpr std::array<std::uint8_t, 32> make_unpack48_index4(void) {
  std::array<std::uint8_t, 32> index{};
  for (std::uint64_t lane{}; lane < 3; ++lane) {
    for (std::uint64_t byte{}; byte < 6; ++byte) {
      index[lane * 8 + byte] = lane * 8 + byte;
    }
  }
  for (std::uint64_t byte{}; byte < 6; ++byte) {
    index[24 + byte] = (byte / 2) * 8 + 6 + byte % 2;
  }
  return index;
}

inline constexpr std::array<std::uint8_t, 64> make_pack48_index8(void) {
  const std::array<std::uint8_t, 32> index4{make_pack48_index4()};
  std::array<std::uint8_t, 64> index{};
  for (std::uint64_t group{}; group < 2; ++group) {
    for (std::uint64_t byte{}; byte < 24; ++byte) {
      index[group * 24 + byte] = group * 32 + index4[byte];
    }
  }
  return index;
}

inline constexpr std::array<std::uint8_t, 64> make_unpack48_index8(void) {
  const std::array<std::uint8_t, 32> index4{make_unpack48_index4()};
  std::array<std::uint8_t, 64> index{};
  for (std::uint64_t group{}; group < 2; ++group) {
    for (std::uint64_t byte{}; byte < 32; ++byte) {
      index[group * 32 + byte] = group * 24 + index4[byte];
    }
  }
  return index;
}

alignas(32) inline constexpr std::array<std::uint8_t, 32> pack48_index4{
    make_pack48_index4()};
alignas(32) inline constexpr std::array<std::uint8_t, 32> unpack48_index4{
    make_unpack48_index4()};
alignas(64) inline constexpr std::array<std::uint8_t, 64> pack48_index8{
    make_pack48_index8()};
alignas(64) inline constexpr std::array<std::uint8_t, 64> unpack48_index8{
    make_unpack48_index8()};

} // namespace packing_detail
} // namespace avx512

/*
 * Packs four unsigned 48-bit values into three contiguous 64-bit words. The
 * low 48 bits of the first three values occupy the low 48 bits of the three
 * words, and the fourth value is split into three 16-bit pieces placed in the
 * high 16 bits of those words. Unpacking restores four 64-bit lanes with the
 * high 16 bits of every lane zero. Bits 63:48 of an input value are ignored.
 *
 * Buffers are treated as byte arrays and may be unaligned. Group operations
 * read and write exactly bytes_per_group bytes per group; a pair of groups is
 * processed with 512-bit vectors when possible. The count-based operations
 * store a whole padded final group: unused input lanes are packed as zero,
 * and unpack writes only count values. Input and output buffers must not
 * overlap.
 */
class Packing48AVX512 {

public:
  static constexpr std::uint64_t values_per_group{4};
  static constexpr std::uint64_t words_per_group{3};
  static constexpr std::uint64_t bytes_per_group{24};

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

  static inline __m256i pack_vector4(const __m256i x) noexcept {
    const __m256i index{_mm256_load_si256(reinterpret_cast<const __m256i *>(
        avx512::packing_detail::pack48_index4.data()))};
    return _mm256_permutexvar_epi8(index, x);
  }

  static inline __m256i unpack_vector4(const __m256i x) noexcept {
    const __m256i index{_mm256_load_si256(reinterpret_cast<const __m256i *>(
        avx512::packing_detail::unpack48_index4.data()))};
    const __mmask32 keep_mask{avx512::packing_detail::unpack48_keep_mask32};
    return _mm256_maskz_permutexvar_epi8(keep_mask, index, x);
  }

  static inline __m512i pack_vector8(const __m512i x) noexcept {
    const __m512i index{
        _mm512_load_si512(avx512::packing_detail::pack48_index8.data())};
    return _mm512_permutexvar_epi8(index, x);
  }

  static inline __m512i unpack_vector8(const __m512i x) noexcept {
    const __m512i index{
        _mm512_load_si512(avx512::packing_detail::unpack48_index8.data())};
    const __mmask64 keep_mask{avx512::packing_detail::unpack48_keep_mask64};
    return _mm512_maskz_permutexvar_epi8(keep_mask, index, x);
  }

  static inline void pack_group(std::byte *const dst,
                                const std::uint64_t *const src) noexcept {
    const __m256i x{_mm256_loadu_si256(reinterpret_cast<const __m256i *>(src))};
    const __m256i packed{pack_vector4(x)};
    const __mmask32 store_mask{avx512::packing_detail::pack48_store_mask24};
    _mm256_mask_storeu_epi8(dst, store_mask, packed);
  }

  static inline void pack_group(std::uint64_t *const dst,
                                const std::uint64_t *const src) noexcept {
    pack_group(reinterpret_cast<std::byte *>(dst), src);
  }

  static inline void unpack_group(std::uint64_t *const dst,
                                  const std::byte *const src) noexcept {
    const __mmask32 load_mask{avx512::packing_detail::pack48_store_mask24};
    const __m256i packed{_mm256_maskz_loadu_epi8(load_mask, src)};
    const __m256i x{unpack_vector4(packed)};
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst), x);
  }

  static inline void unpack_group(std::uint64_t *const dst,
                                  const std::uint64_t *const src) noexcept {
    unpack_group(dst, reinterpret_cast<const std::byte *>(src));
  }

  static inline void pack_pair(std::byte *const dst,
                               const std::uint64_t *const src) noexcept {
    const __m512i x{_mm512_loadu_si512(src)};
    const __m512i packed{pack_vector8(x)};
    const __mmask64 store_mask{avx512::packing_detail::pack48_store_mask48};
    _mm512_mask_storeu_epi8(dst, store_mask, packed);
  }

  static inline void pack_pair(std::uint64_t *const dst,
                               const std::uint64_t *const src) noexcept {
    pack_pair(reinterpret_cast<std::byte *>(dst), src);
  }

  static inline void unpack_pair(std::uint64_t *const dst,
                                 const std::byte *const src) noexcept {
    const __mmask64 load_mask{avx512::packing_detail::pack48_store_mask48};
    const __m512i packed{_mm512_maskz_loadu_epi8(load_mask, src)};
    _mm512_storeu_si512(dst, unpack_vector8(packed));
  }

  static inline void unpack_pair(std::uint64_t *const dst,
                                 const std::uint64_t *const src) noexcept {
    unpack_pair(dst, reinterpret_cast<const std::byte *>(src));
  }

  static inline void pack_groups(std::byte *const dst,
                                 const std::uint64_t *const src,
                                 const std::uint64_t num_groups) noexcept {
    const std::uint64_t pairs{num_groups / 2};
    for (std::uint64_t pair{}; pair < pairs; ++pair) {
      const std::uint64_t group{pair * 2};
      pack_pair(&dst[group * bytes_per_group], &src[group * values_per_group]);
    }
    if (num_groups % 2 != 0) {
      const std::uint64_t group{num_groups - 1};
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
    const std::uint64_t pairs{num_groups / 2};
    for (std::uint64_t pair{}; pair < pairs; ++pair) {
      const std::uint64_t group{pair * 2};
      unpack_pair(&dst[group * values_per_group],
                  &src[group * bytes_per_group]);
    }
    if (num_groups % 2 != 0) {
      const std::uint64_t group{num_groups - 1};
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

#endif /* SVENTT_PACKING_AVX512_PACK48_HPP_INCLUDED */

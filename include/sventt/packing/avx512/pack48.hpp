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

#if defined(__AVX512VBMI__) && defined(__AVX512BW__) && defined(__AVX512VL__)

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

inline constexpr std::array<std::array<std::uint8_t, 64>, 3>
make_pack48_block_index(void) {
  std::array<std::array<std::uint8_t, 64>, 3> indices{};
  for (std::uint64_t block{}; block < 3; ++block) {
    for (std::uint64_t byte{}; byte < 64; ++byte) {
      const std::uint64_t packed_byte{64 * block + byte};
      const std::uint64_t group{packed_byte / 24};
      const std::uint64_t offset{packed_byte % 24};
      std::uint64_t source_offset{};
      if (offset < 6) {
        source_offset = offset;
      } else if (offset < 8) {
        source_offset = offset + 18;
      } else if (offset < 14) {
        source_offset = offset;
      } else if (offset < 16) {
        source_offset = offset + 12;
      } else if (offset < 22) {
        source_offset = offset;
      } else {
        source_offset = offset + 6;
      }
      indices[block][byte] = 32 * group + source_offset - 64 * block;
    }
  }
  return indices;
}

inline constexpr std::array<std::array<std::uint8_t, 64>, 4>
make_unpack48_block_index(void) {
  std::array<std::array<std::uint8_t, 64>, 4> indices{};
  for (std::uint64_t block{}; block < 4; ++block) {
    const std::uint64_t base_byte{64 * ((48 * block) / 64)};
    for (std::uint64_t lane{}; lane < 8; ++lane) {
      const std::uint64_t value{8 * block + lane};
      const std::uint64_t group{value / 4};
      const std::uint64_t group_lane{value % 4};
      for (std::uint64_t byte{}; byte < 6; ++byte) {
        const std::uint64_t packed_offset{group_lane < 3
                                              ? 8 * group_lane + byte
                                              : 8 * (byte / 2) + 6 + byte % 2};
        indices[block][lane * 8 + byte] =
            24 * group + packed_offset - base_byte;
      }
    }
  }
  return indices;
}

alignas(64) inline constexpr std::array<std::array<std::uint8_t, 64>,
                                        3> pack48_block_index{
    make_pack48_block_index()};
alignas(64) inline constexpr std::array<std::array<std::uint8_t, 64>,
                                        4> unpack48_block_index{
    make_unpack48_block_index()};

#else

inline constexpr std::array<std::array<std::uint64_t, 8>, 3>
make_fallback48_pack_block_index(void) {
  std::array<std::array<std::uint64_t, 8>, 3> indices{};
  for (std::uint64_t block{}; block < 3; ++block) {
    for (std::uint64_t lane{}; lane < 8; ++lane) {
      const std::uint64_t global_word{8 * block + lane};
      const std::uint64_t pair{global_word / 6};
      const std::uint64_t pair_word{global_word % 6};
      indices[block][lane] = (pair == block ? 0 : 8) + pair_word;
    }
  }
  return indices;
}

inline constexpr std::array<std::array<std::uint64_t, 8>, 4>
make_fallback48_unpack_block_index(void) {
  std::array<std::array<std::uint64_t, 8>, 4> indices{};
  for (std::uint64_t block{}; block < 4; ++block) {
    const std::uint64_t first_word{6 * block};
    const std::uint64_t first_vector{first_word / 8};
    for (std::uint64_t lane{}; lane < 6; ++lane) {
      const std::uint64_t global_word{first_word + lane};
      const std::uint64_t source_vector{global_word / 8};
      const std::uint64_t source_lane{global_word % 8};
      indices[block][lane] =
          (source_vector == first_vector ? 0 : 8) + source_lane;
    }
  }
  return indices;
}

alignas(64) inline constexpr std::array<std::array<std::uint64_t, 8>,
                                        3> fallback48_pack_block_index{
    make_fallback48_pack_block_index()};
alignas(64) inline constexpr std::array<std::array<std::uint64_t, 8>,
                                        4> fallback48_unpack_block_index{
    make_fallback48_unpack_block_index()};

#if defined(__AVX512BW__)

inline constexpr std::uint32_t unpack48_word_keep_mask32{UINT32_C(0x7777'7777)};

inline constexpr std::array<std::uint16_t, 32> make_pack48_word_index(void) {
  constexpr std::array<std::uint16_t, 24> map{0,  1,  2,  12, 4,  5,  6,  13,
                                              8,  9,  10, 14, 16, 17, 18, 28,
                                              20, 21, 22, 29, 24, 25, 26, 30};
  std::array<std::uint16_t, 32> index{};
  for (std::uint64_t lane{}; lane < map.size(); ++lane) {
    index[lane] = map[lane];
  }
  return index;
}

inline constexpr std::array<std::uint16_t, 32> make_unpack48_word_index(void) {
  constexpr std::array<std::uint16_t, 32> map{
      0,  1,  2,  0, 4,  5,  6,  0, 8,  9,  10, 0, 3,  7,  11, 0,
      12, 13, 14, 0, 16, 17, 18, 0, 20, 21, 22, 0, 15, 19, 23, 0};
  std::array<std::uint16_t, 32> index{};
  for (std::uint64_t lane{}; lane < map.size(); ++lane) {
    index[lane] = map[lane];
  }
  return index;
}

alignas(64) inline constexpr std::array<std::uint16_t, 32> pack48_word_index{
    make_pack48_word_index()};
alignas(64) inline constexpr std::array<std::uint16_t, 32> unpack48_word_index{
    make_unpack48_word_index()};

#else

inline constexpr std::uint64_t fallback48_value_mask{(UINT64_C(1) << 48) - 1};

alignas(
    64) inline constexpr std::array<std::uint64_t, 8> fallback48_pack_a_index{
    0, 1, 2, 4, 5, 6, 0, 0};
alignas(
    64) inline constexpr std::array<std::uint64_t, 8> fallback48_pack_b_index{
    3, 3, 3, 7, 7, 7, 0, 0};
alignas(64) inline constexpr std::array<std::uint64_t, 8> fallback48_pack_shift{
    0, 16, 32, 0, 16, 32, 0, 0};
alignas(64) inline constexpr std::array<std::uint64_t,
                                        8> fallback48_unpack_low_index{
    0, 1, 2, 0, 3, 4, 5, 0};
alignas(64) inline constexpr std::array<std::uint64_t,
                                        8> fallback48_unpack_t0_index{
    0, 0, 0, 0, 0, 0, 0, 3};
alignas(64) inline constexpr std::array<std::uint64_t,
                                        8> fallback48_unpack_t1_index{
    0, 0, 0, 1, 0, 0, 0, 4};
alignas(64) inline constexpr std::array<std::uint64_t,
                                        8> fallback48_unpack_t2_index{
    0, 0, 0, 2, 0, 0, 0, 5};
alignas(64) inline constexpr std::array<std::uint64_t, 8> fallback48_mask_hi16{
    0, 0, 0, UINT64_C(0xffff'0000), 0, 0, 0, UINT64_C(0xffff'0000)};
alignas(64) inline constexpr std::array<std::uint64_t, 8> fallback48_mask_hi32{
    0, 0, 0, UINT64_C(0x0000'ffff'0000'0000),
    0, 0, 0, UINT64_C(0x0000'ffff'0000'0000)};

#endif

#endif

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
 * processed with 512-bit vectors when possible. Eight groups (32 values, 192
 * bytes) form a block processed with aligned-width 64-byte vector loads and
 * stores and vpermt2b/vpermb shuffles. The count-based operations store a
 * whole padded final group: unused input lanes are packed as zero, and unpack
 * writes only count values. Input and output buffers must not overlap.
 */
class Packing48AVX512 {

public:
  static constexpr std::uint64_t values_per_group{4};
  static constexpr std::uint64_t words_per_group{3};
  static constexpr std::uint64_t bytes_per_group{24};
  static constexpr std::uint64_t groups_per_block{8};
  static constexpr std::uint64_t values_per_block{groups_per_block *
                                                  values_per_group};
  static constexpr std::uint64_t words_per_block{24};
  static constexpr std::uint64_t bytes_per_block{groups_per_block *
                                                 bytes_per_group};
  static constexpr std::uint64_t vector_values{2 * values_per_group};
  static constexpr std::uint64_t vector_packed_bytes{2 * bytes_per_group};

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
#if defined(__AVX512VBMI__) && defined(__AVX512BW__) && defined(__AVX512VL__)
    const __m256i index{_mm256_load_si256(reinterpret_cast<const __m256i *>(
        avx512::packing_detail::pack48_index4.data()))};
    return _mm256_permutexvar_epi8(index, x);
#else
    const __m512i wide{_mm512_maskz_mov_epi64(0x0f, _mm512_castsi256_si512(x))};
    return _mm512_castsi512_si256(pack_vector8(wide));
#endif
  }

  static inline __m256i unpack_vector4(const __m256i x) noexcept {
#if defined(__AVX512VBMI__) && defined(__AVX512BW__) && defined(__AVX512VL__)
    const __m256i index{_mm256_load_si256(reinterpret_cast<const __m256i *>(
        avx512::packing_detail::unpack48_index4.data()))};
    const __mmask32 keep_mask{avx512::packing_detail::unpack48_keep_mask32};
    return _mm256_maskz_permutexvar_epi8(keep_mask, index, x);
#else
    const __m512i wide{_mm512_maskz_mov_epi64(0x07, _mm512_castsi256_si512(x))};
    return _mm512_castsi512_si256(unpack_vector8(wide));
#endif
  }

  static inline __m512i pack_vector8(const __m512i x) noexcept {
#if defined(__AVX512VBMI__) && defined(__AVX512BW__) && defined(__AVX512VL__)
    const __m512i index{
        _mm512_load_si512(avx512::packing_detail::pack48_index8.data())};
    return _mm512_permutexvar_epi8(index, x);
#elif defined(__AVX512BW__)
    const __m512i index{
        _mm512_load_si512(avx512::packing_detail::pack48_word_index.data())};
    return _mm512_permutexvar_epi16(index, x);
#else
    using namespace avx512::packing_detail;
    const __m512i index_a{_mm512_load_si512(fallback48_pack_a_index.data())};
    const __m512i index_b{_mm512_load_si512(fallback48_pack_b_index.data())};
    const __m512i shift{_mm512_load_si512(fallback48_pack_shift.data())};
    const __m512i a{_mm512_permutexvar_epi64(index_a, x)};
    const __m512i b{_mm512_permutexvar_epi64(index_b, x)};
    const __m512i high{_mm512_slli_epi64(_mm512_srlv_epi64(b, shift), 48)};
    const __m512i mask{_mm512_set1_epi64(fallback48_value_mask)};
    return _mm512_or_si512(_mm512_and_si512(a, mask), high);
#endif
  }

  static inline __m512i unpack_vector8(const __m512i x) noexcept {
#if defined(__AVX512VBMI__) && defined(__AVX512BW__) && defined(__AVX512VL__)
    const __m512i index{
        _mm512_load_si512(avx512::packing_detail::unpack48_index8.data())};
    const __mmask64 keep_mask{avx512::packing_detail::unpack48_keep_mask64};
    return _mm512_maskz_permutexvar_epi8(keep_mask, index, x);
#elif defined(__AVX512BW__)
    const __m512i index{
        _mm512_load_si512(avx512::packing_detail::unpack48_word_index.data())};
    const __mmask32 keep_mask{
        avx512::packing_detail::unpack48_word_keep_mask32};
    return _mm512_maskz_permutexvar_epi16(keep_mask, index, x);
#else
    using namespace avx512::packing_detail;
    const __m512i low_index{
        _mm512_load_si512(fallback48_unpack_low_index.data())};
    const __m512i t0_index{
        _mm512_load_si512(fallback48_unpack_t0_index.data())};
    const __m512i t1_index{
        _mm512_load_si512(fallback48_unpack_t1_index.data())};
    const __m512i t2_index{
        _mm512_load_si512(fallback48_unpack_t2_index.data())};
    const __m512i mask{_mm512_set1_epi64(fallback48_value_mask)};
    const __m512i mask_hi16{_mm512_load_si512(fallback48_mask_hi16.data())};
    const __m512i mask_hi32{_mm512_load_si512(fallback48_mask_hi32.data())};
    const __m512i low{
        _mm512_and_si512(_mm512_permutexvar_epi64(low_index, x), mask)};
    const __m512i t0{
        _mm512_srli_epi64(_mm512_permutexvar_epi64(t0_index, x), 48)};
    const __m512i t1{_mm512_and_si512(
        _mm512_srli_epi64(_mm512_permutexvar_epi64(t1_index, x), 32),
        mask_hi16)};
    const __m512i t2{_mm512_and_si512(
        _mm512_srli_epi64(_mm512_permutexvar_epi64(t2_index, x), 16),
        mask_hi32)};
    const __m512i high{_mm512_or_si512(_mm512_or_si512(t0, t1), t2)};
    return _mm512_mask_blend_epi64(0x88, low, high);
#endif
  }

  static inline __m512i load_vector(const std::byte *const src) noexcept {
    return unpack_vector8(_mm512_maskz_loadu_epi64(0x3f, src));
  }

  static inline void store_vector(std::byte *const dst,
                                  const __m512i x) noexcept {
    _mm512_mask_storeu_epi64(dst, 0x3f, pack_vector8(x));
  }

  static inline void pack_group(std::byte *const dst,
                                const std::uint64_t *const src) noexcept {
#if defined(__AVX512VBMI__) && defined(__AVX512BW__) && defined(__AVX512VL__)
    const __m256i x{_mm256_loadu_si256(reinterpret_cast<const __m256i *>(src))};
    const __m256i packed{pack_vector4(x)};
    const __mmask32 store_mask{avx512::packing_detail::pack48_store_mask24};
    _mm256_mask_storeu_epi8(dst, store_mask, packed);
#else
    const __m512i x{_mm512_maskz_loadu_epi64(0x0f, src)};
    _mm512_mask_storeu_epi64(dst, 0x07, pack_vector8(x));
#endif
  }

  static inline void pack_group(std::uint64_t *const dst,
                                const std::uint64_t *const src) noexcept {
    pack_group(reinterpret_cast<std::byte *>(dst), src);
  }

  static inline void unpack_group(std::uint64_t *const dst,
                                  const std::byte *const src) noexcept {
#if defined(__AVX512VBMI__) && defined(__AVX512BW__) && defined(__AVX512VL__)
    const __mmask32 load_mask{avx512::packing_detail::pack48_store_mask24};
    const __m256i packed{_mm256_maskz_loadu_epi8(load_mask, src)};
    const __m256i x{unpack_vector4(packed)};
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst), x);
#else
    const __m512i packed{_mm512_maskz_loadu_epi64(0x07, src)};
    _mm512_mask_storeu_epi64(dst, 0x0f, unpack_vector8(packed));
#endif
  }

  static inline void unpack_group(std::uint64_t *const dst,
                                  const std::uint64_t *const src) noexcept {
    unpack_group(dst, reinterpret_cast<const std::byte *>(src));
  }

  static inline void pack_pair(std::byte *const dst,
                               const std::uint64_t *const src) noexcept {
    const __m512i x{_mm512_loadu_si512(src)};
    const __m512i packed{pack_vector8(x)};
#if defined(__AVX512VBMI__) && defined(__AVX512BW__) && defined(__AVX512VL__)
    const __mmask64 store_mask{avx512::packing_detail::pack48_store_mask48};
    _mm512_mask_storeu_epi8(dst, store_mask, packed);
#else
    _mm512_mask_storeu_epi64(dst, 0x3f, packed);
#endif
  }

  static inline void pack_pair(std::uint64_t *const dst,
                               const std::uint64_t *const src) noexcept {
    pack_pair(reinterpret_cast<std::byte *>(dst), src);
  }

  static inline void unpack_pair(std::uint64_t *const dst,
                                 const std::byte *const src) noexcept {
#if defined(__AVX512VBMI__) && defined(__AVX512BW__) && defined(__AVX512VL__)
    const __mmask64 load_mask{avx512::packing_detail::pack48_store_mask48};
    const __m512i packed{_mm512_maskz_loadu_epi8(load_mask, src)};
#else
    const __m512i packed{_mm512_maskz_loadu_epi64(0x3f, src)};
#endif
    _mm512_storeu_si512(dst, unpack_vector8(packed));
  }

  static inline void unpack_pair(std::uint64_t *const dst,
                                 const std::uint64_t *const src) noexcept {
    unpack_pair(dst, reinterpret_cast<const std::byte *>(src));
  }

private:
#if defined(__AVX512VBMI__) && defined(__AVX512BW__) && defined(__AVX512VL__)
  template <std::uint64_t block>
  static inline __m512i pack_block_output(const __m512i a,
                                          const __m512i b) noexcept {
    const __m512i index{_mm512_load_si512(
        avx512::packing_detail::pack48_block_index[block].data())};
    return _mm512_permutex2var_epi8(a, index, b);
  }

  template <std::uint64_t block>
  static inline __m512i unpack_block_output(const __m512i a,
                                            const __m512i b) noexcept {
    const __m512i index{_mm512_load_si512(
        avx512::packing_detail::unpack48_block_index[block].data())};
    const __mmask64 keep_mask{avx512::packing_detail::unpack48_keep_mask64};
    if constexpr (block == 0 || block == 3) {
      return _mm512_maskz_permutexvar_epi8(keep_mask, index, a);
    } else {
      return _mm512_maskz_permutex2var_epi8(keep_mask, a, index, b);
    }
  }
#endif

public:
  static inline void pack_block_vectors(__m512i (&dst)[3],
                                        const __m512i (&src)[4]) noexcept {
#if defined(__AVX512VBMI__) && defined(__AVX512BW__) && defined(__AVX512VL__)
    dst[0] = pack_block_output<0>(src[0], src[1]);
    dst[1] = pack_block_output<1>(src[1], src[2]);
    dst[2] = pack_block_output<2>(src[2], src[3]);
#else
    __m512i pairs[4];
    for (std::uint64_t pair{}; pair < 4; ++pair) {
      pairs[pair] = pack_vector8(src[pair]);
    }
    for (std::uint64_t block{}; block < 3; ++block) {
      const __m512i index{_mm512_load_si512(
          avx512::packing_detail::fallback48_pack_block_index[block].data())};
      dst[block] =
          _mm512_permutex2var_epi64(pairs[block], index, pairs[block + 1]);
    }
#endif
  }

  static inline void unpack_block_vectors(__m512i (&dst)[4],
                                          const __m512i (&src)[3]) noexcept {
#if defined(__AVX512VBMI__) && defined(__AVX512BW__) && defined(__AVX512VL__)
    dst[0] = unpack_block_output<0>(src[0], src[0]);
    dst[1] = unpack_block_output<1>(src[0], src[1]);
    dst[2] = unpack_block_output<2>(src[1], src[2]);
    dst[3] = unpack_block_output<3>(src[2], src[2]);
#else
    for (std::uint64_t block{}; block < 4; ++block) {
      const std::uint64_t first_word{6 * block};
      const std::uint64_t first_vector{first_word / 8};
      const std::uint64_t last_vector{(first_word + 5) / 8};
      const __m512i index{_mm512_load_si512(
          avx512::packing_detail::fallback48_unpack_block_index[block].data())};
      const __m512i words{_mm512_permutex2var_epi64(src[first_vector], index,
                                                    src[last_vector])};
      dst[block] = unpack_vector8(words);
    }
#endif
  }

  static inline void pack_block(std::byte *const dst,
                                const std::uint64_t *const src) noexcept {
    __m512i values[4];
    for (std::uint64_t pair{}; pair < 4; ++pair) {
      values[pair] = _mm512_loadu_si512(&src[pair * 8]);
    }
    __m512i packed[3];
    pack_block_vectors(packed, values);
    for (std::uint64_t block{}; block < 3; ++block) {
      _mm512_storeu_si512(&dst[block * 64], packed[block]);
    }
  }

  static inline void pack_block(std::uint64_t *const dst,
                                const std::uint64_t *const src) noexcept {
    pack_block(reinterpret_cast<std::byte *>(dst), src);
  }

  static inline void unpack_block(std::uint64_t *const dst,
                                  const std::byte *const src) noexcept {
    __m512i packed[3];
    for (std::uint64_t block{}; block < 3; ++block) {
      packed[block] = _mm512_loadu_si512(&src[block * 64]);
    }
    __m512i values[4];
    unpack_block_vectors(values, packed);
    for (std::uint64_t pair{}; pair < 4; ++pair) {
      _mm512_storeu_si512(&dst[pair * 8], values[pair]);
    }
  }

  static inline void unpack_block(std::uint64_t *const dst,
                                  const std::uint64_t *const src) noexcept {
    unpack_block(dst, reinterpret_cast<const std::byte *>(src));
  }

  static inline void pack_groups(std::byte *const dst,
                                 const std::uint64_t *const src,
                                 const std::uint64_t num_groups) noexcept {
    const std::uint64_t blocks{num_groups / groups_per_block};
    for (std::uint64_t block{}; block < blocks; ++block) {
      pack_block(&dst[block * bytes_per_block], &src[block * values_per_block]);
    }
    std::uint64_t group{blocks * groups_per_block};
    for (; group + 2 <= num_groups; group += 2) {
      pack_pair(&dst[group * bytes_per_group], &src[group * values_per_group]);
    }
    if (group < num_groups) {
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
    const std::uint64_t blocks{num_groups / groups_per_block};
    for (std::uint64_t block{}; block < blocks; ++block) {
      unpack_block(&dst[block * values_per_block],
                   &src[block * bytes_per_block]);
    }
    std::uint64_t group{blocks * groups_per_block};
    for (; group + 2 <= num_groups; group += 2) {
      unpack_pair(&dst[group * values_per_group],
                  &src[group * bytes_per_group]);
    }
    if (group < num_groups) {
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

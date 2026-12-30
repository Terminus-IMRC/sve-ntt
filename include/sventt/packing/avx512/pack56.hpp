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

inline constexpr std::array<std::array<std::uint8_t, 64>, 7>
make_pack56_block_index(void) {
  std::array<std::array<std::uint8_t, 64>, 7> indices{};
  for (std::uint64_t block{}; block < 7; ++block) {
    for (std::uint64_t byte{}; byte < 64; ++byte) {
      const std::uint64_t packed_byte{64 * block + byte};
      indices[block][byte] = byte + packed_byte / 7;
    }
  }
  return indices;
}

inline constexpr std::array<std::array<std::uint8_t, 64>, 8>
make_unpack56_block_index(void) {
  std::array<std::array<std::uint8_t, 64>, 8> indices{};
  for (std::uint64_t group{}; group < 8; ++group) {
    const std::uint64_t base_byte{64 * ((56 * group) / 64)};
    for (std::uint64_t lane{}; lane < 8; ++lane) {
      for (std::uint64_t byte{}; byte < 7; ++byte) {
        indices[group][lane * 8 + byte] =
            56 * group + lane * 7 + byte - base_byte;
      }
    }
  }
  return indices;
}

alignas(64) inline constexpr std::array<std::array<std::uint8_t, 64>,
                                        7> pack56_block_index{
    make_pack56_block_index()};
alignas(64) inline constexpr std::array<std::array<std::uint8_t, 64>,
                                        8> unpack56_block_index{
    make_unpack56_block_index()};

} // namespace packing_detail
} // namespace avx512

/*
 * Packs eight unsigned 56-bit values into seven contiguous 64-bit words and
 * unpacks them back. Each value is stored as seven little-endian bytes, so the
 * packed buffer has no padding between values. Bits 63:56 of an input value
 * are ignored, and the high byte of every unpacked value is zero.
 *
 * Buffers are treated as byte arrays and may be unaligned. Group operations
 * read and write exactly bytes_per_group bytes per group. Eight groups (64
 * values, 448 bytes) form a block processed with aligned-width 64-byte vector
 * loads and stores and vpermt2b/vpermb shuffles. The count-based operations
 * store a whole padded final group: unused input lanes are packed as zero,
 * and unpack writes only count values. Input and output buffers must not
 * overlap.
 */
class Packing56AVX512 {

public:
  static constexpr std::uint64_t values_per_group{8};
  static constexpr std::uint64_t words_per_group{7};
  static constexpr std::uint64_t bytes_per_group{56};
  static constexpr std::uint64_t groups_per_block{8};
  static constexpr std::uint64_t values_per_block{groups_per_block *
                                                  values_per_group};
  static constexpr std::uint64_t words_per_block{56};
  static constexpr std::uint64_t bytes_per_block{groups_per_block *
                                                 bytes_per_group};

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

private:
  template <std::uint64_t block>
  static inline __m512i pack_block_output(const __m512i a,
                                          const __m512i b) noexcept {
    const __m512i index{_mm512_load_si512(
        avx512::packing_detail::pack56_block_index[block].data())};
    return _mm512_permutex2var_epi8(a, index, b);
  }

  template <std::uint64_t group>
  static inline __m512i unpack_block_output(const __m512i a,
                                            const __m512i b) noexcept {
    const __m512i index{_mm512_load_si512(
        avx512::packing_detail::unpack56_block_index[group].data())};
    const __mmask64 keep_mask{avx512::packing_detail::unpack56_keep_mask};
    if constexpr (group == 0 || group == 7) {
      return _mm512_maskz_permutexvar_epi8(keep_mask, index, a);
    } else {
      return _mm512_maskz_permutex2var_epi8(keep_mask, a, index, b);
    }
  }

public:
  static inline void pack_block_vectors(__m512i (&dst)[7],
                                        const __m512i (&src)[8]) noexcept {
    dst[0] = pack_block_output<0>(src[0], src[1]);
    dst[1] = pack_block_output<1>(src[1], src[2]);
    dst[2] = pack_block_output<2>(src[2], src[3]);
    dst[3] = pack_block_output<3>(src[3], src[4]);
    dst[4] = pack_block_output<4>(src[4], src[5]);
    dst[5] = pack_block_output<5>(src[5], src[6]);
    dst[6] = pack_block_output<6>(src[6], src[7]);
  }

  static inline void unpack_block_vectors(__m512i (&dst)[8],
                                          const __m512i (&src)[7]) noexcept {
    dst[0] = unpack_block_output<0>(src[0], src[0]);
    dst[1] = unpack_block_output<1>(src[0], src[1]);
    dst[2] = unpack_block_output<2>(src[1], src[2]);
    dst[3] = unpack_block_output<3>(src[2], src[3]);
    dst[4] = unpack_block_output<4>(src[3], src[4]);
    dst[5] = unpack_block_output<5>(src[4], src[5]);
    dst[6] = unpack_block_output<6>(src[5], src[6]);
    dst[7] = unpack_block_output<7>(src[6], src[6]);
  }

  static inline void pack_block(std::byte *const dst,
                                const std::uint64_t *const src) noexcept {
    const __m512i x0{_mm512_loadu_si512(&src[0])};
    const __m512i x1{_mm512_loadu_si512(&src[8])};
    const __m512i x2{_mm512_loadu_si512(&src[16])};
    const __m512i x3{_mm512_loadu_si512(&src[24])};
    const __m512i x4{_mm512_loadu_si512(&src[32])};
    const __m512i x5{_mm512_loadu_si512(&src[40])};
    const __m512i x6{_mm512_loadu_si512(&src[48])};
    const __m512i x7{_mm512_loadu_si512(&src[56])};

    _mm512_storeu_si512(&dst[0], pack_block_output<0>(x0, x1));
    _mm512_storeu_si512(&dst[64], pack_block_output<1>(x1, x2));
    _mm512_storeu_si512(&dst[128], pack_block_output<2>(x2, x3));
    _mm512_storeu_si512(&dst[192], pack_block_output<3>(x3, x4));
    _mm512_storeu_si512(&dst[256], pack_block_output<4>(x4, x5));
    _mm512_storeu_si512(&dst[320], pack_block_output<5>(x5, x6));
    _mm512_storeu_si512(&dst[384], pack_block_output<6>(x6, x7));
  }

  static inline void pack_block(std::uint64_t *const dst,
                                const std::uint64_t *const src) noexcept {
    pack_block(reinterpret_cast<std::byte *>(dst), src);
  }

  static inline void unpack_block(std::uint64_t *const dst,
                                  const std::byte *const src) noexcept {
    const __m512i p0{_mm512_loadu_si512(&src[0])};
    const __m512i p1{_mm512_loadu_si512(&src[64])};
    const __m512i p2{_mm512_loadu_si512(&src[128])};
    const __m512i p3{_mm512_loadu_si512(&src[192])};
    const __m512i p4{_mm512_loadu_si512(&src[256])};
    const __m512i p5{_mm512_loadu_si512(&src[320])};
    const __m512i p6{_mm512_loadu_si512(&src[384])};

    _mm512_storeu_si512(&dst[0], unpack_block_output<0>(p0, p0));
    _mm512_storeu_si512(&dst[8], unpack_block_output<1>(p0, p1));
    _mm512_storeu_si512(&dst[16], unpack_block_output<2>(p1, p2));
    _mm512_storeu_si512(&dst[24], unpack_block_output<3>(p2, p3));
    _mm512_storeu_si512(&dst[32], unpack_block_output<4>(p3, p4));
    _mm512_storeu_si512(&dst[40], unpack_block_output<5>(p4, p5));
    _mm512_storeu_si512(&dst[48], unpack_block_output<6>(p5, p6));
    _mm512_storeu_si512(&dst[56], unpack_block_output<7>(p6, p6));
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
    for (std::uint64_t group{blocks * groups_per_block}; group < num_groups;
         ++group) {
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
    for (std::uint64_t group{blocks * groups_per_block}; group < num_groups;
         ++group) {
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

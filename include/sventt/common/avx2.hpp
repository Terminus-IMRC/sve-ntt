// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2025 Yukimasa Sugizaki

#ifndef SVENTT_COMMON_AVX2_HPP_INCLUDED
#define SVENTT_COMMON_AVX2_HPP_INCLUDED

#include <cstdint>

#include <immintrin.h>

namespace sventt {
namespace avx2 {

inline constexpr std::uint64_t cntb{32}, cntd{4};

using vector_type = __m256i;

inline __m256i load(const std::uint64_t *const src) noexcept {
  return _mm256_loadu_si256(reinterpret_cast<const __m256i *>(src));
}

inline void store(std::uint64_t *const dst, const __m256i x) noexcept {
  _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst), x);
}

inline __m256i set1(const std::uint64_t x) noexcept {
  return _mm256_set1_epi64x(x);
}

inline __m256i mul_epu32(const __m256i a, const __m256i b) noexcept {
  __m256i c;
  asm("vpmuludq %1, %2, %0" : "=x"(c) : "x"(a), "x"(b));
  return c;
}

inline __m256i unpacklo_epi64(const __m256i a, const __m256i b) noexcept {
  return _mm256_unpacklo_epi64(a, b);
}

inline __m256i unpackhi_epi64(const __m256i a, const __m256i b) noexcept {
  return _mm256_unpackhi_epi64(a, b);
}

template <int imm>
inline __m256i permute2x128_si256(const __m256i a, const __m256i b) noexcept {
  return _mm256_permute2x128_si256(a, b, imm);
}

template <int imm> inline __m256i permute4x64_epi64(const __m256i a) noexcept {
  return _mm256_permute4x64_epi64(a, imm);
}

inline void transpose_4x4(__m256i &x0, __m256i &x1, __m256i &x2,
                          __m256i &x3) noexcept {
  const __m256i t0{unpacklo_epi64(x0, x1)};
  const __m256i t1{unpackhi_epi64(x0, x1)};
  const __m256i t2{unpacklo_epi64(x2, x3)};
  const __m256i t3{unpackhi_epi64(x2, x3)};

  x0 = permute2x128_si256<0x20>(t0, t2);
  x1 = permute2x128_si256<0x20>(t1, t3);
  x2 = permute2x128_si256<0x31>(t0, t2);
  x3 = permute2x128_si256<0x31>(t1, t3);
}

inline __m256i mullo_epu64(const __m256i a, const __m256i b) noexcept {
  const __m256i a1{_mm256_srli_epi64(a, 32)};
  const __m256i b1{_mm256_srli_epi64(b, 32)};

  const __m256i a0b0{mul_epu32(a, b)};
  const __m256i a1b0{mul_epu32(a1, b)};
  const __m256i a0b1{mul_epu32(a, b1)};

  const __m256i t{_mm256_add_epi64(a1b0, a0b1)};
  return _mm256_add_epi64(a0b0, _mm256_slli_epi64(t, 32));
}

inline __m256i mulhi_epu64(const __m256i a, const __m256i b) noexcept {
  const __m256i a1{_mm256_srli_epi64(a, 32)};
  const __m256i b1{_mm256_srli_epi64(b, 32)};

  const __m256i a0b0{mul_epu32(a, b)};
  const __m256i a0b1{mul_epu32(a, b1)};
  const __m256i a1b0{mul_epu32(a1, b)};
  const __m256i a1b1{mul_epu32(a1, b1)};

  const __m256i t0{_mm256_add_epi64(_mm256_srli_epi64(a0b0, 32), a0b1)};
  const __m256i low32{_mm256_set1_epi64x(UINT64_C(0xffff'ffff))};
  const __m256i t1{_mm256_add_epi64(_mm256_and_si256(t0, low32), a1b0)};
  return _mm256_add_epi64(_mm256_add_epi64(_mm256_srli_epi64(t0, 32), a1b1),
                          _mm256_srli_epi64(t1, 32));
}

/*
 * AVX2 has no unsigned 64-bit comparison; flip the sign bit to use the
 * signed comparison instruction. The result is an all-ones mask per lane.
 */
inline __m256i cmplt_epu64(const __m256i a, const __m256i b) noexcept {
  const __m256i sign{_mm256_set1_epi64x(UINT64_C(1) << 63)};
  return _mm256_cmpgt_epi64(_mm256_xor_si256(b, sign),
                            _mm256_xor_si256(a, sign));
}

inline __m256i min_epu64(const __m256i a, const __m256i b) noexcept {
  const __m256i mask{cmplt_epu64(a, b)};
  return _mm256_blendv_epi8(b, a, mask);
}

inline __m256i mask_add_epi64(const __m256i a, const __m256i mask,
                              const __m256i b) noexcept {
  return _mm256_add_epi64(a, _mm256_and_si256(mask, b));
}

/*
 * Use native AVX2 lane patterns rather than emulating SVE zip/uzp semantics.
 * Two-vector operations need the cross-lane unpack/permute pair; four and
 * eight vectors are 4x4 transposes (one or two native 4x4 transposes).
 */
inline void interleave(__m256i &x0, __m256i &x1) noexcept {
  const __m256i t0{unpacklo_epi64(x0, x1)};
  const __m256i t1{unpackhi_epi64(x0, x1)};

  x0 = permute2x128_si256<0x20>(t0, t1);
  x1 = permute2x128_si256<0x31>(t0, t1);
}

inline void interleave(__m256i &x0, __m256i &x1, __m256i &x2,
                       __m256i &x3) noexcept {
  transpose_4x4(x0, x1, x2, x3);
}

inline void interleave(__m256i &x0, __m256i &x1, __m256i &x2, __m256i &x3,
                       __m256i &x4, __m256i &x5, __m256i &x6,
                       __m256i &x7) noexcept {
  transpose_4x4(x0, x1, x2, x3);
  transpose_4x4(x4, x5, x6, x7);

  const __m256i y0{x0}, y1{x4}, y2{x1}, y3{x5};
  const __m256i y4{x2}, y5{x6}, y6{x3}, y7{x7};
  x0 = y0;
  x1 = y1;
  x2 = y2;
  x3 = y3;
  x4 = y4;
  x5 = y5;
  x6 = y6;
  x7 = y7;
}

inline void deinterleave(__m256i &x0, __m256i &x1) noexcept {
  const __m256i t0{unpacklo_epi64(x0, x1)};
  const __m256i t1{unpackhi_epi64(x0, x1)};

  x0 = permute4x64_epi64<0xd8>(t0);
  x1 = permute4x64_epi64<0xd8>(t1);
}

inline void deinterleave(__m256i &x0, __m256i &x1, __m256i &x2,
                         __m256i &x3) noexcept {
  transpose_4x4(x0, x1, x2, x3);
}

inline void deinterleave(__m256i &x0, __m256i &x1, __m256i &x2, __m256i &x3,
                         __m256i &x4, __m256i &x5, __m256i &x6,
                         __m256i &x7) noexcept {
  __m256i a0{x0}, a1{x2}, a2{x4}, a3{x6};
  transpose_4x4(a0, a1, a2, a3);

  __m256i b0{x1}, b1{x3}, b2{x5}, b3{x7};
  transpose_4x4(b0, b1, b2, b3);

  x0 = a0;
  x1 = a1;
  x2 = a2;
  x3 = a3;
  x4 = b0;
  x5 = b1;
  x6 = b2;
  x7 = b3;
}

inline __m256i dup_lane0(const __m256i x) noexcept {
  return permute4x64_epi64<0>(x);
}

inline __m256i set_lane0(const __m256i x, const std::uint64_t value) noexcept {
  const __m256i mask{_mm256_set_epi64x(0, 0, 0, -1)};
  return _mm256_blendv_epi8(x, set1(value), mask);
}

inline void broadcast_and_advance(__m256i &x0,
                                  const std::uint64_t *&aux) noexcept {
  x0 = set1(*aux++);
}

inline void broadcast_and_advance(__m256i &x0, __m256i &x1,
                                  const std::uint64_t *&aux) noexcept {
  x0 = set1(aux[0]);
  x1 = set1(aux[1]);
  aux += 2;
}

inline void broadcast_and_advance(__m256i &x0, __m256i &x1, __m256i &x2,
                                  const std::uint64_t *&aux) noexcept {
  x0 = set1(aux[0]);
  x1 = set1(aux[1]);
  x2 = set1(aux[2]);
  aux += 3;
}

inline void broadcast_and_advance(__m256i &x0, __m256i &x1, __m256i &x2,
                                  __m256i &x3,
                                  const std::uint64_t *&aux) noexcept {
  x0 = set1(aux[0]);
  x1 = set1(aux[1]);
  x2 = set1(aux[2]);
  x3 = set1(aux[3]);
  aux += 4;
}

inline void broadcast_and_advance(__m256i &x0, __m256i &x1, __m256i &x2,
                                  __m256i &x3, __m256i &x4, __m256i &x5,
                                  const std::uint64_t *&aux) noexcept {
  x0 = set1(aux[0]);
  x1 = set1(aux[1]);
  x2 = set1(aux[2]);
  x3 = set1(aux[3]);
  x4 = set1(aux[4]);
  x5 = set1(aux[5]);
  aux += 6;
}

inline void broadcast_and_advance(__m256i &x0, __m256i &x1, __m256i &x2,
                                  __m256i &x3, __m256i &x4, __m256i &x5,
                                  __m256i &x6, __m256i &x7,
                                  const std::uint64_t *&aux) noexcept {
  x0 = set1(aux[0]);
  x1 = set1(aux[1]);
  x2 = set1(aux[2]);
  x3 = set1(aux[3]);
  x4 = set1(aux[4]);
  x5 = set1(aux[5]);
  x6 = set1(aux[6]);
  x7 = set1(aux[7]);
  aux += 8;
}

template <std::uint64_t num_shuffle_stages>
inline void load_and_deinterleave(__m256i &x0, __m256i &x1,
                                  const std::uint64_t *const src) noexcept {
  static_assert(num_shuffle_stages <= 1);

  x0 = load(src);
  x1 = load(src + cntd);

  deinterleave(x0, x1);
}

template <std::uint64_t num_shuffle_stages>
inline void load_and_deinterleave(__m256i &x0, __m256i &x1, __m256i &x2,
                                  __m256i &x3,
                                  const std::uint64_t *const src) noexcept {
  static_assert(num_shuffle_stages <= 2);

  x0 = load(src + cntd * 0);
  x1 = load(src + cntd * 1);
  x2 = load(src + cntd * 2);
  x3 = load(src + cntd * 3);

  deinterleave(x0, x1, x2, x3);
}

template <std::uint64_t num_shuffle_stages>
inline void load_and_deinterleave(__m256i &x0, __m256i &x1, __m256i &x2,
                                  __m256i &x3, __m256i &x4, __m256i &x5,
                                  __m256i &x6, __m256i &x7,
                                  const std::uint64_t *const src) noexcept {
  static_assert(num_shuffle_stages <= 3);

  x0 = load(src + cntd * 0);
  x1 = load(src + cntd * 1);
  x2 = load(src + cntd * 2);
  x3 = load(src + cntd * 3);
  x4 = load(src + cntd * 4);
  x5 = load(src + cntd * 5);
  x6 = load(src + cntd * 6);
  x7 = load(src + cntd * 7);

  deinterleave(x0, x1, x2, x3, x4, x5, x6, x7);
}

template <std::uint64_t num_shuffle_stages>
inline void interleave_and_store(std::uint64_t *const dst, __m256i x0,
                                 __m256i x1) noexcept {
  static_assert(num_shuffle_stages <= 1);

  interleave(x0, x1);

  store(dst + cntd * 0, x0);
  store(dst + cntd * 1, x1);
}

template <std::uint64_t num_shuffle_stages>
inline void interleave_and_store(std::uint64_t *const dst, __m256i x0,
                                 __m256i x1, __m256i x2, __m256i x3) noexcept {
  static_assert(num_shuffle_stages <= 2);

  interleave(x0, x1, x2, x3);

  store(dst + cntd * 0, x0);
  store(dst + cntd * 1, x1);
  store(dst + cntd * 2, x2);
  store(dst + cntd * 3, x3);
}

template <std::uint64_t num_shuffle_stages>
inline void interleave_and_store(std::uint64_t *const dst, __m256i x0,
                                 __m256i x1, __m256i x2, __m256i x3, __m256i x4,
                                 __m256i x5, __m256i x6, __m256i x7) noexcept {
  static_assert(num_shuffle_stages <= 3);

  interleave(x0, x1, x2, x3, x4, x5, x6, x7);

  store(dst + cntd * 0, x0);
  store(dst + cntd * 1, x1);
  store(dst + cntd * 2, x2);
  store(dst + cntd * 3, x3);
  store(dst + cntd * 4, x4);
  store(dst + cntd * 5, x5);
  store(dst + cntd * 6, x6);
  store(dst + cntd * 7, x7);
}

} // namespace avx2
} // namespace sventt

#endif /* SVENTT_COMMON_AVX2_HPP_INCLUDED */

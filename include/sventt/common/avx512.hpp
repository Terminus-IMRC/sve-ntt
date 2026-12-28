// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2025 Yukimasa Sugizaki

#ifndef SVENTT_COMMON_AVX512_HPP_INCLUDED
#define SVENTT_COMMON_AVX512_HPP_INCLUDED

#include <cstdint>

#include <immintrin.h>

namespace sventt {
namespace avx512 {

inline constexpr std::uint64_t cntb{64}, cntd{8};

using vector_type = __m512i;

inline __m512i load(const std::uint64_t *const src) noexcept {
  return _mm512_loadu_si512(src);
}

inline void store(std::uint64_t *const dst, const __m512i x) noexcept {
  _mm512_storeu_si512(dst, x);
}

inline __m512i set1(const std::uint64_t x) noexcept {
  return _mm512_set1_epi64(x);
}

inline __m512i mul_epu32(const __m512i a, const __m512i b) noexcept {
  __m512i c;
  asm("vpmuludq %1, %2, %0" : "=v"(c) : "v"(a), "v"(b));
  return c;
}

inline __m512i mullo_epu64(const __m512i a, const __m512i b) noexcept {
  return _mm512_mullox_epi64(a, b);
}

inline __m512i moveh_epi32(const __m512i a) noexcept {
  __m512i b;
  asm("vpshufd $0xf5, %1, %0" : "=v"(b) : "v"(a));
  return b;
}

inline __m512i downsample_epi64(const __m512i a) noexcept {
  const __mmask16 m{_cvtu32_mask16(0x5555)};
  __m512i b;
  asm("vpshufd $0xf5, %1, %0 %{%2%} %{z%}" : "=v"(b) : "v"(a), "Yk"(m));
  return b;
}

inline __m512i truncsample_epi64(const __m512i a) noexcept {
  const __mmask16 m{_cvtu32_mask16(0x5555)};
  __m512i b;
  asm("vmovdqa32 %1, %0 %{%2%} %{z%}" : "=v"(b) : "v"(a), "Yk"(m));
  return b;
}

inline __m512i mulhi_epu64(const __m512i a, const __m512i b) noexcept {
  const __m512i a0b0{mul_epu32(a, b)};
  const __m512i b1{moveh_epi32(b)};
  const __m512i a0b1{mul_epu32(a, b1)};
  const __m512i t0{_mm512_add_epi64(downsample_epi64(a0b0), a0b1)};

  const __m512i a1{moveh_epi32(a)};
  const __m512i a1b0{mul_epu32(a1, b)};
  const __m512i a1b1{mul_epu32(a1, b1)};
  const __m512i t1{_mm512_add_epi64(truncsample_epi64(t0), a1b0)};

  return _mm512_add_epi64(_mm512_add_epi64(downsample_epi64(t0), a1b1),
                          downsample_epi64(t1));
}

inline void transpose_8x8(__m512i &x0, __m512i &x1, __m512i &x2, __m512i &x3,
                          __m512i &x4, __m512i &x5, __m512i &x6,
                          __m512i &x7) noexcept {
  const __m512i s0{_mm512_unpacklo_epi64(x0, x1)};
  const __m512i s1{_mm512_unpackhi_epi64(x0, x1)};
  const __m512i s2{_mm512_unpacklo_epi64(x2, x3)};
  const __m512i s3{_mm512_unpackhi_epi64(x2, x3)};
  const __m512i s4{_mm512_unpacklo_epi64(x4, x5)};
  const __m512i s5{_mm512_unpackhi_epi64(x4, x5)};
  const __m512i s6{_mm512_unpacklo_epi64(x6, x7)};
  const __m512i s7{_mm512_unpackhi_epi64(x6, x7)};

  const __m512i t0{_mm512_shuffle_i64x2(s0, s2, _MM_SHUFFLE(2, 0, 2, 0))};
  const __m512i t1{_mm512_shuffle_i64x2(s1, s3, _MM_SHUFFLE(2, 0, 2, 0))};
  const __m512i t2{_mm512_shuffle_i64x2(s0, s2, _MM_SHUFFLE(3, 1, 3, 1))};
  const __m512i t3{_mm512_shuffle_i64x2(s1, s3, _MM_SHUFFLE(3, 1, 3, 1))};
  const __m512i t4{_mm512_shuffle_i64x2(s4, s6, _MM_SHUFFLE(2, 0, 2, 0))};
  const __m512i t5{_mm512_shuffle_i64x2(s5, s7, _MM_SHUFFLE(2, 0, 2, 0))};
  const __m512i t6{_mm512_shuffle_i64x2(s4, s6, _MM_SHUFFLE(3, 1, 3, 1))};
  const __m512i t7{_mm512_shuffle_i64x2(s5, s7, _MM_SHUFFLE(3, 1, 3, 1))};

  x0 = _mm512_shuffle_i64x2(t0, t4, _MM_SHUFFLE(2, 0, 2, 0));
  x1 = _mm512_shuffle_i64x2(t1, t5, _MM_SHUFFLE(2, 0, 2, 0));
  x2 = _mm512_shuffle_i64x2(t2, t6, _MM_SHUFFLE(2, 0, 2, 0));
  x3 = _mm512_shuffle_i64x2(t3, t7, _MM_SHUFFLE(2, 0, 2, 0));
  x4 = _mm512_shuffle_i64x2(t0, t4, _MM_SHUFFLE(3, 1, 3, 1));
  x5 = _mm512_shuffle_i64x2(t1, t5, _MM_SHUFFLE(3, 1, 3, 1));
  x6 = _mm512_shuffle_i64x2(t2, t6, _MM_SHUFFLE(3, 1, 3, 1));
  x7 = _mm512_shuffle_i64x2(t3, t7, _MM_SHUFFLE(3, 1, 3, 1));
}

inline __m512i zip1(const __m512i a, const __m512i b) noexcept {
  const __m512i idx{_mm512_set_epi64(11, 3, 10, 2, 9, 1, 8, 0)};
  return _mm512_permutex2var_epi64(a, idx, b);
}

inline __m512i zip2(const __m512i a, const __m512i b) noexcept {
  const __m512i idx{_mm512_set_epi64(15, 7, 14, 6, 13, 5, 12, 4)};
  return _mm512_permutex2var_epi64(a, idx, b);
}

inline __m512i uzp1(const __m512i a, const __m512i b) noexcept {
  const __m512i idx{_mm512_set_epi64(14, 12, 10, 8, 6, 4, 2, 0)};
  return _mm512_permutex2var_epi64(a, idx, b);
}

inline __m512i uzp2(const __m512i a, const __m512i b) noexcept {
  const __m512i idx{_mm512_set_epi64(15, 13, 11, 9, 7, 5, 3, 1)};
  return _mm512_permutex2var_epi64(a, idx, b);
}

inline void interleave(__m512i &x0, __m512i &x1) noexcept {
  const __m512i y0{zip1(x0, x1)};
  const __m512i y1{zip2(x0, x1)};

  x0 = y0;
  x1 = y1;
}

inline void interleave(__m512i &x0, __m512i &x1, __m512i &x2,
                       __m512i &x3) noexcept {
  interleave(x0, x2);
  interleave(x1, x3);

  interleave(x0, x1);
  interleave(x2, x3);
}

inline void interleave(__m512i &x0, __m512i &x1, __m512i &x2, __m512i &x3,
                       __m512i &x4, __m512i &x5, __m512i &x6,
                       __m512i &x7) noexcept {
  transpose_8x8(x0, x1, x2, x3, x4, x5, x6, x7);
}

inline void deinterleave(__m512i &x0, __m512i &x1) noexcept {
  const __m512i y0{uzp1(x0, x1)};
  const __m512i y1{uzp2(x0, x1)};

  x0 = y0;
  x1 = y1;
}

inline void deinterleave(__m512i &x0, __m512i &x1, __m512i &x2,
                         __m512i &x3) noexcept {
  const __m512i lo01{_mm512_unpacklo_epi64(x0, x1)};
  const __m512i hi01{_mm512_unpackhi_epi64(x0, x1)};
  const __m512i lo23{_mm512_unpacklo_epi64(x2, x3)};
  const __m512i hi23{_mm512_unpackhi_epi64(x2, x3)};

  const __m512i idx_lo{_mm512_set_epi64(13, 9, 12, 8, 5, 1, 4, 0)};
  const __m512i idx_hi{_mm512_set_epi64(15, 11, 14, 10, 7, 3, 6, 2)};

  x0 = _mm512_permutex2var_epi64(lo01, idx_lo, lo23);
  x1 = _mm512_permutex2var_epi64(hi01, idx_lo, hi23);
  x2 = _mm512_permutex2var_epi64(lo01, idx_hi, lo23);
  x3 = _mm512_permutex2var_epi64(hi01, idx_hi, hi23);
}

inline void deinterleave(__m512i &x0, __m512i &x1, __m512i &x2, __m512i &x3,
                         __m512i &x4, __m512i &x5, __m512i &x6,
                         __m512i &x7) noexcept {
  transpose_8x8(x0, x1, x2, x3, x4, x5, x6, x7);
}

inline __m512i dup_lane0(const __m512i x) noexcept {
  return _mm512_broadcastq_epi64(_mm512_castsi512_si128(x));
}

inline __m512i set_lane0(const __m512i x, const std::uint64_t value) noexcept {
  return _mm512_mask_mov_epi64(x, 0x01, set1(value));
}

inline void broadcast_and_advance(__m512i &x0,
                                  const std::uint64_t *&aux) noexcept {
  x0 = set1(*aux++);
}

inline void broadcast_and_advance(__m512i &x0, __m512i &x1,
                                  const std::uint64_t *&aux) noexcept {
  x0 = set1(aux[0]);
  x1 = set1(aux[1]);
  aux += 2;
}

inline void broadcast_and_advance(__m512i &x0, __m512i &x1, __m512i &x2,
                                  const std::uint64_t *&aux) noexcept {
  x0 = set1(aux[0]);
  x1 = set1(aux[1]);
  x2 = set1(aux[2]);
  aux += 3;
}

inline void broadcast_and_advance(__m512i &x0, __m512i &x1, __m512i &x2,
                                  __m512i &x3,
                                  const std::uint64_t *&aux) noexcept {
  x0 = set1(aux[0]);
  x1 = set1(aux[1]);
  x2 = set1(aux[2]);
  x3 = set1(aux[3]);
  aux += 4;
}

inline void broadcast_and_advance(__m512i &x0, __m512i &x1, __m512i &x2,
                                  __m512i &x3, __m512i &x4, __m512i &x5,
                                  const std::uint64_t *&aux) noexcept {
  x0 = set1(aux[0]);
  x1 = set1(aux[1]);
  x2 = set1(aux[2]);
  x3 = set1(aux[3]);
  x4 = set1(aux[4]);
  x5 = set1(aux[5]);
  aux += 6;
}

inline void broadcast_and_advance(__m512i &x0, __m512i &x1, __m512i &x2,
                                  __m512i &x3, __m512i &x4, __m512i &x5,
                                  __m512i &x6, __m512i &x7,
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
inline void load_and_deinterleave(__m512i &x0, __m512i &x1,
                                  const std::uint64_t *const src) noexcept {
  static_assert(num_shuffle_stages <= 1);

  x0 = load(src);
  x1 = load(src + cntd);

  deinterleave(x0, x1);
}

template <std::uint64_t num_shuffle_stages>
inline void load_and_deinterleave(__m512i &x0, __m512i &x1, __m512i &x2,
                                  __m512i &x3,
                                  const std::uint64_t *const src) noexcept {
  static_assert(num_shuffle_stages <= 2);

  x0 = load(src + cntd * 0);
  x1 = load(src + cntd * 1);
  x2 = load(src + cntd * 2);
  x3 = load(src + cntd * 3);

  deinterleave(x0, x1, x2, x3);
}

template <std::uint64_t num_shuffle_stages>
inline void load_and_deinterleave(__m512i &x0, __m512i &x1, __m512i &x2,
                                  __m512i &x3, __m512i &x4, __m512i &x5,
                                  __m512i &x6, __m512i &x7,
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
inline void interleave_and_store(std::uint64_t *const dst, __m512i x0,
                                 __m512i x1) noexcept {
  static_assert(num_shuffle_stages <= 1);

  interleave(x0, x1);

  store(dst + cntd * 0, x0);
  store(dst + cntd * 1, x1);
}

template <std::uint64_t num_shuffle_stages>
inline void interleave_and_store(std::uint64_t *const dst, __m512i x0,
                                 __m512i x1, __m512i x2, __m512i x3) noexcept {
  static_assert(num_shuffle_stages <= 2);

  interleave(x0, x1, x2, x3);

  store(dst + cntd * 0, x0);
  store(dst + cntd * 1, x1);
  store(dst + cntd * 2, x2);
  store(dst + cntd * 3, x3);
}

template <std::uint64_t num_shuffle_stages>
inline void interleave_and_store(std::uint64_t *const dst, __m512i x0,
                                 __m512i x1, __m512i x2, __m512i x3, __m512i x4,
                                 __m512i x5, __m512i x6, __m512i x7) noexcept {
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

} // namespace avx512
} // namespace sventt

#endif /* SVENTT_COMMON_AVX512_HPP_INCLUDED */

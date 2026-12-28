// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2025 Yukimasa Sugizaki

#ifndef SVENTT_COMMON_ASIMD_HPP_INCLUDED
#define SVENTT_COMMON_ASIMD_HPP_INCLUDED

#include <cstdint>

#include <arm_neon.h>

namespace sventt {
namespace asimd {

inline constexpr std::uint64_t cntb{16}, cntd{2};

using vector_type = uint64x2_t;

inline uint64x2_t load(const std::uint64_t *const src) noexcept {
  return vld1q_u64(src);
}

inline void store(std::uint64_t *const dst, const uint64x2_t x) noexcept {
  vst1q_u64(dst, x);
}

inline uint64x2_t set1(const std::uint64_t x) noexcept {
  return vdupq_n_u64(x);
}

inline uint32x2_t low32(const uint64x2_t x) noexcept { return vmovn_u64(x); }

inline uint32x2_t high32(const uint64x2_t x) noexcept {
  return vshrn_n_u64(x, 32);
}

inline uint64x2_t mul_epu32(const uint64x2_t a, const uint64x2_t b) noexcept {
  return vmull_u32(low32(a), low32(b));
}

inline uint64x2_t mullo_epu64(const uint64x2_t a, const uint64x2_t b) noexcept {
  const uint32x2_t a0{low32(a)}, a1{high32(a)};
  const uint32x2_t b0{low32(b)}, b1{high32(b)};

  const uint64x2_t a0b0{vmull_u32(a0, b0)};
  const uint64x2_t a1b0{vmull_u32(a1, b0)};
  const uint64x2_t a0b1{vmull_u32(a0, b1)};

  const uint64x2_t t{vaddq_u64(a1b0, a0b1)};
  return vaddq_u64(a0b0, vshlq_n_u64(t, 32));
}

inline uint64x2_t mulhi_epu64(const uint64x2_t a, const uint64x2_t b) noexcept {
  const uint32x2_t a0{low32(a)}, a1{high32(a)};
  const uint32x2_t b0{low32(b)}, b1{high32(b)};

  const uint64x2_t a0b0{vmull_u32(a0, b0)};
  const uint64x2_t a0b1{vmull_u32(a0, b1)};
  const uint64x2_t a1b0{vmull_u32(a1, b0)};
  const uint64x2_t a1b1{vmull_u32(a1, b1)};

  const uint64x2_t t0{vaddq_u64(vshrq_n_u64(a0b0, 32), a0b1)};
  const uint64x2_t low32mask{vdupq_n_u64(UINT64_C(0xffff'ffff))};
  const uint64x2_t t1{vaddq_u64(vandq_u64(t0, low32mask), a1b0)};
  return vaddq_u64(vaddq_u64(vshrq_n_u64(t0, 32), a1b1), vshrq_n_u64(t1, 32));
}

inline uint64x2_t cmplt_epu64(const uint64x2_t a, const uint64x2_t b) noexcept {
  return vcltq_u64(a, b);
}

inline uint64x2_t min_epu64(const uint64x2_t a, const uint64x2_t b) noexcept {
  return vbslq_u64(vcltq_u64(a, b), a, b);
}

inline uint64x2_t mask_add_epi64(const uint64x2_t a, const uint64x2_t mask,
                                 const uint64x2_t b) noexcept {
  return vaddq_u64(a, vandq_u64(mask, b));
}

inline uint64x2_t zip1(const uint64x2_t a, const uint64x2_t b) noexcept {
  return vtrn1q_u64(a, b);
}

inline uint64x2_t zip2(const uint64x2_t a, const uint64x2_t b) noexcept {
  return vtrn2q_u64(a, b);
}

inline uint64x2_t uzp1(const uint64x2_t a, const uint64x2_t b) noexcept {
  return vtrn1q_u64(a, b);
}

inline uint64x2_t uzp2(const uint64x2_t a, const uint64x2_t b) noexcept {
  return vtrn2q_u64(a, b);
}

inline void interleave(uint64x2_t &x0, uint64x2_t &x1) noexcept {
  const uint64x2_t y0{zip1(x0, x1)};
  const uint64x2_t y1{zip2(x0, x1)};
  x0 = y0;
  x1 = y1;
}

inline void interleave(uint64x2_t &x0, uint64x2_t &x1, uint64x2_t &x2,
                       uint64x2_t &x3) noexcept {
  interleave(x0, x2);
  interleave(x1, x3);

  interleave(x0, x1);
  interleave(x2, x3);
}

inline void interleave(uint64x2_t &x0, uint64x2_t &x1, uint64x2_t &x2,
                       uint64x2_t &x3, uint64x2_t &x4, uint64x2_t &x5,
                       uint64x2_t &x6, uint64x2_t &x7) noexcept {
  interleave(x0, x2, x4, x6);
  interleave(x1, x3, x5, x7);

  interleave(x0, x1);
  interleave(x2, x3);
  interleave(x4, x5);
  interleave(x6, x7);
}

inline void deinterleave(uint64x2_t &x0, uint64x2_t &x1) noexcept {
  const uint64x2_t y0{uzp1(x0, x1)};
  const uint64x2_t y1{uzp2(x0, x1)};
  x0 = y0;
  x1 = y1;
}

inline void deinterleave(uint64x2_t &x0, uint64x2_t &x1, uint64x2_t &x2,
                         uint64x2_t &x3) noexcept {
  deinterleave(x0, x1);
  deinterleave(x2, x3);

  deinterleave(x0, x2);
  deinterleave(x1, x3);
}

inline void deinterleave(uint64x2_t &x0, uint64x2_t &x1, uint64x2_t &x2,
                         uint64x2_t &x3, uint64x2_t &x4, uint64x2_t &x5,
                         uint64x2_t &x6, uint64x2_t &x7) noexcept {
  deinterleave(x0, x1, x2, x3);
  deinterleave(x4, x5, x6, x7);

  deinterleave(x0, x4);
  deinterleave(x1, x5);
  deinterleave(x2, x6);
  deinterleave(x3, x7);
}

inline uint64x2_t dup_lane0(const uint64x2_t x) noexcept {
  return vdupq_laneq_u64(x, 0);
}

inline uint64x2_t set_lane0(const uint64x2_t x,
                            const std::uint64_t value) noexcept {
  return vsetq_lane_u64(value, x, 0);
}

inline void broadcast_and_advance(uint64x2_t &x0,
                                  const std::uint64_t *&aux) noexcept {
  x0 = set1(*aux++);
}

inline void broadcast_and_advance(uint64x2_t &x0, uint64x2_t &x1,
                                  const std::uint64_t *&aux) noexcept {
  const uint64x2_t x{load(aux)};
  aux += 2;

  x0 = vdupq_laneq_u64(x, 0);
  x1 = vdupq_laneq_u64(x, 1);
}

inline void broadcast_and_advance(uint64x2_t &x0, uint64x2_t &x1,
                                  uint64x2_t &x2,
                                  const std::uint64_t *&aux) noexcept {
  broadcast_and_advance(x0, x1, aux);
  broadcast_and_advance(x2, aux);
}

inline void broadcast_and_advance(uint64x2_t &x0, uint64x2_t &x1,
                                  uint64x2_t &x2, uint64x2_t &x3,
                                  const std::uint64_t *&aux) noexcept {
  broadcast_and_advance(x0, x1, aux);
  broadcast_and_advance(x2, x3, aux);
}

inline void broadcast_and_advance(uint64x2_t &x0, uint64x2_t &x1,
                                  uint64x2_t &x2, uint64x2_t &x3,
                                  uint64x2_t &x4, uint64x2_t &x5,
                                  const std::uint64_t *&aux) noexcept {
  broadcast_and_advance(x0, x1, aux);
  broadcast_and_advance(x2, x3, aux);
  broadcast_and_advance(x4, x5, aux);
}

inline void broadcast_and_advance(uint64x2_t &x0, uint64x2_t &x1,
                                  uint64x2_t &x2, uint64x2_t &x3,
                                  uint64x2_t &x4, uint64x2_t &x5,
                                  uint64x2_t &x6, uint64x2_t &x7,
                                  const std::uint64_t *&aux) noexcept {
  broadcast_and_advance(x0, x1, aux);
  broadcast_and_advance(x2, x3, aux);
  broadcast_and_advance(x4, x5, aux);
  broadcast_and_advance(x6, x7, aux);
}

template <std::uint64_t num_shuffle_stages>
inline void load_and_deinterleave(uint64x2_t &x0, uint64x2_t &x1,
                                  const std::uint64_t *const src) noexcept {
  static_assert(num_shuffle_stages <= 1);

  const uint64x2x2_t x{vld2q_u64(src)};
  x0 = x.val[0];
  x1 = x.val[1];
}

template <std::uint64_t num_shuffle_stages>
inline void load_and_deinterleave(uint64x2_t &x0, uint64x2_t &x1,
                                  uint64x2_t &x2, uint64x2_t &x3,
                                  const std::uint64_t *const src) noexcept {
  static_assert(num_shuffle_stages <= 2);

  const uint64x2x4_t x{vld4q_u64(src)};
  x0 = x.val[0];
  x1 = x.val[1];
  x2 = x.val[2];
  x3 = x.val[3];
}

template <std::uint64_t num_shuffle_stages>
inline void load_and_deinterleave(uint64x2_t &x0, uint64x2_t &x1,
                                  uint64x2_t &x2, uint64x2_t &x3,
                                  uint64x2_t &x4, uint64x2_t &x5,
                                  uint64x2_t &x6, uint64x2_t &x7,
                                  const std::uint64_t *const src) noexcept {
  static_assert(num_shuffle_stages <= 3);

  const uint64x2x4_t lo{vld4q_u64(src + cntd * 0)};
  const uint64x2x4_t hi{vld4q_u64(src + cntd * 4)};
  x0 = lo.val[0];
  x1 = lo.val[1];
  x2 = lo.val[2];
  x3 = lo.val[3];
  x4 = hi.val[0];
  x5 = hi.val[1];
  x6 = hi.val[2];
  x7 = hi.val[3];

  deinterleave(x0, x4);
  deinterleave(x1, x5);
  deinterleave(x2, x6);
  deinterleave(x3, x7);
}

template <std::uint64_t num_shuffle_stages>
inline void interleave_and_store(std::uint64_t *const dst, uint64x2_t x0,
                                 uint64x2_t x1) noexcept {
  static_assert(num_shuffle_stages <= 1);

  uint64x2x2_t y;
  y.val[0] = x0;
  y.val[1] = x1;

  vst2q_u64(dst, y);
}

template <std::uint64_t num_shuffle_stages>
inline void interleave_and_store(std::uint64_t *const dst, uint64x2_t x0,
                                 uint64x2_t x1, uint64x2_t x2,
                                 uint64x2_t x3) noexcept {
  static_assert(num_shuffle_stages <= 2);

  uint64x2x4_t y;
  y.val[0] = x0;
  y.val[1] = x1;
  y.val[2] = x2;
  y.val[3] = x3;

  vst4q_u64(dst, y);
}

template <std::uint64_t num_shuffle_stages>
inline void interleave_and_store(std::uint64_t *const dst, uint64x2_t x0,
                                 uint64x2_t x1, uint64x2_t x2, uint64x2_t x3,
                                 uint64x2_t x4, uint64x2_t x5, uint64x2_t x6,
                                 uint64x2_t x7) noexcept {
  static_assert(num_shuffle_stages <= 3);

  interleave(x0, x4);
  interleave(x1, x5);
  interleave(x2, x6);
  interleave(x3, x7);

  uint64x2x4_t y0, y1;
  y0.val[0] = x0;
  y0.val[1] = x1;
  y0.val[2] = x2;
  y0.val[3] = x3;
  y1.val[0] = x4;
  y1.val[1] = x5;
  y1.val[2] = x6;
  y1.val[3] = x7;

  vst4q_u64(dst + cntd * 0, y0);
  vst4q_u64(dst + cntd * 4, y1);
}

} // namespace asimd
} // namespace sventt

#endif /* SVENTT_COMMON_ASIMD_HPP_INCLUDED */

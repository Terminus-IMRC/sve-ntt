// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2025 Yukimasa Sugizaki

#ifndef SVENTT_TRANSPOSITION_ASIMD_COMMON_HPP_INCLUDED
#define SVENTT_TRANSPOSITION_ASIMD_COMMON_HPP_INCLUDED

#include <cstdint>

#include "sventt/common/asimd.hpp"

namespace sventt {
namespace asimd {

inline void transpose_2x2(uint64x2_t &x0, uint64x2_t &x1) noexcept {
  const uint64x2_t y0{vtrn1q_u64(x0, x1)};
  const uint64x2_t y1{vtrn2q_u64(x0, x1)};
  x0 = y0;
  x1 = y1;
}

} // namespace asimd
} // namespace sventt

#endif /* SVENTT_TRANSPOSITION_ASIMD_COMMON_HPP_INCLUDED */

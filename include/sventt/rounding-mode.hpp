// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2026 Yukimasa Sugizaki

#ifndef SVENTT_ROUNDING_MODE_HPP_INCLUDED
#define SVENTT_ROUNDING_MODE_HPP_INCLUDED

#include <cfenv>
#include <stdexcept>

namespace sventt {

/*
 * The binary64 modmul classes require round-toward-zero mode while preparing
 * and consuming auxiliary data.  The floating-point environment is
 * thread-local, so each thread that executes a binary64 kernel needs its own
 * guard when OpenMP parallelism is enabled.
 */
class RoundingModeGuard {

  const int old_mode;

public:
  explicit RoundingModeGuard(const int mode) : old_mode{std::fegetround()} {
    if (old_mode == -1 || std::fesetround(mode) != 0) {
      throw std::runtime_error{"Failed to set floating-point rounding mode"};
    }
  }

  ~RoundingModeGuard(void) { std::fesetround(old_mode); }

  RoundingModeGuard(const RoundingModeGuard &) = delete;
  RoundingModeGuard &operator=(const RoundingModeGuard &) = delete;
};

} // namespace sventt

#endif /* SVENTT_ROUNDING_MODE_HPP_INCLUDED */

// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2025 Yukimasa Sugizaki

#ifndef SVENTT_TWIDDLE_HPP_INCLUDED
#define SVENTT_TWIDDLE_HPP_INCLUDED

namespace sventt {

/*
 * How a layer stores twiddle factors.
 *
 * full: store each multiplier and its precomputation.
 * multiplier_only: store only the multiplier and recompute the
 *                  precomputation when loading it.
 * precomputed_only: store only the precomputation and reconstruct the
 *                   multiplier when loading it.
 * row_factor: store only the per-row base factor and generate the column
 *             twiddles while applying them.
 */
enum class TwiddleTableMode {
  full,
  multiplier_only,
  precomputed_only,
  row_factor,
};

} // namespace sventt

#endif /* SVENTT_TWIDDLE_HPP_INCLUDED */

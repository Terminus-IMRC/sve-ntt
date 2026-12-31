// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2026 Yukimasa Sugizaki

#ifndef SVENTT_PACKING_AVX512_NTT_IO_HPP_INCLUDED
#define SVENTT_PACKING_AVX512_NTT_IO_HPP_INCLUDED

#include <cstddef>
#include <cstdint>

#include "sventt/common/avx512.hpp"
#include "sventt/wrapper.hpp"

namespace sventt {
namespace packing {

/*
 * Expand a packed input buffer into dst and run the forward transform in
 * place on dst. The packed input must have been produced by packing_type and
 * its values must fit the packing width.
 */
template <class packing_type, class kernel_type>
inline void compute_forward_from_packed(const NTT<kernel_type> &ntt,
                                        std::uint64_t *const dst,
                                        const std::byte *const src) {
  constexpr std::uint64_t m{NTT<kernel_type>::get_m()};
  packing_type::unpack(dst, src, m);
  ntt.compute_forward(dst);
}

/*
 * Run the forward transform from src into work and compress the result into
 * dst. src and work may be the same buffer for an in-place transform.
 */
template <class packing_type, class kernel_type>
inline void compute_forward_to_packed(const NTT<kernel_type> &ntt,
                                      std::byte *const dst,
                                      const std::uint64_t *const src,
                                      std::uint64_t *const work) {
  constexpr std::uint64_t m{NTT<kernel_type>::get_m()};
  ntt.compute_forward(work, src);
  packing_type::pack(dst, work, m);
}

/*
 * Expand a packed input buffer into dst and run the inverse transform in
 * place on dst.
 */
template <class packing_type, class kernel_type>
inline void compute_inverse_from_packed(const NTT<kernel_type> &ntt,
                                        std::uint64_t *const dst,
                                        const std::byte *const src) {
  constexpr std::uint64_t m{NTT<kernel_type>::get_m()};
  packing_type::unpack(dst, src, m);
  ntt.compute_inverse(dst);
}

/*
 * Run the inverse transform from src into work and compress the result into
 * dst. src and work may be the same buffer for an in-place transform.
 */
template <class packing_type, class kernel_type>
inline void compute_inverse_to_packed(const NTT<kernel_type> &ntt,
                                      std::byte *const dst,
                                      const std::uint64_t *const src,
                                      std::uint64_t *const work) {
  constexpr std::uint64_t m{NTT<kernel_type>::get_m()};
  ntt.compute_inverse(work, src);
  packing_type::pack(dst, work, m);
}

/*
 * Cyclic convolution with packed inputs and packed output. fa and fb are
 * working buffers of m 64-bit values. The kernel and modmul_type must use
 * the same normalization convention (multiply_normalize), as in the normal
 * AVX-512 convolution path, and all input and output values must fit the
 * packing width.
 */
template <class packing_type, class modmul_type, class kernel_type>
inline void
convolution_packed(const NTT<kernel_type> &ntt, std::byte *const dst,
                   const std::byte *const a, const std::byte *const b,
                   std::uint64_t *const fa, std::uint64_t *const fb) {
  constexpr std::uint64_t m{NTT<kernel_type>::get_m()};
  static_assert(m % avx512::cntd == 0);

  packing_type::unpack(fa, a, m);
  packing_type::unpack(fb, b, m);

  ntt.compute_forward(fa);
  ntt.compute_forward(fb);

  for (std::uint64_t i{}; i < m; i += avx512::cntd) {
    avx512::store(&fa[i], modmul_type::multiply_normalize(
                              avx512::load(&fa[i]), avx512::load(&fb[i])));
  }

  ntt.compute_inverse(fa);
  packing_type::pack(dst, fa, m);
}

} // namespace packing
} // namespace sventt

#endif /* SVENTT_PACKING_AVX512_NTT_IO_HPP_INCLUDED */

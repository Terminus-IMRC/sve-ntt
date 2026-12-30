// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2025 Yukimasa Sugizaki

#ifndef SVENTT_HPP_INCLUDED
#define SVENTT_HPP_INCLUDED

#include "sventt/lazy.hpp"
#include "sventt/modulus.hpp"
#include "sventt/twiddle.hpp"
#include "sventt/utility.hpp"
#include "sventt/vector.hpp"
#include "sventt/wrapper.hpp"

#include "sventt/modmul/scalar/extended-harvey-64.hpp"
#include "sventt/modmul/scalar/fixed-point-64.hpp"
#include "sventt/modmul/scalar/lazy-fixed-point-64.hpp"
#include "sventt/modmul/scalar/lazy-p-adic-64.hpp"
#include "sventt/modmul/scalar/p-adic-64.hpp"

#include "sventt/layer/scalar/generic.hpp"
#include "sventt/layer/scalar/lazy-radix-eight.hpp"
#include "sventt/layer/scalar/lazy-radix-four.hpp"
#include "sventt/layer/scalar/lazy-radix-two.hpp"
#include "sventt/layer/scalar/radix-eight-extended-harvey.hpp"
#include "sventt/layer/scalar/radix-eight.hpp"
#include "sventt/layer/scalar/radix-four-extended-harvey.hpp"
#include "sventt/layer/scalar/radix-four.hpp"
#include "sventt/layer/scalar/radix-two.hpp"

#include "sventt/kernel/iterative.hpp"
#include "sventt/kernel/recursive.hpp"

#if defined(__ARM_FEATURE_SVE) && __ARM_FEATURE_SVE_BITS != 0

#include "sventt/common/sve.hpp"

#include "sventt/copy/sve/generic.hpp"

#include "sventt/transposition/sve/common.hpp"
#include "sventt/transposition/sve/gather-immediate-index-column-first.hpp"
#include "sventt/transposition/sve/gather-immediate-index-row-first.hpp"
#include "sventt/transposition/sve/gather-vector-index-column-first.hpp"
#include "sventt/transposition/sve/gather-vector-index-row-first.hpp"
#include "sventt/transposition/sve/in-register-explicit-blocking-row-first.hpp"
#include "sventt/transposition/sve/in-register-full-blocking-row-first.hpp"
#include "sventt/transposition/sve/in-register-row-first.hpp"
#include "sventt/transposition/sve/in-register.hpp"

#include "sventt/modmul/sve/extended-harvey-64.hpp"
#include "sventt/modmul/sve/fixed-point-64.hpp"
#include "sventt/modmul/sve/lazy-fixed-point-64.hpp"
#include "sventt/modmul/sve/lazy-p-adic-64.hpp"
#include "sventt/modmul/sve/p-adic-64.hpp"

#include "sventt/layer/sve/blocked-generic.hpp"
#include "sventt/layer/sve/generic.hpp"
#include "sventt/layer/sve/lazy-radix-eight.hpp"
#include "sventt/layer/sve/lazy-radix-four.hpp"
#include "sventt/layer/sve/lazy-radix-two.hpp"
#include "sventt/layer/sve/radix-eight-extended-harvey.hpp"
#include "sventt/layer/sve/radix-eight.hpp"
#include "sventt/layer/sve/radix-four-extended-harvey.hpp"
#include "sventt/layer/sve/radix-four.hpp"
#include "sventt/layer/sve/radix-two.hpp"

#endif

#if defined(__ARM_NEON)

#include "sventt/common/asimd.hpp"

#include "sventt/transposition/asimd/common.hpp"
#include "sventt/transposition/asimd/in-register.hpp"

#include "sventt/modmul/asimd/extended-harvey-64.hpp"
#include "sventt/modmul/asimd/fixed-point-64.hpp"
#include "sventt/modmul/asimd/lazy-fixed-point-64.hpp"
#include "sventt/modmul/asimd/lazy-p-adic-64.hpp"
#include "sventt/modmul/asimd/lazy-p-adic-interleave-64.hpp"
#include "sventt/modmul/asimd/p-adic-64.hpp"
#include "sventt/modmul/asimd/p-adic-interleave-64.hpp"

#include "sventt/layer/asimd/blocked-generic.hpp"
#include "sventt/layer/asimd/generic.hpp"
#include "sventt/layer/asimd/lazy-radix-eight.hpp"
#include "sventt/layer/asimd/lazy-radix-four.hpp"
#include "sventt/layer/asimd/lazy-radix-two.hpp"
#include "sventt/layer/asimd/radix-eight-extended-harvey.hpp"
#include "sventt/layer/asimd/radix-eight.hpp"
#include "sventt/layer/asimd/radix-four-extended-harvey.hpp"
#include "sventt/layer/asimd/radix-four.hpp"
#include "sventt/layer/asimd/radix-two.hpp"

#endif

#if defined(__AVX2__)

#include "sventt/common/avx2.hpp"

#include "sventt/transposition/avx2/common.hpp"
#include "sventt/transposition/avx2/in-register.hpp"

#include "sventt/modmul/avx2/extended-harvey-64.hpp"
#include "sventt/modmul/avx2/fixed-point-64.hpp"
#include "sventt/modmul/avx2/lazy-fixed-point-64.hpp"
#include "sventt/modmul/avx2/lazy-montgomery-friendly-p-adic-64.hpp"
#include "sventt/modmul/avx2/lazy-p-adic-64.hpp"
#include "sventt/modmul/avx2/p-adic-64.hpp"
#include "sventt/modmul/avx2/p-adic-interleave-64.hpp"

#include "sventt/layer/avx2/blocked-generic.hpp"
#include "sventt/layer/avx2/generic.hpp"
#include "sventt/layer/avx2/lazy-radix-eight.hpp"
#include "sventt/layer/avx2/lazy-radix-four.hpp"
#include "sventt/layer/avx2/lazy-radix-two.hpp"
#include "sventt/layer/avx2/radix-eight-extended-harvey.hpp"
#include "sventt/layer/avx2/radix-eight.hpp"
#include "sventt/layer/avx2/radix-four-extended-harvey.hpp"
#include "sventt/layer/avx2/radix-four.hpp"
#include "sventt/layer/avx2/radix-two.hpp"

#endif

#if defined(__AVX512F__)

#include "sventt/common/avx512.hpp"

#include "sventt/transposition/avx512/common.hpp"
#include "sventt/transposition/avx512/in-register.hpp"

#include "sventt/modmul/avx512/extended-harvey-64.hpp"
#include "sventt/modmul/avx512/fixed-point-64.hpp"
#include "sventt/modmul/avx512/lazy-fixed-point-64.hpp"
#include "sventt/modmul/avx512/lazy-p-adic-64.hpp"
#include "sventt/modmul/avx512/lazy-p-adic-interleave-64.hpp"
#include "sventt/modmul/avx512/p-adic-64.hpp"
#include "sventt/modmul/avx512/p-adic-interleave-64.hpp"

#include "sventt/layer/avx512/blocked-generic.hpp"
#include "sventt/layer/avx512/generic.hpp"
#include "sventt/layer/avx512/lazy-radix-eight.hpp"
#include "sventt/layer/avx512/lazy-radix-four.hpp"
#include "sventt/layer/avx512/lazy-radix-two.hpp"
#include "sventt/layer/avx512/radix-eight-extended-harvey.hpp"
#include "sventt/layer/avx512/radix-eight.hpp"
#include "sventt/layer/avx512/radix-four-extended-harvey.hpp"
#include "sventt/layer/avx512/radix-four.hpp"
#include "sventt/layer/avx512/radix-two.hpp"

#endif

#if defined(__AVX512IFMA__) && defined(__AVX512DQ__)

#include "sventt/common/avx512-ifma.hpp"

#include "sventt/modmul/avx512/extended-harvey-64-ifma.hpp"
#include "sventt/modmul/avx512/fixed-point-64-ifma.hpp"
#include "sventt/modmul/avx512/lazy-fixed-point-64-ifma.hpp"
#include "sventt/modmul/avx512/lazy-p-adic-64-ifma.hpp"
#include "sventt/modmul/avx512/p-adic-64-ifma.hpp"

#endif

#if defined(__AVX512F__) && defined(__AVX512BW__) &&                           \
    defined(__AVX512VBMI__) && defined(__AVX512VL__)

#include "sventt/packing/avx512/ntt-io.hpp"
#include "sventt/packing/avx512/pack48.hpp"
#include "sventt/packing/avx512/pack56.hpp"

#endif

#endif /* SVENTT_HPP_INCLUDED */

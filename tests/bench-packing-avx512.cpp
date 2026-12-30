// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2026 Yukimasa Sugizaki

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

#include <immintrin.h>

#include <sventt/sventt.hpp>

namespace {

volatile std::uint64_t sink;

class AlignedBuffer {

  std::byte *ptr{};
  std::uint64_t length{};

public:
  explicit AlignedBuffer(const std::uint64_t size) : length{size} {
    ptr = static_cast<std::byte *>(std::aligned_alloc(64, size));
    if (ptr == nullptr) {
      throw std::bad_alloc{};
    }
  }

  ~AlignedBuffer(void) { std::free(ptr); }

  AlignedBuffer(const AlignedBuffer &) = delete;
  AlignedBuffer &operator=(const AlignedBuffer &) = delete;

  std::byte *data(void) { return ptr; }
  const std::byte *data(void) const { return ptr; }
  std::uint64_t size(void) const { return length; }
};

struct measurement {
  double median_ns;
  double cv_percent;
};

template <class pass_type>
measurement measure(const pass_type &pass, const std::uint64_t count,
                    const std::uint64_t bytes_per_value,
                    const std::uint64_t target_bytes,
                    const std::uint64_t repetitions) {
  pass();
  const std::uint64_t total_bytes{count * bytes_per_value};
  const std::uint64_t inner{std::max<std::uint64_t>(
      1, (target_bytes + total_bytes - 1) / total_bytes)};

  std::vector<double> samples(repetitions);
  for (std::uint64_t repetition{}; repetition < repetitions; ++repetition) {
    const auto start{std::chrono::steady_clock::now()};
    for (std::uint64_t pass_index{}; pass_index < inner; ++pass_index) {
      pass();
    }
    const auto stop{std::chrono::steady_clock::now()};
    samples[repetition] =
        std::chrono::duration<double, std::nano>(stop - start).count() / inner;
  }

  double sum{};
  for (const double sample : samples) {
    sum += sample;
  }
  const double mean{sum / repetitions};
  double variance{};
  for (const double sample : samples) {
    variance += (sample - mean) * (sample - mean);
  }
  variance /= repetitions;

  std::sort(samples.begin(), samples.end());
  const double median{
      repetitions % 2 != 0
          ? samples[repetitions / 2]
          : (samples[repetitions / 2 - 1] + samples[repetitions / 2]) / 2};
  return {median, mean == 0 ? 0 : 100 * std::sqrt(variance) / mean};
}

inline __m512i read8_pass(const std::uint64_t *const src,
                          const std::uint64_t count, __m512i acc) noexcept {
  std::uint64_t i{};
  __m512i acc0{acc};
  __m512i acc1{_mm512_setzero_si512()};
  for (; i + 16 <= count; i += 16) {
    acc0 = _mm512_xor_si512(acc0, _mm512_loadu_si512(&src[i]));
    acc1 = _mm512_xor_si512(acc1, _mm512_loadu_si512(&src[i + 8]));
  }
  for (; i < count; i += 8) {
    acc0 = _mm512_xor_si512(acc0, _mm512_loadu_si512(&src[i]));
  }
  return _mm512_xor_si512(acc0, acc1);
}

inline __m512i decompress56_pass(const std::byte *const src,
                                 const std::uint64_t count,
                                 __m512i acc) noexcept {
  constexpr std::uint64_t stride{sventt::Packing56AVX512::bytes_per_block};
  const std::uint64_t blocks{count / sventt::Packing56AVX512::values_per_block};
  for (std::uint64_t block{}; block < blocks; ++block) {
    __m512i packed[7];
    for (std::uint64_t i{}; i < 7; ++i) {
      packed[i] = _mm512_loadu_si512(&src[block * stride + i * 64]);
    }
    __m512i unpacked[8];
    sventt::Packing56AVX512::unpack_block_vectors(unpacked, packed);
    for (std::uint64_t i{}; i < 8; ++i) {
      acc = _mm512_xor_si512(acc, unpacked[i]);
    }
  }
  return acc;
}

inline __m512i decompress48_pass(const std::byte *const src,
                                 const std::uint64_t count,
                                 __m512i acc) noexcept {
  constexpr std::uint64_t stride{sventt::Packing48AVX512::bytes_per_block};
  const std::uint64_t blocks{count / sventt::Packing48AVX512::values_per_block};
  for (std::uint64_t block{}; block < blocks; ++block) {
    __m512i packed[3];
    for (std::uint64_t i{}; i < 3; ++i) {
      packed[i] = _mm512_loadu_si512(&src[block * stride + i * 64]);
    }
    __m512i unpacked[4];
    sventt::Packing48AVX512::unpack_block_vectors(unpacked, packed);
    for (std::uint64_t i{}; i < 4; ++i) {
      acc = _mm512_xor_si512(acc, unpacked[i]);
    }
  }
  return acc;
}

inline void write8_pass(std::uint64_t *const dst, const std::uint64_t count,
                        __m512i x) noexcept {
  const __m512i step{_mm512_set1_epi64(1)};
  for (std::uint64_t i{}; i < count; i += 8) {
    _mm512_storeu_si512(&dst[i], x);
    x = _mm512_add_epi64(x, step);
  }
}

inline void write8_nt_pass(std::uint64_t *const dst, const std::uint64_t count,
                           __m512i x) noexcept {
  const __m512i step{_mm512_set1_epi64(1)};
  for (std::uint64_t i{}; i < count; i += 8) {
    _mm512_stream_si512(reinterpret_cast<__m512i *>(&dst[i]), x);
    x = _mm512_add_epi64(x, step);
  }
  _mm_sfence();
}

inline void compress56_pass(std::byte *const dst, const std::uint64_t count,
                            __m512i x) noexcept {
  constexpr std::uint64_t stride{sventt::Packing56AVX512::bytes_per_block};
  const __m512i step{_mm512_set1_epi64(1)};
  const std::uint64_t blocks{count / sventt::Packing56AVX512::values_per_block};
  for (std::uint64_t block{}; block < blocks; ++block) {
    __m512i values[8];
    for (std::uint64_t i{}; i < 8; ++i) {
      values[i] = x;
      x = _mm512_add_epi64(x, step);
    }
    __m512i packed[7];
    sventt::Packing56AVX512::pack_block_vectors(packed, values);
    for (std::uint64_t i{}; i < 7; ++i) {
      _mm512_storeu_si512(&dst[block * stride + i * 64], packed[i]);
    }
  }
}

inline void compress56_nt_pass(std::byte *const dst, const std::uint64_t count,
                               __m512i x) noexcept {
  constexpr std::uint64_t stride{sventt::Packing56AVX512::bytes_per_block};
  const __m512i step{_mm512_set1_epi64(1)};
  const std::uint64_t blocks{count / sventt::Packing56AVX512::values_per_block};
  for (std::uint64_t block{}; block < blocks; ++block) {
    __m512i values[8];
    for (std::uint64_t i{}; i < 8; ++i) {
      values[i] = x;
      x = _mm512_add_epi64(x, step);
    }
    __m512i packed[7];
    sventt::Packing56AVX512::pack_block_vectors(packed, values);
    for (std::uint64_t i{}; i < 7; ++i) {
      _mm512_stream_si512(
          reinterpret_cast<__m512i *>(&dst[block * stride + i * 64]),
          packed[i]);
    }
  }
  _mm_sfence();
}

inline void compress48_pass(std::byte *const dst, const std::uint64_t count,
                            __m512i x) noexcept {
  constexpr std::uint64_t stride{sventt::Packing48AVX512::bytes_per_block};
  const __m512i step{_mm512_set1_epi64(1)};
  const std::uint64_t blocks{count / sventt::Packing48AVX512::values_per_block};
  for (std::uint64_t block{}; block < blocks; ++block) {
    __m512i values[4];
    for (std::uint64_t i{}; i < 4; ++i) {
      values[i] = x;
      x = _mm512_add_epi64(x, step);
    }
    __m512i packed[3];
    sventt::Packing48AVX512::pack_block_vectors(packed, values);
    for (std::uint64_t i{}; i < 3; ++i) {
      _mm512_storeu_si512(&dst[block * stride + i * 64], packed[i]);
    }
  }
}

inline void compress48_nt_pass(std::byte *const dst, const std::uint64_t count,
                               __m512i x) noexcept {
  constexpr std::uint64_t stride{sventt::Packing48AVX512::bytes_per_block};
  const __m512i step{_mm512_set1_epi64(1)};
  const std::uint64_t blocks{count / sventt::Packing48AVX512::values_per_block};
  for (std::uint64_t block{}; block < blocks; ++block) {
    __m512i values[4];
    for (std::uint64_t i{}; i < 4; ++i) {
      values[i] = x;
      x = _mm512_add_epi64(x, step);
    }
    __m512i packed[3];
    sventt::Packing48AVX512::pack_block_vectors(packed, values);
    for (std::uint64_t i{}; i < 3; ++i) {
      _mm512_stream_si512(
          reinterpret_cast<__m512i *>(&dst[block * stride + i * 64]),
          packed[i]);
    }
  }
  _mm_sfence();
}

void consume_vector(const __m512i x) {
  alignas(64) std::uint64_t lanes[8];
  _mm512_store_si512(lanes, x);
  std::uint64_t value{};
  for (const std::uint64_t lane : lanes) {
    value ^= lane;
  }
  sink = value;
}

void report(const std::uint64_t log2, const std::uint64_t count,
            const char *const variant, const std::uint64_t bytes_per_value,
            const measurement &result) {
  const double bytes{static_cast<double>(count * bytes_per_value)};
  const double gbps{bytes / result.median_ns};
  const double gvalues{static_cast<double>(count) / result.median_ns};
  std::printf("%2llu %11llu %-15s %10.0f %12.1f %9.2f %10.3f %7.2f%%\n",
              static_cast<unsigned long long>(log2),
              static_cast<unsigned long long>(count), variant, bytes,
              result.median_ns, gbps, gvalues, result.cv_percent);
}

void run_size(const std::uint64_t log2, const std::uint64_t count,
              const std::uint64_t target_bytes,
              const std::uint64_t repetitions) {
  const std::uint64_t max_bytes{count * 8};
  AlignedBuffer buffer{max_bytes};
  std::memset(buffer.data(), 0x5a, buffer.size());

  {
    __m512i acc{_mm512_setzero_si512()};
    const auto pass{[&] {
      acc = read8_pass(reinterpret_cast<const std::uint64_t *>(buffer.data()),
                       count, acc);
      asm volatile("" ::: "memory");
    }};
    const measurement result{
        measure(pass, count, 8, target_bytes, repetitions)};
    consume_vector(acc);
    report(log2, count, "read8", 8, result);
  }
  {
    __m512i acc{_mm512_setzero_si512()};
    const auto pass{[&] {
      acc = decompress56_pass(buffer.data(), count, acc);
      asm volatile("" ::: "memory");
    }};
    const measurement result{
        measure(pass, count, 7, target_bytes, repetitions)};
    consume_vector(acc);
    report(log2, count, "decompress56", 7, result);
  }
  {
    __m512i acc{_mm512_setzero_si512()};
    const auto pass{[&] {
      acc = decompress48_pass(buffer.data(), count, acc);
      asm volatile("" ::: "memory");
    }};
    const measurement result{
        measure(pass, count, 6, target_bytes, repetitions)};
    consume_vector(acc);
    report(log2, count, "decompress48", 6, result);
  }

  const __m512i initial{_mm512_set_epi64(
      INT64_C(0x0807'0605'0403'0201), INT64_C(0x100f'0e0d'0c0b'0a09),
      INT64_C(0x1817'1615'1413'1211), INT64_C(0x201f'1e1d'1c1b'1a19),
      INT64_C(0x2827'2625'2423'2221), INT64_C(0x302f'2e2d'2c2b'2a29),
      INT64_C(0x3837'3635'3433'3231), INT64_C(0x403f'3e3d'3c3b'3a39))};
  {
    std::uint64_t *const dst{reinterpret_cast<std::uint64_t *>(buffer.data())};
    const auto pass{[&] {
      write8_pass(dst, count, initial);
      asm volatile("" ::: "memory");
    }};
    const measurement result{
        measure(pass, count, 8, target_bytes, repetitions)};
    sink = dst[0];
    report(log2, count, "write8", 8, result);
  }
  {
    std::uint64_t *const dst{reinterpret_cast<std::uint64_t *>(buffer.data())};
    const auto pass{[&] {
      write8_nt_pass(dst, count, initial);
      asm volatile("" ::: "memory");
    }};
    const measurement result{
        measure(pass, count, 8, target_bytes, repetitions)};
    sink = dst[0];
    report(log2, count, "write8_nt", 8, result);
  }
  {
    const auto pass{[&] {
      compress56_pass(buffer.data(), count, initial);
      asm volatile("" ::: "memory");
    }};
    const measurement result{
        measure(pass, count, 7, target_bytes, repetitions)};
    sink = std::to_integer<std::uint64_t>(buffer.data()[0]);
    report(log2, count, "compress56", 7, result);
  }
  {
    const auto pass{[&] {
      compress56_nt_pass(buffer.data(), count, initial);
      asm volatile("" ::: "memory");
    }};
    const measurement result{
        measure(pass, count, 7, target_bytes, repetitions)};
    sink = std::to_integer<std::uint64_t>(buffer.data()[0]);
    report(log2, count, "compress56_nt", 7, result);
  }
  {
    const auto pass{[&] {
      compress48_pass(buffer.data(), count, initial);
      asm volatile("" ::: "memory");
    }};
    const measurement result{
        measure(pass, count, 6, target_bytes, repetitions)};
    sink = std::to_integer<std::uint64_t>(buffer.data()[0]);
    report(log2, count, "compress48", 6, result);
  }
  {
    const auto pass{[&] {
      compress48_nt_pass(buffer.data(), count, initial);
      asm volatile("" ::: "memory");
    }};
    const measurement result{
        measure(pass, count, 6, target_bytes, repetitions)};
    sink = std::to_integer<std::uint64_t>(buffer.data()[0]);
    report(log2, count, "compress48_nt", 6, result);
  }
}

std::uint64_t parse_argument(const std::string &value) {
  return std::stoull(value);
}

} // namespace

int main(int argc, char *argv[]) {
  std::uint64_t min_log2{7};
  std::uint64_t max_log2{26};
  std::uint64_t repetitions{7};
  std::uint64_t target_bytes{UINT64_C(64) << 20};

  for (int i{1}; i < argc; ++i) {
    const std::string argument{argv[i]};
    if (argument == "--min-log2" && i + 1 < argc) {
      min_log2 = parse_argument(argv[++i]);
    } else if (argument == "--max-log2" && i + 1 < argc) {
      max_log2 = parse_argument(argv[++i]);
    } else if (argument == "--repetitions" && i + 1 < argc) {
      repetitions = parse_argument(argv[++i]);
    } else if (argument == "--target-bytes" && i + 1 < argc) {
      target_bytes = parse_argument(argv[++i]);
    } else {
      std::fprintf(stderr, "Unknown or incomplete argument: %s\n", argv[i]);
      return 1;
    }
  }

  if (min_log2 < 7 || max_log2 < min_log2 || max_log2 > 26 ||
      repetitions == 0 || target_bytes == 0) {
    std::fprintf(stderr, "Invalid benchmark arguments\n");
    return 1;
  }

  std::printf("log2       count variant          bytes   median_ns      GB/s   "
              "Gvalues/s      CV\n");
  for (std::uint64_t log2{min_log2}; log2 <= max_log2; ++log2) {
    run_size(log2, UINT64_C(1) << log2, target_bytes, repetitions);
  }
  return 0;
}

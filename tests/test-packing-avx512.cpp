// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright © 2026 Yukimasa Sugizaki

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <random>
#include <vector>

#include <gtest/gtest.h>

#include <sventt/sventt.hpp>

namespace {

constexpr std::uint64_t mask56{(UINT64_C(1) << 56) - 1};
constexpr std::uint64_t mask48{(UINT64_C(1) << 48) - 1};
constexpr std::uint64_t canary_value{UINT64_C(0xdead'beef'dead'beef)};
constexpr std::byte canary{static_cast<std::byte>(0xa5)};

std::vector<std::byte>
reference_pack56(const std::vector<std::uint64_t> &values) {
  const std::uint64_t groups{
      sventt::Packing56AVX512::num_groups(values.size())};
  std::vector<std::byte> packed(groups *
                                sventt::Packing56AVX512::bytes_per_group);
  for (std::uint64_t i{}; i < groups * 8; ++i) {
    const std::uint64_t value{i < values.size() ? values[i] & mask56 : 0};
    for (std::uint64_t byte{}; byte < 7; ++byte) {
      packed[7 * i + byte] =
          static_cast<std::byte>((value >> (8 * byte)) & 0xff);
    }
  }
  return packed;
}

std::vector<std::byte>
reference_pack48(const std::vector<std::uint64_t> &values) {
  const std::uint64_t groups{
      sventt::Packing48AVX512::num_groups(values.size())};
  std::vector<std::byte> packed(groups *
                                sventt::Packing48AVX512::bytes_per_group);
  for (std::uint64_t group{}; group < groups; ++group) {
    std::uint64_t v[4]{};
    for (std::uint64_t lane{}; lane < 4; ++lane) {
      const std::uint64_t index{group * 4 + lane};
      if (index < values.size()) {
        v[lane] = values[index] & mask48;
      }
    }
    std::uint64_t words[3];
    for (std::uint64_t word{}; word < 3; ++word) {
      words[word] = v[word] | (((v[3] >> (16 * word)) & 0xffff) << 48);
    }
    for (std::uint64_t word{}; word < 3; ++word) {
      for (std::uint64_t byte{}; byte < 8; ++byte) {
        packed[group * 24 + word * 8 + byte] =
            static_cast<std::byte>((words[word] >> (8 * byte)) & 0xff);
      }
    }
  }
  return packed;
}

std::uint64_t read64le(const std::byte *const src) {
  std::uint64_t value{};
  for (std::uint64_t byte{}; byte < 8; ++byte) {
    value |= std::to_integer<std::uint64_t>(src[byte]) << (8 * byte);
  }
  return value;
}

std::array<std::uint64_t, 8> extract_lanes(const __m512i x) {
  std::array<std::uint64_t, 8> lanes;
  sventt::avx512::store(lanes.data(), x);
  return lanes;
}

std::vector<std::uint64_t> make_values(const std::uint64_t count,
                                       const std::uint64_t limit,
                                       const std::uint64_t seed) {
  std::default_random_engine rng{seed};
  std::uniform_int_distribution<std::uint64_t> dist{UINT64_C(0), limit};
  std::vector<std::uint64_t> values(count);
  const std::uint64_t boundary[] = {0,
                                    1,
                                    2,
                                    limit,
                                    limit - 1,
                                    limit / 2,
                                    UINT64_C(0x5555'5555'5555'5555),
                                    UINT64_C(0xaaaa'aaaa'aaaa'aaaa)};
  std::uint64_t i{};
  for (; i < std::size(boundary) && i < count; ++i) {
    values[i] = boundary[i] & limit;
  }
  std::ranges::generate(values.begin() + i, values.end(),
                        [&rng, &dist] { return dist(rng); });
  return values;
}

TEST(Packing56AVX512, Metrics) {
  EXPECT_EQ(sventt::Packing56AVX512::values_per_group, 8);
  EXPECT_EQ(sventt::Packing56AVX512::words_per_group, 7);
  EXPECT_EQ(sventt::Packing56AVX512::bytes_per_group, 56);
  EXPECT_EQ(sventt::Packing56AVX512::values_per_block, 64);
  EXPECT_EQ(sventt::Packing56AVX512::words_per_block, 56);
  EXPECT_EQ(sventt::Packing56AVX512::bytes_per_block, 448);
  EXPECT_EQ(sventt::Packing56AVX512::packed_words(0), 0);
  EXPECT_EQ(sventt::Packing56AVX512::packed_words(1), 7);
  EXPECT_EQ(sventt::Packing56AVX512::packed_words(8), 7);
  EXPECT_EQ(sventt::Packing56AVX512::packed_words(9), 14);
  EXPECT_EQ(sventt::Packing56AVX512::packed_bytes(16), 112);
}

TEST(Packing56AVX512, GroupLayoutAndBoundaries) {
  const std::vector<std::uint64_t> input{0,
                                         1,
                                         2,
                                         mask56 - 1,
                                         mask56,
                                         UINT64_C(0x0123'4567'89ab'cdef) &
                                             mask56,
                                         UINT64_C(0xffed'cba9'8765'4321),
                                         UINT64_C(0xa5a5'5a5a'f00f'0ff0)};
  const std::vector<std::uint64_t> masked{
      input[0], input[1], input[2],          input[3],
      input[4], input[5], input[6] & mask56, input[7] & mask56};
  const std::vector<std::byte> expected{reference_pack56(masked)};

  alignas(64) std::array<std::byte, 56 + 16> packed;
  packed.fill(canary);
  sventt::Packing56AVX512::pack_group(packed.data(), input.data());
  for (std::uint64_t i{}; i < 56; ++i) {
    ASSERT_EQ(packed[i], expected[i]) << "packed byte " << i;
  }
  for (std::uint64_t i{56}; i < packed.size(); ++i) {
    ASSERT_EQ(packed[i], canary) << "guard byte " << i;
  }

  std::array<std::uint64_t, 8 + 2> output;
  output.fill(UINT64_C(0xdead'beef'dead'beef));
  sventt::Packing56AVX512::unpack_group(output.data(), packed.data());
  for (std::uint64_t lane{}; lane < 8; ++lane) {
    ASSERT_EQ(output[lane], masked[lane]) << "lane " << lane;
    ASSERT_EQ(output[lane] >> 56, 0) << "lane " << lane;
  }
  for (std::uint64_t i{8}; i < output.size(); ++i) {
    ASSERT_EQ(output[i], UINT64_C(0xdead'beef'dead'beef));
  }
}

TEST(Packing56AVX512, UnalignedBuffers) {
  const std::vector<std::uint64_t> input{make_values(8, mask56, 101)};
  const std::vector<std::byte> expected{reference_pack56(input)};

  for (std::uint64_t offset{}; offset < 8; ++offset) {
    std::vector<std::byte> packed(offset + 56 + 16, canary);
    sventt::Packing56AVX512::pack_group(&packed[offset], input.data());
    for (std::uint64_t i{}; i < 56; ++i) {
      ASSERT_EQ(packed[offset + i], expected[i]);
    }
    for (std::uint64_t i{offset + 56}; i < packed.size(); ++i) {
      ASSERT_EQ(packed[i], canary);
    }

    std::array<std::uint64_t, 8> output;
    sventt::Packing56AVX512::unpack_group(output.data(), &packed[offset]);
    for (std::uint64_t lane{}; lane < 8; ++lane) {
      ASSERT_EQ(output[lane], input[lane] & mask56);
    }

    constexpr std::uint64_t stream_count{67};
    std::vector<std::uint64_t> values{
        make_values(stream_count, mask56, 102 + offset)};
    const std::uint64_t bytes{
        sventt::Packing56AVX512::packed_bytes(stream_count)};
    const std::vector<std::byte> expected_stream{reference_pack56(values)};
    std::vector<std::byte> stream_packed(offset + bytes + 16, canary);
    sventt::Packing56AVX512::pack(&stream_packed[offset], values.data(),
                                  stream_count);
    for (std::uint64_t i{}; i < bytes; ++i) {
      ASSERT_EQ(stream_packed[offset + i], expected_stream[i]);
    }
    for (std::uint64_t i{offset + bytes}; i < stream_packed.size(); ++i) {
      ASSERT_EQ(stream_packed[i], canary);
    }

    std::vector<std::uint64_t> unpacked(values.size() + 2, canary_value);
    sventt::Packing56AVX512::unpack(unpacked.data(), &stream_packed[offset],
                                    values.size());
    for (std::uint64_t i{}; i < values.size(); ++i) {
      ASSERT_EQ(unpacked[i], values[i] & mask56);
    }
    for (std::uint64_t i{values.size()}; i < unpacked.size(); ++i) {
      ASSERT_EQ(unpacked[i], canary_value);
    }
  }
}

TEST(Packing56AVX512, ArbitraryCountsRoundTrip) {
  const std::vector<std::uint64_t> counts{
      0,  1,  2,  3,  4,  5,  6,  7,   8,   9,   15,  16,  17,  23,  24,
      25, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 1000};
  for (const std::uint64_t count : counts) {
    const std::vector<std::uint64_t> values{
        make_values(count, mask56, 200 + count)};
    const std::vector<std::byte> expected{reference_pack56(values)};
    const std::uint64_t bytes{sventt::Packing56AVX512::packed_bytes(count)};
    ASSERT_EQ(bytes, expected.size());

    std::vector<std::byte> packed(16 + bytes + 16, canary);
    sventt::Packing56AVX512::pack(count == 0 ? nullptr : &packed[16],
                                  count == 0 ? nullptr : values.data(), count);
    for (std::uint64_t i{}; i < bytes; ++i) {
      ASSERT_EQ(packed[16 + i], expected[i])
          << "count " << count << " byte " << i;
    }
    for (std::uint64_t i{}; i < 16; ++i) {
      ASSERT_EQ(packed[i], canary) << "count " << count;
      ASSERT_EQ(packed[16 + bytes + i], canary) << "count " << count;
    }

    std::vector<std::uint64_t> output(count + 2, canary_value);
    sventt::Packing56AVX512::unpack(count == 0 ? nullptr : output.data(),
                                    count == 0 ? nullptr : &packed[16], count);
    for (std::uint64_t i{}; i < count; ++i) {
      ASSERT_EQ(output[i], values[i] & mask56)
          << "count " << count << " index " << i;
    }
    for (std::uint64_t i{count}; i < output.size(); ++i) {
      ASSERT_EQ(output[i], canary_value) << "count " << count;
    }
  }
}

TEST(Packing56AVX512, BlockVectors) {
  constexpr std::uint64_t values_count{
      sventt::Packing56AVX512::values_per_block};
  const std::vector<std::uint64_t> input{
      make_values(values_count, mask56, 350)};
  const std::vector<std::byte> expected{reference_pack56(input)};
  ASSERT_EQ(expected.size(), sventt::Packing56AVX512::bytes_per_block);

  __m512i src[8];
  for (std::uint64_t i{}; i < 8; ++i) {
    src[i] = sventt::avx512::load(&input[i * 8]);
  }
  __m512i packed[7];
  sventt::Packing56AVX512::pack_block_vectors(packed, src);

  alignas(64) std::array<std::byte, 448> packed_bytes;
  for (std::uint64_t i{}; i < 7; ++i) {
    sventt::avx512::store(
        reinterpret_cast<std::uint64_t *>(&packed_bytes[i * 64]), packed[i]);
  }
  for (std::uint64_t i{}; i < packed_bytes.size(); ++i) {
    ASSERT_EQ(packed_bytes[i], expected[i]) << "packed byte " << i;
  }

  __m512i loaded[7];
  for (std::uint64_t i{}; i < 7; ++i) {
    loaded[i] = sventt::avx512::load(
        reinterpret_cast<const std::uint64_t *>(&packed_bytes[i * 64]));
  }
  __m512i output[8];
  sventt::Packing56AVX512::unpack_block_vectors(output, loaded);
  for (std::uint64_t i{}; i < 8; ++i) {
    const auto lanes{extract_lanes(output[i])};
    for (std::uint64_t lane{}; lane < 8; ++lane) {
      ASSERT_EQ(lanes[lane], input[i * 8 + lane] & mask56);
    }
  }
}

TEST(Packing56AVX512, GroupOperationsAndWordOverloads) {
  for (std::uint64_t groups : {0, 1, 2, 3, 7, 8, 15}) {
    const std::uint64_t count{groups * 8};
    const std::vector<std::uint64_t> values{
        make_values(count, mask56, 300 + groups)};
    const std::vector<std::byte> expected{reference_pack56(values)};

    std::vector<std::uint64_t> packed_words(
        sventt::Packing56AVX512::packed_words(count), canary_value);
    sventt::Packing56AVX512::pack_groups(packed_words.data(), values.data(),
                                         groups);
    const auto *const packed_bytes{
        reinterpret_cast<const std::byte *>(packed_words.data())};
    for (std::uint64_t i{}; i < packed_words.size() * 8; ++i) {
      ASSERT_EQ(packed_bytes[i], expected[i]);
    }

    std::vector<std::uint64_t> output(count + 1, canary_value);
    sventt::Packing56AVX512::unpack_groups(output.data(), packed_words.data(),
                                           groups);
    for (std::uint64_t i{}; i < count; ++i) {
      ASSERT_EQ(output[i], values[i] & mask56);
    }
    ASSERT_EQ(output[count], canary_value);

    std::vector<std::byte> packed_stream(
        sventt::Packing56AVX512::packed_bytes(count), canary);
    sventt::Packing56AVX512::pack(packed_stream.data(), values.data(), count);
    ASSERT_EQ(packed_stream, expected);

    std::vector<std::uint64_t> output_stream(count, canary_value);
    sventt::Packing56AVX512::unpack(output_stream.data(), packed_words.data(),
                                    count);
    for (std::uint64_t i{}; i < count; ++i) {
      ASSERT_EQ(output_stream[i], values[i] & mask56);
    }
  }
}

TEST(Packing56AVX512, LargeStream) {
  constexpr std::uint64_t count{100003};
  const std::vector<std::uint64_t> values{make_values(count, mask56, 400)};
  std::vector<std::uint64_t> packed(
      sventt::Packing56AVX512::packed_words(count), canary_value);
  sventt::Packing56AVX512::pack(packed.data(), values.data(), count);
  std::vector<std::uint64_t> output(count, canary_value);
  sventt::Packing56AVX512::unpack(output.data(), packed.data(), count);
  for (std::uint64_t i{}; i < count; ++i) {
    ASSERT_EQ(output[i], values[i] & mask56) << "index " << i;
  }
}

TEST(Packing48AVX512, Metrics) {
  EXPECT_EQ(sventt::Packing48AVX512::values_per_group, 4);
  EXPECT_EQ(sventt::Packing48AVX512::words_per_group, 3);
  EXPECT_EQ(sventt::Packing48AVX512::bytes_per_group, 24);
  EXPECT_EQ(sventt::Packing48AVX512::values_per_block, 32);
  EXPECT_EQ(sventt::Packing48AVX512::words_per_block, 24);
  EXPECT_EQ(sventt::Packing48AVX512::bytes_per_block, 192);
  EXPECT_EQ(sventt::Packing48AVX512::packed_words(0), 0);
  EXPECT_EQ(sventt::Packing48AVX512::packed_words(1), 3);
  EXPECT_EQ(sventt::Packing48AVX512::packed_words(4), 3);
  EXPECT_EQ(sventt::Packing48AVX512::packed_words(5), 6);
  EXPECT_EQ(sventt::Packing48AVX512::packed_bytes(8), 48);
}

TEST(Packing48AVX512, GroupLayoutAndBoundaries) {
  const std::vector<std::uint64_t> input{0, 1, mask48 - 1,
                                         UINT64_C(0x0000'abcd'1234'5678),
                                         UINT64_C(0xffff'1234'5678'9abc)};
  const std::vector<std::uint64_t> masked{input[0], input[1], input[2],
                                          input[3] & mask48, input[4] & mask48};

  alignas(64) std::array<std::byte, 24 + 16> packed;
  packed.fill(canary);
  sventt::Packing48AVX512::pack_group(packed.data(), input.data());
  const std::vector<std::byte> expected0{reference_pack48(
      std::vector<std::uint64_t>{masked.begin(), masked.begin() + 4})};
  for (std::uint64_t i{}; i < 24; ++i) {
    ASSERT_EQ(packed[i], expected0[i]) << "packed byte " << i;
  }
  for (std::uint64_t i{24}; i < packed.size(); ++i) {
    ASSERT_EQ(packed[i], canary) << "guard byte " << i;
  }

  const std::uint64_t word0{read64le(&packed[0])};
  const std::uint64_t word1{read64le(&packed[8])};
  const std::uint64_t word2{read64le(&packed[16])};
  ASSERT_EQ(word0 & mask48, masked[0]);
  ASSERT_EQ(word1 & mask48, masked[1]);
  ASSERT_EQ(word2 & mask48, masked[2]);
  ASSERT_EQ(word0 >> 48, (masked[3] >> 0) & 0xffff);
  ASSERT_EQ(word1 >> 48, (masked[3] >> 16) & 0xffff);
  ASSERT_EQ(word2 >> 48, (masked[3] >> 32) & 0xffff);

  std::array<std::uint64_t, 4 + 2> output;
  output.fill(canary_value);
  sventt::Packing48AVX512::unpack_group(output.data(), packed.data());
  for (std::uint64_t lane{}; lane < 4; ++lane) {
    ASSERT_EQ(output[lane], masked[lane]) << "lane " << lane;
    ASSERT_EQ(output[lane] >> 48, 0) << "lane " << lane;
  }
  for (std::uint64_t i{4}; i < output.size(); ++i) {
    ASSERT_EQ(output[i], canary_value);
  }

  sventt::Packing48AVX512::pack_group(packed.data(), &input[1]);
  const std::vector<std::byte> expected1{reference_pack48(
      std::vector<std::uint64_t>{masked.begin() + 1, masked.end()})};
  for (std::uint64_t i{}; i < 24; ++i) {
    ASSERT_EQ(packed[i], expected1[i]);
  }
}

TEST(Packing48AVX512, UnalignedBuffers) {
  const std::vector<std::uint64_t> input{make_values(4, mask48, 501)};
  const std::vector<std::byte> expected{reference_pack48(input)};

  for (std::uint64_t offset{}; offset < 8; ++offset) {
    std::vector<std::byte> packed(offset + 24 + 16, canary);
    sventt::Packing48AVX512::pack_group(&packed[offset], input.data());
    for (std::uint64_t i{}; i < 24; ++i) {
      ASSERT_EQ(packed[offset + i], expected[i]);
    }
    for (std::uint64_t i{offset + 24}; i < packed.size(); ++i) {
      ASSERT_EQ(packed[i], canary);
    }

    std::array<std::uint64_t, 4> output;
    sventt::Packing48AVX512::unpack_group(output.data(), &packed[offset]);
    for (std::uint64_t lane{}; lane < 4; ++lane) {
      ASSERT_EQ(output[lane], input[lane] & mask48);
    }

    constexpr std::uint64_t stream_count{37};
    const std::vector<std::uint64_t> values{
        make_values(stream_count, mask48, 502)};
    const std::uint64_t bytes{
        sventt::Packing48AVX512::packed_bytes(stream_count)};
    const std::vector<std::byte> expected_stream{reference_pack48(values)};
    std::vector<std::byte> stream_packed(offset + bytes + 16, canary);
    sventt::Packing48AVX512::pack(&stream_packed[offset], values.data(),
                                  stream_count);
    for (std::uint64_t i{}; i < bytes; ++i) {
      ASSERT_EQ(stream_packed[offset + i], expected_stream[i]);
    }
    for (std::uint64_t i{offset + bytes}; i < stream_packed.size(); ++i) {
      ASSERT_EQ(stream_packed[i], canary);
    }

    std::vector<std::uint64_t> unpacked(values.size() + 2, canary_value);
    sventt::Packing48AVX512::unpack(unpacked.data(), &stream_packed[offset],
                                    values.size());
    for (std::uint64_t i{}; i < values.size(); ++i) {
      ASSERT_EQ(unpacked[i], values[i] & mask48);
    }
    for (std::uint64_t i{values.size()}; i < unpacked.size(); ++i) {
      ASSERT_EQ(unpacked[i], canary_value);
    }
  }
}

TEST(Packing48AVX512, ArbitraryCountsRoundTrip) {
  const std::vector<std::uint64_t> counts{
      0,  1,  2,  3,  4,  5,  6,  7,   8,   9,   15,  16,  17,  23,  24,
      25, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 1000};
  for (const std::uint64_t count : counts) {
    const std::vector<std::uint64_t> values{
        make_values(count, mask48, 600 + count)};
    const std::vector<std::byte> expected{reference_pack48(values)};
    const std::uint64_t bytes{sventt::Packing48AVX512::packed_bytes(count)};
    ASSERT_EQ(bytes, expected.size());

    std::vector<std::byte> packed(16 + bytes + 16, canary);
    sventt::Packing48AVX512::pack(count == 0 ? nullptr : &packed[16],
                                  count == 0 ? nullptr : values.data(), count);
    for (std::uint64_t i{}; i < bytes; ++i) {
      ASSERT_EQ(packed[16 + i], expected[i])
          << "count " << count << " byte " << i;
    }
    for (std::uint64_t i{}; i < 16; ++i) {
      ASSERT_EQ(packed[i], canary) << "count " << count;
      ASSERT_EQ(packed[16 + bytes + i], canary) << "count " << count;
    }

    std::vector<std::uint64_t> output(count + 2, canary_value);
    sventt::Packing48AVX512::unpack(count == 0 ? nullptr : output.data(),
                                    count == 0 ? nullptr : &packed[16], count);
    for (std::uint64_t i{}; i < count; ++i) {
      ASSERT_EQ(output[i], values[i] & mask48)
          << "count " << count << " index " << i;
    }
    for (std::uint64_t i{count}; i < output.size(); ++i) {
      ASSERT_EQ(output[i], canary_value) << "count " << count;
    }
  }
}

TEST(Packing48AVX512, BlockVectors) {
  constexpr std::uint64_t values_count{
      sventt::Packing48AVX512::values_per_block};
  const std::vector<std::uint64_t> input{
      make_values(values_count, mask48, 750)};
  const std::vector<std::byte> expected{reference_pack48(input)};
  ASSERT_EQ(expected.size(), sventt::Packing48AVX512::bytes_per_block);

  __m512i src[4];
  for (std::uint64_t i{}; i < 4; ++i) {
    src[i] = sventt::avx512::load(&input[i * 8]);
  }
  __m512i packed[3];
  sventt::Packing48AVX512::pack_block_vectors(packed, src);

  alignas(64) std::array<std::byte, 192> packed_bytes;
  for (std::uint64_t i{}; i < 3; ++i) {
    sventt::avx512::store(
        reinterpret_cast<std::uint64_t *>(&packed_bytes[i * 64]), packed[i]);
  }
  for (std::uint64_t i{}; i < packed_bytes.size(); ++i) {
    ASSERT_EQ(packed_bytes[i], expected[i]) << "packed byte " << i;
  }

  __m512i loaded[3];
  for (std::uint64_t i{}; i < 3; ++i) {
    loaded[i] = sventt::avx512::load(
        reinterpret_cast<const std::uint64_t *>(&packed_bytes[i * 64]));
  }
  __m512i output[4];
  sventt::Packing48AVX512::unpack_block_vectors(output, loaded);
  for (std::uint64_t i{}; i < 4; ++i) {
    const auto lanes{extract_lanes(output[i])};
    for (std::uint64_t lane{}; lane < 8; ++lane) {
      ASSERT_EQ(lanes[lane], input[i * 8 + lane] & mask48);
    }
  }
}

TEST(Packing48AVX512, PairAndGroupOperations) {
  for (std::uint64_t groups : {0, 1, 2, 3, 4, 7, 8, 15, 16}) {
    const std::uint64_t count{groups * 4};
    const std::vector<std::uint64_t> values{
        make_values(count, mask48, 700 + groups)};
    const std::vector<std::byte> expected{reference_pack48(values)};

    std::vector<std::uint64_t> packed_words(
        sventt::Packing48AVX512::packed_words(count), canary_value);
    sventt::Packing48AVX512::pack_groups(packed_words.data(), values.data(),
                                         groups);
    const auto *const packed_bytes{
        reinterpret_cast<const std::byte *>(packed_words.data())};
    for (std::uint64_t i{}; i < packed_words.size() * 8; ++i) {
      ASSERT_EQ(packed_bytes[i], expected[i]);
    }

    std::vector<std::uint64_t> output(count + 1, canary_value);
    sventt::Packing48AVX512::unpack_groups(output.data(), packed_words.data(),
                                           groups);
    for (std::uint64_t i{}; i < count; ++i) {
      ASSERT_EQ(output[i], values[i] & mask48);
    }
    ASSERT_EQ(output[count], canary_value);

    std::vector<std::byte> packed_stream(
        sventt::Packing48AVX512::packed_bytes(count), canary);
    sventt::Packing48AVX512::pack(packed_stream.data(), values.data(), count);
    ASSERT_EQ(packed_stream, expected);

    std::vector<std::uint64_t> output_stream(count, canary_value);
    sventt::Packing48AVX512::unpack(output_stream.data(), packed_words.data(),
                                    count);
    for (std::uint64_t i{}; i < count; ++i) {
      ASSERT_EQ(output_stream[i], values[i] & mask48);
    }
  }

  const std::vector<std::uint64_t> pair_input{make_values(8, mask48, 800)};
  const std::vector<std::byte> pair_expected{reference_pack48(pair_input)};
  alignas(64) std::array<std::byte, 48 + 16> packed;
  packed.fill(canary);
  sventt::Packing48AVX512::pack_pair(packed.data(), pair_input.data());
  for (std::uint64_t i{}; i < 48; ++i) {
    ASSERT_EQ(packed[i], pair_expected[i]);
  }
  for (std::uint64_t i{48}; i < packed.size(); ++i) {
    ASSERT_EQ(packed[i], canary);
  }
  std::array<std::uint64_t, 8 + 2> output;
  output.fill(canary_value);
  sventt::Packing48AVX512::unpack_pair(output.data(), packed.data());
  for (std::uint64_t lane{}; lane < 8; ++lane) {
    ASSERT_EQ(output[lane], pair_input[lane] & mask48);
  }
  ASSERT_EQ(output[8], canary_value);
}

TEST(Packing48AVX512, LargeStream) {
  constexpr std::uint64_t count{100003};
  const std::vector<std::uint64_t> values{make_values(count, mask48, 900)};
  std::vector<std::uint64_t> packed(
      sventt::Packing48AVX512::packed_words(count), canary_value);
  sventt::Packing48AVX512::pack(packed.data(), values.data(), count);
  std::vector<std::uint64_t> output(count, canary_value);
  sventt::Packing48AVX512::unpack(output.data(), packed.data(), count);
  for (std::uint64_t i{}; i < count; ++i) {
    ASSERT_EQ(output[i], values[i] & mask48) << "index " << i;
  }
}

} // namespace

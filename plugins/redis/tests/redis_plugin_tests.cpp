/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <buffer_wrapper.hpp>
#include <execution_context.hpp>
#include <host_table.hpp>
#include <json_support.hpp>
#include <numeric>
#include <redis_cluster_table.hpp>
#include <string>
#include <vector>

using namespace nve;
using namespace nve::plugin;
using namespace nlohmann::literals;

// get_keys() with a generous buffer returns exactly `expected`; a smaller buffer is filled to capacity.
template <typename KeyType>
void expect_stored_keys(const host_table_ptr_t& tab, context_ptr_t& ctx, std::vector<KeyType> expected) {
  std::vector<KeyType> out(expected.size() + 8, KeyType{-1});
  ASSERT_EQ(tab->get_keys(ctx, static_cast<int64_t>(out.size()), out.data()), static_cast<int64_t>(expected.size()));
  out.resize(expected.size());
  std::sort(out.begin(), out.end());
  std::sort(expected.begin(), expected.end());
  ASSERT_EQ(out, expected);
  if (expected.size() > 1) {
    const int64_t capacity{static_cast<int64_t>(expected.size()) / 2};
    ASSERT_EQ(tab->get_keys(ctx, capacity, out.data()), capacity);
  }
  ASSERT_THROW(tab->get_keys(ctx, -1, out.data()), nve::Exception);
}

TEST(redis_plugin, parse_table_conf) {
  const RedisClusterTableConfig conf{{sizeof(int32_t), 16, DataType_t::BFloat},
                                     1024,
                                     2,
                                     Partitioner_t::AlwaysZero,
                                     {1},
                                     "whatever",
                                     7,
                                     {1024, OverflowHandler_t::EvictLRU, 0.5}};
  std::cout << static_cast<nlohmann::json>(conf) << '\n';

  nlohmann::json json(R"(
    {
      "key_size": 4,
      "max_value_size": 16,
      "value_dtype": "bfloat",

      "max_batch_size": 1024,

      "num_partitions": 2,
      "partitioner": "always_zero",
      "workgroups": [1],
      "hash_key": "whatever",

      "string_namespace_id": 7,

      "overflow_policy": {
        "overflow_margin": 1024,
        "handler": "evict_lru",
        "resolution_margin": 0.5
      }
    }
  )"_json);
  ASSERT_TRUE(is_json_subset(json, static_cast<nlohmann::json>(conf)));

  RedisClusterTableConfig parsed_conf(json);
  ASSERT_EQ(static_cast<nlohmann::json>(parsed_conf), static_cast<nlohmann::json>(conf));
}

TEST(redis_plugin, parse_factory_conf) {
  const RedisClusterTableFactoryConfig conf{
      {},    "localhost:7000", "admin",       "12345",      true /*single_node*/, false,   3,
      true,  "my_bundle.crt",  "my_cert.pem", "my_key.pem", "my_sni"};
  std::cout << static_cast<nlohmann::json>(conf) << '\n';

  nlohmann::json json(R"({
    "address": "localhost:7000",
    "user_name": "admin",
    "password": "12345",
    "single_node": true,

    "keep_alive": false,
    "connections_per_node": 3,

    "use_tls": true,
    "ca_certificate": "my_bundle.crt",
    "client_certificate": "my_cert.pem",
    "client_key": "my_key.pem",
    "server_name_identification": "my_sni"
  })"_json);
  ASSERT_TRUE(is_json_subset(json, static_cast<nlohmann::json>(conf)));

  RedisClusterTableFactoryConfig parsed_conf(json);
  ASSERT_EQ(static_cast<nlohmann::json>(parsed_conf), static_cast<nlohmann::json>(conf));
}

// End-to-end CRUD against a live standalone Redis in string mode (`num_partitions == 0`). Uses a
// `string_namespace_id` so the test namespaces its own keys (and `clear()` uses SCAN+DEL rather than wiping
// the whole DB). Fails when no Redis server is reachable.
TEST(redis_plugin, single_node_string_crud) {
  using key_type = int64_t;

  RedisClusterTableFactoryConfig fac_conf;
  fac_conf.address = "localhost:6379";
  fac_conf.single_node = true;

  RedisClusterTableFactory fac{fac_conf};

  // String mode: unpartitioned, no shared hash key, namespaced by `string_namespace_id`.
  const int64_t max_value_size{16};
  nlohmann::json table_conf{{"key_size", sizeof(key_type)},
                            {"max_value_size", max_value_size},
                            {"value_dtype", "float32"},
                            {"num_partitions", 0},
                            {"string_namespace_id", 987654321}};
  host_table_ptr_t tab{std::dynamic_pointer_cast<HostTableLike>(fac.produce(7, table_conf))};
  auto ctx = tab->create_execution_context(0, 0, nullptr, nullptr);

  // Probe connectivity; redis-plus-plus connects lazily, so the first command reveals an outage.
  try {
    tab->clear(ctx);
  } catch (const std::exception& e) {
    GTEST_FAIL() << "No standalone Redis reachable at localhost:6379: " << e.what();
  }

  const int64_t n{2000};
  const int64_t value_stride{max_value_size};

  // Unique keys so every lookup resolves to a distinct entry.
  std::vector<key_type> keys(to_uint(n));
  std::iota(keys.begin(), keys.end(), key_type{1});

  // Deterministic per-key value payloads.
  std::vector<char> values(to_uint(n * value_stride));
  for (int64_t i{}; i != n; ++i) {
    for (int64_t j{}; j != max_value_size; ++j) {
      values[to_uint(i * value_stride + j)] = static_cast<char>((i * 31 + j) & 0xff);
    }
  }

  std::vector<bitmask64_t> hit_mask(to_uint(ceil_div(n, bitmask64::num_bits)));
  std::vector<char> out_values(to_uint(n * value_stride));
  std::vector<int64_t> out_value_sizes(to_uint(n));

  const size_t keys_bytes{to_uint(n) * sizeof(key_type)};

  auto keys_bw = [&](const key_type* p) {
    return std::make_shared<BufferWrapper<const void>>(ctx, "keys", p, keys_bytes);
  };
  auto hit_mask_bw = [&]() {
    return std::make_shared<BufferWrapper<bitmask64_t>>(ctx, "hit_mask", hit_mask.data(),
                                                      hit_mask.size() * sizeof(bitmask64_t));
  };
  auto values_in_bw = [&]() {
    return std::make_shared<BufferWrapper<const void>>(ctx, "values_in", values.data(),
                                                       values.size());
  };
  auto values_out_bw = [&]() {
    return std::make_shared<BufferWrapper<void>>(ctx, "values_out", out_values.data(),
                                                 out_values.size());
  };
  auto value_sizes_bw = [&]() {
    return std::make_shared<BufferWrapper<int64_t>>(ctx, "value_sizes", out_value_sizes.data(),
                                                    out_value_sizes.size() * sizeof(int64_t));
  };

  int64_t cnt{};

  // Empty table -> no hits.
  std::fill(hit_mask.begin(), hit_mask.end(), 0);
  tab->reset_lookup_counter(ctx);
  tab->find(ctx, n, keys_bw(keys.data()), hit_mask_bw(), value_stride, nullptr, nullptr);
  tab->get_lookup_counter(ctx, &cnt);
  ASSERT_EQ(cnt, 0);
  ASSERT_EQ(tab->size(ctx), 0);

  // Insert -> find returns every key with the original payload.
  tab->insert(ctx, n, keys_bw(keys.data()), value_stride, max_value_size, values_in_bw());
  ASSERT_EQ(tab->size(ctx), n);
  expect_stored_keys(tab, ctx, keys);

  std::fill(hit_mask.begin(), hit_mask.end(), 0);
  std::fill(out_values.begin(), out_values.end(), 0);
  tab->reset_lookup_counter(ctx);
  tab->find(ctx, n, keys_bw(keys.data()), hit_mask_bw(), value_stride, values_out_bw(),
            value_sizes_bw());
  tab->get_lookup_counter(ctx, &cnt);
  ASSERT_EQ(cnt, n);
  for (int64_t i{}; i != n; ++i) {
    ASSERT_EQ(out_value_sizes[to_uint(i)], max_value_size) << "i=" << i;
    for (int64_t j{}; j != max_value_size; ++j) {
      ASSERT_EQ(out_values[to_uint(i * value_stride + j)],
                values[to_uint(i * value_stride + j)])
          << "mismatch at key " << i << " byte " << j;
    }
  }

  // Erase the first half; only the second half should remain.
  const int64_t half{n / 2};
  tab->erase(ctx, half, keys_bw(keys.data()));
  ASSERT_EQ(tab->size(ctx), n - half);
  expect_stored_keys(tab, ctx, std::vector<key_type>(keys.begin() + half, keys.end()));

  std::fill(hit_mask.begin(), hit_mask.end(), 0);
  tab->reset_lookup_counter(ctx);
  tab->find(ctx, n, keys_bw(keys.data()), hit_mask_bw(), value_stride, nullptr, nullptr);
  tab->get_lookup_counter(ctx, &cnt);
  ASSERT_EQ(cnt, n - half);

  // Clear (SCAN+DEL by prefix) removes the rest.
  tab->clear(ctx);
  ASSERT_EQ(tab->size(ctx), 0);
}

// Two string-mode tables sharing one standalone Redis but with distinct `string_namespace_id` values must be
// fully isolated: identical keys map to disjoint Redis keys, `size()` is prefix-scoped, and clearing
// one table leaves the other untouched. Fails when no Redis server is reachable.
TEST(redis_plugin, single_node_string_namespace_id_isolation) {
  using key_type = int64_t;

  RedisClusterTableFactoryConfig fac_conf;
  fac_conf.address = "localhost:6379";
  fac_conf.single_node = true;
  RedisClusterTableFactory fac{fac_conf};

  const int64_t max_value_size{16};
  const int64_t value_stride{max_value_size};
  auto make_table_conf = [&](int64_t string_namespace_id) {
    return nlohmann::json{{"key_size", sizeof(key_type)},
                          {"max_value_size", max_value_size},
                          {"value_dtype", "float32"},
                          {"num_partitions", 0},
                          {"string_namespace_id", string_namespace_id}};
  };

  // Two tables that differ only by their key prefix (table id is irrelevant to key naming in string
  // mode, so isolation must come from the prefix alone).
  host_table_ptr_t tab_a{std::dynamic_pointer_cast<HostTableLike>(fac.produce(1, make_table_conf(111)))};
  host_table_ptr_t tab_b{std::dynamic_pointer_cast<HostTableLike>(fac.produce(2, make_table_conf(222)))};
  auto ctx_a = tab_a->create_execution_context(0, 0, nullptr, nullptr);
  auto ctx_b = tab_b->create_execution_context(0, 0, nullptr, nullptr);

  // Probe connectivity; redis-plus-plus connects lazily, so the first command reveals an outage.
  try {
    tab_a->clear(ctx_a);
    tab_b->clear(ctx_b);
  } catch (const std::exception& e) {
    GTEST_FAIL() << "No standalone Redis reachable at localhost:6379: " << e.what();
  }

  const int64_t n{1500};
  std::vector<key_type> keys(to_uint(n));
  std::iota(keys.begin(), keys.end(), key_type{1});

  // Distinct payloads per table so a cross-read would be detectable.
  auto make_values = [&](uint8_t salt) {
    std::vector<char> v(to_uint(n * value_stride));
    for (int64_t i{}; i != n; ++i) {
      for (int64_t j{}; j != max_value_size; ++j) {
        v[to_uint(i * value_stride + j)] = static_cast<char>((i + j + salt) & 0xff);
      }
    }
    return v;
  };
  const std::vector<char> values_a{make_values(0x10)};
  const std::vector<char> values_b{make_values(0x20)};

  auto do_insert = [&](host_table_ptr_t& tab, context_ptr_t& ctx, const std::vector<char>& vals) {
    auto kbw = std::make_shared<BufferWrapper<const void>>(ctx, "keys", keys.data(),
                                                           to_uint(n) * sizeof(key_type));
    auto vbw = std::make_shared<BufferWrapper<const void>>(ctx, "values", vals.data(), vals.size());
    tab->insert(ctx, n, std::move(kbw), value_stride, max_value_size, std::move(vbw));
  };

  // Find all `keys` in `tab`; writes the hit count to `cnt_out` and, when `expected` is non-null,
  // asserts the returned payloads match it byte-for-byte. Void return so ASSERT_* is allowed.
  auto find_check = [&](host_table_ptr_t& tab, context_ptr_t& ctx, const std::vector<char>* expected,
                        int64_t& cnt_out) {
    std::vector<bitmask64_t> hit_mask(to_uint(ceil_div(n, bitmask64::num_bits)), 0);
    std::vector<char> out(to_uint(n * value_stride), 0);
    auto kbw = std::make_shared<BufferWrapper<const void>>(ctx, "keys", keys.data(),
                                                           to_uint(n) * sizeof(key_type));
    auto hbw = std::make_shared<BufferWrapper<bitmask64_t>>(
        ctx, "hit_mask", hit_mask.data(), hit_mask.size() * sizeof(bitmask64_t));
    auto vbw = std::make_shared<BufferWrapper<void>>(ctx, "values", out.data(), out.size());
    tab->reset_lookup_counter(ctx);
    tab->find(ctx, n, std::move(kbw), std::move(hbw), value_stride,
              expected ? vbw : std::shared_ptr<BufferWrapper<void>>{}, nullptr);
    tab->get_lookup_counter(ctx, &cnt_out);
    if (expected) {
      for (size_t b{}; b != out.size(); ++b) {
        ASSERT_EQ(out[b], (*expected)[b]) << "payload mismatch at byte " << b;
      }
    }
  };

  // Insert disjoint data into each table.
  do_insert(tab_a, ctx_a, values_a);
  do_insert(tab_b, ctx_b, values_b);

  // `size()` is prefix-scoped: each table sees only its own n keys, not the combined 2*n.
  ASSERT_EQ(tab_a->size(ctx_a), n);
  ASSERT_EQ(tab_b->size(ctx_b), n);

  int64_t cnt{};
  // Each table reads back its own payloads despite the keys being identical.
  find_check(tab_a, ctx_a, &values_a, cnt);
  ASSERT_EQ(cnt, n);
  find_check(tab_b, ctx_b, &values_b, cnt);
  ASSERT_EQ(cnt, n);

  // Clearing A (SCAN+DEL by prefix 111) must not touch B (prefix 222).
  tab_a->clear(ctx_a);
  ASSERT_EQ(tab_a->size(ctx_a), 0);
  ASSERT_EQ(tab_b->size(ctx_b), n);
  find_check(tab_a, ctx_a, nullptr, cnt);
  ASSERT_EQ(cnt, 0);
  find_check(tab_b, ctx_b, &values_b, cnt);
  ASSERT_EQ(cnt, n);

  // Clean up the remaining table.
  tab_b->clear(ctx_b);
  ASSERT_EQ(tab_b->size(ctx_b), 0);
}

// String mode with `num_partitions > 1` fans the client-side work across thread-pool tasks. Results
// must be identical to the single-threaded path: every key found with its exact payload, prefix-scoped
// size/clear. Uses a key prefix so the parallel prefixed `find` path (per-task scratch buffers) is
// exercised too. Skips gracefully when no Redis server is reachable.
TEST(redis_plugin, single_node_string_parallel_crud) {
  using key_type = int64_t;

  RedisClusterTableFactoryConfig fac_conf;
  fac_conf.address = "localhost:6379";
  fac_conf.single_node = true;
  RedisClusterTableFactory fac{fac_conf};

  const int64_t max_value_size{24};
  const int64_t value_stride{max_value_size};
  // num_partitions == 4 -> 4 parallel work partitions over plain Redis strings.
  nlohmann::json table_conf{{"key_size", sizeof(key_type)},
                            {"max_value_size", max_value_size},
                            {"value_dtype", "e4m3"},
                            {"num_partitions", 4},
                            {"string_namespace_id", 555}};
  host_table_ptr_t tab{std::dynamic_pointer_cast<HostTableLike>(fac.produce(11, table_conf))};
  auto ctx = tab->create_execution_context(0, 0, nullptr, nullptr);

  try {
    tab->clear(ctx);
  } catch (const std::exception& e) {
    GTEST_SKIP() << "No standalone Redis reachable at localhost:6379: " << e.what();
  }

  // Span many mask words so the work genuinely splits across the 4 partitions.
  const int64_t n{8000};
  std::vector<key_type> keys(to_uint(n));
  std::iota(keys.begin(), keys.end(), key_type{1});

  std::vector<char> values(to_uint(n * value_stride));
  for (int64_t i{}; i != n; ++i) {
    for (int64_t j{}; j != max_value_size; ++j) {
      values[to_uint(i * value_stride + j)] = static_cast<char>((i * 7 + j) & 0xff);
    }
  }

  std::vector<bitmask64_t> hit_mask(to_uint(ceil_div(n, bitmask64::num_bits)));
  std::vector<char> out_values(to_uint(n * value_stride));

  auto keys_bw = [&]() {
    return std::make_shared<BufferWrapper<const void>>(ctx, "keys", keys.data(),
                                                       to_uint(n) * sizeof(key_type));
  };
  auto hit_mask_bw = [&]() {
    return std::make_shared<BufferWrapper<bitmask64_t>>(
        ctx, "hit_mask", hit_mask.data(), hit_mask.size() * sizeof(bitmask64_t));
  };

  int64_t cnt{};

  // Insert (parallel) then find (parallel) — every key hits with its exact payload.
  tab->insert(ctx, n, keys_bw(), value_stride, max_value_size,
              std::make_shared<BufferWrapper<const void>>(ctx, "values_in", values.data(),
                                                          values.size()));
  ASSERT_EQ(tab->size(ctx), n);

  std::fill(hit_mask.begin(), hit_mask.end(), 0);
  std::fill(out_values.begin(), out_values.end(), 0);
  tab->reset_lookup_counter(ctx);
  tab->find(ctx, n, keys_bw(), hit_mask_bw(), value_stride,
            std::make_shared<BufferWrapper<void>>(ctx, "values_out", out_values.data(),
                                                  out_values.size()),
            nullptr);
  tab->get_lookup_counter(ctx, &cnt);
  ASSERT_EQ(cnt, n);
  ASSERT_EQ(out_values, values) << "parallel find returned wrong payloads";
  // Every key's hit bit must be set.
  for (int64_t i{}; i != n; ++i) {
    const bool hit{bitmask64::get(hit_mask[to_uint(i / bitmask64::num_bits)], i % bitmask64::num_bits)};
    ASSERT_TRUE(hit) << "missing hit for key " << i;
  }

  // Erase a sub-range across partitions, then confirm only the rest remains.
  const int64_t erase_n{n / 2};
  tab->erase(ctx, erase_n, keys_bw());
  ASSERT_EQ(tab->size(ctx), n - erase_n);

  std::fill(hit_mask.begin(), hit_mask.end(), 0);
  tab->reset_lookup_counter(ctx);
  tab->find(ctx, n, keys_bw(), hit_mask_bw(), value_stride, nullptr, nullptr);
  tab->get_lookup_counter(ctx, &cnt);
  ASSERT_EQ(cnt, n - erase_n);

  tab->clear(ctx);
  ASSERT_EQ(tab->size(ctx), 0);
}

// Cluster (hash) mode stores values and metadata in separate per-partition hashes. Repeated finds
// must return the original payloads for every overflow handler, i.e., metadata updates must never
// touch the value hash. Skips gracefully when no Redis cluster is reachable.
TEST(redis_plugin, cluster_meta_does_not_clobber_values) {
  using key_type = int64_t;

  RedisClusterTableFactoryConfig fac_conf;
  fac_conf.address = "localhost:7000";
  RedisClusterTableFactory fac{fac_conf};

  const int64_t max_value_size{16};
  const int64_t value_stride{max_value_size};
  const int64_t n{1000};

  std::vector<key_type> keys(to_uint(n));
  std::iota(keys.begin(), keys.end(), key_type{1});

  std::vector<char> values(to_uint(n * value_stride));
  for (int64_t i{}; i != n; ++i) {
    for (int64_t j{}; j != max_value_size; ++j) {
      values[to_uint(i * value_stride + j)] = static_cast<char>((i * 31 + j) & 0xff);
    }
  }

  table_id_t table_id{21};
  for (const char* handler : {"evict_random", "evict_lru", "evict_lfu"}) {
    SCOPED_TRACE(handler);

    nlohmann::json table_conf{{"key_size", sizeof(key_type)},
                              {"max_value_size", max_value_size},
                              {"value_dtype", "float32"},
                              {"num_partitions", 2},
                              {"overflow_policy", {{"handler", handler}}}};
    host_table_ptr_t tab{
        std::dynamic_pointer_cast<HostTableLike>(fac.produce(table_id++, table_conf))};
    auto ctx = tab->create_execution_context(0, 0, nullptr, nullptr);

    try {
      tab->clear(ctx);
    } catch (const std::exception& e) {
      GTEST_SKIP() << "No Redis cluster reachable at localhost:7000: " << e.what();
    }

    auto keys_bw{std::make_shared<BufferWrapper<const void>>(ctx, "keys", keys.data(),
                                                             keys.size() * sizeof(key_type))};
    tab->insert(ctx, n, keys_bw, value_stride, max_value_size,
                std::make_shared<BufferWrapper<const void>>(ctx, "values_in", values.data(),
                                                            values.size()));
    ASSERT_EQ(tab->size(ctx), n);
    expect_stored_keys(tab, ctx, keys);

    // The first find updates metadata; the second one would observe any value corruption.
    for (int pass{}; pass != 2; ++pass) {
      std::vector<bitmask64_t> hit_mask(to_uint(ceil_div(n, bitmask64::num_bits)));
      std::vector<char> out_values(values.size());
      std::vector<int64_t> out_value_sizes(to_uint(n));

      int64_t cnt{};
      tab->reset_lookup_counter(ctx);
      tab->find(ctx, n, keys_bw,
                std::make_shared<BufferWrapper<bitmask64_t>>(
                    ctx, "hit_mask", hit_mask.data(), hit_mask.size() * sizeof(bitmask64_t)),
                value_stride,
                std::make_shared<BufferWrapper<void>>(ctx, "values_out", out_values.data(),
                                                      out_values.size()),
                std::make_shared<BufferWrapper<int64_t>>(
                    ctx, "value_sizes", out_value_sizes.data(), out_value_sizes.size() * sizeof(int64_t)));
      tab->get_lookup_counter(ctx, &cnt);
      ASSERT_EQ(cnt, n) << "pass=" << pass;
      for (int64_t i{}; i != n; ++i) {
        ASSERT_EQ(out_value_sizes[to_uint(i)], max_value_size) << "pass=" << pass << " i=" << i;
      }
      ASSERT_EQ(out_values, values) << "pass=" << pass;
    }

    tab->clear(ctx);
    ASSERT_EQ(tab->size(ctx), 0);
  }
}

// Pipelined writes must surface error replies. redis++ only raises an error when its reply is read,
// so insert (which read only the final HLEN) and erase (which read nothing) used to drop them. A plain
// string stored under the partition's metadata hash makes HSETNX/HDEL on it fail with WRONGTYPE.
// Skips when no Redis cluster is reachable.
TEST(redis_plugin, cluster_pipeline_errors_are_reported) {
  using key_type = int64_t;

  RedisClusterTableFactoryConfig fac_conf;
  fac_conf.address = "localhost:7000";
  RedisClusterTableFactory fac{fac_conf};

  const int64_t max_value_size{16};
  const int64_t n{64};
  std::vector<key_type> keys(to_uint(n));
  std::iota(keys.begin(), keys.end(), key_type{1});
  std::vector<char> values(to_uint(n * max_value_size), 'x');

  const table_id_t table_id{97};
  const nlohmann::json table_conf{{"key_size", sizeof(key_type)},
                                  {"max_value_size", max_value_size},
                                  {"value_dtype", "float32"},
                                  {"num_partitions", 1},
                                  {"overflow_policy", {{"handler", "evict_lru"}}}};
  host_table_ptr_t tab{std::dynamic_pointer_cast<HostTableLike>(fac.produce(table_id, table_conf))};
  auto ctx = tab->create_execution_context(0, 0, nullptr, nullptr);
  try {
    tab->clear(ctx);
  } catch (const std::exception& e) {
    GTEST_SKIP() << "No Redis cluster reachable at localhost:7000: " << e.what();
  }

  sw::redis::RedisCluster raw{"tcp://127.0.0.1:7000"};
  const std::string m_key{"nv_nve_table{" + std::to_string(table_id) + "/0}m"};
  raw.set(m_key, "not a hash");

  auto keys_bw{std::make_shared<BufferWrapper<const void>>(ctx, "keys", keys.data(),
                                                           keys.size() * sizeof(key_type))};
  EXPECT_ANY_THROW(tab->insert(ctx, n, keys_bw, max_value_size, max_value_size,
                               std::make_shared<BufferWrapper<const void>>(ctx, "values", values.data(),
                                                                           values.size())));
  EXPECT_ANY_THROW(tab->erase(ctx, n, keys_bw));

  raw.del(m_key);
  tab->clear(ctx);
  ASSERT_EQ(tab->size(ctx), 0);
}

// get_keys() scans in `max_batch_size` batches (HSCAN in hash mode, SCAN in string mode): a small batch size
// forces several batches, and partial reads stop early with distinct stored keys. Skips when no Redis is
// reachable.
void batched_get_keys(const char* address, const bool single_node, const nlohmann::json& table_conf,
                      const table_id_t table_id) {
  using key_type = int64_t;

  RedisClusterTableFactoryConfig fac_conf;
  fac_conf.address = address;
  fac_conf.single_node = single_node;
  RedisClusterTableFactory fac{fac_conf};
  host_table_ptr_t tab{std::dynamic_pointer_cast<HostTableLike>(fac.produce(table_id, table_conf))};
  auto ctx = tab->create_execution_context(0, 0, nullptr, nullptr);

  try {
    tab->clear(ctx);
  } catch (const std::exception& e) {
    GTEST_SKIP() << "No Redis reachable at " << address << ": " << e.what();
  }

  const int64_t max_value_size{table_conf.at("max_value_size").get<int64_t>()};
  const int64_t n{1000};
  std::vector<key_type> keys(to_uint(n));
  std::iota(keys.begin(), keys.end(), key_type{1});
  std::vector<char> values(to_uint(n * max_value_size), 1);
  tab->insert(ctx, n,
              std::make_shared<BufferWrapper<const void>>(ctx, "keys", keys.data(), keys.size() * sizeof(key_type)),
              max_value_size, max_value_size,
              std::make_shared<BufferWrapper<const void>>(ctx, "values_in", values.data(), values.size()));
  ASSERT_EQ(tab->size(ctx), n);
  expect_stored_keys(tab, ctx, keys);

  EXPECT_EQ(tab->get_keys(ctx, 0, nullptr), 0);
  std::vector<key_type> some(300, key_type{-1});
  ASSERT_EQ(tab->get_keys(ctx, 1, some.data()), 1);
  ASSERT_EQ(tab->get_keys(ctx, static_cast<int64_t>(some.size()), some.data()), static_cast<int64_t>(some.size()));
  std::sort(some.begin(), some.end());
  EXPECT_EQ(std::unique(some.begin(), some.end()), some.end()) << "duplicate keys returned";
  EXPECT_TRUE(std::all_of(some.begin(), some.end(), [](const key_type k) { return k >= 1 && k <= n; }));

  tab->clear(ctx);
  ASSERT_EQ(tab->size(ctx), 0);
}

TEST(redis_plugin, single_node_hash_get_keys) {
  batched_get_keys("localhost:6379", true,
                     {{"key_size", sizeof(int64_t)},
                      {"max_value_size", 16},
                      {"value_dtype", "float32"},
                      {"num_partitions", 0},
                      {"hash_key", "nve_test_hash_get_keys"},
                      {"max_batch_size", 64}},
                     31);
}

// String mode SCANs the keyspace by namespace prefix: keys of another namespace in the same DB must not be
// returned. Skips when no Redis is reachable.
TEST(redis_plugin, single_node_string_get_keys) {
  using key_type = int64_t;

  RedisClusterTableFactoryConfig fac_conf;
  fac_conf.address = "localhost:6379";
  fac_conf.single_node = true;
  RedisClusterTableFactory fac{fac_conf};
  nlohmann::json table_conf{{"key_size", sizeof(key_type)},
                            {"max_value_size", 16},
                            {"value_dtype", "float32"},
                            {"num_partitions", 0},
                            {"max_batch_size", 64}};

  // A neighbouring namespace whose keys (outside the 1..1000 range used below) share the DB.
  table_conf["string_namespace_id"] = 434343;
  host_table_ptr_t other{std::dynamic_pointer_cast<HostTableLike>(fac.produce(34, table_conf))};
  auto other_ctx = other->create_execution_context(0, 0, nullptr, nullptr);
  try {
    other->clear(other_ctx);
  } catch (const std::exception& e) {
    GTEST_SKIP() << "No standalone Redis reachable at localhost:6379: " << e.what();
  }
  const int64_t n_other{200};
  std::vector<key_type> other_keys(to_uint(n_other));
  std::iota(other_keys.begin(), other_keys.end(), key_type{1'000'000});
  std::vector<char> other_values(to_uint(n_other * 16), 2);
  other->insert(other_ctx, n_other,
                std::make_shared<BufferWrapper<const void>>(other_ctx, "keys", other_keys.data(),
                                                            other_keys.size() * sizeof(key_type)),
                16, 16,
                std::make_shared<BufferWrapper<const void>>(other_ctx, "values_in", other_values.data(),
                                                            other_values.size()));

  table_conf["string_namespace_id"] = 424242;
  batched_get_keys("localhost:6379", true, table_conf, 33);

  // The neighbour is untouched by the scans and the clear above.
  expect_stored_keys(other, other_ctx, other_keys);
  other->clear(other_ctx);
  ASSERT_EQ(other->size(other_ctx), 0);
}

TEST(redis_plugin, cluster_get_keys) {
  batched_get_keys("localhost:7000", false,
                     {{"key_size", sizeof(int64_t)},
                      {"max_value_size", 16},
                      {"value_dtype", "float32"},
                      {"num_partitions", 2},
                      {"max_batch_size", 64}},
                     32);
}

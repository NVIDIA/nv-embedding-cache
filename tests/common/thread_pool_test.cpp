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

#include <atomic>
#include <algorithm>
#include <chrono>
#include <future>
#include <thread>
#include <vector>
#include <stdexcept>
#include <memory>
#include <thread_pool.hpp>

using namespace std::chrono_literals;
using namespace nve;

TEST(SimpleThreadPool, Init) {
  thread_pool_ptr_t tp{create_thread_pool(R"({"name": "tp", "num_workers": 1})"_json)};
  EXPECT_EQ(1, tp->num_workers());
}

TEST(SimpleThreadPool, SingleTask) {
  thread_pool_ptr_t tp{create_thread_pool(R"({"name": "tp"})")};

  std::atomic<int64_t> tmp{0};
  auto res = tp->submit([&tmp]() { tmp++; });
  EXPECT_TRUE(res.valid());
  res.get();
  EXPECT_EQ(tmp, 1);
}

TEST(SimpleThreadPool, ManyTasks) {
  thread_pool_ptr_t tp{create_thread_pool(R"({"name": "tp"})")};

  constexpr size_t NUM_TASKS = 10000;
  bool tmp_vec[NUM_TASKS];
  for (size_t i = 0; i < NUM_TASKS; i++) {
    tmp_vec[i] = false;
  }

  tp->execute_n(0, NUM_TASKS, [&tmp_vec](size_t i) { tmp_vec[i] = true; });
  for (size_t i = 0; i < NUM_TASKS; i++) {
    EXPECT_TRUE(tmp_vec[i]);
  }
}

TEST(SimpleThreadPool, ParallelSubmit) {
  thread_pool_ptr_t tp{create_thread_pool(R"({"name": "tp"})")};

  constexpr size_t NUM_TASKS = 1234;
  constexpr size_t NUM_WAVES = 7;
  std::atomic<int64_t> tmp_vec[NUM_TASKS];
  for (size_t i = 0; i < NUM_TASKS; i++) {
    tmp_vec[i] = 0;
  }

  // Launch multiple waves to submit at the same time
  std::vector<std::shared_ptr<std::thread>> wave_threads;
  wave_threads.reserve(NUM_WAVES);

  const std::function<void(size_t)>& task = [&tmp_vec](size_t idx) { tmp_vec[idx]++; };

  for (size_t i = 0; i < NUM_WAVES; i++) {
    wave_threads.emplace_back(std::make_shared<std::thread>([task, &tp]() {
      std::vector<std::future<void>> results;
      results.reserve(NUM_TASKS);
      for (size_t j = 0; j < NUM_TASKS; j++) {
        results.emplace_back(tp->submit(std::bind(task, j)));
      }
      for (auto& r : results) {
        r.get();
      }
    }));
  }

  for (auto t : wave_threads) {
    t->join();
  }

  for (size_t i = 0; i < NUM_TASKS; i++) {
    EXPECT_EQ(tmp_vec[i], NUM_WAVES);
  }
}

TEST(SimpleThreadPool, ParallelExecute) {
  thread_pool_ptr_t tp{create_thread_pool(R"({"name": "tp"})")};

  constexpr size_t NUM_TASKS = 1234;
  constexpr size_t NUM_WAVES = 7;
  std::atomic<int64_t> tmp_vec[NUM_TASKS];
  for (size_t i = 0; i < NUM_TASKS; i++) {
    tmp_vec[i] = 0;
  }

  // Launch multiple waves to execute_n at the same time
  std::vector<std::shared_ptr<std::thread>> wave_threads;
  wave_threads.reserve(NUM_WAVES);

  const std::function<void(size_t)>& task = [&tmp_vec](size_t idx) { tmp_vec[idx]++; };

  for (size_t i = 0; i < NUM_WAVES; i++) {
    wave_threads.emplace_back(
        std::make_shared<std::thread>([task, &tp]() { tp->execute_n(0, NUM_TASKS, task); }));
  }

  for (auto t : wave_threads) {
    t->join();
  }

  for (size_t i = 0; i < NUM_TASKS; i++) {
    EXPECT_EQ(tmp_vec[i], NUM_WAVES);
  }
}

TEST(NumaThreadPool, Init) {
  thread_pool_ptr_t tp{create_thread_pool(R"({
    "implementation": "numa",
    "workgroups": [
      {"cpu_socket_index": 0, "numa_node_index": 0, "num_workers": 1},
      {"cpu_socket_index": -1, "numa_node_index": 0, "num_workers": 1}
    ]
  })"_json)};

  EXPECT_EQ(2, tp->num_workgroups());
  EXPECT_EQ(2, tp->num_workers());
}

// execute_n must not rethrow a task's exception while sibling tasks are still running: they may
// reference the caller's stack. Task 0 fails at once; the others finish 100 ms later.
static std::function<void(int64_t)> throwing_task(const std::shared_ptr<std::atomic<int64_t>>& finished) {
  return [finished](const int64_t idx) {
    if (idx == 0) {
      throw std::runtime_error("task 0 failed");
    }
    std::this_thread::sleep_for(0.1s);
    finished->fetch_add(1);
  };
}

TEST(SimpleThreadPool, ExecuteWaitsForAllTasksBeforeRethrow) {
  thread_pool_ptr_t tp{create_thread_pool(R"({"name": "tp", "num_workers": 4})"_json)};
  constexpr int64_t num_tasks{8};
  auto finished = std::make_shared<std::atomic<int64_t>>(0);
  EXPECT_THROW(tp->execute_n(0, num_tasks, throwing_task(finished)), std::runtime_error);
  EXPECT_EQ(finished->load(), num_tasks - 1);
}

// More outer tasks than workers, each running a nested execute_n on the same pool: every worker
// blocks in an outer task, so the inner tasks only finish because their callers run them.
static void expect_nested_execute_completes(const thread_pool_ptr_t& tp,
                                            const std::vector<int64_t>& workgroups) {
  const int64_t num_outer{tp->num_workers() + 2};
  constexpr int64_t num_inner{8};
  std::vector<std::atomic<int64_t>> done(to_uint(num_outer));
  const auto outer = [&](const int64_t i) {
    const auto inner = [&done, i](int64_t) {
      std::this_thread::sleep_for(1ms);
      done[to_uint(i)].fetch_add(1);
    };
    if (workgroups.empty()) {
      tp->execute_n(0, num_inner, inner);
    } else {
      tp->execute_n(0, num_inner, inner, workgroups, 1);
    }
  };
  if (workgroups.empty()) {
    tp->execute_n(0, num_outer, outer);
  } else {
    tp->execute_n(0, num_outer, outer, workgroups, 1);
  }
  for (const std::atomic<int64_t>& d : done) {
    EXPECT_EQ(d.load(), num_inner);
  }
}

TEST(SimpleThreadPool, NestedExecuteSingleWorker) {
  expect_nested_execute_completes(
      create_thread_pool(R"({"name": "tp", "num_workers": 1})"_json), {});
}

// A non-worker caller runs tasks too: with the only worker blocked, it runs all of them.
TEST(SimpleThreadPool, ExternalCallerRunsTasks) {
  thread_pool_ptr_t tp{create_thread_pool(R"({"name": "tp", "num_workers": 1})"_json)};
  std::promise<void> release;
  auto blocker = tp->submit([gate = release.get_future().share()] { gate.wait(); });

  constexpr int64_t num_tasks{4};
  std::vector<std::thread::id> ran_on(to_uint(num_tasks));
  tp->execute_n(0, num_tasks, [&ran_on](int64_t i) { ran_on[to_uint(i)] = std::this_thread::get_id(); });
  for (const std::thread::id& id : ran_on) {
    EXPECT_EQ(id, std::this_thread::get_id());
  }
  release.set_value();
  await(blocker);
}

// `=`, not braces: brace-init from a json wraps it in a one-element array.
const nlohmann::json tp_conf = R"({
  "implementation": "numa",
  "workgroups": [
    {"cpu_socket_index": 0, "numa_node_index": 0},
    {"cpu_socket_index": -1, "numa_node_index": 0}
  ]
})"_json;

TEST(NumaThreadPool, SingleTask) {
  thread_pool_ptr_t tp{create_thread_pool(tp_conf)};

  std::atomic<int64_t> tmp{0};
  auto res{tp->submit([&tmp]() { tmp.fetch_add(1, std::memory_order_relaxed); })};
  EXPECT_TRUE(res.valid());
  await(res);
  EXPECT_EQ(tmp.load(std::memory_order_relaxed), 1);
}

TEST(NumaThreadPool, ManyTasks) {
  thread_pool_ptr_t tp{create_thread_pool(tp_conf)};

  constexpr int64_t num_tasks{10000};
  bool tmp[num_tasks]{};

  tp->execute_n(0, num_tasks, [&tmp](int64_t i) { tmp[i] = true; });

  for (bool t : tmp) {
    EXPECT_TRUE(t);
  }
}

TEST(NumaThreadPool, ParallelSubmit) {
  thread_pool_ptr_t tp{create_thread_pool(tp_conf)};

  constexpr int64_t num_tasks{1234};
  std::atomic_int64_t acc[num_tasks];
  for (std::atomic<int64_t>& a : acc) {
    a.store(0, std::memory_order_relaxed);
  }
  const std::function<void(int64_t)>& task = [&acc](int64_t idx) {
    acc[idx].fetch_add(1, std::memory_order_relaxed);
  };

  // Launch multiple waves with submit_n at the same time.
  constexpr int64_t num_threads{7};
  std::vector<std::thread> threads;
  threads.reserve(num_threads);

  std::atomic_int64_t ready{0};
  std::vector<ThreadPool::result_type> res(num_tasks * num_threads);

  for (int64_t i{}; i < num_threads; ++i) {
    threads.emplace_back([i, &tp, &task, &ready, &res]() {
      // Spinlock until all submission threads have started up.
      ready.fetch_add(1, std::memory_order_relaxed);
      while (ready.load(std::memory_order_relaxed) < num_threads) {
        std::this_thread::yield();
      }

      tp->submit_n(0, num_tasks, task, &res[to_uint(num_tasks * i)]);
      ready.fetch_add(1, std::memory_order_relaxed);
    });
  }

  // Ensure sub-threaads have finished submitting.
  while (ready.load(std::memory_order_relaxed) < num_threads * 2) {
    std::this_thread::yield();
  }
  await(res.begin(), res.end());

  // Check results.
  for (std::atomic_int64_t& a : acc) {
    EXPECT_EQ(a.load(std::memory_order_relaxed), num_threads);
  }

  // Ensure sub-threads are joined, before we destroy the thread objects.
  await(threads.begin(), threads.end());
}

TEST(NumaThreadPool, ParallelExecute) {
  thread_pool_ptr_t tp{create_thread_pool(tp_conf)};

  constexpr int64_t num_tasks{1234};
  std::atomic_int64_t acc[num_tasks];
  for (std::atomic<int64_t>& a : acc) {
    a.store(0, std::memory_order_relaxed);
  }
  const std::function<void(int64_t)>& task = [&acc](int64_t idx) {
    acc[idx].fetch_add(1, std::memory_order_relaxed);
  };

  // Launch multiple waves to execute_n at the same time.
  constexpr int64_t num_threads{7};
  std::vector<std::thread> threads;
  threads.reserve(num_threads);

  std::atomic_int64_t ready{0};

  for (int64_t i{}; i < num_threads; ++i) {
    threads.emplace_back([&tp, &task, &ready]() {
      // Spinlock until all submission threads have started up.
      ready.fetch_add(1, std::memory_order_relaxed);
      while (ready.load(std::memory_order_relaxed) < num_threads) {
        std::this_thread::yield();
      }

      tp->execute_n(0, num_tasks, task);
    });
  }
  await(threads.begin(), threads.end());

  for (std::atomic_int64_t& a : acc) {
    EXPECT_EQ(a.load(std::memory_order_relaxed), num_threads);
  }
}

TEST(NumaThreadPool, ManualScheduleRoundRobin) {
  thread_pool_ptr_t tp{create_thread_pool(tp_conf)};

  constexpr int64_t wave_size{37};
  int64_t tmp[wave_size]{};

  ThreadPool::result_type res[wave_size];
  for (int64_t i{}; i != wave_size; ++i) {
    res[i] = tp->submit(
        [i, &tmp]() {
          std::this_thread::sleep_for(0.1s);
          NVE_LOG_INFO_("Workload processed: ", i);
          tmp[i] += 101;
        },
        i % tp->num_workgroups());
  }
  await_n(res, wave_size);

  for (int64_t t : tmp) {
    EXPECT_EQ(t, 101);
  }
};

TEST(NumaThreadPool, ExecuteInWaves) {
  thread_pool_ptr_t tp{create_thread_pool(tp_conf)};

  constexpr int64_t wave_size{37};
  int64_t tmp[wave_size]{};

  constexpr int64_t num_waves{11};
  for (int64_t i{}; i != num_waves; ++i) {
    tp->execute_n(
        0, wave_size,
        [i, &tmp](const int64_t j) {
          std::this_thread::sleep_for(0.1s);
          tmp[to_uint(j)] += j;
          NVE_LOG_INFO_("Workload processed: ", i, '-', j);
        },
        i % tp->num_workgroups());
  }

  for (size_t j{}; j != wave_size; ++j) {
    EXPECT_EQ(tmp[j], j * num_waves);
  }
}

TEST(NumaThreadPool, MassiveQueuing) {
  thread_pool_ptr_t tp{create_thread_pool(tp_conf)};

  constexpr int64_t wave_size{37};
  std::atomic_int64_t acc[wave_size];
  for (std::atomic_int64_t& a : acc) {
    a.store(0, std::memory_order_relaxed);
  }

  std::vector<std::thread> feeders;
  std::mutex results_access;
  std::vector<ThreadPool::result_type> results;

  constexpr int64_t num_feeders{3};
  constexpr int64_t num_waves{5};

  for (int64_t i{}; i != num_waves; ++i) {
    feeders.clear();
    results.clear();

    for (int64_t k{}; k != num_feeders; ++k) {
      feeders.emplace_back([i, k, &tp, &acc, &results_access, &results]() {
        this_thread_name() = to_string("feeder ", i, '/', k);

        for (int64_t j{}; j != wave_size; ++j) {
          ThreadPool::result_type result{tp->submit(
              [i, j, k, &acc]() {
                std::this_thread::sleep_for(0.1s);
                acc[j].fetch_add(j, std::memory_order_relaxed);
                NVE_LOG_INFO_("Workload processed: ", k, '/', i, '-', j);
              },
              j % tp->num_workgroups())};

          std::lock_guard lock(results_access);
          results.emplace_back(std::move(result));
        }
      });
    }

    await(feeders.begin(), feeders.end());
    await(results.begin(), results.end());
  }

  for (size_t j{}; j != wave_size; ++j) {
    EXPECT_EQ(acc[j], j * num_waves * num_feeders);
  }
}

TEST(NumaThreadPool, ExecuteWaitsForAllTasksBeforeRethrow) {
  thread_pool_ptr_t tp{create_thread_pool(tp_conf)};
  ASSERT_GE(tp->num_workgroups(), 2);  // exercise the multi-workgroup execute_n overload
  constexpr int64_t num_tasks{8};
  auto finished = std::make_shared<std::atomic<int64_t>>(0);
  const std::vector<int64_t> workgroups{0, 1};
  EXPECT_THROW(tp->execute_n(0, num_tasks, throwing_task(finished), workgroups, 1), std::runtime_error);
  EXPECT_EQ(finished->load(), num_tasks - 1);
}

// One worker per workgroup: nested calls finish only because the worker callers claim tasks.
const nlohmann::json small_tp_conf = R"({
  "implementation": "numa",
  "workgroups": [
    {"cpu_socket_index": -1, "numa_node_index": 0, "num_workers": 1},
    {"cpu_socket_index": -1, "numa_node_index": 0, "num_workers": 1}
  ]
})"_json;

TEST(NumaThreadPool, NestedExecuteSmallWorkgroups) {
  expect_nested_execute_completes(create_thread_pool(small_tp_conf), {});
  expect_nested_execute_completes(create_thread_pool(small_tp_conf), {0, 1});
}

// A non-worker caller only waits, so every task runs on a (NUMA-bound) worker.
TEST(NumaThreadPool, ExternalCallerOnlyWaits) {
  thread_pool_ptr_t tp{create_thread_pool(small_tp_conf)};
  constexpr int64_t num_tasks{16};
  std::vector<std::thread::id> ran_on(to_uint(num_tasks));
  const auto record = [&ran_on](int64_t i) { ran_on[to_uint(i)] = std::this_thread::get_id(); };
  for (const bool multi_workgroup : {false, true}) {
    std::fill(ran_on.begin(), ran_on.end(), std::this_thread::get_id());
    if (multi_workgroup) {
      tp->execute_n(0, num_tasks, record, std::vector<int64_t>{0, 1}, 2);
    } else {
      tp->execute_n(0, num_tasks, record, 1);
    }
    for (const std::thread::id& id : ran_on) {
      EXPECT_NE(id, std::this_thread::get_id()) << "multi_workgroup " << multi_workgroup;
    }
  }
}

// Any NVE pool worker claims, not only this pool's: a SimpleThreadPool task finishes a call into
// a NumaThreadPool whose only workers are blocked.
TEST(NumaThreadPool, OtherPoolWorkerCallerRunsTasks) {
  thread_pool_ptr_t numa{create_thread_pool(small_tp_conf)};
  thread_pool_ptr_t simple{create_thread_pool(R"({"name": "tp", "num_workers": 1})"_json)};
  std::promise<void> release;
  const std::shared_future<void> gate{release.get_future().share()};
  std::vector<ThreadPool::result_type> blockers;
  for (int64_t wg{}; wg < numa->num_workgroups(); ++wg) {
    blockers.push_back(numa->submit([gate] { gate.wait(); }, wg));
  }

  std::atomic<int64_t> done{0};
  auto caller = simple->submit([&] {
    numa->execute_n(0, 8, [&done](int64_t) { done.fetch_add(1); }, std::vector<int64_t>{0, 1}, 1);
  });
  const bool finished{caller.wait_for(10s) == std::future_status::ready};
  release.set_value();
  await(caller);
  await(blockers.begin(), blockers.end());
  EXPECT_TRUE(finished);
  EXPECT_EQ(done.load(), 8);
}

// Forwards to a pool and records how many tasks each submit_n queues per workgroup.
class SubmitRecordingPool final : public ThreadPool {
 public:
  explicit SubmitRecordingPool(thread_pool_ptr_t inner)
      : ThreadPool(ThreadPoolConfig{}),
        submitted(to_uint(inner->num_workgroups())),
        inner_(std::move(inner)) {}

  std::vector<int64_t> submitted;

  int64_t num_workers() const noexcept override { return inner_->num_workers(); }
  int64_t num_workgroups() const noexcept override { return inner_->num_workgroups(); }
  int64_t workgroup_num_workers(int64_t workgroup) const noexcept override {
    return inner_->workgroup_num_workers(workgroup);
  }
  result_type submit(task_type task, int64_t workgroup) override {
    return inner_->submit(std::move(task), workgroup);
  }
  int64_t submit_n(int64_t task_idx, int64_t num_tasks, const indexed_task_type& task,
                   result_type* results, int64_t workgroup) override {
    submitted[to_uint(workgroup)] += num_tasks;  // Only called from the test thread.
    return inner_->submit_n(task_idx, num_tasks, task, results, workgroup);
  }

 private:
  thread_pool_ptr_t inner_;
};

// Each workgroup gets at most as many helpers as it has workers, not as the whole pool has.
TEST(NumaThreadPool, HelpersCappedByWorkgroupWorkers) {
  const nlohmann::json conf = R"({
    "implementation": "numa",
    "workgroups": [
      {"cpu_socket_index": -1, "numa_node_index": 0, "num_workers": 1},
      {"cpu_socket_index": -1, "numa_node_index": 0, "num_workers": 2}
    ]
  })"_json;
  thread_pool_ptr_t numa{create_thread_pool(conf)};
  EXPECT_EQ(numa->num_workers(), 3);
  EXPECT_EQ(numa->workgroup_num_workers(0), 1);
  EXPECT_EQ(numa->workgroup_num_workers(1), 2);
  EXPECT_EQ(numa->workgroup_num_workers(2), 0);

  SubmitRecordingPool tp{numa};
  constexpr int64_t num_tasks{100};
  std::atomic<int64_t> done{0};
  tp.execute_n(0, num_tasks, [&done](int64_t) { done.fetch_add(1); }, std::vector<int64_t>{0, 1}, 1);
  EXPECT_EQ(done.load(), num_tasks);
  EXPECT_EQ(tp.submitted, (std::vector<int64_t>{1, 2}));
}

// Every task runs exactly once, whatever the burst size, workgroup list or partial last burst.
TEST(NumaThreadPool, ExecuteWorkgroupsRunsEachTaskOnce) {
  thread_pool_ptr_t tp{create_thread_pool(tp_conf)};
  ASSERT_GE(tp->num_workgroups(), 2);  // exercise the multi-workgroup execute_n overload
  const std::vector<std::vector<int64_t>> workgroup_lists{{0, 1}, {1, 0, 1}, {0, 1, 2, 3}};
  for (const std::vector<int64_t>& workgroups : workgroup_lists) {
    for (const int64_t num_tasks : {1, 2, 7, 37, 100}) {
      for (const int64_t tasks_per_workgroup : {0, 1, 3, 8, 200}) {
        constexpr int64_t first_idx{5};
        std::vector<std::atomic<int64_t>> hits(to_uint(num_tasks));
        const int64_t next = tp->execute_n(
            first_idx, num_tasks, [&hits](int64_t i) { hits[to_uint(i - first_idx)].fetch_add(1); },
            workgroups, tasks_per_workgroup);
        EXPECT_EQ(next, first_idx + num_tasks);
        for (size_t i{}; i < hits.size(); ++i) {
          EXPECT_EQ(hits[i].load(), 1) << "task " << i << " of " << num_tasks << ", burst "
                                       << tasks_per_workgroup << ", " << workgroups.size()
                                       << " workgroups";
        }
      }
    }
  }
}

TEST(InlineThreadPool, Singleton) {
  thread_pool_ptr_t tp{InlineThreadPool::instance()};
  ASSERT_NE(nullptr, tp);
  EXPECT_EQ(tp, InlineThreadPool::instance());
  EXPECT_EQ(1, tp->num_workers());
  EXPECT_EQ(1, tp->num_workgroups());
}

TEST(InlineThreadPool, RunsOnCallerThread) {
  thread_pool_ptr_t tp{InlineThreadPool::instance()};

  std::thread::id task_thread;
  auto res = tp->submit([&task_thread]() { task_thread = std::this_thread::get_id(); });
  ASSERT_TRUE(res.valid());
  // Already complete when submit returns: no wait needed.
  EXPECT_EQ(std::future_status::ready, res.wait_for(0s));
  res.get();
  EXPECT_EQ(std::this_thread::get_id(), task_thread);
}

TEST(InlineThreadPool, ManyTasksInOrder) {
  thread_pool_ptr_t tp{InlineThreadPool::instance()};

  constexpr int64_t NUM_TASKS = 1000;
  std::vector<int64_t> order;
  order.reserve(NUM_TASKS);
  // Ignored workgroup argument must not be rejected.
  const int64_t next = tp->execute_n(5, NUM_TASKS, [&order](int64_t i) { order.push_back(i); }, 3);
  EXPECT_EQ(5 + NUM_TASKS, next);
  ASSERT_EQ(static_cast<size_t>(NUM_TASKS), order.size());
  for (int64_t i = 0; i < NUM_TASKS; i++) {
    EXPECT_EQ(5 + i, order[static_cast<size_t>(i)]);
  }
}

TEST(InlineThreadPool, ExecuteRunsDirectly) {
  thread_pool_ptr_t tp{InlineThreadPool::instance()};

  std::thread::id task_thread;
  tp->execute([&task_thread]() { task_thread = std::this_thread::get_id(); });
  EXPECT_EQ(std::this_thread::get_id(), task_thread);
  EXPECT_THROW(tp->execute([]() { throw std::runtime_error("boom"); }), std::runtime_error);

  // Workgroup-collection overload (used by partitioned host tables) with a bogus workgroup list.
  const std::vector<int64_t> workgroups{4, 9};
  std::vector<int64_t> order;
  const int64_t next = tp->execute_n(0, 7, [&order](int64_t i) { order.push_back(i); }, workgroups, 2);
  EXPECT_EQ(7, next);
  EXPECT_EQ((std::vector<int64_t>{0, 1, 2, 3, 4, 5, 6}), order);
}

TEST(InlineThreadPool, SubmitNWithoutResults) {
  thread_pool_ptr_t tp{InlineThreadPool::instance()};

  int64_t sum = 0;
  tp->submit_n(0, 10, [&sum](int64_t i) { sum += i; }, /*results=*/nullptr, 0);
  EXPECT_EQ(45, sum);
}

TEST(InlineThreadPool, ExceptionCapturedInFuture) {
  thread_pool_ptr_t tp{InlineThreadPool::instance()};

  auto res = tp->submit([]() { throw std::runtime_error("boom"); });
  EXPECT_THROW(res.get(), std::runtime_error);
  EXPECT_THROW(tp->execute_n(0, 3, [](int64_t i) { if (i == 1) throw std::runtime_error("boom"); }),
               std::runtime_error);
}

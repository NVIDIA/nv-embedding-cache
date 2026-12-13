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

#include <atomic>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <regex>
#include <thread_pool.hpp>
#include <vector>

namespace nve {

void ThreadPoolConfig::check() const {
  static const std::regex name_pattern{R"(^[\w\d]+$)"};
  NVE_CHECK_(std::regex_match(name, name_pattern));
}

ThreadPool::ThreadPool(const ThreadPoolConfig& config) : name{config.name} {}

// Shared by all pools: a worker blocked in a nested call into another pool must claim there too.
static thread_local bool t_is_pool_worker{false};

void ThreadPool::mark_pool_worker_() noexcept { t_is_pool_worker = true; }

int64_t ThreadPool::submit_n(int64_t task_idx, const int64_t num_tasks,
                             const indexed_task_type& task, result_type* results,
                             const int64_t workgroup) {
  if (results) {
    for (int64_t i{}; i < num_tasks; ++i) {
      results[i] = submit(std::bind(task, task_idx++), workgroup);
    }
  } else {
    for (int64_t i{}; i < num_tasks; ++i) {
      submit(std::bind(task, task_idx++), workgroup);
    }
  }
  return task_idx;
}

int64_t ThreadPool::execute_dynamic_(const int64_t task_idx, const int64_t num_tasks,
                                     const indexed_task_type& task,
                                     const int64_t* const workgroups, const int64_t num_groups,
                                     const int64_t tasks_per_workgroup) {
  // A worker caller must claim to avoid deadlock; with a single workgroup there is no placement to
  // keep, so any caller may as well help.
  const bool caller_runs{t_is_pool_worker || num_workgroups() == 1};

  // Group g owns bursts g, g + num_groups, ...
  const int64_t burst{tasks_per_workgroup};
  std::vector<int64_t> group_sizes(to_uint(num_groups));
  for (int64_t first{}; first < num_tasks; first += burst) {
    group_sizes[to_uint(first / burst % num_groups)] += std::min(burst, num_tasks - first);
  }

  // Shared with the helpers, which may be dequeued after this call returned.
  struct Batch {
    explicit Batch(const int64_t n) : next(new std::atomic<int64_t>[to_uint(n)]()) {}
    std::unique_ptr<std::atomic<int64_t>[]> next;  // Next unclaimed task of each group.
    std::atomic<int64_t> num_done{0};
    std::mutex guard;
    std::condition_variable on_done;
    std::exception_ptr error;
  };
  const std::shared_ptr<Batch> batch{std::make_shared<Batch>(num_groups)};

  const auto finish = [batch, num_tasks](const int64_t n) {
    if (batch->num_done.fetch_add(n) + n == num_tasks) {
      std::lock_guard lock(batch->guard);  // Pairs with the caller's predicate check.
      batch->on_done.notify_all();
    }
  };
  // Runs group g's unclaimed tasks. `task` is only touched after a successful claim, which is
  // impossible once the caller drained every group and returned.
  const auto drain = [batch, &task, task_idx, burst, num_groups, finish](const int64_t g,
                                                                         const int64_t size) {
    for (int64_t m; (m = batch->next[to_uint(g)].fetch_add(1)) < size;) {
      try {
        task(task_idx + (g + m / burst * num_groups) * burst + m % burst);
      } catch (...) {
        std::lock_guard lock(batch->guard);
        if (!batch->error) batch->error = std::current_exception();
      }
      finish(1);
    }
  };

  std::exception_ptr submit_error;
  try {
    for (int64_t g{}; g < num_groups; ++g) {
      NVE_CHECK_(workgroups[g] >= 0 && workgroups[g] < num_workgroups(),
                 "`workgroup` is out of range!");
      const int64_t size{group_sizes[to_uint(g)]};
      // A working caller covers one task of a lone group. Helpers drain until nothing is left, so
      // any beyond the group's worker count would only be dequeued once all were claimed.
      const int64_t max_helpers{std::max<int64_t>(workgroup_num_workers(workgroups[g]), 1)};
      const int64_t num_helpers{
          std::min(caller_runs && num_groups == 1 ? size - 1 : size, max_helpers)};
      if (num_helpers > 0) {
        submit_n(0, num_helpers, [drain, g, size](int64_t) { drain(g, size); }, nullptr,
                 workgroups[g]);
      }
    }
  } catch (...) {
    submit_error = std::current_exception();
  }

  // After a failed submission, drop the unclaimed tasks instead of running them.
  for (int64_t g{}; g < num_groups; ++g) {
    const int64_t size{group_sizes[to_uint(g)]};
    if (!submit_error) {
      if (caller_runs) drain(g, size);
    } else {
      const int64_t claimed{batch->next[to_uint(g)].exchange(size)};
      if (claimed < size) finish(size - claimed);
    }
  }

  std::unique_lock lock(batch->guard);
  batch->on_done.wait(lock, [&batch, num_tasks] { return batch->num_done.load() == num_tasks; });
  if (submit_error) std::rethrow_exception(submit_error);
  if (batch->error) std::rethrow_exception(batch->error);
  return task_idx + num_tasks;
}

}  // namespace nve

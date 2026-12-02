#pragma once

#include <thread>
#include <vector>
#include <mutex>
#include<functional>
#include<atomic>
#include <iostream>
#include<latch>
#include<memory>

struct Batch {
    explicit Batch(std::vector<std::function<void()>>&& task):
        tasks(std::move(task)),
        count(tasks.size()),
        done(static_cast<std::ptrdiff_t>(count)){

    }
    std::vector<std::function<void()>> tasks;
    std::size_t count;
    std::atomic<std::size_t> indexCounter_{0};
    std::latch done;
};

class ThreadPool {
public:
    explicit ThreadPool(const std::size_t thread_num) : activeBatch_(),
                                                        batchId_(0) {
        threadPool_.reserve(thread_num);
        for (std::size_t i = 0; i < thread_num; ++i) {
            threadPool_.emplace_back([this](std::stop_token st) {
                worker(st);
            });
        }
    }

    ~ThreadPool() {
        for (auto& t : threadPool_) {
            t.request_stop();
        }
        batchId_.fetch_add(1, std::memory_order_release);
        batchId_.notify_all();
    }

    void addTask(std::function<void()>&& task) {
        taskBatch_.emplace_back(task);
    }

    void executeAll() {
        if (taskBatch_.empty()) {
            return;
        }

        auto batch = std::make_shared<Batch>(std::move(taskBatch_));
        taskBatch_.clear();

        activeBatch_.store(batch, std::memory_order_release);
        batchId_.fetch_add(1, std::memory_order_release);
        batchId_.notify_all();

        drainTask(*batch);
        batch->done.wait();

        activeBatch_.store(std::shared_ptr<Batch>{}, std::memory_order_release);
    }

private:
    std::atomic<std::shared_ptr<Batch>> activeBatch_;
    std::atomic<std::size_t> batchId_;
    std::vector<std::jthread> threadPool_;
    std::vector<std::function<void()>> taskBatch_;

private:
    void worker(std::stop_token st) {
        std::size_t lastSeenBatch = 0;
        while (!st.stop_requested()) {
            batchId_.wait(lastSeenBatch, std::memory_order_acquire);
            if (st.stop_requested()) {
                return;
            }
            const auto currBatch = batchId_.load(std::memory_order_acquire);
            if (currBatch == lastSeenBatch) {continue;}
            lastSeenBatch = currBatch;

            if (auto batch = activeBatch_.load(std::memory_order_acquire);
                batch != nullptr && batch->count > 0) {
                drainTask(*batch);
            }
        }
    }

    void drainTask(Batch& batch) {
        //const std::size_t count = taskBatch_.size();
        while (true) {
            const auto idx = batch.indexCounter_.fetch_add(1, std::memory_order_relaxed);
            if (idx >= batch.count) {break;}
            batch.tasks[idx]();
            batch.done.count_down();
        }
    }
};

#pragma once

#include "types.hpp"
#include "detector.hpp"
#include "thread_safe_queue.hpp"
#include <thread>
#include <atomic>
#include <memory>
#include <map>

class InferenceScheduler {
public:
    InferenceScheduler(const RuleConfig& rule_cfg, const std::string& model_path, ThreadSafeQueue<LiveFrame>& input_queue, ThreadSafeQueue<DetectionResult>& output_queue);
    ~InferenceScheduler();

    void start();
    void stop();

private:
    void run();

    RuleConfig m_rule_cfg;
    ThreadSafeQueue<LiveFrame>& m_input_queue;
    ThreadSafeQueue<DetectionResult>& m_output_queue;
    
    std::unique_ptr<YoloDetector> m_detector;
    std::thread m_thread;
    std::atomic<bool> m_running;
};

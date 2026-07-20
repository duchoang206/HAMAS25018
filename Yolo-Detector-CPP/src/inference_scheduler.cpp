#include "inference_scheduler.hpp"
#include <chrono>
#include <iostream>

InferenceScheduler::InferenceScheduler(const RuleConfig& rule_cfg, const std::string& model_path, ThreadSafeQueue<LiveFrame>& input_queue, ThreadSafeQueue<DetectionResult>& output_queue)
    : m_rule_cfg(rule_cfg), m_input_queue(input_queue), m_output_queue(output_queue), m_running(false) {
    
    int img_size = rule_cfg.img_size.value_or(416);
    m_detector = std::make_unique<YoloDetector>(model_path, rule_cfg.conf_threshold, img_size);
}

InferenceScheduler::~InferenceScheduler() {
    stop();
}

void InferenceScheduler::start() {
    if (m_running) return;
    m_running = true;
    m_thread = std::thread(&InferenceScheduler::run, this);
}

void InferenceScheduler::stop() {
    m_running = false;
    if (m_thread.joinable()) {
        m_thread.join();
    }
}

void InferenceScheduler::run() {
    while (m_running) {
        std::vector<LiveFrame> batch;
        auto first_frame_opt = m_input_queue.wait_and_pop_timeout(100); // 100ms timeout to check m_running
        
        if (!first_frame_opt) continue;
        
        batch.push_back(*first_frame_opt);
        auto start = std::chrono::steady_clock::now();
        
        while (batch.size() < static_cast<size_t>(m_rule_cfg.batch_size) && m_running) {
            auto now = std::chrono::steady_clock::now();
            auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(now - start).count();
            int remaining_ms = m_rule_cfg.batch_timeout_ms - elapsed_ms;
            
            if (remaining_ms <= 0) break;
            
            auto next_frame_opt = m_input_queue.wait_and_pop_timeout(std::min(remaining_ms, 10)); // max 10ms wait
            if (next_frame_opt) {
                // Check if camera_id already in batch to prevent duplicate cameras in same batch (optional depending on logic)
                // For simplicity, we just add it
                batch.push_back(*next_frame_opt);
            }
        }
        
        if (!m_running) break;
        
        try {
            auto results = m_detector->infer_batch(batch);
            for (const auto& res : results) {
                m_output_queue.push(res);
            }
        } catch (const std::exception& e) {
            std::cerr << "Inference error: " << e.what() << "\n";
        }
    }
}

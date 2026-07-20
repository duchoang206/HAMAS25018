#pragma once

#include "types.hpp"
#include "thread_safe_queue.hpp"
#include "camera_reader.hpp"
#include "inference_scheduler.hpp"
#include "zone_reasoner.hpp"
#include "websocket_server.hpp"

#include <vector>
#include <string>
#include <memory>
#include <thread>
#include <atomic>

class VisionRuntime {
public:
    VisionRuntime(const std::string& project_root);
    ~VisionRuntime();

    void run_loop();
    void stop();

private:
    void load_configs();
    void consumer_loop();
    void broadcast_state();

    std::string m_project_root;
    
    std::vector<CameraConfig> m_camera_configs;
    RuleConfig m_rule_cfg;
    IngestConfig m_ingest_cfg;
    std::vector<ZoneConfig> m_zone_configs;

    ThreadSafeQueue<LiveFrame> m_inference_queue;
    ThreadSafeQueue<DetectionResult> m_logic_queue;

    std::vector<std::unique_ptr<CameraReader>> m_readers;
    std::unique_ptr<InferenceScheduler> m_scheduler;
    std::unique_ptr<ZoneReasoner> m_reasoner;
    std::unique_ptr<WebsocketServer> m_server;

    std::thread m_consumer_thread;
    std::atomic<bool> m_running;
    
    // States
    std::vector<ZoneState> m_current_states;
    std::mutex m_state_mtx;
};

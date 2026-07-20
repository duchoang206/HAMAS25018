#include "vision_runtime.hpp"
#include <nlohmann/json.hpp>
#include <fstream>
#include <iostream>
#include <chrono>

using json = nlohmann::json;

VisionRuntime::VisionRuntime(const std::string& project_root)
    : m_project_root(project_root), m_running(false) {
    load_configs();
}

VisionRuntime::~VisionRuntime() {
    stop();
}

void VisionRuntime::load_configs() {
    // Read cameras.json
    std::ifstream cam_file(m_project_root + "/configs/cameras.json");
    if (cam_file.is_open()) {
        json j; cam_file >> j;
        for (const auto& c : j) {
            CameraConfig cfg;
            cfg.camera_id = c.value("camera_id", std::string(""));
            cfg.name = c.value("name", std::string(""));
            cfg.camera_type = c.value("camera_type", std::string(""));
            cfg.source_type = c.value("source_type", std::string(""));
            cfg.source_path = c.value("source_path", std::string(""));
            cfg.model_path = c.value("model_path", std::string(m_project_root + "/weights/best_int8.onnx"));
            cfg.zone_config = c.value("zone_config", std::string(""));
            cfg.infer_every_n_frames = c.value("infer_every_n_frames", 1);
            cfg.enabled = c.value("enabled", true);
            if (cfg.enabled) m_camera_configs.push_back(cfg);
        }
    }

    // Read rules.json
    std::ifstream rule_file(m_project_root + "/configs/rules.json");
    if (rule_file.is_open()) {
        json j; rule_file >> j;
        m_rule_cfg.spatial_method = j.value("spatial_method", std::string("bbox_center"));
        m_rule_cfg.enter_window = j.value("enter_window", 3);
        m_rule_cfg.enter_count = j.value("enter_count", 2);
        m_rule_cfg.exit_window = j.value("exit_window", 3);
        m_rule_cfg.exit_count = j.value("exit_count", 2);
        m_rule_cfg.unknown_timeout_sec = j.value("unknown_timeout_sec", 10.0);
        m_rule_cfg.conf_threshold = j.value("conf_threshold", 0.25f);
        m_rule_cfg.img_size = j.value("img_size", 416);
        m_rule_cfg.batch_size = j.value("batch_size", 1);
        m_rule_cfg.batch_timeout_ms = j.value("batch_timeout_ms", 100);
        m_rule_cfg.max_pending_requests = j.value("max_pending_requests", 100);
    }
    
    // Just mock load one zone config for demo, should load dynamically
    std::ifstream zone_file(m_project_root + "/configs/zones_cam1.json");
    if (zone_file.is_open()) {
        json j; zone_file >> j;
        if (j.contains("zones") && j["zones"].is_array()) {
            for (const auto& z : j["zones"]) {
                ZoneConfig zc;
            zc.zone_id = z.value("zone_id", std::string(""));
            zc.node_name = z.value("node_name", std::string(""));
            zc.target_object = z.value("target_object", std::string("person"));
            for (const auto& p : z["polygon"]) {
                zc.polygon.push_back({p[0].get<float>(), p[1].get<float>()});
            }
            if (z.contains("target_objects")) {
                std::vector<std::string> objs;
                for (const auto& to : z["target_objects"]) objs.push_back(to.get<std::string>());
                zc.target_objects = objs;
            }
                zc.enabled = z.value("enabled", true);
                m_zone_configs.push_back(zc);
            }
        }
    }
}

void VisionRuntime::run_loop() {
    m_running = true;

    m_server = std::make_unique<WebsocketServer>("0.0.0.0", 2112);
    m_server->start();

    m_reasoner = std::make_unique<ZoneReasoner>(m_zone_configs, m_rule_cfg);

    // Initialize one common scheduler
    std::string model_path = m_project_root + "/weights/best_int8.onnx";
    m_scheduler = std::make_unique<InferenceScheduler>(m_rule_cfg, model_path, m_inference_queue, m_logic_queue);
    m_scheduler->start();

    for (const auto& cam : m_camera_configs) {
        auto reader = std::make_unique<CameraReader>(cam.camera_id, cam.source_path, m_inference_queue, m_ingest_cfg);
        reader->start();
        m_readers.push_back(std::move(reader));
    }

    m_consumer_thread = std::thread(&VisionRuntime::consumer_loop, this);

    std::cout << "VisionRuntime started successfully." << std::endl;
    
    while (m_running) {
        std::this_thread::sleep_for(std::chrono::seconds(1));
        broadcast_state();
    }
}

void VisionRuntime::stop() {
    m_running = false;
    for (auto& reader : m_readers) {
        reader->stop();
    }
    if (m_scheduler) m_scheduler->stop();
    if (m_server) m_server->stop();
    
    if (m_consumer_thread.joinable()) {
        m_consumer_thread.join();
    }
}

void VisionRuntime::consumer_loop() {
    while (m_running) {
        auto res_opt = m_logic_queue.wait_and_pop_timeout(100);
        if (!res_opt) continue;

        auto obs_list = m_reasoner->observe(*res_opt, 1920, 1080); // Assuming 1920x1080 if not passed

        std::lock_guard<std::mutex> lock(m_state_mtx);
        for (const auto& obs : obs_list) {
            bool found = false;
            for (auto& st : m_current_states) {
                if (st.camera_id == obs.camera_id && st.zone_id == obs.zone_id) {
                    st.state = obs.target_present ? "Occupied" : "Empty";
                    st.score = obs.matched_confidence.value_or(0.0f);
                    st.timestamp = obs.timestamp;
                    found = true;
                    break;
                }
            }
            if (!found) {
                ZoneState st;
                st.camera_id = obs.camera_id;
                st.zone_id = obs.zone_id;
                st.state = obs.target_present ? "Occupied" : "Empty";
                st.score = obs.matched_confidence.value_or(0.0f);
                st.timestamp = obs.timestamp;
                st.health = "online";
                m_current_states.push_back(st);
            }
        }
    }
}

void VisionRuntime::broadcast_state() {
    std::lock_guard<std::mutex> lock(m_state_mtx);
    json j;
    j["timestamp"] = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count() / 1000.0;
    
    json slots = json::array();
    for (const auto& st : m_current_states) {
        json s;
        s["camera_id"] = st.camera_id;
        s["zone_id"] = st.zone_id;
        s["state"] = st.state;
        s["score"] = st.score;
        s["timestamp"] = st.timestamp;
        slots.push_back(s);
    }
    j["slots"] = slots;

    if (m_server && !slots.empty()) {
        m_server->broadcast(j.dump());
    }
}

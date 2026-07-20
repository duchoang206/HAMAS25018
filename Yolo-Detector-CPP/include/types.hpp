#pragma once

#include <string>
#include <vector>
#include <optional>
#include <tuple>
#include <array>
#include <opencv2/opencv.hpp>

struct CameraConfig {
    std::string camera_id;
    std::string camera_type;
    std::string name;
    std::string source_type;
    std::string source_path;
    std::string model_path;
    std::string zone_config;
    int infer_every_n_frames;
    bool enabled = true;
};

struct IngestConfig {
    std::string stream_profile = "main";
    bool latest_frame_only = true;
    double reader_output_fps = 10.0;
    double expected_source_fps = 25.0;
    int buffer_size = 1;
    double reconnect_delay_sec = 1.0;
    std::string rtsp_transport = "tcp";
    int open_timeout_msec = 2000;
    int read_timeout_msec = 1000;
    int skip_sleep_ms = 2;
};

struct ZoneConfig {
    std::string zone_id;
    std::string node_name;
    std::string target_object;
    std::vector<std::pair<float, float>> polygon;
    std::optional<std::string> spatial_method;
    std::optional<std::vector<std::string>> target_objects;
    bool enabled = true;
};

struct RuleConfig {
    std::string spatial_method;
    int enter_window;
    int enter_count;
    int exit_window;
    int exit_count;
    double unknown_timeout_sec;
    float conf_threshold;
    std::optional<int> img_size;
    int batch_size = 1;
    int batch_timeout_ms = 0;
    int max_pending_requests = 0;
};

struct Detection {
    std::string class_name;
    float confidence;
    std::array<int, 4> bbox_xyxy; // [x1, y1, x2, y2]
};

struct DetectionResult {
    std::string camera_id;
    int frame_id;
    double timestamp;
    std::vector<Detection> detections;
};

struct ZoneObservation {
    std::string camera_id;
    std::string zone_id;
    int frame_id;
    double timestamp;
    bool target_present;
    std::optional<float> matched_confidence;
};

struct ZoneState {
    std::string camera_id;
    std::string zone_id;
    std::string state;
    float score;
    double timestamp;
    std::string health;
};

struct LiveFrame {
    std::string camera_id;
    int frame_id;
    double timestamp;
    cv::Mat frame;
};

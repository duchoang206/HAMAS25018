#pragma once

#include "types.hpp"
#include "thread_safe_queue.hpp"
#include <thread>
#include <atomic>
#include <string>

class CameraReader {
public:
    CameraReader(const std::string& camera_id, const std::string& source, ThreadSafeQueue<LiveFrame>& output_queue, const IngestConfig& config = IngestConfig());
    ~CameraReader();

    void start();
    void stop();
    std::string get_health() const;

private:
    void run();
    cv::VideoCapture open_capture();
    void apply_capture_settings(cv::VideoCapture& cap);
    std::string apply_stream_profile(const std::string& source, const std::string& profile);

    std::string m_camera_id;
    std::string m_source;
    IngestConfig m_config;
    ThreadSafeQueue<LiveFrame>& m_output_queue;

    std::thread m_thread;
    std::atomic<bool> m_running;
    std::atomic<int> m_frame_id;
    std::string m_health;
    
    double m_reconnect_delay_sec;
    double m_max_reconnect_delay_sec;
};

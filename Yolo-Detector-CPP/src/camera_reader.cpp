#include "camera_reader.hpp"
#include <chrono>
#include <iostream>
#include <regex>

using namespace std::chrono;

CameraReader::CameraReader(const std::string& camera_id, const std::string& source, ThreadSafeQueue<LiveFrame>& output_queue, const IngestConfig& config)
    : m_camera_id(camera_id), m_config(config), m_output_queue(output_queue), m_running(false), m_frame_id(0), m_health("offline") {
    m_source = apply_stream_profile(source, m_config.stream_profile);
    m_reconnect_delay_sec = m_config.reconnect_delay_sec;
    m_max_reconnect_delay_sec = std::max(5.0, m_reconnect_delay_sec * 6.0);
}

CameraReader::~CameraReader() {
    stop();
}

void CameraReader::start() {
    if (m_running) return;
    m_running = true;
    m_thread = std::thread(&CameraReader::run, this);
}

void CameraReader::stop() {
    m_running = false;
    if (m_thread.joinable()) {
        m_thread.join();
    }
}

std::string CameraReader::get_health() const {
    return m_health;
}

std::string CameraReader::apply_stream_profile(const std::string& source, const std::string& profile) {
    std::string lower_source = source;
    std::transform(lower_source.begin(), lower_source.end(), lower_source.begin(), ::tolower);
    if (lower_source.find("rtsp") != 0) {
        return source;
    }
    
    std::string profile_digit = "1";
    if (profile == "sub") profile_digit = "2";
    else if (profile == "third") profile_digit = "3";
    
    std::regex e("(/Streaming/Channels/\\d+)\\d\\b");
    return std::regex_replace(source, e, "$1" + profile_digit);
}

void CameraReader::apply_capture_settings(cv::VideoCapture& cap) {
    cap.set(cv::CAP_PROP_BUFFERSIZE, m_config.buffer_size);
}

cv::VideoCapture CameraReader::open_capture() {
    // Attempt FFMPEG first for RTSP
    std::string lower_source = m_source;
    std::transform(lower_source.begin(), lower_source.end(), lower_source.begin(), ::tolower);
    
    if (lower_source.find("rtsp") == 0) {
        std::string env_opts = "rtsp_transport;" + m_config.rtsp_transport + "|fflags;nobuffer|flags;low_delay|max_delay;0|reorder_queue_size;0";
#ifdef _WIN32
        _putenv_s("OPENCV_FFMPEG_CAPTURE_OPTIONS", env_opts.c_str());
#else
        setenv("OPENCV_FFMPEG_CAPTURE_OPTIONS", env_opts.c_str(), 1);
#endif
        cv::VideoCapture cap(m_source, cv::CAP_FFMPEG);
        if (cap.isOpened()) {
            apply_capture_settings(cap);
            return cap;
        }
    }
    
    cv::VideoCapture cap(m_source);
    if (cap.isOpened()) {
        apply_capture_settings(cap);
    }
    return cap;
}

void CameraReader::run() {
    while (m_running) {
        cv::VideoCapture cap = open_capture();
        
        if (!cap.isOpened()) {
            m_health = "offline";
            std::cerr << "[" << m_camera_id << "] Cannot open source: " << m_source << ". Retry after " << m_reconnect_delay_sec << "s\n";
            std::this_thread::sleep_for(duration<double>(m_reconnect_delay_sec));
            m_reconnect_delay_sec = std::min(m_reconnect_delay_sec * 2.0, m_max_reconnect_delay_sec);
            continue;
        }
        
        std::cout << "[" << m_camera_id << "] Connected to source.\n";
        m_health = "online";
        m_reconnect_delay_sec = m_config.reconnect_delay_sec;
        
        double publish_interval_sec = 1.0 / std::max(1.0, m_config.reader_output_fps);
        auto last_publish_ts = steady_clock::now();
        bool first_frame = true;

        while (m_running) {
            bool ret = false;
            cv::Mat frame;
            
            if (m_config.latest_frame_only) {
                ret = cap.grab();
                if (!ret) break;
                
                auto now = steady_clock::now();
                duration<double> diff = now - last_publish_ts;
                if (!first_frame && diff.count() < publish_interval_sec) {
                    if (m_config.skip_sleep_ms > 0) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(m_config.skip_sleep_ms));
                    }
                    continue;
                }
                
                ret = cap.retrieve(frame);
                last_publish_ts = now;
                first_frame = false;
            } else {
                ret = cap.read(frame);
            }
            
            if (!ret || frame.empty()) {
                break;
            }
            
            m_frame_id++;
            double timestamp = duration_cast<duration<double>>(system_clock::now().time_since_epoch()).count();
            
            // Push to queue, dropping old frames if queue is getting large
            // For simplicity in this reader, we just push. The consumer might drop.
            if (m_output_queue.size() > 10) {
                // Drop if too far behind, keeping only latest.
                LiveFrame dropped;
                m_output_queue.try_pop(dropped);
            }
            
            m_output_queue.push(LiveFrame{m_camera_id, m_frame_id, timestamp, frame});
        }
        
        cap.release();
        m_health = "offline";
        std::cerr << "[" << m_camera_id << "] Disconnected. Reconnecting...\n";
    }
}

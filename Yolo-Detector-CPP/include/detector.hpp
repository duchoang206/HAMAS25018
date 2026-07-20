#pragma once

#include "types.hpp"
#include <opencv2/opencv.hpp>
#include <onnxruntime_cxx_api.h>
#include <vector>
#include <string>

class YoloDetector {
public:
    YoloDetector(const std::string& model_path, float conf_threshold, int img_size = 416, int intra_op_threads = 4);

    std::vector<DetectionResult> infer_batch(const std::vector<LiveFrame>& frames);

private:
    void preprocess(const std::vector<cv::Mat>& imgs, std::vector<float>& blob, std::vector<float>& ratios, std::vector<cv::Point>& pads);
    void postprocess(const float* out_ptr, const std::vector<LiveFrame>& frames, const std::vector<float>& ratios, const std::vector<cv::Point>& pads, std::vector<DetectionResult>& results, size_t batch_size);

    Ort::Env m_env{ORT_LOGGING_LEVEL_WARNING, "YoloDetector"};
    Ort::SessionOptions m_session_options;
    std::unique_ptr<Ort::Session> m_session;
    Ort::MemoryInfo m_memory_info{Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)};

    std::vector<const char*> m_input_names;
    std::vector<const char*> m_output_names;

    float m_conf_threshold;
    int m_img_size;
    int m_num_classes = 5; // Default for output (9 - 4)
    int m_num_anchors = 3549; // Default for 416x416

    // Pre-allocated buffers to reuse memory
    std::vector<float> m_input_tensor_values;
};

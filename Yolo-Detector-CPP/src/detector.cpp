#include "detector.hpp"
#include <iostream>

YoloDetector::YoloDetector(const std::string& model_path, float conf_threshold, int img_size, int intra_op_threads)
    : m_conf_threshold(conf_threshold), m_img_size(img_size) {
    
    m_session_options.SetIntraOpNumThreads(intra_op_threads);
    m_session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

    try {
        m_session = std::make_unique<Ort::Session>(m_env, model_path.c_str(), m_session_options);
    } catch (const Ort::Exception& e) {
        std::cerr << "Failed to load ONNX model: " << e.what() << "\n";
        throw;
    }

    Ort::AllocatorWithDefaultOptions allocator;
    
    // Get input info
    size_t num_input_nodes = m_session->GetInputCount();
    for (size_t i = 0; i < num_input_nodes; i++) {
        char* name = m_session->GetInputNameAllocated(i, allocator).release();
        m_input_names.push_back(name); // Leak intentionally for lifespan of detector or store in smart ptr. Let's just keep it simple.
    }

    // Get output info
    size_t num_output_nodes = m_session->GetOutputCount();
    for (size_t i = 0; i < num_output_nodes; i++) {
        char* name = m_session->GetOutputNameAllocated(i, allocator).release();
        m_output_names.push_back(name);
        
        Ort::TypeInfo type_info = m_session->GetOutputTypeInfo(i);
        auto tensor_info = type_info.GetTensorTypeAndShapeInfo();
        std::vector<int64_t> output_node_dims = tensor_info.GetShape();
        if (output_node_dims.size() == 3) {
            m_num_classes = output_node_dims[1] - 4;
            m_num_anchors = output_node_dims[2];
        }
    }
}

void YoloDetector::preprocess(const std::vector<cv::Mat>& imgs, std::vector<float>& blob, std::vector<float>& ratios, std::vector<cv::Point>& pads) {
    size_t batch_size = imgs.size();
    blob.resize(batch_size * 3 * m_img_size * m_img_size);
    ratios.resize(batch_size);
    pads.resize(batch_size);

    for (size_t b = 0; b < batch_size; ++b) {
        cv::Mat img = imgs[b];
        int w = img.cols;
        int h = img.rows;

        float ratio = std::min(static_cast<float>(m_img_size) / w, static_cast<float>(m_img_size) / h);
        int new_unpad_w = std::round(w * ratio);
        int new_unpad_h = std::round(h * ratio);

        int dw = m_img_size - new_unpad_w;
        int dh = m_img_size - new_unpad_h;

        dw /= 2;
        dh /= 2;

        ratios[b] = ratio;
        pads[b] = cv::Point(dw, dh);

        cv::Mat resized;
        cv::resize(img, resized, cv::Size(new_unpad_w, new_unpad_h), 0, 0, cv::INTER_LINEAR);

        cv::Mat padded;
        cv::copyMakeBorder(resized, padded, dh, m_img_size - new_unpad_h - dh, dw, m_img_size - new_unpad_w - dw, cv::BORDER_CONSTANT, cv::Scalar(114, 114, 114));

        cv::Mat float_img;
        padded.convertTo(float_img, CV_32FC3, 1.0f / 255.0f);

        // HWC to CHW
        std::vector<cv::Mat> channels(3);
        cv::split(float_img, channels);
        
        size_t channel_size = m_img_size * m_img_size;
        float* batch_ptr = blob.data() + b * 3 * channel_size;
        for (int c = 0; c < 3; ++c) {
            std::memcpy(batch_ptr + c * channel_size, channels[c].data, channel_size * sizeof(float));
        }
    }
}

void YoloDetector::postprocess(const float* out_ptr, const std::vector<LiveFrame>& frames, const std::vector<float>& ratios, const std::vector<cv::Point>& pads, std::vector<DetectionResult>& results, size_t batch_size) {
    // out_ptr shape is [batch_size, 4 + num_classes, num_anchors]
    size_t batch_stride = (4 + m_num_classes) * m_num_anchors;
    
    // In this basic version we mock class names, usually read from model metadata
    std::vector<std::string> class_names = {"person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat"};

    for (size_t b = 0; b < batch_size; ++b) {
        const float* batch_out = out_ptr + b * batch_stride;
        
        std::vector<cv::Rect> boxes;
        std::vector<float> scores;
        std::vector<int> class_ids;

        for (int i = 0; i < m_num_anchors; ++i) {
            float max_score = 0.0f;
            int max_class_id = -1;

            for (int c = 0; c < m_num_classes; ++c) {
                float score = batch_out[(4 + c) * m_num_anchors + i];
                if (score > max_score) {
                    max_score = score;
                    max_class_id = c;
                }
            }

            if (max_score >= m_conf_threshold) {
                float xc = batch_out[0 * m_num_anchors + i];
                float yc = batch_out[1 * m_num_anchors + i];
                float w = batch_out[2 * m_num_anchors + i];
                float h = batch_out[3 * m_num_anchors + i];

                float x1 = xc - w / 2.0f;
                float y1 = yc - h / 2.0f;

                boxes.emplace_back(cv::Rect(static_cast<int>(x1), static_cast<int>(y1), static_cast<int>(w), static_cast<int>(h)));
                scores.push_back(max_score);
                class_ids.push_back(max_class_id);
            }
        }

        std::vector<int> indices;
        cv::dnn::NMSBoxes(boxes, scores, m_conf_threshold, 0.45f, indices);

        DetectionResult dr;
        dr.camera_id = frames[b].camera_id;
        dr.frame_id = frames[b].frame_id;
        dr.timestamp = frames[b].timestamp;

        float ratio = ratios[b];
        cv::Point pad = pads[b];

        for (int idx : indices) {
            cv::Rect box = boxes[idx];
            float score = scores[idx];
            int class_id = class_ids[idx];

            int real_x1 = std::round((box.x - pad.x) / ratio);
            int real_y1 = std::round((box.y - pad.y) / ratio);
            int real_x2 = std::round((box.x + box.width - pad.x) / ratio);
            int real_y2 = std::round((box.y + box.height - pad.y) / ratio);
            
            // clamp
            int img_w = frames[b].frame.cols;
            int img_h = frames[b].frame.rows;
            real_x1 = std::max(0, std::min(img_w - 1, real_x1));
            real_y1 = std::max(0, std::min(img_h - 1, real_y1));
            real_x2 = std::max(0, std::min(img_w - 1, real_x2));
            real_y2 = std::max(0, std::min(img_h - 1, real_y2));

            std::string cls_name = (class_id < class_names.size()) ? class_names[class_id] : "object";
            dr.detections.push_back({cls_name, score, {real_x1, real_y1, real_x2, real_y2}});
        }
        results.push_back(dr);
    }
}

std::vector<DetectionResult> YoloDetector::infer_batch(const std::vector<LiveFrame>& frames) {
    if (frames.empty()) return {};

    size_t batch_size = frames.size();
    std::vector<cv::Mat> imgs;
    for (const auto& f : frames) imgs.push_back(f.frame);

    std::vector<float> ratios;
    std::vector<cv::Point> pads;
    
    preprocess(imgs, m_input_tensor_values, ratios, pads);

    std::vector<int64_t> input_node_dims = {static_cast<int64_t>(batch_size), 3, m_img_size, m_img_size};
    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
        m_memory_info, 
        m_input_tensor_values.data(), 
        m_input_tensor_values.size(), 
        input_node_dims.data(), 
        input_node_dims.size()
    );

    auto output_tensors = m_session->Run(
        Ort::RunOptions{nullptr}, 
        m_input_names.data(), 
        &input_tensor, 
        1, 
        m_output_names.data(), 
        m_output_names.size()
    );

    const float* out_ptr = output_tensors[0].GetTensorMutableData<float>();
    
    std::vector<DetectionResult> results;
    postprocess(out_ptr, frames, ratios, pads, results, batch_size);
    return results;
}

#include "zone_reasoner.hpp"
#include <algorithm>
#include <cmath>

ZoneReasoner::ZoneReasoner(const std::vector<ZoneConfig>& zone_configs, const RuleConfig& rules)
    : m_zone_configs(zone_configs), m_rules(rules) {}

bool ZoneReasoner::matches_target_object(const std::vector<std::string>& targets, const std::string& class_name) const {
    if (targets.empty()) return false;
    
    std::string lower_class = class_name;
    std::transform(lower_class.begin(), lower_class.end(), lower_class.begin(), ::tolower);

    for (const auto& t : targets) {
        std::string lower_t = t;
        std::transform(lower_t.begin(), lower_t.end(), lower_t.begin(), ::tolower);
        if (lower_t == "*" || lower_t == "any" || lower_t == "any_object" || lower_t == "all" || lower_t == lower_class) {
            return true;
        }
    }
    return false;
}

static std::pair<float, float> normalize_point(float x, float y, int frame_width, int frame_height) {
    return {x / frame_width, y / frame_height};
}

static bool is_point_in_polygon(float x, float y, const std::vector<std::pair<float, float>>& polygon) {
    bool inside = false;
    size_t n = polygon.size();
    if (n < 3) return false;

    float x1 = polygon[0].first;
    float y1 = polygon[0].second;
    for (size_t i = 1; i <= n; i++) {
        float x2 = polygon[i % n].first;
        float y2 = polygon[i % n].second;
        if ((y1 > y) != (y2 > y)) {
            float x_intersect = (x2 - x1) * (y - y1) / ((y2 - y1) + 1e-12f) + x1;
            if (x < x_intersect) {
                inside = !inside;
            }
        }
        x1 = x2;
        y1 = y2;
    }
    return inside;
}

bool ZoneReasoner::match_detection_to_zone(const std::array<int, 4>& bbox, const std::vector<std::pair<float, float>>& polygon, int frame_width, int frame_height, const std::string& spatial_method) const {
    float x1 = bbox[0], y1 = bbox[1], x2 = bbox[2], y2 = bbox[3];
    
    if (spatial_method == "bbox_center") {
        float cx = (x1 + x2) / 2.0f;
        float cy = (y1 + y2) / 2.0f;
        auto norm = normalize_point(cx, cy, frame_width, frame_height);
        return is_point_in_polygon(norm.first, norm.second, polygon);
    } 
    
    if (spatial_method == "bbox_all_corners") {
        std::vector<std::pair<float, float>> corners = {{x1, y1}, {x2, y1}, {x1, y2}, {x2, y2}};
        for (const auto& corner : corners) {
            auto norm = normalize_point(corner.first, corner.second, frame_width, frame_height);
            if (!is_point_in_polygon(norm.first, norm.second, polygon)) {
                return false;
            }
        }
        return true;
    }
    
    if (spatial_method == "bbox_intersects") {
        // Simplified intersection check: check if any corner is in polygon, 
        // OR any polygon point is in bbox. Full edge intersection omitted for brevity but can be added.
        std::vector<std::pair<float, float>> corners = {{x1, y1}, {x2, y1}, {x1, y2}, {x2, y2}};
        for (const auto& corner : corners) {
            auto norm = normalize_point(corner.first, corner.second, frame_width, frame_height);
            if (is_point_in_polygon(norm.first, norm.second, polygon)) {
                return true;
            }
        }
        
        for (const auto& p : polygon) {
            float px = p.first * frame_width;
            float py = p.second * frame_height;
            if (px >= x1 && px <= x2 && py >= y1 && py <= y2) {
                return true;
            }
        }
        return false;
    }
    
    return false; // Default
}

std::vector<ZoneObservation> ZoneReasoner::observe(const DetectionResult& result, int frame_width, int frame_height) {
    std::vector<ZoneObservation> observations;

    for (const auto& zone : m_zone_configs) {
        if (!zone.enabled) continue;
        
        std::optional<float> matched_confidence = std::nullopt;

        for (const auto& det : result.detections) {
            std::vector<std::string> targets = zone.target_objects.value_or(std::vector<std::string>{zone.target_object});
            if (!matches_target_object(targets, det.class_name)) {
                continue;
            }

            std::string spatial_method = zone.spatial_method.value_or(m_rules.spatial_method);
            if (match_detection_to_zone(det.bbox_xyxy, zone.polygon, frame_width, frame_height, spatial_method)) {
                if (!matched_confidence.has_value() || det.confidence > matched_confidence.value()) {
                    matched_confidence = det.confidence;
                }
            }
        }

        observations.push_back({
            result.camera_id,
            zone.zone_id,
            result.frame_id,
            result.timestamp,
            matched_confidence.has_value(),
            matched_confidence
        });
    }

    return observations;
}

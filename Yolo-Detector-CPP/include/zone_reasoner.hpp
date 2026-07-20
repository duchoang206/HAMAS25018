#pragma once

#include "types.hpp"
#include <vector>
#include <string>

class ZoneReasoner {
public:
    ZoneReasoner(const std::vector<ZoneConfig>& zone_configs, const RuleConfig& rules);

    std::vector<ZoneObservation> observe(const DetectionResult& result, int frame_width, int frame_height);

private:
    bool matches_target_object(const std::vector<std::string>& targets, const std::string& class_name) const;
    bool match_detection_to_zone(const std::array<int, 4>& bbox, const std::vector<std::pair<float, float>>& polygon, int frame_width, int frame_height, const std::string& spatial_method) const;

    std::vector<ZoneConfig> m_zone_configs;
    RuleConfig m_rules;
};

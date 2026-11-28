#pragma once

#include <igbt/evidence/evidence_policy.hpp>

#include <string>

namespace igbt::evidence {

struct WatermarkMetadata {
    std::string timestamp_local_ms;
    std::string lan_ip;
    bool ip_drift{false};
    std::string line_name;
    std::string station_id;
    std::string operator_id;
    std::string cycle_id;
    std::string lot_id;
    std::string outcome;
    std::string reason;
};

std::string format_local_timestamp_ms();

void burn_traceability_watermark(
    cv::Mat& frame_bgr,
    const StationEvidencePolicy& policy,
    const WatermarkMetadata& meta
);

}  // namespace igbt::evidence

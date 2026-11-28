#pragma once

#include <igbt/common.hpp>

#include <cstdint>
#include <string>
#include <vector>

namespace igbt::evidence {

struct NetworkAdapterInfo {
    std::string name;
    std::string description;
    std::string mac;
    std::string ipv4;
    bool has_gateway{false};
    bool is_private_lan{false};
    bool is_virtual{false};

    json to_json() const;
};

struct NetworkIdentitySnapshot {
    std::vector<NetworkAdapterInfo> adapters;
    std::string resolved_ip{"127.0.0.1"};
    std::string resolved_mac;
    std::string resolved_adapter_name;
    bool ip_drift_detected{false};
    std::string expected_fixed_ip;
    bool enforce_fixed_ip{false};

    json to_json() const;
};

struct StationEvidencePolicy {
    // 产线与工位身份配置
    std::string line_name{"一线"};
    std::string station_id{"ST-01"};
    std::string operator_id{"OP_STATION_01"};
    std::string bound_adapter_mac;
    bool enforce_fixed_ip{false};
    std::string expected_fixed_ip;

    // 图像与视频水印配置
    bool watermark_enabled{true};
    bool wm_show_timestamp{true};
    bool wm_show_lan_ip{true};
    bool wm_show_line_station{true};
    bool wm_show_operator_id{true};
    bool wm_show_cycle_lot{true};
    bool wm_show_reason{true};
    bool retain_raw_frames{true};

    // FFmpeg 纯无声视频归档配置
    bool video_enabled{true};
    std::string video_container{"fmp4"};
    std::string video_codec{"auto_h264"};
    int video_fps{5};
    std::string rate_control_mode{"crf"};
    int crf{23};
    int target_bitrate_kbps{600};
    int max_bitrate_kbps{1200};
    bool disable_audio{true};
};

struct RingBufferFpsConfig {
    int stride{5};
    std::size_t pre_capacity{25};
    int post_frames{10};
    int effective_input_fps{5};
};

std::vector<NetworkAdapterInfo> detect_lan_adapters();
NetworkIdentitySnapshot resolve_network_identity(const StationEvidencePolicy& policy);

json evidence_policy_to_json(const StationEvidencePolicy& policy);
StationEvidencePolicy evidence_policy_from_json(
    const json& j,
    const StationEvidencePolicy& base = StationEvidencePolicy{}
);
StationEvidencePolicy validate_evidence_policy_patch(
    const json& payload,
    const StationEvidencePolicy& current
);

RingBufferFpsConfig ring_buffer_params_for_fps(int video_fps);

}  // namespace igbt::evidence

#pragma once

#include <igbt/evidence/evidence_policy.hpp>

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace igbt::evidence {

struct FfmpegCapabilities {
    bool available{false};
    std::string executable_path;
    std::string version_line;
    std::vector<std::string> encoders;

    bool has_encoder(const std::string& name) const;
    json to_json() const;
};

struct VideoEncodeResult {
    bool ok{false};
    std::filesystem::path file_path;
    std::string mime_type{"video/mp4"};
    std::string encoder_used;
    std::string sha256;
    uint64_t size_bytes{0};
    int encoded_frames{0};
    int output_fps{5};
    double elapsed_ms{0.0};
    std::string error;
};

std::filesystem::path find_ffmpeg_executable();
FfmpegCapabilities probe_ffmpeg_capabilities(bool force_refresh = false);

std::vector<std::string> select_encoder_chain(
    const StationEvidencePolicy& policy,
    const FfmpegCapabilities& caps
);

VideoEncodeResult encode_frames_to_video(
    const std::vector<cv::Mat>& frames_bgr,
    int input_fps,
    const StationEvidencePolicy& policy,
    const std::filesystem::path& output_path_no_ext
);

}  // namespace igbt::evidence

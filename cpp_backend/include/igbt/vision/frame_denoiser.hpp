#pragma once

#include <opencv2/core.hpp>

#include <array>
#include <cstdint>
#include <string>

namespace igbt::vision {

enum class DenoiseMode {
    OFF = 0,
    BALANCED = 1,
    LOW_LIGHT = 2
};

DenoiseMode parse_denoise_mode(const std::string& raw);
std::string denoise_mode_to_string(DenoiseMode mode);

/// Real-time (< 2 ms @ 720p) full-range bit-exact camera denoiser:
/// Applies a 256-entry integer LUT motion-adaptive temporal EMA directly in BGR space
/// without studio-range YUV clamping or spatial chroma blur, averaging out static
/// luma + chroma grain while keeping moving tubes, gloves, and thin label strokes razor-sharp.
class FrameDenoiser {
public:
    FrameDenoiser() { rebuild_lut(DenoiseMode::BALANCED); }

    /// Process frame in-place. Returns elapsed processing time in milliseconds.
    double process_in_place(cv::Mat& bgr_frame, DenoiseMode mode);

    void reset();
    double last_elapsed_ms() const { return last_elapsed_ms_; }

private:
    void rebuild_lut(DenoiseMode mode);

    DenoiseMode active_lut_mode_{DenoiseMode::BALANCED};
    std::array<uint16_t, 256> diff_to_alpha_q8_{};

    cv::Mat prev_bgr_;
    int last_width_{0};
    int last_height_{0};
    double last_elapsed_ms_{0.0};
};

}  // namespace igbt::vision

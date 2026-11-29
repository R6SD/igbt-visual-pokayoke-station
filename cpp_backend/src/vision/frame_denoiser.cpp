#include <igbt/vision/frame_denoiser.hpp>

#include <opencv2/core.hpp>

#include <algorithm>
#include <chrono>
#include <cctype>

namespace igbt::vision {

namespace {

std::string to_lower_ascii(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return s;
}

}  // namespace

DenoiseMode parse_denoise_mode(const std::string& raw) {
    const std::string low = to_lower_ascii(raw);
    if (low == "off" || low == "none" || low == "disabled" || low == "0") {
        return DenoiseMode::OFF;
    }
    if (low == "low_light" || low == "lowlight" || low == "strong" || low == "high") {
        return DenoiseMode::LOW_LIGHT;
    }
    return DenoiseMode::BALANCED;
}

std::string denoise_mode_to_string(DenoiseMode mode) {
    switch (mode) {
        case DenoiseMode::OFF:
            return "off";
        case DenoiseMode::LOW_LIGHT:
            return "low_light";
        case DenoiseMode::BALANCED:
        default:
            return "balanced";
    }
}

void FrameDenoiser::reset() {
    prev_bgr_.release();
    last_width_ = 0;
    last_height_ = 0;
    last_elapsed_ms_ = 0.0;
}

void FrameDenoiser::rebuild_lut(DenoiseMode mode) {
    // q8 alpha in [0, 256]: 256 means 100% current pixel (bit-exact zero temporal ghosting on motion/edges),
    // smaller values blend static luma+chroma sensor grain with the previous frame.
    const int alpha_min_q8 = (mode == DenoiseMode::LOW_LIGHT) ? 40 : 64;
    const int diff_low = (mode == DenoiseMode::LOW_LIGHT) ? 8 : 6;
    const int diff_high = (mode == DenoiseMode::LOW_LIGHT) ? 28 : 20;
    const int span = std::max(1, diff_high - diff_low);

    for (size_t d = 0; d < diff_to_alpha_q8_.size(); ++d) {
        const int di = static_cast<int>(d);
        if (di <= diff_low) {
            diff_to_alpha_q8_[d] = static_cast<uint16_t>(alpha_min_q8);
        } else if (di >= diff_high) {
            diff_to_alpha_q8_[d] = 256;
        } else {
            const int num = (256 - alpha_min_q8) * (di - diff_low);
            diff_to_alpha_q8_[d] = static_cast<uint16_t>(alpha_min_q8 + (num / span));
        }
    }
    active_lut_mode_ = mode;
}

double FrameDenoiser::process_in_place(cv::Mat& bgr_frame, DenoiseMode mode) {
    if (mode == DenoiseMode::OFF || bgr_frame.empty() || bgr_frame.type() != CV_8UC3) {
        if (mode == DenoiseMode::OFF && !prev_bgr_.empty()) {
            reset();
        }
        last_elapsed_ms_ = 0.0;
        return 0.0;
    }

    const int w = bgr_frame.cols;
    const int h = bgr_frame.rows;
    if (w < 8 || h < 8) {
        last_elapsed_ms_ = 0.0;
        return 0.0;
    }

    const auto t0 = std::chrono::steady_clock::now();

    if (mode != active_lut_mode_) {
        rebuild_lut(mode);
    }

    if (prev_bgr_.empty() || last_width_ != w || last_height_ != h) {
        bgr_frame.copyTo(prev_bgr_);
        last_width_ = w;
        last_height_ = h;
    } else {
        const uint16_t* __restrict__ lut = diff_to_alpha_q8_.data();
        const int cols3 = w * 3;
        auto process_rows = [&](int y_begin, int y_end) {
            for (int y = y_begin; y < y_end; ++y) {
                uint8_t* __restrict__ cur_row = bgr_frame.ptr<uint8_t>(y);
                uint8_t* __restrict__ prev_row = prev_bgr_.ptr<uint8_t>(y);
                for (int x = 0; x < cols3; x += 3) {
                    const int cb = cur_row[x];
                    const int cg = cur_row[x + 1];
                    const int cr = cur_row[x + 2];
                    const int pb = prev_row[x];
                    const int pg = prev_row[x + 1];
                    const int pr = prev_row[x + 2];

                    const int sb = cb - pb;
                    const int sg = cg - pg;
                    const int sr = cr - pr;
                    const int db = sb < 0 ? -sb : sb;
                    const int dg = sg < 0 ? -sg : sg;
                    const int dr = sr < 0 ? -sr : sr;
                    const int avg_d = (db + (dg << 1) + dr + 2) >> 2;
                    const int max_half = std::max(db, std::max(dg, dr)) >> 1;
                    const int diff = std::max(avg_d, max_half);
                    const int alpha = static_cast<int>(lut[static_cast<size_t>(diff)]);

                    // (pb * (256 - alpha) + cb * alpha + 128) >> 8 == ((pb << 8) + alpha * (cb - pb) + 128) >> 8,
                    // always >= 128 for inputs in [0, 255] and alpha in [0, 256].
                    const uint8_t fb = static_cast<uint8_t>(((pb << 8) + alpha * sb + 128) >> 8);
                    const uint8_t fg = static_cast<uint8_t>(((pg << 8) + alpha * sg + 128) >> 8);
                    const uint8_t fr = static_cast<uint8_t>(((pr << 8) + alpha * sr + 128) >> 8);
                    cur_row[x] = fb;
                    cur_row[x + 1] = fg;
                    cur_row[x + 2] = fr;
                    prev_row[x] = fb;
                    prev_row[x + 1] = fg;
                    prev_row[x + 2] = fr;
                }
            }
        };

        if (w * h >= 32768) {
            cv::parallel_for_(
                cv::Range(0, h),
                [&](const cv::Range& range) { process_rows(range.start, range.end); },
                8.0);
        } else {
            process_rows(0, h);
        }
    }

    const auto t1 = std::chrono::steady_clock::now();
    last_elapsed_ms_ = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return last_elapsed_ms_;
}

}  // namespace igbt::vision

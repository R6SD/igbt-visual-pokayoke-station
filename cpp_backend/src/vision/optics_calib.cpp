#include <igbt/vision_engine.hpp>
#include "vision_internal.hpp"

#include <algorithm>
#include <array>
#include <cmath>

namespace igbt {

namespace {

json safe_prop_json(double v) {
    return std::isfinite(v) ? json(v) : json(nullptr);
}

}  // namespace

void LiveCameraEngine::measure_workzone_exposure(
    const cv::Mat& bgr,
    double& mean_lum,
    double& over_frac,
    double& p95_lum,
    const Box& workzone_roi
) {
    mean_lum = 0.0;
    over_frac = 0.0;
    p95_lum = 0.0;
    if (bgr.empty()) return;

    const Box wz = valid_box(workzone_roi) ? workzone_roi : Box{0.04, 0.04, 0.96, 0.96};
    const double wz_w = wz[2] - wz[0];
    const double wz_h = wz[3] - wz[1];
    const double cx1 = wz[0] + 0.15 * wz_w;
    const double cy1 = wz[1] + 0.15 * wz_h;
    const double cx2 = wz[2] - 0.15 * wz_w;
    const double cy2 = wz[3] - 0.15 * wz_h;

    auto eval_region = [&](double rx1, double ry1, double rx2, double ry2,
                           double& out_mean, double& out_over, double& out_p95) {
        const int x1 = std::clamp(static_cast<int>(bgr.cols * rx1), 0, std::max(0, bgr.cols - 4));
        const int y1 = std::clamp(static_cast<int>(bgr.rows * ry1), 0, std::max(0, bgr.rows - 4));
        const int x2 = std::clamp(static_cast<int>(bgr.cols * rx2), x1 + 4, bgr.cols);
        const int y2 = std::clamp(static_cast<int>(bgr.rows * ry2), y1 + 4, bgr.rows);
        cv::Mat roi = bgr(cv::Rect(x1, y1, x2 - x1, y2 - y1));
        cv::Mat small_bgr, gray;
        cv::resize(roi, small_bgr, cv::Size(320, 180), 0, 0, cv::INTER_AREA);
        cv::cvtColor(small_bgr, gray, cv::COLOR_BGR2GRAY);

        out_mean = cv::mean(gray)[0];
        cv::Mat over_mask;
        cv::compare(gray, 245, over_mask, cv::CMP_GE);
        const int total = gray.rows * gray.cols;
        out_over = (total > 0)
                       ? (static_cast<double>(cv::countNonZero(over_mask)) / static_cast<double>(total))
                       : 0.0;

        std::array<int, 256> hist{};
        for (int y = 0; y < gray.rows; ++y) {
            const uint8_t* gp = gray.ptr<uint8_t>(y);
            for (int x = 0; x < gray.cols; ++x) {
                ++hist[gp[x]];
            }
        }
        const int target = static_cast<int>(std::ceil(static_cast<double>(total) * 0.95));
        int acc = 0;
        out_p95 = 0.0;
        for (int b = 0; b < 256; ++b) {
            acc += hist[static_cast<std::size_t>(b)];
            if (acc >= target) {
                out_p95 = static_cast<double>(b);
                break;
            }
        }
    };

    double wz_mean = 0.0, wz_over = 0.0, wz_p95 = 0.0;
    double center_mean = 0.0, center_over = 0.0, center_p95 = 0.0;
    eval_region(wz[0], wz[1], wz[2], wz[3], wz_mean, wz_over, wz_p95);
    eval_region(cx1, cy1, cx2, cy2, center_mean, center_over, center_p95);
    (void)center_mean;
    mean_lum = wz_mean;
    over_frac = std::max(wz_over, center_over);
    p95_lum = std::max(wz_p95, center_p95);
}

namespace vision_internal {

void measure_workzone_exposure(
    const cv::Mat& bgr,
    double& mean_lum,
    double& over_frac,
    double& p95_lum
) {
    LiveCameraEngine::measure_workzone_exposure(
        bgr, mean_lum, over_frac, p95_lum, Box{0.04, 0.04, 0.96, 0.96}
    );
}

}  // namespace vision_internal

json camera_optics_to_json(const CameraOpticsConfig& cfg) {
    return json{
        {"lock_3a", cfg.lock_3a},
        {"exposure", std::clamp(cfg.exposure, -13.0, -1.0)},
        {"gain", std::clamp(cfg.gain, 0.0, 255.0)},
        {"focus", cfg.focus < 0 ? -1 : std::clamp(cfg.focus, 0, 255)},
        {"wb_temperature", cfg.wb_temperature < 0 ? -1 : std::clamp(cfg.wb_temperature, 2000, 10000)},
        {"backlight_comp", cfg.backlight_comp != 0 ? 1 : 0},
        {"sharpness_pct", cfg.sharpness_pct < 0 ? -1 : std::clamp(cfg.sharpness_pct, 0, 100)},
        {"powerline_hz", (cfg.powerline_hz == 0 || cfg.powerline_hz == 50 || cfg.powerline_hz == 60)
                             ? cfg.powerline_hz
                             : -1},
        {"denoise_mode", vision::denoise_mode_to_string(vision::parse_denoise_mode(cfg.denoise_mode))},
        {"calibrated", cfg.calibrated}
    };
}

CameraOpticsConfig camera_optics_from_json(const json& j, const CameraOpticsConfig& base) {
    CameraOpticsConfig out = base;
    if (!j.is_object()) {
        return out;
    }
    if (j.contains("lock_3a") && j["lock_3a"].is_boolean()) {
        out.lock_3a = j["lock_3a"].get<bool>();
    }
    if (j.contains("exposure") && j["exposure"].is_number() && !j["exposure"].is_boolean()) {
        const double v = j["exposure"].get<double>();
        if (std::isfinite(v)) out.exposure = std::clamp(v, -13.0, -1.0);
    }
    if (j.contains("gain") && j["gain"].is_number() && !j["gain"].is_boolean()) {
        const double v = j["gain"].get<double>();
        if (std::isfinite(v)) out.gain = std::clamp(v, 0.0, 255.0);
    }
    if (j.contains("focus") && j["focus"].is_number() && !j["focus"].is_boolean()) {
        const double v = j["focus"].get<double>();
        if (std::isfinite(v)) {
            const int iv = static_cast<int>(std::lround(v));
            out.focus = (iv < 0) ? -1 : std::clamp(iv, 0, 255);
        }
    }
    if (j.contains("wb_temperature") && j["wb_temperature"].is_number() && !j["wb_temperature"].is_boolean()) {
        const double v = j["wb_temperature"].get<double>();
        if (std::isfinite(v)) {
            const int iv = static_cast<int>(std::lround(v));
            out.wb_temperature = (iv < 0) ? -1 : std::clamp(iv, 2000, 10000);
        }
    }
    if (j.contains("backlight_comp") && j["backlight_comp"].is_number() && !j["backlight_comp"].is_boolean()) {
        const double v = j["backlight_comp"].get<double>();
        if (std::isfinite(v)) {
            out.backlight_comp = (std::lround(v) != 0) ? 1 : 0;
        }
    } else if (j.contains("backlight_comp") && j["backlight_comp"].is_boolean()) {
        out.backlight_comp = j["backlight_comp"].get<bool>() ? 1 : 0;
    }
    if (j.contains("sharpness_pct") && j["sharpness_pct"].is_number() && !j["sharpness_pct"].is_boolean()) {
        const double v = j["sharpness_pct"].get<double>();
        if (std::isfinite(v)) {
            const int iv = static_cast<int>(std::lround(v));
            out.sharpness_pct = (iv < 0) ? -1 : std::clamp(iv, 0, 100);
        }
    }
    if (j.contains("powerline_hz") && j["powerline_hz"].is_number() && !j["powerline_hz"].is_boolean()) {
        const double v = j["powerline_hz"].get<double>();
        if (std::isfinite(v)) {
            const int iv = static_cast<int>(std::lround(v));
            out.powerline_hz = (iv == 0 || iv == 50 || iv == 60) ? iv : -1;
        }
    }
    if (j.contains("denoise_mode") && j["denoise_mode"].is_string()) {
        out.denoise_mode = vision::denoise_mode_to_string(
            vision::parse_denoise_mode(j["denoise_mode"].get<std::string>()));
    }
    if (j.contains("calibrated") && j["calibrated"].is_boolean()) {
        out.calibrated = j["calibrated"].get<bool>();
    }
    return out;
}

LiveCameraEngine::AntiGlareStepResult LiveCameraEngine::next_anti_glare_step(
    double cur_exposure,
    double cur_gain,
    double mean_lum,
    double over_frac,
    double p95_lum
) {
    AntiGlareStepResult res{};
    res.next_exposure = std::clamp(cur_exposure, -13.0, -1.0);
    res.next_gain = std::clamp(cur_gain, 0.0, 255.0);
    res.penalty = over_frac * 1200.0 +
                  std::max(0.0, p95_lum - 210.0) * 3.0 +
                  std::max(0.0, 130.0 - p95_lum) * 0.8 +
                  std::abs(mean_lum - 105.0) * 0.25;

    if (over_frac > 0.015 || p95_lum > 218.0 || mean_lum > 155.0) {
        if (res.next_gain > 0.0) {
            res.next_gain = std::max(0.0, res.next_gain - 32.0);
        } else if (res.next_exposure > -11.0) {
            res.next_exposure = std::max(-11.0, res.next_exposure - 1.0);
        } else {
            res.converged = true;
        }
    } else if (mean_lum < 55.0 && p95_lum < 170.0 && over_frac < 0.002) {
        if (res.next_exposure < -5.0) {
            res.next_exposure = std::min(-5.0, res.next_exposure + 1.0);
        } else if (res.next_gain < 48.0) {
            res.next_gain = std::min(48.0, res.next_gain + 16.0);
        } else {
            res.converged = true;
        }
    } else {
        res.converged = true;
    }
    return res;
}

void LiveCameraEngine::set_optics_persist_callback(OpticsPersistCallback cb) {
    std::lock_guard<std::mutex> lk(mutex_);
    optics_persist_callback_ = std::move(cb);
}

json LiveCameraEngine::set_camera_optics(const CameraOpticsConfig& cfg, bool mark_calibrated) {
    CameraOpticsConfig sanitized = cfg;
    sanitized.exposure = std::isfinite(cfg.exposure) ? std::clamp(cfg.exposure, -13.0, -1.0) : -7.0;
    sanitized.gain = std::isfinite(cfg.gain) ? std::clamp(cfg.gain, 0.0, 255.0) : 0.0;
    sanitized.focus = (cfg.focus < 0) ? -1 : std::clamp(cfg.focus, 0, 255);
    sanitized.wb_temperature = (cfg.wb_temperature < 0) ? -1 : std::clamp(cfg.wb_temperature, 2000, 10000);
    sanitized.backlight_comp = (cfg.backlight_comp != 0) ? 1 : 0;
    sanitized.sharpness_pct = (cfg.sharpness_pct < 0) ? -1 : std::clamp(cfg.sharpness_pct, 0, 100);
    sanitized.powerline_hz = (cfg.powerline_hz == 0 || cfg.powerline_hz == 50 || cfg.powerline_hz == 60)
                                 ? cfg.powerline_hz
                                 : -1;
    sanitized.denoise_mode = vision::denoise_mode_to_string(vision::parse_denoise_mode(cfg.denoise_mode));
    sanitized.calibrated = mark_calibrated || cfg.calibrated;

    std::lock_guard<std::mutex> lk(mutex_);
    optics_config_ = sanitized;
    auto_calibrating_ = false;
    calibration_status_ = sanitized.lock_3a ? "manual_locked" : "auto_3a";
    ++optics_generation_;
    json out = camera_optics_to_json(optics_config_);
    out["auto_calibrating"] = auto_calibrating_;
    out["calibration_status"] = calibration_status_;
    state_["camera_optics"] = out;
    out["hardware_3a"] = hardware_3a_status_;
    return out;
}

json LiveCameraEngine::get_camera_optics_json() const {
    std::lock_guard<std::mutex> lk(mutex_);
    json out = camera_optics_to_json(optics_config_);
    out["auto_calibrating"] = auto_calibrating_;
    out["calibration_status"] = calibration_status_;
    out["hardware_3a"] = hardware_3a_status_;
    return out;
}

json LiveCameraEngine::trigger_anti_glare_calibration() {
    std::lock_guard<std::mutex> lk(mutex_);
    ++anti_glare_calibrate_generation_;
    auto_calibrating_ = true;
    calibration_status_ = "calibrating";
    json out = camera_optics_to_json(optics_config_);
    out["auto_calibrating"] = true;
    out["calibration_status"] = calibration_status_;
    state_["camera_optics"] = out;
    out["hardware_3a"] = hardware_3a_status_;
    return out;
}

json LiveCameraEngine::read_camera_optics_hardware(
    cv::VideoCapture& cap,
    const CameraOpticsConfig& optics,
    bool auto_calibrating,
    const std::string& status_label
) {
    const double af_val = cap.get(cv::CAP_PROP_AUTOFOCUS);
    const double ae_val = cap.get(cv::CAP_PROP_AUTO_EXPOSURE);
    const double awb_val = cap.get(cv::CAP_PROP_AUTO_WB);
    const double exp_val = cap.get(cv::CAP_PROP_EXPOSURE);
    const double gain_val = cap.get(cv::CAP_PROP_GAIN);
    const double focus_val = cap.get(cv::CAP_PROP_FOCUS);
    const double wb_val = cap.get(cv::CAP_PROP_WB_TEMPERATURE);
    const double bl_val = cap.get(cv::CAP_PROP_BACKLIGHT);
    return json{
        {"locked", optics.lock_3a && !auto_calibrating},
        {"auto_calibrating", auto_calibrating},
        {"calibration_status", status_label},
        {"autofocus", {{"set_ok", true}, {"value", safe_prop_json(af_val)}}},
        {"auto_exposure", {{"set_ok", true}, {"value", safe_prop_json(ae_val)}}},
        {"auto_wb", {{"set_ok", true}, {"value", safe_prop_json(awb_val)}}},
        {"exposure", {{"set_ok", true}, {"value", safe_prop_json(exp_val)}}},
        {"gain", {{"set_ok", true}, {"value", safe_prop_json(gain_val)}}},
        {"focus", {{"set_ok", true}, {"value", safe_prop_json(focus_val)}}},
        {"wb_temperature", {{"set_ok", true}, {"value", safe_prop_json(wb_val)}}},
        {"backlight", {{"set_ok", true}, {"value", safe_prop_json(bl_val)}}}
    };
}

json LiveCameraEngine::apply_camera_optics(
    cv::VideoCapture& cap,
    CameraOpticsConfig& optics,
    bool allow_converge_readback,
    const std::string& status_label
) {
    optics.exposure = std::isfinite(optics.exposure) ? std::clamp(optics.exposure, -13.0, -1.0) : -7.0;
    optics.gain = std::isfinite(optics.gain) ? std::clamp(optics.gain, 0.0, 255.0) : 0.0;
    optics.focus = (optics.focus < 0) ? -1 : std::clamp(optics.focus, 0, 255);
    optics.wb_temperature = (optics.wb_temperature < 0) ? -1 : std::clamp(optics.wb_temperature, 2000, 10000);
    optics.backlight_comp = (optics.backlight_comp != 0) ? 1 : 0;

    const bool bl_ok = cap.set(cv::CAP_PROP_BACKLIGHT, static_cast<double>(optics.backlight_comp));
    bool ae_ok = false;
    bool exp_ok = true;
    bool gain_ok = true;
    bool af_ok = false;
    bool focus_ok = true;
    bool awb_ok = false;
    bool wb_ok = true;

    if (optics.lock_3a) {
        // DirectShow UVC requires explicit CAP_PROP_EXPOSURE & CAP_PROP_GAIN right after manual AE (0.25),
        // otherwise Logitech C920 slams exposure to max (whiteout) and resets focus to 0 (infinity blur).
        ae_ok = cap.set(cv::CAP_PROP_AUTO_EXPOSURE, 0.25);
        exp_ok = cap.set(cv::CAP_PROP_EXPOSURE, optics.exposure);
        gain_ok = cap.set(cv::CAP_PROP_GAIN, optics.gain);

        if (optics.focus < 0 && allow_converge_readback) {
            const double cf = cap.get(cv::CAP_PROP_FOCUS);
            optics.focus = (std::isfinite(cf) && cf > 0.0 && cf <= 255.0)
                               ? static_cast<int>(std::lround(cf))
                               : 35;
        }
        if (optics.focus >= 0) {
            af_ok = cap.set(cv::CAP_PROP_AUTOFOCUS, 0.0);
            focus_ok = cap.set(cv::CAP_PROP_FOCUS, static_cast<double>(optics.focus));
        } else {
            af_ok = cap.set(cv::CAP_PROP_AUTOFOCUS, 1.0);
        }

        if (optics.wb_temperature < 0 && allow_converge_readback) {
            const double cwb = cap.get(cv::CAP_PROP_WB_TEMPERATURE);
            optics.wb_temperature = (std::isfinite(cwb) && cwb >= 2000.0 && cwb <= 10000.0)
                                        ? static_cast<int>(std::lround(cwb))
                                        : 4500;
        }
        if (optics.wb_temperature >= 2000) {
            awb_ok = cap.set(cv::CAP_PROP_AUTO_WB, 0.0);
            wb_ok = cap.set(cv::CAP_PROP_WB_TEMPERATURE, static_cast<double>(optics.wb_temperature));
        } else {
            awb_ok = cap.set(cv::CAP_PROP_AUTO_WB, 1.0);
        }
    } else {
        ae_ok = cap.set(cv::CAP_PROP_AUTO_EXPOSURE, 0.75);
        af_ok = cap.set(cv::CAP_PROP_AUTOFOCUS, 1.0);
        awb_ok = cap.set(cv::CAP_PROP_AUTO_WB, 1.0);
    }

    const bool auto_cal = (status_label == "calibrating");
    json hw = read_camera_optics_hardware(cap, optics, auto_cal, status_label);
    hw["locked"] = optics.lock_3a && !auto_cal && ae_ok && exp_ok;
    hw["autofocus"]["set_ok"] = af_ok;
    hw["auto_exposure"]["set_ok"] = ae_ok;
    hw["auto_wb"]["set_ok"] = awb_ok;
    hw["exposure"]["set_ok"] = exp_ok;
    hw["gain"]["set_ok"] = gain_ok;
    hw["focus"]["set_ok"] = focus_ok;
    hw["wb_temperature"]["set_ok"] = wb_ok;
    hw["backlight"]["set_ok"] = bl_ok;
    return hw;
}

json LiveCameraEngine::apply_hw_optics_with_universal(
    cv::VideoCapture& cap,
    const std::string& resolved_device_path,
    CameraOpticsConfig& optics,
    bool allow_converge_readback,
    const std::string& status_label
) {
    json hw = apply_camera_optics(cap, optics, allow_converge_readback, status_label);
    const vision::UniversalOpticsCaps univ = vision::apply_dshow_proc_amp_universal(
        resolved_device_path, optics.sharpness_pct, optics.powerline_hz, optics.backlight_comp
    );
    hw["universal_caps"] = univ.to_json();
    return hw;
}

}  // namespace igbt

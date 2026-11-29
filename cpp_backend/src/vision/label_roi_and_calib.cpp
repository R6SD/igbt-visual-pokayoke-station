#include <igbt/vision_engine.hpp>
#include "vision_internal.hpp"

#include <algorithm>
#include <cmath>

namespace igbt {

namespace {

using vision_internal::round_to;

std::optional<Box> json_to_box(const json& val) {
    if (!val.is_array() || val.size() != 4) return std::nullopt;
    Box out{};
    for (std::size_t i = 0; i < 4; ++i) {
        if (!val[i].is_number()) return std::nullopt;
        out[i] = val[i].get<double>();
        if (!std::isfinite(out[i])) return std::nullopt;
    }
    if (!valid_box(out)) return std::nullopt;
    return out;
}

}  // namespace

bool LiveCameraEngine::process_injected_frame(
    const cv::Mat& raw_bgr,
    std::optional<double> capture_ts
) {
    if (raw_bgr.empty()) return false;
    cv::Mat frame = raw_bgr;
    if (frame.cols != kDefaultCameraWidth || frame.rows != kDefaultCameraHeight) {
        cv::resize(
            raw_bgr,
            frame,
            cv::Size(kDefaultCameraWidth, kDefaultCameraHeight),
            0,
            0,
            cv::INTER_AREA
        );
    }
    const double ts = capture_ts.has_value() ? *capture_ts : monotonic_seconds();
    return process_frame_internal(frame, ts);
}

std::tuple<ROISet, json, std::string, json> LiveCameraEngine::active_rois_and_thresholds() const {
    ConfigLoader loader;
    json fallback_cfg;
    {
        std::lock_guard<std::mutex> lk(mutex_);
        loader = config_loader_;
        fallback_cfg = cached_config_;
    }

    json cfg = fallback_cfg;
    if (loader) {
        try {
            json loaded = loader();
            if (loaded.is_object() && !loaded.empty()) {
                cfg = std::move(loaded);
            }
        } catch (...) {
            cfg = fallback_cfg;
        }
    }

    ROISet rois{};
    if (cfg.is_object() && cfg.contains("rois") && cfg["rois"].is_object()) {
        const json& r = cfg["rois"];
        const auto t_box = r.contains("tube_roi") ? json_to_box(r["tube_roi"]) : std::nullopt;
        const auto l_box = r.contains("label_roi") ? json_to_box(r["label_roi"]) : std::nullopt;
        const auto c_box = r.contains("label_contact_roi") ? json_to_box(r["label_contact_roi"]) : std::nullopt;
        if (t_box.has_value() && l_box.has_value() && c_box.has_value()) {
            rois.tube_roi = *t_box;
            rois.label_roi = *l_box;
            rois.label_contact_roi = *c_box;
            if (r.contains("left_grip_zone")) {
                if (const auto lg = json_to_box(r["left_grip_zone"]); lg.has_value()) {
                    rois.left_grip_zone = *lg;
                }
            }
            if (r.contains("right_grip_zone")) {
                if (const auto rg = json_to_box(r["right_grip_zone"]); rg.has_value()) {
                    rois.right_grip_zone = *rg;
                }
            }
        }
    }

    json thresholds = (cfg.is_object() && cfg.contains("thresholds") && cfg["thresholds"].is_object())
                          ? cfg["thresholds"]
                          : json::object();
    std::string version = "ROI_UNCALIBRATED";
    if (cfg.is_object() && cfg.contains("roi_config_version") && cfg["roi_config_version"].is_string()) {
        const std::string v = cfg["roi_config_version"].get<std::string>();
        if (!v.empty()) version = v;
    }
    return {rois, thresholds, version, cfg};
}

std::tuple<bool, bool, std::vector<std::string>> LiveCameraEngine::evaluate_live_calibration(
    const json& cfg,
    int frame_w,
    int frame_h,
    const std::string& work_mode
) const {
    if (work_mode != "strict") {
        return {true, true, {}};
    }

    const bool roi_lock_enabled = cfg.is_object() && cfg.value("roi_lock_enabled", false);
    std::vector<std::string> reasons;
    bool roi_calibrated = true;
    bool dims_match = true;

    if (roi_lock_enabled) {
        const std::string roi_ver = cfg.is_object() ? cfg.value("roi_config_version", std::string("")) : "";
        const json raw_rois = (cfg.is_object() && cfg.contains("rois") && cfg["rois"].is_object())
                                  ? cfg["rois"]
                                  : json::object();
        const bool both_ends = cfg.is_object() ? cfg.value("camera_covers_both_ends", true) : true;

        bool has_valid_rois =
            raw_rois.contains("tube_roi") && json_to_box(raw_rois["tube_roi"]).has_value() &&
            raw_rois.contains("label_roi") && json_to_box(raw_rois["label_roi"]).has_value() &&
            raw_rois.contains("label_contact_roi") && json_to_box(raw_rois["label_contact_roi"]).has_value();
        if (both_ends && has_valid_rois) {
            has_valid_rois =
                raw_rois.contains("left_grip_zone") && json_to_box(raw_rois["left_grip_zone"]).has_value() &&
                raw_rois.contains("right_grip_zone") && json_to_box(raw_rois["right_grip_zone"]).has_value();
        }

        bool explicitly_uncalibrated = roi_ver.empty() || roi_ver == "ROI_UNCALIBRATED";
        if (cfg.is_object() && cfg.contains("config_version") && cfg["config_version"].is_number_integer()) {
            if (cfg["config_version"].get<int>() <= 0) explicitly_uncalibrated = true;
        }
        if (cfg.is_object() && cfg.contains("calibrated_at_utc")) {
            if (cfg["calibrated_at_utc"].is_null() ||
                (cfg["calibrated_at_utc"].is_string() && cfg["calibrated_at_utc"].get<std::string>().empty())) {
                explicitly_uncalibrated = true;
            }
        }
        if (cfg.is_object() && cfg.contains("roi_calibrated") && cfg["roi_calibrated"].is_boolean()) {
            if (!cfg["roi_calibrated"].get<bool>()) explicitly_uncalibrated = true;
        }

        roi_calibrated = has_valid_rois && !explicitly_uncalibrated;
        if (!roi_calibrated) {
            reasons.push_back("ROI_UNCALIBRATED");
        }

        const int cfg_w = (cfg.is_object() && cfg.contains("camera_width") && cfg["camera_width"].is_number_integer())
                              ? cfg["camera_width"].get<int>()
                              : 0;
        const int cfg_h = (cfg.is_object() && cfg.contains("camera_height") && cfg["camera_height"].is_number_integer())
                              ? cfg["camera_height"].get<int>()
                              : 0;
        dims_match = (cfg_w == frame_w && cfg_h == frame_h);
        if (!dims_match) {
            reasons.push_back("CALIBRATION_RESOLUTION_MISMATCH");
        }
    }

    bool cam_match = true;
    if (cfg.is_object() && cfg.contains("camera_device_id") && cfg["camera_device_id"].is_string()) {
        const std::string cfg_cam = cfg["camera_device_id"].get<std::string>();
        std::lock_guard<std::mutex> lk(mutex_);
        const bool is_legacy_placeholder =
            (cfg_cam == "CAM_STATION_01" || cfg_cam == "CAM_0" || cfg_cam == "CAM_DEFAULT");
        if (!cfg_cam.empty() && !is_legacy_placeholder &&
            cfg_cam != camera_device_id_ && cfg_cam != camera_device_path_) {
            cam_match = false;
        }
    }
    if (!cam_match) {
        reasons.push_back("CAMERA_DEVICE_MISMATCH");
    }

    const bool config_match = roi_calibrated && dims_match && cam_match;
    return {config_match, config_match, reasons};
}

LiveCameraEngine::ClassificationResult LiveCameraEngine::classify_live_label_roi(
    const cv::Mat& crop,
    bool target_locked,
    bool contact_seen,
    bool label_occluded,
    double label_min_conf,
    double label_min_margin
) {
    const double t0 = monotonic_seconds();
    ClassificationResult out{};
    if (!target_locked || crop.empty()) {
        return out;
    }

    cv::Mat small, hsv, gray;
    cv::resize(crop, small, cv::Size(160, 96), 0, 0, cv::INTER_AREA);
    cv::cvtColor(small, hsv, cv::COLOR_BGR2HSV);
    cv::cvtColor(small, gray, cv::COLOR_BGR2GRAY);

    cv::Mat yellow_mask, blue_mask;
    cv::inRange(hsv, cv::Scalar(15, 50, 0), cv::Scalar(42, 255, 255), yellow_mask);
    cv::inRange(hsv, cv::Scalar(95, 50, 0), cv::Scalar(135, 255, 255), blue_mask);
    const double total_px = static_cast<double>(small.rows * small.cols);
    const double y_frac = static_cast<double>(cv::countNonZero(yellow_mask)) / total_px;
    const double b_frac = static_cast<double>(cv::countNonZero(blue_mask)) / total_px;
    out.pipe_color = (b_frac > y_frac + 0.06) ? "blue" : ((y_frac > 0.04) ? "yellow" : "unknown");

    if (label_occluded) {
        out.label_status = "unknown";
        out.confidence = 0.48;
        out.infer_ms = round_to((monotonic_seconds() - t0) * 1000.0, 2);
        return out;
    }

    std::optional<std::string> nn_pred;
    double nn_conf = 0.0;
    double nn_margin = 1.0;
    std::string nn_version;
    std::string nn_backend;

    const vision::LabelOodEvalResult eval = label_classifier_.evaluate(crop);
    if (eval.ood_rejected) {
        out.label_status = "ood_unknown";
        out.confidence = round_to(eval.max_prob, 3);
        out.model_version = eval.model_version.empty() ? kHeuristicModelVersion : eval.model_version;
        const std::string kind_prefix =
            (label_classifier_.model_kind() == vision::LabelOodClassifier::ModelKind::ONNX_DNN)
                ? "OpenCV DNN ONNX ("
                : "OpenCV ANN_MLP (";
        out.backend_label = eval.model_version.empty() ? kHeuristicBackendLabel : (kind_prefix + eval.model_version + ")");
        out.ood_rejected = true;
        out.ood_reason = eval.reject_reason;
        out.ood_energy = eval.energy_score;
        out.ood_mahalanobis = eval.mahalanobis_distance;
        out.infer_ms = round_to((monotonic_seconds() - t0) * 1000.0, 2);
        return out;
    }
    if (eval.valid) {
        nn_pred = eval.raw_predicted_class;
        nn_conf = eval.max_prob;
        double top1 = 0.0;
        double top2 = 0.0;
        for (double p : eval.calibrated_probs) {
            if (p >= top1) {
                top2 = top1;
                top1 = p;
            } else if (p > top2) {
                top2 = p;
            }
        }
        nn_margin = std::max(0.0, top1 - top2);
        nn_version = eval.model_version;
        const std::string kind_prefix =
            (label_classifier_.model_kind() == vision::LabelOodClassifier::ModelKind::ONNX_DNN)
                ? "OpenCV DNN ONNX ("
                : "OpenCV ANN_MLP (";
        nn_backend = kind_prefix + eval.model_version + ")";
        out.ood_energy = eval.energy_score;
        out.ood_mahalanobis = eval.mahalanobis_distance;
    }

    cv::Mat spec_mask = cv::Mat::zeros(small.rows, small.cols, CV_8U);
    int specular_cnt = 0;
    int matte_white_cnt = 0;
    int dark_cnt = 0;
    for (int y = 0; y < small.rows; ++y) {
        const auto* hp = hsv.ptr<cv::Vec3b>(y);
        const uint8_t* gp = gray.ptr<uint8_t>(y);
        uint8_t* sp = spec_mask.ptr<uint8_t>(y);
        for (int x = 0; x < small.cols; ++x) {
            if (hp[x][2] >= 250 && hp[x][1] <= 15) {
                sp[x] = 255;
                ++specular_cnt;
            } else if (hp[x][2] > 180 && hp[x][1] < 55) {
                ++matte_white_cnt;
            }
            if (gp[x] < 55) ++dark_cnt;
        }
    }
    const double specular_ratio = static_cast<double>(specular_cnt) / total_px;
    const double non_spec_px = std::max(1.0, total_px - static_cast<double>(specular_cnt));
    const double white_ratio = static_cast<double>(matte_white_cnt) / non_spec_px;
    const double dark_stroke_ratio = static_cast<double>(dark_cnt) / non_spec_px;
    cv::Scalar g_mean, g_std;
    cv::meanStdDev(gray, g_mean, g_std);
    cv::Mat edges, spec_dilated;
    cv::Canny(gray, edges, 55, 150);
    cv::dilate(spec_mask, spec_dilated, cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3)));
    edges.setTo(0, spec_dilated);
    const double edge_ratio = static_cast<double>(cv::countNonZero(edges)) / non_spec_px;
    out.infer_ms = round_to((monotonic_seconds() - t0) * 1000.0, 2);

    // Neural model class-specific optical corroboration gate
    const double eff_min_conf = std::isfinite(label_min_conf) ? std::clamp(label_min_conf, 0.0, 1.0) : 0.80;
    const double eff_min_margin = std::isfinite(label_min_margin) ? std::clamp(label_min_margin, 0.0, 1.0) : 0.0;
    if (nn_pred.has_value() && nn_conf >= eff_min_conf && nn_margin >= eff_min_margin) {
        const std::string& pred = *nn_pred;
        if (pred == "covered") {
            out.label_status = "covered";
            out.confidence = round_to(nn_conf, 3);
            out.model_version = nn_version;
            out.backend_label = nn_backend;
            return out;
        }
        if (pred == "absent" && white_ratio < 0.35) {
            out.label_status = "absent";
            out.confidence = round_to(nn_conf, 3);
            out.model_version = nn_version;
            out.backend_label = nn_backend;
            return out;
        }
        if (pred == "crossed_out" && (white_ratio >= 0.15 || edge_ratio >= 0.06)) {
            out.label_status = "crossed_out";
            out.confidence = round_to(nn_conf, 3);
            out.model_version = nn_version;
            out.backend_label = nn_backend;
            return out;
        }
        if (pred == "complete" && white_ratio >= 0.28) {
            out.label_status = "complete";
            out.confidence = round_to(nn_conf, 3);
            out.model_version = nn_version;
            out.backend_label = nn_backend;
            return out;
        }
    }

    // Heuristic fallback
    const bool nn_cov_65 = nn_pred.has_value() && *nn_pred == "covered" && nn_conf >= 0.65;
    if (contact_seen && white_ratio < 0.22 && !nn_cov_65) {
        out.label_status = "absent";
        out.confidence = round_to(std::min(0.97, 0.86 + (0.22 - white_ratio) * 0.4), 3);
        return out;
    }
    if (white_ratio >= 0.35 && dark_stroke_ratio >= 0.14 && dark_stroke_ratio <= 0.48 && edge_ratio >= 0.11) {
        out.label_status = "crossed_out";
        out.confidence = round_to(std::min(0.98, 0.84 + white_ratio * 0.20), 3);
        return out;
    }
    const bool nn_non_complete_65 =
        nn_pred.has_value() &&
        (*nn_pred == "covered" || *nn_pred == "crossed_out" || *nn_pred == "absent") &&
        nn_conf >= 0.65;
    if (specular_ratio <= 0.35 && white_ratio >= 0.28 && !nn_non_complete_65) {
        out.label_status = "complete";
        out.confidence = round_to(std::min(0.96, std::max(0.80, 0.76 + g_std[0] / 180.0)), 3);
        return out;
    }

    out.label_status = "unknown";
    out.confidence = nn_pred.has_value() ? round_to(std::clamp(nn_conf, 0.0, 0.79), 3) : 0.45;
    return out;
}

std::size_t LiveCameraEngine::flush_pending_transitions() {
    CycleCallback cb;
    {
        std::lock_guard<std::mutex> lk(mutex_);
        cb = cycle_callback_;
        if (!cb) {
            pending_transitions_.clear();
            persistence_overflow_fault_ = false;
            return 0;
        }
    }

    std::size_t flushed = 0;
    while (true) {
        std::string event_id;
        json snap_copy;
        std::optional<std::string> prev_fsm;
        bool needs_ev = false;
        std::vector<uint8_t> ev_jpeg;
        cv::Mat raw_bgr;

        {
            std::lock_guard<std::mutex> lk(mutex_);
            if (pending_transitions_.empty()) break;
            const auto& item = pending_transitions_.front();
            event_id = item.event_id;
            snap_copy = item.snapshot;
            prev_fsm = item.prev_fsm;
            needs_ev = item.needs_evidence;
            ev_jpeg = item.evidence_jpeg;
            raw_bgr = item.frame_bgr;
        }

        if (needs_ev && ev_jpeg.empty() && !raw_bgr.empty()) {
            cv::imencode(".jpg", raw_bgr, ev_jpeg, {cv::IMWRITE_JPEG_QUALITY, 82});
            if (!ev_jpeg.empty()) {
                std::lock_guard<std::mutex> lk(mutex_);
                if (!pending_transitions_.empty() && pending_transitions_.front().event_id == event_id) {
                    pending_transitions_.front().evidence_jpeg = ev_jpeg;
                    pending_transitions_.front().frame_bgr.release();
                }
            }
        }

        bool ok = false;
        try {
            ok = cb(snap_copy, prev_fsm, ev_jpeg);
        } catch (...) {
            ok = false;
        }
        if (!ok) break;

        {
            std::lock_guard<std::mutex> lk(mutex_);
            if (!pending_transitions_.empty() && pending_transitions_.front().event_id == event_id) {
                pending_transitions_.pop_front();
            }
            if (pending_transitions_.size() < max_pending_transitions_) {
                persistence_overflow_fault_ = false;
            }
        }
        ++flushed;
    }
    return flushed;
}

}  // namespace igbt

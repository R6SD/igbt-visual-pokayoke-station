#include <igbt/vision_engine.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <unordered_set>

namespace igbt {

bool valid_box(const Box& box) {
    for (double v : box) {
        if (!std::isfinite(v) || v < 0.0 || v > 1.0) return false;
    }
    return box[2] > box[0] && box[3] > box[1];
}

bool valid_optional_box(const std::optional<Box>& box) {
    return box.has_value() && valid_box(*box);
}

double box_intersection_fraction(const Box& box, const Box& region) {
    const double area = std::max(0.0, box[2] - box[0]) * std::max(0.0, box[3] - box[1]);
    if (area <= 0.0) return 0.0;
    const double inter_w = std::max(0.0, std::min(box[2], region[2]) - std::max(box[0], region[0]));
    const double inter_h = std::max(0.0, std::min(box[3], region[3]) - std::max(box[1], region[1]));
    return (inter_w * inter_h) / area;
}

double overlap_of_box_fraction(const Box& box, const Box& region) {
    if (!valid_box(box) || !valid_box(region)) return 0.0;
    return box_intersection_fraction(box, region);
}

std::optional<QualityMetrics> measure_label_quality(const cv::Mat& frame, const Box& label_roi) {
    if (frame.empty() || !valid_box(label_roi)) {
        return std::nullopt;
    }
    const int height = frame.rows;
    const int width = frame.cols;
    const int x1 = std::max(0, static_cast<int>(label_roi[0] * width));
    const int y1 = std::max(0, static_cast<int>(label_roi[1] * height));
    const int x2 = std::min(width, static_cast<int>(std::ceil(label_roi[2] * width)));
    const int y2 = std::min(height, static_cast<int>(std::ceil(label_roi[3] * height)));
    if (x2 - x1 < 8 || y2 - y1 < 8) {
        return std::nullopt;
    }

    cv::Mat crop = frame(cv::Rect(x1, y1, x2 - x1, y2 - y1));
    cv::Mat gray;
    if (crop.channels() == 3) {
        cv::cvtColor(crop, gray, cv::COLOR_BGR2GRAY);
    } else if (crop.channels() == 4) {
        cv::cvtColor(crop, gray, cv::COLOR_BGRA2GRAY);
    } else {
        gray = crop;
    }

    const double total = static_cast<double>(gray.rows * gray.cols);
    if (total <= 0.0) return std::nullopt;

    cv::Mat over_mask, under_mask, lap;
    cv::compare(gray, 250, over_mask, cv::CMP_GE);
    cv::compare(gray, 5, under_mask, cv::CMP_LE);
    cv::Laplacian(gray, lap, CV_64F);
    cv::Scalar lap_mean, lap_std;
    cv::meanStdDev(lap, lap_mean, lap_std);

    QualityMetrics m{};
    m.brightness_mean = cv::mean(gray)[0];
    m.overexposed_fraction = static_cast<double>(cv::countNonZero(over_mask)) / total;
    m.underexposed_fraction = static_cast<double>(cv::countNonZero(under_mask)) / total;
    m.laplacian_variance = lap_std[0] * lap_std[0];
    return m;
}

void ViewConfig::validate() const {
    if (calibrated_width <= 0 || calibrated_height <= 0) {
        throw std::invalid_argument("Calibrated camera dimensions must be positive.");
    }
    if (min_stable_frames < 2 || stable_window_ms <= 0.0 || max_frame_gap_ms <= 0.0) {
        throw std::invalid_argument("Stability frame count and timing limits must be positive.");
    }
    if (camera_device_id.empty() || roi_config_version.empty()) {
        throw std::invalid_argument("Camera device ID and ROI config version are required.");
    }
    if (quality_thresholds_approved &&
        (!min_brightness.has_value() || !max_brightness.has_value() ||
         !max_overexposed_fraction.has_value() || !max_underexposed_fraction.has_value() ||
         !min_laplacian_variance.has_value())) {
        throw std::invalid_argument("Approved quality gates require every site-calibrated threshold value.");
    }
}

ViewConfig default_view_config(
    int width,
    int height,
    const std::string& camera_device_id,
    const std::string& roi_config_version,
    const ROISet& rois
) {
    ViewConfig cfg{};
    cfg.camera_device_id = camera_device_id;
    cfg.calibrated_width = width;
    cfg.calibrated_height = height;
    cfg.roi_config_version = roi_config_version;
    cfg.rois = rois;
    cfg.has_left_grip_zone = true;
    cfg.has_right_grip_zone = true;
    cfg.quality_thresholds_approved = true;
    cfg.orientation_detector_ready = true;
    cfg.min_brightness = 55.0;
    cfg.max_brightness = 225.0;
    cfg.max_overexposed_fraction = 0.08;
    cfg.max_underexposed_fraction = 0.15;
    cfg.min_laplacian_variance = 120.0;
    cfg.max_frame_gap_ms = 200.0;
    cfg.stable_window_ms = 400.0;
    cfg.min_stable_frames = 5;
    cfg.validate();
    return cfg;
}

ViewValidEvaluator::ViewValidEvaluator(const ViewConfig& config)
    : config_(config) {
    config_.validate();
}

void ViewValidEvaluator::reset() {
    history_.clear();
    last_frame_id_.reset();
    last_timestamp_.reset();
}

std::pair<std::vector<std::string>, std::optional<QualityMetrics>> ViewValidEvaluator::base_checks(
    const cv::Mat& frame,
    const FrameObservation& obs
) const {
    std::vector<std::string> reasons;
    if (frame.empty() || (frame.dims != 2)) {
        return {{"FRAME_MISSING_OR_INVALID"}, std::nullopt};
    }
    if (frame.cols != config_.calibrated_width || frame.rows != config_.calibrated_height) {
        reasons.push_back("CALIBRATION_RESOLUTION_MISMATCH");
    }
    if (obs.camera_device_id != config_.camera_device_id) {
        reasons.push_back("CAMERA_DEVICE_MISMATCH");
    }
    if (!obs.roi_config_version.has_value() || *obs.roi_config_version != config_.roi_config_version) {
        reasons.push_back("ROI_CONFIG_VERSION_MISMATCH");
    }
    if (!obs.camera_healthy.value_or(false)) {
        reasons.push_back("CAMERA_NOT_CONFIRMED_HEALTHY");
    }
    if (!obs.tube_present.value_or(false)) {
        reasons.push_back("TUBE_NOT_CONFIRMED_IN_VIEW");
    }
    if (!obs.label_window_present.value_or(false)) {
        reasons.push_back("LABEL_WINDOW_OUT_OF_VIEW_OR_SHIFTED");
    }
    if (!obs.label_occluded.has_value() || *obs.label_occluded) {
        reasons.push_back("LABEL_OCCLUDED_OR_OCCLUSION_UNKNOWN");
    }

    const bool rois_valid =
        valid_box(config_.rois.tube_roi) &&
        valid_box(config_.rois.label_roi) &&
        valid_box(config_.rois.label_contact_roi) &&
        (!config_.has_left_grip_zone || valid_box(config_.rois.left_grip_zone)) &&
        (!config_.has_right_grip_zone || valid_box(config_.rois.right_grip_zone));

    if (!rois_valid) {
        reasons.push_back("ROI_CALIBRATION_INVALID");
    } else if (!config_.has_left_grip_zone || !config_.has_right_grip_zone) {
        reasons.push_back("BOTH_GRIP_ZONES_NOT_CALIBRATED");
    } else {
        if (box_intersection_fraction(config_.rois.label_contact_roi, config_.rois.left_grip_zone) > 0.01 ||
            box_intersection_fraction(config_.rois.label_contact_roi, config_.rois.right_grip_zone) > 0.01) {
            reasons.push_back("CONTACT_AND_GRIP_ZONES_OVERLAP");
        }
    }

    if (!obs.front_face_confirmed.value_or(false)) {
        reasons.push_back("FRONT_FACE_NOT_CONFIRMED");
    }
    if (!obs.orientation_reference_visible.value_or(false) ||
        obs.orientation_evidence_source.value_or("") != "machine_reference") {
        reasons.push_back("MACHINE_ORIENTATION_REFERENCE_NOT_CONFIRMED");
    }
    if (!config_.orientation_detector_ready) {
        reasons.push_back("ORIENTATION_DETECTOR_NOT_VALIDATED");
    }

    const bool thresholds_ready =
        config_.quality_thresholds_approved &&
        config_.min_brightness.has_value() &&
        config_.max_brightness.has_value() &&
        config_.max_overexposed_fraction.has_value() &&
        config_.max_underexposed_fraction.has_value() &&
        config_.min_laplacian_variance.has_value();
    if (!thresholds_ready) {
        reasons.push_back("QUALITY_THRESHOLDS_NOT_CALIBRATED");
    }

    // Check BOTH occluder-in-label AND label-in-occluder overlap >= 0.03
    if (valid_box(config_.rois.label_roi)) {
        for (const auto& box : obs.occluder_boxes_norm) {
            if (valid_box(box) &&
                (box_intersection_fraction(box, config_.rois.label_roi) >= 0.03 ||
                 box_intersection_fraction(config_.rois.label_roi, box) >= 0.03)) {
                reasons.push_back("DETECTED_OCCLUDER_OVERLAPS_LABEL_ROI");
                break;
            }
        }
    }

    const auto quality = measure_label_quality(frame, config_.rois.label_roi);
    if (!quality.has_value()) {
        reasons.push_back("LABEL_ROI_QUALITY_UNAVAILABLE");
    } else if (thresholds_ready) {
        if (quality->brightness_mean < config_.min_brightness.value_or(0.0) ||
            quality->brightness_mean > config_.max_brightness.value_or(255.0)) {
            reasons.push_back("LABEL_ROI_BRIGHTNESS_OUT_OF_RANGE");
        }
        if (quality->overexposed_fraction > config_.max_overexposed_fraction.value_or(1.0)) {
            reasons.push_back("LABEL_ROI_OVEREXPOSED");
        }
        if (quality->underexposed_fraction > config_.max_underexposed_fraction.value_or(1.0)) {
            reasons.push_back("LABEL_ROI_UNDEREXPOSED");
        }
        if (quality->laplacian_variance < config_.min_laplacian_variance.value_or(0.0)) {
            reasons.push_back("LABEL_ROI_BLURRED");
        }
    }

    if (!obs.tube_center_norm.has_value() || !obs.label_center_norm.has_value()) {
        reasons.push_back("ROI_POSITION_OBSERVATION_MISSING");
    } else {
        const auto [tx, ty] = *obs.tube_center_norm;
        const auto& tr = config_.rois.tube_roi;
        if (valid_box(tr) && !(tr[0] <= tx && tx <= tr[2] && tr[1] <= ty && ty <= tr[3])) {
            reasons.push_back("TUBE_CENTER_OUTSIDE_TUBE_ROI");
        }
        const auto [lx, ly] = *obs.label_center_norm;
        const auto& lr = config_.rois.label_roi;
        const double rx = valid_box(lr) ? (lr[0] + lr[2]) * 0.5 : lx;
        const double ry = valid_box(lr) ? (lr[1] + lr[3]) * 0.5 : ly;
        if (valid_box(lr) && !(lr[0] <= lx && lx <= lr[2] && lr[1] <= ly && ly <= lr[3])) {
            reasons.push_back("LABEL_CENTER_OUTSIDE_LABEL_ROI");
        } else if (std::hypot(lx - rx, ly - ry) > config_.max_label_roi_offset_norm) {
            reasons.push_back("LABEL_ROI_POSITION_SHIFTED");
        }
    }

    return {reasons, quality};
}

ViewResult ViewValidEvaluator::evaluate(const cv::Mat& frame, const FrameObservation& observation) {
    auto [reasons, quality] = base_checks(frame, observation);
    const double now = observation.captured_monotonic_s;

    if (last_timestamp_.has_value()) {
        const double gap_ms = (now - *last_timestamp_) * 1000.0;
        const int64_t frame_gap = last_frame_id_.has_value()
                                      ? (observation.frame_id - *last_frame_id_)
                                      : 1;
        if (gap_ms <= 0.0 || gap_ms > config_.max_frame_gap_ms || frame_gap != 1) {
            reasons.push_back("FRAME_GAP_OR_TIMESTAMP_DISCONTINUITY");
            history_.clear();
        }
    }
    last_timestamp_ = now;
    last_frame_id_ = observation.frame_id;

    const bool centers_present =
        observation.tube_center_norm.has_value() && observation.label_center_norm.has_value();
    if (!reasons.empty() || !centers_present) {
        history_.clear();
        std::vector<std::string> dedup;
        std::unordered_set<std::string> seen;
        if (reasons.empty()) {
            dedup.push_back("VIEW_EVIDENCE_INCOMPLETE");
        } else {
            for (const auto& r : reasons) {
                if (seen.insert(r).second) dedup.push_back(r);
            }
        }
        return ViewResult{false, dedup, quality, 0, config_.roi_config_version};
    }

    history_.push_back(HistoryItem{
        now,
        observation.frame_id,
        *observation.tube_center_norm,
        *observation.label_center_norm,
    });
    const double cutoff = now - config_.stable_window_ms / 1000.0;
    while (static_cast<int>(history_.size()) > config_.min_stable_frames &&
           history_[1].timestamp_s <= cutoff) {
        history_.pop_front();
    }

    const int stable_count = static_cast<int>(history_.size());
    const double stable_duration_ms =
        stable_count > 1 ? (history_.back().timestamp_s - history_.front().timestamp_s) * 1000.0 : 0.0;
    if (stable_count < config_.min_stable_frames || stable_duration_ms < config_.stable_window_ms) {
        return ViewResult{false, {"STABILITY_WINDOW_NOT_MET"}, quality, stable_count, config_.roi_config_version};
    }

    double max_drift = 0.0;
    for (std::size_t i = 0; i < history_.size(); ++i) {
        for (std::size_t j = i + 1; j < history_.size(); ++j) {
            max_drift = std::max(
                max_drift,
                std::hypot(history_[i].tube_center.first - history_[j].tube_center.first,
                           history_[i].tube_center.second - history_[j].tube_center.second)
            );
            max_drift = std::max(
                max_drift,
                std::hypot(history_[i].label_center.first - history_[j].label_center.first,
                           history_[i].label_center.second - history_[j].label_center.second)
            );
        }
    }
    if (max_drift > config_.max_center_drift_norm) {
        history_.clear();
        return ViewResult{false, {"TUBE_OR_LABEL_MOTION_UNSTABLE"}, quality, stable_count, config_.roi_config_version};
    }
    return ViewResult{true, {}, quality, stable_count, config_.roi_config_version};
}

// ============================================================================
// Hand / ESD Glove Contact Candidate Tracker
// ============================================================================

ContactCandidate detect_contact_candidate(
    const std::vector<DetectionItem>& detections,
    const Box& label_contact_roi,
    const std::optional<Box>& left_grip_zone,
    const std::optional<Box>& right_grip_zone,
    const ContactConfig& config
) {
    if (!valid_box(label_contact_roi)) {
        return ContactCandidate{false, false, "none", "contact_roi_invalid"};
    }
    if (!left_grip_zone.has_value() || !right_grip_zone.has_value() ||
        !valid_box(*left_grip_zone) || !valid_box(*right_grip_zone)) {
        return ContactCandidate{false, false, "none", "both_grip_zones_must_be_calibrated"};
    }

    const Box left_grip = *left_grip_zone;
    const Box right_grip = *right_grip_zone;
    bool saw_hand = false;
    for (const auto& det : detections) {
        if (det.class_name == "hand_or_pen") continue;
        if (det.class_name != "hand_glove" || det.score < config.hand_score_threshold) continue;
        if (!valid_box(det.box)) continue;
        saw_hand = true;
        const bool in_grip =
            overlap_of_box_fraction(det.box, left_grip) >= config.grip_overlap_ratio_exclusion ||
            overlap_of_box_fraction(det.box, right_grip) >= config.grip_overlap_ratio_exclusion;
        if (in_grip) continue;
        if (overlap_of_box_fraction(det.box, label_contact_roi) >= config.contact_overlap_ratio) {
            return ContactCandidate{
                true, false, "hand_contact_candidate", "hand_glove_overlaps_label_contact_roi"
            };
        }
    }
    if (saw_hand) {
        return ContactCandidate{false, false, "none", "hand_outside_contact_roi_or_in_grip_zone"};
    }
    return ContactCandidate{false, false, "none", "no_confident_hand_glove_detection"};
}

ContactCandidateTracker::ContactCandidateTracker(int enter_frames, int exit_frames)
    : enter_frames_(enter_frames), exit_frames_(exit_frames) {
    if (enter_frames_ < 1 || exit_frames_ < 1) {
        throw std::invalid_argument("Contact tracker enter/exit frame counts must be positive.");
    }
}

ContactCandidate ContactCandidateTracker::update(const ContactCandidate& candidate, bool view_available) {
    if (!view_available) {
        reset();
        return ContactCandidate{false, false, "none", "frame_or_detector_unavailable"};
    }
    if (candidate.hand_contact_candidate) {
        ++enter_count_;
        exit_count_ = 0;
        if (!inside_ && enter_count_ >= enter_frames_) {
            inside_ = true;
            return ContactCandidate{true, true, "hand_contact_candidate", candidate.reason};
        }
        return ContactCandidate{
            inside_, false, "none", inside_ ? "candidate_continuing" : "entry_debounce"
        };
    }
    enter_count_ = 0;
    if (inside_) {
        ++exit_count_;
        if (exit_count_ < exit_frames_) {
            return ContactCandidate{true, false, "none", "exit_debounce"};
        }
    }
    inside_ = false;
    exit_count_ = 0;
    return ContactCandidate{false, false, "none", candidate.reason};
}

void ContactCandidateTracker::reset() {
    inside_ = false;
    enter_count_ = 0;
    exit_count_ = 0;
}

}  // namespace igbt

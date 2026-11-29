#include <igbt/vision_engine.hpp>
#include "vision_internal.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <stdexcept>
#include <unordered_set>

namespace igbt {

namespace {

using vision_internal::round_to;

cv::Mat synthesize_reference_tube_frame(const std::string& pipe_color) {
    cv::Mat img(kDefaultCameraHeight, kDefaultCameraWidth, CV_8UC3, cv::Scalar(34, 38, 42));
    // Subtle workshop desk gradient
    for (int y = 0; y < img.rows; ++y) {
        const uint8_t base = static_cast<uint8_t>(30 + (y * 20) / img.rows);
        img.row(y).setTo(cv::Scalar(base, base + 4, base + 8));
    }

    const cv::Scalar tube_bgr = (pipe_color == "blue")
                                    ? cv::Scalar(195, 110, 35)
                                    : cv::Scalar(35, 185, 225);
    cv::Rect tube_rect(
        static_cast<int>(0.18 * img.cols),
        static_cast<int>(0.44 * img.rows),
        static_cast<int>(0.64 * img.cols),
        static_cast<int>(0.12 * img.rows)
    );
    cv::rectangle(img, tube_rect, tube_bgr, cv::FILLED);
    cv::rectangle(img, tube_rect, cv::Scalar(220, 225, 230), 2);

    // White ESD gloves on left and right grip zones
    cv::rectangle(
        img,
        cv::Rect(static_cast<int>(0.19 * img.cols), static_cast<int>(0.41 * img.rows),
                 static_cast<int>(0.10 * img.cols), static_cast<int>(0.28 * img.rows)),
        cv::Scalar(235, 238, 240),
        cv::FILLED
    );
    cv::rectangle(
        img,
        cv::Rect(static_cast<int>(0.71 * img.cols), static_cast<int>(0.41 * img.rows),
                 static_cast<int>(0.10 * img.cols), static_cast<int>(0.28 * img.rows)),
        cv::Scalar(235, 238, 240),
        cv::FILLED
    );

    // Textured white label inside label_roi (ensuring high Laplacian sharpness > 180 and mean brightness ~165)
    cv::Rect label_rect(
        static_cast<int>(0.43 * img.cols),
        static_cast<int>(0.45 * img.rows),
        static_cast<int>(0.14 * img.cols),
        static_cast<int>(0.10 * img.rows)
    );
    cv::rectangle(img, label_rect, cv::Scalar(218, 220, 222), cv::FILLED);
    cv::rectangle(img, label_rect, cv::Scalar(40, 45, 50), 2);
    for (int r = 0; r < 4; ++r) {
        const int ly = label_rect.y + 12 + r * 14;
        if (ly + 4 < label_rect.y + label_rect.height) {
            for (int c = 0; c < 10; ++c) {
                const int lx = label_rect.x + 12 + c * 15;
                if (lx + 9 < label_rect.x + label_rect.width) {
                    cv::rectangle(img, cv::Rect(lx, ly, 9, 5), cv::Scalar(35, 38, 42), cv::FILLED);
                }
            }
        }
    }
    return img;
}

cv::Mat synthesize_glare_frame(const cv::Mat& frame, const Box& label_roi) {
    cv::Mat glare = frame.clone();
    const int h = glare.rows;
    const int w = glare.cols;
    const int x1 = std::clamp(static_cast<int>(label_roi[0] * w), 0, w - 1);
    const int y1 = std::clamp(static_cast<int>(label_roi[1] * h), 0, h - 1);
    const int x2 = std::clamp(static_cast<int>(std::ceil(label_roi[2] * w)), x1 + 1, w);
    const int y2 = std::clamp(static_cast<int>(std::ceil(label_roi[3] * h)), y1 + 1, h);
    const int glare_y2 = std::min(h, y1 + std::max(4, static_cast<int>((y2 - y1) * 0.45)));
    glare(cv::Rect(x1, y1, x2 - x1, glare_y2 - y1)).setTo(cv::Scalar(255, 255, 255));
    return glare;
}

cv::Mat synthesize_bare_hand_frame(const cv::Mat& frame) {
    cv::Mat out = frame.clone();
    const int w = out.cols;
    const int h = out.rows;
    cv::Rect bare_rect(
        static_cast<int>(0.42 * w),
        static_cast<int>(0.40 * h),
        static_cast<int>(0.15 * w),
        static_cast<int>(0.24 * h)
    );
    // Realistic warm skin BGR + red warning border for clear visual evidence
    cv::rectangle(out, bare_rect, cv::Scalar(132, 162, 212), cv::FILLED);
    cv::rectangle(out, bare_rect, cv::Scalar(35, 45, 215), 3);
    return out;
}

std::filesystem::path find_reference_asset(
    const std::filesystem::path& assets_dir,
    bool use_blue
) {
    const std::wstring filename = use_blue
                                      ? L"02_\u84dd\u7ba1_\u7ad9\u7acb\u6301\u7ba1\u68c0\u6d4b\u6846\u53c2\u8003\u56fe.jpg"
                                      : L"01_\u9ec4\u7ba1_\u7ad9\u7acb\u6301\u7ba1\u68c0\u6d4b\u6846\u53c2\u8003\u56fe.jpg";
    std::error_code ec;
    std::vector<std::filesystem::path> roots;
    if (!assets_dir.empty()) {
        roots.push_back(assets_dir);
    }
    const auto cwd = std::filesystem::current_path(ec);
    if (!cwd.empty()) {
        roots.push_back(cwd / "assets");
        roots.push_back(cwd / "IGBT_PokaYoke_Development_Package" / "assets");
        if (cwd.has_parent_path()) {
            roots.push_back(cwd.parent_path() / "IGBT_PokaYoke_Development_Package" / "assets");
        }
    }
    for (const auto& r : roots) {
        const auto candidate = r / filename;
        if (std::filesystem::is_regular_file(candidate, ec)) {
            return candidate;
        }
    }
    return {};
}

}  // namespace

json SimulationRunResult::to_json() const {
    return json{
        {"scenario", scenario},
        {"snapshot", snapshot},
        {"transitions", transitions},
        {"reference_image_path", reference_image_path},
        {"evidence_kind", evidence_kind},
        {"pipe_color", pipe_color},
        {"has_evidence_bytes", !evidence_image_bytes.empty()},
    };
}

SimulationRunResult run_simulation_scenario(
    const std::string& scenario,
    const std::filesystem::path& assets_dir
) {
    const std::string norm_scenario = (scenario == "alarm") ? "initial_alarm" : scenario;
    static const std::unordered_set<std::string> kSupported = {
        "a_pass", "b_pass", "c_pass", "initial_alarm", "bare_hand_alarm", "glare_invalid", "reset"
    };
    if (kSupported.find(norm_scenario) == kSupported.end()) {
        throw std::invalid_argument("Unsupported simulation scenario: " + scenario);
    }

    const bool use_blue = (norm_scenario == "b_pass" || norm_scenario == "glare_invalid");
    const std::string pipe_color = use_blue ? "blue" : "yellow";
    const auto ref_path = find_reference_asset(assets_dir, use_blue);

    cv::Mat base_frame;
    if (!ref_path.empty()) {
        base_frame = imread_unicode(ref_path, cv::IMREAD_COLOR);
    }
    if (base_frame.empty()) {
        base_frame = synthesize_reference_tube_frame(pipe_color);
    } else if (base_frame.cols != kDefaultCameraWidth || base_frame.rows != kDefaultCameraHeight) {
        cv::resize(
            base_frame,
            base_frame,
            cv::Size(kDefaultCameraWidth, kDefaultCameraHeight),
            0,
            0,
            cv::INTER_AREA
        );
    }

    double now = 1000.0;
    int64_t frame_id = 0;
    const ViewConfig view_cfg = default_view_config(base_frame.cols, base_frame.rows);

    FSMConfig fsm_cfg{};
    fsm_cfg.initial_complete_ms = 400;
    fsm_cfg.stable_state_ms = 400;
    fsm_cfg.min_stable_frames = 5;
    fsm_cfg.c_absent_duration_ms = 400;
    fsm_cfg.max_frame_gap_ms = 200;
    fsm_cfg.hand_leave_stable_ms = 200;

    ViewValidEvaluator view_eval(view_cfg);
    ContactCandidateTracker contact_tracker(2, 2);
    ContactConfig contact_cfg{};
    InspectionFSM fsm(fsm_cfg, [&now]() { return now; });

    const std::vector<DetectionItem> grip_detections = {
        {"hand_glove", 0.96, {0.18, 0.42, 0.29, 0.74}},
        {"hand_glove", 0.95, {0.71, 0.42, 0.82, 0.74}},
    };
    const std::vector<DetectionItem> central_contact_detections = {
        grip_detections[0],
        grip_detections[1],
        {"hand_glove", 0.94, {0.43, 0.42, 0.57, 0.58}},
    };
    const std::vector<DetectionItem> marker_detections = {
        grip_detections[0],
        grip_detections[1],
        {"marker", 0.91, {0.45, 0.46, 0.55, 0.54}},
    };

    std::string suffix = random_token_hex(3);
    std::transform(suffix.begin(), suffix.end(), suffix.begin(), [](unsigned char c) {
        return static_cast<char>(std::toupper(c));
    });
    std::string prefix = "CYC_SIM";
    if (norm_scenario == "a_pass") prefix = "CYC_A";
    else if (norm_scenario == "b_pass") prefix = "CYC_B";
    else if (norm_scenario == "c_pass") prefix = "CYC_C";
    else if (norm_scenario == "initial_alarm") prefix = "CYC_ALM";
    else if (norm_scenario == "bare_hand_alarm") prefix = "CYC_BARE";
    else if (norm_scenario == "glare_invalid") prefix = "CYC_GLR";
    else if (norm_scenario == "reset") prefix = "CYC_RST";
    const std::string cycle_id = prefix + "_" + suffix;

    auto next_obs = [&](double dt, bool label_occluded = false) {
        now += dt;
        ++frame_id;
        FrameObservation obs{};
        obs.frame_id = frame_id;
        obs.captured_monotonic_s = now;
        obs.camera_device_id = view_cfg.camera_device_id;
        obs.roi_config_version = view_cfg.roi_config_version;
        obs.camera_healthy = true;
        obs.tube_present = true;
        obs.label_window_present = true;
        obs.label_occluded = label_occluded;
        obs.front_face_confirmed = true;
        obs.orientation_reference_visible = true;
        obs.orientation_evidence_source = "machine_reference";
        obs.tube_center_norm = std::make_pair(0.50, 0.50);
        obs.label_center_norm = std::make_pair(0.50, 0.50);
        return obs;
    };

    static const std::unordered_set<std::string> kQualityFailureReasons = {
        "QUALITY_THRESHOLDS_NOT_CALIBRATED",
        "LABEL_ROI_QUALITY_UNAVAILABLE",
        "LABEL_ROI_BRIGHTNESS_OUT_OF_RANGE",
        "LABEL_ROI_OVEREXPOSED",
        "LABEL_ROI_UNDEREXPOSED",
        "LABEL_ROI_BLURRED",
    };

    auto build_snapshot = [&](
        const FrameObservation& obs,
        const ViewResult& vr,
        const std::optional<QualityMetrics>& q,
        bool quality_ok,
        bool left_grip,
        bool right_grip,
        const ContactCandidate& contact,
        const std::string& label_status,
        std::optional<double> label_conf,
        const std::optional<std::string>& event_type,
        bool bare_violation = false
    ) {
        const auto zh = explain_reason_zh(fsm.result_reason(), fsm.outcome());
        json snap{
            {"mode", "shadow"},
            {"interlock_output_enabled", false},
            {"camera_status", "ONLINE"},
            {"online", true},
            {"camera_online", false},
            {"camera_name", "C++20 Station Reference Simulator"},
            {"camera_device_id", view_cfg.camera_device_id},
            {"backend", "DirectShow"},
            {"camera_width", view_cfg.calibrated_width},
            {"camera_height", view_cfg.calibrated_height},
            {"camera_settings_locked", true},
            {"fps", kDefaultTargetFps},
            {"label_status", label_status},
            {"label_confidence", label_conf.has_value() ? json(round_to(*label_conf, 4)) : json(nullptr)},
            {"view_valid", vr.view_valid && !bare_violation},
            {"view_valid_reasons", vr.reasons},
            {"quality_ok", quality_ok},
            {"laplacian_variance", q.has_value() ? json(round_to(q->laplacian_variance, 2)) : json(nullptr)},
            {"brightness", q.has_value() ? json(round_to(q->brightness_mean, 2)) : json(nullptr)},
            {"overexposed_fraction", q.has_value() ? json(round_to(q->overexposed_fraction, 4)) : json(nullptr)},
            {"underexposed_fraction", q.has_value() ? json(round_to(q->underexposed_fraction, 4)) : json(nullptr)},
            {"left_grip_active", left_grip},
            {"right_grip_active", right_grip},
            {"glove_compliant", (left_grip || right_grip) && !bare_violation},
            {"bare_hand_detected", bare_violation},
            {"bare_hand_violation", bare_violation},
            {"alarm_latched", fsm.outcome() == "ALARM"},
            {"label_contact_active", contact.hand_contact_candidate},
            {"hand_contact_candidate", contact.hand_contact_candidate},
            {"contact_evidence_type", "2d_visual_proximity_proxy"},
            {"proves_physical_contact", false},
            {"fsm_state", fsm.state_str()},
            {"outcome", fsm.outcome()},
            {"result_reason", fsm.result_reason().has_value() ? json(*fsm.result_reason()) : json(nullptr)},
            {"operator_message", zh.operator_message},
            {"engineer_message", zh.engineer_message},
            {"c_timer_ms", fsm.c_timer_ms()},
            {"c_absent_duration_ms", fsm.config().c_absent_duration_ms},
            {"cycle_id", fsm.cycle_id().has_value() ? json(*fsm.cycle_id()) : json(nullptr)},
            {"pipe_color", pipe_color},
            {"operator_anon_id", "OP_STATION_01"},
            {"event_type", event_type.has_value() ? json(*event_type) : json(nullptr)},
            {"frame_id", obs.frame_id},
            {"capture_monotonic_s", round_to(obs.captured_monotonic_s, 4)},
            {"model_version", kHeuristicModelVersion},
            {"inference_backend", kHeuristicBackendLabel},
            {"config_version", view_cfg.roi_config_version},
            {"work_mode", norm_scenario == "bare_hand_alarm" ? "strict" : "debug"},
            {"mirror_horizontal", true},
            {"updated_at_utc", utc_now_iso()},
        };
        return snap;
    };

    auto step_sim = [&](
        const cv::Mat& frame,
        const FrameObservation& obs,
        const std::vector<DetectionItem>& dets,
        const std::string& label_status,
        double label_conf
    ) {
        const ViewResult vr = view_eval.evaluate(frame, obs);
        const auto q = vr.quality.has_value() ? vr.quality : measure_label_quality(frame, view_cfg.rois.label_roi);
        bool quality_ok = q.has_value();
        for (const auto& r : vr.reasons) {
            if (kQualityFailureReasons.find(r) != kQualityFailureReasons.end()) {
                quality_ok = false;
                break;
            }
        }

        bool left_grip = false;
        bool right_grip = false;
        bool hand_in_contact = false;
        bool marker_det = false;
        for (const auto& d : dets) {
            if (d.class_name == "marker" && d.score >= 0.5) marker_det = true;
            if (d.class_name != "hand_glove" || d.score < contact_cfg.hand_score_threshold) continue;
            if (overlap_of_box_fraction(d.box, view_cfg.rois.left_grip_zone) >= contact_cfg.grip_overlap_ratio_exclusion) {
                left_grip = true;
            }
            if (overlap_of_box_fraction(d.box, view_cfg.rois.right_grip_zone) >= contact_cfg.grip_overlap_ratio_exclusion) {
                right_grip = true;
            }
            if (overlap_of_box_fraction(d.box, view_cfg.rois.label_contact_roi) >= contact_cfg.contact_overlap_ratio &&
                overlap_of_box_fraction(d.box, view_cfg.rois.left_grip_zone) < contact_cfg.grip_overlap_ratio_exclusion &&
                overlap_of_box_fraction(d.box, view_cfg.rois.right_grip_zone) < contact_cfg.grip_overlap_ratio_exclusion) {
                hand_in_contact = true;
            }
        }

        const auto raw_cand = detect_contact_candidate(
            dets,
            view_cfg.rois.label_contact_roi,
            view_cfg.rois.left_grip_zone,
            view_cfg.rois.right_grip_zone,
            contact_cfg
        );
        const auto tracked_cand = contact_tracker.update(raw_cand, !frame.empty());
        const bool hand_occluded = !obs.label_occluded.has_value() || *obs.label_occluded ||
            std::find(vr.reasons.begin(), vr.reasons.end(), "DETECTED_OCCLUDER_OVERLAPS_LABEL_ROI") != vr.reasons.end();
        const bool fsm_view_valid = vr.view_valid ||
            (vr.reasons.size() == 1 && vr.reasons[0] == "STABILITY_WINDOW_NOT_MET");

        FSMEvent ev{};
        ev.kind = "observation";
        ev.cycle_id = fsm.cycle_id();
        ev.capture_monotonic_s = obs.captured_monotonic_s;
        ev.frame_id = obs.frame_id;
        ev.label_class = label_status;
        ev.view_valid = fsm_view_valid;
        ev.quality_ok = quality_ok;
        ev.camera_healthy = true;
        ev.camera_settings_locked = true;
        ev.config_match = true;
        ev.tube_present = true;
        ev.label_window_present = true;
        ev.label_roi_clear = !hand_occluded;
        ev.hand_occluded = hand_occluded;
        ev.hand_contact_candidate = tracked_cand.hand_contact_candidate;
        ev.hand_detection_valid = true;
        ev.hand_in_contact_roi = hand_in_contact || tracked_cand.hand_contact_candidate;
        ev.hand_in_label_contact_roi = hand_in_contact || tracked_cand.hand_contact_candidate;
        ev.hand_in_left_grip_zone = tracked_cand.hand_contact_candidate ? false : left_grip;
        ev.hand_in_right_grip_zone = tracked_cand.hand_contact_candidate ? false : right_grip;
        ev.marker_detected = marker_det;
        ev.pipe_color = pipe_color;
        ev.operator_anon_id = "OP_STATION_01";

        const FSMState before = fsm.state();
        fsm.process(ev, now);
        const FSMState after = fsm.state();

        std::optional<std::string> ev_type;
        if (tracked_cand.label_contact_event) {
            ev_type = "HAND_CONTACT_CANDIDATE";
        } else if (before != after) {
            ev_type = "FSM_" + fsm.state_str();
        }
        return build_snapshot(obs, vr, q, quality_ok, left_grip, right_grip, tracked_cand, label_status, label_conf, ev_type);
    };

    FSMEvent start_ev{};
    start_ev.kind = "new_cycle";
    start_ev.cycle_id = cycle_id;
    start_ev.capture_monotonic_s = now;
    start_ev.pipe_color = pipe_color;
    start_ev.operator_anon_id = "OP_STATION_01";
    fsm.process(start_ev, now);

    json snapshot;
    std::vector<uint8_t> evidence_bytes;
    std::string evidence_kind = "initial_label";

    if (norm_scenario == "reset") {
        auto obs = next_obs(0.1);
        snapshot = step_sim(base_frame, obs, grip_detections, "absent", 0.93);
        now += 0.1;
        FSMEvent rst{};
        rst.kind = "reset";
        rst.reason = "AUTHORIZED_RESET";
        rst.reset_authorized = true;
        rst.capture_monotonic_s = now;
        fsm.process(rst, now);
        view_eval.reset();
        contact_tracker.reset();

        const auto q = measure_label_quality(base_frame, view_cfg.rois.label_roi);
        const auto zh = explain_reason_zh(fsm.result_reason(), fsm.outcome());
        snapshot["fsm_state"] = fsm.state_str();
        snapshot["outcome"] = fsm.outcome();
        snapshot["result_reason"] = "AUTHORIZED_RESET";
        snapshot["operator_message"] = zh.operator_message;
        snapshot["engineer_message"] = zh.engineer_message;
        snapshot["c_timer_ms"] = 0;
        snapshot["cycle_id"] = nullptr;
        snapshot["alarm_latched"] = false;
        snapshot["bare_hand_violation"] = false;
        snapshot["view_valid"] = true;
        snapshot["view_valid_reasons"] = json::array();
        snapshot["quality_ok"] = true;
        snapshot["left_grip_active"] = true;
        snapshot["right_grip_active"] = true;
        snapshot["event_type"] = "AUTHORIZED_RESET";
        if (q.has_value()) {
            snapshot["laplacian_variance"] = round_to(q->laplacian_variance, 2);
            snapshot["brightness"] = round_to(q->brightness_mean, 2);
            snapshot["overexposed_fraction"] = round_to(q->overexposed_fraction, 4);
            snapshot["underexposed_fraction"] = round_to(q->underexposed_fraction, 4);
        }
        cv::imencode(".jpg", base_frame, evidence_bytes, {cv::IMWRITE_JPEG_QUALITY, 90});
    } else if (norm_scenario == "initial_alarm") {
        for (int i = 0; i < 5; ++i) {
            auto obs = next_obs(0.1);
            snapshot = step_sim(base_frame, obs, grip_detections, "absent", 0.96);
        }
        evidence_kind = "anomaly";
        cv::imencode(".jpg", base_frame, evidence_bytes, {cv::IMWRITE_JPEG_QUALITY, 90});
    } else if (norm_scenario == "bare_hand_alarm") {
        cv::Mat bare_frame = synthesize_bare_hand_frame(base_frame);
        auto obs = next_obs(0.1, true);
        // Drive initial observation then latch bare-hand SOP violation in strict mode
        snapshot = step_sim(bare_frame, obs, {}, "unknown", 0.45);
        // Record explicit BARE_HAND_VIOLATION alarm transition
        now += 0.04;
        ++frame_id;
        const auto zh = explain_reason_zh(std::string("BARE_HAND_VIOLATION"), "ALARM");
        snapshot["fsm_state"] = "ALARM";
        snapshot["outcome"] = "ALARM";
        snapshot["result_reason"] = "BARE_HAND_VIOLATION";
        snapshot["operator_message"] = zh.operator_message;
        snapshot["engineer_message"] = zh.engineer_message;
        snapshot["bare_hand_detected"] = true;
        snapshot["bare_hand_violation"] = true;
        snapshot["glove_compliant"] = false;
        snapshot["alarm_latched"] = true;
        snapshot["view_valid"] = false;
        snapshot["view_valid_reasons"] = json::array({"BARE_HAND_VIOLATION"});
        snapshot["cycle_id"] = cycle_id;
        snapshot["event_type"] = "FSM_ALARM";
        evidence_kind = "anomaly";
        cv::imencode(".jpg", bare_frame, evidence_bytes, {cv::IMWRITE_JPEG_QUALITY, 90});
    } else {
        for (int i = 0; i < 10; ++i) {
            auto obs = next_obs(0.1);
            snapshot = step_sim(base_frame, obs, grip_detections, "complete", 0.98);
            if (fsm.state() == FSMState::READY) break;
        }
        FSMEvent si{};
        si.kind = "start_inspection";
        si.capture_monotonic_s = now;
        si.frame_id = frame_id;
        fsm.process(si, now);

        if (norm_scenario == "a_pass") {
            for (int i = 0; i < 6; ++i) {
                auto obs = next_obs(0.1);
                snapshot = step_sim(base_frame, obs, marker_detections, "crossed_out", 0.97);
                if (fsm.state() == FSMState::PASS) break;
            }
            evidence_kind = "A";
            cv::imencode(".jpg", base_frame, evidence_bytes, {cv::IMWRITE_JPEG_QUALITY, 90});
        } else if (norm_scenario == "b_pass") {
            for (int i = 0; i < 6; ++i) {
                auto obs = next_obs(0.1);
                snapshot = step_sim(base_frame, obs, grip_detections, "covered", 0.96);
                if (fsm.state() == FSMState::PASS) break;
            }
            evidence_kind = "B";
            cv::imencode(".jpg", base_frame, evidence_bytes, {cv::IMWRITE_JPEG_QUALITY, 90});
        } else if (norm_scenario == "c_pass") {
            for (int i = 0; i < 2; ++i) {
                auto obs = next_obs(0.1, true);
                step_sim(base_frame, obs, central_contact_detections, "complete", 0.72);
            }
            for (int i = 0; i < 20; ++i) {
                auto obs = next_obs(0.1, false);
                snapshot = step_sim(base_frame, obs, grip_detections, "absent", 0.98);
                if (fsm.state() == FSMState::PASS) break;
            }
            evidence_kind = "C";
            cv::imencode(".jpg", base_frame, evidence_bytes, {cv::IMWRITE_JPEG_QUALITY, 90});
        } else if (norm_scenario == "glare_invalid") {
            cv::Mat glare_frame = synthesize_glare_frame(base_frame, view_cfg.rois.label_roi);
            for (int i = 0; i < 2; ++i) {
                auto obs = next_obs(0.1);
                snapshot = step_sim(glare_frame, obs, grip_detections, "complete", 0.61);
            }
            evidence_kind = "anomaly";
            cv::imencode(".jpg", glare_frame, evidence_bytes, {cv::IMWRITE_JPEG_QUALITY, 92});
        }
    }

    SimulationRunResult out{};
    out.scenario = scenario;
    out.snapshot = std::move(snapshot);
    out.transitions = fsm.transition_log_json();
    if (norm_scenario == "bare_hand_alarm") {
        out.transitions.push_back(json{
            {"sequence", out.transitions.size() + 1},
            {"record_type", "STATE_TRANSITION"},
            {"event", {{"kind", "bare_hand_violation"}}},
            {"now_monotonic_s", now},
            {"capture_monotonic_s", now},
            {"frame_id", frame_id},
            {"state_before", "VERIFY_INITIAL"},
            {"state_after", "ALARM"},
            {"outcome", "ALARM"},
            {"reason", "BARE_HAND_VIOLATION"},
            {"cycle_id", cycle_id},
            {"c_timer_ms", 0},
            {"initial_complete_confirmed", false},
        });
    }
    out.reference_image_path = ref_path.empty() ? "" : path_to_utf8(ref_path);
    out.evidence_image_bytes = std::move(evidence_bytes);
    out.evidence_kind = evidence_kind;
    out.pipe_color = pipe_color;
    return out;
}

}  // namespace igbt

#include <igbt/vision_engine.hpp>
#include "vision_internal.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <optional>
#include <utility>
#include <vector>

namespace igbt {

namespace {

using vision_internal::box_to_json;
using vision_internal::round_to;

double threshold_double(const json& thresholds, const char* key, double fallback) {
    if (!thresholds.is_object() || !thresholds.contains(key) || thresholds[key].is_null()) {
        return fallback;
    }
    if (thresholds[key].is_number()) {
        return thresholds[key].get<double>();
    }
    return fallback;
}

}  // namespace

bool LiveCameraEngine::process_frame_internal(const cv::Mat& input_bgr, double capture_ts) {
    if (stop_requested_.load() || input_bgr.empty()) {
        return false;
    }

    bool mirror_now = true;
    uint64_t mirror_gen = 0;
    std::string work_mode_now = "strict";
    uint64_t work_mode_gen = 0;
    uint64_t frame_cycle_gen = 0;
    bool show_aux_now = false;
    bool need_tracker_reset = false;
    std::string denoise_mode_str = "balanced";
    double cached_label_min_conf = 0.80;
    double cached_label_min_margin = 0.0;
    Box cached_workzone_roi{0.04, 0.04, 0.96, 0.96};

    {
        std::lock_guard<std::mutex> lk(mutex_);
        mirror_now = mirror_horizontal_;
        mirror_gen = mirror_generation_;
        work_mode_now = work_mode_;
        work_mode_gen = work_mode_generation_;
        frame_cycle_gen = cycle_generation_;
        show_aux_now = show_auxiliary_rois_;
        denoise_mode_str = optics_config_.denoise_mode;
        cached_label_min_conf = configured_label_min_conf_;
        cached_label_min_margin = configured_label_min_margin_;
        cached_workzone_roi = configured_workzone_roi_;
        const bool mirror_changed =
            (mirror_now != applied_mirror_horizontal_) || (mirror_gen != applied_mirror_generation_);
        need_tracker_reset = pending_tracker_reset_ || mirror_changed;
        pending_tracker_reset_ = false;
        if (mirror_changed) {
            contact_tracker_.reset();
            fsm_.invalidate_geometry_evidence("MIRROR_ORIENTATION_CHANGED", capture_ts);
        }
    }

    if (need_tracker_reset) {
        reset_tracking_state();
        frame_denoiser_.reset();
        applied_mirror_horizontal_ = mirror_now;
        applied_mirror_generation_ = mirror_gen;
    }

    cv::Mat frame;
    if (mirror_now) {
        cv::flip(input_bgr, frame, 1);
    } else {
        frame = input_bgr.clone();
    }

    const vision::DenoiseMode denoise_enum = vision::parse_denoise_mode(denoise_mode_str);
    const double denoise_elapsed_ms = frame_denoiser_.process_in_place(frame, denoise_enum);

    int64_t current_frame_id = 0;
    double measured_fps = kDefaultTargetFps;
    {
        const int64_t mono_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now().time_since_epoch()
        ).count();
        last_vision_tick_ms_.store(mono_ms, std::memory_order_relaxed);

        std::lock_guard<std::mutex> lk(mutex_);
        current_frame_id = ++frame_id_;
        fps_times_.push_back(capture_ts);
        while (fps_times_.size() > 35) {
            fps_times_.pop_front();
        }
        if (fps_times_.size() >= 2) {
            const double dt = fps_times_.back() - fps_times_.front();
            if (dt > 1e-4) {
                measured_fps = static_cast<double>(fps_times_.size() - 1) / dt;
            }
        }
    }

    const int h = frame.rows;
    const int w = frame.cols;
    const auto [rois, thresholds, roi_ver, cfg] = active_rois_and_thresholds();
    const auto [config_match, camera_settings_locked, cal_reasons] =
        evaluate_live_calibration(cfg, w, h, work_mode_now);

    std::optional<double> expected_tube_width_norm;
    if (thresholds.is_object() && thresholds.contains("expected_tube_width_norm") &&
        thresholds["expected_tube_width_norm"].is_number()) {
        const double tw = thresholds["expected_tube_width_norm"].get<double>();
        if (tw >= 0.04 && tw <= 0.35) {
            expected_tube_width_norm = tw;
        }
    }

    Box active_workzone_roi = cached_workzone_roi;
    if (cfg.is_object() && cfg.contains("workzone_roi") &&
        cfg["workzone_roi"].is_array() && cfg["workzone_roi"].size() == 4) {
        const auto& wz_arr = cfg["workzone_roi"];
        if (wz_arr[0].is_number() && !wz_arr[0].is_boolean() &&
            wz_arr[1].is_number() && !wz_arr[1].is_boolean() &&
            wz_arr[2].is_number() && !wz_arr[2].is_boolean() &&
            wz_arr[3].is_number() && !wz_arr[3].is_boolean()) {
            const Box parsed_wz{
                wz_arr[0].get<double>(),
                wz_arr[1].get<double>(),
                wz_arr[2].get<double>(),
                wz_arr[3].get<double>()
            };
            if (valid_box(parsed_wz)) {
                active_workzone_roi = parsed_wz;
            }
        }
    }

    const TrackResult tr = track_dynamic_targets(
        frame, work_mode_now, expected_tube_width_norm, active_workzone_roi
    );
    const Box eval_box = (tr.target_locked && tr.label_box.has_value()) ? *tr.label_box : rois.label_roi;
    const auto quality = measure_label_quality(frame, eval_box);

    const bool strict_mode = (work_mode_now == "strict");
    const double min_lap = threshold_double(thresholds, "min_laplacian_variance", strict_mode ? 120.0 : 12.0);
    const double min_lum = threshold_double(thresholds, "min_brightness", strict_mode ? 55.0 : 25.0);
    const double max_lum = threshold_double(thresholds, "max_brightness", strict_mode ? 225.0 : 242.0);
    const double max_glare = threshold_double(thresholds, "max_overexposed_fraction", strict_mode ? 0.08 : 0.18);
    const double max_underexp = threshold_double(thresholds, "max_underexposed_fraction", strict_mode ? 0.15 : 0.35);
    const double max_label_offset = threshold_double(thresholds, "max_label_roi_offset_norm", 0.08);

    std::optional<double> bare_cx;
    if (tr.bare_hand.has_value()) {
        const Box bh = *tr.bare_hand;
        bare_cx = (bh[0] + bh[2]) * 0.5;
    }
    const bool left_active = tr.left_glove.has_value() ||
                             (work_mode_now == "debug" && bare_cx.has_value() && *bare_cx < 0.50);
    const bool right_active = tr.right_glove.has_value() ||
                              (work_mode_now == "debug" && bare_cx.has_value() && *bare_cx >= 0.50);
    const bool bare_hand_detected = tr.bare_hand_hysteresis_active && (work_mode_now == "strict");
    const bool glove_compliant = (left_active || right_active) && (!bare_hand_detected || work_mode_now == "debug");
    const bool align_hard_failed =
        tr.target_locked && (tr.tube_align.status == vision::TubeAlignStatus::TUBE_ALIGN_FAIL);
    const bool align_reused_low_conf =
        tr.target_locked && (tr.tube_align.status == vision::TubeAlignStatus::REUSED_LOW_CONF);

    std::vector<std::string> reasons = cal_reasons;
    if (tr.bare_hand_touching_part && work_mode_now == "strict") {
        reasons.push_back("BARE_HAND_VIOLATION");
    } else if (bare_hand_detected) {
        reasons.push_back("BARE_HAND_WARNING_NO_GLOVE");
    }
    if (tr.white_glove_glare_warning) {
        reasons.push_back("WHITE_GLOVE_OVEREXPOSED");
    }
    if (!tr.target_locked) {
        reasons.push_back("TUBE_NOT_PRESENT");
    } else if (align_hard_failed) {
        reasons.push_back("TUBE_ALIGN_FAIL");
    } else if (align_reused_low_conf) {
        reasons.push_back("TUBE_ALIGN_LOW_CONF");
    }
    if (!quality.has_value()) {
        reasons.push_back("LABEL_ROI_QUALITY_UNAVAILABLE");
    } else {
        const QualityMetrics qm = *quality;
        if (qm.laplacian_variance < min_lap) reasons.push_back("LOW_SHARPNESS");
        if (qm.brightness_mean < min_lum) reasons.push_back("LOW_BRIGHTNESS");
        else if (qm.brightness_mean > max_lum) reasons.push_back("HIGH_BRIGHTNESS");
        if (qm.overexposed_fraction > max_glare) reasons.push_back("OVEREXPOSED");
        if (qm.underexposed_fraction > max_underexp) reasons.push_back("UNDEREXPOSED");
    }

    const bool roi_lock_enabled = cfg.is_object() && cfg.value("roi_lock_enabled", false);
    const json workzone_roi_json =
        (cfg.is_object() && cfg.contains("workzone_roi") && cfg["workzone_roi"].is_array() && cfg["workzone_roi"].size() == 4)
            ? cfg["workzone_roi"]
            : json::array({0.04, 0.04, 0.96, 0.96});

    bool label_roi_drift_exceeded = false;
    if (strict_mode && roi_lock_enabled && config_match && tr.target_locked && tr.label_box.has_value()) {
        const Box lb = *tr.label_box;
        const double cal_cx = (rois.label_roi[0] + rois.label_roi[2]) * 0.5;
        const double cal_cy = (rois.label_roi[1] + rois.label_roi[3]) * 0.5;
        const double cur_cx = (lb[0] + lb[2]) * 0.5;
        const double cur_cy = (lb[1] + lb[3]) * 0.5;
        if (std::hypot(cur_cx - cal_cx, cur_cy - cal_cy) > max_label_offset) {
            label_roi_drift_exceeded = true;
            reasons.push_back("LABEL_ROI_DRIFT_EXCEEDED");
        }
    }

    ContactCandidate tracked{};
    bool contact_seen_now = false;
    {
        std::lock_guard<std::mutex> lk(mutex_);
        if (stop_requested_.load() ||
            cycle_generation_ != frame_cycle_gen ||
            work_mode_generation_ != work_mode_gen ||
            work_mode_ != work_mode_now ||
            mirror_generation_ != mirror_gen) {
            return false;
        }
        tracked = contact_tracker_.update(
            ContactCandidate{
                tr.target_locked && tr.contact_active,
                tr.target_locked && tr.contact_active,
                (tr.target_locked && tr.contact_active) ? "hand_contact_candidate" : "none",
                (tr.target_locked && tr.contact_active) ? "dynamic_target_overlap" : "clear",
            },
            tr.target_locked
        );
        contact_seen_now = fsm_.contact_seen() || tracked.hand_contact_candidate;
    }

    const bool quality_ok = quality.has_value() &&
        std::none_of(reasons.begin(), reasons.end(), [](const std::string& r) {
            return r == "LOW_SHARPNESS" || r == "LOW_BRIGHTNESS" ||
                   r == "HIGH_BRIGHTNESS" || r == "OVEREXPOSED" ||
                   r == "UNDEREXPOSED";
        });
    bool view_valid = tr.target_locked && quality_ok && config_match && camera_settings_locked &&
                      !label_roi_drift_exceeded && !tracked.hand_contact_candidate &&
                      !tr.bare_hand_touching_part && !align_hard_failed && !align_reused_low_conf;
    if (tracked.hand_contact_candidate) {
        reasons.push_back("HAND_IN_CONTACT_ROI");
    }

    // Strict fail-closed: on TUBE_ALIGN_FAIL, NEVER silently fall back to unrectified crop classification
    const bool allow_rectified_cls =
        tr.target_locked &&
        !align_hard_failed &&
        (!align_reused_low_conf || !tr.tube_align.rectified_label_bgr.empty());
    const cv::Mat raw_label_crop = crop_norm(frame, eval_box);
    const cv::Mat label_crop_for_cls =
        !tr.tube_align.rectified_label_bgr.empty()
            ? tr.tube_align.rectified_label_bgr
            : raw_label_crop;
    const double label_min_conf = std::clamp(
        threshold_double(thresholds, "label_min_confidence", cached_label_min_conf),
        0.0,
        1.0
    );
    const double label_min_margin = std::clamp(
        threshold_double(thresholds, "label_min_margin", cached_label_min_margin),
        0.0,
        1.0
    );

    ClassificationResult cls{};
    if (allow_rectified_cls) {
        cls = classify_live_label_roi(
            label_crop_for_cls,
            tr.target_locked,
            contact_seen_now,
            tracked.hand_contact_candidate,
            label_min_conf,
            label_min_margin
        );
    }

    std::optional<double> cur_end_asymmetry;
    if (tr.target_locked && tr.tube_box.has_value()) {
        const cv::Mat tube_crop =
            !tr.tube_align.rectified_tube_bgr.empty()
                ? tr.tube_align.rectified_tube_bgr
                : crop_norm(frame, *tr.tube_box);
        if (!tube_crop.empty() && tube_crop.cols >= 12 && tube_crop.rows >= 4) {
            cv::Mat tube_gray;
            cv::cvtColor(tube_crop, tube_gray, cv::COLOR_BGR2GRAY);
            const int tw3 = std::max(1, tube_gray.cols / 3);
            const double left_mean = cv::mean(tube_gray(cv::Rect(0, 0, tw3, tube_gray.rows)))[0];
            const double right_mean = cv::mean(tube_gray(cv::Rect(tube_gray.cols - tw3, 0, tw3, tube_gray.rows)))[0];
            cur_end_asymmetry = (left_mean - right_mean) / 255.0;
        }
    }

    const double fsm_now = std::max(capture_ts, monotonic_seconds());
    std::string queued_event_id;
    bool queued_needs_evidence = false;
    bool hud_bare_violation = false;
    bool hud_alarm_latched = false;
    AutoCaptureDispatch auto_dispatch{};
    HardCaseCallback hc_callback;
    cv::Mat hc_crop;
    std::string hc_label;
    double hc_conf = 0.0;
    std::string hc_reason;
    std::string hc_color = "yellow";
    std::optional<Box> hc_box;
    std::vector<BurstDispatchItem> bursts_to_enqueue;
    bool active_burst_just_started = false;

    pre_trigger_ring_.push_if_due(current_frame_id, capture_ts, frame);

    {
        std::lock_guard<std::mutex> lk(mutex_);
        if (stop_requested_.load() ||
            cycle_generation_ != frame_cycle_gen ||
            work_mode_generation_ != work_mode_gen ||
            work_mode_ != work_mode_now ||
            mirror_generation_ != mirror_gen) {
            return false;
        }

        raw_frame_ = frame;
        raw_frame_label_box_ = (tr.target_locked && tr.label_box.has_value()) ? tr.label_box : std::nullopt;
        camera_online_ = true;
        width_ = w;
        height_ = h;
        fps_ = round_to(measured_fps, 1);
        inference_ms_ = cls.infer_ms;
        denoise_ms_ = round_to(denoise_elapsed_ms, 2);

        auto_dispatch = evaluate_auto_capture_locked(current_frame_id, raw_label_crop);

        const bool is_gray_zone = cls.confidence.has_value() && *cls.confidence >= 0.35 && *cls.confidence <= 0.72;
        if (hard_case_callback_ && tr.target_locked && !raw_label_crop.empty() && quality_ok &&
            (cls.ood_rejected || is_gray_zone) && (capture_ts - last_hardcase_enqueue_mono_) >= 5.0) {
            last_hardcase_enqueue_mono_ = capture_ts;
            hc_callback = hard_case_callback_;
            hc_crop = raw_label_crop.clone();
            hc_label = cls.label_status;
            hc_conf = cls.confidence.value_or(0.0);
            hc_reason = cls.ood_rejected
                            ? (cls.ood_reason.empty() ? std::string("OOD_REJECTED") : cls.ood_reason)
                            : std::string("LOW_CONFIDENCE_GRAY_ZONE");
            hc_color = cls.pipe_color.empty() ? std::string("yellow") : cls.pipe_color;
            hc_box = tr.label_box;
        }

        json optics_snap = camera_optics_to_json(optics_config_);
        optics_snap["auto_calibrating"] = auto_calibrating_;
        optics_snap["calibration_status"] = calibration_status_;

        json frame_meta{
            {"camera_status", "ONLINE"},
            {"online", true},
            {"camera_online", true},
            {"camera_name", camera_name_},
            {"camera_device_id", camera_device_id_},
            {"camera_device_path", camera_device_path_},
            {"camera_vid", camera_vid_},
            {"camera_pid", camera_pid_},
            {"backend", backend_},
            {"camera_width", w},
            {"camera_height", h},
            {"camera_settings_locked", camera_settings_locked},
            {"fps", fps_},
            {"label_status", cls.label_status},
            {"label_confidence", cls.confidence.has_value() ? json(*cls.confidence) : json(nullptr)},
            {"view_valid", view_valid},
            {"view_valid_reasons", reasons},
            {"quality_ok", quality_ok},
            {"laplacian_variance", quality.has_value() ? json(round_to(quality->laplacian_variance, 1)) : json(nullptr)},
            {"brightness", quality.has_value() ? json(round_to(quality->brightness_mean, 1)) : json(nullptr)},
            {"overexposed_fraction", quality.has_value() ? json(round_to(quality->overexposed_fraction, 4)) : json(nullptr)},
            {"underexposed_fraction", quality.has_value() ? json(round_to(quality->underexposed_fraction, 4)) : json(nullptr)},
            {"left_grip_active", left_active},
            {"right_grip_active", right_active},
            {"glove_compliant", glove_compliant},
            {"bare_hand_detected", bare_hand_detected},
            {"tube_align_failed", align_hard_failed},
            {"tube_alignment", tr.tube_align.to_json()},
            {"hand_glove_detector", tr.hand_detector_meta},
            {"ood_rejected", cls.ood_rejected},
            {"ood_reason", (cls.ood_rejected && !cls.ood_reason.empty()) ? json(cls.ood_reason) : json(nullptr)},
            {"ood_energy", cls.ood_energy.has_value() ? json(round_to(*cls.ood_energy, 4)) : json(nullptr)},
            {"ood_mahalanobis", cls.ood_mahalanobis.has_value() ? json(round_to(*cls.ood_mahalanobis, 4)) : json(nullptr)},
            {"label_ood_classifier", label_classifier_.status_json()},
            {"pipe_color", cls.pipe_color},
            {"frame_id", current_frame_id},
            {"capture_monotonic_s", round_to(capture_ts, 3)},
            {"model_version", cls.model_version},
            {"inference_backend", cls.backend_label},
            {"inference_ms", cls.infer_ms},
            {"denoise_ms", denoise_ms_},
            {"denoise_mode", vision::denoise_mode_to_string(denoise_enum)},
            {"show_auxiliary_rois", show_aux_now},
            {"mirror_horizontal", mirror_now},
            {"work_mode", work_mode_now},
            {"hardware_3a", hardware_3a_status_},
            {"camera_optics", std::move(optics_snap)},
            {"tracked_objects", tr.tracked_objects},
            {"tracked_label_box", (tr.target_locked && tr.label_box.has_value()) ? box_to_json(tr.label_box) : json(nullptr)},
            {"config_version", roi_ver},
            {"roi_lock_enabled", roi_lock_enabled},
            {"workzone_roi", workzone_roi_json},
            {"auto_capture", auto_capture_.to_json()},
            {"live_stream_url", "/api/camera/stream"},
            {"live_crop_url", "/api/camera/stream_crop"},
            {"updated_at_utc", utc_now_iso()},
        };

        if (fsm_now >= simulation_override_until_) {
            const std::string prev_fsm = state_.value("fsm_state", std::string("WAIT_PART"));
            bool changed = false;
            std::string active_fsm_state = "WAIT_PART";
            std::string active_outcome = "WAITING";
            std::optional<std::string> active_reason;
            std::optional<std::string> active_cycle_id;

            if (persistence_overflow_fault_ ||
                (cycle_callback_ && pending_transitions_.size() >= max_pending_transitions_)) {
                persistence_overflow_fault_ = true;
                active_fsm_state = "FAULT";
                active_outcome = "FAULT";
                active_reason = "PERSISTENCE_QUEUE_OVERFLOW";
                active_cycle_id = fsm_.cycle_id();
                view_valid = false;
                if (std::find(reasons.begin(), reasons.end(), "PERSISTENCE_QUEUE_OVERFLOW") == reasons.end()) {
                    reasons.push_back("PERSISTENCE_QUEUE_OVERFLOW");
                }
            } else {
                if (tr.bare_hand_violation_triggered && work_mode_now == "strict" && !alarm_latched_) {
                    alarm_latched_ = true;
                    latched_reason_ = "BARE_HAND_VIOLATION";
                    latched_cycle_id_ = fsm_.cycle_id().value_or(generate_live_cycle_id());
                    changed = true;
                }

                if (alarm_latched_) {
                    active_fsm_state = "ALARM";
                    active_outcome = "ALARM";
                    active_reason = latched_reason_.value_or("BARE_HAND_VIOLATION");
                    active_cycle_id = latched_cycle_id_;
                } else if (!tr.target_locked) {
                    if (fsm_.state() == FSMState::PASS) {
                        if (!pass_target_lost_since_.has_value()) {
                            pass_target_lost_since_ = fsm_now;
                        } else if ((fsm_now - *pass_target_lost_since_) >= 0.5) {
                            fsm_ = InspectionFSM(current_live_fsm_config());
                            ++cycle_generation_;
                            pass_target_lost_since_.reset();
                            active_cycle_tube_center_.reset();
                            active_cycle_pipe_color_.clear();
                            active_cycle_end_asymmetry_.reset();
                            last_emitted_dedup_key_.clear();
                            changed = true;
                        }
                    } else if (fsm_.state() == FSMState::ALARM) {
                        if (work_mode_now == "strict") {
                            alarm_latched_ = true;
                            latched_reason_ = fsm_.result_reason().value_or("LABEL_STILL_COMPLETE_AFTER_RELEASE");
                            latched_cycle_id_ = fsm_.cycle_id();
                            changed = true;
                        } else {
                            fsm_ = InspectionFSM(current_live_fsm_config());
                            active_cycle_tube_center_.reset();
                            active_cycle_pipe_color_.clear();
                            active_cycle_end_asymmetry_.reset();
                            ++cycle_generation_;
                            changed = true;
                        }
                    } else if (fsm_.state() != FSMState::WAIT_PART) {
                        fsm_ = InspectionFSM(current_live_fsm_config());
                        active_cycle_tube_center_.reset();
                        active_cycle_pipe_color_.clear();
                        active_cycle_end_asymmetry_.reset();
                        ++cycle_generation_;
                    }

                    if (alarm_latched_) {
                        active_fsm_state = "ALARM";
                        active_outcome = "ALARM";
                        active_reason = latched_reason_;
                        active_cycle_id = latched_cycle_id_;
                    } else if (fsm_.state() == FSMState::PASS) {
                        active_fsm_state = "PASS";
                        active_outcome = "PASS";
                        active_reason = fsm_.result_reason();
                        active_cycle_id = fsm_.cycle_id();
                    } else {
                        active_fsm_state = "WAIT_PART";
                        active_outcome = "WAITING";
                        active_reason = bare_hand_detected ? "BARE_HAND_WARNING_NO_GLOVE" : "WAITING_FOR_PART";
                        active_cycle_id.reset();
                    }
                } else {
                    pass_target_lost_since_.reset();
                    if (fsm_.state() == FSMState::WAIT_PART) {
                        active_cycle_tube_center_.reset();
                        active_cycle_pipe_color_.clear();
                        active_cycle_end_asymmetry_.reset();
                        FSMEvent nc{};
                        nc.kind = "new_cycle";
                        nc.cycle_id = generate_live_cycle_id();
                        nc.capture_monotonic_s = capture_ts;
                        nc.pipe_color = (cls.pipe_color != "unknown") ? cls.pipe_color : "yellow";
                        nc.operator_anon_id = evidence_policy_.operator_id;
                        fsm_.process(nc, fsm_now);
                    }

                    std::optional<std::pair<double, double>> cur_tube_center;
                    if (tr.tube_box.has_value()) {
                        const Box tb = *tr.tube_box;
                        cur_tube_center = std::make_pair((tb[0] + tb[2]) * 0.5, (tb[1] + tb[3]) * 0.5);
                    }
                    const FSMState pre_obs_state = fsm_.state();
                    const bool in_swap_watch =
                        (pre_obs_state == FSMState::INSPECTING ||
                         pre_obs_state == FSMState::PROCESSING ||
                         pre_obs_state == FSMState::VERIFY_C_ABSENT);

                    bool swap_suspected = false;
                    if (work_mode_now == "strict" && in_swap_watch) {
                        if ((active_cycle_pipe_color_ == "yellow" || active_cycle_pipe_color_ == "blue") &&
                            (cls.pipe_color == "yellow" || cls.pipe_color == "blue") &&
                            cls.pipe_color != active_cycle_pipe_color_) {
                            swap_suspected = true;
                        }
                        if (active_cycle_tube_center_.has_value() && cur_tube_center.has_value()) {
                            const auto prev_center = *active_cycle_tube_center_;
                            const auto next_center = *cur_tube_center;
                            const double jump = std::hypot(
                                next_center.first - prev_center.first,
                                next_center.second - prev_center.second
                            );
                            if (jump > 0.25) {
                                swap_suspected = true;
                            }
                        }
                        if (active_cycle_end_asymmetry_.has_value() && cur_end_asymmetry.has_value()) {
                            const double prev_asym = *active_cycle_end_asymmetry_;
                            const double cur_asym = *cur_end_asymmetry;
                            if (std::abs(prev_asym) >= 0.12 &&
                                (prev_asym * cur_asym) < 0.0 &&
                                std::abs(cur_asym - prev_asym) >= 0.24) {
                                swap_suspected = true;
                            }
                        }
                    }

                    if (swap_suspected) {
                        alarm_latched_ = true;
                        latched_reason_ = "TUBE_SWAP_SUSPECTED";
                        latched_cycle_id_ = fsm_.cycle_id().value_or(generate_live_cycle_id());
                        active_fsm_state = "ALARM";
                        active_outcome = "ALARM";
                        active_reason = latched_reason_;
                        active_cycle_id = latched_cycle_id_;
                        changed = (prev_fsm != "ALARM");
                    } else {
                        FSMEvent obs_ev{};
                        obs_ev.kind = "observation";
                        obs_ev.cycle_id = fsm_.cycle_id();
                        obs_ev.capture_monotonic_s = capture_ts;
                        obs_ev.frame_id = current_frame_id;
                        obs_ev.label_class = cls.label_status;
                        obs_ev.view_valid = view_valid;
                        obs_ev.quality_ok = quality_ok;
                        obs_ev.camera_healthy = true;
                        obs_ev.camera_settings_locked = camera_settings_locked;
                        obs_ev.config_match = config_match;
                        obs_ev.tube_present = tr.target_locked;
                        obs_ev.label_window_present = tr.target_locked;
                        obs_ev.label_roi_clear = !tracked.hand_contact_candidate;
                        obs_ev.hand_occluded = tracked.hand_contact_candidate;
                        obs_ev.hand_contact_candidate = tracked.hand_contact_candidate;
                        obs_ev.hand_detection_valid = glove_compliant;
                        obs_ev.hand_in_contact_roi = tracked.hand_contact_candidate;
                        obs_ev.hand_in_label_contact_roi = tracked.hand_contact_candidate;
                        obs_ev.hand_in_left_grip_zone = tracked.hand_contact_candidate ? false : left_active;
                        obs_ev.hand_in_right_grip_zone = tracked.hand_contact_candidate ? false : right_active;
                        obs_ev.ood_rejected = cls.ood_rejected;
                        obs_ev.ood_energy = cls.ood_energy;
                        obs_ev.ood_mahalanobis = cls.ood_mahalanobis;
                        if (!cls.ood_reason.empty()) {
                            obs_ev.ood_reason = cls.ood_reason;
                        }
                        obs_ev.pipe_color = cls.pipe_color;
                        if (align_hard_failed) {
                            obs_ev.reason = "TUBE_ALIGN_FAIL";
                        } else if (align_reused_low_conf) {
                            obs_ev.reason = "TUBE_ALIGN_LOW_CONF";
                        }
                        obs_ev.operator_anon_id = evidence_policy_.operator_id;
                        fsm_.process(obs_ev, fsm_now);

                        if (fsm_.state() == FSMState::READY) {
                            FSMEvent si{};
                            si.kind = "start_inspection";
                            si.capture_monotonic_s = capture_ts;
                            si.frame_id = current_frame_id;
                            fsm_.process(si, fsm_now);
                        }
                        if (fsm_.state() == FSMState::ALARM) {
                            if (work_mode_now == "strict") {
                                alarm_latched_ = true;
                                latched_reason_ = fsm_.result_reason();
                                latched_cycle_id_ = fsm_.cycle_id();
                            }
                        } else if (fsm_.state() == FSMState::INSPECTING ||
                                   fsm_.state() == FSMState::PROCESSING ||
                                   fsm_.state() == FSMState::VERIFY_C_ABSENT) {
                            if (cur_tube_center.has_value()) {
                                active_cycle_tube_center_ = cur_tube_center;
                            }
                            if (cls.pipe_color == "yellow" || cls.pipe_color == "blue") {
                                active_cycle_pipe_color_ = cls.pipe_color;
                            }
                            if (!active_cycle_end_asymmetry_.has_value() &&
                                cur_end_asymmetry.has_value() &&
                                std::abs(*cur_end_asymmetry) >= 0.12) {
                                active_cycle_end_asymmetry_ = cur_end_asymmetry;
                            }
                        }

                        active_fsm_state = fsm_.state_str();
                        active_outcome = fsm_.outcome();
                        active_reason = fsm_.result_reason();
                        if (cls.ood_rejected &&
                            active_fsm_state != "ALARM" &&
                            active_outcome != "ALARM") {
                            active_reason = std::string("OOD_GATE_HOLD");
                            if (std::find(reasons.begin(), reasons.end(), "OOD_GATE_HOLD") == reasons.end()) {
                                reasons.push_back("OOD_GATE_HOLD");
                            }
                        }
                        active_cycle_id = fsm_.cycle_id();
                        changed = (prev_fsm != active_fsm_state);
                    }
                }
            }

            const auto zh = explain_reason_zh(active_reason, active_outcome);
            for (auto it = frame_meta.begin(); it != frame_meta.end(); ++it) {
                state_[it.key()] = it.value();
            }
            state_["view_valid"] = view_valid;
            state_["view_valid_reasons"] = reasons;
            state_["bare_hand_violation"] = tr.bare_hand_violation_triggered ||
                                             (latched_reason_.value_or("") == "BARE_HAND_VIOLATION");
            state_["alarm_latched"] = alarm_latched_;
            if (alarm_latched_ && latched_reason_.value_or("") == "STATE_OOD_UNKNOWN") {
                state_["ood_rejected"] = true;
                if (!state_.contains("ood_reason") || state_["ood_reason"].is_null()) {
                    state_["ood_reason"] = cls.ood_reason.empty() ? "STATE_OOD_UNKNOWN" : cls.ood_reason;
                }
            }
            state_["ood_streak"] = fsm_.ood_streak();
            state_["label_contact_active"] = tracked.hand_contact_candidate;
            state_["hand_contact_candidate"] = tracked.hand_contact_candidate;
            state_["fsm_state"] = active_fsm_state;
            state_["outcome"] = active_outcome;
            state_["result_reason"] = active_reason.has_value() ? json(*active_reason) : json(nullptr);
            state_["operator_message"] = zh.operator_message;
            state_["engineer_message"] = zh.engineer_message;
            state_["c_timer_ms"] = fsm_.c_timer_ms();
            state_["c_absent_duration_ms"] = fsm_.config().c_absent_duration_ms;
            state_["cycle_id"] = active_cycle_id.has_value() ? json(*active_cycle_id) : json(nullptr);
            raw_frame_state_ = state_;

            record_transition_and_burst_locked(
                frame,
                current_frame_id,
                capture_ts,
                fsm_now,
                changed,
                prev_fsm,
                active_fsm_state,
                active_outcome,
                active_reason,
                active_cycle_id,
                queued_event_id,
                queued_needs_evidence,
                active_burst_just_started,
                bursts_to_enqueue
            );
        } else {
            raw_frame_state_ = state_;
            for (auto it = frame_meta.begin(); it != frame_meta.end(); ++it) {
                raw_frame_state_[it.key()] = it.value();
            }
        }

        advance_active_burst_locked(
            frame,
            current_frame_id,
            capture_ts,
            active_burst_just_started,
            bursts_to_enqueue
        );

        hud_bare_violation = tr.bare_hand_violation_triggered ||
                             (latched_reason_.value_or("") == "BARE_HAND_VIOLATION");
        hud_alarm_latched = alarm_latched_;
    }

    publish_hud_and_flush_outputs(
        frame,
        rois,
        tr,
        cls,
        tracked,
        raw_label_crop,
        eval_box,
        view_valid,
        hud_bare_violation,
        hud_alarm_latched,
        work_mode_now,
        show_aux_now,
        queued_event_id,
        queued_needs_evidence,
        bursts_to_enqueue,
        auto_dispatch
    );
    if (hc_callback && !hc_crop.empty()) {
        hc_callback(hc_crop, hc_label, hc_conf, hc_reason, hc_color, hc_box);
    }
    return true;
}

}  // namespace igbt

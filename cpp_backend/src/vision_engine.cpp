#include <igbt/vision_engine.hpp>
#include "vision/vision_internal.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <ctime>
#include <iomanip>
#include <sstream>
#include <unordered_set>
#include <utility>

namespace igbt {

namespace vision_internal {

double round_to(double v, int decimals) {
    const double scale = std::pow(10.0, decimals);
    return std::round(v * scale) / scale;
}

json box_to_json(const std::optional<Box>& b) {
    if (!b.has_value()) {
        return nullptr;
    }
    const Box& box = *b;
    return json::array({box[0], box[1], box[2], box[3]});
}

FSMConfig live_fsm_config(int ood_alarm_frames) {
    FSMConfig cfg{};
    cfg.initial_complete_ms = 350;
    cfg.stable_state_ms = 400;
    cfg.min_stable_frames = 5;
    cfg.c_absent_duration_ms = 400;
    cfg.max_frame_gap_ms = 220;
    cfg.max_capture_age_ms = 600;
    cfg.hand_leave_stable_ms = 250;
    cfg.ood_alarm_frames = std::max(1, ood_alarm_frames);
    cfg.unknown_alarm_frames = 3;
    cfg.initial_non_complete_frames = 3;
    return cfg;
}

}  // namespace vision_internal

FSMConfig LiveCameraEngine::current_live_fsm_config() const {
    FSMConfig cfg = vision_internal::live_fsm_config(
        label_classifier_.gate_config().alarm_streak_threshold
    );
    cfg.c_absent_duration_ms = std::clamp(configured_c_absent_ms_, 0, 5000);
    cfg.stable_state_ms = std::clamp(configured_stable_state_ms_, 0, 10000);
    cfg.min_stable_frames = std::clamp(configured_min_stable_frames_, 1, 100);
    return cfg;
}

LiveCameraEngine::LiveCameraEngine(
    int device_index,
    ConfigLoader config_loader,
    CycleCallback cycle_callback
)
    : device_index_(device_index),
      config_loader_(std::move(config_loader)),
      cached_config_(json::object()),
      cycle_callback_(std::move(cycle_callback)),
      camera_device_id_("CAM_STATION_01"),
      fsm_(vision_internal::live_fsm_config()),
      contact_tracker_(2, 2) {
    network_identity_ = evidence::resolve_network_identity(evidence_policy_);
    const auto zh = explain_reason_zh(std::string("WAITING_FOR_PART"), "WAITING");
    state_ = json{
        {"mode", "shadow"},
        {"interlock_output_enabled", false},
        {"camera_status", "NOT_CONNECTED"},
        {"online", false},
        {"camera_online", false},
        {"camera_name", camera_name_},
        {"camera_device_id", camera_device_id_},
        {"camera_device_path", camera_device_path_},
        {"camera_vid", camera_vid_},
        {"camera_pid", camera_pid_},
        {"backend", backend_},
        {"camera_width", width_},
        {"camera_height", height_},
        {"camera_settings_locked", true},
        {"fps", 0.0},
        {"label_status", "unknown"},
        {"label_confidence", nullptr},
        {"view_valid", false},
        {"view_valid_reasons", json::array({"CAMERA_INITIALIZING"})},
        {"quality_ok", false},
        {"laplacian_variance", nullptr},
        {"brightness", nullptr},
        {"overexposed_fraction", nullptr},
        {"underexposed_fraction", nullptr},
        {"left_grip_active", false},
        {"right_grip_active", false},
        {"glove_compliant", false},
        {"bare_hand_detected", false},
        {"bare_hand_violation", false},
        {"tube_align_failed", false},
        {"tube_alignment", tube_aligner_.last_status_json()},
        {"hand_glove_detector", hand_glove_detector_.status_json()},
        {"ood_rejected", false},
        {"ood_reason", nullptr},
        {"ood_energy", nullptr},
        {"ood_mahalanobis", nullptr},
        {"ood_streak", 0},
        {"label_ood_classifier", label_classifier_.status_json()},
        {"alarm_latched", false},
        {"label_contact_active", false},
        {"hand_contact_candidate", false},
        {"contact_evidence_type", "2d_visual_proximity_proxy"},
        {"proves_physical_contact", false},
        {"fsm_state", "WAIT_PART"},
        {"outcome", "WAITING"},
        {"result_reason", "WAITING_FOR_PART"},
        {"operator_message", zh.operator_message},
        {"engineer_message", zh.engineer_message},
        {"c_timer_ms", 0},
        {"c_absent_duration_ms", 400},
        {"cycle_id", nullptr},
        {"pipe_color", nullptr},
        {"operator_anon_id", evidence_policy_.operator_id},
        {"station_identity", json{
            {"line_name", evidence_policy_.line_name},
            {"station_id", evidence_policy_.station_id},
            {"operator_id", evidence_policy_.operator_id},
            {"resolved_ip", network_identity_.resolved_ip},
            {"resolved_mac", network_identity_.resolved_mac},
            {"resolved_adapter_name", network_identity_.resolved_adapter_name},
            {"bound_adapter_mac", evidence_policy_.bound_adapter_mac},
            {"enforce_fixed_ip", network_identity_.enforce_fixed_ip},
            {"expected_fixed_ip", network_identity_.expected_fixed_ip},
            {"ip_drift_detected", network_identity_.ip_drift_detected},
            {"active_lot_id", nullptr}
        }},
        {"evidence_policy", evidence::evidence_policy_to_json(evidence_policy_)},
        {"frame_id", 0},
        {"capture_monotonic_s", 0.0},
        {"model_version", kHeuristicModelVersion},
        {"inference_backend", kHeuristicBackendLabel},
        {"inference_ms", 0.0},
        {"show_auxiliary_rois", false},
        {"mirror_horizontal", true},
        {"work_mode", "strict"},
        {"hardware_3a", hardware_3a_status_},
        {"camera_optics", camera_optics_to_json(optics_config_)},
        {"camera_usb_diagnostics", camera_usb_diagnostics_},
        {"tracked_objects", json::array()},
        {"tracked_label_box", nullptr},
        {"config_version", "ROI_V001"},
        {"auto_capture", auto_capture_.to_json()},
        {"live_stream_url", "/api/camera/stream"},
        {"live_crop_url", "/api/camera/stream_crop"},
        {"updated_at_utc", utc_now_iso()},
    };
}

LiveCameraEngine::~LiveCameraEngine() {
    stop(3000);
    async_evidence_writer_.stop_and_drain();
}

std::string LiveCameraEngine::generate_live_cycle_id() {
    static std::atomic<uint64_t> seq{0};
    const uint64_t n = ++seq;
    using namespace std::chrono;
    const auto now = system_clock::now();
    std::time_t tt = system_clock::to_time_t(now);
    std::tm gmt{};
    gmtime_s(&gmt, &tt);
    std::string rand_hex = random_token_hex(4);
    std::transform(rand_hex.begin(), rand_hex.end(), rand_hex.begin(), [](unsigned char c) {
        return static_cast<char>(std::toupper(c));
    });
    std::ostringstream oss;
    oss << "LIVE_" << std::put_time(&gmt, "%Y%m%d_%H%M%S") << "_"
        << std::setw(4) << std::setfill('0') << (n % 10000) << "_" << rand_hex;
    return oss.str();
}

bool LiveCameraEngine::is_online() const {
    std::lock_guard<std::mutex> lk(mutex_);
    return camera_online_;
}

void LiveCameraEngine::set_cycle_callback(CycleCallback cb) {
    std::lock_guard<std::mutex> lk(mutex_);
    cycle_callback_ = std::move(cb);
}

void LiveCameraEngine::set_config_loader(ConfigLoader loader) {
    std::lock_guard<std::mutex> lk(mutex_);
    config_loader_ = std::move(loader);
}

void LiveCameraEngine::update_config(const json& cfg) {
    std::lock_guard<std::mutex> lk(mutex_);
    if (!cfg.is_object()) {
        return;
    }
    cached_config_ = cfg;
    if (cfg.contains("camera_device_id") && cfg["camera_device_id"].is_string()) {
        const std::string cid = cfg["camera_device_id"].get<std::string>();
        if (!cid.empty()) {
            camera_device_id_ = cid;
            state_["camera_device_id"] = cid;
        }
    }
    if (cfg.contains("camera_width") && cfg["camera_width"].is_number_integer()) {
        const int cw = cfg["camera_width"].get<int>();
        if (cw >= 320 && cw <= 3840) {
            requested_width_ = cw;
        }
    }
    if (cfg.contains("camera_height") && cfg["camera_height"].is_number_integer()) {
        const int ch = cfg["camera_height"].get<int>();
        if (ch >= 240 && ch <= 2160) {
            requested_height_ = ch;
        }
    }
    if (cfg.contains("roi_config_version") && cfg["roi_config_version"].is_string()) {
        state_["config_version"] = cfg["roi_config_version"].get<std::string>();
    }
    if (cfg.contains("workzone_roi") && cfg["workzone_roi"].is_array() && cfg["workzone_roi"].size() == 4) {
        const auto& wz = cfg["workzone_roi"];
        if (wz[0].is_number() && !wz[0].is_boolean() &&
            wz[1].is_number() && !wz[1].is_boolean() &&
            wz[2].is_number() && !wz[2].is_boolean() &&
            wz[3].is_number() && !wz[3].is_boolean()) {
            const Box parsed_wz{
                wz[0].get<double>(),
                wz[1].get<double>(),
                wz[2].get<double>(),
                wz[3].get<double>()
            };
            if (valid_box(parsed_wz)) {
                configured_workzone_roi_ = parsed_wz;
            }
        }
    }
    if (cfg.contains("thresholds") && cfg["thresholds"].is_object()) {
        const auto& thr = cfg["thresholds"];
        if (thr.contains("c_absent_duration_ms") && thr["c_absent_duration_ms"].is_number() &&
            !thr["c_absent_duration_ms"].is_boolean()) {
            const int c_ms = std::clamp(
                static_cast<int>(std::llround(thr["c_absent_duration_ms"].get<double>())),
                0,
                5000
            );
            configured_c_absent_ms_ = c_ms;
            fsm_.set_c_absent_duration_ms(c_ms);
            state_["c_absent_duration_ms"] = fsm_.config().c_absent_duration_ms;
        }
        if (thr.contains("stable_state_ms") && thr["stable_state_ms"].is_number() &&
            !thr["stable_state_ms"].is_boolean()) {
            const int st_ms = std::clamp(
                static_cast<int>(std::llround(thr["stable_state_ms"].get<double>())),
                0,
                10000
            );
            configured_stable_state_ms_ = st_ms;
            fsm_.set_stable_state_ms(st_ms);
        }
        if (thr.contains("min_stable_frames") && thr["min_stable_frames"].is_number() &&
            !thr["min_stable_frames"].is_boolean()) {
            const int min_f = std::clamp(
                static_cast<int>(std::llround(thr["min_stable_frames"].get<double>())),
                1,
                100
            );
            configured_min_stable_frames_ = min_f;
            fsm_.set_min_stable_frames(min_f);
        }
        if (thr.contains("label_min_confidence") && thr["label_min_confidence"].is_number() &&
            !thr["label_min_confidence"].is_boolean()) {
            const double v = thr["label_min_confidence"].get<double>();
            if (std::isfinite(v)) {
                configured_label_min_conf_ = std::clamp(v, 0.0, 1.0);
            }
        }
        if (thr.contains("label_min_margin") && thr["label_min_margin"].is_number() &&
            !thr["label_min_margin"].is_boolean()) {
            const double v = thr["label_min_margin"].get<double>();
            if (std::isfinite(v)) {
                configured_label_min_margin_ = std::clamp(v, 0.0, 1.0);
            }
        }
    }
}

bool LiveCameraEngine::set_mirror_horizontal(bool mirror) {
    std::lock_guard<std::mutex> lk(mutex_);
    const bool changed = (mirror != mirror_horizontal_);
    mirror_horizontal_ = mirror;
    if (changed) {
        ++mirror_generation_;
        pending_tracker_reset_ = true;
    }
    if (!camera_online_) {
        state_["mirror_horizontal"] = mirror;
    }
    return mirror_horizontal_;
}

bool LiveCameraEngine::get_mirror_horizontal() const {
    std::lock_guard<std::mutex> lk(mutex_);
    return mirror_horizontal_;
}

std::string LiveCameraEngine::set_work_mode(const std::string& mode) {
    const std::string normalized = (mode == "strict") ? "strict" : "debug";
    std::lock_guard<std::mutex> lk(mutex_);
    const std::string prev_mode = work_mode_;
    work_mode_ = normalized;
    ++work_mode_generation_;
    state_["work_mode"] = normalized;

    if (normalized == "debug") {
        const bool was_alarm = alarm_latched_ || (fsm_.state() == FSMState::ALARM);
        alarm_latched_ = false;
        latched_reason_.reset();
        latched_cycle_id_.reset();
        bare_hand_violation_streak_ = 0;
        hand_glove_detector_.reset_state();
        state_["alarm_latched"] = false;
        state_["bare_hand_violation"] = false;
        if (was_alarm) {
            fsm_ = InspectionFSM(current_live_fsm_config());
            contact_tracker_.reset();
            tube_aligner_.reset();
            pass_target_lost_since_.reset();
            active_cycle_tube_center_.reset();
            active_cycle_pipe_color_.clear();
            active_cycle_end_asymmetry_.reset();
            last_emitted_dedup_key_.clear();
            ++cycle_generation_;
            pending_tracker_reset_ = true;
            const auto zh = explain_reason_zh(std::string("WAITING_FOR_PART"), "WAITING");
            state_["fsm_state"] = "WAIT_PART";
            state_["outcome"] = "WAITING";
            state_["result_reason"] = "WAITING_FOR_PART";
            state_["operator_message"] = zh.operator_message;
            state_["engineer_message"] = zh.engineer_message;
            state_["cycle_id"] = nullptr;
            state_["c_timer_ms"] = 0;
            state_["c_absent_duration_ms"] = fsm_.config().c_absent_duration_ms;
            state_["tube_align_failed"] = false;
            state_["tube_alignment"] = tube_aligner_.last_status_json();
            state_["hand_glove_detector"] = hand_glove_detector_.status_json();
            state_["ood_rejected"] = false;
            state_["ood_reason"] = nullptr;
            state_["ood_energy"] = nullptr;
            state_["ood_mahalanobis"] = nullptr;
            state_["ood_streak"] = 0;
            state_["updated_at_utc"] = utc_now_iso();
        }
    } else if (prev_mode != "strict") {
        // Clear debug-earned PASS or partial debug cycle while preserving active ALARM latch
        if (!alarm_latched_ && fsm_.state() != FSMState::ALARM) {
            fsm_ = InspectionFSM(current_live_fsm_config());
            contact_tracker_.reset();
            tube_aligner_.reset();
            hand_glove_detector_.reset_state();
            pass_target_lost_since_.reset();
            active_cycle_tube_center_.reset();
            active_cycle_pipe_color_.clear();
            active_cycle_end_asymmetry_.reset();
            bare_hand_violation_streak_ = 0;
            ++cycle_generation_;
            pending_tracker_reset_ = true;
            const auto zh = explain_reason_zh(std::string("STRICT_MODE_REVERIFY_REQUIRED"), "WAITING");
            state_["fsm_state"] = "WAIT_PART";
            state_["outcome"] = "WAITING";
            state_["result_reason"] = "STRICT_MODE_REVERIFY_REQUIRED";
            state_["operator_message"] = zh.operator_message;
            state_["engineer_message"] = zh.engineer_message;
            state_["cycle_id"] = nullptr;
            state_["c_timer_ms"] = 0;
            state_["c_absent_duration_ms"] = fsm_.config().c_absent_duration_ms;
            state_["view_valid"] = false;
        }
    }
    return normalized;
}

std::string LiveCameraEngine::get_work_mode() const {
    std::lock_guard<std::mutex> lk(mutex_);
    return work_mode_;
}

bool LiveCameraEngine::set_show_auxiliary_rois(bool show) {
    std::lock_guard<std::mutex> lk(mutex_);
    show_auxiliary_rois_ = show;
    state_["show_auxiliary_rois"] = show;
    return show_auxiliary_rois_;
}

bool LiveCameraEngine::get_show_auxiliary_rois() const {
    std::lock_guard<std::mutex> lk(mutex_);
    return show_auxiliary_rois_;
}

json LiveCameraEngine::trigger_new_cycle(const std::string& pipe_color) {
    const double now = monotonic_seconds();
    std::lock_guard<std::mutex> lk(mutex_);
    simulation_override_until_ = 0.0;
    alarm_latched_ = false;
    latched_reason_.reset();
    latched_cycle_id_.reset();
    pass_target_lost_since_.reset();
    active_cycle_tube_center_.reset();
    active_cycle_pipe_color_.clear();
    active_cycle_end_asymmetry_.reset();
    bare_hand_violation_streak_ = 0;
    pending_tracker_reset_ = true;
    ++cycle_generation_;
    last_emitted_dedup_key_.clear();
    contact_tracker_.reset();
    fsm_ = InspectionFSM(current_live_fsm_config());

    const std::string cid = generate_live_cycle_id();
    FSMEvent ev{};
    ev.kind = "new_cycle";
    ev.cycle_id = cid;
    ev.capture_monotonic_s = now;
    ev.pipe_color = pipe_color;
    ev.operator_anon_id = evidence_policy_.operator_id;
    fsm_.process(ev, now);

    const auto zh = explain_reason_zh(std::string("AUTHORIZED_RESET"), "WAITING");
    state_["cycle_id"] = cid;
    state_["pipe_color"] = pipe_color;
    state_["operator_anon_id"] = evidence_policy_.operator_id;
    state_["fsm_state"] = fsm_.state_str();
    state_["outcome"] = fsm_.outcome();
    state_["result_reason"] = "AUTHORIZED_RESET";
    state_["operator_message"] = zh.operator_message;
    state_["engineer_message"] = zh.engineer_message;
    state_["alarm_latched"] = false;
    state_["bare_hand_violation"] = false;
    state_["c_timer_ms"] = 0;
    state_["c_absent_duration_ms"] = fsm_.config().c_absent_duration_ms;
    state_["tube_align_failed"] = false;
    tube_aligner_.reset();
    hand_glove_detector_.reset_state();
    state_["tube_alignment"] = tube_aligner_.last_status_json();
    state_["hand_glove_detector"] = hand_glove_detector_.status_json();
    state_["ood_rejected"] = false;
    state_["ood_reason"] = nullptr;
    state_["ood_energy"] = nullptr;
    state_["ood_mahalanobis"] = nullptr;
    state_["ood_streak"] = 0;
    state_["label_ood_classifier"] = label_classifier_.status_json();
    state_["updated_at_utc"] = utc_now_iso();
    return state_;
}

void LiveCameraEngine::pause_for_simulation(double seconds) {
    std::lock_guard<std::mutex> lk(mutex_);
    simulation_override_until_ = monotonic_seconds() + std::max(0.0, seconds);
}

json LiveCameraEngine::resume_live() {
    std::lock_guard<std::mutex> lk(mutex_);
    simulation_override_until_ = 0.0;
    pending_tracker_reset_ = true;
    return state_;
}

SimulationRunResult LiveCameraEngine::run_simulation_scenario(
    const std::string& scenario,
    const std::filesystem::path& assets_dir
) {
    if (is_online()) {
        pause_for_simulation(8.0);
    }
    return igbt::run_simulation_scenario(scenario, assets_dir);
}

std::size_t LiveCameraEngine::discard_pending_transitions(const std::vector<std::string>& cycle_ids) {
    std::lock_guard<std::mutex> lk(mutex_);
    const std::size_t before = pending_transitions_.size();
    if (cycle_ids.empty()) {
        pending_transitions_.clear();
        last_evidence_emit_by_cycle_.clear();
    } else {
        const std::unordered_set<std::string> targets(cycle_ids.begin(), cycle_ids.end());
        std::deque<PendingTransition> kept;
        for (auto& item : pending_transitions_) {
            const std::string cid = item.snapshot.value("cycle_id", std::string(""));
            if (targets.find(cid) == targets.end()) {
                kept.push_back(std::move(item));
            }
        }
        pending_transitions_ = std::move(kept);
        for (const auto& cid : targets) {
            last_evidence_emit_by_cycle_.erase(cid);
        }
    }
    if (pending_transitions_.size() < max_pending_transitions_) {
        persistence_overflow_fault_ = false;
    }
    return before - pending_transitions_.size();
}

}  // namespace igbt

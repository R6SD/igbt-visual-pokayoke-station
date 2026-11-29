#include <igbt/vision_engine.hpp>
#include "vision_internal.hpp"

#include <algorithm>
#include <stdexcept>

namespace igbt {

using vision_internal::box_to_json;

json LiveCameraEngine::load_mlp_model(
    const std::filesystem::path& xml_path,
    const std::string& model_version,
    const std::string& expected_sha256,
    const std::filesystem::path& calibration_path
) {
    std::string err;
    if (!label_classifier_.load_mlp(xml_path, model_version, expected_sha256, calibration_path, err)) {
        if (err.find("SHA256") != std::string::npos || err.find("sha256") != std::string::npos) {
            throw std::invalid_argument(err);
        }
        throw std::runtime_error(err.empty() ? "MODEL_ARTIFACT_LOAD_FAILED" : err);
    }

    const std::string utf8_path = path_to_utf8(xml_path);
    const std::string actual_sha = label_classifier_.active_model_sha256();
    const std::string backend_lbl = "OpenCV ANN_MLP (" + model_version + ")";
    const json ood_st = label_classifier_.status_json();
    {
        std::lock_guard<std::mutex> lk(mutex_);
        state_["model_version"] = model_version;
        state_["inference_backend"] = backend_lbl;
        state_["label_ood_classifier"] = ood_st;
        raw_frame_state_["model_version"] = model_version;
        raw_frame_state_["inference_backend"] = backend_lbl;
        raw_frame_state_["label_ood_classifier"] = ood_st;
    }

    return json{
        {"model_version", model_version},
        {"artifact_format", "opencv_mlp"},
        {"model_path", utf8_path},
        {"onnx_path", utf8_path},
        {"input_size", kDefaultInputSize},
        {"sha256", actual_sha},
        {"label_ood_classifier", ood_st},
    };
}

json LiveCameraEngine::load_onnx_model(
    const std::filesystem::path& onnx_path,
    const std::string& model_version,
    const std::string& expected_sha256,
    int input_size,
    int input_height,
    const std::filesystem::path& calibration_path
) {
    const int safe_w = std::clamp(input_size, 32, 1024);
    const int safe_h = std::clamp(input_height > 0 ? input_height : safe_w, 32, 1024);
    std::string err;
    if (!label_classifier_.load_onnx(
            onnx_path, model_version, expected_sha256, safe_w, safe_h, calibration_path, err)) {
        if (err.find("SHA256") != std::string::npos || err.find("sha256") != std::string::npos) {
            throw std::invalid_argument(err);
        }
        throw std::runtime_error(err.empty() ? "MODEL_ARTIFACT_LOAD_FAILED" : err);
    }

    const std::string utf8_path = path_to_utf8(onnx_path);
    const std::string actual_sha = label_classifier_.active_model_sha256();
    const std::string backend_lbl = "OpenCV DNN ONNX (" + model_version + ")";
    const json ood_st = label_classifier_.status_json();
    {
        std::lock_guard<std::mutex> lk(mutex_);
        state_["model_version"] = model_version;
        state_["inference_backend"] = backend_lbl;
        state_["label_ood_classifier"] = ood_st;
        raw_frame_state_["model_version"] = model_version;
        raw_frame_state_["inference_backend"] = backend_lbl;
        raw_frame_state_["label_ood_classifier"] = ood_st;
    }

    return json{
        {"model_version", model_version},
        {"artifact_format", "onnx"},
        {"model_path", utf8_path},
        {"onnx_path", utf8_path},
        {"input_size", safe_w},
        {"input_width", safe_w},
        {"input_height", safe_h},
        {"dual_output_available", label_classifier_.dual_output_available()},
        {"sha256", actual_sha},
        {"label_ood_classifier", ood_st},
    };
}

void LiveCameraEngine::clear_loaded_model() {
    label_classifier_.clear_model();
    const json ood_st = label_classifier_.status_json();
    std::lock_guard<std::mutex> lk(mutex_);
    state_["model_version"] = kHeuristicModelVersion;
    state_["inference_backend"] = kHeuristicBackendLabel;
    state_["label_ood_classifier"] = ood_st;
    raw_frame_state_["model_version"] = kHeuristicModelVersion;
    raw_frame_state_["inference_backend"] = kHeuristicBackendLabel;
    raw_frame_state_["label_ood_classifier"] = ood_st;
}

json LiveCameraEngine::load_ood_calibration(const vision::OodCalibration& cal) {
    std::string err;
    if (!label_classifier_.load_calibration(cal, err)) {
        if (err.find("SHA256") != std::string::npos) {
            throw std::invalid_argument(err);
        }
        throw std::runtime_error(err.empty() ? "OOD_CALIBRATION_LOAD_FAILED" : err);
    }
    const json st = label_classifier_.status_json();
    std::lock_guard<std::mutex> lk(mutex_);
    state_["label_ood_classifier"] = st;
    raw_frame_state_["label_ood_classifier"] = st;
    return st;
}

json LiveCameraEngine::load_ood_calibration_file(const std::filesystem::path& path) {
    std::string err;
    if (!label_classifier_.load_calibration_file(path, err)) {
        if (err.find("SHA256") != std::string::npos) {
            throw std::invalid_argument(err);
        }
        throw std::runtime_error(err.empty() ? "OOD_CALIBRATION_LOAD_FAILED" : err);
    }
    const json st = label_classifier_.status_json();
    std::lock_guard<std::mutex> lk(mutex_);
    state_["label_ood_classifier"] = st;
    raw_frame_state_["label_ood_classifier"] = st;
    return st;
}

void LiveCameraEngine::clear_ood_calibration() {
    label_classifier_.clear_calibration();
    const json st = label_classifier_.status_json();
    std::lock_guard<std::mutex> lk(mutex_);
    state_["label_ood_classifier"] = st;
    raw_frame_state_["label_ood_classifier"] = st;
}

json LiveCameraEngine::set_ood_gate_config(const vision::OodGateConfig& cfg) {
    label_classifier_.set_gate_config(cfg);
    const auto effective_cfg = label_classifier_.gate_config();
    const json st = label_classifier_.status_json();
    std::lock_guard<std::mutex> lk(mutex_);
    fsm_.set_ood_alarm_frames(effective_cfg.alarm_streak_threshold);
    state_["label_ood_classifier"] = st;
    raw_frame_state_["label_ood_classifier"] = st;
    return st;
}

json LiveCameraEngine::label_ood_status_json() const {
    return label_classifier_.status_json();
}

vision::OodCalibration LiveCameraEngine::calibrate_active_model_ood(
    const std::vector<std::pair<cv::Mat, int>>& labeled_crops,
    double quantile,
    double prob_threshold,
    double reg_lambda,
    bool fit_temperature
) {
    vision::OodCalibration cal = label_classifier_.calibrate_from_crops(
        labeled_crops, quantile, prob_threshold, reg_lambda, fit_temperature
    );
    const json st = label_classifier_.status_json();
    std::lock_guard<std::mutex> lk(mutex_);
    state_["label_ood_classifier"] = st;
    raw_frame_state_["label_ood_classifier"] = st;
    return cal;
}

json LiveCameraEngine::load_hand_glove_onnx_model(
    const std::filesystem::path& onnx_path,
    const std::string& model_version,
    const std::string& expected_sha256,
    int frame_stride
) {
    hand_glove_detector_.set_frame_stride(frame_stride);
    std::string err;
    if (!hand_glove_detector_.load_onnx(onnx_path, model_version, expected_sha256, err)) {
        throw std::runtime_error(err.empty() ? "HAND_GLOVE_ONNX_LOAD_FAILED" : err);
    }
    const json st = hand_glove_detector_.status_json();
    {
        std::lock_guard<std::mutex> lk(mutex_);
        state_["hand_glove_detector"] = st;
        raw_frame_state_["hand_glove_detector"] = st;
    }
    return st;
}

void LiveCameraEngine::clear_hand_glove_onnx_model() {
    hand_glove_detector_.clear_onnx();
    const json st = hand_glove_detector_.status_json();
    std::lock_guard<std::mutex> lk(mutex_);
    state_["hand_glove_detector"] = st;
    raw_frame_state_["hand_glove_detector"] = st;
}

void LiveCameraEngine::set_hand_glove_frame_stride(int stride) {
    hand_glove_detector_.set_frame_stride(stride);
    const json st = hand_glove_detector_.status_json();
    std::lock_guard<std::mutex> lk(mutex_);
    state_["hand_glove_detector"] = st;
}

json LiveCameraEngine::hand_glove_detector_status_json() const {
    return hand_glove_detector_.status_json();
}

json LiveCameraEngine::tube_alignment_status_json() const {
    std::lock_guard<std::mutex> lk(mutex_);
    return tube_aligner_.last_status_json();
}

AutoCaptureConfig LiveCameraEngine::set_auto_capture(const AutoCaptureConfig& cfg) {
    AutoCaptureConfig sanitized = cfg;
    sanitized.every_n_frames = std::clamp(cfg.every_n_frames, 1, 1000);
    sanitized.max_samples = std::clamp(cfg.max_samples, 1, 10000);
    sanitized.min_diff_mad = std::isfinite(cfg.min_diff_mad)
                                 ? std::clamp(cfg.min_diff_mad, 0.0, 255.0)
                                 : 0.0;
    if (std::find(kLabelClasses.begin(), kLabelClasses.end(), sanitized.label) == kLabelClasses.end() &&
        sanitized.label != "unknown_challenge") {
        sanitized.label = "complete";
    }
    if (sanitized.pipe_color != "blue" && sanitized.pipe_color != "yellow") {
        sanitized.pipe_color = "yellow";
    }
    if (sanitized.physical_tube_id.empty()) {
        sanitized.physical_tube_id = "UNGROUPED";
    }

    std::lock_guard<std::mutex> lk(mutex_);
    if (sanitized.enabled && !auto_capture_.enabled) {
        // Fresh auto-capture session starts counter at 0 unless caller explicitly passed a non-zero seed
        sanitized.captured_count = std::max(0, cfg.captured_count);
        if (sanitized.captured_count >= sanitized.max_samples) {
            sanitized.captured_count = 0;
        }
        last_auto_capture_gray_small_.release();
    } else if (sanitized.enabled) {
        last_auto_capture_gray_small_.release();
    } else {
        sanitized.captured_count = auto_capture_.captured_count;
    }
    auto_capture_ = sanitized;
    state_["auto_capture"] = auto_capture_.to_json();
    return auto_capture_;
}

AutoCaptureConfig LiveCameraEngine::get_auto_capture() const {
    std::lock_guard<std::mutex> lk(mutex_);
    return auto_capture_;
}

void LiveCameraEngine::set_auto_sample_callback(AutoSampleCallback cb) {
    std::lock_guard<std::mutex> lk(mutex_);
    auto_sample_callback_ = std::move(cb);
}

void LiveCameraEngine::set_hard_case_callback(HardCaseCallback cb) {
    std::lock_guard<std::mutex> lk(mutex_);
    hard_case_callback_ = std::move(cb);
}

void LiveCameraEngine::set_evidence_root(const std::filesystem::path& root) {
    async_evidence_writer_.set_evidence_root(root);
}

json LiveCameraEngine::async_evidence_stats() const {
    return json{
        {"ring_buffered", pre_trigger_ring_.size()},
        {"ring_capacity", pre_trigger_ring_.capacity()},
        {"ring_stride", pre_trigger_ring_.stride()},
        {"writer", async_evidence_writer_.stats_json()}
    };
}

void LiveCameraEngine::stop_async_writer() {
    async_evidence_writer_.stop_and_drain();
}

void LiveCameraEngine::set_evidence_policy(
    const evidence::StationEvidencePolicy& policy,
    const evidence::NetworkIdentitySnapshot& net_snapshot
) {
    const auto ring_cfg = evidence::ring_buffer_params_for_fps(policy.video_fps);
    std::lock_guard<std::mutex> lk(mutex_);
    evidence_policy_ = policy;
    network_identity_ = net_snapshot;
    burst_stride_ = ring_cfg.stride;
    burst_post_frames_ = ring_cfg.post_frames;
    burst_input_fps_ = ring_cfg.effective_input_fps;
    pre_trigger_ring_.reconfigure(ring_cfg.pre_capacity, ring_cfg.stride);

    state_["operator_anon_id"] = evidence_policy_.operator_id;
    state_["evidence_policy"] = evidence::evidence_policy_to_json(evidence_policy_);
    state_["station_identity"] = json{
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
        {"active_lot_id", active_lot_id_.empty() ? json(nullptr) : json(active_lot_id_)}
    };
    if (raw_frame_state_.is_object()) {
        raw_frame_state_["operator_anon_id"] = state_["operator_anon_id"];
        raw_frame_state_["evidence_policy"] = state_["evidence_policy"];
        raw_frame_state_["station_identity"] = state_["station_identity"];
    }
}

void LiveCameraEngine::refresh_network_identity() {
    evidence::StationEvidencePolicy policy_copy;
    {
        std::lock_guard<std::mutex> lk(mutex_);
        policy_copy = evidence_policy_;
    }
    const auto net = evidence::resolve_network_identity(policy_copy);
    std::lock_guard<std::mutex> lk(mutex_);
    network_identity_ = net;
    state_["station_identity"] = json{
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
        {"active_lot_id", active_lot_id_.empty() ? json(nullptr) : json(active_lot_id_)}
    };
}

json LiveCameraEngine::get_evidence_policy_status_json() const {
    std::lock_guard<std::mutex> lk(mutex_);
    return json{
        {"policy", evidence::evidence_policy_to_json(evidence_policy_)},
        {"network", network_identity_.to_json()},
        {"ring", json{
            {"stride", burst_stride_},
            {"post_frames", burst_post_frames_},
            {"input_fps", burst_input_fps_},
            {"pre_capacity", pre_trigger_ring_.capacity()}
        }}
    };
}

void LiveCameraEngine::set_video_archived_callback(AsyncEvidenceWriter::VideoArchivedCallback cb) {
    async_evidence_writer_.set_video_archived_callback(std::move(cb));
}

void LiveCameraEngine::set_active_lot_id(const std::string& lot_id) {
    std::lock_guard<std::mutex> lk(mutex_);
    if (active_lot_id_ == lot_id) {
        return;
    }
    active_lot_id_ = lot_id;
    if (state_.contains("station_identity") && state_["station_identity"].is_object()) {
        state_["station_identity"]["active_lot_id"] =
            active_lot_id_.empty() ? json(nullptr) : json(active_lot_id_);
    }
    if (raw_frame_state_.is_object() &&
        raw_frame_state_.contains("station_identity") &&
        raw_frame_state_["station_identity"].is_object()) {
        raw_frame_state_["station_identity"]["active_lot_id"] =
            active_lot_id_.empty() ? json(nullptr) : json(active_lot_id_);
    }
}

std::vector<uint8_t> LiveCameraEngine::encode_watermarked_jpeg(
    const cv::Mat& bgr,
    const std::string& cycle_id,
    const std::string& outcome,
    const std::string& reason,
    int jpeg_quality
) const {
    if (bgr.empty()) {
        return {};
    }
    evidence::StationEvidencePolicy policy_copy;
    evidence::WatermarkMetadata meta;
    {
        std::lock_guard<std::mutex> lk(mutex_);
        policy_copy = evidence_policy_;
        meta = build_watermark_meta_locked(cycle_id, outcome, reason);
    }
    cv::Mat out = bgr.clone();
    if (policy_copy.watermark_enabled) {
        evidence::burn_traceability_watermark(out, policy_copy, meta);
    }
    std::vector<uint8_t> encoded;
    cv::imencode(".jpg", out, encoded, {cv::IMWRITE_JPEG_QUALITY, std::clamp(jpeg_quality, 50, 100)});
    return encoded;
}

json LiveCameraEngine::get_state_json() const {
    std::lock_guard<std::mutex> lk(mutex_);
    json copy = state_;
    copy["auto_capture"] = auto_capture_.to_json();
    copy["online"] = camera_online_;
    copy["camera_online"] = camera_online_;
    json optics_json = camera_optics_to_json(optics_config_);
    optics_json["auto_calibrating"] = auto_calibrating_;
    optics_json["calibration_status"] = calibration_status_;
    copy["camera_optics"] = std::move(optics_json);
    copy["hardware_3a"] = hardware_3a_status_;
    return copy;
}

cv::Mat LiveCameraEngine::crop_norm(const cv::Mat& frame, const Box& box) {
    if (frame.empty()) return {};
    const int h = frame.rows;
    const int w = frame.cols;
    const int x1 = std::clamp(static_cast<int>(box[0] * w), 0, std::max(0, w - 4));
    const int y1 = std::clamp(static_cast<int>(box[1] * h), 0, std::max(0, h - 4));
    const int x2 = std::clamp(static_cast<int>(box[2] * w), x1 + 4, w);
    const int y2 = std::clamp(static_cast<int>(box[3] * h), y1 + 4, h);
    if (x2 <= x1 || y2 <= y1) return frame.clone();
    return frame(cv::Rect(x1, y1, x2 - x1, y2 - y1)).clone();
}

AtomicCaptureSnapshot LiveCameraEngine::get_atomic_capture(
    std::optional<Box> custom_box,
    bool encode_jpeg
) const {
    if (custom_box.has_value() && !valid_box(*custom_box)) {
        throw std::invalid_argument("INVALID_CROP_BOX");
    }

    AtomicCaptureSnapshot out{};
    Box effective_box{0.41, 0.42, 0.59, 0.58};
    {
        std::lock_guard<std::mutex> lk(mutex_);
        out.state = !raw_frame_state_.is_null() && raw_frame_state_.is_object()
                        ? raw_frame_state_
                        : state_;
        out.state["auto_capture"] = auto_capture_.to_json();
        if (raw_frame_.empty()) {
            return out;
        }
        out.frame_bgr = raw_frame_.clone();
        if (custom_box.has_value()) {
            effective_box = *custom_box;
            out.crop_box = custom_box;
        } else if (raw_frame_label_box_.has_value()) {
            effective_box = *raw_frame_label_box_;
            out.crop_box = raw_frame_label_box_;
        }
        out.state["tracked_label_box"] = box_to_json(raw_frame_label_box_);
    }

    out.crop_bgr = crop_norm(out.frame_bgr, effective_box);
    if (encode_jpeg && !out.frame_bgr.empty()) {
        cv::imencode(".jpg", out.frame_bgr, out.frame_jpeg, {cv::IMWRITE_JPEG_QUALITY, 92});
    }
    return out;
}

std::vector<uint8_t> LiveCameraEngine::get_raw_frame_jpeg(int quality) const {
    cv::Mat copy;
    {
        std::lock_guard<std::mutex> lk(mutex_);
        if (raw_frame_.empty()) return {};
        copy = raw_frame_.clone();
    }
    std::vector<uint8_t> encoded;
    cv::imencode(".jpg", copy, encoded, {cv::IMWRITE_JPEG_QUALITY, std::clamp(quality, 50, 100)});
    return encoded;
}

std::vector<uint8_t> LiveCameraEngine::get_hud_jpeg() const {
    std::lock_guard<std::mutex> lk(mutex_);
    return hud_jpeg_;
}

std::vector<uint8_t> LiveCameraEngine::get_crop_jpeg() const {
    std::lock_guard<std::mutex> lk(mutex_);
    return crop_jpeg_;
}

std::pair<std::vector<uint8_t>, uint64_t> LiveCameraEngine::get_hud_jpeg_with_seq() const {
    std::lock_guard<std::mutex> lk(mutex_);
    return {hud_jpeg_, hud_seq_};
}

std::pair<std::vector<uint8_t>, uint64_t> LiveCameraEngine::get_crop_jpeg_with_seq() const {
    std::lock_guard<std::mutex> lk(mutex_);
    return {crop_jpeg_, crop_seq_};
}

cv::Mat LiveCameraEngine::get_tracked_crop_bgr() const {
    std::lock_guard<std::mutex> lk(mutex_);
    if (!last_tracked_crop_.empty()) {
        return last_tracked_crop_.clone();
    }
    if (raw_frame_.empty()) return {};
    const Box box = raw_frame_label_box_.value_or(
        tracked_label_box_.value_or(Box{0.41, 0.42, 0.59, 0.58})
    );
    return crop_norm(raw_frame_, box);
}

WaitJpegResult LiveCameraEngine::wait_for_jpeg(uint64_t last_seq, int timeout_ms, bool crop) const {
    const auto deadline = std::chrono::steady_clock::now() +
                          std::chrono::milliseconds(std::max(0, timeout_ms));
    std::unique_lock<std::mutex> lk(mutex_);
    while ((crop ? crop_seq_ : hud_seq_) <= last_seq && running_.load() && !stop_requested_.load()) {
        if (frame_cv_.wait_until(lk, deadline) == std::cv_status::timeout) {
            break;
        }
    }
    WaitJpegResult res{};
    if (crop) {
        res.jpeg = crop_jpeg_;
        res.seq = crop_seq_;
    } else {
        res.jpeg = hud_jpeg_;
        res.seq = hud_seq_;
    }
    return res;
}

}  // namespace igbt

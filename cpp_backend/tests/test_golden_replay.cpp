#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#endif

#include "golden_frame_synth.hpp"
#include "igbt/http_server.hpp"

#include <algorithm>
#include <atomic>
#include <filesystem>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace igbt;

#define GREQ(cond) do { if (!(cond)) { std::ostringstream _oss; \
    _oss << "Golden assertion failed at " << __FILE__ << ":" << __LINE__ << " -> " << #cond; \
    throw std::runtime_error(_oss.str()); } } while (0)

#define GREQ_EQ(actual, expected) do { auto _a = (actual); auto _e = (expected); if (!(_a == _e)) { \
    std::ostringstream _oss; _oss << "Golden equality failed at " << __FILE__ << ":" << __LINE__ \
    << " (" << #actual << " == " << #expected << "): got [" << _a << "] vs [" << _e << "]"; \
    throw std::runtime_error(_oss.str()); } } while (0)

class ScopedTempDir {
public:
    ScopedTempDir() {
        std::error_code ec;
        const auto base = std::filesystem::temp_directory_path(ec);
        const std::wstring folder = L"igbt_golden_" + std::to_wstring(GetCurrentProcessId()) + L"_" +
                                    path_from_utf8(random_token_hex(4)).wstring();
        path_ = base / folder;
        std::filesystem::create_directories(path_, ec);
    }
    ~ScopedTempDir() { std::error_code ec; std::filesystem::remove_all(path_, ec); }
    ScopedTempDir(const ScopedTempDir&) = delete; ScopedTempDir& operator=(const ScopedTempDir&) = delete;
    const std::filesystem::path& path() const noexcept { return path_; }
private:
    std::filesystem::path path_;
};

json make_db_config_payload() {
    const json def = StationDatabase::default_config();
    json th = def.at("thresholds");
    th["expected_tube_width_norm"] = 0.14;
    return json{
        {"camera_device_id", def.at("camera_device_id")},
        {"camera_width", kDefaultCameraWidth},
        {"camera_height", kDefaultCameraHeight},
        {"camera_covers_both_ends", true},
        {"rois", json{
            {"tube_roi", {0.16, 0.42, 0.84, 0.58}},
            {"label_roi", {0.43, 0.45, 0.57, 0.55}},
            {"label_contact_roi", {0.40, 0.38, 0.60, 0.62}},
            {"left_grip_zone", {0.16, 0.34, 0.31, 0.82}},
            {"right_grip_zone", {0.69, 0.34, 0.84, 0.82}}
        }},
        {"thresholds", std::move(th)}
    };
}

json make_calibrated_cfg() {
    json cfg = make_db_config_payload();
    cfg["roi_calibrated"] = true;
    cfg["roi_config_version"] = "ROI_GOLDEN_V1";
    cfg["config_version"] = 1;
    cfg["calibrated_at_utc"] = utc_now_iso();
    cfg["mode"] = "shadow";
    cfg["interlock_output_enabled"] = false;
    return cfg;
}

json build_manifest_json(const std::vector<json>& slice_entries) {
    return json{
        {"schema_version", 1}, {"frame_width", kDefaultCameraWidth}, {"frame_height", kDefaultCameraHeight},
        {"slices", slice_entries},
        {"scenarios", json::array({
            {{"id", "01_normal_pass_a"}, {"expected_outcome", "PASS"}, {"expected_reason", "A_CROSSED_OUT"}},
            {{"id", "02_normal_pass_b"}, {"expected_outcome", "PASS"}, {"expected_reason", "B_COVERED"}},
            {{"id", "03_normal_pass_c"}, {"expected_outcome", "PASS"}, {"expected_reason", "C_REMOVED"}},
            {{"id", "04_initial_absent_alarm"}, {"expected_outcome", "ALARM"}, {"expected_reason", "INITIAL_LABEL_ABSENT"}},
            {{"id", "05_strong_glare_invalid"}, {"expected_view_valid", false}, {"must_not_pass", true}},
            {{"id", "06_tube_180_flip_alarm"}, {"expected_outcome", "ALARM"}, {"expected_reason", "TUBE_SWAP_SUSPECTED"}},
            {{"id", "07_esd_white_glove"}, {"expected_glove_class", "esd_white"}, {"bare_hand_violation", false}},
            {{"id", "08_esd_gray_glove"}, {"expected_glove_class", "esd_gray"}, {"bare_hand_violation", false}},
            {{"id", "09_esd_black_textured_glove"}, {"expected_glove_class", "esd_black"}, {"bare_hand_violation", false}},
            {{"id", "10_bare_hand_flash_alarm"}, {"expected_outcome", "ALARM"}, {"expected_reason", "BARE_HAND_VIOLATION"}},
            {{"id", "11_tube_align_fail_block"}, {"expected_align_status", "TUBE_ALIGN_FAIL"}, {"expected_reason", "TUBE_ALIGN_FAIL"}},
            {{"id", "12_ood_unknown_alarm"}, {"expected_outcome", "ALARM"}, {"expected_reason", "STATE_OOD_UNKNOWN"}},
            {{"id", "13_red_rabbit_state_replay"}, {"expected_transitions", {"CHALLENGE_REQUIRED", "IN_PROGRESS", "PROD_READY", "CHALLENGE_HARD_LOCK"}}},
            {{"id", "14_mes_offline_lock_replay"}, {"expected_reason", "MES_OFFLINE_LOCK"}, {"expected_outcome", "ALARM"}}
        })}
    };
}

int generate_golden_dataset(const std::filesystem::path& out_dir) {
    std::error_code ec;
    std::filesystem::create_directories(out_dir, ec);
    if (ec) throw std::runtime_error("Cannot create golden dir: " + path_to_utf8(out_dir));
    std::vector<json> slice_entries;
    for (const auto& spec : golden::golden_slice_specs()) {
        const std::vector<uint8_t> png = golden::encode_png_bytes(golden::make_golden_scene(spec.kind));
        GREQ(write_file_bytes_atomic(out_dir / path_from_utf8(spec.filename), png.data(), png.size()));
        slice_entries.push_back(json{
            {"filename", spec.filename}, {"kind", spec.kind},
            {"sha256", sha256_hex(png)}, {"description", spec.description}
        });
    }
    const std::string manifest_str = build_manifest_json(slice_entries).dump(2) + "\n";
    GREQ(write_file_bytes_atomic(out_dir / "manifest.json", manifest_str.data(), manifest_str.size()));
    std::cout << "[GEN] Generated " << slice_entries.size() << " golden 720P PNG slices at "
              << path_to_utf8(out_dir) << std::endl;
    return 0;
}

std::map<std::string, cv::Mat> load_and_verify_golden_slices(
    const std::filesystem::path& golden_dir,
    json& out_manifest
) {
    std::vector<uint8_t> manifest_bytes;
    const auto manifest_path = golden_dir / "manifest.json";
    if (!read_file_bytes(manifest_path, manifest_bytes) || manifest_bytes.empty()) {
        throw std::runtime_error("Missing manifest.json at: " + path_to_utf8(manifest_path));
    }
    out_manifest = json::parse(manifest_bytes.begin(), manifest_bytes.end());
    GREQ_EQ(out_manifest.value("frame_width", 0), kDefaultCameraWidth);
    GREQ_EQ(out_manifest.value("frame_height", 0), kDefaultCameraHeight);

    std::map<std::string, cv::Mat> frames;
    for (const auto& s : out_manifest.at("slices")) {
        const std::string fname = s.value("filename", "");
        std::string actual_sha;
        cv::Mat mat = golden::load_png_utf8(golden_dir / path_from_utf8(fname), &actual_sha);
        GREQ_EQ(actual_sha, s.value("sha256", ""));
        frames.emplace(fname, std::move(mat));
    }
    GREQ(frames.size() >= 12u);
    return frames;
}

json step_frame(LiveCameraEngine& cam, const cv::Mat& frame, double& ts, std::vector<double>& lats) {
    ts += 0.04;
    GREQ(cam.process_injected_frame(frame, ts));
    const json st = cam.get_state_json();
    lats.push_back(
        st.at("tube_alignment").value("align_ms", 0.0) +
        st.at("hand_glove_detector").value("last_infer_ms", 0.0) +
        st.value("inference_ms", 0.0)
    );
    return st;
}

void prime_engine(LiveCameraEngine& cam, const cv::Mat& bg, double& ts) {
    cam.set_mirror_horizontal(false);
    cam.set_work_mode("strict");
    for (int i = 0; i < 4; ++i) {
        ts += 0.04;
        GREQ(cam.process_injected_frame(bg, ts));
    }
}

void drive_to_inspecting(LiveCameraEngine& cam, const cv::Mat& complete_frame, double& ts, std::vector<double>& lats) {
    json st;
    for (int i = 0; i < 24; ++i) {
        st = step_frame(cam, complete_frame, ts, lats);
        if (st.value("fsm_state", "") == "INSPECTING") return;
    }
    throw std::runtime_error("Failed to reach INSPECTING: " + st.dump());
}

void drive_contact(LiveCameraEngine& cam, const cv::Mat& contact_frame, double& ts, std::vector<double>& lats) {
    json st;
    for (int i = 0; i < 8; ++i) {
        st = step_frame(cam, contact_frame, ts, lats);
        if (st.value("fsm_state", "") == "PROCESSING" || st.value("hand_contact_candidate", false)) return;
    }
    throw std::runtime_error("Failed to detect contact: " + st.dump());
}

cv::Mat crop_label_rect(const cv::Mat& frame) {
    vision::TubeGeometryAligner aligner;
    const auto res = aligner.align(
        frame,
        Box{0.156, 0.421, 0.841, 0.579},
        {Box{0.17, 0.47, 0.26, 0.77}, Box{0.74, 0.47, 0.83, 0.77}},
        Box{0.396, 0.443, 0.602, 0.557},
        0.14
    );
    if (!res.rectified_label_bgr.empty()) return res.rectified_label_bgr.clone();
    return frame(cv::Rect(
        static_cast<int>(0.39 * frame.cols), static_cast<int>(0.432 * frame.rows),
        static_cast<int>(0.22 * frame.cols), static_cast<int>(0.136 * frame.rows)
    )).clone();
}

void install_and_calibrate_dual_onnx(
    LiveCameraEngine& cam,
    const std::filesystem::path& dir,
    const std::map<std::string, cv::Mat>& frames
) {
    const std::vector<uint8_t> onnx_bytes = golden::build_golden_dual_onnx(224, 64);
    const std::filesystem::path onnx_path = dir / "golden_dual.onnx";
    GREQ(write_file_bytes_atomic(onnx_path, onnx_bytes.data(), onnx_bytes.size()));
    cam.load_onnx_model(onnx_path, "golden_dual_v1", sha256_hex(onnx_bytes), 224, 64);

    const std::array<cv::Scalar, 8> jitters = {
        cv::Scalar(-10, -8, -8), cv::Scalar(10, 8, 8), cv::Scalar(-8, 8, -4),
        cv::Scalar(8, -8, 4), cv::Scalar(-5, -10, 6), cv::Scalar(5, 10, -6),
        cv::Scalar(0, 0, 0), cv::Scalar(6, -4, 6)
    };
    std::vector<std::pair<cv::Mat, int>> cal_crops;
    const cv::Mat c_complete = crop_label_rect(frames.at("01_yellow_complete.png"));
    const cv::Mat c_crossed = crop_label_rect(frames.at("03_yellow_crossed_out.png"));
    const cv::Mat c_covered = crop_label_rect(frames.at("04_yellow_covered.png"));
    const cv::Mat c_absent = crop_label_rect(frames.at("05_yellow_absent.png"));
    for (const auto& j : jitters) {
        cal_crops.emplace_back(c_complete + j, 0);
        cal_crops.emplace_back(c_crossed + j, 1);
        cal_crops.emplace_back(c_covered + j, 2);
        cal_crops.emplace_back(c_absent + j, 3);
    }
    cam.calibrate_active_model_ood(cal_crops, 0.99, 0.70, 0.05, false);
}

int run_golden_replay(const std::filesystem::path& golden_dir) {
    json manifest;
    const auto frames = load_and_verify_golden_slices(golden_dir, manifest);
    const cv::Mat& bg = frames.at("00_bg_clean.png");
    const json cfg = make_calibrated_cfg();
    ScopedTempDir tmp;

    std::vector<double> latencies_ms;
    int false_negatives = 0;
    int matched = 0;
    const int expected_total = static_cast<int>(manifest.at("scenarios").size());
    GREQ_EQ(expected_total, 14);

    auto make_cam = [&cfg]() {
        auto cam = std::make_unique<LiveCameraEngine>(0, [cfg]() { return cfg; });
        cam->update_config(cfg);
        return cam;
    };

    // 1. 01_normal_pass_a (heuristic A_CROSSED_OUT)
    {
        auto cam = make_cam();
        double ts = monotonic_seconds() + 100.0;
        prime_engine(*cam, bg, ts);
        drive_to_inspecting(*cam, frames.at("01_yellow_complete.png"), ts, latencies_ms);
        drive_contact(*cam, frames.at("02_yellow_contact.png"), ts, latencies_ms);
        json st;
        for (int i = 0; i < 32; ++i) {
            st = step_frame(*cam, frames.at("03_yellow_crossed_out.png"), ts, latencies_ms);
            if (st.value("outcome", "") == "PASS") break;
        }
        if (st.value("outcome", "") != "PASS") {
            throw std::runtime_error("Scenario 01_normal_pass_a failed: " + st.dump());
        }
        GREQ_EQ(st.value("result_reason", ""), "A_CROSSED_OUT");
        ++matched;
    }

    // 2. 02_normal_pass_b (ONNX B_COVERED)
    {
        auto cam = make_cam();
        install_and_calibrate_dual_onnx(*cam, tmp.path(), frames);
        double ts = monotonic_seconds() + 100.0;
        prime_engine(*cam, bg, ts);
        drive_to_inspecting(*cam, frames.at("01_yellow_complete.png"), ts, latencies_ms);
        drive_contact(*cam, frames.at("02_yellow_contact.png"), ts, latencies_ms);
        json st;
        for (int i = 0; i < 32; ++i) {
            st = step_frame(*cam, frames.at("04_yellow_covered.png"), ts, latencies_ms);
            if (st.value("outcome", "") == "PASS") break;
        }
        if (st.value("outcome", "") != "PASS") {
            throw std::runtime_error("Scenario 02_normal_pass_b failed: " + st.dump());
        }
        GREQ_EQ(st.value("result_reason", ""), "B_COVERED");
        ++matched;
    }

    // 3. 03_normal_pass_c (1200ms C_REMOVED)
    {
        auto cam = make_cam();
        double ts = monotonic_seconds() + 100.0;
        prime_engine(*cam, bg, ts);
        drive_to_inspecting(*cam, frames.at("01_yellow_complete.png"), ts, latencies_ms);
        drive_contact(*cam, frames.at("02_yellow_contact.png"), ts, latencies_ms);
        json st;
        for (int i = 0; i < 65; ++i) {
            st = step_frame(*cam, frames.at("05_yellow_absent.png"), ts, latencies_ms);
            if (st.value("outcome", "") == "PASS") break;
        }
        GREQ_EQ(st.value("outcome", ""), "PASS");
        GREQ_EQ(st.value("result_reason", ""), "C_REMOVED");
        GREQ_EQ(st.value("c_timer_ms", 0), 1200);
        ++matched;
    }

    // 4. 04_initial_absent_alarm
    {
        auto cam = make_cam();
        install_and_calibrate_dual_onnx(*cam, tmp.path(), frames);
        double ts = monotonic_seconds() + 100.0;
        prime_engine(*cam, bg, ts);
        json st;
        for (int i = 0; i < 8; ++i) {
            st = step_frame(*cam, frames.at("05_yellow_absent.png"), ts, latencies_ms);
            if (st.value("outcome", "") == "ALARM") break;
        }
        if (st.value("outcome", "") != "ALARM") ++false_negatives;
        GREQ_EQ(st.value("outcome", ""), "ALARM");
        GREQ_EQ(st.value("result_reason", ""), "INITIAL_LABEL_ABSENT");
        ++matched;
    }

    // 5. 05_strong_glare_invalid
    {
        auto cam = make_cam();
        double ts = monotonic_seconds() + 100.0;
        prime_engine(*cam, bg, ts);
        drive_to_inspecting(*cam, frames.at("01_yellow_complete.png"), ts, latencies_ms);
        const json st = step_frame(*cam, frames.at("06_strong_glare_invalid.png"), ts, latencies_ms);
        if (st.value("outcome", "") == "PASS") ++false_negatives;
        GREQ_EQ(st.value("view_valid", true), false);
        GREQ(st.value("outcome", "") != "PASS");
        ++matched;
    }

    // 6. 06_tube_180_flip_alarm
    {
        auto cam = make_cam();
        double ts = monotonic_seconds() + 100.0;
        prime_engine(*cam, bg, ts);
        drive_to_inspecting(*cam, frames.at("07_asym_left_bright.png"), ts, latencies_ms);
        json st;
        for (int i = 0; i < 6; ++i) {
            st = step_frame(*cam, frames.at("08_asym_right_bright_flip.png"), ts, latencies_ms);
            if (st.value("outcome", "") == "ALARM") break;
        }
        if (st.value("outcome", "") != "ALARM") ++false_negatives;
        GREQ_EQ(st.value("outcome", ""), "ALARM");
        GREQ_EQ(st.value("result_reason", ""), "TUBE_SWAP_SUSPECTED");
        ++matched;
    }

    // 7-9. Three ESD glove colors
    auto verify_glove = [&](const std::string& fname, const std::string& cls_name) {
        auto cam = make_cam();
        double ts = monotonic_seconds() + 100.0;
        prime_engine(*cam, bg, ts);
        const json st = step_frame(*cam, frames.at(fname), ts, latencies_ms);
        GREQ_EQ(st.value("bare_hand_violation", true), false);
        GREQ_EQ(st.value("bare_hand_detected", true), false);
        bool found = false;
        if (st.contains("tracked_objects") && st["tracked_objects"].is_array()) {
            for (const auto& obj : st["tracked_objects"]) {
                if (obj.is_object() && obj.value("class_name", "") == cls_name) { found = true; break; }
            }
        }
        if (!found) throw std::runtime_error("Missing glove class " + cls_name + ": " + st.dump());
        ++matched;
    };
    verify_glove("01_yellow_complete.png", "esd_white");
    verify_glove("09_esd_gray_glove.png", "esd_gray");
    verify_glove("10_esd_black_glove.png", "esd_black");

    // 10. 10_bare_hand_flash_alarm (2-frame enter / 10-frame clear)
    {
        auto cam = make_cam();
        double ts = monotonic_seconds() + 100.0;
        prime_engine(*cam, bg, ts);
        drive_to_inspecting(*cam, frames.at("01_yellow_complete.png"), ts, latencies_ms);
        GREQ_EQ(step_frame(*cam, frames.at("11_bare_hand_touch.png"), ts, latencies_ms).value("bare_hand_detected", true), false);
        const json st2 = step_frame(*cam, frames.at("11_bare_hand_touch.png"), ts, latencies_ms);
        if (st2.value("outcome", "") != "ALARM") ++false_negatives;
        GREQ_EQ(st2.value("bare_hand_detected", false), true);
        GREQ_EQ(st2.value("outcome", ""), "ALARM");
        GREQ_EQ(st2.value("result_reason", ""), "BARE_HAND_VIOLATION");
        for (int i = 0; i < 9; ++i) {
            GREQ_EQ(step_frame(*cam, bg, ts, latencies_ms).value("bare_hand_detected", false), true);
        }
        GREQ_EQ(step_frame(*cam, bg, ts, latencies_ms).value("bare_hand_detected", true), false);
        ++matched;
    }

    // 11. 11_tube_align_fail_block
    {
        auto cam = make_cam();
        double ts = monotonic_seconds() + 100.0;
        prime_engine(*cam, bg, ts);
        for (int i = 0; i < 3; ++i) (void)step_frame(*cam, frames.at("01_yellow_complete.png"), ts, latencies_ms);
        const json st1 = step_frame(*cam, frames.at("12_tube_align_blinded.png"), ts, latencies_ms);
        GREQ_EQ(st1.at("tube_alignment").value("status", ""), "REUSED_LOW_CONF");
        (void)step_frame(*cam, frames.at("12_tube_align_blinded.png"), ts, latencies_ms);
        const json st3 = step_frame(*cam, frames.at("12_tube_align_blinded.png"), ts, latencies_ms);
        if (st3.value("outcome", "") == "PASS") ++false_negatives;
        GREQ_EQ(st3.at("tube_alignment").value("status", ""), "TUBE_ALIGN_FAIL");
        GREQ_EQ(st3.value("tube_align_failed", false), true);
        GREQ_EQ(st3.value("result_reason", ""), "TUBE_ALIGN_FAIL");
        ++matched;
    }

    // 12. 12_ood_unknown_alarm
    {
        auto cam = make_cam();
        install_and_calibrate_dual_onnx(*cam, tmp.path(), frames);
        double ts = monotonic_seconds() + 100.0;
        prime_engine(*cam, bg, ts);
        for (int i = 0; i < 3; ++i) (void)step_frame(*cam, frames.at("01_yellow_complete.png"), ts, latencies_ms);
        for (int i = 0; i < 4; ++i) {
            const json sh = step_frame(*cam, frames.at("13_ood_anomalous_tube.png"), ts, latencies_ms);
            GREQ(sh.value("ood_rejected", false));
            GREQ(sh.value("outcome", "") != "ALARM");
        }
        const json s5 = step_frame(*cam, frames.at("13_ood_anomalous_tube.png"), ts, latencies_ms);
        if (s5.value("outcome", "") != "ALARM") ++false_negatives;
        GREQ_EQ(s5.value("outcome", ""), "ALARM");
        GREQ_EQ(s5.value("result_reason", ""), "STATE_OOD_UNKNOWN");
        ++matched;
    }

    // 13. 13_red_rabbit_state_replay
    {
        const auto rr_dir = tmp.path() / "rr_replay";
        StationDatabase db(rr_dir);
        db.update_config(make_db_config_payload(), "golden");
        RedRabbitController rr(db, "STATION_01", RedRabbitPolicy{true, 1, 1}, []() { return int64_t(1795900000000LL); }, false);
        GREQ_EQ(rr.status_json().value("state", ""), "CHALLENGE_REQUIRED");
        const json sess = rr.start_session("OP_GOLDEN", "LOT_G_01", "golden_v1");
        GREQ_EQ(sess.at("session").value("status", ""), "IN_PROGRESS");
        GREQ_EQ(rr.status_json().value("state", ""), "CHALLENGE_REQUIRED");
        const std::string sid = sess.at("session").value("session_id", "");

        auto cam = make_cam();
        double ts = monotonic_seconds() + 100.0;
        for (const auto& step : sess.at("session").at("required_plan")) {
            const std::string uid = step.value("sample_uid", "");
            const std::string exp = step.value("expected_verdict", "");
            rr.arm_sample(sid, uid);
            cam->trigger_new_cycle();
            prime_engine(*cam, bg, ts);
            std::string got;
            if (exp == "PASS") {
                drive_to_inspecting(*cam, frames.at("01_yellow_complete.png"), ts, latencies_ms);
                drive_contact(*cam, frames.at("02_yellow_contact.png"), ts, latencies_ms);
                for (int i = 0; i < 32; ++i) {
                    if (step_frame(*cam, frames.at("03_yellow_crossed_out.png"), ts, latencies_ms).value("outcome", "") == "PASS") { got = "PASS"; break; }
                }
            } else {
                for (int i = 0; i < 8; ++i) {
                    if (step_frame(*cam, frames.at("05_yellow_absent.png"), ts, latencies_ms).value("outcome", "") == "ALARM") { got = "ALARM"; break; }
                }
            }
            GREQ_EQ(got, exp);
            rr.record_attempt(sid, uid, got, "/api/evidence/golden/file");
        }
        GREQ_EQ(rr.status_json().value("state", ""), "PROD_READY");
        rr.trigger_challenge("MANUAL_AUDIT", "LOT_G_01", "QE");
        const json sess2 = rr.start_session("OP_GOLDEN", "LOT_G_01", "golden_v1");
        const std::string sid2 = sess2.at("session").value("session_id", "");
        const auto& step0 = sess2.at("session").at("required_plan").at(0);
        rr.arm_sample(sid2, step0.value("sample_uid", ""));
        rr.record_attempt(sid2, step0.value("sample_uid", ""),
                          step0.value("expected_verdict", "") == "PASS" ? "ALARM" : "PASS", "/api/evidence/golden/file");
        GREQ_EQ(rr.status_json().value("state", ""), "CHALLENGE_HARD_LOCK");
        ++matched;
    }

    // 14. 14_mes_offline_lock_replay
    {
        const auto mes_dir = tmp.path() / "mes_replay";
        const auto web_dir = mes_dir / "web_dist";
        std::filesystem::create_directories(web_dir);
        GREQ(write_file_bytes_atomic(web_dir / "index.html", "<html></html>", 13));

        StationDatabase db(mes_dir);
        db.update_config(make_db_config_payload(), "golden");
        LiveCameraEngine cam(0, [&db]() { return db.get_config(); });
        cam.update_config(db.get_config());
        TrainingManager tm(mes_dir);

        std::atomic<int64_t> fake_clock_ms{1795900000000LL};
        MesClientConfig mcfg{};
        mcfg.enabled = true;
        mcfg.base_url = "http://127.0.0.1:1";
        mcfg.station_id = "STATION_01";
        mcfg.heartbeat_fail_lock_ms = 60000;
        StationServerOptions opts{};
        opts.port = 0; opts.data_dir = mes_dir; opts.web_dist_dir = web_dir;
        opts.enable_live_camera = false; opts.mes_config = mcfg;
        StationHttpServer server(db, cam, tm, opts);
        server.red_rabbit().set_wall_clock_for_test([&]() { return fake_clock_ms.load(); });
        server.mes_worker().set_wall_clock_for_test([&]() { return fake_clock_ms.load(); });
        const int port = server.start_background();
        GREQ(port > 0);
        httplib::Client cli("127.0.0.1", port);
        const auto s_res = cli.Post("/api/red_rabbit/sessions/start", R"({"operator_id":"OP_M","lot_id":"LOT_M"})", "application/json");
        GREQ(s_res != nullptr && s_res->status == 200);
        const json sj = json::parse(s_res->body);
        const std::string sid = sj["session"].value("session_id", "");
        for (const auto& step : sj["session"]["required_plan"]) {
            const std::string uid = step.value("sample_uid", "");
            (void)cli.Post("/api/red_rabbit/sessions/" + sid + "/arm", json{{"sample_uid", uid}}.dump(), "application/json");
            (void)cli.Post("/api/red_rabbit/sessions/" + sid + "/attempt",
                           json{{"sample_uid", uid}, {"actual_verdict", step.value("expected_verdict", "")}}.dump(), "application/json");
        }
        const int64_t val_ms = fake_clock_ms.load(), exp_ms = val_ms + 3600000LL;
        const std::string lot_sig = compute_mes_lot_signature(
            mcfg.signing_secret, mcfg.station_id, "WO-G", "LOT-G", "IGBT-1200V", "yellow", val_ms, exp_ms);
        db.mes_save_active_lot(json{
            {"work_order_id", "WO-G"}, {"lot_id", "LOT-G"}, {"part_number", "IGBT-1200V"},
            {"expected_pipe_color", "yellow"}, {"lot_status", "ACTIVE"}, {"signature_sha256", lot_sig},
            {"validated_at_ms", val_ms}, {"expires_at_ms", exp_ms}, {"tube_seq", 0},
            {"offline_used_count", 0}, {"offline_started_at_ms", val_ms}, {"updated_at_ms", val_ms}
        });
        fake_clock_ms.fetch_add(65000);
        (void)server.mes_worker().tick_once(true);
        GREQ(server.mes_worker().is_blocking());
        db.set_persisted_station_state(json{
            {"cycle_id", "CYC_GOLDEN_PASS"}, {"state_source", "simulated"}, {"camera_status", "ONLINE"},
            {"outcome", "PASS"}, {"fsm_state", "PASS"}, {"pipe_color", "yellow"},
            {"label_status", "crossed_out"}, {"view_valid", true}, {"quality_ok", true}
        });
        const auto st_res = cli.Get("/api/state");
        GREQ(st_res != nullptr && st_res->status == 200);
        const json st_j = json::parse(st_res->body);
        if (st_j.value("outcome", "") != "ALARM") ++false_negatives;
        GREQ_EQ(st_j.value("outcome", ""), "ALARM");
        GREQ_EQ(st_j.value("result_reason", ""), "MES_HEARTBEAT_TIMEOUT");
        GREQ(st_j.value("mes_offline_locked", false) && st_j.value("mes_blocking", false));
        server.stop();
        ++matched;
    }

    GREQ(!latencies_ms.empty());
    std::sort(latencies_ms.begin(), latencies_ms.end());
    const double p50 = latencies_ms[latencies_ms.size() / 2];
    const double p95 = latencies_ms[(latencies_ms.size() * 95) / 100];
    std::cout << "[GOLDEN] Scenarios=" << matched << "/" << expected_total
              << " | FN=" << false_negatives << " | Frames=" << latencies_ms.size()
              << " | P50=" << p50 << " ms, P95=" << p95 << " ms" << std::endl;
    GREQ_EQ(false_negatives, 0);
    GREQ_EQ(matched, expected_total);
    GREQ(p95 <= 15.0);
    return 0;
}
}  // namespace
int main(int argc, char** argv) {
    SetConsoleOutputCP(CP_UTF8);
    try {
        if (argc >= 3 && std::string(argv[1]) == "--generate") {
            return generate_golden_dataset(path_from_utf8(argv[2]));
        }
        std::filesystem::path golden_dir = (argc >= 2) ? path_from_utf8(argv[1]) :
#ifdef IGBT_GOLDEN_DIR
            path_from_utf8(IGBT_GOLDEN_DIR);
#else
            std::filesystem::current_path() / "tests" / "golden";
#endif
        return run_golden_replay(golden_dir);
    } catch (const std::exception& exc) {
        std::cerr << "[FAIL] test_golden_replay -> " << exc.what() << std::endl;
        return 1;
    }
}

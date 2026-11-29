#include <igbt/vision_engine.hpp>
#include "vision_internal.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <memory>
#include <optional>
#include <string>

#ifdef _WIN32
#include <objbase.h>
#endif

#ifndef CREATE_WAITABLE_TIMER_HIGH_RESOLUTION
#define CREATE_WAITABLE_TIMER_HIGH_RESOLUTION 0x00000002
#endif

namespace igbt {

namespace {

struct ScopedComInit {
    bool initialized{false};
    ScopedComInit() {
#ifdef _WIN32
        const HRESULT hr = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
        if (hr == S_OK || hr == S_FALSE) {
            initialized = true;
        }
#endif
    }
    ~ScopedComInit() {
#ifdef _WIN32
        if (initialized) {
            CoUninitialize();
        }
#endif
    }
    ScopedComInit(const ScopedComInit&) = delete;
    ScopedComInit& operator=(const ScopedComInit&) = delete;
};

class HighResWaitableTimer {
public:
    HighResWaitableTimer()
        : handle_(CreateWaitableTimerExW(
              nullptr,
              nullptr,
              CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
              TIMER_ALL_ACCESS
          )) {}
    ~HighResWaitableTimer() {
        if (handle_ != nullptr) {
            CloseHandle(handle_);
            handle_ = nullptr;
        }
    }
    HighResWaitableTimer(const HighResWaitableTimer&) = delete;
    HighResWaitableTimer& operator=(const HighResWaitableTimer&) = delete;

    void wait_until(
        std::chrono::steady_clock::time_point deadline,
        const std::atomic<bool>& stop_req
    ) const {
        while (!stop_req.load()) {
            const auto now_tp = std::chrono::steady_clock::now();
            if (now_tp >= deadline) break;
            const auto rem = deadline - now_tp;
            if (handle_ != nullptr) {
                const auto slice = std::min<std::chrono::microseconds>(
                    std::chrono::duration_cast<std::chrono::microseconds>(rem),
                    std::chrono::microseconds(50000)
                );
                if (slice.count() <= 0) break;
                LARGE_INTEGER due_time{};
                due_time.QuadPart = -static_cast<LONGLONG>(slice.count()) * 10LL;
                if (SetWaitableTimer(handle_, &due_time, 0, nullptr, nullptr, FALSE)) {
                    WaitForSingleObject(handle_, INFINITE);
                    continue;
                }
            }
            const auto fallback_ms = std::chrono::duration_cast<std::chrono::milliseconds>(rem);
            std::this_thread::sleep_for(
                std::clamp(fallback_ms, std::chrono::milliseconds(1), std::chrono::milliseconds(15))
            );
        }
    }

private:
    HANDLE handle_{nullptr};
};

std::string decode_fourcc_str(double raw_fourcc) {
    if (!std::isfinite(raw_fourcc) || raw_fourcc <= 0.0) return "";
    const uint32_t code = static_cast<uint32_t>(std::llround(raw_fourcc));
    std::string out(4, '\0');
    out[0] = static_cast<char>(code & 0xFFu);
    out[1] = static_cast<char>((code >> 8u) & 0xFFu);
    out[2] = static_cast<char>((code >> 16u) & 0xFFu);
    out[3] = static_cast<char>((code >> 24u) & 0xFFu);
    for (char ch : out) {
        if (static_cast<unsigned char>(ch) < 0x20u || static_cast<unsigned char>(ch) > 0x7Eu) {
            return "";
        }
    }
    return out;
}

// OpenCV's Windows CAP_DSHOW backend shares process-global videoInput state that
// is not thread-safe across concurrent open/release calls. Track live grabber
// threads process-wide so a hung RenderStream/open call cannot overlap another thread.
std::atomic<int> g_dshow_grabber_threads_alive{0};

struct DshowGrabberAliveGuard {
    DshowGrabberAliveGuard() noexcept {
        g_dshow_grabber_threads_alive.fetch_add(1, std::memory_order_acq_rel);
    }
    ~DshowGrabberAliveGuard() noexcept {
        g_dshow_grabber_threads_alive.fetch_sub(1, std::memory_order_acq_rel);
    }
    DshowGrabberAliveGuard(const DshowGrabberAliveGuard&) = delete;
    DshowGrabberAliveGuard& operator=(const DshowGrabberAliveGuard&) = delete;
};

}  // namespace

std::chrono::steady_clock::time_point LiveCameraEngine::next_pacer_deadline(
    std::chrono::steady_clock::time_point prev_deadline,
    std::chrono::steady_clock::time_point now,
    std::chrono::microseconds interval
) {
    const auto candidate = prev_deadline + interval;
    // Compensate small jitter without drifting; if stalled by > 2 intervals, resync cleanly to now + interval
    if (now > candidate + interval) {
        return now + interval;
    }
    return candidate;
}

bool LiveCameraEngine::start() {
    std::lock_guard<std::mutex> lk(lifecycle_mutex_);
    if (worker_thread_.joinable()) {
        if (running_.load() && !stop_requested_.load()) {
            return true;
        }
        worker_thread_.join();
    }
    {
        std::lock_guard<std::mutex> slk(mutex_);
        consecutive_detach_count_ = 0;
        camera_reopen_count_ = 0;
        camera_usb_diagnostics_["reopen_count"] = 0;
        camera_usb_diagnostics_["consecutive_detach_count"] = 0;
        state_["camera_usb_diagnostics"] = camera_usb_diagnostics_;
    }
    stop_requested_.store(false);
    running_.store(true);
    worker_thread_ = std::thread(&LiveCameraEngine::capture_loop, this);
    return true;
}

bool LiveCameraEngine::stop(int timeout_ms) {
    (void)timeout_ms;
    {
        std::lock_guard<std::mutex> lk(lifecycle_mutex_);
        stop_requested_.store(true);
        running_.store(false);
    }
    frame_cv_.notify_all();

    {
        std::lock_guard<std::mutex> lk(lifecycle_mutex_);
        if (worker_thread_.joinable()) {
            worker_thread_.join();
        }
    }

    std::string flush_cid;
    std::string flush_reason;
    double flush_mono{0.0};
    std::vector<BufferedFrame> flush_frames;
    {
        std::lock_guard<std::mutex> lk(mutex_);
        if (active_burst_.active && !active_burst_.frames.empty()) {
            flush_cid = std::move(active_burst_.cycle_id);
            flush_reason = std::move(active_burst_.reason);
            flush_mono = active_burst_.trigger_mono;
            flush_frames = std::move(active_burst_.frames);
        }
        active_burst_ = ActiveBurstCapture{};
    }
    if (!flush_frames.empty()) {
        async_evidence_writer_.enqueue_burst(flush_cid, flush_reason, std::move(flush_frames), flush_mono);
    }
    return true;
}

void LiveCameraEngine::mark_camera_unavailable(const std::string& reason) {
    {
        std::lock_guard<std::mutex> lk(mutex_);
        camera_online_ = false;
        fps_ = 0.0;
        if (monotonic_seconds() >= simulation_override_until_) {
            state_["camera_status"] = (reason == "CAMERA_FEED_LOST") ? "OFFLINE" : "NOT_CONNECTED";
            state_["online"] = false;
            state_["camera_online"] = false;
            state_["fps"] = 0.0;
            state_["view_valid"] = false;
            state_["view_valid_reasons"] = json::array({reason});
            state_["quality_ok"] = false;
            const auto zh = explain_reason_zh(reason, alarm_latched_ ? "ALARM" : "VIEW_INVALID");
            if (!alarm_latched_ && state_.value("outcome", std::string("")) == "PASS") {
                state_["outcome"] = "VIEW_INVALID";
                state_["fsm_state"] = "VIEW_INVALID";
                state_["result_reason"] = reason;
                state_["operator_message"] = zh.operator_message;
                state_["engineer_message"] = zh.engineer_message;
            } else if (!alarm_latched_ && state_.value("outcome", std::string("")) != "ALARM") {
                state_["result_reason"] = reason;
                state_["operator_message"] = zh.operator_message;
                state_["engineer_message"] = zh.engineer_message;
            }
            state_["updated_at_utc"] = utc_now_iso();
        }
    }
    frame_cv_.notify_all();
}

void LiveCameraEngine::capture_loop() {
    ScopedComInit com_guard;
    constexpr auto kFrameInterval = std::chrono::microseconds(40000);  // 25.0 FPS = 40.0 ms

    auto interruptible_sleep = [&](std::chrono::milliseconds dur) {
        const auto end = std::chrono::steady_clock::now() + dur;
        while (!stop_requested_.load()) {
            const auto now = std::chrono::steady_clock::now();
            if (now >= end) break;
            const auto step = std::min<std::chrono::milliseconds>(
                std::chrono::milliseconds(50),
                std::chrono::duration_cast<std::chrono::milliseconds>(end - now)
            );
            std::this_thread::sleep_for(std::max(std::chrono::milliseconds(1), step));
        }
    };

    HighResWaitableTimer pacer_timer;

    while (!stop_requested_.load()) {
        std::string preferred_id;
        int fallback_idx = 0;
        int req_w = kDefaultCameraWidth;
        int req_h = kDefaultCameraHeight;
        uint64_t open_reopen_gen = 0;
        {
            std::lock_guard<std::mutex> lk(mutex_);
            preferred_id = camera_device_id_;
            fallback_idx = device_index_;
            req_w = std::clamp(requested_width_, 320, 3840);
            req_h = std::clamp(requested_height_, 240, 2160);
            open_reopen_gen = camera_reopen_generation_;
        }

        if (g_dshow_grabber_threads_alive.load(std::memory_order_acquire) > 0) {
            mark_camera_unavailable("CAMERA_HANDLE_LOCKED_RESTART_REQUIRED");
            {
                std::lock_guard<std::mutex> lk(mutex_);
                camera_usb_diagnostics_["driver_busy"] = true;
                camera_usb_diagnostics_["active_grabbers"] =
                    g_dshow_grabber_threads_alive.load(std::memory_order_acquire);
                state_["camera_usb_diagnostics"] = camera_usb_diagnostics_;
            }
            while (!stop_requested_.load() &&
                   g_dshow_grabber_threads_alive.load(std::memory_order_acquire) > 0) {
                interruptible_sleep(std::chrono::milliseconds(200));
            }
            if (stop_requested_.load()) {
                break;
            }
            {
                std::lock_guard<std::mutex> lk(mutex_);
                consecutive_detach_count_ = 0;
                camera_usb_diagnostics_["driver_busy"] = false;
                camera_usb_diagnostics_["active_grabbers"] = 0;
                camera_usb_diagnostics_["consecutive_detach_count"] = 0;
                state_["camera_usb_diagnostics"] = camera_usb_diagnostics_;
            }
            interruptible_sleep(std::chrono::milliseconds(1500));
            continue;
        }

        auto enumerated = vision::enumerate_dshow_cameras(true);
        const auto resolved = vision::resolve_camera_target(enumerated, preferred_id, fallback_idx);
        const std::string resolved_device_path = resolved.has_value() ? resolved->device_path : preferred_id;
        int open_index = fallback_idx;
        if (resolved.has_value()) {
            open_index = resolved->dshow_index;
            std::lock_guard<std::mutex> lk(mutex_);
            if (!enumerated.empty()) {
                for (auto& d : enumerated) {
                    if (d.supported_modes.empty() && !d.is_virtual) {
                        for (const auto& prev : cached_camera_devices_) {
                            if ((!d.device_path.empty() && prev.device_path == d.device_path) ||
                                (!d.vid.empty() && prev.vid == d.vid && prev.pid == d.pid &&
                                 prev.instance_id == d.instance_id)) {
                                d.supported_modes = prev.supported_modes;
                                break;
                            }
                        }
                        if (d.supported_modes.empty()) {
                            d.supported_modes = vision::default_usb_camera_modes();
                        }
                    }
                }
                cached_camera_devices_ = enumerated;
            }
            device_index_ = resolved->dshow_index;
            camera_name_ = resolved->friendly_name;
            camera_device_path_ = resolved->device_path;
            camera_vid_ = resolved->vid;
            camera_pid_ = resolved->pid;
            if (!resolved->device_path.empty() &&
                (camera_device_id_.empty() ||
                 camera_device_id_ == "CAM_STATION_01" ||
                 camera_device_id_ == "CAM_0" ||
                 camera_device_id_ == "CAM_DEFAULT")) {
                camera_device_id_ = resolved->device_path;
            }
            state_["camera_name"] = camera_name_;
            state_["camera_device_id"] = camera_device_id_;
            state_["camera_device_path"] = camera_device_path_;
            state_["camera_vid"] = camera_vid_;
            state_["camera_pid"] = camera_pid_;
        } else {
            std::lock_guard<std::mutex> lk(mutex_);
            if (enumerated.empty()) {
                camera_name_ = "未检测到相机";
                camera_device_path_.clear();
                camera_vid_.clear();
                camera_pid_.clear();
                state_["camera_name"] = camera_name_;
                state_["camera_device_path"] = camera_device_path_;
                state_["camera_vid"] = camera_vid_;
                state_["camera_pid"] = camera_pid_;
            }
        }

        // Universal UVC negotiation parameters from enumerated DirectShow capabilities.
        double target_fps = 30.0;
        std::string target_fourcc = "MJPG";
        if (resolved.has_value() && !resolved->supported_modes.empty()) {
            const vision::CameraStreamMode* matched_mode = nullptr;
            for (const auto& m : resolved->supported_modes) {
                if (m.width == req_w && m.height == req_h) {
                    matched_mode = &m;
                    break;
                }
            }
            if (matched_mode == nullptr) {
                matched_mode = &resolved->supported_modes.front();
            }
            if (matched_mode->max_fps >= 10.0 && matched_mode->max_fps <= 120.0) {
                target_fps = matched_mode->max_fps;
            }
            if (matched_mode->fourcc.size() == 4) {
                target_fourcc = matched_mode->fourcc;
            }
        }

        CameraOpticsConfig init_optics{};
        uint64_t init_opt_gen = 0;
        uint64_t init_cal_gen = 0;
        Box init_workzone_roi{0.04, 0.04, 0.96, 0.96};
        {
            std::lock_guard<std::mutex> lk(mutex_);
            init_optics = optics_config_;
            init_opt_gen = optics_generation_;
            init_cal_gen = anti_glare_calibrate_generation_;
            init_workzone_roi = configured_workzone_roi_;
        }

        const bool start_auto_cal = (!init_optics.calibrated && init_optics.lock_3a);
        CameraOpticsConfig open_optics = init_optics;
        std::string open_status = start_auto_cal
                                      ? "calibrating"
                                      : (init_optics.lock_3a ? "manual_locked" : "auto_3a");
        if (start_auto_cal) {
            open_optics.exposure = -6.0;
            open_optics.gain = 0.0;
            open_optics.focus = -1;
            open_optics.wb_temperature = -1;
            open_optics.backlight_comp = 0;
        }

        // Single-thread DirectShow ownership: cv::VideoCapture construction, open, MJPG-first UVC
        // negotiation, read(), optics apply, and cap.release() all live exclusively inside grabber.
        struct GrabberState {
            std::mutex mtx;
            std::condition_variable cv;
            cv::Mat latest_frame;
            uint64_t latest_seq{0};
            std::chrono::steady_clock::time_point last_frame_tp{};
            CameraOpticsConfig target_optics{};
            uint64_t cmd_optics_gen{0};
            uint64_t cmd_cal_gen{0};
            Box workzone_roi{0.04, 0.04, 0.96, 0.96};
            bool start_auto_cal{false};
            bool open_completed{false};
            bool open_failed{false};
            std::string opened_backend{"DSHOW"};
            int actual_width{0};
            int actual_height{0};
            double actual_fps{0.0};
            std::string actual_fourcc;
            std::optional<json> pending_3a;
            std::optional<CameraOpticsConfig> converged_optics;
            bool pending_persist{false};
            bool has_cal_status{false};
            bool report_auto_calibrating{false};
            std::string report_cal_status{"idle"};
            bool grab_failed{false};
            std::atomic<bool> stop{false};
        };
        auto grab_state = std::make_shared<GrabberState>();
        grab_state->target_optics = open_optics;
        grab_state->cmd_optics_gen = init_opt_gen;
        grab_state->cmd_cal_gen = init_cal_gen;
        grab_state->workzone_roi = init_workzone_roi;
        grab_state->start_auto_cal = start_auto_cal;

        std::thread grabber([grab_state, open_index, req_w, req_h, target_fps, target_fourcc, resolved_device_path]() {
            DshowGrabberAliveGuard alive_guard;
            ScopedComInit grabber_com;
            struct AutoCalMachine {
                enum class Phase { WARMUP, TUNE };
                bool active{false};
                Phase phase{Phase::WARMUP};
                int warmup_left{12};
                int settle_left{5};
                int step{0};
                double best_penalty{1e9};
                double best_exp{-6.0};
                double best_gain{0.0};
            };

            cv::VideoCapture cap;
            std::string opened_backend = "DSHOW";
#ifdef _WIN32
            cap.open(open_index, cv::CAP_DSHOW);
#else
            cap.open(open_index, cv::CAP_ANY);
            opened_backend = "ANY";
#endif
            if (!cap.isOpened()) {
                {
                    std::lock_guard<std::mutex> glk(grab_state->mtx);
                    grab_state->opened_backend = opened_backend;
                    grab_state->open_completed = true;
                    grab_state->open_failed = true;
                    grab_state->grab_failed = true;
                }
                grab_state->cv.notify_all();
                return;
            }

            // MJPG-first UVC negotiation: buffersize -> FOURCC FIRST -> WxH -> FPS.
            cap.set(cv::CAP_PROP_BUFFERSIZE, 1);
            if (target_fourcc.size() == 4) {
                cap.set(
                    cv::CAP_PROP_FOURCC,
                    cv::VideoWriter::fourcc(target_fourcc[0], target_fourcc[1], target_fourcc[2], target_fourcc[3])
                );
            }
            cap.set(cv::CAP_PROP_FRAME_WIDTH, static_cast<double>(req_w));
            cap.set(cv::CAP_PROP_FRAME_HEIGHT, static_cast<double>(req_h));
            cap.set(cv::CAP_PROP_FPS, target_fps);

            const double raw_w = cap.get(cv::CAP_PROP_FRAME_WIDTH);
            const double raw_h = cap.get(cv::CAP_PROP_FRAME_HEIGHT);
            const double raw_fps = cap.get(cv::CAP_PROP_FPS);
            const int actual_w = (std::isfinite(raw_w) && raw_w > 0.0) ? static_cast<int>(std::lround(raw_w)) : req_w;
            const int actual_h = (std::isfinite(raw_h) && raw_h > 0.0) ? static_cast<int>(std::lround(raw_h)) : req_h;
            const double actual_fps = (std::isfinite(raw_fps) && raw_fps > 0.0)
                                          ? vision_internal::round_to(raw_fps, 2)
                                          : 0.0;
            const std::string actual_fourcc = decode_fourcc_str(cap.get(cv::CAP_PROP_FOURCC));

            CameraOpticsConfig cur_optics{};
            uint64_t local_opt_gen = 0;
            uint64_t local_cal_gen = 0;
            Box cur_workzone_roi{0.04, 0.04, 0.96, 0.96};
            AutoCalMachine auto_cal{};
            std::string cur_status = "idle";
            {
                std::lock_guard<std::mutex> glk(grab_state->mtx);
                cur_optics = grab_state->target_optics;
                local_opt_gen = grab_state->cmd_optics_gen;
                local_cal_gen = grab_state->cmd_cal_gen;
                cur_workzone_roi = grab_state->workzone_roi;
                if (grab_state->start_auto_cal) {
                    auto_cal.active = true;
                    auto_cal.phase = AutoCalMachine::Phase::WARMUP;
                    auto_cal.warmup_left = 12;
                    cur_status = "calibrating";
                } else {
                    cur_status = cur_optics.lock_3a ? "manual_locked" : "auto_3a";
                }
            }

            // Cold open applies only OpenCV UVC optics; defer BindToObject ProcAmp until grab_frames == 5.
            json init_hw = LiveCameraEngine::apply_camera_optics(cap, cur_optics, false, cur_status);
            {
                std::lock_guard<std::mutex> glk(grab_state->mtx);
                grab_state->opened_backend = opened_backend;
                grab_state->actual_width = actual_w;
                grab_state->actual_height = actual_h;
                grab_state->actual_fps = actual_fps;
                grab_state->actual_fourcc = actual_fourcc;
                grab_state->open_completed = true;
                grab_state->pending_3a = std::move(init_hw);
                grab_state->has_cal_status = true;
                grab_state->report_auto_calibrating = auto_cal.active;
                grab_state->report_cal_status = cur_status;
            }
            grab_state->cv.notify_all();

            std::optional<json> cached_universal_caps;
            auto attach_cached_universal = [&](json& hw_obj) {
                if (hw_obj.is_object() && hw_obj.contains("universal_caps")) {
                    cached_universal_caps = hw_obj["universal_caps"];
                } else if (hw_obj.is_object() && cached_universal_caps.has_value()) {
                    hw_obj["universal_caps"] = *cached_universal_caps;
                }
            };

            uint64_t grab_frames = 0;
            bool universal_applied_once = false;
            auto last_3a_tp = std::chrono::steady_clock::now();
            while (!grab_state->stop.load()) {
                bool cmd_opt_changed = false;
                bool cmd_cal_changed = false;
                CameraOpticsConfig next_target{};
                {
                    std::lock_guard<std::mutex> glk(grab_state->mtx);
                    cur_workzone_roi = grab_state->workzone_roi;
                    if (grab_state->cmd_optics_gen != local_opt_gen) {
                        local_opt_gen = grab_state->cmd_optics_gen;
                        next_target = grab_state->target_optics;
                        cmd_opt_changed = true;
                    }
                    if (grab_state->cmd_cal_gen != local_cal_gen) {
                        local_cal_gen = grab_state->cmd_cal_gen;
                        cmd_cal_changed = true;
                    }
                }

                if (cmd_opt_changed) {
                    auto_cal.active = false;
                    cur_optics = next_target;
                    const bool need_readback =
                        cur_optics.lock_3a && (cur_optics.focus < 0 || cur_optics.wb_temperature < 0);
                    cur_status = cur_optics.lock_3a ? "manual_locked" : "auto_3a";
                    json hw = LiveCameraEngine::apply_hw_optics_with_universal(
                        cap, resolved_device_path, cur_optics, need_readback, cur_status
                    );
                    attach_cached_universal(hw);
                    universal_applied_once = true;
                    last_3a_tp = std::chrono::steady_clock::now();
                    std::lock_guard<std::mutex> glk(grab_state->mtx);
                    grab_state->pending_3a = std::move(hw);
                    grab_state->has_cal_status = true;
                    grab_state->report_auto_calibrating = false;
                    grab_state->report_cal_status = cur_status;
                    if (need_readback) {
                        grab_state->converged_optics = cur_optics;
                        grab_state->pending_persist = true;
                    }
                }
                if (cmd_cal_changed) {
                    cur_optics.lock_3a = true;
                    cur_optics.exposure = -6.0;
                    cur_optics.gain = 0.0;
                    cur_optics.focus = -1;
                    cur_optics.wb_temperature = -1;
                    cur_optics.backlight_comp = 0;
                    cur_optics.calibrated = false;
                    cur_status = "calibrating";
                    json hw = LiveCameraEngine::apply_camera_optics(
                        cap, cur_optics, false, cur_status
                    );
                    attach_cached_universal(hw);
                    auto_cal = AutoCalMachine{};
                    auto_cal.active = true;
                    auto_cal.phase = AutoCalMachine::Phase::WARMUP;
                    auto_cal.warmup_left = 12;
                    last_3a_tp = std::chrono::steady_clock::now();
                    std::lock_guard<std::mutex> glk(grab_state->mtx);
                    grab_state->pending_3a = std::move(hw);
                    grab_state->has_cal_status = true;
                    grab_state->report_auto_calibrating = true;
                    grab_state->report_cal_status = cur_status;
                }

                cv::Mat raw;
                const bool ok = cap.read(raw);
                const auto grabbed_tp = std::chrono::steady_clock::now();
                if (!ok || raw.empty()) {
                    {
                        std::lock_guard<std::mutex> glk(grab_state->mtx);
                        grab_state->grab_failed = true;
                    }
                    grab_state->cv.notify_all();
                    break;
                }
                ++grab_frames;

                std::optional<json> updated_3a;
                std::optional<CameraOpticsConfig> finished_optics;
                bool persist_flag = false;
                bool status_changed = false;
                bool rep_auto_cal = auto_cal.active;
                std::string rep_status = cur_status;

                if (!universal_applied_once && grab_frames == 5) {
                    universal_applied_once = true;
                    if (auto_cal.active) {
                        const vision::UniversalOpticsCaps univ = vision::apply_dshow_proc_amp_universal(
                            resolved_device_path,
                            cur_optics.sharpness_pct,
                            cur_optics.powerline_hz,
                            cur_optics.backlight_comp
                        );
                        cached_universal_caps = univ.to_json();
                        updated_3a = LiveCameraEngine::read_camera_optics_hardware(
                            cap, cur_optics, true, cur_status
                        );
                        attach_cached_universal(*updated_3a);
                    } else {
                        updated_3a = LiveCameraEngine::apply_hw_optics_with_universal(
                            cap, resolved_device_path, cur_optics, false, cur_status
                        );
                        attach_cached_universal(*updated_3a);
                        last_3a_tp = grabbed_tp;
                    }
                }

                if (auto_cal.active) {
                    if (auto_cal.phase == AutoCalMachine::Phase::WARMUP) {
                        --auto_cal.warmup_left;
                        if (auto_cal.warmup_left <= 0) {
                            updated_3a = LiveCameraEngine::apply_camera_optics(
                                cap, cur_optics, true, "calibrating"
                            );
                            attach_cached_universal(*updated_3a);
                            auto_cal.phase = AutoCalMachine::Phase::TUNE;
                            auto_cal.settle_left = 5;
                            auto_cal.step = 0;
                            auto_cal.best_penalty = 1e9;
                            auto_cal.best_exp = cur_optics.exposure;
                            auto_cal.best_gain = cur_optics.gain;
                            status_changed = true;
                            rep_auto_cal = true;
                            rep_status = "calibrating";
                            last_3a_tp = grabbed_tp;
                        }
                    } else {
                        if (auto_cal.settle_left > 0) {
                            --auto_cal.settle_left;
                        } else {
                            double mean_lum = 0.0;
                            double over_frac = 0.0;
                            double p95_lum = 0.0;
                            LiveCameraEngine::measure_workzone_exposure(
                                raw, mean_lum, over_frac, p95_lum, cur_workzone_roi
                            );
                            const auto step_res = LiveCameraEngine::next_anti_glare_step(
                                cur_optics.exposure, cur_optics.gain, mean_lum, over_frac, p95_lum
                            );
                            if (step_res.penalty < auto_cal.best_penalty) {
                                auto_cal.best_penalty = step_res.penalty;
                                auto_cal.best_exp = cur_optics.exposure;
                                auto_cal.best_gain = cur_optics.gain;
                            }
                            const bool no_move =
                                std::abs(step_res.next_exposure - cur_optics.exposure) < 1e-6 &&
                                std::abs(step_res.next_gain - cur_optics.gain) < 1e-6;
                            if (step_res.converged || auto_cal.step >= 8 || no_move) {
                                cur_optics.exposure = auto_cal.best_exp;
                                cur_optics.gain = auto_cal.best_gain;
                                cur_optics.lock_3a = true;
                                cur_optics.backlight_comp = 0;
                                cur_optics.calibrated = true;
                                cur_status = "converged";
                                updated_3a = LiveCameraEngine::apply_hw_optics_with_universal(
                                    cap, resolved_device_path, cur_optics, false, cur_status
                                );
                                attach_cached_universal(*updated_3a);
                                universal_applied_once = true;
                                finished_optics = cur_optics;
                                persist_flag = true;
                                auto_cal.active = false;
                                status_changed = true;
                                rep_auto_cal = false;
                                rep_status = cur_status;
                                last_3a_tp = grabbed_tp;
                            } else {
                                cur_optics.exposure = step_res.next_exposure;
                                cur_optics.gain = step_res.next_gain;
                                updated_3a = LiveCameraEngine::apply_camera_optics(
                                    cap, cur_optics, false, "calibrating"
                                );
                                attach_cached_universal(*updated_3a);
                                auto_cal.settle_left = 5;
                                ++auto_cal.step;
                                status_changed = true;
                                rep_auto_cal = true;
                                rep_status = "calibrating";
                                last_3a_tp = grabbed_tp;
                            }
                        }
                    }
                } else if ((grabbed_tp - last_3a_tp) >= std::chrono::seconds(30)) {
                    last_3a_tp = grabbed_tp;
                    if (cur_optics.lock_3a) {
                        const double cur_exp = cap.get(cv::CAP_PROP_EXPOSURE);
                        const double cur_focus = cap.get(cv::CAP_PROP_FOCUS);
                        const bool exp_drifted =
                            std::isfinite(cur_exp) && std::abs(cur_exp - cur_optics.exposure) > 0.5;
                        const bool focus_drifted =
                            cur_optics.focus >= 0 && std::isfinite(cur_focus) &&
                            std::abs(cur_focus - static_cast<double>(cur_optics.focus)) > 2.0;
                        if (exp_drifted || focus_drifted) {
                            updated_3a = LiveCameraEngine::apply_camera_optics(
                                cap, cur_optics, false, cur_status
                            );
                        } else {
                            updated_3a = LiveCameraEngine::read_camera_optics_hardware(
                                cap, cur_optics, false, cur_status
                            );
                        }
                    } else {
                        updated_3a = LiveCameraEngine::read_camera_optics_hardware(
                            cap, cur_optics, false, "auto_3a"
                        );
                    }
                    if (updated_3a.has_value()) {
                        attach_cached_universal(*updated_3a);
                    }
                }

                {
                    std::lock_guard<std::mutex> glk(grab_state->mtx);
                    grab_state->latest_frame = std::move(raw);
                    ++grab_state->latest_seq;
                    grab_state->last_frame_tp = grabbed_tp;
                    if (updated_3a.has_value()) {
                        grab_state->pending_3a = std::move(updated_3a);
                    }
                    if (finished_optics.has_value()) {
                        grab_state->converged_optics = finished_optics;
                        grab_state->pending_persist = grab_state->pending_persist || persist_flag;
                    }
                    if (status_changed) {
                        grab_state->has_cal_status = true;
                        grab_state->report_auto_calibrating = rep_auto_cal;
                        grab_state->report_cal_status = rep_status;
                    }
                }
                grab_state->cv.notify_all();
            }

            try {
                if (cap.isOpened()) {
                    cap.release();
                }
            } catch (const std::exception& ex) {
                std::cerr << "[IGBT-C++20] Warning: grabber cap.release() threw: " << ex.what() << std::endl;
            } catch (...) {
                std::cerr << "[IGBT-C++20] Warning: grabber cap.release() threw unknown exception" << std::endl;
            }
        });

        auto stop_grabber_safely = [&]() {
            grab_state->stop.store(true);
            grab_state->cv.notify_all();
            if (grabber.joinable()) {
#ifdef _WIN32
                HANDLE hThread = reinterpret_cast<HANDLE>(grabber.native_handle());
                const DWORD wait_rc = (hThread != nullptr) ? WaitForSingleObject(hThread, 2500) : WAIT_TIMEOUT;
                if (wait_rc == WAIT_OBJECT_0) {
                    grabber.join();
                    std::lock_guard<std::mutex> lk(mutex_);
                    consecutive_detach_count_ = 0;
                    const int active_now = g_dshow_grabber_threads_alive.load(std::memory_order_acquire);
                    camera_usb_diagnostics_["consecutive_detach_count"] = consecutive_detach_count_;
                    camera_usb_diagnostics_["driver_busy"] = (active_now > 0);
                    camera_usb_diagnostics_["active_grabbers"] = active_now;
                    state_["camera_usb_diagnostics"] = camera_usb_diagnostics_;
                } else {
                    int detach_now = 0;
                    {
                        std::lock_guard<std::mutex> lk(mutex_);
                        ++consecutive_detach_count_;
                        detach_now = consecutive_detach_count_;
                        const int active_now = g_dshow_grabber_threads_alive.load(std::memory_order_acquire);
                        camera_usb_diagnostics_["consecutive_detach_count"] = consecutive_detach_count_;
                        camera_usb_diagnostics_["driver_busy"] = (active_now > 0);
                        camera_usb_diagnostics_["active_grabbers"] = active_now;
                        state_["camera_usb_diagnostics"] = camera_usb_diagnostics_;
                    }
                    std::cerr << "[IGBT-C++20] Warning: DirectShow grabber thread hung on stop; detaching."
                              << " consecutive=" << detach_now
                              << std::endl;
                    grabber.detach();
                }
#else
                grabber.join();
                std::lock_guard<std::mutex> lk(mutex_);
                consecutive_detach_count_ = 0;
                camera_usb_diagnostics_["consecutive_detach_count"] = consecutive_detach_count_;
                state_["camera_usb_diagnostics"] = camera_usb_diagnostics_;
#endif
            }
        };

        auto wait_for_camera_reselect_if_locked = [&]() {
            int detach_now = 0;
            {
                std::lock_guard<std::mutex> lk(mutex_);
                detach_now = consecutive_detach_count_;
            }
            if (detach_now < 2 || stop_requested_.load()) {
                return false;
            }
            mark_camera_unavailable("CAMERA_HANDLE_LOCKED_RESTART_REQUIRED");
            while (!stop_requested_.load()) {
                bool recover = false;
                {
                    std::lock_guard<std::mutex> lk(mutex_);
                    recover = (camera_reopen_generation_ != open_reopen_gen) || (consecutive_detach_count_ < 2);
                }
                if (recover) {
                    break;
                }
                interruptible_sleep(std::chrono::milliseconds(200));
            }
            return true;
        };

        constexpr auto kColdStartFirstFrameTimeout = std::chrono::milliseconds(5000);
        constexpr auto kSteadyStateStallTimeout = std::chrono::milliseconds(3000);
        const auto first_wait_deadline = std::chrono::steady_clock::now() + kColdStartFirstFrameTimeout;
        bool first_frame_ready = false;
        bool open_failed_now = false;
        std::string diag_backend = "DSHOW";
        int diag_w = req_w;
        int diag_h = req_h;
        double diag_fps = 0.0;
        std::string diag_fourcc;
        std::optional<json> init_3a;
        {
            std::unique_lock<std::mutex> glk(grab_state->mtx);
            while (!stop_requested_.load() && !grab_state->grab_failed && grab_state->latest_seq == 0) {
                const auto now_tp = std::chrono::steady_clock::now();
                if (now_tp >= first_wait_deadline) break;
                const auto step = std::min<std::chrono::milliseconds>(
                    std::chrono::milliseconds(50),
                    std::chrono::duration_cast<std::chrono::milliseconds>(first_wait_deadline - now_tp)
                );
                grab_state->cv.wait_for(glk, std::max(std::chrono::milliseconds(1), step));
            }
            open_failed_now = grab_state->open_failed;
            first_frame_ready = (grab_state->latest_seq > 0 && !grab_state->grab_failed);
            if (grab_state->open_completed && !grab_state->open_failed) {
                diag_backend = grab_state->opened_backend;
                diag_w = grab_state->actual_width;
                diag_h = grab_state->actual_height;
                diag_fps = grab_state->actual_fps;
                diag_fourcc = grab_state->actual_fourcc;
                if (grab_state->pending_3a.has_value()) {
                    init_3a = std::move(grab_state->pending_3a);
                    grab_state->pending_3a.reset();
                }
            }
        }

        if (open_failed_now) {
            if (!stop_requested_.load()) {
                mark_camera_unavailable("CAMERA_NOT_CONNECTED");
            }
            stop_grabber_safely();
            if (!stop_requested_.load()) {
                {
                    std::lock_guard<std::mutex> lk(mutex_);
                    ++camera_reopen_count_;
                    camera_usb_diagnostics_["opened_backend"] = diag_backend;
                    camera_usb_diagnostics_["reopen_count"] = camera_reopen_count_;
                    camera_usb_diagnostics_["consecutive_detach_count"] = consecutive_detach_count_;
                    state_["camera_usb_diagnostics"] = camera_usb_diagnostics_;
                }
                interruptible_sleep(std::chrono::milliseconds(3000));
            }
            continue;
        }

        if (!first_frame_ready) {
            if (!stop_requested_.load()) {
                mark_camera_unavailable("CAMERA_FEED_LOST");
            }
            stop_grabber_safely();
            if (!stop_requested_.load()) {
                {
                    std::lock_guard<std::mutex> lk(mutex_);
                    ++camera_reopen_count_;
                    camera_usb_diagnostics_["reopen_count"] = camera_reopen_count_;
                    camera_usb_diagnostics_["consecutive_detach_count"] = consecutive_detach_count_;
                    state_["camera_usb_diagnostics"] = camera_usb_diagnostics_;
                }
                if (!wait_for_camera_reselect_if_locked()) {
                    interruptible_sleep(std::chrono::milliseconds(400));
                }
            }
            continue;
        }

        {
            std::lock_guard<std::mutex> lk(mutex_);
            backend_ = diag_backend;
            width_ = req_w;
            height_ = req_h;
            fps_times_.clear();
            state_["backend"] = backend_;
            state_["camera_width"] = width_;
            state_["camera_height"] = height_;
            camera_usb_diagnostics_ = json{
                {"opened_backend", diag_backend},
                {"actual_width", diag_w},
                {"actual_height", diag_h},
                {"actual_fps", diag_fps},
                {"actual_fourcc", diag_fourcc},
                {"reopen_count", camera_reopen_count_},
                {"consecutive_detach_count", consecutive_detach_count_}
            };
            state_["camera_usb_diagnostics"] = camera_usb_diagnostics_;
            if (init_3a.has_value()) {
                if (!init_3a->contains("universal_caps") &&
                    hardware_3a_status_.is_object() &&
                    hardware_3a_status_.contains("universal_caps")) {
                    (*init_3a)["universal_caps"] = hardware_3a_status_["universal_caps"];
                }
                hardware_3a_locked_ = init_3a->value("locked", false);
                hardware_3a_status_ = *init_3a;
                state_["hardware_3a"] = hardware_3a_status_;
            }
            auto_calibrating_ = start_auto_cal;
            calibration_status_ = open_status;
            json ojson = camera_optics_to_json(optics_config_);
            ojson["auto_calibrating"] = auto_calibrating_;
            ojson["calibration_status"] = calibration_status_;
            state_["camera_optics"] = std::move(ojson);
        }

        auto deadline = std::chrono::steady_clock::now();

        while (!stop_requested_.load()) {
            deadline = next_pacer_deadline(deadline, std::chrono::steady_clock::now(), kFrameInterval);
            pacer_timer.wait_until(deadline, stop_requested_);
            if (stop_requested_.load()) break;

            cv::Mat frame;
            bool failed = false;
            bool stalled = false;
            std::optional<json> refreshed_3a;
            std::optional<CameraOpticsConfig> converged_opt;
            bool should_persist_opt = false;
            bool has_cal_st = false;
            bool rep_auto_cal = false;
            std::string rep_cal_st;

            CameraOpticsConfig desired_opt{};
            uint64_t desired_opt_gen = 0;
            uint64_t desired_cal_gen = 0;
            Box desired_workzone_roi{0.04, 0.04, 0.96, 0.96};
            bool reopen_requested = false;
            {
                std::lock_guard<std::mutex> lk(mutex_);
                desired_opt = optics_config_;
                desired_opt_gen = optics_generation_;
                desired_cal_gen = anti_glare_calibrate_generation_;
                desired_workzone_roi = configured_workzone_roi_;
                reopen_requested = (camera_reopen_generation_ != open_reopen_gen);
            }
            if (reopen_requested) {
                break;
            }

            {
                std::lock_guard<std::mutex> glk(grab_state->mtx);
                grab_state->workzone_roi = desired_workzone_roi;
                if (desired_opt_gen != grab_state->cmd_optics_gen) {
                    grab_state->target_optics = desired_opt;
                    grab_state->cmd_optics_gen = desired_opt_gen;
                }
                if (desired_cal_gen != grab_state->cmd_cal_gen) {
                    grab_state->cmd_cal_gen = desired_cal_gen;
                }
                failed = grab_state->grab_failed;
                if (grab_state->pending_3a.has_value()) {
                    refreshed_3a = std::move(grab_state->pending_3a);
                    grab_state->pending_3a.reset();
                }
                if (grab_state->converged_optics.has_value()) {
                    converged_opt = std::move(grab_state->converged_optics);
                    grab_state->converged_optics.reset();
                    should_persist_opt = grab_state->pending_persist;
                    grab_state->pending_persist = false;
                }
                if (grab_state->has_cal_status) {
                    has_cal_st = true;
                    rep_auto_cal = grab_state->report_auto_calibrating;
                    rep_cal_st = grab_state->report_cal_status;
                    grab_state->has_cal_status = false;
                }
                if (!failed && grab_state->latest_seq > 0) {
                    const auto age = std::chrono::steady_clock::now() - grab_state->last_frame_tp;
                    if (age > kSteadyStateStallTimeout) {
                        stalled = true;
                    } else {
                        frame = grab_state->latest_frame.clone();
                    }
                }
            }

            OpticsPersistCallback persist_cb;
            CameraOpticsConfig persist_cfg{};
            bool call_persist = false;
            if (refreshed_3a.has_value() || converged_opt.has_value() || has_cal_st) {
                std::lock_guard<std::mutex> lk(mutex_);
                const bool stale_cmd =
                    (optics_generation_ != desired_opt_gen) ||
                    (anti_glare_calibrate_generation_ != desired_cal_gen);
                if (refreshed_3a.has_value()) {
                    if (!refreshed_3a->contains("universal_caps") &&
                        hardware_3a_status_.is_object() &&
                        hardware_3a_status_.contains("universal_caps")) {
                        (*refreshed_3a)["universal_caps"] = hardware_3a_status_["universal_caps"];
                    }
                    hardware_3a_locked_ = refreshed_3a->value("locked", false);
                    hardware_3a_status_ = *refreshed_3a;
                    state_["hardware_3a"] = hardware_3a_status_;
                }
                if (!stale_cmd) {
                    if (converged_opt.has_value()) {
                        optics_config_ = *converged_opt;
                        if (should_persist_opt && optics_persist_callback_) {
                            persist_cb = optics_persist_callback_;
                            persist_cfg = optics_config_;
                            call_persist = true;
                        }
                    }
                    if (has_cal_st) {
                        auto_calibrating_ = rep_auto_cal;
                        calibration_status_ = rep_cal_st;
                    }
                    json ojson = camera_optics_to_json(optics_config_);
                    ojson["auto_calibrating"] = auto_calibrating_;
                    ojson["calibration_status"] = calibration_status_;
                    state_["camera_optics"] = std::move(ojson);
                }
            }
            if (call_persist && persist_cb) {
                try {
                    persist_cb(persist_cfg);
                } catch (const std::exception& ex) {
                    std::cerr << "[IGBT-C++20] Warning: persist_cb threw: " << ex.what() << std::endl;
                } catch (...) {
                    std::cerr << "[IGBT-C++20] Warning: persist_cb threw unknown exception" << std::endl;
                }
            }
            const double capture_ts = monotonic_seconds();
            if (stop_requested_.load()) break;

            if (failed || stalled || frame.empty()) {
                mark_camera_unavailable("CAMERA_FEED_LOST");
                break;
            }

            if (frame.cols != req_w || frame.rows != req_h) {
                cv::resize(
                    frame,
                    frame,
                    cv::Size(req_w, req_h),
                    0,
                    0,
                    cv::INTER_AREA
                );
            }

            process_frame_internal(frame, capture_ts);
        }

        const bool reopen_now = [&]() {
            std::lock_guard<std::mutex> lk(mutex_);
            return camera_reopen_generation_ != open_reopen_gen;
        }();
        stop_grabber_safely();
        if (!stop_requested_.load()) {
            {
                std::lock_guard<std::mutex> lk(mutex_);
                ++camera_reopen_count_;
                camera_usb_diagnostics_["reopen_count"] = camera_reopen_count_;
                camera_usb_diagnostics_["consecutive_detach_count"] = consecutive_detach_count_;
                state_["camera_usb_diagnostics"] = camera_usb_diagnostics_;
            }
            if (!wait_for_camera_reselect_if_locked() && !reopen_now) {
                interruptible_sleep(std::chrono::milliseconds(400));
            }
        }
    }

    int final_detach = 0;
    {
        std::lock_guard<std::mutex> lk(mutex_);
        final_detach = consecutive_detach_count_;
    }
    if (final_detach < 2) {
        mark_camera_unavailable("CAMERA_NOT_CONNECTED");
    }
}

json LiveCameraEngine::list_camera_devices(bool rescan) {
    std::vector<vision::CameraDeviceInfo> fresh;
    if (rescan) {
        const bool driver_busy = (g_dshow_grabber_threads_alive.load(std::memory_order_acquire) > 0);
        std::string skip_path;
        {
            std::lock_guard<std::mutex> lk(mutex_);
            if ((camera_online_ || driver_busy) && !camera_device_path_.empty()) {
                skip_path = camera_device_path_;
            }
        }
        fresh = vision::enumerate_dshow_cameras(!driver_busy, skip_path);
    }

    std::lock_guard<std::mutex> lk(mutex_);
    if (rescan) {
        for (auto& dev : fresh) {
            if (dev.supported_modes.empty() && !dev.is_virtual) {
                for (const auto& cached : cached_camera_devices_) {
                    if ((!dev.device_path.empty() && cached.device_path == dev.device_path) ||
                        (!dev.vid.empty() && cached.vid == dev.vid && cached.pid == dev.pid &&
                         cached.instance_id == dev.instance_id) ||
                        cached.friendly_name == dev.friendly_name) {
                        dev.supported_modes = cached.supported_modes;
                        break;
                    }
                }
                if (dev.supported_modes.empty()) {
                    dev.supported_modes = vision::default_usb_camera_modes();
                }
            }
        }
        cached_camera_devices_ = fresh;
    }

    json devices_json = json::array();
    for (const auto& d : cached_camera_devices_) {
        json item = d.to_json();
        const bool is_active =
            (!camera_device_path_.empty() && d.device_path == camera_device_path_) ||
            (!camera_device_id_.empty() && d.device_path == camera_device_id_) ||
            (d.dshow_index == device_index_ && !d.friendly_name.empty() && d.friendly_name == camera_name_);
        item["active"] = is_active;
        devices_json.push_back(std::move(item));
    }

    return json{
        {"devices", std::move(devices_json)},
        {"active", json{
            {"camera_name", camera_name_},
            {"camera_device_id", camera_device_id_},
            {"camera_device_path", camera_device_path_},
            {"dshow_index", device_index_},
            {"vid", camera_vid_},
            {"pid", camera_pid_},
            {"width", width_},
            {"height", height_},
            {"requested_width", requested_width_},
            {"requested_height", requested_height_},
            {"online", camera_online_},
            {"backend", backend_}
        }}
    };
}

json LiveCameraEngine::select_camera_device(
    const std::string& device_id_or_path,
    int width,
    int height
) {
    const int target_w = std::clamp(width, 320, 3840);
    const int target_h = std::clamp(height, 240, 2160);

    const bool driver_busy = (g_dshow_grabber_threads_alive.load(std::memory_order_acquire) > 0);
    std::string skip_path;
    {
        std::lock_guard<std::mutex> lk(mutex_);
        if ((camera_online_ || driver_busy) && !camera_device_path_.empty()) {
            skip_path = camera_device_path_;
        }
    }
    std::vector<vision::CameraDeviceInfo> fresh = vision::enumerate_dshow_cameras(!driver_busy, skip_path);

    std::lock_guard<std::mutex> lk(mutex_);
    if (!fresh.empty()) {
        for (auto& dev : fresh) {
            if (dev.supported_modes.empty() && !dev.is_virtual) {
                for (const auto& cached : cached_camera_devices_) {
                    if ((!dev.device_path.empty() && cached.device_path == dev.device_path) ||
                        (!dev.vid.empty() && cached.vid == dev.vid && cached.pid == dev.pid &&
                         cached.instance_id == dev.instance_id) ||
                        cached.friendly_name == dev.friendly_name) {
                        dev.supported_modes = cached.supported_modes;
                        break;
                    }
                }
                if (dev.supported_modes.empty()) {
                    dev.supported_modes = vision::default_usb_camera_modes();
                }
            }
        }
        cached_camera_devices_ = fresh;
    }

    const auto& pool = !cached_camera_devices_.empty() ? cached_camera_devices_ : fresh;
    const auto matched = vision::resolve_camera_target(pool, device_id_or_path, device_index_);

    requested_width_ = target_w;
    requested_height_ = target_h;
    width_ = target_w;
    height_ = target_h;
    consecutive_detach_count_ = 0;
    camera_usb_diagnostics_["consecutive_detach_count"] = 0;
    state_["camera_usb_diagnostics"] = camera_usb_diagnostics_;

    if (matched.has_value()) {
        device_index_ = matched->dshow_index;
        camera_name_ = matched->friendly_name;
        camera_device_path_ = matched->device_path;
        camera_vid_ = matched->vid;
        camera_pid_ = matched->pid;
        camera_device_id_ = !matched->device_path.empty() ? matched->device_path : device_id_or_path;
    } else if (!device_id_or_path.empty()) {
        camera_device_id_ = device_id_or_path;
        camera_device_path_ = device_id_or_path;
        const auto parsed = vision::parse_dshow_device_path(device_id_or_path);
        camera_vid_ = parsed.vid;
        camera_pid_ = parsed.pid;
    }

    state_["camera_name"] = camera_name_;
    state_["camera_device_id"] = camera_device_id_;
    state_["camera_device_path"] = camera_device_path_;
    state_["camera_vid"] = camera_vid_;
    state_["camera_pid"] = camera_pid_;
    state_["camera_width"] = width_;
    state_["camera_height"] = height_;
    ++camera_reopen_generation_;

    return json{
        {"camera_name", camera_name_},
        {"camera_device_id", camera_device_id_},
        {"camera_device_path", camera_device_path_},
        {"dshow_index", device_index_},
        {"vid", camera_vid_},
        {"pid", camera_pid_},
        {"width", width_},
        {"height", height_},
        {"matched_hardware", matched.has_value()}
    };
}

}  // namespace igbt

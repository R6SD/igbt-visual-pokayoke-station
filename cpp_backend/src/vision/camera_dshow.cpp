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
    consecutive_detach_count_ = 0;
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
        auto cap = std::make_shared<cv::VideoCapture>(device_index_, cv::CAP_DSHOW);
        std::string opened_backend = "DSHOW";
        if (!cap->isOpened()) {
            cap->open(device_index_, cv::CAP_ANY);
            opened_backend = "ANY";
        }
        if (!cap->isOpened()) {
            mark_camera_unavailable("CAMERA_NOT_CONNECTED");
            interruptible_sleep(std::chrono::milliseconds(1200));
            continue;
        }

        // Strict property sequence: buffer -> 1280x720 -> 30.0 FPS (UVC MJPG native) -> FOURCC('M','J','P','G') LAST!
        // Requesting 25.0 FPS on Logitech C920 DirectShow rounds down to 15.0 FPS because UVC only lists 30.0.
        cap->set(cv::CAP_PROP_BUFFERSIZE, 1);
        cap->set(cv::CAP_PROP_FRAME_WIDTH, kDefaultCameraWidth);
        cap->set(cv::CAP_PROP_FRAME_HEIGHT, kDefaultCameraHeight);
        cap->set(cv::CAP_PROP_FPS, 30.0);
        cap->set(cv::CAP_PROP_FOURCC, cv::VideoWriter::fourcc('M', 'J', 'P', 'G'));

        CameraOpticsConfig init_optics{};
        uint64_t init_opt_gen = 0;
        uint64_t init_cal_gen = 0;
        {
            std::lock_guard<std::mutex> lk(mutex_);
            init_optics = optics_config_;
            init_opt_gen = optics_generation_;
            init_cal_gen = anti_glare_calibrate_generation_;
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
        const json hw_3a_json = apply_camera_optics(*cap, open_optics, false, open_status);
        const bool hw_3a_ok = hw_3a_json.value("locked", false);

        {
            std::lock_guard<std::mutex> lk(mutex_);
            backend_ = opened_backend;
            fps_times_.clear();
            hardware_3a_locked_ = hw_3a_ok;
            hardware_3a_status_ = hw_3a_json;
            auto_calibrating_ = start_auto_cal;
            calibration_status_ = open_status;
            state_["hardware_3a"] = hardware_3a_status_;
            json ojson = camera_optics_to_json(optics_config_);
            ojson["auto_calibrating"] = auto_calibrating_;
            ojson["calibration_status"] = calibration_status_;
            state_["camera_optics"] = std::move(ojson);
        }

        // Decouple blocking UVC cap.read() from the 40.0 ms (25.0 FPS) consumer pacer to eliminate
        // 30 Hz UVC VSync aliasing and Windows 15.625 ms timer quantum oversleep.
        struct GrabberState {
            std::mutex mtx;
            std::condition_variable cv;
            cv::Mat latest_frame;
            uint64_t latest_seq{0};
            std::chrono::steady_clock::time_point last_frame_tp{};
            CameraOpticsConfig target_optics{};
            uint64_t cmd_optics_gen{0};
            uint64_t cmd_cal_gen{0};
            bool start_auto_cal{false};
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
        grab_state->start_auto_cal = start_auto_cal;

        std::thread grabber([cap, grab_state]() {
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

            CameraOpticsConfig cur_optics{};
            uint64_t local_opt_gen = 0;
            uint64_t local_cal_gen = 0;
            AutoCalMachine auto_cal{};
            std::string cur_status = "idle";
            {
                std::lock_guard<std::mutex> glk(grab_state->mtx);
                cur_optics = grab_state->target_optics;
                local_opt_gen = grab_state->cmd_optics_gen;
                local_cal_gen = grab_state->cmd_cal_gen;
                if (grab_state->start_auto_cal) {
                    auto_cal.active = true;
                    auto_cal.phase = AutoCalMachine::Phase::WARMUP;
                    auto_cal.warmup_left = 12;
                    cur_status = "calibrating";
                } else {
                    cur_status = cur_optics.lock_3a ? "manual_locked" : "auto_3a";
                }
            }

            uint64_t grab_frames = 0;
            auto last_3a_tp = std::chrono::steady_clock::now();
            while (!grab_state->stop.load()) {
                bool cmd_opt_changed = false;
                bool cmd_cal_changed = false;
                CameraOpticsConfig next_target{};
                {
                    std::lock_guard<std::mutex> glk(grab_state->mtx);
                    if (grab_state->cmd_optics_gen != local_opt_gen) {
                        local_opt_gen = grab_state->cmd_optics_gen;
                        local_cal_gen = grab_state->cmd_cal_gen;
                        next_target = grab_state->target_optics;
                        cmd_opt_changed = true;
                    } else if (grab_state->cmd_cal_gen != local_cal_gen) {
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
                    json hw = LiveCameraEngine::apply_camera_optics(
                        *cap, cur_optics, need_readback, cur_status
                    );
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
                } else if (cmd_cal_changed) {
                    cur_optics.lock_3a = true;
                    cur_optics.exposure = -6.0;
                    cur_optics.gain = 0.0;
                    cur_optics.focus = -1;
                    cur_optics.wb_temperature = -1;
                    cur_optics.backlight_comp = 0;
                    cur_optics.calibrated = false;
                    cur_status = "calibrating";
                    json hw = LiveCameraEngine::apply_camera_optics(
                        *cap, cur_optics, false, cur_status
                    );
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
                const bool ok = cap->read(raw);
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

                if (auto_cal.active) {
                    if (auto_cal.phase == AutoCalMachine::Phase::WARMUP) {
                        --auto_cal.warmup_left;
                        if (auto_cal.warmup_left <= 0) {
                            updated_3a = LiveCameraEngine::apply_camera_optics(
                                *cap, cur_optics, true, "calibrating"
                            );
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
                            vision_internal::measure_workzone_exposure(raw, mean_lum, over_frac, p95_lum);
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
                                updated_3a = LiveCameraEngine::apply_camera_optics(
                                    *cap, cur_optics, false, cur_status
                                );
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
                                    *cap, cur_optics, false, "calibrating"
                                );
                                auto_cal.settle_left = 5;
                                ++auto_cal.step;
                                status_changed = true;
                                rep_auto_cal = true;
                                rep_status = "calibrating";
                                last_3a_tp = grabbed_tp;
                            }
                        }
                    }
                } else if (grab_frames == 5) {
                    updated_3a = LiveCameraEngine::apply_camera_optics(
                        *cap, cur_optics, false, cur_status
                    );
                    last_3a_tp = grabbed_tp;
                } else if ((grabbed_tp - last_3a_tp) >= std::chrono::seconds(30)) {
                    last_3a_tp = grabbed_tp;
                    if (cur_optics.lock_3a) {
                        const double cur_exp = cap->get(cv::CAP_PROP_EXPOSURE);
                        const double cur_focus = cap->get(cv::CAP_PROP_FOCUS);
                        const bool exp_drifted =
                            std::isfinite(cur_exp) && std::abs(cur_exp - cur_optics.exposure) > 0.5;
                        const bool focus_drifted =
                            cur_optics.focus >= 0 && std::isfinite(cur_focus) &&
                            std::abs(cur_focus - static_cast<double>(cur_optics.focus)) > 2.0;
                        if (exp_drifted || focus_drifted) {
                            updated_3a = LiveCameraEngine::apply_camera_optics(
                                *cap, cur_optics, false, cur_status
                            );
                        } else {
                            updated_3a = LiveCameraEngine::read_camera_optics_hardware(
                                *cap, cur_optics, false, cur_status
                            );
                        }
                    } else {
                        updated_3a = LiveCameraEngine::read_camera_optics_hardware(
                            *cap, cur_optics, false, "auto_3a"
                        );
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
        });

        auto stop_grabber_safely = [&]() {
            grab_state->stop.store(true);
            grab_state->cv.notify_all();
            try {
                cap->release();
            } catch (const std::exception& ex) {
                std::cerr << "[IGBT-C++20] Warning: cap.release() threw: " << ex.what() << std::endl;
            } catch (...) {
                std::cerr << "[IGBT-C++20] Warning: cap.release() threw unknown exception" << std::endl;
            }
            if (grabber.joinable()) {
                HANDLE hThread = reinterpret_cast<HANDLE>(grabber.native_handle());
                const DWORD wait_rc = (hThread != nullptr) ? WaitForSingleObject(hThread, 800) : WAIT_TIMEOUT;
                if (wait_rc == WAIT_OBJECT_0) {
                    grabber.join();
                    consecutive_detach_count_ = 0;
                } else {
                    ++consecutive_detach_count_;
                    std::cerr << "[IGBT-C++20] Warning: DirectShow grabber thread hung after cap.release(); detaching."
                              << " consecutive=" << consecutive_detach_count_
                              << std::endl;
                    grabber.detach();
                }
            }
        };

        constexpr auto kHardwareStallTimeout = std::chrono::milliseconds(1500);
        const auto first_wait_deadline = std::chrono::steady_clock::now() + kHardwareStallTimeout;
        bool first_frame_ready = false;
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
            first_frame_ready = (grab_state->latest_seq > 0 && !grab_state->grab_failed);
        }

        if (!first_frame_ready) {
            if (!stop_requested_.load()) {
                mark_camera_unavailable("CAMERA_FEED_LOST");
            }
            stop_grabber_safely();
            if (consecutive_detach_count_ >= 2 && !stop_requested_.load()) {
                mark_camera_unavailable("CAMERA_HANDLE_LOCKED_RESTART_REQUIRED");
                break;
            }
            if (!stop_requested_.load()) {
                interruptible_sleep(std::chrono::milliseconds(400));
            }
            continue;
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
            {
                std::lock_guard<std::mutex> lk(mutex_);
                desired_opt = optics_config_;
                desired_opt_gen = optics_generation_;
                desired_cal_gen = anti_glare_calibrate_generation_;
            }

            {
                std::lock_guard<std::mutex> glk(grab_state->mtx);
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
                    if (age > kHardwareStallTimeout) {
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

            if (frame.cols != kDefaultCameraWidth || frame.rows != kDefaultCameraHeight) {
                cv::resize(
                    frame,
                    frame,
                    cv::Size(kDefaultCameraWidth, kDefaultCameraHeight),
                    0,
                    0,
                    cv::INTER_AREA
                );
            }

            process_frame_internal(frame, capture_ts);
        }

        stop_grabber_safely();
        if (consecutive_detach_count_ >= 2 && !stop_requested_.load()) {
            mark_camera_unavailable("CAMERA_HANDLE_LOCKED_RESTART_REQUIRED");
            break;
        }
        if (!stop_requested_.load()) {
            interruptible_sleep(std::chrono::milliseconds(400));
        }
    }

    if (consecutive_detach_count_ < 2) {
        mark_camera_unavailable("CAMERA_NOT_CONNECTED");
    }
}

}  // namespace igbt

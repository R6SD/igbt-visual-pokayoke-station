#include <igbt/vision_engine.hpp>

#include <algorithm>
#include <iostream>
#include <utility>

namespace igbt {

LiveCameraEngine::AutoCaptureDispatch LiveCameraEngine::evaluate_auto_capture_locked(
    int64_t current_frame_id,
    const cv::Mat& raw_label_crop
) {
    AutoCaptureDispatch dispatch{};
    if (!auto_capture_.enabled || !auto_sample_callback_) {
        return dispatch;
    }

    if (auto_capture_.captured_count >= auto_capture_.max_samples) {
        auto_capture_.enabled = false;
        return dispatch;
    }

    const int stride = std::max(1, auto_capture_.every_n_frames);
    if ((current_frame_id % stride) != 0) {
        return dispatch;
    }

    bool should_fire = true;
    cv::Mat cur_small_gray;
    const bool use_diff_gate =
        (auto_capture_.min_diff_mad > 0.0) &&
        (auto_capture_.label != "unknown_challenge") &&
        !raw_label_crop.empty();
    if (use_diff_gate) {
        cv::Mat small_bgr;
        cv::resize(raw_label_crop, small_bgr, cv::Size(64, 48), 0, 0, cv::INTER_AREA);
        cv::cvtColor(small_bgr, cur_small_gray, cv::COLOR_BGR2GRAY);
        if (!last_auto_capture_gray_small_.empty() &&
            last_auto_capture_gray_small_.size() == cur_small_gray.size()) {
            cv::Mat diff;
            cv::absdiff(cur_small_gray, last_auto_capture_gray_small_, diff);
            const double mad = cv::mean(diff)[0];
            should_fire = (mad >= auto_capture_.min_diff_mad);
        }
    }

    if (!should_fire) {
        return dispatch;
    }

    ++auto_capture_.captured_count;
    if (auto_capture_.captured_count >= auto_capture_.max_samples) {
        auto_capture_.enabled = false;
    }
    if (!cur_small_gray.empty()) {
        last_auto_capture_gray_small_ = cur_small_gray;
    }
    dispatch.fire = true;
    dispatch.config = auto_capture_;
    dispatch.callback = auto_sample_callback_;
    return dispatch;
}

void LiveCameraEngine::record_transition_and_burst_locked(
    const cv::Mat& frame,
    int64_t current_frame_id,
    double capture_ts,
    double fsm_now,
    bool changed,
    const std::string& prev_fsm,
    const std::string& active_fsm_state,
    const std::string& active_outcome,
    const std::optional<std::string>& active_reason,
    const std::optional<std::string>& active_cycle_id,
    std::string& queued_event_id,
    bool& queued_needs_evidence,
    bool& active_burst_just_started,
    std::vector<BurstDispatchItem>& bursts_to_enqueue
) {
    // Deduplicate (cycle_id, outcome, event_type) and apply 2000ms per-cycle evidence cooldown
    if (changed && cycle_callback_ && !persistence_overflow_fault_) {
        const std::string cid_key = active_cycle_id.value_or("NO_CYCLE");
        const std::string ev_type_key = active_reason.value_or(active_fsm_state);
        const std::string dedup_key = cid_key + "|" + active_outcome + "|" + ev_type_key;

        if (dedup_key != last_emitted_dedup_key_) {
            if (pending_transitions_.size() >= max_pending_transitions_) {
                persistence_overflow_fault_ = true;
                state_["fsm_state"] = "FAULT";
                state_["outcome"] = "FAULT";
                state_["result_reason"] = "PERSISTENCE_QUEUE_OVERFLOW";
                state_["view_valid"] = false;
                raw_frame_state_ = state_;
            } else {
                last_emitted_dedup_key_ = dedup_key;
                const std::string event_id = random_token_hex(16);
                json queued_snap = state_;
                queued_snap["transition_event_id"] = event_id;

                bool attach_evidence = false;
                if (active_outcome == "ALARM") {
                    const auto it_ev = last_evidence_emit_by_cycle_.find(cid_key);
                    if (it_ev == last_evidence_emit_by_cycle_.end() ||
                        (fsm_now - it_ev->second) >= 2.0) {
                        attach_evidence = true;
                        last_evidence_emit_by_cycle_[cid_key] = fsm_now;
                        if (last_evidence_emit_by_cycle_.size() > 512) {
                            last_evidence_emit_by_cycle_.clear();
                            last_evidence_emit_by_cycle_[cid_key] = fsm_now;
                        }
                    }
                }

                PendingTransition pt{};
                pt.event_id = event_id;
                pt.snapshot = std::move(queued_snap);
                pt.prev_fsm = prev_fsm;
                pt.needs_evidence = attach_evidence;
                if (attach_evidence) {
                    pt.frame_bgr = frame.clone();
                }
                pending_transitions_.push_back(std::move(pt));
                queued_event_id = event_id;
                queued_needs_evidence = attach_evidence;
            }
        }
    }

    if (active_outcome == "ALARM" && changed) {
        if (active_burst_.active && !active_burst_.frames.empty()) {
            bursts_to_enqueue.push_back(BurstDispatchItem{
                std::move(active_burst_.cycle_id),
                std::move(active_burst_.reason),
                active_burst_.trigger_mono,
                std::move(active_burst_.frames)
            });
        }
        active_burst_ = ActiveBurstCapture{};
        active_burst_.active = true;
        active_burst_.cycle_id = active_cycle_id.value_or("LIVE_ALARM");
        active_burst_.reason = active_reason.value_or("ALARM");
        active_burst_.trigger_mono = fsm_now;
        active_burst_.post_frames_remaining = 10;
        active_burst_.frames = pre_trigger_ring_.snapshot_ordered();
        if (active_burst_.frames.empty() || active_burst_.frames.back().frame_id != current_frame_id) {
            active_burst_.frames.push_back(BufferedFrame{current_frame_id, capture_ts, frame.clone()});
        }
        active_burst_just_started = true;
    }
}

void LiveCameraEngine::advance_active_burst_locked(
    const cv::Mat& frame,
    int64_t current_frame_id,
    double capture_ts,
    bool active_burst_just_started,
    std::vector<BurstDispatchItem>& bursts_to_enqueue
) {
    if (!active_burst_.active || active_burst_just_started || (current_frame_id % 5) != 0) {
        return;
    }

    active_burst_.frames.push_back(BufferedFrame{current_frame_id, capture_ts, frame.clone()});
    --active_burst_.post_frames_remaining;
    if (active_burst_.post_frames_remaining <= 0) {
        bursts_to_enqueue.push_back(BurstDispatchItem{
            std::move(active_burst_.cycle_id),
            std::move(active_burst_.reason),
            active_burst_.trigger_mono,
            std::move(active_burst_.frames)
        });
        active_burst_ = ActiveBurstCapture{};
    }
}

void LiveCameraEngine::publish_hud_and_flush_outputs(
    const cv::Mat& frame,
    const ROISet& rois,
    const TrackResult& tr,
    const ClassificationResult& cls,
    const ContactCandidate& tracked,
    const cv::Mat& raw_label_crop,
    const Box& eval_box,
    bool view_valid,
    bool hud_bare_violation,
    bool hud_alarm_latched,
    const std::string& work_mode_now,
    bool show_aux_now,
    const std::string& queued_event_id,
    bool queued_needs_evidence,
    std::vector<BurstDispatchItem>& bursts_to_enqueue,
    const AutoCaptureDispatch& auto_dispatch
) {
    for (auto& b : bursts_to_enqueue) {
        async_evidence_writer_.enqueue_burst(
            b.cycle_id,
            b.reason,
            std::move(b.frames),
            b.trigger_mono
        );
    }

    // Invoke skip-frame auto-sample callback outside mutex_ so dataset I/O never stalls streams
    if (auto_dispatch.fire && auto_dispatch.callback) {
        try {
            const std::string sample_pipe =
                (cls.pipe_color == "blue" || cls.pipe_color == "yellow")
                    ? cls.pipe_color
                    : auto_dispatch.config.pipe_color;
            auto_dispatch.callback(
                frame,
                raw_label_crop,
                auto_dispatch.config.label,
                sample_pipe,
                auto_dispatch.config.physical_tube_id,
                "AUTO_SKIP_CAPTURE",
                eval_box
            );
        } catch (const std::exception& ex) {
            std::cerr << "[IGBT-C++20] Auto-capture callback failed: " << ex.what() << std::endl;
        } catch (...) {
            std::cerr << "[IGBT-C++20] Auto-capture callback failed with unknown exception" << std::endl;
        }
    }

    try {
        auto [hud_bytes, crop_bytes, raw_crop] = draw_hud(
            frame,
            rois,
            tr.tube_box,
            tr.label_box,
            tr.left_glove,
            tr.right_glove,
            tr.bare_hand,
            tracked.hand_contact_candidate,
            hud_bare_violation,
            hud_alarm_latched,
            tr.target_locked,
            view_valid,
            cls.label_status,
            cls.confidence,
            work_mode_now,
            show_aux_now,
            &tr.tube_align
        );

        {
            std::lock_guard<std::mutex> lk(mutex_);
            hud_jpeg_ = std::move(hud_bytes);
            crop_jpeg_ = std::move(crop_bytes);
            last_tracked_crop_ = std::move(raw_crop);
            ++hud_seq_;
            ++crop_seq_;
            if (!queued_event_id.empty() && queued_needs_evidence && !hud_jpeg_.empty()) {
                for (auto& item : pending_transitions_) {
                    if (item.event_id == queued_event_id) {
                        item.evidence_jpeg = hud_jpeg_;
                        item.frame_bgr.release();
                        break;
                    }
                }
            }
        }
        frame_cv_.notify_all();
    } catch (...) {
        std::vector<uint8_t> fb_bytes;
        cv::imencode(".jpg", frame, fb_bytes, {cv::IMWRITE_JPEG_QUALITY, 80});
        {
            std::lock_guard<std::mutex> lk(mutex_);
            if (!fb_bytes.empty()) {
                hud_jpeg_ = std::move(fb_bytes);
                ++hud_seq_;
                if (!queued_event_id.empty() && queued_needs_evidence) {
                    for (auto& item : pending_transitions_) {
                        if (item.event_id == queued_event_id) {
                            item.evidence_jpeg = hud_jpeg_;
                            item.frame_bgr.release();
                            break;
                        }
                    }
                }
            }
            crop_jpeg_.clear();
        }
        frame_cv_.notify_all();
    }

    flush_pending_transitions();
}

}  // namespace igbt

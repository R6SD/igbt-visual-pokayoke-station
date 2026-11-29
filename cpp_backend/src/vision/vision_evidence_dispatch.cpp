#include <igbt/vision_engine.hpp>

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <iostream>
#include <utility>

namespace igbt {

evidence::WatermarkMetadata LiveCameraEngine::build_watermark_meta_locked(
    const std::string& cycle_id,
    const std::string& outcome,
    const std::string& reason
) const {
    evidence::WatermarkMetadata meta;
    meta.timestamp_local_ms = evidence::format_local_timestamp_ms();
    meta.lan_ip = network_identity_.resolved_ip;
    meta.ip_drift = network_identity_.ip_drift_detected;
    meta.line_name = evidence_policy_.line_name;
    meta.station_id = evidence_policy_.station_id;
    meta.operator_id = evidence_policy_.operator_id;
    meta.cycle_id = cycle_id;
    meta.lot_id = active_lot_id_;
    meta.outcome = outcome;
    meta.reason = reason;
    return meta;
}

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

    // Blur quality gate: skip motion-blurred crops before dedup/saving
    if (!raw_label_crop.empty() && auto_capture_.label != "unknown_challenge") {
        cv::Mat blur_gray;
        if (raw_label_crop.channels() == 3) {
            cv::cvtColor(raw_label_crop, blur_gray, cv::COLOR_BGR2GRAY);
        } else {
            blur_gray = raw_label_crop;
        }
        cv::Mat lap;
        cv::Laplacian(blur_gray, lap, CV_64F);
        cv::Scalar lap_mean;
        cv::Scalar lap_stddev;
        cv::meanStdDev(lap, lap_mean, lap_stddev);
        const double lap_var = lap_stddev[0] * lap_stddev[0];
        if (lap_var < 18.0) {
            return dispatch;
        }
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
                std::move(active_burst_.frames),
                std::move(active_burst_.policy),
                std::move(active_burst_.watermark_meta),
                active_burst_.input_fps
            });
        }
        active_burst_ = ActiveBurstCapture{};
        active_burst_.active = true;
        active_burst_.cycle_id = active_cycle_id.value_or("LIVE_ALARM");
        active_burst_.reason = active_reason.value_or("ALARM");
        active_burst_.trigger_mono = fsm_now;
        active_burst_.post_frames_remaining = burst_post_frames_;
        active_burst_.policy = evidence_policy_;
        active_burst_.watermark_meta = build_watermark_meta_locked(
            active_burst_.cycle_id,
            active_outcome,
            active_burst_.reason
        );
        active_burst_.input_fps = burst_input_fps_;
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
    const int stride = std::max(1, burst_stride_);
    if (!active_burst_.active || active_burst_just_started || (current_frame_id % stride) != 0) {
        return;
    }

    active_burst_.frames.push_back(BufferedFrame{current_frame_id, capture_ts, frame.clone()});
    --active_burst_.post_frames_remaining;
    if (active_burst_.post_frames_remaining <= 0) {
        bursts_to_enqueue.push_back(BurstDispatchItem{
            std::move(active_burst_.cycle_id),
            std::move(active_burst_.reason),
            active_burst_.trigger_mono,
            std::move(active_burst_.frames),
            std::move(active_burst_.policy),
            std::move(active_burst_.watermark_meta),
            active_burst_.input_fps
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
            b.trigger_mono,
            std::move(b.policy),
            std::move(b.watermark_meta),
            b.input_fps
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
        }
        if (!queued_event_id.empty() && queued_needs_evidence) {
            std::vector<uint8_t> watermarked_ev;
            evidence::StationEvidencePolicy wm_policy;
            evidence::WatermarkMetadata wm_meta;
            std::vector<uint8_t> hud_copy;
            {
                std::lock_guard<std::mutex> lk(mutex_);
                wm_policy = evidence_policy_;
                hud_copy = hud_jpeg_;
                for (const auto& item : pending_transitions_) {
                    if (item.event_id == queued_event_id) {
                        wm_meta = build_watermark_meta_locked(
                            item.snapshot.value("cycle_id", std::string("")),
                            item.snapshot.value("outcome", std::string("ALARM")),
                            item.snapshot.value("result_reason", std::string("ALARM"))
                        );
                        break;
                    }
                }
            }
            if (wm_policy.watermark_enabled) {
                cv::Mat ev_mat;
                if (!hud_copy.empty()) {
                    ev_mat = cv::imdecode(hud_copy, cv::IMREAD_COLOR);
                }
                if (ev_mat.empty() && !frame.empty()) {
                    ev_mat = frame.clone();
                }
                if (!ev_mat.empty()) {
                    evidence::burn_traceability_watermark(ev_mat, wm_policy, wm_meta);
                    cv::imencode(".jpg", ev_mat, watermarked_ev, {cv::IMWRITE_JPEG_QUALITY, 90});
                }
            }
            if (watermarked_ev.empty()) {
                watermarked_ev = std::move(hud_copy);
            }
            std::lock_guard<std::mutex> lk(mutex_);
            for (auto& item : pending_transitions_) {
                if (item.event_id == queued_event_id && !watermarked_ev.empty()) {
                    item.evidence_jpeg = std::move(watermarked_ev);
                    item.frame_bgr.release();
                    break;
                }
            }
        }
        frame_cv_.notify_all();
    } catch (...) {
        std::vector<uint8_t> fb_bytes;
        cv::imencode(".jpg", frame, fb_bytes, {cv::IMWRITE_JPEG_QUALITY, 80});
        std::vector<uint8_t> watermarked_fb;
        if (!queued_event_id.empty() && queued_needs_evidence && !frame.empty()) {
            evidence::StationEvidencePolicy wm_policy;
            evidence::WatermarkMetadata wm_meta;
            {
                std::lock_guard<std::mutex> lk(mutex_);
                wm_policy = evidence_policy_;
                for (const auto& item : pending_transitions_) {
                    if (item.event_id == queued_event_id) {
                        wm_meta = build_watermark_meta_locked(
                            item.snapshot.value("cycle_id", std::string("")),
                            item.snapshot.value("outcome", std::string("ALARM")),
                            item.snapshot.value("result_reason", std::string("ALARM"))
                        );
                        break;
                    }
                }
            }
            if (wm_policy.watermark_enabled) {
                cv::Mat ev_mat = frame.clone();
                evidence::burn_traceability_watermark(ev_mat, wm_policy, wm_meta);
                cv::imencode(".jpg", ev_mat, watermarked_fb, {cv::IMWRITE_JPEG_QUALITY, 85});
            }
        }
        {
            std::lock_guard<std::mutex> lk(mutex_);
            if (!fb_bytes.empty()) {
                hud_jpeg_ = std::move(fb_bytes);
                ++hud_seq_;
                if (!queued_event_id.empty() && queued_needs_evidence) {
                    const auto& chosen = !watermarked_fb.empty() ? watermarked_fb : hud_jpeg_;
                    for (auto& item : pending_transitions_) {
                        if (item.event_id == queued_event_id) {
                            item.evidence_jpeg = chosen;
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

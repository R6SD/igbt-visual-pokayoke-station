#include "http_internal.hpp"
#include <igbt/evidence/evidence_policy.hpp>
#include <igbt/evidence/ffmpeg_video_encoder.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <set>
#include <string>
#include <vector>

namespace igbt {

using http_internal::get_int_query;
using http_internal::get_opt_header;
using http_internal::parse_json_body_or_throw;
using http_internal::send_json;
using http_internal::wrap_handler;

void StationHttpServer::wire_camera_callbacks() {
    camera_.set_evidence_root(db_.evidence_root());
    camera_.set_config_loader([this]() { return db_.get_config(); });
    camera_.update_config(db_.get_config());
    {
        const json saved_optics = db_.get_camera_optics();
        camera_.set_camera_optics(
            camera_optics_from_json(saved_optics),
            saved_optics.value("calibrated", false)
        );
    }
    {
        const auto policy = evidence::evidence_policy_from_json(db_.get_evidence_policy());
        const auto net_snapshot = evidence::resolve_network_identity(policy);
        camera_.set_evidence_policy(policy, net_snapshot);
        if (const auto lot = db_.mes_get_active_lot(); lot.has_value()) {
            camera_.set_active_lot_id(lot->value("lot_id", std::string("")));
        }
    }
    camera_.set_video_archived_callback(
        [this](const std::string& cycle_id,
               const std::string& relpath,
               const std::string& mime_type,
               const std::string& sha256_hex_str,
               int frame_count,
               const json& meta) {
            try {
                (void)db_.register_burst_video_evidence(
                    cycle_id,
                    relpath,
                    mime_type,
                    sha256_hex_str,
                    frame_count,
                    meta
                );
            } catch (const std::exception& exc) {
                std::fprintf(
                    stderr,
                    "[StationHttpServer] Failed to register burst video evidence: %s\n",
                    exc.what()
                );
            }
        }
    );
    camera_.set_optics_persist_callback([this](const CameraOpticsConfig& cfg) {
        try {
            db_.save_camera_optics(camera_optics_to_json(cfg), "auto-anti-glare");
        } catch (const std::exception& exc) {
            std::fprintf(stderr, "[StationHttpServer] Failed to persist auto camera optics: %s\n", exc.what());
        }
    });
    camera_.set_cycle_callback(
        [this](const json& snap, const std::optional<std::string>& prev_fsm, const std::vector<uint8_t>& ev_jpg) {
            const std::string obs_pipe =
                (snap.is_object() && snap.contains("pipe_color") && snap["pipe_color"].is_string())
                    ? snap["pipe_color"].get<std::string>()
                    : "";
            const bool pipe_mismatch = mes_worker_ && mes_worker_->check_pipe_color_mismatch(obs_pipe);
            const bool mes_blocking_before = mes_worker_ && mes_worker_->is_blocking();
            std::optional<MesOutboxEnqueueRequest> mes_req;
            if (mes_worker_) {
                const json ood_st = camera_.label_ood_status_json();
                std::string m_sha =
                    (ood_st.is_object() && ood_st.contains("model_sha256") && ood_st["model_sha256"].is_string())
                        ? ood_st["model_sha256"].get<std::string>()
                        : "";
                if (m_sha.empty()) {
                    m_sha = (snap.is_object() && snap.contains("model_version") && snap["model_version"].is_string())
                                ? snap["model_version"].get<std::string>()
                                : "heuristic";
                }
                mes_req = mes_worker_->prepare_cycle_outbox_request(snap, m_sha);
            }

            const bool saved = db_.record_live_transition(snap, prev_fsm, ev_jpg, mes_req);
            if (saved && mes_req.has_value() && mes_worker_) {
                mes_worker_->notify_outbox_enqueued();
                mes_worker_->evaluate_offline_policy_now();
            }

            const std::string outcome = snap.value("outcome", "");
            if (outcome == "PASS" || outcome == "ALARM") {
                std::optional<double> ood_energy;
                if (snap.contains("ood_energy") && snap["ood_energy"].is_number()) {
                    const double v = snap["ood_energy"].get<double>();
                    if (std::isfinite(v)) ood_energy = v;
                }
                std::optional<double> ood_maha;
                if (snap.contains("ood_mahalanobis") && snap["ood_mahalanobis"].is_number()) {
                    const double v = snap["ood_mahalanobis"].get<double>();
                    if (std::isfinite(v)) ood_maha = v;
                }
                (void)red_rabbit_.try_consume_live_verdict(
                    outcome,
                    snap.value("latest_evidence_url", ""),
                    ood_energy,
                    ood_maha
                );
            }
            if (interlock_) {
                const DioHealthStatus dio = interlock_->health_status();
                InterlockSignal sig = InterlockSignal::LOCKED;
                if (dio.fault_locked) {
                    sig = InterlockSignal::FAULT_HALT;
                } else if (outcome == "ALARM" ||
                           red_rabbit_.state() == RedRabbitState::CHALLENGE_HARD_LOCK ||
                           (mes_worker_ && mes_worker_->is_recall_locked()) ||
                           pipe_mismatch) {
                    sig = InterlockSignal::ALARM_LATCHED;
                } else if (!is_red_rabbit_effectively_blocking() &&
                           !mes_blocking_before &&
                           outcome == "PASS" &&
                           snap.value("view_valid", false)) {
                    sig = InterlockSignal::PASS_ALLOW;
                }
                interlock_->set_interlock(sig);
            }
            return saved;
        }
    );

    camera_.set_auto_sample_callback(
        [this](const cv::Mat& frame_bgr,
               const cv::Mat& crop_bgr,
               const std::string& label,
               const std::string& pipe_color,
               const std::string& physical_tube_id,
               const std::string& batch_id,
               std::optional<Box> frame_box) {
            try {
                training_.capture_sample(
                    frame_bgr,
                    crop_bgr,
                    label,
                    pipe_color,
                    physical_tube_id,
                    batch_id,
                    frame_box
                );
            } catch (const std::exception& exc) {
                std::fprintf(stderr, "[StationHttpServer] Auto sample capture skipped: %s\n", exc.what());
            }
        }
    );

    camera_.set_hard_case_callback(
        [this](const cv::Mat& crop_bgr,
               const std::string& predicted_label,
               double confidence,
               const std::string& reason,
               const std::string& pipe_color,
               std::optional<Box> frame_box) {
            try {
                training_.enqueue_inbox_item(
                    crop_bgr,
                    predicted_label,
                    confidence,
                    reason,
                    pipe_color,
                    frame_box
                );
            } catch (const std::exception& exc) {
                std::fprintf(stderr, "[StationHttpServer] Hard-case inbox enqueue skipped: %s\n", exc.what());
            }
        }
    );
}

json StationHttpServer::apply_validity_gate(json state) {
    if (!state.is_object()) state = json::object();
    state["mode"] = "shadow";
    state["interlock_output_enabled"] = false;
    if (state.value("outcome", "") == "PASS") {
        const bool view_ok = state.contains("view_valid") && state["view_valid"].is_boolean() && state["view_valid"].get<bool>();
        const bool qual_ok = state.contains("quality_ok") && state["quality_ok"].is_boolean() && state["quality_ok"].get<bool>();
        const bool cam_ok = state.value("camera_status", "") == "ONLINE";
        const bool lbl_ok = state.value("label_status", "unknown") != "unknown";
        const bool fsm_ok = state.value("fsm_state", "") == "PASS";
        if (!view_ok || !qual_ok || !cam_ok || !lbl_ok || !fsm_ok) {
            state["outcome"] = view_ok ? "ALARM" : "VIEW_INVALID";
            state["result_reason"] = "SHADOW_PASS_REJECTED_MISSING_VALID_EVIDENCE";
        }
    }
    return state;
}

json StationHttpServer::build_offline_live_state() const {
    json state = camera_.get_state_json();
    if (!state.is_object()) state = StationDatabase::default_station_state();
    state["mode"] = "shadow";
    state["interlock_output_enabled"] = false;
    state["online"] = false;
    state["camera_online"] = false;
    std::string cur_status = state.value("camera_status", "NOT_CONNECTED");
    state["camera_status"] = (cur_status == "ONLINE") ? "OFFLINE" : (cur_status.empty() ? "NOT_CONNECTED" : cur_status);
    state["fps"] = 0.0;
    state["view_valid"] = false;
    state["quality_ok"] = false;

    std::vector<std::string> reasons;
    if (state.contains("view_valid_reasons") && state["view_valid_reasons"].is_array()) {
        for (const auto& item : state["view_valid_reasons"]) {
            if (item.is_string()) reasons.push_back(item.get<std::string>());
        }
    }
    if (std::find(reasons.begin(), reasons.end(), "CAMERA_NOT_CONNECTED") == reasons.end() &&
        std::find(reasons.begin(), reasons.end(), "CAMERA_OFFLINE") == reasons.end()) {
        reasons.insert(reasons.begin(), "CAMERA_NOT_CONNECTED");
    }
    state["view_valid_reasons"] = reasons;
    state["label_status"] = "unknown";
    state["label_confidence"] = nullptr;
    state["c_timer_ms"] = 0;

    const bool alarm_latched = state.value("alarm_latched", false) || state.value("outcome", "") == "ALARM";
    if (alarm_latched) {
        state["outcome"] = "ALARM";
        state["fsm_state"] = "ALARM";
    } else {
        state["outcome"] = "VIEW_INVALID";
        state["fsm_state"] = "VIEW_INVALID";
        state["result_reason"] = "CAMERA_NOT_CONNECTED";
    }

    state.erase("live_stream_url");
    state.erase("live_crop_url");
    state["mirror_horizontal"] = camera_.get_mirror_horizontal();
    state["work_mode"] = camera_.get_work_mode();
    state["auto_capture"] = camera_.get_auto_capture().to_json();
    state["camera_optics"] = camera_.get_camera_optics_json();
    state["engine"] = "cpp20";
    if (!state.contains("updated_at_utc") || state["updated_at_utc"].is_null()) {
        state["updated_at_utc"] = utc_now_iso();
    }
    return apply_validity_gate(std::move(state));
}

bool StationHttpServer::is_red_rabbit_effectively_blocking() const {
    const RedRabbitState rr_state = red_rabbit_.state();
    if (rr_state == RedRabbitState::PROD_READY) {
        return false;
    }
    if (rr_state == RedRabbitState::CHALLENGE_HARD_LOCK) {
        return true;
    }
    return !(camera_.get_work_mode() == "debug" && debug_bypass_red_rabbit_.load());
}

json StationHttpServer::build_effective_red_rabbit_status() {
    json rr = red_rabbit_.status_json();
    const bool raw_blocking = rr.value("blocking", true);
    const bool hard_locked = rr.value("hard_locked", false);
    const bool bypass_enabled = debug_bypass_red_rabbit_.load();
    const bool bypassed_in_debug =
        (camera_.get_work_mode() == "debug") && bypass_enabled && raw_blocking && !hard_locked;
    rr["debug_bypass_enabled"] = bypass_enabled;
    rr["bypassed_in_debug"] = bypassed_in_debug;
    rr["blocking"] = raw_blocking && !bypassed_in_debug;
    return rr;
}

json StationHttpServer::build_current_state_response() {
    const json rr = build_effective_red_rabbit_status();
    const bool rr_blocking = rr.value("blocking", true);
    const std::string rr_block_reason =
        rr.value("hard_locked", false) ? "RED_RABBIT_HARD_LOCK" : "RED_RABBIT_CHALLENGE_REQUIRED";
    const DioHealthStatus dio = interlock_ ? interlock_->health_status() : DioHealthStatus{};
    const json dio_json = dio_health_to_json(dio);
    const json mes = mes_worker_ ? mes_worker_->status_json() : json::object();
    if (mes.contains("active_lot") && mes["active_lot"].is_object()) {
        camera_.set_active_lot_id(mes["active_lot"].value("lot_id", std::string("")));
    } else {
        camera_.set_active_lot_id("");
    }
    const json cam_policy_state = camera_.get_state_json();
    const bool mes_enabled = mes.value("enabled", false);
    const bool mes_blocking = mes_enabled && mes.value("blocking", false);
    const bool mes_recall_locked = mes_enabled && mes.value("recall_locked", false);
    const bool mes_offline_locked = mes_enabled && mes.value("offline_locked", false);
    const std::string mes_block_reason = mes.value("block_reason", "");

    auto attach_red_rabbit = [&](json st, bool override_pass) -> json {
        const std::string obs_pipe =
            (st.is_object() && st.contains("pipe_color") && st["pipe_color"].is_string())
                ? st["pipe_color"].get<std::string>()
                : "";
        const bool pipe_mismatch = mes_worker_ && mes_worker_->check_pipe_color_mismatch(obs_pipe);
        const std::string cur_outcome =
            (st.is_object() && st.contains("outcome") && st["outcome"].is_string())
                ? st["outcome"].get<std::string>()
                : "";

        st["red_rabbit"] = rr;
        st["red_rabbit_blocking"] = rr_blocking;
        st["hal_dio"] = dio_json;
        st["hardware_fault_locked"] = dio.fault_locked;
        st["mes"] = mes;
        st["mes_blocking"] = mes_blocking;
        st["mes_recall_locked"] = mes_recall_locked;
        st["mes_offline_locked"] = mes_offline_locked;
        st["mes_block_reason"] = mes_block_reason;
        st["mes_pipe_color_mismatch"] = pipe_mismatch;
        if (cam_policy_state.contains("station_identity") && cam_policy_state["station_identity"].is_object()) {
            st["station_identity"] = cam_policy_state["station_identity"];
        }
        if (cam_policy_state.contains("evidence_policy") && cam_policy_state["evidence_policy"].is_object()) {
            st["evidence_policy"] = cam_policy_state["evidence_policy"];
        }
        if (cam_policy_state.contains("operator_anon_id") && cam_policy_state["operator_anon_id"].is_string()) {
            st["operator_anon_id"] = cam_policy_state["operator_anon_id"];
        }

        if (override_pass) {
            if (dio.fault_locked) {
                st["interlock_output_enabled"] = false;
                st["outcome"] = "FAULT";
                st["fsm_state"] = "FAULT";
                st["result_reason"] = dio.fault_reason.empty() ? "MODBUS_WATCHDOG_TIMEOUT" : dio.fault_reason;
            } else if (mes_recall_locked) {
                st["interlock_output_enabled"] = false;
                st["outcome"] = "ALARM";
                st["result_reason"] = mes_block_reason.empty() ? "MES_LOT_HOLD_RECALL" : mes_block_reason;
            } else if (rr_blocking) {
                st["interlock_output_enabled"] = false;
                if (cur_outcome == "PASS") {
                    st["outcome"] = "ALARM";
                    st["result_reason"] = rr_block_reason;
                }
            } else if (mes_blocking) {
                st["interlock_output_enabled"] = false;
                if (cur_outcome == "PASS") {
                    st["outcome"] = "ALARM";
                    st["result_reason"] = mes_block_reason.empty() ? "MES_HEARTBEAT_TIMEOUT" : mes_block_reason;
                }
            } else if (pipe_mismatch) {
                st["interlock_output_enabled"] = false;
                if (cur_outcome == "PASS") {
                    st["outcome"] = "ALARM";
                    st["result_reason"] = "MES_PIPE_COLOR_MISMATCH";
                }
            } else if (dio.configured && dio.hardware_ready) {
                st["mode"] = "hardware_interlock";
                st["interlock_output_enabled"] = true;
            }
        }
        return st;
    };

    double sim_until = 0.0;
    {
        std::lock_guard<std::mutex> lk(state_mutex_);
        sim_until = sim_override_until_mono_;
    }
    const bool in_sim_override = monotonic_seconds() < sim_until;
    const bool cam_online = camera_.camera_online();

    if (cam_online && !in_sim_override) {
        json live = apply_validity_gate(camera_.get_state_json());
        live["online"] = true;
        live["mirror_horizontal"] = camera_.get_mirror_horizontal();
        live["work_mode"] = camera_.get_work_mode();
        live["auto_capture"] = camera_.get_auto_capture().to_json();
        live["engine"] = "cpp20";
        live["live_stream_url"] = "/api/camera/stream";
        live["live_crop_url"] = "/api/camera/stream_crop";
        return db_.attach_latest_evidence_and_summary(attach_red_rabbit(std::move(live), true));
    }

    json persisted = db_.get_persisted_station_state();
    const bool live_enabled = camera_.is_running() || options_.enable_live_camera ||
                              auth_.get_env_value("IGBT_ENABLE_LIVE_CAMERA") == "1";
    const std::string cyc_id = persisted.contains("cycle_id") && persisted["cycle_id"].is_string()
                                   ? persisted["cycle_id"].get<std::string>()
                                   : "";
    const bool persisted_is_live = persisted.value("state_source", "") == "live" ||
                                   persisted.value("live_stream_url", "") == "/api/camera/stream" ||
                                   cyc_id.rfind("LIVE_", 0) == 0;

    if (!cam_online && !in_sim_override && (live_enabled || persisted_is_live)) {
        return db_.attach_latest_evidence_and_summary(attach_red_rabbit(build_offline_live_state(), true));
    }

    json state = apply_validity_gate(std::move(persisted));
    state["mirror_horizontal"] = camera_.get_mirror_horizontal();
    state["work_mode"] = camera_.get_work_mode();
    state["auto_capture"] = camera_.get_auto_capture().to_json();
    state["camera_optics"] = camera_.get_camera_optics_json();
    state["engine"] = "cpp20";
    state["online"] = cam_online || state.value("camera_status", "") == "ONLINE";
    if (cam_online) {
        state["live_stream_url"] = "/api/camera/stream";
        state["live_crop_url"] = "/api/camera/stream_crop";
    } else {
        state.erase("live_stream_url");
        state.erase("live_crop_url");
    }
    return db_.attach_latest_evidence_and_summary(attach_red_rabbit(std::move(state), !in_sim_override));
}

void StationHttpServer::register_station_routes() {
    svr_.Get("/api/health", wrap_handler([this](const httplib::Request&, httplib::Response& res) {
        const DioHealthStatus dio = interlock_ ? interlock_->health_status() : DioHealthStatus{};
        const bool hw_interlock_active = dio.configured && dio.hardware_ready && !dio.fault_locked;
        send_json(res, 200, json{
            {"status", "ok"},
            {"host_policy", "loopback_only"},
            {"mode", hw_interlock_active ? "hardware_interlock" : "shadow"},
            {"interlock_output_enabled", hw_interlock_active},
            {"interlock_backend", interlock_ ? interlock_->backend_name() : "shadow_noop"},
            {"interlock_hardware_ready", dio.hardware_ready},
            {"interlock_fault_locked", dio.fault_locked},
            {"mes_connected", mes_worker_ && mes_worker_->is_connected()},
            {"engine", "cpp20"}
        });
    }));

    svr_.Get("/api/diagnostics/runtime", wrap_handler([this](const httplib::Request&, httplib::Response& res) {
        const json cam_state = camera_.get_state_json();
        const DioHealthStatus dio = interlock_ ? interlock_->health_status() : DioHealthStatus{};
        send_json(res, 200, json{
            {"async_evidence", camera_.async_evidence_stats()},
            {"db_pragmas", db_.pragma_diagnostics()},
            {"hardware_3a", cam_state.value("hardware_3a", json::object())},
            {"camera_optics", camera_.get_camera_optics_json()},
            {"station_identity", cam_state.value("station_identity", json::object())},
            {"evidence_policy", cam_state.value("evidence_policy", json::object())},
            {"ffmpeg", evidence::probe_ffmpeg_capabilities(false).to_json()},
            {"red_rabbit", build_effective_red_rabbit_status()},
            {"hal_dio", dio_health_to_json(dio)},
            {"mes", mes_worker_ ? mes_worker_->status_json() : json::object()},
            {"tube_alignment", camera_.tube_alignment_status_json()},
            {"hand_glove_detector", camera_.hand_glove_detector_status_json()},
            {"label_ood_classifier", camera_.label_ood_status_json()}
        });
    }));

    svr_.Get("/api/vision/pipeline_status", wrap_handler([this](const httplib::Request&, httplib::Response& res) {
        send_json(res, 200, json{
            {"tube_alignment", camera_.tube_alignment_status_json()},
            {"hand_glove_detector", camera_.hand_glove_detector_status_json()},
            {"label_ood_classifier", camera_.label_ood_status_json()}
        });
    }));

    svr_.Get("/api/auth/status", wrap_handler([this](const httplib::Request&, httplib::Response& res) {
        send_json(res, 200, auth_.status_json());
    }));

    svr_.Post("/api/auth/verify", wrap_handler([this](const httplib::Request& req, httplib::Response& res) {
        const json body = parse_json_body_or_throw(req);
        if (!body.is_object() || body.size() != 1 || !body.contains("passcode") || !body["passcode"].is_string()) {
            throw DatabaseHttpError(422, "INVALID_AUTH_VERIFY_PAYLOAD");
        }
        send_json(res, 200, auth_.verify_passcode(body["passcode"].get<std::string>()));
    }));

    svr_.Get("/api/state", wrap_handler([this](const httplib::Request&, httplib::Response& res) {
        send_json(res, 200, build_current_state_response());
    }));

    svr_.Get("/api/camera/frame.jpg", wrap_handler([this](const httplib::Request&, httplib::Response& res) {
        auto jpg = camera_.get_raw_frame_jpeg(92);
        if (jpg.empty()) {
            throw DatabaseHttpError(503, "LIVE_CAMERA_FRAME_UNAVAILABLE");
        }
        res.status = 200;
        res.set_header("Cache-Control", "no-store");
        res.set_content(reinterpret_cast<const char*>(jpg.data()), jpg.size(), "image/jpeg");
    }));

    svr_.Get("/api/camera/devices", wrap_handler([this](const httplib::Request& req, httplib::Response& res) {
        bool rescan = true;
        if (req.has_param("rescan")) {
            const std::string val = req.get_param_value("rescan");
            rescan = (val != "0" && val != "false" && val != "FALSE");
        }
        send_json(res, 200, camera_.list_camera_devices(rescan));
    }));

    svr_.Post("/api/camera/select", wrap_handler([this](const httplib::Request& req, httplib::Response& res) {
        const std::string actor = auth_.require_admin_token(get_opt_header(req, "X-Admin-Token"));
        const json body = parse_json_body_or_throw(req);
        if (!body.is_object()) {
            throw DatabaseHttpError(422, "INVALID_CAMERA_SELECT_PAYLOAD");
        }
        static const std::set<std::string> kAllowed = {"device_path", "width", "height"};
        for (auto it = body.begin(); it != body.end(); ++it) {
            if (kAllowed.find(it.key()) == kAllowed.end()) {
                throw DatabaseHttpError(422, "EXTRA_FIELD_FORBIDDEN:" + it.key());
            }
        }
        if (!body.contains("device_path") || !body["device_path"].is_string()) {
            throw DatabaseHttpError(422, "INVALID_CAMERA_DEVICE_PATH");
        }
        const std::string device_path = body["device_path"].get<std::string>();
        if (device_path.empty() || device_path.size() > 512) {
            throw DatabaseHttpError(422, "INVALID_CAMERA_DEVICE_PATH");
        }

        const json cur_cfg = db_.get_config();
        int width = cur_cfg.value("camera_width", kDefaultCameraWidth);
        int height = cur_cfg.value("camera_height", kDefaultCameraHeight);
        if (body.contains("width")) {
            if (!body["width"].is_number_integer() || body["width"].is_boolean()) {
                throw DatabaseHttpError(422, "INVALID_CAMERA_WIDTH");
            }
            width = body["width"].get<int>();
        }
        if (body.contains("height")) {
            if (!body["height"].is_number_integer() || body["height"].is_boolean()) {
                throw DatabaseHttpError(422, "INVALID_CAMERA_HEIGHT");
            }
            height = body["height"].get<int>();
        }
        if (width < 320 || width > 3840 || height < 240 || height > 2160) {
            throw DatabaseHttpError(422, "CAMERA_DIMENSIONS_OUT_OF_RANGE");
        }

        const json saved_cfg = db_.update_camera_binding(device_path, width, height, actor);
        const json selected = camera_.select_camera_device(device_path, width, height);
        camera_.update_config(saved_cfg);
        send_json(res, 200, json{
            {"selected", selected},
            {"config", saved_cfg},
            {"devices", camera_.list_camera_devices(false)}
        });
    }));

    svr_.Post("/api/camera/capture", wrap_handler([this](const httplib::Request& req, httplib::Response& res) {
        auth_.require_admin_token(get_opt_header(req, "X-Admin-Token"));
        auto snap = camera_.get_atomic_capture(std::nullopt, false);
        if (!snap.has_frame() || snap.frame_bgr.empty()) {
            throw DatabaseHttpError(503, "当前未获取到实时摄像头画面");
        }
        const std::string cid = LiveCameraEngine::generate_live_cycle_id();
        auto jpg_bytes = camera_.encode_watermarked_jpeg(
            snap.frame_bgr,
            cid,
            snap.state.value("outcome", std::string("MANUAL")),
            snap.state.value("result_reason", std::string("MANUAL_CAPTURE")),
            92
        );
        if (jpg_bytes.empty()) {
            throw DatabaseHttpError(500, "MANUAL_CAPTURE_ENCODE_FAILED");
        }
        send_json(res, 200, db_.save_manual_capture(jpg_bytes, snap.state, cid));
    }));

    svr_.Post("/api/camera/auxiliary_rois", wrap_handler([this](const httplib::Request& req, httplib::Response& res) {
        auth_.require_admin_token(get_opt_header(req, "X-Admin-Token"));
        const json body = parse_json_body_or_throw(req);
        if (!body.is_object() || body.size() != 1 || !body.contains("show") || !body["show"].is_boolean()) {
            throw DatabaseHttpError(422, "INVALID_AUXILIARY_ROIS_PAYLOAD");
        }
        send_json(res, 200, json{{"show_auxiliary_rois", camera_.set_show_auxiliary_rois(body["show"].get<bool>())}});
    }));

    svr_.Post("/api/camera/mirror", wrap_handler([this](const httplib::Request& req, httplib::Response& res) {
        auth_.require_admin_token(get_opt_header(req, "X-Admin-Token"));
        const json body = parse_json_body_or_throw(req);
        if (!body.is_object() || body.size() != 1 || !body.contains("mirror") || !body["mirror"].is_boolean()) {
            throw DatabaseHttpError(422, "INVALID_MIRROR_PAYLOAD");
        }
        send_json(res, 200, json{{"mirror_horizontal", camera_.set_mirror_horizontal(body["mirror"].get<bool>())}});
    }));

    svr_.Post("/api/camera/work_mode", wrap_handler([this](const httplib::Request& req, httplib::Response& res) {
        auth_.require_admin_token(get_opt_header(req, "X-Admin-Token"));
        const json body = parse_json_body_or_throw(req);
        if (!body.is_object() || body.size() != 1 || !body.contains("work_mode") || !body["work_mode"].is_string()) {
            throw DatabaseHttpError(422, "INVALID_WORK_MODE_PAYLOAD");
        }
        const std::string mode = body["work_mode"].get<std::string>();
        if (mode != "debug" && mode != "strict") {
            throw DatabaseHttpError(422, "INVALID_WORK_MODE:" + mode);
        }
        send_json(res, 200, json{{"work_mode", camera_.set_work_mode(mode)}});
    }));

    svr_.Get("/api/camera/optics", wrap_handler([this](const httplib::Request&, httplib::Response& res) {
        json out = camera_.get_camera_optics_json();
        const json persisted = db_.get_camera_optics();
        out["updated_at_utc"] = persisted.value("updated_at_utc", json(nullptr));
        out["changed_by"] = persisted.value("changed_by", json(nullptr));
        send_json(res, 200, out);
    }));

    svr_.Post("/api/camera/optics", wrap_handler([this](const httplib::Request& req, httplib::Response& res) {
        const std::string actor = auth_.require_admin_token(get_opt_header(req, "X-Admin-Token"));
        const json body = parse_json_body_or_throw(req);
        const json saved = db_.save_camera_optics(body, actor);
        json out = camera_.set_camera_optics(
            camera_optics_from_json(saved),
            saved.value("calibrated", false)
        );
        red_rabbit_.trigger_challenge("MODEL_OR_OPTICS_CHANGE", "", actor);
        out["updated_at_utc"] = saved.value("updated_at_utc", json(nullptr));
        out["changed_by"] = saved.value("changed_by", json(nullptr));
        send_json(res, 200, out);
    }));

    svr_.Post("/api/camera/optics/auto_calibrate", wrap_handler([this](const httplib::Request& req, httplib::Response& res) {
        const std::string actor = auth_.require_admin_token(get_opt_header(req, "X-Admin-Token"));
        json out = camera_.trigger_anti_glare_calibration();
        red_rabbit_.trigger_challenge("MODEL_OR_OPTICS_CHANGE", "", actor);
        send_json(res, 200, json{{"triggered", true}, {"optics", std::move(out)}});
    }));

    svr_.Post("/api/runtime/simulate/:scenario", wrap_handler([this](const httplib::Request& req, httplib::Response& res) {
        auth_.require_admin_token(get_opt_header(req, "X-Admin-Token"));
        const std::string scenario = req.path_params.at("scenario");
        static const std::set<std::string> kScenarios = {
            "a_pass", "b_pass", "c_pass", "alarm", "initial_alarm",
            "bare_hand_alarm", "glare_invalid", "reset"
        };
        if (kScenarios.find(scenario) == kScenarios.end()) {
            throw DatabaseHttpError(422, "UNSUPPORTED_SCENARIO:" + scenario);
        }

        if (scenario == "reset") {
            {
                std::lock_guard<std::mutex> lk(state_mutex_);
                sim_override_until_mono_ = 0.0;
            }
            const bool cam_online = camera_.camera_online();
            json st = camera_.trigger_new_cycle();
            if (cam_online) {
                st = apply_validity_gate(std::move(st));
                st["online"] = true;
            } else {
                st = apply_validity_gate(build_offline_live_state());
                db_.set_persisted_station_state(st);
            }
            send_json(res, 200, db_.attach_latest_evidence_and_summary(std::move(st)));
            return;
        }

        if (camera_.camera_online()) {
            camera_.pause_for_simulation(10.0);
            std::lock_guard<std::mutex> lk(state_mutex_);
            sim_override_until_mono_ = monotonic_seconds() + 10.0;
        }

        SimulationRunResult run = camera_.run_simulation_scenario(scenario, options_.assets_dir);
        json gated = apply_validity_gate(run.snapshot);
        send_json(res, 200, db_.record_simulated_run(run, scenario, gated));
    }));

    svr_.Post("/api/runtime/snapshot", wrap_handler([this](const httplib::Request& req, httplib::Response& res) {
        auth_.require_station_token(get_opt_header(req, "X-Station-Token"));
        json validated = http_internal::validate_runtime_snapshot_payload(parse_json_body_or_throw(req));
        json gated = apply_validity_gate(std::move(validated));
        const bool view_ok = gated.contains("view_valid") && gated["view_valid"].is_boolean() && gated["view_valid"].get<bool>();
        if (!view_ok && gated.value("outcome", "") == "WAITING") {
            gated["outcome"] = "VIEW_INVALID";
            if (!gated.contains("result_reason") || gated["result_reason"].is_null()) {
                gated["result_reason"] = "VIEW_INVALID";
            }
        }
        send_json(res, 200, db_.record_runtime_snapshot(gated));
    }));

    svr_.Get("/api/config", wrap_handler([this](const httplib::Request&, httplib::Response& res) {
        send_json(res, 200, db_.get_config());
    }));

    svr_.Put("/api/config", wrap_handler([this](const httplib::Request& req, httplib::Response& res) {
        const std::string actor = auth_.require_admin_token(get_opt_header(req, "X-Admin-Token"));
        json updated = db_.update_config(parse_json_body_or_throw(req), actor);
        camera_.update_config(updated);
        send_json(res, 200, updated);
    }));

    svr_.Get("/api/config/history", wrap_handler([this](const httplib::Request& req, httplib::Response& res) {
        send_json(res, 200, db_.list_config_history(get_int_query(req, "limit", 50)));
    }));

    svr_.Get("/api/storage/overview", wrap_handler([this](const httplib::Request&, httplib::Response& res) {
        const json ds_stats = training_.storage_stats();
        const std::string active_ver = camera_.get_state_json().value("model_version", "");
        send_json(res, 200, db_.storage_overview(ds_stats, active_ver));
    }));

    svr_.Get("/api/system/network", wrap_handler([this](const httplib::Request&, httplib::Response& res) {
        camera_.refresh_network_identity();
        const json status = camera_.get_evidence_policy_status_json();
        const json cam_state = camera_.get_state_json();
        send_json(res, 200, json{
            {"network", status.value("network", json::object())},
            {"station_identity", cam_state.value("station_identity", json::object())},
            {"ffmpeg", evidence::probe_ffmpeg_capabilities(false).to_json()}
        });
    }));

    svr_.Get("/api/evidence/policy", wrap_handler([this](const httplib::Request&, httplib::Response& res) {
        const json policy_json = db_.get_evidence_policy();
        const auto policy = evidence::evidence_policy_from_json(policy_json);
        const auto net = evidence::resolve_network_identity(policy);
        send_json(res, 200, json{
            {"policy", policy_json},
            {"network", net.to_json()},
            {"ffmpeg", evidence::probe_ffmpeg_capabilities(false).to_json()}
        });
    }));

    svr_.Put("/api/evidence/policy", wrap_handler([this](const httplib::Request& req, httplib::Response& res) {
        const std::string actor = auth_.require_admin_token(get_opt_header(req, "X-Admin-Token"));
        const json saved = db_.save_evidence_policy(parse_json_body_or_throw(req), actor);
        const auto policy = evidence::evidence_policy_from_json(saved);
        const auto net = evidence::resolve_network_identity(policy);
        camera_.set_evidence_policy(policy, net);
        send_json(res, 200, json{
            {"policy", saved},
            {"network", net.to_json()},
            {"ffmpeg", evidence::probe_ffmpeg_capabilities(false).to_json()}
        });
    }));
}

}  // namespace igbt

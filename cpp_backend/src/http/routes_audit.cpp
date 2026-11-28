#include "http_internal.hpp"

#include <cctype>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <set>
#include <string>
#include <vector>

namespace igbt {

using http_internal::get_int_query;
using http_internal::get_opt_header;
using http_internal::is_all_digits;
using http_internal::kMaxEvidenceUploadBytes;
using http_internal::parse_json_body_or_throw;
using http_internal::send_json;
using http_internal::trim_mime_header;
using http_internal::validate_and_decode_evidence_image;
using http_internal::validate_iso_timestamp_with_tz;
using http_internal::wrap_handler;

void StationHttpServer::register_audit_routes() {
    svr_.Get("/api/cycles", wrap_handler([this](const httplib::Request& req, httplib::Response& res) {
        send_json(res, 200, db_.list_cycles(get_int_query(req, "limit", 100)));
    }));

    svr_.Post("/api/cycles/purge", wrap_handler([this](const httplib::Request& req, httplib::Response& res) {
        auth_.require_admin_token(get_opt_header(req, "X-Admin-Token"));
        const json body = parse_json_body_or_throw(req);
        if (!body.is_object() || body.size() != 2 ||
            !body.contains("scope") || !body["scope"].is_string() ||
            !body.contains("confirm") || !body["confirm"].is_boolean() ||
            body["confirm"].get<bool>() != true) {
            throw DatabaseHttpError(422, "INVALID_PURGE_REQUEST");
        }
        const std::string scope = body["scope"].get<std::string>();
        if (scope != "simulated_only" && scope != "all") {
            throw DatabaseHttpError(422, "INVALID_PURGE_SCOPE");
        }
        if (scope == "all") {
            camera_.discard_pending_transitions();
        }
        send_json(res, 200, db_.purge_cycles(scope));
    }));

    svr_.Delete("/api/cycles/:cycle_id", wrap_handler([this](const httplib::Request& req, httplib::Response& res) {
        auth_.require_admin_token(get_opt_header(req, "X-Admin-Token"));
        const std::string cycle_id = StationDatabase::validate_cycle_id(req.path_params.at("cycle_id"));
        camera_.discard_pending_transitions({cycle_id});
        send_json(res, 200, db_.delete_cycle(cycle_id));
    }));

    svr_.Get("/api/cycles/:cycle_id/events", wrap_handler([this](const httplib::Request& req, httplib::Response& res) {
        const std::string cycle_id = req.path_params.at("cycle_id");
        send_json(res, 200, db_.list_cycle_events(cycle_id, get_int_query(req, "limit", 200)));
    }));

    svr_.Post("/api/cycles/:cycle_id/evidence/:kind", wrap_handler([this](const httplib::Request& req, httplib::Response& res) {
        auth_.require_station_or_admin_token(
            get_opt_header(req, "X-Station-Token"),
            get_opt_header(req, "X-Admin-Token")
        );
        const std::string cycle_id = StationDatabase::validate_cycle_id(req.path_params.at("cycle_id"));
        const std::string kind = req.path_params.at("kind");
        static const std::set<std::string> kKinds = {"initial_label", "A", "B", "C", "anomaly"};
        if (kKinds.find(kind) == kKinds.end()) {
            throw DatabaseHttpError(422, "INVALID_EVIDENCE_KIND");
        }

        auto raw_frame_id = get_opt_header(req, "X-Frame-Id");
        auto raw_cam_meta = get_opt_header(req, "X-Camera-Metadata");
        auto raw_captured_utc = get_opt_header(req, "X-Captured-At-Utc");
        if (!raw_frame_id.has_value() || !raw_cam_meta.has_value() || !raw_captured_utc.has_value()) {
            throw DatabaseHttpError(422, "MISSING_EVIDENCE_HEADERS");
        }

        int64_t frame_id = -1;
        try {
            std::size_t pos = 0;
            frame_id = std::stoll(*raw_frame_id, &pos);
            if (pos != raw_frame_id->size() || frame_id < 0) {
                throw DatabaseHttpError(422, "INVALID_X_FRAME_ID");
            }
        } catch (const DatabaseHttpError&) {
            throw;
        } catch (...) {
            throw DatabaseHttpError(422, "INVALID_X_FRAME_ID");
        }

        std::optional<double> cap_mono;
        if (auto raw_mono = get_opt_header(req, "X-Capture-Monotonic-S"); raw_mono.has_value() && !raw_mono->empty()) {
            try {
                std::size_t pos = 0;
                double v = std::stod(*raw_mono, &pos);
                if (pos != raw_mono->size() || !std::isfinite(v)) {
                    throw DatabaseHttpError(422, "INVALID_X_CAPTURE_MONOTONIC_S");
                }
                cap_mono = v;
            } catch (const DatabaseHttpError&) {
                throw;
            } catch (...) {
                throw DatabaseHttpError(422, "INVALID_X_CAPTURE_MONOTONIC_S");
            }
        }

        auto x_pipe_color = get_opt_header(req, "X-Pipe-Color");
        if (x_pipe_color.has_value()) {
            static const std::set<std::string> kColors = {"yellow", "blue", "other", "unknown"};
            if (kColors.find(*x_pipe_color) == kColors.end()) {
                throw DatabaseHttpError(422, "INVALID_PIPE_COLOR");
            }
        }

        auto x_label_status = get_opt_header(req, "X-Label-Status");
        if (x_label_status.has_value()) {
            static const std::set<std::string> kStates = {"complete", "crossed_out", "covered", "absent", "unknown"};
            if (kStates.find(*x_label_status) == kStates.end()) {
                throw DatabaseHttpError(422, "INVALID_LABEL_STATUS");
            }
        }

        const std::string captured_utc_iso = validate_iso_timestamp_with_tz(*raw_captured_utc);
        json cam_meta;
        try {
            cam_meta = json::parse(*raw_cam_meta);
        } catch (...) {
            throw DatabaseHttpError(422, "INVALID_CAPTURE_TIMESTAMP_OR_CAMERA_METADATA");
        }
        if (!cam_meta.is_object() || cam_meta.empty()) {
            throw DatabaseHttpError(422, "INVALID_CAPTURE_TIMESTAMP_OR_CAMERA_METADATA");
        }

        auto cl_hdr = get_opt_header(req, "Content-Length");
        if (!cl_hdr.has_value() || !is_all_digits(*cl_hdr)) {
            throw DatabaseHttpError(413, "EVIDENCE_SIZE_LIMIT_OR_LENGTH_REQUIRED");
        }
        std::size_t expected_len = 0;
        try {
            expected_len = std::stoull(*cl_hdr);
        } catch (...) {
            throw DatabaseHttpError(413, "EVIDENCE_SIZE_LIMIT_OR_LENGTH_REQUIRED");
        }
        if (expected_len > kMaxEvidenceUploadBytes) {
            throw DatabaseHttpError(413, "EVIDENCE_SIZE_LIMIT_OR_LENGTH_REQUIRED");
        }
        if (req.body.empty() || req.body.size() != expected_len || req.body.size() > kMaxEvidenceUploadBytes) {
            throw DatabaseHttpError(400, "INVALID_EVIDENCE_BODY");
        }

        const std::string mime = trim_mime_header(req.get_header_value("Content-Type"));
        std::vector<uint8_t> body_bytes(req.body.begin(), req.body.end());
        validate_and_decode_evidence_image(body_bytes, mime);

        send_json(res, 200, db_.upload_evidence_bytes(
            cycle_id,
            kind,
            body_bytes,
            mime,
            frame_id,
            cap_mono,
            x_pipe_color,
            get_opt_header(req, "X-Operation-Event"),
            get_opt_header(req, "X-Operator-Anon-Id"),
            cam_meta,
            x_label_status,
            captured_utc_iso
        ));
    }));

    svr_.Get("/api/evidence", wrap_handler([this](const httplib::Request& req, httplib::Response& res) {
        send_json(res, 200, db_.list_evidence(get_int_query(req, "limit", 100)));
    }));

    svr_.Get("/api/evidence/:evidence_id/file", wrap_handler([this](const httplib::Request& req, httplib::Response& res) {
        const auto ev_file = db_.get_evidence_file(req.path_params.at("evidence_id"));
        std::error_code ec;
        if (!std::filesystem::is_regular_file(ev_file.file_path, ec)) {
            throw DatabaseHttpError(404, "EVIDENCE_NOT_FOUND");
        }
        const uint64_t file_size = std::filesystem::file_size(ev_file.file_path, ec);
        if (ec) {
            throw DatabaseHttpError(404, "EVIDENCE_NOT_FOUND");
        }

        res.set_header("Cache-Control", "no-store");
        res.set_header("Accept-Ranges", "bytes");

        if (req.has_header("Range")) {
            const std::string range_hdr = req.get_header_value("Range");
            const auto send_416 = [&]() {
                res.status = 416;
                res.set_header("Content-Range", "bytes */" + std::to_string(file_size));
                res.set_content("", "text/plain");
            };

            auto trim_str = [](std::string s) {
                while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.erase(s.begin());
                while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.pop_back();
                return s;
            };
            std::string trimmed = trim_str(range_hdr);
            std::string prefix = trimmed.size() >= 6 ? trimmed.substr(0, 6) : "";
            for (char& ch : prefix) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
            if (prefix != "bytes=" || file_size == 0) {
                send_416();
                return;
            }
            std::string spec = trimmed.substr(6);
            const auto comma_pos = spec.find(',');
            if (comma_pos != std::string::npos) {
                spec.resize(comma_pos);
            }
            spec = trim_str(spec);
            const auto dash_pos = spec.find('-');
            if (dash_pos == std::string::npos) {
                send_416();
                return;
            }
            const std::string start_str = trim_str(spec.substr(0, dash_pos));
            const std::string end_str = trim_str(spec.substr(dash_pos + 1));
            if (start_str.empty() && end_str.empty()) {
                send_416();
                return;
            }

            uint64_t start = 0;
            uint64_t end = file_size - 1;
            try {
                if (start_str.empty()) {
                    const uint64_t suffix = std::stoull(end_str);
                    if (suffix == 0) {
                        send_416();
                        return;
                    }
                    start = (suffix >= file_size) ? 0 : (file_size - suffix);
                    end = file_size - 1;
                } else {
                    start = std::stoull(start_str);
                    if (start >= file_size) {
                        send_416();
                        return;
                    }
                    if (!end_str.empty()) {
                        end = std::stoull(end_str);
                        if (end < start) {
                            send_416();
                            return;
                        }
                        end = std::min<uint64_t>(end, file_size - 1);
                    } else {
                        end = file_size - 1;
                    }
                }
            } catch (...) {
                send_416();
                return;
            }

            const uint64_t len = end - start + 1;
            std::ifstream ifs(ev_file.file_path, std::ios::binary);
            if (!ifs) {
                throw DatabaseHttpError(404, "EVIDENCE_NOT_FOUND");
            }
            ifs.seekg(static_cast<std::streamoff>(start));
            std::string body(static_cast<std::size_t>(len), '\0');
            if (len > 0 && !ifs.read(body.data(), static_cast<std::streamsize>(len))) {
                throw DatabaseHttpError(500, "EVIDENCE_READ_FAILED");
            }
            res.status = 206;
            res.set_header(
                "Content-Range",
                "bytes " + std::to_string(start) + "-" + std::to_string(end) + "/" + std::to_string(file_size)
            );
            res.set_content(std::move(body), ev_file.mime_type);
            return;
        }

        std::vector<uint8_t> bytes;
        if (!read_file_bytes(ev_file.file_path, bytes)) {
            throw DatabaseHttpError(404, "EVIDENCE_NOT_FOUND");
        }
        res.status = 200;
        res.set_content(reinterpret_cast<const char*>(bytes.data()), bytes.size(), ev_file.mime_type);
    }));

    svr_.Delete("/api/evidence/:evidence_id", wrap_handler([this](const httplib::Request& req, httplib::Response& res) {
        auth_.require_admin_token(get_opt_header(req, "X-Admin-Token"));
        send_json(res, 200, db_.delete_evidence(req.path_params.at("evidence_id")));
    }));

    svr_.Get("/api/red_rabbit/status", wrap_handler([this](const httplib::Request&, httplib::Response& res) {
        send_json(res, 200, build_effective_red_rabbit_status());
    }));

    svr_.Post("/api/red_rabbit/debug_bypass", wrap_handler([this](const httplib::Request& req, httplib::Response& res) {
        auth_.require_admin_token(get_opt_header(req, "X-Admin-Token"));
        const json body = parse_json_body_or_throw(req);
        if (!body.is_object() || body.size() != 1 ||
            !body.contains("enabled") || !body["enabled"].is_boolean()) {
            throw DatabaseHttpError(422, "INVALID_DEBUG_BYPASS_PAYLOAD");
        }
        const bool enabled = body["enabled"].get<bool>();
        debug_bypass_red_rabbit_.store(enabled);
        send_json(res, 200, json{
            {"debug_bypass_enabled", enabled},
            {"work_mode", camera_.get_work_mode()},
            {"red_rabbit", build_effective_red_rabbit_status()}
        });
    }));

    svr_.Get("/api/red_rabbit/samples", wrap_handler([this](const httplib::Request& req, httplib::Response& res) {
        const bool active_only = get_int_query(req, "active_only", 0) != 0;
        send_json(res, 200, json{{"samples", db_.rr_list_samples(active_only)}});
    }));

    svr_.Post("/api/red_rabbit/samples", wrap_handler([this](const httplib::Request& req, httplib::Response& res) {
        const std::string actor = auth_.require_admin_token(get_opt_header(req, "X-Admin-Token"));
        send_json(res, 200, db_.rr_upsert_sample(parse_json_body_or_throw(req), actor));
    }));

    svr_.Post("/api/red_rabbit/trigger", wrap_handler([this](const httplib::Request& req, httplib::Response& res) {
        const std::string actor = auth_.require_admin_token(get_opt_header(req, "X-Admin-Token"));
        const json body = req.body.empty() ? json::object() : parse_json_body_or_throw(req);
        if (!body.is_object()) {
            throw DatabaseHttpError(422, "INVALID_TRIGGER_PAYLOAD");
        }
        send_json(res, 200, red_rabbit_.trigger_challenge(body.value("reason", "MANUAL_AUDIT"), body.value("lot_id", ""), actor));
    }));

    svr_.Post("/api/red_rabbit/sessions/start", wrap_handler([this](const httplib::Request& req, httplib::Response& res) {
        const json body = req.body.empty() ? json::object() : parse_json_body_or_throw(req);
        if (!body.is_object()) {
            throw DatabaseHttpError(422, "INVALID_SESSION_START_PAYLOAD");
        }
        const json cam_state = camera_.get_state_json();
        std::string model_sha = cam_state.value("model_sha256", "");
        if (model_sha.empty()) {
            model_sha = cam_state.value("model_version", "heuristic");
        }
        send_json(res, 200, red_rabbit_.start_session(
            body.value("operator_id", "OP_DEFAULT"),
            body.value("lot_id", ""),
            model_sha
        ));
    }));

    svr_.Post("/api/red_rabbit/sessions/:session_id/arm", wrap_handler([this](const httplib::Request& req, httplib::Response& res) {
        const std::string session_id = req.path_params.at("session_id");
        const json body = parse_json_body_or_throw(req);
        if (!body.is_object() || !body.contains("sample_uid") || !body["sample_uid"].is_string()) {
            throw DatabaseHttpError(422, "MISSING_SAMPLE_UID");
        }
        send_json(res, 200, red_rabbit_.arm_sample(session_id, body["sample_uid"].get<std::string>()));
    }));

    svr_.Post("/api/red_rabbit/sessions/:session_id/attempt", wrap_handler([this](const httplib::Request& req, httplib::Response& res) {
        const std::string session_id = req.path_params.at("session_id");
        const json body = parse_json_body_or_throw(req);
        if (!body.is_object() || !body.contains("sample_uid") || !body["sample_uid"].is_string()) {
            throw DatabaseHttpError(422, "MISSING_SAMPLE_UID");
        }
        const std::string sample_uid = body["sample_uid"].get<std::string>();
        const bool use_live_state = body.value("use_live_state", false);
        std::string actual_verdict = body.value("actual_verdict", "");
        std::string evidence_dir = body.value("evidence_dir", "");

        if (use_live_state) {
            const json live = camera_.get_state_json();
            const std::string live_outcome = live.value("outcome", "");
            if (live_outcome != "PASS" && live_outcome != "ALARM") {
                throw DatabaseHttpError(409, "RED_RABBIT_LIVE_VERDICT_NOT_READY");
            }
            actual_verdict = live_outcome;
            if (evidence_dir.empty() && live.contains("latest_evidence_url") && live["latest_evidence_url"].is_string()) {
                evidence_dir = live["latest_evidence_url"].get<std::string>();
            }
        }

        std::optional<double> ood_energy;
        if (body.contains("ood_energy") && body["ood_energy"].is_number()) {
            ood_energy = body["ood_energy"].get<double>();
        }
        std::optional<double> ood_mahalanobis;
        if (body.contains("ood_mahalanobis") && body["ood_mahalanobis"].is_number()) {
            ood_mahalanobis = body["ood_mahalanobis"].get<double>();
        }
        send_json(res, 200, red_rabbit_.record_attempt(
            session_id, sample_uid, actual_verdict, evidence_dir, ood_energy, ood_mahalanobis
        ));
    }));

    svr_.Post("/api/red_rabbit/unlock", wrap_handler([this](const httplib::Request& req, httplib::Response& res) {
        const std::string admin_actor = auth_.require_admin_token(get_opt_header(req, "X-Admin-Token"));
        const json body = parse_json_body_or_throw(req);
        if (!body.is_object()) {
            throw DatabaseHttpError(422, "INVALID_UNLOCK_PAYLOAD");
        }
        std::string actor_id = body.value("actor_id", "");
        if (actor_id.empty()) actor_id = admin_actor;
        send_json(res, 200, red_rabbit_.unlock_hard_lock(
            actor_id, body.value("actor_role", "ENGINEER"), body.value("reason_code", ""), body.value("comment", "")
        ));
    }));

    svr_.Get("/api/red_rabbit/audit", wrap_handler([this](const httplib::Request& req, httplib::Response& res) {
        send_json(res, 200, red_rabbit_.audit_summary_json(get_int_query(req, "limit", 30)));
    }));

    svr_.Get("/api/hal/dio", wrap_handler([this](const httplib::Request&, httplib::Response& res) {
        const DioHealthStatus dio = interlock_ ? interlock_->health_status() : DioHealthStatus{};
        send_json(res, 200, dio_health_to_json(dio));
    }));

    svr_.Post("/api/hal/dio/reset_weld_fault", wrap_handler([this](const httplib::Request& req, httplib::Response& res) {
        const std::string actor = auth_.require_admin_token(get_opt_header(req, "X-Admin-Token"));
        const bool reset_done = interlock_ ? interlock_->acknowledge_relay_fault() : false;
        if (reset_done) {
            try {
                db_.rr_append_lock_audit(
                    "ENGINEER_UNLOCK",
                    actor,
                    "ENGINEER",
                    "RELAY_WELD_FAULT_RESET",
                    "工程师现场检查继电器触点状态并复位粘连告警",
                    std::nullopt,
                    default_wall_clock_ms()
                );
            } catch (const std::exception& exc) {
                std::fprintf(stderr, "[StationHttpServer] Failed to write RELAY_WELD_FAULT_RESET audit: %s\n", exc.what());
            }
        }
        const DioHealthStatus dio = interlock_ ? interlock_->health_status() : DioHealthStatus{};
        json out = dio_health_to_json(dio);
        out["reset_applied"] = reset_done;
        send_json(res, 200, out);
    }));

    svr_.Get("/api/mes/status", wrap_handler([this](const httplib::Request&, httplib::Response& res) {
        send_json(res, 200, mes_worker_ ? mes_worker_->status_json() : json::object());
    }));

    svr_.Get("/api/mes/outbox", wrap_handler([this](const httplib::Request& req, httplib::Response& res) {
        const int limit = get_int_query(req, "limit", 50);
        const std::string status_filter = req.has_param("status") ? req.get_param_value("status") : "";
        send_json(res, 200, json{
            {"items", db_.mes_list_outbox(limit, status_filter)},
            {"counts", db_.mes_outbox_counts()},
            {"status", mes_worker_ ? mes_worker_->status_json() : json::object()}
        });
    }));

    svr_.Post("/api/mes/config", wrap_handler([this](const httplib::Request& req, httplib::Response& res) {
        (void)auth_.require_admin_token(get_opt_header(req, "X-Admin-Token"));
        const json body = parse_json_body_or_throw(req);
        if (!mes_worker_) throw DatabaseHttpError(503, "MES_WORKER_UNAVAILABLE");
        send_json(res, 200, mes_worker_->reconfigure_from_json(body, true));
    }));

    svr_.Post("/api/mes/lot/bind", wrap_handler([this](const httplib::Request& req, httplib::Response& res) {
        const std::string actor = auth_.require_station_or_admin_token(
            get_opt_header(req, "X-Station-Token"),
            get_opt_header(req, "X-Admin-Token")
        );
        const json body = parse_json_body_or_throw(req);
        if (!mes_worker_) throw DatabaseHttpError(503, "MES_WORKER_UNAVAILABLE");
        send_json(res, 200, mes_worker_->bind_work_order_online(body, actor));
    }));

    svr_.Post("/api/mes/whitelist", wrap_handler([this](const httplib::Request& req, httplib::Response& res) {
        const std::string actor = auth_.require_admin_token(get_opt_header(req, "X-Admin-Token"));
        const json body = parse_json_body_or_throw(req);
        if (!mes_worker_) throw DatabaseHttpError(503, "MES_WORKER_UNAVAILABLE");
        send_json(res, 200, mes_worker_->set_whitelist_policy(body, actor));
    }));

    svr_.Post("/api/mes/recall/unlock", wrap_handler([this](const httplib::Request& req, httplib::Response& res) {
        const std::string actor = auth_.require_admin_token(get_opt_header(req, "X-Admin-Token"));
        const json body = parse_json_body_or_throw(req);
        if (!mes_worker_) throw DatabaseHttpError(503, "MES_WORKER_UNAVAILABLE");
        send_json(res, 200, mes_worker_->unlock_recall_lock(body, actor));
    }));

    svr_.Post("/api/mes/outbox/flush", wrap_handler([this](const httplib::Request& req, httplib::Response& res) {
        (void)auth_.require_admin_token(get_opt_header(req, "X-Admin-Token"));
        if (!mes_worker_) throw DatabaseHttpError(503, "MES_WORKER_UNAVAILABLE");
        send_json(res, 200, mes_worker_->tick_once(true));
    }));

    svr_.Post("/api/mes/outbox/:id/requeue", wrap_handler([this](const httplib::Request& req, httplib::Response& res) {
        (void)auth_.require_admin_token(get_opt_header(req, "X-Admin-Token"));
        int64_t row_id = 0;
        try {
            const std::string raw_id = req.path_params.at("id");
            std::size_t pos = 0;
            row_id = std::stoll(raw_id, &pos);
            if (pos != raw_id.size() || row_id <= 0) {
                throw DatabaseHttpError(422, "INVALID_OUTBOX_ID");
            }
        } catch (const DatabaseHttpError&) {
            throw;
        } catch (...) {
            throw DatabaseHttpError(422, "INVALID_OUTBOX_ID");
        }
        const json item = db_.mes_requeue_dead_letter(row_id, mes_default_wall_clock_ms());
        if (mes_worker_) {
            mes_worker_->notify_outbox_enqueued();
        }
        send_json(res, 200, json{
            {"ok", true},
            {"item", item},
            {"counts", db_.mes_outbox_counts()}
        });
    }));
}

}  // namespace igbt

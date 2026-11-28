#include "sqlite_helpers.hpp"

#include <algorithm>
#include <utility>
#include <vector>

namespace igbt {

using db_internal::ExclusiveEvidenceFileGuard;
using db_internal::StmtGuard;
using db_internal::TransactionGuard;
using db_internal::bind_double_or_null;
using db_internal::bind_text;
using db_internal::bind_text_or_null;
using db_internal::col_text;
using db_internal::format_resolution_str;
using db_internal::opt_json_double;
using db_internal::opt_json_int64;
using db_internal::opt_json_string;
using db_internal::parse_json_or;
using db_internal::to_upper_ascii;
using db_internal::utc_iso_offset_ms;

json StationDatabase::save_manual_capture(
    const std::vector<uint8_t>& jpeg_bytes,
    const json& live_state,
    const std::string& fallback_cycle_id
) {
    const std::string raw_cid = opt_json_string(live_state, "cycle_id").value_or(fallback_cycle_id);
    const std::string cycle_id = validate_cycle_id(raw_cid.empty() ? fallback_cycle_id : raw_cid);
    const std::string now = utc_now_iso();
    const std::string evidence_id = random_token_hex(16);
    const std::string sha = sha256_hex(jpeg_bytes);
    const std::string relpath = "evidence/" + cycle_id + "/" + evidence_id + ".jpg";
    const auto abs_path = data_root_ / path_from_utf8(relpath);
    const std::string res_str = format_resolution_str(live_state);

    json metadata{
        {"pipe_color", opt_json_string(live_state, "pipe_color").value_or("yellow")},
        {"operation_event", "LIVE_CAMERA_MANUAL_CAPTURE"},
        {"operator_anon_id", opt_json_string(live_state, "operator_anon_id").value_or("OP_STATION_01")},
        {"camera_metadata", json{
            {"camera_name", live_state.value("camera_name", json(nullptr))},
            {"camera_device_id", live_state.value("camera_device_id", json(nullptr))},
            {"resolution", res_str},
            {"fps", live_state.value("fps", json(nullptr))},
            {"laplacian_variance", live_state.value("laplacian_variance", json(nullptr))},
            {"brightness", live_state.value("brightness", json(nullptr))}
        }},
        {"label_status", live_state.value("label_status", json(nullptr))},
        {"captured_at_utc", now}
    };

    const auto frame_id = opt_json_int64(live_state, "frame_id");
    const auto cap_mono = opt_json_double(live_state, "capture_monotonic_s");
    const auto fsm_state = opt_json_string(live_state, "fsm_state");
    const auto outcome = opt_json_string(live_state, "outcome");

    std::lock_guard<std::mutex> lock(mutex_);
    ExclusiveEvidenceFileGuard file_guard(evidence_root_, abs_path, jpeg_bytes.data(), jpeg_bytes.size());
    TransactionGuard tx(db_);

    {
        StmtGuard chk(db_, "SELECT 1 FROM cycles WHERE cycle_id=?;");
        bind_text(chk.get(), 1, cycle_id);
        if (sqlite3_step(chk.get()) != SQLITE_ROW) {
            StmtGuard ins_c(
                db_,
                "INSERT INTO cycles(cycle_id,created_at_utc,updated_at_utc,initial_label,final_outcome,"
                "result_reason,pipe_color,operator_anon_id,model_version,config_version,fsm_state,source) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?,'live');"
            );
            bind_text(ins_c.get(), 1, cycle_id);
            bind_text(ins_c.get(), 2, now);
            bind_text(ins_c.get(), 3, now);
            bind_text_or_null(ins_c.get(), 4, opt_json_string(live_state, "label_status"));
            bind_text(ins_c.get(), 5, outcome.value_or("WAITING"));
            bind_text_or_null(ins_c.get(), 6, opt_json_string(live_state, "result_reason"));
            bind_text_or_null(ins_c.get(), 7, opt_json_string(live_state, "pipe_color"));
            bind_text_or_null(ins_c.get(), 8, opt_json_string(live_state, "operator_anon_id"));
            bind_text_or_null(ins_c.get(), 9, opt_json_string(live_state, "model_version"));
            bind_text_or_null(ins_c.get(), 10, opt_json_string(live_state, "config_version"));
            bind_text(ins_c.get(), 11, fsm_state.value_or("INSPECTING"));
            sqlite3_step(ins_c.get());
        }
    }

    const std::string ev_id = insert_event_unlocked(
        cycle_id,
        "LIVE_CAPTURE",
        metadata,
        fsm_state,
        fsm_state,
        outcome,
        std::string("手动抓拍实时相机画面"),
        cap_mono,
        frame_id,
        std::nullopt,
        now
    );

    {
        const std::string meta_str = metadata.dump();
        StmtGuard ins_evd(db_, "INSERT INTO evidence VALUES(?,?,?,?,?,?,?,?,?,?,?);");
        bind_text(ins_evd.get(), 1, evidence_id);
        bind_text(ins_evd.get(), 2, cycle_id);
        bind_text(ins_evd.get(), 3, ev_id);
        bind_text(ins_evd.get(), 4, now);
        bind_text(ins_evd.get(), 5, "initial_label");
        bind_text(ins_evd.get(), 6, relpath);
        bind_text(ins_evd.get(), 7, "image/jpeg");
        bind_text(ins_evd.get(), 8, sha);
        sqlite3_bind_int64(ins_evd.get(), 9, frame_id.value_or(1));
        bind_double_or_null(ins_evd.get(), 10, cap_mono);
        bind_text(ins_evd.get(), 11, meta_str);
        if (sqlite3_step(ins_evd.get()) != SQLITE_DONE) {
            throw std::runtime_error(std::string("Failed to insert manual capture evidence: ") + sqlite3_errmsg(db_));
        }
    }

    tx.commit();
    file_guard.commit();

    return json{
        {"evidence_id", evidence_id},
        {"cycle_id", cycle_id},
        {"sha256", sha},
        {"frame_id", frame_id.has_value() ? json(*frame_id) : json(nullptr)},
        {"capture_monotonic_s", cap_mono.has_value() ? json(*cap_mono) : json(nullptr)},
        {"url", "/api/evidence/" + evidence_id + "/file"},
        {"captured_at_utc", now}
    };
}

json StationDatabase::record_simulated_run(
    const SimulationRunResult& run,
    const std::string& requested_scenario,
    const json& validated_state
) {
    json data = validated_state.is_object() ? validated_state : json::object();
    std::string raw_cid = opt_json_string(data, "cycle_id").value_or("");
    if (raw_cid.empty() && run.transitions.is_array()) {
        for (const auto& tr : run.transitions) {
            if (auto cid = opt_json_string(tr, "cycle_id"); cid.has_value() && !cid->empty()) {
                raw_cid = *cid;
                break;
            }
        }
    }
    if (raw_cid.empty()) {
        raw_cid = "CYC_SIM_" + to_upper_ascii(random_token_hex(3));
    }
    const std::string cycle_id = validate_cycle_id(raw_cid);

    double elapsed_s = 1.8;
    if (run.transitions.is_array() && run.transitions.size() >= 2) {
        auto t0 = opt_json_double(run.transitions.front(), "now_monotonic_s");
        auto t1 = opt_json_double(run.transitions.back(), "now_monotonic_s");
        if (t0.has_value() && t1.has_value() && *t1 > *t0) {
            elapsed_s = std::clamp(*t1 - *t0, 0.8, 30.0);
        }
    }
    const std::string created_utc = utc_iso_offset_ms(-static_cast<int64_t>(elapsed_s * 1000.0));
    const std::string updated_utc = utc_now_iso();
    data["updated_at_utc"] = updated_utc;
    data["state_source"] = "simulated";

    std::vector<uint8_t> body = run.evidence_image_bytes;
    if (body.empty() && !run.reference_image_path.empty()) {
        read_file_bytes(path_from_utf8(run.reference_image_path), body);
    }
    if (body.empty()) {
        cv::Mat synth(240, 320, CV_8UC3, cv::Scalar(42, 90, 140));
        cv::imencode(".jpg", synth, body, {cv::IMWRITE_JPEG_QUALITY, 90});
    }

    const std::string sha = sha256_hex(body);
    const std::string kind = run.evidence_kind.empty() ? "initial_label" : run.evidence_kind;
    const std::string pipe_color = run.pipe_color.empty() ? "yellow" : run.pipe_color;
    const std::string initial_label =
        (requested_scenario == "alarm" || requested_scenario == "initial_alarm") ? "absent" : "complete";

    std::lock_guard<std::mutex> lock(mutex_);
    TransactionGuard tx(db_);

    {
        StmtGuard chk(db_, "SELECT 1 FROM cycles WHERE cycle_id=?;");
        bind_text(chk.get(), 1, cycle_id);
        if (sqlite3_step(chk.get()) != SQLITE_ROW) {
            StmtGuard ins_c(
                db_,
                "INSERT INTO cycles(cycle_id,created_at_utc,updated_at_utc,initial_label,final_outcome,"
                "result_reason,pipe_color,operator_anon_id,model_version,config_version,fsm_state,source) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?,'simulated');"
            );
            bind_text(ins_c.get(), 1, cycle_id);
            bind_text(ins_c.get(), 2, created_utc);
            bind_text(ins_c.get(), 3, updated_utc);
            bind_text(ins_c.get(), 4, initial_label);
            bind_text(ins_c.get(), 5, opt_json_string(data, "outcome").value_or("WAITING"));
            bind_text_or_null(ins_c.get(), 6, opt_json_string(data, "result_reason"));
            bind_text(ins_c.get(), 7, pipe_color);
            bind_text_or_null(ins_c.get(), 8, opt_json_string(data, "operator_anon_id"));
            bind_text_or_null(ins_c.get(), 9, opt_json_string(data, "model_version"));
            bind_text_or_null(ins_c.get(), 10, opt_json_string(data, "config_version"));
            bind_text(ins_c.get(), 11, opt_json_string(data, "fsm_state").value_or("WAIT_PART"));
            sqlite3_step(ins_c.get());
        } else {
            StmtGuard upd_c(
                db_,
                "UPDATE cycles SET updated_at_utc=?,final_outcome=?,result_reason=?,pipe_color=?,"
                "operator_anon_id=?,model_version=?,config_version=?,fsm_state=? WHERE cycle_id=?;"
            );
            bind_text(upd_c.get(), 1, updated_utc);
            bind_text(upd_c.get(), 2, opt_json_string(data, "outcome").value_or("WAITING"));
            bind_text_or_null(upd_c.get(), 3, opt_json_string(data, "result_reason"));
            bind_text(upd_c.get(), 4, pipe_color);
            bind_text_or_null(upd_c.get(), 5, opt_json_string(data, "operator_anon_id"));
            bind_text_or_null(upd_c.get(), 6, opt_json_string(data, "model_version"));
            bind_text_or_null(upd_c.get(), 7, opt_json_string(data, "config_version"));
            bind_text(upd_c.get(), 8, opt_json_string(data, "fsm_state").value_or("WAIT_PART"));
            bind_text(upd_c.get(), 9, cycle_id);
            sqlite3_step(upd_c.get());
        }
    }

    std::vector<std::pair<json, std::optional<int64_t>>> state_transitions;
    if (run.transitions.is_array()) {
        for (std::size_t idx = 0; idx < run.transitions.size(); ++idx) {
            const auto& tr = run.transitions[idx];
            if (!tr.is_object() || tr.value("record_type", "") != "STATE_TRANSITION") continue;
            auto fid = opt_json_int64(tr, "frame_id");
            if (!fid.has_value() && tr.contains("event") && tr["event"].is_object()) {
                fid = opt_json_int64(tr["event"], "frame_id");
            }
            if (!fid.has_value()) {
                std::optional<std::string> tr_kind;
                if (tr.contains("event") && tr["event"].is_object()) {
                    tr_kind = opt_json_string(tr["event"], "kind");
                }
                auto tr_now = opt_json_double(tr, "now_monotonic_s");
                for (std::size_t j = idx + 1; j < run.transitions.size(); ++j) {
                    const auto& later = run.transitions[j];
                    if (!later.is_object() || later.value("record_type", "") != "EVENT") continue;
                    const json later_ev = (later.contains("event") && later["event"].is_object())
                                              ? later["event"]
                                              : json::object();
                    if (tr_kind.has_value() && opt_json_string(later_ev, "kind") != tr_kind) continue;
                    if (tr_now.has_value() && opt_json_double(later, "now_monotonic_s") != tr_now) continue;
                    fid = opt_json_int64(later_ev, "frame_id");
                    break;
                }
            }
            state_transitions.emplace_back(tr, fid);
        }
    }

    std::optional<std::string> last_event_id;
    const std::size_t n_tr = std::max<std::size_t>(1, state_transitions.size());
    for (std::size_t idx = 0; idx < state_transitions.size(); ++idx) {
        const auto& [tr, tr_fid] = state_transitions[idx];
        const double back_s = std::max(0.01, elapsed_s * (1.0 - static_cast<double>(idx + 1) / static_cast<double>(n_tr)));
        const std::string ev_time = utc_iso_offset_ms(-static_cast<int64_t>(back_s * 1000.0));

        std::string ev_type = opt_json_string(tr, "reason").value_or("");
        if (ev_type.empty() && tr.contains("event") && tr["event"].is_object()) {
            ev_type = opt_json_string(tr["event"], "kind").value_or("STATE_TRANSITION");
        }
        if (ev_type.empty()) ev_type = "STATE_TRANSITION";

        json tr_payload = tr;
        tr_payload["frame_id"] = tr_fid.has_value() ? json(*tr_fid) : json(nullptr);

        last_event_id = insert_event_unlocked(
            cycle_id,
            ev_type,
            tr_payload,
            opt_json_string(tr, "state_before"),
            opt_json_string(tr, "state_after"),
            opt_json_string(tr, "outcome"),
            opt_json_string(tr, "reason"),
            opt_json_double(tr, "capture_monotonic_s"),
            tr_fid,
            std::nullopt,
            ev_time
        );
    }

    std::optional<ExclusiveEvidenceFileGuard> ev_file_guard;
    bool existing_ev = false;
    {
        StmtGuard chk_ev(db_, "SELECT evidence_id FROM evidence WHERE cycle_id=? AND sha256=? LIMIT 1;");
        bind_text(chk_ev.get(), 1, cycle_id);
        bind_text(chk_ev.get(), 2, sha);
        existing_ev = (sqlite3_step(chk_ev.get()) == SQLITE_ROW);
    }

    if (!existing_ev) {
        const std::string evidence_id = random_token_hex(16);
        const std::string relpath = "evidence/" + cycle_id + "/" + evidence_id + ".jpg";
        const auto abs_path = data_root_ / path_from_utf8(relpath);
        ev_file_guard.emplace(evidence_root_, abs_path, body.data(), body.size());

        json metadata{
            {"pipe_color", pipe_color},
            {"operation_event", "SCENARIO_" + to_upper_ascii(requested_scenario)},
            {"operator_anon_id", data.value("operator_anon_id", json(nullptr))},
            {"camera_metadata", json{
                {"camera_device_id", data.value("camera_device_id", json(nullptr))},
                {"resolution", format_resolution_str(data)},
                {"fps", data.value("fps", json(nullptr))}
            }},
            {"label_status", data.value("label_status", json(nullptr))},
            {"captured_at_utc", updated_utc}
        };

        if (!last_event_id.has_value()) {
            last_event_id = insert_event_unlocked(
                cycle_id,
                "EVIDENCE_" + kind,
                metadata,
                std::string("WAIT_PART"),
                opt_json_string(data, "fsm_state"),
                opt_json_string(data, "outcome"),
                opt_json_string(data, "result_reason"),
                opt_json_double(data, "capture_monotonic_s"),
                opt_json_int64(data, "frame_id"),
                std::nullopt,
                updated_utc
            );
        }

        const std::string meta_str = metadata.dump();
        StmtGuard ins_evd(db_, "INSERT INTO evidence VALUES(?,?,?,?,?,?,?,?,?,?,?);");
        bind_text(ins_evd.get(), 1, evidence_id);
        bind_text(ins_evd.get(), 2, cycle_id);
        bind_text(ins_evd.get(), 3, *last_event_id);
        bind_text(ins_evd.get(), 4, updated_utc);
        bind_text(ins_evd.get(), 5, kind);
        bind_text(ins_evd.get(), 6, relpath);
        bind_text(ins_evd.get(), 7, "image/jpeg");
        bind_text(ins_evd.get(), 8, sha);
        sqlite3_bind_int64(ins_evd.get(), 9, opt_json_int64(data, "frame_id").value_or(1));
        bind_double_or_null(ins_evd.get(), 10, opt_json_double(data, "capture_monotonic_s"));
        bind_text(ins_evd.get(), 11, meta_str);
        if (sqlite3_step(ins_evd.get()) != SQLITE_DONE) {
            throw std::runtime_error(std::string("Failed to insert scenario evidence: ") + sqlite3_errmsg(db_));
        }
    }

    {
        const std::string dumped = data.dump();
        StmtGuard upd_st(db_, "UPDATE station_state SET updated_at_utc=?, state_json=? WHERE singleton_id=1;");
        bind_text(upd_st.get(), 1, updated_utc);
        bind_text(upd_st.get(), 2, dumped);
        sqlite3_step(upd_st.get());
    }

    tx.commit();
    if (ev_file_guard.has_value()) ev_file_guard->commit();
    return attach_latest_evidence_and_summary_unlocked(std::move(data));
}

json StationDatabase::record_runtime_snapshot(const json& validated_snapshot) {
    json data = validated_snapshot.is_object() ? validated_snapshot : json::object();
    const std::string now = utc_now_iso();
    data["updated_at_utc"] = now;
    data["state_source"] = "station";

    std::optional<std::string> cycle_id = opt_json_string(data, "cycle_id");
    if (cycle_id.has_value() && cycle_id->empty()) cycle_id = std::nullopt;
    if (cycle_id.has_value()) {
        validate_cycle_id(*cycle_id);
    }

    std::lock_guard<std::mutex> lock(mutex_);
    TransactionGuard tx(db_);

    json previous = default_station_state();
    {
        StmtGuard old_st(db_, "SELECT state_json FROM station_state WHERE singleton_id=1;");
        if (sqlite3_step(old_st.get()) == SQLITE_ROW) {
            previous = parse_json_or(col_text(old_st.get(), 0), default_station_state());
        }
    }
    const auto before_fsm = opt_json_string(previous, "fsm_state");

    {
        const std::string dumped = data.dump();
        StmtGuard upd_st(db_, "UPDATE station_state SET updated_at_utc=?, state_json=? WHERE singleton_id=1;");
        bind_text(upd_st.get(), 1, now);
        bind_text(upd_st.get(), 2, dumped);
        sqlite3_step(upd_st.get());
    }

    if (cycle_id.has_value()) {
        bool exists = false;
        {
            StmtGuard chk(db_, "SELECT 1 FROM cycles WHERE cycle_id=?;");
            bind_text(chk.get(), 1, *cycle_id);
            exists = (sqlite3_step(chk.get()) == SQLITE_ROW);
        }
        const std::string outcome = opt_json_string(data, "outcome").value_or("WAITING");
        const std::string fsm_state = opt_json_string(data, "fsm_state").value_or("WAIT_PART");
        if (!exists) {
            StmtGuard ins_c(
                db_,
                "INSERT INTO cycles(cycle_id,created_at_utc,updated_at_utc,initial_label,final_outcome,"
                "result_reason,pipe_color,operator_anon_id,model_version,config_version,fsm_state,source) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?,'station');"
            );
            bind_text(ins_c.get(), 1, *cycle_id);
            bind_text(ins_c.get(), 2, now);
            bind_text(ins_c.get(), 3, now);
            bind_text_or_null(ins_c.get(), 4, opt_json_string(data, "label_status"));
            bind_text(ins_c.get(), 5, outcome);
            bind_text_or_null(ins_c.get(), 6, opt_json_string(data, "result_reason"));
            bind_text_or_null(ins_c.get(), 7, opt_json_string(data, "pipe_color"));
            bind_text_or_null(ins_c.get(), 8, opt_json_string(data, "operator_anon_id"));
            bind_text_or_null(ins_c.get(), 9, opt_json_string(data, "model_version"));
            bind_text_or_null(ins_c.get(), 10, opt_json_string(data, "config_version"));
            bind_text(ins_c.get(), 11, fsm_state);
            sqlite3_step(ins_c.get());
        } else {
            StmtGuard upd_c(
                db_,
                "UPDATE cycles SET updated_at_utc=?,final_outcome=?,result_reason=?,pipe_color=?,"
                "operator_anon_id=?,model_version=?,config_version=?,fsm_state=? WHERE cycle_id=?;"
            );
            bind_text(upd_c.get(), 1, now);
            bind_text(upd_c.get(), 2, outcome);
            bind_text_or_null(upd_c.get(), 3, opt_json_string(data, "result_reason"));
            bind_text_or_null(upd_c.get(), 4, opt_json_string(data, "pipe_color"));
            bind_text_or_null(upd_c.get(), 5, opt_json_string(data, "operator_anon_id"));
            bind_text_or_null(upd_c.get(), 6, opt_json_string(data, "model_version"));
            bind_text_or_null(upd_c.get(), 7, opt_json_string(data, "config_version"));
            bind_text(upd_c.get(), 8, fsm_state);
            bind_text(upd_c.get(), 9, *cycle_id);
            sqlite3_step(upd_c.get());
        }

        bool changed = false;
        for (const char* k : {"fsm_state", "outcome", "label_status", "view_valid", "hand_contact_candidate", "result_reason"}) {
            if (previous.value(k, json(nullptr)) != data.value(k, json(nullptr))) {
                changed = true;
                break;
            }
        }
        const auto explicit_ev_type = opt_json_string(data, "event_type");
        if (changed || (explicit_ev_type.has_value() && !explicit_ev_type->empty())) {
            insert_event_unlocked(
                cycle_id,
                explicit_ev_type.value_or("STATE_CHANGE"),
                data,
                before_fsm,
                fsm_state,
                outcome,
                opt_json_string(data, "result_reason"),
                opt_json_double(data, "capture_monotonic_s"),
                opt_json_int64(data, "frame_id"),
                std::nullopt,
                now
            );
        }
    }

    tx.commit();
    return data;
}

}  // namespace igbt

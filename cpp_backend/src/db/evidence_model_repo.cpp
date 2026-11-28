#include "sqlite_helpers.hpp"

#include <algorithm>
#include <cctype>
#include <regex>

namespace igbt {

using db_internal::ExclusiveEvidenceFileGuard;
using db_internal::StmtGuard;
using db_internal::TransactionGuard;
using db_internal::bind_double_or_null;
using db_internal::bind_text;
using db_internal::bind_text_or_null;
using db_internal::col_double_or_null_json;
using db_internal::col_int64_or_null_json;
using db_internal::col_text;
using db_internal::format_resolution_str;
using db_internal::opt_json_double;
using db_internal::opt_json_int64;
using db_internal::opt_json_string;
using db_internal::parse_json_or;
using db_internal::to_upper_ascii;

json StationDatabase::upload_evidence_bytes(
    const std::string& raw_cycle_id,
    const std::string& kind,
    const std::vector<uint8_t>& body,
    const std::string& mime_type,
    int64_t frame_id,
    std::optional<double> capture_monotonic_s,
    const std::optional<std::string>& pipe_color,
    const std::optional<std::string>& operation_event,
    const std::optional<std::string>& operator_anon_id,
    const json& camera_metadata,
    const std::optional<std::string>& label_status,
    const std::string& captured_utc_iso
) {
    const std::string cycle_id = validate_cycle_id(raw_cycle_id);
    const std::string suffix = (mime_type == "image/png") ? ".png" : ".jpg";
    const std::string evidence_id = random_token_hex(16);
    const std::string sha = sha256_hex(body);
    const std::string relpath = "evidence/" + cycle_id + "/" + evidence_id + suffix;
    const auto abs_path = data_root_ / path_from_utf8(relpath);

    json metadata{
        {"pipe_color", pipe_color.has_value() ? json(*pipe_color) : json(nullptr)},
        {"operation_event", operation_event.has_value() ? json(*operation_event) : json(nullptr)},
        {"operator_anon_id", operator_anon_id.has_value() ? json(*operator_anon_id) : json(nullptr)},
        {"camera_metadata", camera_metadata},
        {"label_status", label_status.has_value() ? json(*label_status) : json(nullptr)},
        {"captured_at_utc", captured_utc_iso}
    };

    std::lock_guard<std::mutex> lock(mutex_);
    ExclusiveEvidenceFileGuard file_guard(evidence_root_, abs_path, body.data(), body.size());
    TransactionGuard tx(db_);

    {
        StmtGuard chk(db_, "SELECT 1 FROM cycles WHERE cycle_id=?;");
        bind_text(chk.get(), 1, cycle_id);
        if (sqlite3_step(chk.get()) != SQLITE_ROW) {
            StmtGuard ins_c(
                db_,
                "INSERT INTO cycles(cycle_id,created_at_utc,updated_at_utc,final_outcome,fsm_state,source) "
                "VALUES(?,?,?,'WAITING','WAIT_PART','station');"
            );
            bind_text(ins_c.get(), 1, cycle_id);
            bind_text(ins_c.get(), 2, captured_utc_iso);
            bind_text(ins_c.get(), 3, captured_utc_iso);
            sqlite3_step(ins_c.get());
        }
    }

    const std::string ev_id = insert_event_unlocked(
        cycle_id,
        "EVIDENCE_" + kind,
        metadata,
        std::nullopt,
        std::nullopt,
        std::string("WAITING"),
        operation_event,
        capture_monotonic_s,
        frame_id,
        std::nullopt,
        captured_utc_iso
    );

    {
        const std::string meta_str = metadata.dump();
        StmtGuard ins_evd(db_, "INSERT INTO evidence VALUES(?,?,?,?,?,?,?,?,?,?,?);");
        bind_text(ins_evd.get(), 1, evidence_id);
        bind_text(ins_evd.get(), 2, cycle_id);
        bind_text(ins_evd.get(), 3, ev_id);
        bind_text(ins_evd.get(), 4, captured_utc_iso);
        bind_text(ins_evd.get(), 5, kind);
        bind_text(ins_evd.get(), 6, relpath);
        bind_text(ins_evd.get(), 7, mime_type);
        bind_text(ins_evd.get(), 8, sha);
        sqlite3_bind_int64(ins_evd.get(), 9, frame_id);
        bind_double_or_null(ins_evd.get(), 10, capture_monotonic_s);
        bind_text(ins_evd.get(), 11, meta_str);
        if (sqlite3_step(ins_evd.get()) != SQLITE_DONE) {
            throw std::runtime_error(std::string("Failed to insert uploaded evidence: ") + sqlite3_errmsg(db_));
        }
    }

    if (kind == "initial_label" && label_status.has_value() && !label_status->empty()) {
        StmtGuard upd(db_, "UPDATE cycles SET initial_label=COALESCE(initial_label,?) WHERE cycle_id=?;");
        bind_text(upd.get(), 1, *label_status);
        bind_text(upd.get(), 2, cycle_id);
        sqlite3_step(upd.get());
    }
    if (pipe_color.has_value() || operator_anon_id.has_value()) {
        StmtGuard upd(
            db_,
            "UPDATE cycles SET updated_at_utc=?, pipe_color=COALESCE(?,pipe_color), "
            "operator_anon_id=COALESCE(?,operator_anon_id) WHERE cycle_id=?;"
        );
        bind_text(upd.get(), 1, captured_utc_iso);
        bind_text_or_null(upd.get(), 2, pipe_color);
        bind_text_or_null(upd.get(), 3, operator_anon_id);
        bind_text(upd.get(), 4, cycle_id);
        sqlite3_step(upd.get());
    }

    tx.commit();
    file_guard.commit();

    return json{
        {"evidence_id", evidence_id},
        {"cycle_id", cycle_id},
        {"kind", kind},
        {"sha256", sha},
        {"frame_id", frame_id},
        {"capture_monotonic_s", capture_monotonic_s.has_value() ? json(*capture_monotonic_s) : json(nullptr)}
    };
}

json StationDatabase::register_burst_video_evidence(
    const std::string& raw_cycle_id,
    const std::string& relpath,
    const std::string& mime_type,
    const std::string& sha256_hex_str,
    int frame_count,
    const json& metadata
) {
    const std::string cycle_id = validate_cycle_id(raw_cycle_id);
    const auto full_path = data_root_ / path_from_utf8(relpath);
    std::error_code ec;
    if (!is_path_within(evidence_root_, full_path) || !std::filesystem::is_regular_file(full_path, ec)) {
        throw DatabaseHttpError(404, "VIDEO_EVIDENCE_FILE_MISSING");
    }

    const std::string now = utc_now_iso();
    const std::string evidence_id = random_token_hex(16);
    const std::string clean_mime = mime_type.empty() ? "video/mp4" : mime_type;

    std::lock_guard<std::mutex> lock(mutex_);
    TransactionGuard tx(db_);
    {
        StmtGuard chk(db_, "SELECT 1 FROM cycles WHERE cycle_id=?;");
        bind_text(chk.get(), 1, cycle_id);
        if (sqlite3_step(chk.get()) != SQLITE_ROW) {
            StmtGuard ins_c(
                db_,
                "INSERT INTO cycles(cycle_id,created_at_utc,updated_at_utc,final_outcome,fsm_state,source) "
                "VALUES(?,?,?,'ALARM','ALARM','live');"
            );
            bind_text(ins_c.get(), 1, cycle_id);
            bind_text(ins_c.get(), 2, now);
            bind_text(ins_c.get(), 3, now);
            sqlite3_step(ins_c.get());
        }
    }

    const std::string ev_id = insert_event_unlocked(
        cycle_id,
        "ALARM_VIDEO_ARCHIVED",
        metadata.is_object() ? metadata : json::object(),
        std::nullopt,
        std::nullopt,
        std::string("ALARM"),
        std::string("FFMPEG_VIDEO_ARCHIVED"),
        std::nullopt,
        static_cast<int64_t>(std::max(0, frame_count)),
        std::nullopt,
        now
    );

    {
        const std::string meta_str = (metadata.is_object() ? metadata : json::object()).dump();
        StmtGuard ins_evd(db_, "INSERT INTO evidence VALUES(?,?,?,?,?,?,?,?,?,?,?);");
        bind_text(ins_evd.get(), 1, evidence_id);
        bind_text(ins_evd.get(), 2, cycle_id);
        bind_text(ins_evd.get(), 3, ev_id);
        bind_text(ins_evd.get(), 4, now);
        bind_text(ins_evd.get(), 5, "anomaly_video");
        bind_text(ins_evd.get(), 6, relpath);
        bind_text(ins_evd.get(), 7, clean_mime);
        bind_text(ins_evd.get(), 8, sha256_hex_str);
        sqlite3_bind_int64(ins_evd.get(), 9, static_cast<int64_t>(std::max(1, frame_count)));
        bind_double_or_null(ins_evd.get(), 10, std::nullopt);
        bind_text(ins_evd.get(), 11, meta_str);
        if (sqlite3_step(ins_evd.get()) != SQLITE_DONE) {
            throw std::runtime_error(std::string("Failed to register video evidence: ") + sqlite3_errmsg(db_));
        }
    }

    tx.commit();
    return json{
        {"evidence_id", evidence_id},
        {"cycle_id", cycle_id},
        {"kind", "anomaly_video"},
        {"mime_type", clean_mime},
        {"sha256", sha256_hex_str},
        {"url", "/api/evidence/" + evidence_id + "/file"}
    };
}

json StationDatabase::archive_dataset_sample_evidence(
    const std::vector<uint8_t>& frame_jpeg,
    const json& sample_info,
    const std::string& label,
    const std::string& pipe_color,
    const json& live_state,
    const std::string& fallback_cycle_id
) {
    const std::string raw_cid = opt_json_string(live_state, "cycle_id").value_or(fallback_cycle_id);
    const std::string cycle_id = validate_cycle_id(raw_cid.empty() ? fallback_cycle_id : raw_cid);
    const std::string now = utc_now_iso();
    const std::string evidence_id = random_token_hex(16);
    const std::string sha = sha256_hex(frame_jpeg);
    const std::string relpath = "evidence/" + cycle_id + "/" + evidence_id + ".jpg";
    const auto abs_path = data_root_ / path_from_utf8(relpath);

    std::string ev_kind = "initial_label";
    if (label == "crossed_out") ev_kind = "A";
    else if (label == "covered") ev_kind = "B";
    else if (label == "absent") ev_kind = "C";
    else if (label == "unknown_challenge") ev_kind = "anomaly";

    const std::string lbl_status = (label == "unknown_challenge") ? "unknown" : label;

    json meta{
        {"pipe_color", pipe_color},
        {"operation_event", "DATASET_SAMPLE_" + to_upper_ascii(label)},
        {"operator_anon_id", "OP_STATION_01"},
        {"sample_id", sample_info.value("sample_id", json(nullptr))},
        {"physical_tube_id", sample_info.value("physical_tube_id", json(nullptr))},
        {"batch_id", sample_info.value("batch_id", json(nullptr))},
        {"camera_metadata", json{
            {"camera_name", live_state.value("camera_name", json(nullptr))},
            {"camera_device_id", live_state.value("camera_device_id", json(nullptr))},
            {"resolution", format_resolution_str(live_state)},
            {"fps", live_state.value("fps", json(nullptr))}
        }},
        {"label_status", lbl_status},
        {"captured_at_utc", now}
    };

    const auto frame_id = opt_json_int64(live_state, "frame_id");
    const auto cap_mono = opt_json_double(live_state, "capture_monotonic_s");
    const auto fsm_state = opt_json_string(live_state, "fsm_state");
    const auto outcome = opt_json_string(live_state, "outcome");

    std::lock_guard<std::mutex> lock(mutex_);
    ExclusiveEvidenceFileGuard file_guard(evidence_root_, abs_path, frame_jpeg.data(), frame_jpeg.size());
    TransactionGuard tx(db_);

    {
        StmtGuard chk(db_, "SELECT 1 FROM cycles WHERE cycle_id=?;");
        bind_text(chk.get(), 1, cycle_id);
        if (sqlite3_step(chk.get()) != SQLITE_ROW) {
            StmtGuard ins_c(
                db_,
                "INSERT INTO cycles(cycle_id,created_at_utc,updated_at_utc,initial_label,final_outcome,"
                "result_reason,pipe_color,operator_anon_id,model_version,config_version,fsm_state,source) "
                "VALUES(?,?,?,?,?,?,?,'OP_STATION_01',?,?,?,'live');"
            );
            bind_text(ins_c.get(), 1, cycle_id);
            bind_text(ins_c.get(), 2, now);
            bind_text(ins_c.get(), 3, now);
            bind_text(ins_c.get(), 4, lbl_status);
            bind_text(ins_c.get(), 5, outcome.value_or("WAITING"));
            bind_text_or_null(ins_c.get(), 6, opt_json_string(live_state, "result_reason"));
            bind_text(ins_c.get(), 7, pipe_color);
            bind_text_or_null(ins_c.get(), 8, opt_json_string(live_state, "model_version"));
            bind_text_or_null(ins_c.get(), 9, opt_json_string(live_state, "config_version"));
            bind_text(ins_c.get(), 10, fsm_state.value_or("INSPECTING"));
            sqlite3_step(ins_c.get());
        }
    }

    const std::string ev_id = insert_event_unlocked(
        cycle_id,
        "SAMPLE_" + to_upper_ascii(label),
        meta,
        fsm_state,
        fsm_state,
        outcome,
        "采集训练样本 (" + label + ")",
        cap_mono,
        frame_id,
        std::nullopt,
        now
    );

    {
        const std::string meta_str = meta.dump();
        StmtGuard ins_evd(db_, "INSERT INTO evidence VALUES(?,?,?,?,?,?,?,?,?,?,?);");
        bind_text(ins_evd.get(), 1, evidence_id);
        bind_text(ins_evd.get(), 2, cycle_id);
        bind_text(ins_evd.get(), 3, ev_id);
        bind_text(ins_evd.get(), 4, now);
        bind_text(ins_evd.get(), 5, ev_kind);
        bind_text(ins_evd.get(), 6, relpath);
        bind_text(ins_evd.get(), 7, "image/jpeg");
        bind_text(ins_evd.get(), 8, sha);
        sqlite3_bind_int64(ins_evd.get(), 9, frame_id.value_or(1));
        bind_double_or_null(ins_evd.get(), 10, cap_mono);
        bind_text(ins_evd.get(), 11, meta_str);
        if (sqlite3_step(ins_evd.get()) != SQLITE_DONE) {
            throw std::runtime_error(std::string("Failed to archive sample evidence: ") + sqlite3_errmsg(db_));
        }
    }

    tx.commit();
    file_guard.commit();

    return json{
        {"evidence_archived", true},
        {"evidence_id", evidence_id},
        {"evidence_url", "/api/evidence/" + evidence_id + "/file"},
        {"evidence_error", nullptr}
    };
}

json StationDatabase::list_evidence(int limit) const {
    const int clamped = std::clamp(limit, 1, 500);
    std::lock_guard<std::mutex> lock(mutex_);
    StmtGuard stmt(
        db_,
        "SELECT evidence_id, cycle_id, created_at_utc, kind, mime_type, sha256, "
        "frame_id, capture_monotonic_s, metadata_json "
        "FROM evidence ORDER BY created_at_utc DESC LIMIT ?;"
    );
    sqlite3_bind_int(stmt.get(), 1, clamped);
    json arr = json::array();
    while (sqlite3_step(stmt.get()) == SQLITE_ROW) {
        const std::string eid = col_text(stmt.get(), 0);
        json meta = parse_json_or(col_text(stmt.get(), 8), json::object());
        arr.push_back(json{
            {"evidence_id", eid},
            {"cycle_id", col_text(stmt.get(), 1)},
            {"created_at_utc", col_text(stmt.get(), 2)},
            {"kind", col_text(stmt.get(), 3)},
            {"mime_type", col_text(stmt.get(), 4)},
            {"sha256", col_text(stmt.get(), 5)},
            {"frame_id", col_int64_or_null_json(stmt.get(), 6)},
            {"capture_monotonic_s", col_double_or_null_json(stmt.get(), 7)},
            {"metadata", std::move(meta)},
            {"url", "/api/evidence/" + eid + "/file"}
        });
    }
    return arr;
}

EvidenceFileResult StationDatabase::get_evidence_file(const std::string& evidence_id) const {
    static const std::regex kEvIdRe("^[0-9a-f]{32}$");
    if (!std::regex_match(evidence_id, kEvIdRe)) {
        throw DatabaseHttpError(404, "EVIDENCE_NOT_FOUND");
    }

    std::string relpath;
    std::string mime_type;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        StmtGuard stmt(db_, "SELECT file_relpath, mime_type FROM evidence WHERE evidence_id=?;");
        bind_text(stmt.get(), 1, evidence_id);
        if (sqlite3_step(stmt.get()) != SQLITE_ROW) {
            throw DatabaseHttpError(404, "EVIDENCE_NOT_FOUND");
        }
        relpath = col_text(stmt.get(), 0);
        mime_type = col_text(stmt.get(), 1);
    }

    const auto full_path = data_root_ / path_from_utf8(relpath);
    std::error_code ec;
    if (!is_path_within(evidence_root_, full_path) || !std::filesystem::is_regular_file(full_path, ec)) {
        throw DatabaseHttpError(404, "EVIDENCE_NOT_FOUND");
    }
    return EvidenceFileResult{full_path, mime_type.empty() ? "image/jpeg" : mime_type};
}

json StationDatabase::delete_evidence(const std::string& evidence_id) {
    static const std::regex kEvIdRe("^[0-9a-f]{32}$");
    if (!std::regex_match(evidence_id, kEvIdRe)) {
        throw DatabaseHttpError(404, "EVIDENCE_NOT_FOUND");
    }

    std::string cycle_id;
    std::string relpath;
    std::lock_guard<std::mutex> lock(mutex_);
    {
        TransactionGuard tx(db_);
        {
            StmtGuard sel(db_, "SELECT cycle_id, file_relpath FROM evidence WHERE evidence_id=?;");
            bind_text(sel.get(), 1, evidence_id);
            if (sqlite3_step(sel.get()) != SQLITE_ROW) {
                throw DatabaseHttpError(404, "EVIDENCE_NOT_FOUND");
            }
            cycle_id = col_text(sel.get(), 0);
            relpath = col_text(sel.get(), 1);
        }
        {
            StmtGuard del(db_, "DELETE FROM evidence WHERE evidence_id=?;");
            bind_text(del.get(), 1, evidence_id);
            sqlite3_step(del.get());
        }
        tx.commit();
    }

    int freed = safe_unlink_evidence_file(relpath) ? 1 : 0;
    return json{
        {"deleted", true},
        {"evidence_id", evidence_id},
        {"cycle_id", cycle_id},
        {"deleted_files", freed},
        {"freed_files", freed}
    };
}

json StationDatabase::register_model(
    const std::string& model_name,
    const std::string& model_version,
    const std::string& sha256_hex_str,
    const std::string& license_status,
    const std::string& notes,
    const std::string& registered_by
) {
    static const std::regex kVerRe("^[A-Za-z0-9._-]{1,64}$");
    static const std::regex kShaRe("^[0-9a-fA-F]{64}$");

    if (model_name.empty() || model_name.size() > 128) {
        throw DatabaseHttpError(422, "INVALID_MODEL_NAME");
    }
    if (model_version.empty() || model_version == "." || model_version == ".." ||
        model_version.find("..") != std::string::npos || !std::regex_match(model_version, kVerRe)) {
        throw DatabaseHttpError(422, "INVALID_MODEL_VERSION");
    }
    if (!std::regex_match(sha256_hex_str, kShaRe)) {
        throw DatabaseHttpError(422, "INVALID_MODEL_SHA256");
    }
    if (license_status != "reviewed" && license_status != "needs_review" && license_status != "unknown") {
        throw DatabaseHttpError(422, "INVALID_LICENSE_STATUS");
    }
    if (notes.size() > 2000) {
        throw DatabaseHttpError(422, "NOTES_TOO_LONG");
    }

    std::string norm_sha = sha256_hex_str;
    std::transform(norm_sha.begin(), norm_sha.end(), norm_sha.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });

    const std::string model_id = random_token_hex(16);
    const std::string now = utc_now_iso();

    std::lock_guard<std::mutex> lock(mutex_);
    StmtGuard ins(db_, "INSERT INTO model_registry VALUES(?,?,?,?,?,?,?,?);");
    bind_text(ins.get(), 1, model_id);
    bind_text(ins.get(), 2, model_name);
    bind_text(ins.get(), 3, model_version);
    bind_text(ins.get(), 4, norm_sha);
    bind_text(ins.get(), 5, license_status);
    bind_text(ins.get(), 6, notes);
    bind_text(ins.get(), 7, now);
    bind_text(ins.get(), 8, registered_by);
    if (sqlite3_step(ins.get()) != SQLITE_DONE) {
        throw std::runtime_error(std::string("Failed to insert model_registry: ") + sqlite3_errmsg(db_));
    }

    return json{
        {"model_id", model_id},
        {"model_name", model_name},
        {"model_version", model_version},
        {"sha256", norm_sha},
        {"license_status", license_status},
        {"notes", notes}
    };
}

json StationDatabase::list_models(int limit) const {
    const int clamped = std::clamp(limit, 1, 200);
    std::lock_guard<std::mutex> lock(mutex_);
    StmtGuard stmt(
        db_,
        "SELECT model_id, model_name, model_version, sha256, license_status, notes, created_at_utc, registered_by "
        "FROM model_registry ORDER BY created_at_utc DESC LIMIT ?;"
    );
    sqlite3_bind_int(stmt.get(), 1, clamped);
    json arr = json::array();
    while (sqlite3_step(stmt.get()) == SQLITE_ROW) {
        arr.push_back(json{
            {"model_id", col_text(stmt.get(), 0)},
            {"model_name", col_text(stmt.get(), 1)},
            {"model_version", col_text(stmt.get(), 2)},
            {"sha256", col_text(stmt.get(), 3)},
            {"license_status", col_text(stmt.get(), 4)},
            {"notes", col_text(stmt.get(), 5)},
            {"created_at_utc", col_text(stmt.get(), 6)},
            {"registered_by", col_text(stmt.get(), 7)}
        });
    }
    return arr;
}

std::optional<json> StationDatabase::get_model_by_id(const std::string& model_id) const {
    static const std::regex kIdRe("^[A-Za-z0-9_-]{1,80}$");
    if (!std::regex_match(model_id, kIdRe)) return std::nullopt;

    std::lock_guard<std::mutex> lock(mutex_);
    StmtGuard stmt(
        db_,
        "SELECT model_id, model_name, model_version, sha256, license_status, notes, created_at_utc, registered_by "
        "FROM model_registry WHERE model_id=?;"
    );
    bind_text(stmt.get(), 1, model_id);
    if (sqlite3_step(stmt.get()) != SQLITE_ROW) return std::nullopt;
    return json{
        {"model_id", col_text(stmt.get(), 0)},
        {"model_name", col_text(stmt.get(), 1)},
        {"model_version", col_text(stmt.get(), 2)},
        {"sha256", col_text(stmt.get(), 3)},
        {"license_status", col_text(stmt.get(), 4)},
        {"notes", col_text(stmt.get(), 5)},
        {"created_at_utc", col_text(stmt.get(), 6)},
        {"registered_by", col_text(stmt.get(), 7)}
    };
}

json StationDatabase::delete_model(const std::string& model_id, const std::string& active_model_version) {
    static const std::regex kIdRe("^[A-Za-z0-9_-]{1,80}$");
    if (!std::regex_match(model_id, kIdRe)) {
        throw DatabaseHttpError(404, "MODEL_NOT_FOUND");
    }

    std::string version;
    int64_t remaining_same_version = 0;

    std::lock_guard<std::mutex> lock(mutex_);
    {
        TransactionGuard tx(db_);
        {
            StmtGuard sel(db_, "SELECT model_version FROM model_registry WHERE model_id=?;");
            bind_text(sel.get(), 1, model_id);
            if (sqlite3_step(sel.get()) != SQLITE_ROW) {
                throw DatabaseHttpError(404, "MODEL_NOT_FOUND");
            }
            version = col_text(sel.get(), 0);
        }

        if (!active_model_version.empty() && version == active_model_version) {
            throw DatabaseHttpError(409, "不能删除当前正在实时运行的模型，请先切换其他模型");
        }

        {
            StmtGuard del(db_, "DELETE FROM model_registry WHERE model_id=?;");
            bind_text(del.get(), 1, model_id);
            sqlite3_step(del.get());
        }
        {
            StmtGuard cnt(db_, "SELECT COUNT(*) FROM model_registry WHERE model_version=?;");
            bind_text(cnt.get(), 1, version);
            if (sqlite3_step(cnt.get()) == SQLITE_ROW) {
                remaining_same_version = sqlite3_column_int64(cnt.get(), 0);
            }
        }
        tx.commit();
    }

    bool deleted_artifact_dir = false;
    if (remaining_same_version == 0) {
        if (auto run_dir = safe_model_run_dir(version); run_dir.has_value()) {
            std::error_code ec;
            if (std::filesystem::is_directory(*run_dir, ec)) {
                std::filesystem::remove_all(*run_dir, ec);
                deleted_artifact_dir = !ec;
            }
        }
    }

    return json{
        {"deleted", true},
        {"model_id", model_id},
        {"model_version", version},
        {"deleted_artifact_dir", deleted_artifact_dir}
    };
}

}  // namespace igbt

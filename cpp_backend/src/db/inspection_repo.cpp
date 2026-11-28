#include "sqlite_helpers.hpp"

#include <algorithm>
#include <cstdio>

namespace igbt {

using db_internal::ExclusiveEvidenceFileGuard;
using db_internal::StmtGuard;
using db_internal::TransactionGuard;
using db_internal::bind_double_or_null;
using db_internal::bind_int64_or_null;
using db_internal::bind_text;
using db_internal::bind_text_or_null;
using db_internal::col_double_or_null_json;
using db_internal::col_int64_or_null_json;
using db_internal::col_text;
using db_internal::col_text_or_null_json;
using db_internal::opt_json_double;
using db_internal::opt_json_int64;
using db_internal::opt_json_string;
using db_internal::parse_iso_utc_epoch_ms;
using db_internal::parse_json_or;
using db_internal::to_upper_ascii;

json StationDatabase::cycle_summary_all_unlocked() const {
    int64_t total = 0, pass = 0, alarm = 0, view_invalid = 0, waiting = 0, fault = 0;
    StmtGuard stmt(db_, "SELECT final_outcome, COUNT(*) FROM cycles GROUP BY final_outcome;");
    while (sqlite3_step(stmt.get()) == SQLITE_ROW) {
        int64_t cnt = sqlite3_column_int64(stmt.get(), 1);
        total += cnt;
        std::string outcome = to_upper_ascii(col_text(stmt.get(), 0));
        if (outcome == "PASS") pass += cnt;
        else if (outcome == "ALARM") alarm += cnt;
        else if (outcome == "VIEW_INVALID") view_invalid += cnt;
        else if (outcome == "FAULT") fault += cnt;
        else waiting += cnt;
    }
    return json{
        {"total", total},
        {"pass", pass},
        {"alarm", alarm},
        {"view_invalid", view_invalid},
        {"waiting", waiting},
        {"fault", fault}
    };
}

json StationDatabase::attach_latest_evidence_and_summary_unlocked(json state) const {
    if (!state.is_object()) state = json::object();
    StmtGuard stmt(db_, "SELECT evidence_id, kind FROM evidence ORDER BY created_at_utc DESC LIMIT 1;");
    if (sqlite3_step(stmt.get()) == SQLITE_ROW) {
        std::string eid = col_text(stmt.get(), 0);
        std::string kind = col_text(stmt.get(), 1);
        state["latest_evidence_url"] = "/api/evidence/" + eid + "/file";
        state["latest_evidence_kind"] = kind;
    } else {
        state.erase("latest_evidence_url");
        state.erase("latest_evidence_kind");
    }
    state["cycle_summary_all"] = cycle_summary_all_unlocked();
    return state;
}

bool StationDatabase::is_stale_live_transition_unlocked(const json& state_data) const {
    if (auto cid = opt_json_string(state_data, "cycle_id"); cid.has_value()) {
        if (deleted_cycles_.find(*cid) != deleted_cycles_.end()) {
            return true;
        }
    }

    StmtGuard stmt(db_, "SELECT purge_generation, purged_at_utc FROM station_purge_state WHERE singleton_id=1;");
    if (sqlite3_step(stmt.get()) != SQLITE_ROW || sqlite3_column_type(stmt.get(), 1) == SQLITE_NULL) {
        return false;
    }

    const int64_t purged_gen = sqlite3_column_int64(stmt.get(), 0);
    const std::string purged_utc = col_text(stmt.get(), 1);
    if (purged_utc.empty()) return false;

    if (auto state_gen = opt_json_int64(state_data, "purge_generation"); state_gen.has_value()) {
        if (*state_gen < purged_gen) return true;
    }

    auto cap_mono = opt_json_double(state_data, "capture_monotonic_s");
    std::optional<int64_t> state_ms;
    if (auto raw_utc = opt_json_string(state_data, "updated_at_utc"); raw_utc.has_value()) {
        state_ms = parse_iso_utc_epoch_ms(*raw_utc);
    }
    auto purged_ms = parse_iso_utc_epoch_ms(purged_utc);

    if (cap_mono.has_value() && purge_cutoff_monotonic_.has_value()) {
        const double cutoff = *purge_cutoff_monotonic_;
        if (*cap_mono < cutoff - 0.001) return true;
        if (*cap_mono <= cutoff && (!state_ms.has_value() || !purged_ms.has_value() || *state_ms <= *purged_ms)) {
            return true;
        }
        if (state_ms.has_value() && purged_ms.has_value() && *state_ms < *purged_ms) {
            return true;
        }
        return false;
    }

    if (state_ms.has_value() && purged_ms.has_value()) {
        return *state_ms <= *purged_ms;
    }
    return false;
}

std::string StationDatabase::insert_event_unlocked(
    const std::optional<std::string>& cycle_id,
    const std::string& event_type,
    const json& payload,
    const std::optional<std::string>& state_before,
    const std::optional<std::string>& state_after,
    const std::optional<std::string>& outcome,
    const std::optional<std::string>& reason,
    std::optional<double> capture_monotonic_s,
    std::optional<int64_t> frame_id,
    const std::optional<std::string>& explicit_event_id,
    const std::optional<std::string>& explicit_created_utc
) {
    const std::string ev_id = (explicit_event_id.has_value() && !explicit_event_id->empty())
                                  ? *explicit_event_id
                                  : random_token_hex(16);
    if (explicit_event_id.has_value() && !explicit_event_id->empty()) {
        StmtGuard chk(db_, "SELECT event_id FROM events WHERE event_id=?;");
        bind_text(chk.get(), 1, ev_id);
        if (sqlite3_step(chk.get()) == SQLITE_ROW) {
            return ev_id;
        }
    }

    const std::string created = (explicit_created_utc.has_value() && !explicit_created_utc->empty())
                                    ? *explicit_created_utc
                                    : utc_now_iso();
    const std::string payload_str = payload.dump();

    StmtGuard ins(db_, "INSERT INTO events VALUES(?,?,?,?,?,?,?,?,?,?,?);");
    bind_text(ins.get(), 1, ev_id);
    bind_text_or_null(ins.get(), 2, cycle_id);
    bind_text(ins.get(), 3, created);
    bind_double_or_null(ins.get(), 4, capture_monotonic_s);
    bind_int64_or_null(ins.get(), 5, frame_id);
    bind_text(ins.get(), 6, event_type);
    bind_text_or_null(ins.get(), 7, state_before);
    bind_text_or_null(ins.get(), 8, state_after);
    bind_text_or_null(ins.get(), 9, outcome);
    bind_text_or_null(ins.get(), 10, reason);
    bind_text(ins.get(), 11, payload_str);
    if (sqlite3_step(ins.get()) != SQLITE_DONE) {
        throw std::runtime_error(std::string("Failed to insert event: ") + sqlite3_errmsg(db_));
    }
    return ev_id;
}

json StationDatabase::list_cycles(int limit) const {
    const int clamped = std::clamp(limit, 1, 500);
    std::lock_guard<std::mutex> lock(mutex_);
    StmtGuard stmt(
        db_,
        "SELECT cycle_id, created_at_utc, updated_at_utc, initial_label, final_outcome, "
        "result_reason, pipe_color, operator_anon_id, model_version, config_version, fsm_state, source "
        "FROM cycles ORDER BY updated_at_utc DESC LIMIT ?;"
    );
    sqlite3_bind_int(stmt.get(), 1, clamped);
    json arr = json::array();
    while (sqlite3_step(stmt.get()) == SQLITE_ROW) {
        arr.push_back(json{
            {"cycle_id", col_text(stmt.get(), 0)},
            {"created_at_utc", col_text(stmt.get(), 1)},
            {"updated_at_utc", col_text(stmt.get(), 2)},
            {"initial_label", col_text_or_null_json(stmt.get(), 3)},
            {"final_outcome", col_text(stmt.get(), 4)},
            {"result_reason", col_text_or_null_json(stmt.get(), 5)},
            {"pipe_color", col_text_or_null_json(stmt.get(), 6)},
            {"operator_anon_id", col_text_or_null_json(stmt.get(), 7)},
            {"model_version", col_text_or_null_json(stmt.get(), 8)},
            {"config_version", col_text_or_null_json(stmt.get(), 9)},
            {"fsm_state", col_text(stmt.get(), 10)},
            {"source", col_text(stmt.get(), 11)}
        });
    }
    return arr;
}

json StationDatabase::list_cycle_events(const std::string& raw_cycle_id, int limit) const {
    const std::string cycle_id = validate_cycle_id(raw_cycle_id);
    const int clamped = std::clamp(limit, 1, 1000);
    std::lock_guard<std::mutex> lock(mutex_);
    StmtGuard stmt(
        db_,
        "SELECT event_id, cycle_id, created_at_utc, capture_monotonic_s, frame_id, "
        "event_type, state_before, state_after, outcome, reason, payload_json "
        "FROM events WHERE cycle_id=? ORDER BY created_at_utc DESC LIMIT ?;"
    );
    bind_text(stmt.get(), 1, cycle_id);
    sqlite3_bind_int(stmt.get(), 2, clamped);
    json arr = json::array();
    while (sqlite3_step(stmt.get()) == SQLITE_ROW) {
        std::string raw_payload = col_text(stmt.get(), 10);
        json parsed_payload = parse_json_or(raw_payload, json::object());
        arr.push_back(json{
            {"event_id", col_text(stmt.get(), 0)},
            {"cycle_id", col_text_or_null_json(stmt.get(), 1)},
            {"created_at_utc", col_text(stmt.get(), 2)},
            {"capture_monotonic_s", col_double_or_null_json(stmt.get(), 3)},
            {"frame_id", col_int64_or_null_json(stmt.get(), 4)},
            {"event_type", col_text(stmt.get(), 5)},
            {"state_before", col_text_or_null_json(stmt.get(), 6)},
            {"state_after", col_text_or_null_json(stmt.get(), 7)},
            {"outcome", col_text_or_null_json(stmt.get(), 8)},
            {"reason", col_text_or_null_json(stmt.get(), 9)},
            {"payload_json", raw_payload},
            {"payload", std::move(parsed_payload)}
        });
    }
    return arr;
}

json StationDatabase::delete_cycle(const std::string& raw_cycle_id) {
    const std::string cycle_id = validate_cycle_id(raw_cycle_id);
    std::vector<std::string> ev_relpaths;
    int deleted_evidence = 0;
    int deleted_events = 0;
    int deleted_cycles = 0;

    std::lock_guard<std::mutex> lock(mutex_);
    {
        TransactionGuard tx(db_);
        {
            StmtGuard chk(db_, "SELECT 1 FROM cycles WHERE cycle_id=?;");
            bind_text(chk.get(), 1, cycle_id);
            if (sqlite3_step(chk.get()) != SQLITE_ROW) {
                throw DatabaseHttpError(404, "CYCLE_NOT_FOUND");
            }
        }
        {
            StmtGuard sel(db_, "SELECT file_relpath FROM evidence WHERE cycle_id=?;");
            bind_text(sel.get(), 1, cycle_id);
            while (sqlite3_step(sel.get()) == SQLITE_ROW) {
                ev_relpaths.push_back(col_text(sel.get(), 0));
            }
        }
        {
            StmtGuard del_evd(db_, "DELETE FROM evidence WHERE cycle_id=?;");
            bind_text(del_evd.get(), 1, cycle_id);
            sqlite3_step(del_evd.get());
            deleted_evidence = sqlite3_changes(db_);
        }
        {
            StmtGuard del_evs(db_, "DELETE FROM events WHERE cycle_id=?;");
            bind_text(del_evs.get(), 1, cycle_id);
            sqlite3_step(del_evs.get());
            deleted_events = sqlite3_changes(db_);
        }
        {
            StmtGuard del_cyc(db_, "DELETE FROM cycles WHERE cycle_id=?;");
            bind_text(del_cyc.get(), 1, cycle_id);
            sqlite3_step(del_cyc.get());
            deleted_cycles = sqlite3_changes(db_);
        }
        tx.commit();
    }

    if (deleted_cycles_.size() >= kMaxTrackedDeletedCycles) {
        deleted_cycles_.clear();
    }
    deleted_cycles_.insert(cycle_id);

    int deleted_files = 0;
    for (const auto& rel : ev_relpaths) {
        if (safe_unlink_evidence_file(rel)) ++deleted_files;
    }
    auto cycle_dir = evidence_root_ / path_from_utf8(cycle_id);
    if (is_path_within(evidence_root_, cycle_dir)) {
        std::error_code ec;
        std::filesystem::remove(cycle_dir, ec);
    }

    return json{
        {"deleted", true},
        {"cycle_id", cycle_id},
        {"deleted_cycles", deleted_cycles},
        {"deleted_events", deleted_events},
        {"deleted_evidence", deleted_evidence},
        {"deleted_files", deleted_files},
        {"freed_files", deleted_files}
    };
}

json StationDatabase::purge_cycles(const std::string& scope) {
    if (scope != "simulated_only" && scope != "all") {
        throw DatabaseHttpError(422, "INVALID_PURGE_SCOPE");
    }

    std::lock_guard<std::mutex> lock(mutex_);
    int deleted_cycles = 0;
    int deleted_events = 0;
    int deleted_evidence = 0;
    int deleted_files = 0;
    bool vacuumed = false;

    if (scope == "simulated_only") {
        std::vector<std::string> ev_relpaths;
        {
            TransactionGuard tx(db_);
            {
                StmtGuard sel(
                    db_,
                    "SELECT file_relpath FROM evidence "
                    "WHERE cycle_id IN (SELECT cycle_id FROM cycles WHERE source='simulated');"
                );
                while (sqlite3_step(sel.get()) == SQLITE_ROW) {
                    ev_relpaths.push_back(col_text(sel.get(), 0));
                }
            }
            {
                StmtGuard del_evd(
                    db_,
                    "DELETE FROM evidence WHERE cycle_id IN (SELECT cycle_id FROM cycles WHERE source='simulated');"
                );
                sqlite3_step(del_evd.get());
                deleted_evidence = sqlite3_changes(db_);
            }
            {
                StmtGuard del_evs(
                    db_,
                    "DELETE FROM events WHERE cycle_id IN (SELECT cycle_id FROM cycles WHERE source='simulated');"
                );
                sqlite3_step(del_evs.get());
                deleted_events = sqlite3_changes(db_);
            }
            {
                StmtGuard del_cyc(db_, "DELETE FROM cycles WHERE source='simulated';");
                sqlite3_step(del_cyc.get());
                deleted_cycles = sqlite3_changes(db_);
            }
            tx.commit();
        }
        for (const auto& rel : ev_relpaths) {
            if (safe_unlink_evidence_file(rel)) ++deleted_files;
        }
    } else {
        const auto pre_purge_files = snapshot_evidence_files();
        const std::string purged_utc = utc_now_iso();
        const double purged_mono = monotonic_seconds();
        std::vector<std::string> ev_relpaths;
        {
            TransactionGuard tx(db_);
            {
                StmtGuard sel(db_, "SELECT file_relpath FROM evidence;");
                while (sqlite3_step(sel.get()) == SQLITE_ROW) {
                    ev_relpaths.push_back(col_text(sel.get(), 0));
                }
            }
            {
                StmtGuard del_evd(db_, "DELETE FROM evidence;");
                sqlite3_step(del_evd.get());
                deleted_evidence = sqlite3_changes(db_);
            }
            {
                StmtGuard del_evs(db_, "DELETE FROM events;");
                sqlite3_step(del_evs.get());
                deleted_events = sqlite3_changes(db_);
            }
            {
                StmtGuard del_cyc(db_, "DELETE FROM cycles;");
                sqlite3_step(del_cyc.get());
                deleted_cycles = sqlite3_changes(db_);
            }
            {
                StmtGuard upd_p(
                    db_,
                    "UPDATE station_purge_state "
                    "SET purge_generation = purge_generation + 1, purged_at_utc = ?, purged_monotonic_s = ? "
                    "WHERE singleton_id = 1;"
                );
                bind_text(upd_p.get(), 1, purged_utc);
                sqlite3_bind_double(upd_p.get(), 2, purged_mono);
                sqlite3_step(upd_p.get());
            }
            tx.commit();
        }
        purge_cutoff_monotonic_ = purged_mono;
        deleted_cycles_.clear();

        for (const auto& rel : ev_relpaths) {
            if (safe_unlink_evidence_file(rel)) ++deleted_files;
        }
        deleted_files += safe_clean_evidence_dir(pre_purge_files);

        exec_sql_unlocked("VACUUM;");
        vacuumed = true;
    }

    return json{
        {"purged", true},
        {"scope", scope},
        {"deleted_cycles", deleted_cycles},
        {"deleted_events", deleted_events},
        {"deleted_evidence", deleted_evidence},
        {"deleted_files", deleted_files},
        {"freed_files", deleted_files},
        {"vacuumed", vacuumed}
    };
}

bool StationDatabase::record_live_transition(
    const json& state_data,
    const std::optional<std::string>& state_before,
    const std::vector<uint8_t>& evidence_jpeg,
    const std::optional<MesOutboxEnqueueRequest>& mes_outbox
) {
    try {
        std::lock_guard<std::mutex> lock(mutex_);
        if (is_stale_live_transition_unlocked(state_data)) {
            return true;
        }

        const std::string now = utc_now_iso();
        json persisted_state = state_data.is_object() ? state_data : json::object();
        persisted_state["state_source"] = "live";

        std::optional<std::string> cycle_id = opt_json_string(state_data, "cycle_id");
        if (cycle_id.has_value() && cycle_id->empty()) cycle_id = std::nullopt;
        if (cycle_id.has_value()) {
            validate_cycle_id(*cycle_id);
        }

        std::optional<std::string> transition_event_id = opt_json_string(state_data, "transition_event_id");
        if (transition_event_id.has_value() && transition_event_id->empty()) {
            transition_event_id = std::nullopt;
        }

        const std::string outcome = opt_json_string(state_data, "outcome").value_or("WAITING");
        const std::string fsm_state = opt_json_string(state_data, "fsm_state").value_or("WAIT_PART");
        const auto result_reason = opt_json_string(state_data, "result_reason");
        const auto label_status = opt_json_string(state_data, "label_status");
        const auto pipe_color = opt_json_string(state_data, "pipe_color");
        const auto operator_id = opt_json_string(state_data, "operator_anon_id");
        const auto model_ver = opt_json_string(state_data, "model_version");
        const auto config_ver = opt_json_string(state_data, "config_version");
        const auto cap_mono = opt_json_double(state_data, "capture_monotonic_s");
        const auto frame_id = opt_json_int64(state_data, "frame_id");

        TransactionGuard tx(db_);
        {
            const std::string state_str = persisted_state.dump();
            StmtGuard upd_st(db_, "UPDATE station_state SET updated_at_utc=?, state_json=? WHERE singleton_id=1;");
            bind_text(upd_st.get(), 1, now);
            bind_text(upd_st.get(), 2, state_str);
            sqlite3_step(upd_st.get());
        }

        std::optional<ExclusiveEvidenceFileGuard> ev_file_guard;
        if (cycle_id.has_value()) {
            bool exists = false;
            {
                StmtGuard chk(db_, "SELECT 1 FROM cycles WHERE cycle_id=?;");
                bind_text(chk.get(), 1, *cycle_id);
                exists = (sqlite3_step(chk.get()) == SQLITE_ROW);
            }
            if (!exists) {
                StmtGuard ins_c(
                    db_,
                    "INSERT INTO cycles(cycle_id,created_at_utc,updated_at_utc,initial_label,final_outcome,"
                    "result_reason,pipe_color,operator_anon_id,model_version,config_version,fsm_state,source) "
                    "VALUES(?,?,?,?,?,?,?,?,?,?,?,'live');"
                );
                bind_text(ins_c.get(), 1, *cycle_id);
                bind_text(ins_c.get(), 2, now);
                bind_text(ins_c.get(), 3, now);
                bind_text_or_null(ins_c.get(), 4, label_status);
                bind_text(ins_c.get(), 5, outcome);
                bind_text_or_null(ins_c.get(), 6, result_reason);
                bind_text_or_null(ins_c.get(), 7, pipe_color);
                bind_text_or_null(ins_c.get(), 8, operator_id);
                bind_text_or_null(ins_c.get(), 9, model_ver);
                bind_text_or_null(ins_c.get(), 10, config_ver);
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
                bind_text_or_null(upd_c.get(), 3, result_reason);
                bind_text_or_null(upd_c.get(), 4, pipe_color);
                bind_text_or_null(upd_c.get(), 5, operator_id);
                bind_text_or_null(upd_c.get(), 6, model_ver);
                bind_text_or_null(upd_c.get(), 7, config_ver);
                bind_text(upd_c.get(), 8, fsm_state);
                bind_text(upd_c.get(), 9, *cycle_id);
                sqlite3_step(upd_c.get());
            }

            const std::string ev_type = result_reason.value_or("STATE_CHANGE");
            const std::string ev_id = insert_event_unlocked(
                cycle_id,
                ev_type,
                persisted_state,
                state_before,
                fsm_state,
                outcome,
                result_reason,
                cap_mono,
                frame_id,
                transition_event_id,
                now
            );

            if (outcome == "ALARM" && !evidence_jpeg.empty()) {
                bool dup_ev = false;
                {
                    StmtGuard chk_ev(db_, "SELECT 1 FROM evidence WHERE cycle_id=? AND event_id=? LIMIT 1;");
                    bind_text(chk_ev.get(), 1, *cycle_id);
                    bind_text(chk_ev.get(), 2, ev_id);
                    dup_ev = (sqlite3_step(chk_ev.get()) == SQLITE_ROW);
                }
                if (!dup_ev) {
                    const std::string evidence_id = random_token_hex(16);
                    const std::string sha = sha256_hex(evidence_jpeg);
                    const std::string relpath = "evidence/" + *cycle_id + "/" + evidence_id + ".jpg";
                    const auto abs_path = data_root_ / path_from_utf8(relpath);

                    ev_file_guard.emplace(evidence_root_, abs_path, evidence_jpeg.data(), evidence_jpeg.size());

                    json meta{
                        {"pipe_color", pipe_color.value_or("unknown")},
                        {"operation_event", result_reason.value_or("ALARM_AUTO_CAPTURE")},
                        {"operator_anon_id", operator_id.value_or("OP_STATION_01")},
                        {"label_status", label_status.has_value() ? json(*label_status) : json(nullptr)},
                        {"captured_at_utc", now}
                    };
                    const std::string meta_str = meta.dump();

                    StmtGuard ins_evd(db_, "INSERT INTO evidence VALUES(?,?,?,?,?,?,?,?,?,?,?);");
                    bind_text(ins_evd.get(), 1, evidence_id);
                    bind_text(ins_evd.get(), 2, *cycle_id);
                    bind_text(ins_evd.get(), 3, ev_id);
                    bind_text(ins_evd.get(), 4, now);
                    bind_text(ins_evd.get(), 5, "anomaly");
                    bind_text(ins_evd.get(), 6, relpath);
                    bind_text(ins_evd.get(), 7, "image/jpeg");
                    bind_text(ins_evd.get(), 8, sha);
                    sqlite3_bind_int64(ins_evd.get(), 9, frame_id.value_or(1));
                    bind_double_or_null(ins_evd.get(), 10, cap_mono);
                    bind_text(ins_evd.get(), 11, meta_str);
                    if (sqlite3_step(ins_evd.get()) != SQLITE_DONE) {
                        throw std::runtime_error(std::string("Failed to insert alarm evidence: ") + sqlite3_errmsg(db_));
                    }
                }
            }
        }

        if (mes_outbox.has_value()) {
            mes_insert_outbox_unlocked(*mes_outbox);
        }

        tx.commit();
        if (ev_file_guard.has_value()) ev_file_guard->commit();
        if (++write_ops_since_checkpoint_ >= 100) {
            write_ops_since_checkpoint_ = 0;
            try {
                exec_sql_unlocked("PRAGMA wal_checkpoint(PASSIVE);");
            } catch (const std::exception& exc) {
                std::fprintf(stderr, "[StationDatabase] Passive WAL checkpoint skipped: %s\n", exc.what());
            }
        }
        return true;
    } catch (const std::exception& exc) {
        std::fprintf(stderr, "[StationDatabase] record_live_transition failed: %s\n", exc.what());
        return false;
    } catch (...) {
        std::fprintf(stderr, "[StationDatabase] record_live_transition failed: unknown error\n");
        return false;
    }
}

}  // namespace igbt

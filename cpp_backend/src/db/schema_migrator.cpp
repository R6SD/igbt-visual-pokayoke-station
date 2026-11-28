#include "sqlite_helpers.hpp"

#include <chrono>
#include <set>
#include <vector>

namespace igbt {

using db_internal::StmtGuard;
using db_internal::TransactionGuard;
using db_internal::bind_text;
using db_internal::col_text;

namespace {

int json_int_or(const json& obj, const char* key, int fallback) {
    if (obj.is_object() && obj.contains(key) &&
        obj[key].is_number_integer() && !obj[key].is_boolean()) {
        return obj[key].get<int>();
    }
    return fallback;
}

std::string json_str_or(const json& obj, const char* key, const std::string& fallback = {}) {
    if (obj.is_object() && obj.contains(key) && obj[key].is_string()) {
        return obj[key].get<std::string>();
    }
    return fallback;
}

}  // namespace

void StationDatabase::open_and_initialize() {
    std::lock_guard<std::mutex> lock(mutex_);
    std::error_code ec;
    std::filesystem::create_directories(data_root_, ec);
    std::filesystem::create_directories(evidence_root_, ec);
    if (db_path_.has_parent_path()) {
        std::filesystem::create_directories(db_path_.parent_path(), ec);
    }

    const std::string db_utf8 = path_to_utf8(db_path_);
    int rc = sqlite3_open_v2(
        db_utf8.c_str(),
        &db_,
        SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_FULLMUTEX,
        nullptr
    );
    if (rc != SQLITE_OK) {
        std::string err = db_ ? sqlite3_errmsg(db_) : "sqlite3_open_v2 failed";
        if (db_) {
            sqlite3_close_v2(db_);
            db_ = nullptr;
        }
        throw std::runtime_error("Failed to open SQLite database '" + db_utf8 + "': " + err);
    }

    sqlite3_busy_timeout(db_, 10000);
    exec_sql_unlocked("PRAGMA journal_mode=WAL;");
    exec_sql_unlocked("PRAGMA foreign_keys=ON;");
    exec_sql_unlocked("PRAGMA synchronous=FULL;");
    exec_sql_unlocked("PRAGMA journal_size_limit=67108864;");
    exec_sql_unlocked("PRAGMA wal_autocheckpoint=1000;");

    exec_sql_unlocked(R"SQL(
        CREATE TABLE IF NOT EXISTS cycles (
            cycle_id TEXT PRIMARY KEY,
            created_at_utc TEXT NOT NULL,
            updated_at_utc TEXT NOT NULL,
            initial_label TEXT,
            final_outcome TEXT NOT NULL DEFAULT 'WAITING',
            result_reason TEXT,
            pipe_color TEXT,
            operator_anon_id TEXT,
            model_version TEXT,
            config_version TEXT,
            fsm_state TEXT NOT NULL DEFAULT 'WAIT_PART',
            source TEXT NOT NULL DEFAULT 'station'
        );
        CREATE TABLE IF NOT EXISTS events (
            event_id TEXT PRIMARY KEY,
            cycle_id TEXT,
            created_at_utc TEXT NOT NULL,
            capture_monotonic_s REAL,
            frame_id INTEGER,
            event_type TEXT NOT NULL,
            state_before TEXT,
            state_after TEXT,
            outcome TEXT,
            reason TEXT,
            payload_json TEXT NOT NULL,
            FOREIGN KEY(cycle_id) REFERENCES cycles(cycle_id)
        );
        CREATE INDEX IF NOT EXISTS events_cycle_idx ON events(cycle_id, created_at_utc);
        CREATE TABLE IF NOT EXISTS evidence (
            evidence_id TEXT PRIMARY KEY,
            cycle_id TEXT NOT NULL,
            event_id TEXT NOT NULL,
            created_at_utc TEXT NOT NULL,
            kind TEXT NOT NULL,
            file_relpath TEXT NOT NULL UNIQUE,
            mime_type TEXT NOT NULL,
            sha256 TEXT NOT NULL,
            frame_id INTEGER,
            capture_monotonic_s REAL,
            metadata_json TEXT NOT NULL,
            FOREIGN KEY(cycle_id) REFERENCES cycles(cycle_id),
            FOREIGN KEY(event_id) REFERENCES events(event_id)
        );
        CREATE TABLE IF NOT EXISTS configuration_history (
            config_version INTEGER PRIMARY KEY,
            roi_config_version TEXT NOT NULL,
            created_at_utc TEXT NOT NULL,
            changed_by TEXT NOT NULL,
            config_json TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS config_current (
            singleton_id INTEGER PRIMARY KEY CHECK(singleton_id=1),
            config_version INTEGER NOT NULL,
            roi_config_version TEXT NOT NULL,
            updated_at_utc TEXT NOT NULL,
            changed_by TEXT NOT NULL,
            config_json TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS model_registry (
            model_id TEXT PRIMARY KEY,
            model_name TEXT NOT NULL,
            model_version TEXT NOT NULL,
            sha256 TEXT NOT NULL,
            license_status TEXT NOT NULL,
            notes TEXT NOT NULL,
            created_at_utc TEXT NOT NULL,
            registered_by TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS station_state (
            singleton_id INTEGER PRIMARY KEY CHECK(singleton_id=1),
            updated_at_utc TEXT NOT NULL,
            state_json TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS station_purge_state (
            singleton_id INTEGER PRIMARY KEY CHECK(singleton_id=1),
            purge_generation INTEGER NOT NULL DEFAULT 0,
            purged_at_utc TEXT,
            purged_monotonic_s REAL
        );
        CREATE TABLE IF NOT EXISTS camera_optics (
            singleton_id INTEGER PRIMARY KEY CHECK(singleton_id=1),
            updated_at_utc TEXT NOT NULL,
            changed_by TEXT NOT NULL,
            optics_json TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS station_evidence_policy (
            singleton_id INTEGER PRIMARY KEY CHECK(singleton_id=1),
            updated_at_utc TEXT NOT NULL,
            changed_by TEXT NOT NULL,
            policy_json TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS red_rabbit_samples (
            sample_uid TEXT PRIMARY KEY,
            sample_type TEXT NOT NULL CHECK (sample_type IN ('OK_GOLDEN','NG_UNMARKED','NG_PARTIAL','NG_REVERSED','NG_OOD')),
            expected_verdict TEXT NOT NULL CHECK (expected_verdict IN ('PASS','ALARM')),
            product_family TEXT NOT NULL,
            is_active INTEGER NOT NULL DEFAULT 1,
            calibrated_by TEXT NOT NULL,
            expires_at_ms INTEGER NOT NULL,
            created_at_ms INTEGER NOT NULL
        );
        CREATE TABLE IF NOT EXISTS red_rabbit_sessions (
            session_id TEXT PRIMARY KEY,
            station_id TEXT NOT NULL,
            trigger_reason TEXT NOT NULL CHECK (trigger_reason IN ('SHIFT_CHANGE','INTERVAL_EXPIRED','LOT_CHANGE','COLD_BOOT','CRASH_RECOVERY','MODEL_OR_OPTICS_CHANGE','MANUAL_AUDIT')),
            operator_id TEXT NOT NULL,
            lot_id TEXT NOT NULL,
            required_plan TEXT NOT NULL,
            status TEXT NOT NULL CHECK (status IN ('IN_PROGRESS','PASSED','FAILED','TIMEOUT','ABORTED')),
            started_at_ms INTEGER NOT NULL,
            completed_at_ms INTEGER,
            model_sha256 TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS red_rabbit_attempts (
            attempt_id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL REFERENCES red_rabbit_sessions(session_id),
            step_index INTEGER NOT NULL,
            sample_uid TEXT NOT NULL REFERENCES red_rabbit_samples(sample_uid),
            expected_verdict TEXT NOT NULL,
            actual_verdict TEXT NOT NULL,
            ood_energy REAL,
            ood_mahalanobis REAL,
            is_match INTEGER NOT NULL CHECK (is_match IN (0,1)),
            evidence_dir TEXT NOT NULL,
            recorded_at_ms INTEGER NOT NULL
        );
        CREATE TABLE IF NOT EXISTS station_lock_audit (
            audit_seq INTEGER PRIMARY KEY AUTOINCREMENT,
            event_id TEXT NOT NULL UNIQUE,
            event_type TEXT NOT NULL CHECK (event_type IN ('CHALLENGE_FAIL_LOCK','WATCHDOG_FAULT_LOCK','MES_OFFLINE_LOCK','ENGINEER_UNLOCK','POLICY_OVERRIDE')),
            actor_id TEXT NOT NULL,
            actor_role TEXT NOT NULL CHECK (actor_role IN ('SYSTEM','OPERATOR','ENGINEER','QE')),
            reason_code TEXT NOT NULL,
            comment TEXT NOT NULL,
            related_session TEXT,
            created_at_ms INTEGER NOT NULL,
            prev_hash TEXT NOT NULL,
            row_hash TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_rr_sessions_time ON red_rabbit_sessions(started_at_ms DESC);
        CREATE INDEX IF NOT EXISTS idx_lock_audit_time ON station_lock_audit(created_at_ms DESC);
        CREATE TABLE IF NOT EXISTS mes_outbox_queue (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            idempotency_key TEXT NOT NULL UNIQUE,
            cycle_id TEXT NOT NULL,
            work_order_id TEXT NOT NULL,
            lot_id TEXT NOT NULL,
            tube_seq INTEGER NOT NULL,
            endpoint_path TEXT NOT NULL,
            payload_json TEXT NOT NULL,
            status TEXT NOT NULL CHECK (status IN ('PENDING','IN_FLIGHT','ACKED','DEAD_LETTER')),
            retry_count INTEGER NOT NULL DEFAULT 0,
            next_retry_at_ms INTEGER NOT NULL,
            last_http_code INTEGER,
            last_error TEXT,
            response_body TEXT,
            created_at_ms INTEGER NOT NULL,
            acked_at_ms INTEGER
        );
        CREATE INDEX IF NOT EXISTS idx_mes_outbox_sched ON mes_outbox_queue(status, next_retry_at_ms);
        CREATE INDEX IF NOT EXISTS idx_mes_outbox_lot ON mes_outbox_queue(lot_id, id DESC);
        CREATE TABLE IF NOT EXISTS mes_active_lot (
            singleton_id INTEGER PRIMARY KEY CHECK(singleton_id=1),
            work_order_id TEXT NOT NULL,
            lot_id TEXT NOT NULL,
            part_number TEXT NOT NULL,
            expected_pipe_color TEXT NOT NULL,
            lot_status TEXT NOT NULL CHECK (lot_status IN ('ACTIVE','HOLD','SCRAP')),
            signature_sha256 TEXT NOT NULL,
            validated_at_ms INTEGER NOT NULL,
            expires_at_ms INTEGER NOT NULL,
            tube_seq INTEGER NOT NULL DEFAULT 0,
            offline_used_count INTEGER NOT NULL DEFAULT 0,
            offline_started_at_ms INTEGER,
            updated_at_ms INTEGER NOT NULL
        );
        CREATE TABLE IF NOT EXISTS mes_runtime_policy (
            singleton_id INTEGER PRIMARY KEY CHECK(singleton_id=1),
            whitelist_approved INTEGER NOT NULL DEFAULT 0,
            whitelist_actor_id TEXT NOT NULL DEFAULT '',
            whitelist_actor_role TEXT NOT NULL DEFAULT '',
            whitelist_reason TEXT NOT NULL DEFAULT '',
            whitelist_max_tubes INTEGER NOT NULL DEFAULT 50,
            whitelist_max_duration_ms INTEGER NOT NULL DEFAULT 1800000,
            whitelist_approved_at_ms INTEGER NOT NULL DEFAULT 0,
            recall_locked INTEGER NOT NULL DEFAULT 0,
            recall_status TEXT NOT NULL DEFAULT '',
            recall_lot_id TEXT NOT NULL DEFAULT '',
            recall_work_order_id TEXT NOT NULL DEFAULT '',
            recall_reason TEXT NOT NULL DEFAULT '',
            recall_affected_keys TEXT NOT NULL DEFAULT '[]',
            recall_triggered_at_ms INTEGER NOT NULL DEFAULT 0,
            updated_at_ms INTEGER NOT NULL DEFAULT 0
        );
    )SQL");

    if (!column_exists_unlocked("cycles", "source")) {
        TransactionGuard tx(db_);
        exec_sql_unlocked("ALTER TABLE cycles ADD COLUMN source TEXT NOT NULL DEFAULT 'station';");
        backfill_legacy_cycle_sources_unlocked();
        tx.commit();
    }

    const std::string now = utc_now_iso();
    {
        StmtGuard chk(db_, "SELECT config_version, roi_config_version, created_at_utc, changed_by, config_json FROM configuration_history ORDER BY config_version DESC LIMIT 1;");
        if (sqlite3_step(chk.get()) != SQLITE_ROW) {
            const json def_cfg = default_config();
            const std::string cfg_str = def_cfg.dump();
            StmtGuard ins_hist(db_, "INSERT INTO configuration_history VALUES(0, 'ROI_UNCALIBRATED', ?, 'system', ?);");
            bind_text(ins_hist.get(), 1, now);
            bind_text(ins_hist.get(), 2, cfg_str);
            sqlite3_step(ins_hist.get());

            StmtGuard ins_cur(db_, "INSERT OR REPLACE INTO config_current VALUES(1, 0, 'ROI_UNCALIBRATED', ?, 'system', ?);");
            bind_text(ins_cur.get(), 1, now);
            bind_text(ins_cur.get(), 2, cfg_str);
            sqlite3_step(ins_cur.get());
        } else {
            int ver = sqlite3_column_int(chk.get(), 0);
            std::string roi_ver = col_text(chk.get(), 1);
            std::string created = col_text(chk.get(), 2);
            std::string actor = col_text(chk.get(), 3);
            std::string cfg_str = col_text(chk.get(), 4);

            // Upgrade uncalibrated v0 legacy 1408x768 default to 1280x720 while preserving calibrated configs
            if (ver == 0 && roi_ver == "ROI_UNCALIBRATED") {
                json parsed = json::parse(cfg_str, nullptr, false);
                if (!parsed.is_discarded() && parsed.is_object() &&
                    json_int_or(parsed, "camera_width", 0) != kDefaultCameraWidth &&
                    (!parsed.contains("rois") || parsed["rois"].empty())) {
                    parsed["camera_width"] = kDefaultCameraWidth;
                    parsed["camera_height"] = kDefaultCameraHeight;
                    cfg_str = parsed.dump();
                    StmtGuard upd_hist(db_, "UPDATE configuration_history SET config_json=? WHERE config_version=0;");
                    bind_text(upd_hist.get(), 1, cfg_str);
                    sqlite3_step(upd_hist.get());
                }
            }

            StmtGuard chk_cur(db_, "SELECT 1 FROM config_current WHERE singleton_id=1;");
            if (sqlite3_step(chk_cur.get()) != SQLITE_ROW) {
                StmtGuard ins_cur(db_, "INSERT INTO config_current VALUES(1, ?, ?, ?, ?, ?);");
                sqlite3_bind_int(ins_cur.get(), 1, ver);
                bind_text(ins_cur.get(), 2, roi_ver);
                bind_text(ins_cur.get(), 3, created.empty() ? now : created);
                bind_text(ins_cur.get(), 4, actor.empty() ? "system" : actor);
                bind_text(ins_cur.get(), 5, cfg_str);
                sqlite3_step(ins_cur.get());
            }
        }
    }

    {
        StmtGuard chk(db_, "SELECT 1 FROM station_state WHERE singleton_id=1;");
        if (sqlite3_step(chk.get()) != SQLITE_ROW) {
            const std::string init_str = default_station_state().dump();
            StmtGuard ins(db_, "INSERT INTO station_state VALUES(1, ?, ?);");
            bind_text(ins.get(), 1, now);
            bind_text(ins.get(), 2, init_str);
            sqlite3_step(ins.get());
        }
    }

    {
        StmtGuard chk(db_, "SELECT 1 FROM station_purge_state WHERE singleton_id=1;");
        if (sqlite3_step(chk.get()) != SQLITE_ROW) {
            exec_sql_unlocked("INSERT INTO station_purge_state(singleton_id, purge_generation, purged_at_utc, purged_monotonic_s) VALUES(1, 0, NULL, NULL);");
        }
    }

    {
        StmtGuard chk(db_, "SELECT COUNT(*) FROM red_rabbit_samples;");
        if (sqlite3_step(chk.get()) == SQLITE_ROW && sqlite3_column_int(chk.get(), 0) == 0) {
            const int64_t now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::system_clock::now().time_since_epoch()
            ).count();
            const int64_t expires_ms = now_ms + 365LL * 24 * 3600 * 1000;
            struct SeedSample {
                const char* uid;
                const char* type;
                const char* verdict;
            };
            constexpr SeedSample kSeeds[] = {
                {"RR-OK-001", "OK_GOLDEN", "PASS"},
                {"RR-NG-UNMARKED-001", "NG_UNMARKED", "ALARM"},
                {"RR-NG-PARTIAL-001", "NG_PARTIAL", "ALARM"},
                {"RR-NG-REVERSED-001", "NG_REVERSED", "ALARM"},
            };
            TransactionGuard tx(db_);
            for (const auto& s : kSeeds) {
                StmtGuard ins(
                    db_,
                    "INSERT INTO red_rabbit_samples(sample_uid, sample_type, expected_verdict, product_family, is_active, calibrated_by, expires_at_ms, created_at_ms) "
                    "VALUES(?,?,?,?,1,'system',?,?);"
                );
                bind_text(ins.get(), 1, s.uid);
                bind_text(ins.get(), 2, s.type);
                bind_text(ins.get(), 3, s.verdict);
                bind_text(ins.get(), 4, "IGBT_TO247");
                sqlite3_bind_int64(ins.get(), 5, expires_ms);
                sqlite3_bind_int64(ins.get(), 6, now_ms);
                if (sqlite3_step(ins.get()) != SQLITE_DONE) {
                    throw std::runtime_error(std::string("Failed to seed red_rabbit_samples: ") + sqlite3_errmsg(db_));
                }
            }
            tx.commit();
        }
    }
}

bool StationDatabase::column_exists_unlocked(const std::string& table_name, const std::string& col_name) const {
    const std::string pragma = "PRAGMA table_info(" + table_name + ");";
    StmtGuard stmt(db_, pragma.c_str());
    while (sqlite3_step(stmt.get()) == SQLITE_ROW) {
        if (col_text(stmt.get(), 1) == col_name) return true;
    }
    return false;
}

void StationDatabase::backfill_legacy_cycle_sources_unlocked() {
    static const std::set<std::string> kSimEvents = {
        "SCENARIO_A_PASS", "SCENARIO_B_PASS", "SCENARIO_C_PASS",
        "SCENARIO_ALARM", "SCENARIO_INITIAL_ALARM", "SCENARIO_BARE_HAND_ALARM",
        "SCENARIO_GLARE_INVALID", "SCENARIO_RESET"
    };

    std::vector<std::string> cycle_ids;
    {
        StmtGuard stmt(db_, "SELECT cycle_id FROM cycles;");
        while (sqlite3_step(stmt.get()) == SQLITE_ROW) {
            cycle_ids.push_back(col_text(stmt.get(), 0));
        }
    }

    for (const auto& cid : cycle_ids) {
        bool has_sim_evidence = false;
        bool has_live_marker = false;
        bool has_station_marker = false;
        int ev_count = 0;
        bool all_events_are_sim_transitions = false;

        {
            StmtGuard evd(db_, "SELECT metadata_json FROM evidence WHERE cycle_id=?;");
            bind_text(evd.get(), 1, cid);
            while (sqlite3_step(evd.get()) == SQLITE_ROW) {
                const json meta = json::parse(col_text(evd.get(), 0), nullptr, false);
                if (meta.is_discarded() || !meta.is_object()) {
                    has_station_marker = true;
                    continue;
                }
                const std::string op_ev = json_str_or(meta, "operation_event");
                if (kSimEvents.find(op_ev) != kSimEvents.end()) {
                    has_sim_evidence = true;
                } else if (op_ev == "LIVE_CAMERA_MANUAL_CAPTURE" ||
                           op_ev == "ALARM_AUTO_CAPTURE" ||
                           op_ev.rfind("DATASET_SAMPLE_", 0) == 0) {
                    has_live_marker = true;
                } else {
                    has_station_marker = true;
                }
            }
        }

        {
            StmtGuard evs(db_, "SELECT event_type, payload_json FROM events WHERE cycle_id=?;");
            bind_text(evs.get(), 1, cid);
            bool seen_any = false;
            bool all_trans = true;
            while (sqlite3_step(evs.get()) == SQLITE_ROW) {
                seen_any = true;
                ++ev_count;
                const std::string ev_type = col_text(evs.get(), 0);
                const json payload = json::parse(col_text(evs.get(), 1), nullptr, false);
                if (payload.is_discarded() || !payload.is_object()) {
                    all_trans = false;
                    has_station_marker = true;
                    continue;
                }
                if (json_str_or(payload, "record_type") == "STATE_TRANSITION") {
                    continue;
                }
                all_trans = false;
                if (ev_type == "LIVE_CAPTURE" ||
                    ev_type.rfind("SAMPLE_", 0) == 0 ||
                    json_str_or(payload, "live_stream_url") == "/api/camera/stream" ||
                    json_str_or(payload, "state_source") == "live") {
                    has_live_marker = true;
                } else if (ev_type.rfind("EVIDENCE_", 0) == 0 &&
                           kSimEvents.find(json_str_or(payload, "operation_event")) != kSimEvents.end()) {
                    has_sim_evidence = true;
                } else {
                    has_station_marker = true;
                }
            }
            all_events_are_sim_transitions = seen_any && all_trans && ev_count > 0;
        }

        if ((has_sim_evidence || all_events_are_sim_transitions) && !has_station_marker && !has_live_marker) {
            StmtGuard upd(db_, "UPDATE cycles SET source='simulated' WHERE cycle_id=?;");
            bind_text(upd.get(), 1, cid);
            sqlite3_step(upd.get());
        } else if (has_live_marker && !has_station_marker && !has_sim_evidence) {
            StmtGuard upd(db_, "UPDATE cycles SET source='live' WHERE cycle_id=?;");
            bind_text(upd.get(), 1, cid);
            sqlite3_step(upd.get());
        }
    }
}

}  // namespace igbt

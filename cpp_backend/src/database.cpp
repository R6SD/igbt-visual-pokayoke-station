#include "igbt/database.hpp"
#include "db/sqlite_helpers.hpp"

#include <cstdio>

namespace igbt {

namespace {

using db_internal::StmtGuard;
using db_internal::bind_text;
using db_internal::col_text;
using db_internal::opt_json_string;

std::filesystem::path resolve_abs_path(const std::filesystem::path& target) {
    std::error_code ec;
    auto abs_p = std::filesystem::absolute(target, ec);
    return ec ? target : abs_p;
}

std::filesystem::path resolve_db_path(
    const std::filesystem::path& resolved_root,
    const std::optional<std::filesystem::path>& explicit_db_path
) {
    if (explicit_db_path.has_value()) {
        return resolve_abs_path(*explicit_db_path);
    }
    std::error_code ec;
    auto sqlite3_candidate = resolved_root / "station.sqlite3";
    auto db_candidate = resolved_root / "station.db";
    if (std::filesystem::exists(sqlite3_candidate, ec)) {
        return sqlite3_candidate;
    }
    if (std::filesystem::exists(db_candidate, ec)) {
        return db_candidate;
    }
    return sqlite3_candidate;
}

}  // namespace

StationDatabase::StationDatabase(
    std::filesystem::path data_root,
    std::optional<std::filesystem::path> explicit_db_path
) : data_root_(resolve_abs_path(data_root)),
    db_path_(resolve_db_path(data_root_, explicit_db_path)),
    evidence_root_(data_root_ / "evidence") {
    open_and_initialize();
}

StationDatabase::~StationDatabase() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (db_) {
        try {
            exec_sql_unlocked("PRAGMA wal_checkpoint(TRUNCATE);");
        } catch (const std::exception& exc) {
            std::fprintf(stderr, "[StationDatabase] WAL checkpoint skipped on close: %s\n", exc.what());
        } catch (...) {
            std::fprintf(stderr, "[StationDatabase] WAL checkpoint skipped on close: unknown error\n");
        }
        sqlite3_close_v2(db_);
        db_ = nullptr;
    }
}

json StationDatabase::get_persisted_station_state() const {
    std::lock_guard<std::mutex> lock(mutex_);
    StmtGuard stmt(db_, "SELECT state_json FROM station_state WHERE singleton_id=1;");
    if (sqlite3_step(stmt.get()) == SQLITE_ROW) {
        const json parsed = json::parse(col_text(stmt.get(), 0), nullptr, false);
        if (!parsed.is_discarded()) {
            return parsed;
        }
    }
    return default_station_state();
}

void StationDatabase::set_persisted_station_state(const json& state_data) {
    std::lock_guard<std::mutex> lock(mutex_);
    const std::string now = opt_json_string(state_data, "updated_at_utc").value_or(utc_now_iso());
    const std::string dumped = state_data.dump();
    StmtGuard stmt(db_, "UPDATE station_state SET updated_at_utc=?, state_json=? WHERE singleton_id=1;");
    bind_text(stmt.get(), 1, now);
    bind_text(stmt.get(), 2, dumped);
    sqlite3_step(stmt.get());
}

json StationDatabase::cycle_summary_all() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return cycle_summary_all_unlocked();
}

json StationDatabase::attach_latest_evidence_and_summary(json state) const {
    std::lock_guard<std::mutex> lock(mutex_);
    return attach_latest_evidence_and_summary_unlocked(std::move(state));
}

}  // namespace igbt

#include "sqlite_helpers.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <regex>

namespace igbt {

using db_internal::StmtGuard;
using db_internal::TransactionGuard;
using db_internal::bind_text;
using db_internal::col_text;
using db_internal::directory_file_usage;

void StationDatabase::exec_sql_unlocked(const std::string& sql) const {
    char* errmsg = nullptr;
    if (sqlite3_exec(db_, sql.c_str(), nullptr, nullptr, &errmsg) != SQLITE_OK) {
        std::string err = errmsg ? errmsg : "SQLite exec error";
        if (errmsg) sqlite3_free(errmsg);
        throw std::runtime_error(err);
    }
}

void StationDatabase::run_wal_checkpoint_truncate() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (db_) {
        exec_sql_unlocked("PRAGMA wal_checkpoint(TRUNCATE);");
        write_ops_since_checkpoint_ = 0;
    }
}

json StationDatabase::pragma_diagnostics() const {
    std::lock_guard<std::mutex> lock(mutex_);
    int sync_mode = -1;
    int64_t journal_limit = -1;
    std::string journal_mode;
    if (db_) {
        {
            StmtGuard st(db_, "PRAGMA synchronous;");
            if (sqlite3_step(st.get()) == SQLITE_ROW) sync_mode = sqlite3_column_int(st.get(), 0);
        }
        {
            StmtGuard st(db_, "PRAGMA journal_size_limit;");
            if (sqlite3_step(st.get()) == SQLITE_ROW) journal_limit = sqlite3_column_int64(st.get(), 0);
        }
        {
            StmtGuard st(db_, "PRAGMA journal_mode;");
            if (sqlite3_step(st.get()) == SQLITE_ROW) journal_mode = col_text(st.get(), 0);
        }
    }
    return json{
        {"synchronous", sync_mode},
        {"journal_size_limit", journal_limit},
        {"journal_mode", journal_mode}
    };
}

bool StationDatabase::safe_unlink_evidence_file(const std::string& file_relpath) const {
    if (file_relpath.empty()) return false;
    std::error_code ec;
    auto candidate = data_root_ / path_from_utf8(file_relpath);
    if (!is_path_within(evidence_root_, candidate)) {
        return false;
    }
    if (std::filesystem::is_regular_file(candidate, ec)) {
        bool removed = std::filesystem::remove(candidate, ec);
        auto parent = candidate.parent_path();
        auto abs_ev_root = std::filesystem::weakly_canonical(evidence_root_, ec);
        auto abs_parent = std::filesystem::weakly_canonical(parent, ec);
        if (!ec && abs_parent != abs_ev_root && is_path_within(evidence_root_, parent)) {
            std::filesystem::remove(parent, ec);
        }
        return removed;
    }
    return false;
}

std::vector<std::filesystem::path> StationDatabase::snapshot_evidence_files() const {
    std::vector<std::filesystem::path> files;
    std::error_code ec;
    if (!std::filesystem::is_directory(evidence_root_, ec)) return files;
    for (auto it = std::filesystem::recursive_directory_iterator(
             evidence_root_, std::filesystem::directory_options::skip_permission_denied, ec);
         !ec && it != std::filesystem::recursive_directory_iterator();
         it.increment(ec)) {
        std::error_code fec;
        if (it->is_regular_file(fec) && is_path_within(evidence_root_, it->path())) {
            files.push_back(it->path());
        }
    }
    return files;
}

int StationDatabase::safe_clean_evidence_dir(const std::vector<std::filesystem::path>& allowed_files) const {
    std::error_code ec;
    if (!std::filesystem::is_directory(evidence_root_, ec)) return 0;
    int removed = 0;
    for (const auto& p : allowed_files) {
        if (!is_path_within(evidence_root_, p)) continue;
        std::error_code fec;
        if (std::filesystem::is_regular_file(p, fec) && std::filesystem::remove(p, fec)) {
            ++removed;
        }
    }

    std::vector<std::filesystem::path> dirs;
    for (auto it = std::filesystem::recursive_directory_iterator(
             evidence_root_, std::filesystem::directory_options::skip_permission_denied, ec);
         !ec && it != std::filesystem::recursive_directory_iterator();
         it.increment(ec)) {
        std::error_code dec;
        if (it->is_directory(dec) && is_path_within(evidence_root_, it->path())) {
            dirs.push_back(it->path());
        }
    }
    std::sort(dirs.begin(), dirs.end(), [](const auto& a, const auto& b) {
        return a.wstring().size() > b.wstring().size();
    });
    for (const auto& d : dirs) {
        std::error_code dec;
        std::filesystem::remove(d, dec);
    }
    return removed;
}

std::optional<std::filesystem::path> StationDatabase::safe_model_run_dir(const std::string& version) const {
    static const std::regex kVerRe("^[A-Za-z0-9._-]{1,80}$");
    if (version.empty() || version == "." || version == ".." ||
        version.find("..") != std::string::npos || !std::regex_match(version, kVerRe)) {
        return std::nullopt;
    }
    const auto runs_root = data_root_ / "runs" / "label_classifier";
    const auto candidate = runs_root / path_from_utf8(version);
    if (!is_path_within(runs_root, candidate)) {
        return std::nullopt;
    }
    std::error_code ec;
    if (std::filesystem::weakly_canonical(candidate.parent_path(), ec) !=
        std::filesystem::weakly_canonical(runs_root, ec)) {
        return std::nullopt;
    }
    return candidate;
}

json StationDatabase::enforce_evidence_quota(std::uint64_t max_bytes, double min_free_ratio) {
    std::lock_guard<std::mutex> lock(mutex_);
    std::error_code ec;
    std::uint64_t total_bytes = 0;
    if (std::filesystem::exists(evidence_root_, ec)) {
        for (const auto& entry : std::filesystem::recursive_directory_iterator(evidence_root_, ec)) {
            if (entry.is_regular_file(ec)) {
                const auto fsz = entry.file_size(ec);
                if (!ec) total_bytes += static_cast<std::uint64_t>(fsz);
            }
        }
    }

    auto current_free_ratio = [&]() -> double {
        std::error_code sec;
        const auto sp = std::filesystem::space(evidence_root_, sec);
        if (sec || sp.capacity == 0) return 1.0;
        return static_cast<double>(sp.available) / static_cast<double>(sp.capacity);
    };

    int deleted_count = 0;
    std::uint64_t freed_bytes = 0;
    double free_ratio = current_free_ratio();

    while (db_ && (total_bytes > max_bytes || free_ratio < min_free_ratio)) {
        std::string ev_id;
        std::string relpath;
        {
            StmtGuard sel(
                db_,
                "SELECT evidence_id, file_relpath FROM evidence "
                "ORDER BY (CASE WHEN kind='anomaly' THEN 1 ELSE 0 END) ASC, created_at_utc ASC LIMIT 1;"
            );
            if (sqlite3_step(sel.get()) != SQLITE_ROW) {
                break;
            }
            ev_id = col_text(sel.get(), 0);
            relpath = col_text(sel.get(), 1);
        }

        const auto full_path = data_root_ / path_from_utf8(relpath);
        std::uint64_t file_sz = 0;
        std::error_code fec;
        if (is_path_within(evidence_root_, full_path) && std::filesystem::is_regular_file(full_path, fec)) {
            const auto sz = std::filesystem::file_size(full_path, fec);
            if (!fec) file_sz = static_cast<std::uint64_t>(sz);
        }

        {
            TransactionGuard tx(db_);
            StmtGuard del(db_, "DELETE FROM evidence WHERE evidence_id=?;");
            bind_text(del.get(), 1, ev_id);
            sqlite3_step(del.get());
            tx.commit();
        }

        if (safe_unlink_evidence_file(relpath) || file_sz == 0) {
            total_bytes = (total_bytes > file_sz) ? (total_bytes - file_sz) : 0;
            freed_bytes += file_sz;
        }
        ++deleted_count;
        free_ratio = current_free_ratio();
    }

    int deleted_burst_dirs = 0;
    if (total_bytes > max_bytes || free_ratio < min_free_ratio) {
        const std::filesystem::path bursts_root = evidence_root_ / "bursts";
        std::error_code bec;
        if (std::filesystem::exists(bursts_root, bec) && std::filesystem::is_directory(bursts_root, bec)) {
            struct BurstDirEntry {
                std::filesystem::file_time_type mtime{};
                std::string name;
                std::filesystem::path path;
                std::uint64_t bytes{0};
            };
            std::vector<BurstDirEntry> burst_dirs;
            for (std::filesystem::directory_iterator dit(bursts_root, bec), dend;
                 !bec && dit != dend;
                 dit.increment(bec)) {
                std::error_code dec;
                if (!dit->is_directory(dec) || !is_path_within(evidence_root_, dit->path())) {
                    continue;
                }
                BurstDirEntry item;
                item.path = dit->path();
                item.name = path_to_utf8(item.path.filename());
                item.mtime = dit->last_write_time(dec);
                std::error_code rec;
                for (std::filesystem::recursive_directory_iterator rit(item.path, rec), rend;
                     !rec && rit != rend;
                     rit.increment(rec)) {
                    std::error_code fec;
                    if (rit->is_regular_file(fec)) {
                        const auto fsz = rit->file_size(fec);
                        if (!fec) item.bytes += static_cast<std::uint64_t>(fsz);
                    }
                }
                burst_dirs.push_back(std::move(item));
            }
            std::sort(burst_dirs.begin(), burst_dirs.end(), [](const BurstDirEntry& a, const BurstDirEntry& b) {
                if (a.mtime != b.mtime) return a.mtime < b.mtime;
                return a.name < b.name;
            });
            for (const auto& item : burst_dirs) {
                if (total_bytes <= max_bytes && free_ratio >= min_free_ratio) break;
                std::error_code rme;
                std::filesystem::remove_all(item.path, rme);
                if (!rme) {
                    total_bytes = (total_bytes > item.bytes) ? (total_bytes - item.bytes) : 0;
                    freed_bytes += item.bytes;
                    ++deleted_burst_dirs;
                    free_ratio = current_free_ratio();
                }
            }
        }
    }

    if (deleted_count > 0 && db_) {
        try {
            exec_sql_unlocked("PRAGMA wal_checkpoint(TRUNCATE);");
            write_ops_since_checkpoint_ = 0;
        } catch (const std::exception& exc) {
            std::fprintf(stderr, "[StationDatabase] WAL truncate after quota purge skipped: %s\n", exc.what());
        }
    }

    return json{
        {"deleted_count", deleted_count},
        {"deleted_burst_dirs", deleted_burst_dirs},
        {"freed_bytes", freed_bytes},
        {"remaining_bytes", total_bytes}
    };
}

json StationDatabase::storage_overview(const json& training_stats, const std::string& active_model_version) const {
    std::error_code ec;
    const uint64_t db_bytes = std::filesystem::is_regular_file(db_path_, ec)
                                  ? std::filesystem::file_size(db_path_, ec)
                                  : 0;
    const auto [ev_files, ev_bytes] = directory_file_usage(evidence_root_);

    int64_t cycles_cnt = 0, events_cnt = 0, evidence_cnt = 0, config_cnt = 0, model_cnt = 0;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        auto count_table = [&](const char* sql) -> int64_t {
            StmtGuard s(db_, sql);
            return sqlite3_step(s.get()) == SQLITE_ROW ? sqlite3_column_int64(s.get(), 0) : 0;
        };
        cycles_cnt = count_table("SELECT COUNT(*) FROM cycles;");
        events_cnt = count_table("SELECT COUNT(*) FROM events;");
        evidence_cnt = count_table("SELECT COUNT(*) FROM evidence;");
        config_cnt = count_table("SELECT COUNT(*) FROM configuration_history;");
        model_cnt = count_table("SELECT COUNT(*) FROM model_registry;");
    }

    const double db_size_kb = std::round((static_cast<double>(db_bytes) / 1024.0) * 100.0) / 100.0;
    const double ev_size_mb = std::round((static_cast<double>(ev_bytes) / (1024.0 * 1024.0)) * 1000.0) / 1000.0;

    json class_counts = json::object();
    if (training_stats.contains("class_counts")) {
        class_counts = training_stats["class_counts"];
    } else if (training_stats.contains("counts_by_class")) {
        class_counts = training_stats["counts_by_class"];
    }

    json active_ver_json = nullptr;
    if (!active_model_version.empty() && active_model_version != kHeuristicModelVersion) {
        active_ver_json = active_model_version;
    }

    return json{
        {"business_db", json{
            {"db_path", path_to_utf8(db_path_)},
            {"db_size_kb", db_size_kb},
            {"evidence_dir", path_to_utf8(evidence_root_)},
            {"evidence_files", ev_files},
            {"evidence_size_mb", ev_size_mb},
            {"tables", json{
                {"cycles", cycles_cnt},
                {"events", events_cnt},
                {"evidence", evidence_cnt},
                {"configuration_history", config_cnt},
                {"model_registry", model_cnt}
            }}
        }},
        {"training_dataset", json{
            {"dataset_dir", training_stats.value("dataset_dir", path_to_utf8(data_root_ / "dataset"))},
            {"manifest_path", training_stats.value("manifest_path", path_to_utf8(data_root_ / "dataset" / "manifest.csv"))},
            {"total_samples", training_stats.value("total_samples", 0)},
            {"class_counts", class_counts},
            {"independent_tube_groups", training_stats.value("independent_tube_groups", 0)},
            {"coco_annotations", training_stats.value("coco_annotations", 0)},
            {"dataset_size_mb", training_stats.value("dataset_size_mb", 0.0)}
        }},
        {"model_artifacts", json{
            {"runs_dir", training_stats.value("runs_dir", path_to_utf8(data_root_ / "runs" / "label_classifier"))},
            {"run_count", training_stats.value("run_count", 0)},
            {"models_size_mb", training_stats.value("models_size_mb", 0.0)},
            {"active_model_version", active_ver_json}
        }}
    };
}

}  // namespace igbt

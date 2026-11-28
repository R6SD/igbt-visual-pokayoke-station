#pragma once

#include "igbt/database.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace igbt::db_internal {

class StmtGuard {
public:
    StmtGuard(sqlite3* db, const char* sql) {
        if (sqlite3_prepare_v2(db, sql, -1, &stmt_, nullptr) != SQLITE_OK) {
            std::string err = db ? sqlite3_errmsg(db) : "null sqlite3 handle";
            throw std::runtime_error("SQLite prepare failed: " + err);
        }
    }
    ~StmtGuard() {
        if (stmt_) sqlite3_finalize(stmt_);
    }
    StmtGuard(const StmtGuard&) = delete;
    StmtGuard& operator=(const StmtGuard&) = delete;

    sqlite3_stmt* get() const noexcept { return stmt_; }

private:
    sqlite3_stmt* stmt_{nullptr};
};

class TransactionGuard {
public:
    explicit TransactionGuard(sqlite3* db) : db_(db) {
        char* errmsg = nullptr;
        if (sqlite3_exec(db_, "BEGIN IMMEDIATE TRANSACTION;", nullptr, nullptr, &errmsg) != SQLITE_OK) {
            std::string msg = errmsg ? errmsg : "BEGIN IMMEDIATE failed";
            if (errmsg) sqlite3_free(errmsg);
            throw std::runtime_error(msg);
        }
    }
    ~TransactionGuard() {
        if (!committed_ && db_) {
            sqlite3_exec(db_, "ROLLBACK;", nullptr, nullptr, nullptr);
        }
    }
    TransactionGuard(const TransactionGuard&) = delete;
    TransactionGuard& operator=(const TransactionGuard&) = delete;

    void commit() {
        if (committed_) return;
        char* errmsg = nullptr;
        if (sqlite3_exec(db_, "COMMIT;", nullptr, nullptr, &errmsg) != SQLITE_OK) {
            std::string msg = errmsg ? errmsg : "COMMIT failed";
            if (errmsg) sqlite3_free(errmsg);
            throw std::runtime_error(msg);
        }
        committed_ = true;
    }

private:
    sqlite3* db_{nullptr};
    bool committed_{false};
};

// Exclusive file creation ('xb' semantics via CREATE_NEW) that cleans up on failure unless committed
class ExclusiveEvidenceFileGuard {
public:
    ExclusiveEvidenceFileGuard(
        const std::filesystem::path& evidence_root,
        const std::filesystem::path& target_path,
        const void* data,
        std::size_t size
    ) : path_(target_path) {
        std::error_code ec;
        std::filesystem::create_directories(evidence_root, ec);
        if (target_path.has_parent_path()) {
            std::filesystem::create_directories(target_path.parent_path(), ec);
        }
        if (!is_path_within(evidence_root, target_path)) {
            throw DatabaseHttpError(400, "INVALID_EVIDENCE_PATH");
        }

        const std::wstring wpath = target_path.wstring();
        HANDLE hFile = CreateFileW(
            wpath.c_str(),
            GENERIC_WRITE,
            0,
            nullptr,
            CREATE_NEW,
            FILE_ATTRIBUTE_NORMAL,
            nullptr
        );
        if (hFile == INVALID_HANDLE_VALUE) {
            DWORD err = GetLastError();
            if (err == ERROR_FILE_EXISTS || err == ERROR_ALREADY_EXISTS) {
                throw DatabaseHttpError(409, "EVIDENCE_NAME_COLLISION_RETRY");
            }
            throw std::runtime_error("CreateFileW failed for evidence file, error=" + std::to_string(err));
        }

        created_ = true;
        const auto* ptr = static_cast<const uint8_t*>(data);
        std::size_t remaining = size;
        while (remaining > 0) {
            DWORD chunk = static_cast<DWORD>(std::min<std::size_t>(remaining, std::size_t{1} << 20));
            DWORD written = 0;
            BOOL ok = WriteFile(hFile, ptr, chunk, &written, nullptr);
            if (!ok || written == 0) {
                CloseHandle(hFile);
                cleanup();
                throw std::runtime_error("WriteFile failed for evidence file");
            }
            ptr += written;
            remaining -= written;
        }
        FlushFileBuffers(hFile);
        CloseHandle(hFile);
    }

    ~ExclusiveEvidenceFileGuard() {
        if (created_ && !committed_) {
            cleanup();
        }
    }
    ExclusiveEvidenceFileGuard(const ExclusiveEvidenceFileGuard&) = delete;
    ExclusiveEvidenceFileGuard& operator=(const ExclusiveEvidenceFileGuard&) = delete;

    void commit() noexcept { committed_ = true; }

private:
    void cleanup() noexcept {
        std::error_code ec;
        std::filesystem::remove(path_, ec);
    }

    std::filesystem::path path_;
    bool created_{false};
    bool committed_{false};
};

inline void bind_text_or_null(sqlite3_stmt* stmt, int idx, const std::optional<std::string>& val) {
    if (val.has_value()) {
        sqlite3_bind_text(stmt, idx, val->c_str(), static_cast<int>(val->size()), SQLITE_TRANSIENT);
    } else {
        sqlite3_bind_null(stmt, idx);
    }
}

inline void bind_text(sqlite3_stmt* stmt, int idx, const std::string& val) {
    sqlite3_bind_text(stmt, idx, val.c_str(), static_cast<int>(val.size()), SQLITE_TRANSIENT);
}

inline void bind_double_or_null(sqlite3_stmt* stmt, int idx, const std::optional<double>& val) {
    if (val.has_value() && std::isfinite(*val)) {
        sqlite3_bind_double(stmt, idx, *val);
    } else {
        sqlite3_bind_null(stmt, idx);
    }
}

inline void bind_int64_or_null(sqlite3_stmt* stmt, int idx, const std::optional<int64_t>& val) {
    if (val.has_value()) {
        sqlite3_bind_int64(stmt, idx, *val);
    } else {
        sqlite3_bind_null(stmt, idx);
    }
}

inline std::string col_text(sqlite3_stmt* stmt, int idx) {
    const unsigned char* txt = sqlite3_column_text(stmt, idx);
    if (!txt) return {};
    int n = sqlite3_column_bytes(stmt, idx);
    return std::string(reinterpret_cast<const char*>(txt), static_cast<std::size_t>(std::max(0, n)));
}

inline json col_text_or_null_json(sqlite3_stmt* stmt, int idx) {
    if (sqlite3_column_type(stmt, idx) == SQLITE_NULL) return nullptr;
    return col_text(stmt, idx);
}

inline json col_double_or_null_json(sqlite3_stmt* stmt, int idx) {
    if (sqlite3_column_type(stmt, idx) == SQLITE_NULL) return nullptr;
    return sqlite3_column_double(stmt, idx);
}

inline json col_int64_or_null_json(sqlite3_stmt* stmt, int idx) {
    if (sqlite3_column_type(stmt, idx) == SQLITE_NULL) return nullptr;
    return static_cast<int64_t>(sqlite3_column_int64(stmt, idx));
}

inline std::optional<std::string> opt_json_string(const json& obj, const char* key) {
    if (!obj.is_object() || !obj.contains(key) || obj[key].is_null()) return std::nullopt;
    if (obj[key].is_string()) return obj[key].get<std::string>();
    if (obj[key].is_number_integer()) return std::to_string(obj[key].get<int64_t>());
    return std::nullopt;
}

inline std::optional<double> opt_json_double(const json& obj, const char* key) {
    if (!obj.is_object() || !obj.contains(key) || obj[key].is_null() || obj[key].is_boolean()) {
        return std::nullopt;
    }
    if (obj[key].is_number()) {
        double v = obj[key].get<double>();
        if (std::isfinite(v)) return v;
    }
    return std::nullopt;
}

inline std::optional<int64_t> opt_json_int64(const json& obj, const char* key) {
    if (!obj.is_object() || !obj.contains(key) || obj[key].is_null() || obj[key].is_boolean()) {
        return std::nullopt;
    }
    if (obj[key].is_number_integer()) {
        return obj[key].get<int64_t>();
    }
    return std::nullopt;
}

inline json parse_json_or(const std::string& raw, json fallback = json::object()) {
    json parsed = json::parse(raw, nullptr, false);
    if (parsed.is_discarded()) return fallback;
    return parsed;
}

inline std::string format_resolution_str(const json& state) {
    const auto cw = opt_json_int64(state, "camera_width");
    const auto ch = opt_json_int64(state, "camera_height");
    if (cw.has_value() && ch.has_value()) {
        return std::to_string(*cw) + "x" + std::to_string(*ch);
    }
    return "1280x720";
}

inline std::string utc_iso_offset_ms(int64_t delta_ms) {
    using namespace std::chrono;
    auto tp = system_clock::now() + milliseconds(delta_ms);
    auto total_ms = duration_cast<milliseconds>(tp.time_since_epoch()).count();
    std::time_t secs = static_cast<std::time_t>(total_ms / 1000);
    int64_t rem_ms = total_ms % 1000;
    if (rem_ms < 0) {
        rem_ms += 1000;
        --secs;
    }
    std::tm gmt{};
    gmtime_s(&gmt, &secs);
    std::ostringstream oss;
    oss << std::put_time(&gmt, "%Y-%m-%dT%H:%M:%S")
        << '.' << std::setw(3) << std::setfill('0') << rem_ms << "Z";
    return oss.str();
}

// Parse ISO-8601 UTC timestamp to epoch milliseconds for monotonic/UTC ordering checks
inline std::optional<int64_t> parse_iso_utc_epoch_ms(const std::string& iso) {
    if (iso.size() < 19) return std::nullopt;
    int y = 0, m = 0, d = 0, hh = 0, mm = 0, ss = 0;
    if (std::sscanf(iso.c_str(), "%4d-%2d-%2dT%2d:%2d:%2d", &y, &m, &d, &hh, &mm, &ss) != 6) {
        return std::nullopt;
    }
    std::tm tm_val{};
    tm_val.tm_year = y - 1900;
    tm_val.tm_mon = m - 1;
    tm_val.tm_mday = d;
    tm_val.tm_hour = hh;
    tm_val.tm_min = mm;
    tm_val.tm_sec = ss;
    std::time_t epoch_s = _mkgmtime(&tm_val);
    if (epoch_s < 0) return std::nullopt;

    int ms = 0;
    std::size_t dot = iso.find('.', 18);
    if (dot != std::string::npos) {
        std::size_t i = dot + 1;
        int digits = 0;
        while (i < iso.size() && std::isdigit(static_cast<unsigned char>(iso[i])) && digits < 3) {
            ms = ms * 10 + (iso[i] - '0');
            ++i;
            ++digits;
        }
        while (digits > 0 && digits < 3) {
            ms *= 10;
            ++digits;
        }
    }

    std::size_t tz_pos = iso.find_first_of("+-Z", 19);
    int64_t offset_ms = 0;
    if (tz_pos != std::string::npos && (iso[tz_pos] == '+' || iso[tz_pos] == '-')) {
        int tz_h = 0, tz_m = 0;
        if (std::sscanf(iso.c_str() + tz_pos + 1, "%2d:%2d", &tz_h, &tz_m) >= 1) {
            offset_ms = (static_cast<int64_t>(tz_h) * 3600 + static_cast<int64_t>(tz_m) * 60) * 1000;
            if (iso[tz_pos] == '+') {
                offset_ms = -offset_ms;
            }
        }
    }
    return static_cast<int64_t>(epoch_s) * 1000 + ms + offset_ms;
}

inline std::pair<int, uint64_t> directory_file_usage(const std::filesystem::path& dir) {
    std::error_code ec;
    if (!std::filesystem::is_directory(dir, ec)) return {0, 0};
    int count = 0;
    uint64_t bytes = 0;
    for (auto it = std::filesystem::recursive_directory_iterator(
             dir, std::filesystem::directory_options::skip_permission_denied, ec);
         !ec && it != std::filesystem::recursive_directory_iterator();
         it.increment(ec)) {
        std::error_code fec;
        if (it->is_regular_file(fec)) {
            auto sz = it->file_size(fec);
            if (!fec) {
                ++count;
                bytes += sz;
            }
        }
    }
    return {count, bytes};
}

inline std::string to_upper_ascii(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
        return static_cast<char>(std::toupper(c));
    });
    return s;
}

}  // namespace igbt::db_internal

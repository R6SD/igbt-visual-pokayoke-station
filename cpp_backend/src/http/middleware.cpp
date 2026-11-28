#include "http_internal.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <utility>

namespace igbt {

namespace http_internal {

std::string read_process_env_utf8(const std::string& key) {
    if (key.empty()) return {};
    std::wstring wkey = path_from_utf8(key).wstring();
    if (const wchar_t* wval = _wgetenv(wkey.c_str()); wval != nullptr && wval[0] != L'\0') {
        return path_to_utf8(std::filesystem::path(wval));
    }
    DWORD needed = GetEnvironmentVariableW(wkey.c_str(), nullptr, 0);
    if (needed > 1) {
        std::wstring buf(needed, L'\0');
        DWORD copied = GetEnvironmentVariableW(wkey.c_str(), buf.data(), needed);
        if (copied > 0) {
            buf.resize(copied);
            return path_to_utf8(std::filesystem::path(buf));
        }
    }
    return {};
}

void send_json(httplib::Response& res, int status, const json& body) {
    res.status = status;
    res.set_header("Cache-Control", "no-store");
    res.set_content(body.dump(), "application/json; charset=utf-8");
}

void send_error(httplib::Response& res, int status, const json& detail) {
    send_json(res, status, json{{"detail", detail}});
}

void send_error(httplib::Response& res, int status, const std::string& detail) {
    send_json(res, status, json{{"detail", detail}});
}

void send_error(httplib::Response& res, int status, const char* detail) {
    send_json(res, status, json{{"detail", detail ? detail : ""}});
}

httplib::Server::Handler wrap_handler(httplib::Server::Handler fn) {
    return [fn = std::move(fn)](const httplib::Request& req, httplib::Response& res) {
        try {
            fn(req, res);
        } catch (const DatabaseHttpError& err) {
            if (err.status_code() == 429) {
                res.set_header("Retry-After", "60");
            }
            send_error(res, err.status_code(), err.detail());
        } catch (const std::out_of_range& err) {
            send_error(res, 404, err.what());
        } catch (const std::invalid_argument& err) {
            send_error(res, 422, err.what());
        } catch (const std::exception& err) {
            send_error(res, 500, std::string("INTERNAL_ERROR:") + err.what());
        }
    };
}

std::optional<std::string> get_opt_header(const httplib::Request& req, const char* key) {
    if (!req.has_header(key)) return std::nullopt;
    return req.get_header_value(key);
}

int get_int_query(const httplib::Request& req, const char* key, int default_val) {
    if (!req.has_param(key)) return default_val;
    try {
        std::string s = req.get_param_value(key);
        std::size_t pos = 0;
        int v = std::stoi(s, &pos);
        if (pos != s.size()) return default_val;
        return v;
    } catch (...) {
        return default_val;
    }
}

json parse_json_body_or_throw(const httplib::Request& req) {
    if (req.body.empty()) {
        throw DatabaseHttpError(422, "EMPTY_JSON_BODY");
    }
    try {
        return json::parse(req.body);
    } catch (...) {
        throw DatabaseHttpError(422, "INVALID_JSON_BODY");
    }
}

std::string guess_mime_type(const std::filesystem::path& p) {
    const std::string ext = to_lower_ascii(p.extension().string());
    if (ext == ".html" || ext == ".htm") return "text/html; charset=utf-8";
    if (ext == ".js" || ext == ".mjs") return "application/javascript; charset=utf-8";
    if (ext == ".css") return "text/css; charset=utf-8";
    if (ext == ".json" || ext == ".map") return "application/json; charset=utf-8";
    if (ext == ".svg") return "image/svg+xml";
    if (ext == ".png") return "image/png";
    if (ext == ".jpg" || ext == ".jpeg") return "image/jpeg";
    if (ext == ".webp") return "image/webp";
    if (ext == ".ico") return "image/x-icon";
    if (ext == ".woff2") return "font/woff2";
    if (ext == ".woff") return "font/woff";
    if (ext == ".ttf") return "font/ttf";
    return "application/octet-stream";
}

bool is_trusted_loopback_host(const std::string& host_header) {
    if (host_header.empty()) return true;
    std::string host = to_lower_ascii(host_header);
    if (auto colon = host.find(':'); colon != std::string::npos) {
        host.resize(colon);
    }
    return host == "127.0.0.1" || host == "localhost" || host == "testserver";
}

bool has_recent_crash_dump(const std::filesystem::path& data_dir) {
    std::error_code ec;
    const auto dumps_dir = data_dir / "dumps";
    if (!std::filesystem::is_directory(dumps_dir, ec)) return false;
    const auto now_ft = std::filesystem::file_time_type::clock::now();
    for (std::filesystem::directory_iterator it(dumps_dir, ec), end; !ec && it != end; it.increment(ec)) {
        std::error_code fec;
        if (!it->is_regular_file(fec)) continue;
        if (it->path().extension() != L".dmp") continue;
        const auto mtime = it->last_write_time(fec);
        if (!fec && (now_ft - mtime) <= std::chrono::minutes(10)) {
            return true;
        }
    }
    return false;
}

AdamModbusConfig resolve_adam_config(
    const StationServerOptions& options,
    const std::filesystem::path& data_dir,
    const EngineerSessionAuth& auth
) {
    if (options.adam_config.has_value()) {
        return *options.adam_config;
    }
    const auto cfg_path = data_dir / "hal_adam.json";
    std::error_code ec;
    if (std::filesystem::is_regular_file(cfg_path, ec)) {
        return load_adam_config_file(cfg_path);
    }
    const std::string env_host = auth.get_env_value("IGBT_ADAM_HOST");
    if (!env_host.empty()) {
        AdamModbusConfig cfg;
        cfg.enabled = true;
        cfg.host = env_host;
        const std::string env_port = auth.get_env_value("IGBT_ADAM_PORT");
        if (!env_port.empty()) {
            try {
                const int p = std::stoi(env_port);
                if (p >= 1 && p <= 65535) cfg.port = static_cast<uint16_t>(p);
            } catch (const std::exception& exc) {
                std::fprintf(stderr, "[StationHttpServer] Ignoring invalid IGBT_ADAM_PORT=%s: %s\n", env_port.c_str(), exc.what());
            }
        }
        return cfg;
    }
    return {};
}

MesClientConfig resolve_mes_config(
    const StationServerOptions& options,
    const std::filesystem::path& data_dir,
    const EngineerSessionAuth& auth
) {
    if (options.mes_config.has_value()) {
        return *options.mes_config;
    }
    const auto cfg_path = data_dir / "mes_config.json";
    std::error_code ec;
    if (std::filesystem::is_regular_file(cfg_path, ec)) {
        return load_mes_config_file(cfg_path);
    }
    const std::string env_url = auth.get_env_value("IGBT_MES_URL");
    if (!env_url.empty()) {
        MesClientConfig cfg;
        cfg.enabled = true;
        cfg.base_url = env_url;
        if (const std::string st = auth.get_env_value("IGBT_MES_STATION_ID"); !st.empty()) {
            cfg.station_id = st;
        }
        if (const std::string key = auth.get_env_value("IGBT_MES_API_KEY"); !key.empty()) {
            cfg.api_key = key;
        }
        if (const std::string to = auth.get_env_value("IGBT_MES_HEARTBEAT_TIMEOUT_MS"); !to.empty()) {
            try {
                cfg.heartbeat_fail_lock_ms = std::clamp<int64_t>(std::stoll(to), 1000, 600000);
            } catch (const std::exception& exc) {
                std::fprintf(stderr, "[StationHttpServer] Ignoring invalid IGBT_MES_HEARTBEAT_TIMEOUT_MS=%s: %s\n", to.c_str(), exc.what());
            }
        }
        return cfg;
    }
    return {};
}

}  // namespace http_internal

// ============================================================================
// EngineerSessionAuth
// ============================================================================

std::string EngineerSessionAuth::get_env_value(const std::string& key) const {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = env_overrides_.find(key);
        if (it != env_overrides_.end()) {
            return it->second.value_or("");
        }
    }
    return http_internal::read_process_env_utf8(key);
}

void EngineerSessionAuth::set_env_override(const std::string& key, const std::optional<std::string>& value) {
    std::lock_guard<std::mutex> lock(mutex_);
    env_overrides_[key] = value;
}

void EngineerSessionAuth::clear_env_overrides() {
    std::lock_guard<std::mutex> lock(mutex_);
    env_overrides_.clear();
}

void EngineerSessionAuth::prune_expired_locked(double now_mono) {
    for (auto it = sessions_.begin(); it != sessions_.end();) {
        if (it->second <= now_mono) {
            it = sessions_.erase(it);
        } else {
            ++it;
        }
    }
}

std::string EngineerSessionAuth::mint_session(int ttl_seconds) {
    const std::string token = random_token_hex(24);
    const double now_mono = monotonic_seconds();

    std::lock_guard<std::mutex> lock(mutex_);
    prune_expired_locked(now_mono);
    if (sessions_.size() >= kMaxActiveSessions) {
        auto oldest = std::min_element(
            sessions_.begin(),
            sessions_.end(),
            [](const auto& a, const auto& b) { return a.second < b.second; }
        );
        if (oldest != sessions_.end()) {
            sessions_.erase(oldest);
        }
    }
    sessions_[sha256_hex(token)] = now_mono + static_cast<double>(std::max(1, ttl_seconds));
    return token;
}

bool EngineerSessionAuth::verify_session_token(const std::string& token) {
    if (token.empty()) return false;
    const std::string digest = sha256_hex(token);
    const double now_mono = monotonic_seconds();
    std::lock_guard<std::mutex> lock(mutex_);
    prune_expired_locked(now_mono);
    auto it = sessions_.find(digest);
    return it != sessions_.end() && it->second > now_mono;
}

void EngineerSessionAuth::clear_sessions() {
    std::lock_guard<std::mutex> lock(mutex_);
    sessions_.clear();
}

void EngineerSessionAuth::expire_all_sessions() {
    const double expired_ts = monotonic_seconds() - 1.0;
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto& kv : sessions_) {
        kv.second = expired_ts;
    }
}

void EngineerSessionAuth::set_session_ttl_seconds(int ttl_seconds) {
    std::lock_guard<std::mutex> lock(mutex_);
    ttl_seconds_ = std::max(1, ttl_seconds);
}

void EngineerSessionAuth::set_lockout_policy(int max_attempts, double lockout_seconds) {
    std::lock_guard<std::mutex> lock(mutex_);
    max_failed_attempts_ = std::max(1, max_attempts);
    lockout_seconds_ = std::max(1.0, lockout_seconds);
}

void EngineerSessionAuth::reset_rate_limit() {
    std::lock_guard<std::mutex> lock(mutex_);
    failed_attempts_ = 0;
    lockout_until_mono_ = 0.0;
}

json EngineerSessionAuth::status_json() const {
    const bool pin_configured = !get_env_value("IGBT_ENGINEER_PIN").empty();
    const bool admin_token_configured = !get_env_value("IGBT_ADMIN_TOKEN").empty();
    return json{
        {"role_gate_enabled", true},
        {"pin_configured", pin_configured},
        {"admin_token_configured", admin_token_configured},
        {"auth_configured", pin_configured || admin_token_configured},
        {"default_pin_active", false}
    };
}

json EngineerSessionAuth::verify_passcode(const std::string& passcode) {
    if (passcode.size() > 256) {
        throw DatabaseHttpError(422, "PASSCODE_TOO_LONG");
    }
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (monotonic_seconds() < lockout_until_mono_) {
            throw DatabaseHttpError(429, "AUTH_RATE_LIMITED");
        }
    }
    const std::string configured_admin = get_env_value("IGBT_ADMIN_TOKEN");
    const std::string configured_pin = get_env_value("IGBT_ENGINEER_PIN");
    if (configured_admin.empty() && configured_pin.empty()) {
        throw DatabaseHttpError(401, "工程师认证未配置，请先设置 IGBT_ENGINEER_PIN 或 IGBT_ADMIN_TOKEN");
    }

    const bool matches_admin = !configured_admin.empty() && constant_time_equals(passcode, configured_admin);
    const bool matches_pin = !configured_pin.empty() && constant_time_equals(passcode, configured_pin);
    if (!(matches_admin || matches_pin)) {
        std::lock_guard<std::mutex> lock(mutex_);
        ++failed_attempts_;
        if (max_failed_attempts_ > 0 && failed_attempts_ >= max_failed_attempts_) {
            lockout_until_mono_ = monotonic_seconds() + lockout_seconds_;
            throw DatabaseHttpError(429, "AUTH_RATE_LIMITED");
        }
        throw DatabaseHttpError(401, "工程师口令错误，请重试");
    }

    int ttl = kDefaultTtlSeconds;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        failed_attempts_ = 0;
        lockout_until_mono_ = 0.0;
        ttl = ttl_seconds_;
    }
    const std::string session_token = mint_session(ttl);
    return json{
        {"authenticated", true},
        {"role", "engineer"},
        {"admin_token", session_token},
        {"expires_in_seconds", ttl}
    };
}

std::string EngineerSessionAuth::require_admin_token(const std::optional<std::string>& supplied) {
    if (supplied.has_value() && verify_session_token(*supplied)) {
        return "engineer-session";
    }
    const std::string expected_admin = get_env_value("IGBT_ADMIN_TOKEN");
    if (!expected_admin.empty() && supplied.has_value() && constant_time_equals(*supplied, expected_admin)) {
        return "local-admin";
    }
    const std::string expected_pin = get_env_value("IGBT_ENGINEER_PIN");
    if (expected_admin.empty() && expected_pin.empty()) {
        throw DatabaseHttpError(401, "IGBT_ADMIN_TOKEN_NOT_CONFIGURED");
    }
    throw DatabaseHttpError(401, "INVALID_TOKEN");
}

std::string EngineerSessionAuth::require_station_token(const std::optional<std::string>& supplied) const {
    const std::string expected_station = get_env_value("IGBT_STATION_TOKEN");
    if (expected_station.empty()) {
        throw DatabaseHttpError(401, "IGBT_STATION_TOKEN_NOT_CONFIGURED");
    }
    if (!supplied.has_value() || !constant_time_equals(*supplied, expected_station)) {
        throw DatabaseHttpError(401, "INVALID_TOKEN");
    }
    return "station-runtime";
}

std::string EngineerSessionAuth::require_station_or_admin_token(
    const std::optional<std::string>& x_station_token,
    const std::optional<std::string>& x_admin_token
) {
    const std::string expected_station = get_env_value("IGBT_STATION_TOKEN");
    if (x_station_token.has_value() && !expected_station.empty() &&
        constant_time_equals(*x_station_token, expected_station)) {
        return "station-runtime";
    }
    if (x_admin_token.has_value()) {
        if (verify_session_token(*x_admin_token)) {
            return "engineer-session";
        }
        const std::string expected_admin = get_env_value("IGBT_ADMIN_TOKEN");
        if (!expected_admin.empty() && constant_time_equals(*x_admin_token, expected_admin)) {
            return "local-admin";
        }
    }
    if (expected_station.empty() &&
        get_env_value("IGBT_ADMIN_TOKEN").empty() &&
        get_env_value("IGBT_ENGINEER_PIN").empty()) {
        throw DatabaseHttpError(401, "STATION_OR_ADMIN_TOKEN_NOT_CONFIGURED");
    }
    throw DatabaseHttpError(401, "INVALID_TOKEN");
}

void StationHttpServer::register_static_and_spa_routes() {
    auto serve_index_html = [this](httplib::Response& res) {
        const auto index_path = options_.web_dist_dir / "index.html";
        std::vector<uint8_t> bytes;
        if (!read_file_bytes(index_path, bytes) || bytes.empty()) {
            http_internal::send_error(
                res,
                503,
                "FRONTEND_BUILD_MISSING: run npm ci and npm run build in frontend/igbt-station-ui"
            );
            return;
        }
        res.status = 200;
        res.set_header("Cache-Control", "no-cache");
        res.set_content(reinterpret_cast<const char*>(bytes.data()), bytes.size(), "text/html; charset=utf-8");
    };

    svr_.Get("/", [serve_index_html](const httplib::Request&, httplib::Response& res) {
        serve_index_html(res);
    });

    // Unicode-safe static file & SPA fallback handler (handles Chinese Windows workspace paths cleanly)
    svr_.set_error_handler([this, serve_index_html](const httplib::Request& req, httplib::Response& res) {
        if (res.status != 404) {
            return;
        }
        if (req.path.rfind("/api/", 0) == 0 || req.path == "/api") {
            if (res.body.empty()) {
                http_internal::send_error(res, 404, "NOT_FOUND");
            }
            return;
        }
        if (req.method != "GET" && req.method != "HEAD") {
            return;
        }

        std::string rel = req.path;
        while (!rel.empty() && rel.front() == '/') rel.erase(rel.begin());
        if (!rel.empty() && rel.find("..") == std::string::npos) {
            const auto candidate = options_.web_dist_dir / path_from_utf8(rel);
            std::error_code ec;
            if (is_path_within(options_.web_dist_dir, candidate) &&
                std::filesystem::is_regular_file(candidate, ec)) {
                std::vector<uint8_t> bytes;
                if (read_file_bytes(candidate, bytes)) {
                    res.status = 200;
                    if (rel.rfind("assets/", 0) == 0) {
                        res.set_header("Cache-Control", "public, max-age=31536000, immutable");
                    } else {
                        res.set_header("Cache-Control", "no-cache");
                    }
                    res.set_content(
                        reinterpret_cast<const char*>(bytes.data()),
                        bytes.size(),
                        http_internal::guess_mime_type(candidate)
                    );
                    return;
                }
            }
        }

        if (rel.find('.') == std::string::npos) {
            serve_index_html(res);
        }
    });
}

}  // namespace igbt

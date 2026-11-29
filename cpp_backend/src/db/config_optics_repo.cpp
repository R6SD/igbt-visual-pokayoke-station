#include "sqlite_helpers.hpp"
#include <igbt/evidence/evidence_policy.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <regex>
#include <set>
#include <sstream>

namespace igbt {

using db_internal::StmtGuard;
using db_internal::TransactionGuard;
using db_internal::bind_text;
using db_internal::col_text;
using db_internal::parse_json_or;

json StationDatabase::default_config() {
    return json{
        {"config_version", 0},
        {"roi_config_version", "ROI_UNCALIBRATED"},
        {"roi_lock_enabled", false},
        {"workzone_roi", json::array({0.04, 0.04, 0.96, 0.96})},
        {"camera_device_id", "CAM_STATION_01"},
        {"camera_width", kDefaultCameraWidth},
        {"camera_height", kDefaultCameraHeight},
        {"calibrated_at_utc", nullptr},
        {"camera_covers_both_ends", true},
        {"rois", json::object()},
        {"thresholds", json{
            {"hand_glove_confidence", 0.70},
            {"label_min_confidence", 0.85},
            {"label_min_margin", 0.15},
            {"stable_state_ms", 500},
            {"c_absent_duration_ms", 400},
            {"min_stable_frames", 5},
            {"min_laplacian_variance", 120.0},
            {"min_brightness", 55.0},
            {"max_brightness", 225.0},
            {"max_overexposed_fraction", 0.08}
        }},
        {"mode", "shadow"},
        {"interlock_output_enabled", false}
    };
}

json StationDatabase::default_station_state() {
    return json{
        {"mode", "shadow"},
        {"interlock_output_enabled", false},
        {"camera_status", "NOT_CONNECTED"},
        {"camera_name", nullptr},
        {"camera_device_id", nullptr},
        {"backend", nullptr},
        {"resolution", nullptr},
        {"camera_width", kDefaultCameraWidth},
        {"camera_height", kDefaultCameraHeight},
        {"fps", nullptr},
        {"camera_settings_locked", false},
        {"label_status", "unknown"},
        {"label_confidence", nullptr},
        {"view_valid", false},
        {"view_valid_reasons", json::array({"RUNTIME_NOT_CONNECTED"})},
        {"quality_ok", false},
        {"laplacian_variance", nullptr},
        {"brightness", nullptr},
        {"overexposed_fraction", nullptr},
        {"underexposed_fraction", nullptr},
        {"left_grip_active", nullptr},
        {"right_grip_active", nullptr},
        {"label_contact_active", nullptr},
        {"hand_contact_candidate", false},
        {"contact_evidence_type", "2d_visual_proximity_proxy"},
        {"proves_physical_contact", false},
        {"fsm_state", "WAIT_PART"},
        {"outcome", "WAITING"},
        {"result_reason", "RUNTIME_NOT_CONNECTED"},
        {"c_timer_ms", 0},
        {"cycle_id", nullptr},
        {"pipe_color", nullptr},
        {"operator_anon_id", nullptr},
        {"frame_id", nullptr},
        {"capture_monotonic_s", nullptr},
        {"model_version", nullptr},
        {"config_version", nullptr},
        {"mirror_horizontal", true},
        {"updated_at_utc", utc_now_iso()}
    };
}

std::string StationDatabase::validate_cycle_id(const std::string& raw_cycle_id) {
    static const std::regex kRe("^[A-Za-z0-9_-]{1,80}$");
    if (!std::regex_match(raw_cycle_id, kRe)) {
        throw DatabaseHttpError(400, "INVALID_CYCLE_ID");
    }
    return raw_cycle_id;
}

json StationDatabase::validate_config_update(const json& payload) {
    if (!payload.is_object()) {
        throw DatabaseHttpError(422, "INVALID_CONFIG_PAYLOAD");
    }
    static const std::set<std::string> kAllowedKeys = {
        "camera_device_id", "camera_width", "camera_height",
        "camera_covers_both_ends", "roi_lock_enabled", "workzone_roi", "rois", "thresholds"
    };
    for (auto it = payload.begin(); it != payload.end(); ++it) {
        if (kAllowedKeys.find(it.key()) == kAllowedKeys.end()) {
            throw DatabaseHttpError(422, "EXTRA_FIELD_FORBIDDEN:" + it.key());
        }
    }

    if (!payload.contains("camera_device_id") || !payload["camera_device_id"].is_string()) {
        throw DatabaseHttpError(422, "INVALID_CAMERA_DEVICE_ID");
    }
    const std::string cam_id = payload["camera_device_id"].get<std::string>();
    if (cam_id.empty() || cam_id.size() > 512) {
        throw DatabaseHttpError(422, "INVALID_CAMERA_DEVICE_ID");
    }

    if (!payload.contains("camera_width") || !payload["camera_width"].is_number_integer() || payload["camera_width"].is_boolean()) {
        throw DatabaseHttpError(422, "INVALID_CAMERA_WIDTH");
    }
    if (!payload.contains("camera_height") || !payload["camera_height"].is_number_integer() || payload["camera_height"].is_boolean()) {
        throw DatabaseHttpError(422, "INVALID_CAMERA_HEIGHT");
    }
    const int cam_w = payload["camera_width"].get<int>();
    const int cam_h = payload["camera_height"].get<int>();
    if (cam_w < 1 || cam_w > 16384 || cam_h < 1 || cam_h > 16384) {
        throw DatabaseHttpError(422, "CAMERA_DIMENSIONS_OUT_OF_RANGE");
    }

    bool covers_both = true;
    if (payload.contains("camera_covers_both_ends")) {
        if (!payload["camera_covers_both_ends"].is_boolean()) {
            throw DatabaseHttpError(422, "INVALID_CAMERA_COVERS_BOTH_ENDS");
        }
        covers_both = payload["camera_covers_both_ends"].get<bool>();
    }

    bool roi_lock_enabled = false;
    if (payload.contains("roi_lock_enabled")) {
        if (!payload["roi_lock_enabled"].is_boolean()) {
            throw DatabaseHttpError(422, "INVALID_ROI_LOCK_ENABLED");
        }
        roi_lock_enabled = payload["roi_lock_enabled"].get<bool>();
    }

    json clean_workzone = json::array({0.04, 0.04, 0.96, 0.96});
    if (payload.contains("workzone_roi")) {
        const json& wz = payload["workzone_roi"];
        if (!wz.is_array() || wz.size() != 4) {
            throw DatabaseHttpError(422, "INVALID_WORKZONE_ROI");
        }
        std::array<double, 4> wcoords{};
        for (std::size_t i = 0; i < 4; ++i) {
            if (!wz[i].is_number() || wz[i].is_boolean()) {
                throw DatabaseHttpError(422, "INVALID_WORKZONE_ROI");
            }
            wcoords[i] = wz[i].get<double>();
            if (!std::isfinite(wcoords[i])) {
                throw DatabaseHttpError(422, "INVALID_WORKZONE_ROI");
            }
        }
        if (!(0.0 <= wcoords[0] && wcoords[0] < wcoords[2] && wcoords[2] <= 1.0 &&
              0.0 <= wcoords[1] && wcoords[1] < wcoords[3] && wcoords[3] <= 1.0 &&
              (wcoords[2] - wcoords[0]) >= 0.10 && (wcoords[3] - wcoords[1]) >= 0.10)) {
            throw DatabaseHttpError(422, "WORKZONE_ROI_OUT_OF_BOUNDS");
        }
        clean_workzone = json::array({wcoords[0], wcoords[1], wcoords[2], wcoords[3]});
    }

    const json rois = (payload.contains("rois") && payload["rois"].is_object())
                          ? payload["rois"]
                          : json::object();
    if (payload.contains("rois") && !payload["rois"].is_object()) {
        throw DatabaseHttpError(422, "INVALID_ROIS");
    }
    if (roi_lock_enabled && !payload.contains("rois")) {
        throw DatabaseHttpError(422, "INVALID_ROIS");
    }
    if (!payload.contains("thresholds") || !payload["thresholds"].is_object()) {
        throw DatabaseHttpError(422, "INVALID_THRESHOLDS");
    }

    std::set<std::string> required_rois = {"tube_roi", "label_roi", "label_contact_roi"};
    if (covers_both) {
        required_rois.insert("left_grip_zone");
        required_rois.insert("right_grip_zone");
    }
    std::set<std::string> allowed_rois = required_rois;
    allowed_rois.insert("quality_roi");

    json clean_rois = json::object();
    if (roi_lock_enabled || !rois.empty()) {
        std::vector<std::string> missing;
        for (const auto& req_name : required_rois) {
            if (!rois.contains(req_name)) missing.push_back(req_name);
        }
        if (!missing.empty()) {
            throw DatabaseHttpError(422, json{{"missing_rois", missing}}, "MISSING_ROIS");
        }

        for (auto it = rois.begin(); it != rois.end(); ++it) {
            const std::string& name = it.key();
            const json& box = it.value();
            if (allowed_rois.find(name) == allowed_rois.end() || !box.is_array() || box.size() != 4) {
                throw DatabaseHttpError(422, "INVALID_ROI:" + name);
            }
            std::array<double, 4> coords{};
            for (std::size_t i = 0; i < 4; ++i) {
                if (!box[i].is_number() || box[i].is_boolean()) {
                    throw DatabaseHttpError(422, "INVALID_ROI:" + name);
                }
                coords[i] = box[i].get<double>();
                if (!std::isfinite(coords[i])) {
                    throw DatabaseHttpError(422, "INVALID_ROI:" + name);
                }
            }
            if (!(0.0 <= coords[0] && coords[0] < coords[2] && coords[2] <= 1.0 &&
                  0.0 <= coords[1] && coords[1] < coords[3] && coords[3] <= 1.0)) {
                throw DatabaseHttpError(422, "ROI_OUT_OF_NORMALIZED_BOUNDS:" + name);
            }
            clean_rois[name] = json::array({coords[0], coords[1], coords[2], coords[3]});
        }

        if (covers_both) {
            const auto c = clean_rois["label_contact_roi"];
            const double cx1 = c[0].get<double>(), cy1 = c[1].get<double>();
            const double cx2 = c[2].get<double>(), cy2 = c[3].get<double>();
            const double area = (cx2 - cx1) * (cy2 - cy1);
            for (const char* gname : {"left_grip_zone", "right_grip_zone"}) {
                const auto g = clean_rois[gname];
                const double gx1 = g[0].get<double>(), gy1 = g[1].get<double>();
                const double gx2 = g[2].get<double>(), gy2 = g[3].get<double>();
                const double iw = std::max(0.0, std::min(cx2, gx2) - std::max(cx1, gx1));
                const double ih = std::max(0.0, std::min(cy2, gy2) - std::max(cy1, gy1));
                if (area > 0.0 && (iw * ih) / area > 0.01) {
                    throw DatabaseHttpError(422, "CONTACT_ROI_OVERLAPS_GRIP_ZONE");
                }
            }
        }
    }

    json clean_thresholds = json::object();
    for (auto it = payload["thresholds"].begin(); it != payload["thresholds"].end(); ++it) {
        if (it.value().is_null()) {
            clean_thresholds[it.key()] = nullptr;
        } else if (it.value().is_number() && !it.value().is_boolean()) {
            double v = it.value().get<double>();
            if (!std::isfinite(v)) {
                throw DatabaseHttpError(422, "INVALID_THRESHOLD:" + it.key());
            }
            clean_thresholds[it.key()] = v;
        } else {
            throw DatabaseHttpError(422, "INVALID_THRESHOLD:" + it.key());
        }
    }

    auto get_thr = [&](const char* k) -> std::optional<double> {
        if (!clean_thresholds.contains(k) || clean_thresholds[k].is_null()) return std::nullopt;
        return clean_thresholds[k].get<double>();
    };

    for (const char* key : {"hand_glove_confidence", "label_min_confidence", "label_min_margin"}) {
        if (auto v = get_thr(key); v.has_value() && (*v < 0.0 || *v > 1.0)) {
            throw DatabaseHttpError(422, std::string("THRESHOLD_OUT_OF_RANGE:") + key);
        }
    }
    for (const char* key : {"stable_state_ms", "c_absent_duration_ms", "min_stable_frames", "min_laplacian_variance",
                            "min_brightness", "max_brightness", "max_overexposed_fraction"}) {
        if (auto v = get_thr(key); v.has_value() && *v < 0.0) {
            throw DatabaseHttpError(422, std::string("THRESHOLD_MUST_BE_NONNEGATIVE:") + key);
        }
    }
    if (auto v = get_thr("c_absent_duration_ms"); v.has_value() && *v > 5000.0) {
        throw DatabaseHttpError(422, "THRESHOLD_OUT_OF_RANGE:c_absent_duration_ms");
    }
    for (const char* key : {"min_brightness", "max_brightness"}) {
        if (auto v = get_thr(key); v.has_value() && *v > 255.0) {
            throw DatabaseHttpError(422, std::string("BRIGHTNESS_THRESHOLD_OUT_OF_RANGE:") + key);
        }
    }
    if (auto v = get_thr("max_overexposed_fraction"); v.has_value() && *v > 1.0) {
        throw DatabaseHttpError(422, "OVEREXPOSED_FRACTION_MUST_BE_AT_MOST_ONE");
    }
    auto min_b = get_thr("min_brightness");
    auto max_b = get_thr("max_brightness");
    if (min_b.has_value() && max_b.has_value() && *min_b >= *max_b) {
        throw DatabaseHttpError(422, "MIN_BRIGHTNESS_MUST_BE_LOWER_THAN_MAX");
    }

    return json{
        {"camera_device_id", cam_id},
        {"camera_width", cam_w},
        {"camera_height", cam_h},
        {"camera_covers_both_ends", covers_both},
        {"roi_lock_enabled", roi_lock_enabled},
        {"workzone_roi", clean_workzone},
        {"rois", clean_rois},
        {"thresholds", clean_thresholds},
        {"mode", "shadow"},
        {"interlock_output_enabled", false}
    };
}

json StationDatabase::latest_config_unlocked() const {
    {
        StmtGuard stmt(db_, "SELECT config_json FROM config_current WHERE singleton_id=1;");
        if (sqlite3_step(stmt.get()) == SQLITE_ROW) {
            json parsed = json::parse(col_text(stmt.get(), 0), nullptr, false);
            if (!parsed.is_discarded()) return parsed;
        }
    }
    {
        StmtGuard stmt(db_, "SELECT config_json FROM configuration_history ORDER BY config_version DESC LIMIT 1;");
        if (sqlite3_step(stmt.get()) == SQLITE_ROW) {
            json parsed = json::parse(col_text(stmt.get(), 0), nullptr, false);
            if (!parsed.is_discarded()) return parsed;
        }
    }
    return default_config();
}

json StationDatabase::get_config() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return latest_config_unlocked();
}

json StationDatabase::update_config(const json& payload, const std::string& actor) {
    json config = validate_config_update(payload);
    const std::string calibrated = utc_now_iso();

    std::lock_guard<std::mutex> lock(mutex_);
    TransactionGuard tx(db_);
    json latest = latest_config_unlocked();
    int next_version = latest.value("config_version", 0) + 1;
    std::ostringstream ver_oss;
    ver_oss << "ROI_V" << std::setw(3) << std::setfill('0') << next_version;
    const std::string roi_ver = ver_oss.str();

    config["config_version"] = next_version;
    config["roi_config_version"] = roi_ver;
    config["calibrated_at_utc"] = calibrated;
    const std::string dumped = config.dump();

    {
        StmtGuard ins_hist(db_, "INSERT INTO configuration_history VALUES(?,?,?,?,?);");
        sqlite3_bind_int(ins_hist.get(), 1, next_version);
        bind_text(ins_hist.get(), 2, roi_ver);
        bind_text(ins_hist.get(), 3, calibrated);
        bind_text(ins_hist.get(), 4, actor);
        bind_text(ins_hist.get(), 5, dumped);
        if (sqlite3_step(ins_hist.get()) != SQLITE_DONE) {
            throw std::runtime_error(std::string("Failed to insert configuration_history: ") + sqlite3_errmsg(db_));
        }
    }
    {
        StmtGuard upd_cur(db_, "INSERT OR REPLACE INTO config_current VALUES(1,?,?,?,?,?);");
        sqlite3_bind_int(upd_cur.get(), 1, next_version);
        bind_text(upd_cur.get(), 2, roi_ver);
        bind_text(upd_cur.get(), 3, calibrated);
        bind_text(upd_cur.get(), 4, actor);
        bind_text(upd_cur.get(), 5, dumped);
        if (sqlite3_step(upd_cur.get()) != SQLITE_DONE) {
            throw std::runtime_error(std::string("Failed to update config_current: ") + sqlite3_errmsg(db_));
        }
    }
    tx.commit();
    return config;
}

json StationDatabase::update_camera_binding(
    const std::string& device_id,
    int width,
    int height,
    const std::string& actor
) {
    if (device_id.empty() || device_id.size() > 512) {
        throw DatabaseHttpError(422, "INVALID_CAMERA_DEVICE_PATH");
    }
    if (width < 320 || width > 3840 || height < 240 || height > 2160) {
        throw DatabaseHttpError(422, "CAMERA_DIMENSIONS_OUT_OF_RANGE");
    }
    const std::string now = utc_now_iso();

    std::lock_guard<std::mutex> lock(mutex_);
    TransactionGuard tx(db_);
    json config = latest_config_unlocked();
    if (!config.is_object()) {
        config = default_config();
    }
    config["camera_device_id"] = device_id;
    config["camera_width"] = width;
    config["camera_height"] = height;

    const int cur_ver = config.value("config_version", 0);
    const std::string cur_roi_ver = config.value("roi_config_version", std::string("ROI_UNCALIBRATED"));
    const bool already_calibrated = (cur_ver > 0 && cur_roi_ver != "ROI_UNCALIBRATED");

    if (already_calibrated) {
        const int next_version = cur_ver + 1;
        std::ostringstream ver_oss;
        ver_oss << "ROI_V" << std::setw(3) << std::setfill('0') << next_version;
        const std::string roi_ver = ver_oss.str();
        config["config_version"] = next_version;
        config["roi_config_version"] = roi_ver;
        config["calibrated_at_utc"] = now;
        const std::string dumped = config.dump();

        StmtGuard ins_hist(db_, "INSERT INTO configuration_history VALUES(?,?,?,?,?);");
        sqlite3_bind_int(ins_hist.get(), 1, next_version);
        bind_text(ins_hist.get(), 2, roi_ver);
        bind_text(ins_hist.get(), 3, now);
        bind_text(ins_hist.get(), 4, actor);
        bind_text(ins_hist.get(), 5, dumped);
        if (sqlite3_step(ins_hist.get()) != SQLITE_DONE) {
            throw std::runtime_error(std::string("Failed to insert configuration_history: ") + sqlite3_errmsg(db_));
        }

        StmtGuard upd_cur(db_, "INSERT OR REPLACE INTO config_current VALUES(1,?,?,?,?,?);");
        sqlite3_bind_int(upd_cur.get(), 1, next_version);
        bind_text(upd_cur.get(), 2, roi_ver);
        bind_text(upd_cur.get(), 3, now);
        bind_text(upd_cur.get(), 4, actor);
        bind_text(upd_cur.get(), 5, dumped);
        if (sqlite3_step(upd_cur.get()) != SQLITE_DONE) {
            throw std::runtime_error(std::string("Failed to update config_current: ") + sqlite3_errmsg(db_));
        }
    } else {
        config["config_version"] = 0;
        config["roi_config_version"] = "ROI_UNCALIBRATED";
        const std::string dumped = config.dump();

        StmtGuard upd_cur(db_, "INSERT OR REPLACE INTO config_current VALUES(1,?,?,?,?,?);");
        sqlite3_bind_int(upd_cur.get(), 1, 0);
        bind_text(upd_cur.get(), 2, "ROI_UNCALIBRATED");
        bind_text(upd_cur.get(), 3, now);
        bind_text(upd_cur.get(), 4, actor);
        bind_text(upd_cur.get(), 5, dumped);
        if (sqlite3_step(upd_cur.get()) != SQLITE_DONE) {
            throw std::runtime_error(std::string("Failed to update config_current: ") + sqlite3_errmsg(db_));
        }
    }

    tx.commit();
    return config;
}

json StationDatabase::list_config_history(int limit) const {
    const int clamped = std::clamp(limit, 1, 200);
    std::lock_guard<std::mutex> lock(mutex_);
    StmtGuard stmt(
        db_,
        "SELECT config_version, roi_config_version, created_at_utc, changed_by, config_json "
        "FROM configuration_history ORDER BY config_version DESC LIMIT ?;"
    );
    sqlite3_bind_int(stmt.get(), 1, clamped);
    json arr = json::array();
    while (sqlite3_step(stmt.get()) == SQLITE_ROW) {
        json cfg_obj = parse_json_or(col_text(stmt.get(), 4), json::object());
        arr.push_back(json{
            {"config_version", sqlite3_column_int(stmt.get(), 0)},
            {"roi_config_version", col_text(stmt.get(), 1)},
            {"created_at_utc", col_text(stmt.get(), 2)},
            {"changed_by", col_text(stmt.get(), 3)},
            {"config", std::move(cfg_obj)}
        });
    }
    return arr;
}

json StationDatabase::get_camera_optics() const {
    std::lock_guard<std::mutex> lock(mutex_);
    StmtGuard stmt(
        db_,
        "SELECT updated_at_utc, changed_by, optics_json FROM camera_optics WHERE singleton_id=1;"
    );
    if (sqlite3_step(stmt.get()) == SQLITE_ROW) {
        const std::string updated = col_text(stmt.get(), 0);
        const std::string actor = col_text(stmt.get(), 1);
        CameraOpticsConfig cfg{};
        const json parsed = json::parse(col_text(stmt.get(), 2), nullptr, false);
        if (!parsed.is_discarded()) {
            cfg = camera_optics_from_json(parsed, cfg);
        }
        json out = camera_optics_to_json(cfg);
        out["updated_at_utc"] = updated.empty() ? json(nullptr) : json(updated);
        out["changed_by"] = actor.empty() ? json(nullptr) : json(actor);
        return out;
    }
    json out = camera_optics_to_json(CameraOpticsConfig{});
    out["updated_at_utc"] = nullptr;
    out["changed_by"] = nullptr;
    return out;
}

json StationDatabase::save_camera_optics(const json& payload, const std::string& actor) {
    if (!payload.is_object()) {
        throw DatabaseHttpError(422, "INVALID_CAMERA_OPTICS_PAYLOAD");
    }
    static const std::set<std::string> kAllowed = {
        "lock_3a", "exposure", "gain", "focus", "wb_temperature", "backlight_comp",
        "sharpness_pct", "powerline_hz", "denoise_mode", "calibrated"
    };
    for (auto it = payload.begin(); it != payload.end(); ++it) {
        if (kAllowed.find(it.key()) == kAllowed.end()) {
            throw DatabaseHttpError(422, "EXTRA_FIELD_FORBIDDEN:" + it.key());
        }
        const std::string& k = it.key();
        const json& v = it.value();
        if (k == "lock_3a" || k == "calibrated") {
            if (!v.is_boolean()) throw DatabaseHttpError(422, "INVALID_OPTICS_FIELD:" + k);
        } else if (k == "denoise_mode") {
            if (!v.is_string()) throw DatabaseHttpError(422, "INVALID_OPTICS_FIELD:" + k);
            const std::string mode_s = v.get<std::string>();
            if (mode_s != "off" && mode_s != "balanced" && mode_s != "low_light") {
                throw DatabaseHttpError(422, "INVALID_DENOISE_MODE:" + mode_s);
            }
        } else if (k == "backlight_comp") {
            if (!(v.is_boolean() || (v.is_number() && !v.is_boolean() && std::isfinite(v.get<double>())))) {
                throw DatabaseHttpError(422, "INVALID_OPTICS_FIELD:" + k);
            }
        } else {
            if (!v.is_number() || v.is_boolean() || !std::isfinite(v.get<double>())) {
                throw DatabaseHttpError(422, "INVALID_OPTICS_FIELD:" + k);
            }
        }
    }

    const std::string now = utc_now_iso();
    const std::string clean_actor = actor.empty() ? "engineer" : actor;

    std::lock_guard<std::mutex> lock(mutex_);
    CameraOpticsConfig current{};
    {
        StmtGuard cur_stmt(db_, "SELECT optics_json FROM camera_optics WHERE singleton_id=1;");
        if (sqlite3_step(cur_stmt.get()) == SQLITE_ROW) {
            const json parsed = json::parse(col_text(cur_stmt.get(), 0), nullptr, false);
            if (!parsed.is_discarded()) {
                current = camera_optics_from_json(parsed, current);
            }
        }
    }
    CameraOpticsConfig merged = camera_optics_from_json(payload, current);
    if (!payload.contains("calibrated")) {
        const bool has_3a_keys =
            payload.contains("exposure") ||
            payload.contains("gain") ||
            payload.contains("focus") ||
            payload.contains("wb_temperature");
        const bool changed_3a_values =
            (payload.contains("exposure") && std::abs(merged.exposure - current.exposure) > 1e-6) ||
            (payload.contains("gain") && std::abs(merged.gain - current.gain) > 1e-6) ||
            (payload.contains("focus") && merged.focus != current.focus) ||
            (payload.contains("wb_temperature") && merged.wb_temperature != current.wb_temperature);
        const bool has_non_3a_toggle =
            payload.contains("denoise_mode") ||
            payload.contains("sharpness_pct") ||
            payload.contains("powerline_hz") ||
            payload.contains("backlight_comp");
        if (merged.lock_3a && (changed_3a_values || (has_3a_keys && !has_non_3a_toggle))) {
            merged.calibrated = true;
        }
    }

    const json clean_json = camera_optics_to_json(merged);
    const std::string dumped = clean_json.dump();

    TransactionGuard tx(db_);
    {
        StmtGuard upd(db_, "INSERT OR REPLACE INTO camera_optics VALUES(1,?,?,?);");
        bind_text(upd.get(), 1, now);
        bind_text(upd.get(), 2, clean_actor);
        bind_text(upd.get(), 3, dumped);
        if (sqlite3_step(upd.get()) != SQLITE_DONE) {
            throw std::runtime_error(std::string("Failed to save camera_optics: ") + sqlite3_errmsg(db_));
        }
    }
    tx.commit();

    json out = clean_json;
    out["updated_at_utc"] = now;
    out["changed_by"] = clean_actor;
    return out;
}

json StationDatabase::get_evidence_policy() const {
    std::lock_guard<std::mutex> lock(mutex_);
    StmtGuard stmt(
        db_,
        "SELECT updated_at_utc, changed_by, policy_json FROM station_evidence_policy WHERE singleton_id=1;"
    );
    evidence::StationEvidencePolicy cfg{};
    std::string updated;
    std::string actor;
    if (sqlite3_step(stmt.get()) == SQLITE_ROW) {
        updated = col_text(stmt.get(), 0);
        actor = col_text(stmt.get(), 1);
        const json parsed = json::parse(col_text(stmt.get(), 2), nullptr, false);
        if (!parsed.is_discarded()) {
            cfg = evidence::evidence_policy_from_json(parsed, cfg);
        }
    }
    json out = evidence::evidence_policy_to_json(cfg);
    out["updated_at_utc"] = updated.empty() ? json(nullptr) : json(updated);
    out["changed_by"] = actor.empty() ? json(nullptr) : json(actor);
    return out;
}

json StationDatabase::save_evidence_policy(const json& payload, const std::string& actor) {
    const std::string now = utc_now_iso();
    const std::string clean_actor = actor.empty() ? "engineer" : actor;

    evidence::StationEvidencePolicy current{};
    {
        std::lock_guard<std::mutex> lock(mutex_);
        StmtGuard cur_stmt(db_, "SELECT policy_json FROM station_evidence_policy WHERE singleton_id=1;");
        if (sqlite3_step(cur_stmt.get()) == SQLITE_ROW) {
            const json parsed = json::parse(col_text(cur_stmt.get(), 0), nullptr, false);
            if (!parsed.is_discarded()) {
                current = evidence::evidence_policy_from_json(parsed, current);
            }
        }
    }

    evidence::StationEvidencePolicy merged{};
    try {
        merged = evidence::validate_evidence_policy_patch(payload, current);
    } catch (const std::invalid_argument& ex) {
        throw DatabaseHttpError(422, ex.what());
    }

    if (merged.enforce_fixed_ip && merged.expected_fixed_ip.empty()) {
        const auto net = evidence::resolve_network_identity(merged);
        merged.expected_fixed_ip = net.resolved_ip;
    }

    const json clean_json = evidence::evidence_policy_to_json(merged);
    const std::string dumped = clean_json.dump();

    std::lock_guard<std::mutex> lock(mutex_);
    TransactionGuard tx(db_);
    {
        StmtGuard upd(db_, "INSERT OR REPLACE INTO station_evidence_policy VALUES(1,?,?,?);");
        bind_text(upd.get(), 1, now);
        bind_text(upd.get(), 2, clean_actor);
        bind_text(upd.get(), 3, dumped);
        if (sqlite3_step(upd.get()) != SQLITE_DONE) {
            throw std::runtime_error(std::string("Failed to save station_evidence_policy: ") + sqlite3_errmsg(db_));
        }
    }
    tx.commit();

    json out = clean_json;
    out["updated_at_utc"] = now;
    out["changed_by"] = clean_actor;
    return out;
}

}  // namespace igbt

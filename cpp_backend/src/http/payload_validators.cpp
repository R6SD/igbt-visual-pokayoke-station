#include "http_internal.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <iomanip>
#include <set>
#include <sstream>

namespace igbt::http_internal {

std::string url_decode(const std::string& in) {
    std::string out;
    out.reserve(in.size());
    for (std::size_t i = 0; i < in.size(); ++i) {
        if (in[i] == '%' && i + 2 < in.size() &&
            std::isxdigit(static_cast<unsigned char>(in[i + 1])) &&
            std::isxdigit(static_cast<unsigned char>(in[i + 2]))) {
            int hi = std::isdigit(static_cast<unsigned char>(in[i + 1]))
                         ? (in[i + 1] - '0')
                         : (std::tolower(static_cast<unsigned char>(in[i + 1])) - 'a' + 10);
            int lo = std::isdigit(static_cast<unsigned char>(in[i + 2]))
                         ? (in[i + 2] - '0')
                         : (std::tolower(static_cast<unsigned char>(in[i + 2])) - 'a' + 10);
            out.push_back(static_cast<char>((hi << 4) | lo));
            i += 2;
        } else {
            out.push_back(in[i]);
        }
    }
    return out;
}

std::optional<std::string> clean_optional_header(const std::optional<std::string>& raw, std::size_t max_len) {
    if (!raw.has_value()) return std::nullopt;
    std::string decoded = url_decode(*raw);
    std::string cleaned;
    cleaned.reserve(decoded.size());
    for (char c : decoded) {
        if (c != '\r' && c != '\n' && c != '\t') cleaned.push_back(c);
    }
    const auto first = cleaned.find_first_not_of(' ');
    if (first == std::string::npos) return std::nullopt;
    const auto last = cleaned.find_last_not_of(' ');
    cleaned.erase(last + 1);
    if (first > 0) cleaned.erase(0, first);
    if (cleaned.empty()) return std::nullopt;
    if (cleaned.size() > max_len) cleaned.resize(max_len);
    return cleaned;
}

int parse_optional_input_size(const json& raw, int default_val) {
    if (raw.is_null() || raw.is_boolean()) return default_val;
    if (raw.is_number_integer()) {
        int v = raw.get<int>();
        return (v >= 32 && v <= 1024) ? v : default_val;
    }
    if (raw.is_string()) {
        try {
            int v = std::stoi(raw.get<std::string>());
            return (v >= 32 && v <= 1024) ? v : default_val;
        } catch (...) {
            return default_val;
        }
    }
    return default_val;
}

std::optional<Box> validate_explicit_crop_box(const json& box_json) {
    if (box_json.is_null()) return std::nullopt;
    if (!box_json.is_array() || box_json.size() != 4) {
        throw DatabaseHttpError(422, "INVALID_CROP_BOX: box must have 4 normalized coordinates [x1, y1, x2, y2]");
    }
    Box coords{};
    for (std::size_t i = 0; i < 4; ++i) {
        if (!box_json[i].is_number() || box_json[i].is_boolean()) {
            throw DatabaseHttpError(422, "INVALID_CROP_BOX: coordinates must be finite numbers");
        }
        coords[i] = box_json[i].get<double>();
        if (!std::isfinite(coords[i])) {
            throw DatabaseHttpError(422, "INVALID_CROP_BOX: coordinates must be finite");
        }
    }
    if (!(0.0 <= coords[0] && coords[0] < coords[2] && coords[2] <= 1.0 &&
          0.0 <= coords[1] && coords[1] < coords[3] && coords[3] <= 1.0)) {
        throw DatabaseHttpError(422, "INVALID_CROP_BOX: expected 0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1");
    }
    return coords;
}

bool is_all_digits(const std::string& s) {
    if (s.empty()) return false;
    return std::all_of(s.begin(), s.end(), [](unsigned char c) { return std::isdigit(c) != 0; });
}

std::string to_lower_ascii(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return s;
}

std::string trim_mime_header(const std::string& content_type) {
    std::string mime = to_lower_ascii(content_type);
    if (auto semi = mime.find(';'); semi != std::string::npos) {
        mime.resize(semi);
    }
    const auto first = mime.find_first_not_of(' ');
    if (first == std::string::npos) return {};
    const auto last = mime.find_last_not_of(' ');
    mime.erase(last + 1);
    if (first > 0) mime.erase(0, first);
    return mime;
}

// Validate ISO-8601 timestamp with explicit timezone ('Z' or +/-HH:MM) and return normalized UTC string
std::string validate_iso_timestamp_with_tz(const std::string& raw) {
    if (raw.size() < 20 || raw.size() > 40) {
        throw DatabaseHttpError(422, "INVALID_CAPTURE_TIMESTAMP_OR_CAMERA_METADATA");
    }
    int y = 0, m = 0, d = 0, hh = 0, mm = 0, ss = 0;
    if (std::sscanf(raw.c_str(), "%4d-%2d-%2dT%2d:%2d:%2d", &y, &m, &d, &hh, &mm, &ss) != 6) {
        throw DatabaseHttpError(422, "INVALID_CAPTURE_TIMESTAMP_OR_CAMERA_METADATA");
    }
    if (m < 1 || m > 12 || d < 1 || d > 31 || hh < 0 || hh > 23 || mm < 0 || mm > 59 || ss < 0 || ss > 60) {
        throw DatabaseHttpError(422, "INVALID_CAPTURE_TIMESTAMP_OR_CAMERA_METADATA");
    }
    const bool ends_z = (raw.back() == 'Z' || raw.back() == 'z');
    const std::size_t tz_pos = raw.find_first_of("+-", 19);
    if (!ends_z && tz_pos == std::string::npos) {
        throw DatabaseHttpError(422, "INVALID_CAPTURE_TIMESTAMP_OR_CAMERA_METADATA");
    }

    std::tm tm_val{};
    tm_val.tm_year = y - 1900;
    tm_val.tm_mon = m - 1;
    tm_val.tm_mday = d;
    tm_val.tm_hour = hh;
    tm_val.tm_min = mm;
    tm_val.tm_sec = ss;
    std::time_t epoch_s = _mkgmtime(&tm_val);
    if (epoch_s < 0) {
        throw DatabaseHttpError(422, "INVALID_CAPTURE_TIMESTAMP_OR_CAMERA_METADATA");
    }

    int ms = 0;
    std::size_t dot = raw.find('.', 18);
    if (dot != std::string::npos) {
        std::size_t i = dot + 1;
        int digits = 0;
        while (i < raw.size() && std::isdigit(static_cast<unsigned char>(raw[i])) && digits < 3) {
            ms = ms * 10 + (raw[i] - '0');
            ++i;
            ++digits;
        }
        while (digits > 0 && digits < 3) {
            ms *= 10;
            ++digits;
        }
    }

    int64_t offset_s = 0;
    if (!ends_z && tz_pos != std::string::npos) {
        int tz_h = 0, tz_m = 0;
        if (std::sscanf(raw.c_str() + tz_pos + 1, "%2d:%2d", &tz_h, &tz_m) != 2 ||
            tz_h < 0 || tz_h > 23 || tz_m < 0 || tz_m > 59) {
            throw DatabaseHttpError(422, "INVALID_CAPTURE_TIMESTAMP_OR_CAMERA_METADATA");
        }
        offset_s = static_cast<int64_t>(tz_h) * 3600 + static_cast<int64_t>(tz_m) * 60;
        if (raw[tz_pos] == '+') offset_s = -offset_s;
    }

    std::time_t utc_s = static_cast<std::time_t>(static_cast<int64_t>(epoch_s) + offset_s);
    std::tm gmt{};
    gmtime_s(&gmt, &utc_s);
    std::ostringstream oss;
    oss << std::put_time(&gmt, "%Y-%m-%dT%H:%M:%S")
        << '.' << std::setw(3) << std::setfill('0') << ms << "Z";
    return oss.str();
}

void validate_and_decode_evidence_image(const std::vector<uint8_t>& body, const std::string& mime) {
    const bool is_jpeg_magic = body.size() >= 4 &&
                               body[0] == 0xFF && body[1] == 0xD8 &&
                               body[body.size() - 2] == 0xFF && body[body.size() - 1] == 0xD9;
    const bool is_png_magic = body.size() >= 8 &&
                              body[0] == 0x89 && body[1] == 'P' && body[2] == 'N' && body[3] == 'G' &&
                              body[4] == '\r' && body[5] == '\n' && body[6] == 0x1A && body[7] == '\n';

    if (!((mime == "image/jpeg" && is_jpeg_magic) || (mime == "image/png" && is_png_magic))) {
        throw DatabaseHttpError(415, "ONLY_VALID_JPEG_OR_PNG_EVIDENCE_IS_ACCEPTED");
    }

    cv::Mat decoded = cv::imdecode(body, cv::IMREAD_COLOR);
    if (decoded.empty()) {
        throw DatabaseHttpError(422, "INVALID_OR_UNDECODABLE_EVIDENCE_IMAGE");
    }
    const int64_t w = decoded.cols;
    const int64_t h = decoded.rows;
    if (w < 1 || h < 1 || w > kMaxEvidenceImageWidth || h > kMaxEvidenceImageHeight ||
        (w * h) > kMaxEvidenceImagePixels) {
        throw DatabaseHttpError(422, "EVIDENCE_IMAGE_DIMENSIONS_OUT_OF_BOUNDS");
    }
}

json validate_runtime_snapshot_payload(const json& payload) {
    if (!payload.is_object()) {
        throw DatabaseHttpError(422, "INVALID_SNAPSHOT_PAYLOAD");
    }
    static const std::set<std::string> kAllowed = {
        "mode", "camera_status", "camera_name", "camera_device_id", "backend",
        "camera_width", "camera_height", "camera_settings_locked", "fps",
        "label_status", "label_confidence", "view_valid", "view_valid_reasons",
        "quality_ok", "laplacian_variance", "brightness", "overexposed_fraction",
        "underexposed_fraction", "left_grip_active", "right_grip_active",
        "label_contact_active", "hand_contact_candidate", "contact_evidence_type",
        "proves_physical_contact", "fsm_state", "outcome", "result_reason",
        "c_timer_ms", "cycle_id", "pipe_color", "operator_anon_id", "event_type",
        "frame_id", "capture_monotonic_s", "model_version", "config_version"
    };
    for (auto it = payload.begin(); it != payload.end(); ++it) {
        if (kAllowed.find(it.key()) == kAllowed.end()) {
            throw DatabaseHttpError(422, "EXTRA_FIELD_FORBIDDEN:" + it.key());
        }
    }

    if (!payload.contains("camera_status") || !payload["camera_status"].is_string()) {
        throw DatabaseHttpError(422, "MISSING_CAMERA_STATUS");
    }
    const std::string cam_status = payload["camera_status"].get<std::string>();
    static const std::set<std::string> kCamStatuses = {"ONLINE", "OFFLINE", "FAULT", "UNVERIFIED"};
    if (kCamStatuses.find(cam_status) == kCamStatuses.end()) {
        throw DatabaseHttpError(422, "INVALID_CAMERA_STATUS");
    }

    if (payload.contains("mode") && payload["mode"] != "shadow") {
        throw DatabaseHttpError(422, "ONLY_SHADOW_MODE_ALLOWED");
    }
    if (payload.contains("proves_physical_contact") && payload["proves_physical_contact"] != false) {
        throw DatabaseHttpError(422, "PROVES_PHYSICAL_CONTACT_MUST_BE_FALSE");
    }

    static const std::set<std::string> kLabels = {"complete", "crossed_out", "covered", "absent", "unknown"};
    std::string label_status = payload.value("label_status", "unknown");
    if (kLabels.find(label_status) == kLabels.end()) {
        throw DatabaseHttpError(422, "INVALID_LABEL_STATUS");
    }

    static const std::set<std::string> kFsmStates = {
        "BOOT", "WAIT_PART", "VERIFY_INITIAL", "READY", "INSPECTING", "PROCESSING",
        "VERIFY_C_ABSENT", "VIEW_INVALID", "PASS", "ALARM", "FAULT", "REVIEW_REQUIRED"
    };
    std::string fsm_state = payload.value("fsm_state", "WAIT_PART");
    if (kFsmStates.find(fsm_state) == kFsmStates.end()) {
        throw DatabaseHttpError(422, "INVALID_FSM_STATE");
    }

    static const std::set<std::string> kOutcomes = {"WAITING", "PASS", "ALARM", "FAULT", "VIEW_INVALID"};
    std::string outcome = payload.value("outcome", "WAITING");
    if (kOutcomes.find(outcome) == kOutcomes.end()) {
        throw DatabaseHttpError(422, "INVALID_OUTCOME");
    }

    int c_timer_ms = payload.value("c_timer_ms", 0);
    if (c_timer_ms < 0 || c_timer_ms > 1200) {
        throw DatabaseHttpError(422, "INVALID_C_TIMER_MS");
    }

    return json{
        {"mode", "shadow"},
        {"camera_status", cam_status},
        {"camera_name", payload.value("camera_name", json(nullptr))},
        {"camera_device_id", payload.value("camera_device_id", json(nullptr))},
        {"backend", payload.value("backend", json(nullptr))},
        {"camera_width", payload.value("camera_width", json(nullptr))},
        {"camera_height", payload.value("camera_height", json(nullptr))},
        {"camera_settings_locked", payload.value("camera_settings_locked", json(nullptr))},
        {"fps", payload.value("fps", json(nullptr))},
        {"label_status", label_status},
        {"label_confidence", payload.value("label_confidence", json(nullptr))},
        {"view_valid", payload.value("view_valid", json(nullptr))},
        {"view_valid_reasons", payload.value("view_valid_reasons", json::array())},
        {"quality_ok", payload.value("quality_ok", json(nullptr))},
        {"laplacian_variance", payload.value("laplacian_variance", json(nullptr))},
        {"brightness", payload.value("brightness", json(nullptr))},
        {"overexposed_fraction", payload.value("overexposed_fraction", json(nullptr))},
        {"underexposed_fraction", payload.value("underexposed_fraction", json(nullptr))},
        {"left_grip_active", payload.value("left_grip_active", json(nullptr))},
        {"right_grip_active", payload.value("right_grip_active", json(nullptr))},
        {"label_contact_active", payload.value("label_contact_active", json(nullptr))},
        {"hand_contact_candidate", payload.value("hand_contact_candidate", false)},
        {"contact_evidence_type", "2d_visual_proximity_proxy"},
        {"proves_physical_contact", false},
        {"fsm_state", fsm_state},
        {"outcome", outcome},
        {"result_reason", payload.value("result_reason", json(nullptr))},
        {"c_timer_ms", c_timer_ms},
        {"cycle_id", payload.value("cycle_id", json(nullptr))},
        {"pipe_color", payload.value("pipe_color", json(nullptr))},
        {"operator_anon_id", payload.value("operator_anon_id", json(nullptr))},
        {"event_type", payload.value("event_type", json(nullptr))},
        {"frame_id", payload.value("frame_id", json(nullptr))},
        {"capture_monotonic_s", payload.value("capture_monotonic_s", json(nullptr))},
        {"model_version", payload.value("model_version", json(nullptr))},
        {"config_version", payload.value("config_version", json(nullptr))}
    };
}

}  // namespace igbt::http_internal

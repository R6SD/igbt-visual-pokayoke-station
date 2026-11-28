#pragma once

#include "igbt/http_server.hpp"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace igbt::http_internal {

inline constexpr std::size_t kMaxEvidenceUploadBytes = std::size_t{10} * 1024ULL * 1024ULL;
inline constexpr std::size_t kMaxOnnxUploadBytes = std::size_t{64} * 1024ULL * 1024ULL;
inline constexpr int kMaxEvidenceImageWidth = 8192;
inline constexpr int kMaxEvidenceImageHeight = 8192;
inline constexpr int64_t kMaxEvidenceImagePixels = 33'554'432;
inline constexpr double kStreamNoFrameTimeoutS = 3.0;
inline constexpr double kStreamOfflineTimeoutS = 0.25;

std::string read_process_env_utf8(const std::string& key);

void send_json(httplib::Response& res, int status, const json& body);
void send_error(httplib::Response& res, int status, const json& detail);
void send_error(httplib::Response& res, int status, const std::string& detail);
void send_error(httplib::Response& res, int status, const char* detail);

httplib::Server::Handler wrap_handler(httplib::Server::Handler fn);

std::optional<std::string> get_opt_header(const httplib::Request& req, const char* key);
int get_int_query(const httplib::Request& req, const char* key, int default_val);
json parse_json_body_or_throw(const httplib::Request& req);

std::string url_decode(const std::string& in);
std::optional<std::string> clean_optional_header(
    const std::optional<std::string>& raw,
    std::size_t max_len = 64
);
int parse_optional_input_size(const json& raw, int default_val = kDefaultInputSize);
std::optional<Box> validate_explicit_crop_box(const json& box_json);
bool is_all_digits(const std::string& s);
std::string to_lower_ascii(std::string s);
std::string trim_mime_header(const std::string& content_type);

std::string validate_iso_timestamp_with_tz(const std::string& raw);
void validate_and_decode_evidence_image(const std::vector<uint8_t>& body, const std::string& mime);
json validate_runtime_snapshot_payload(const json& payload);

std::string guess_mime_type(const std::filesystem::path& p);
bool is_trusted_loopback_host(const std::string& host_header);
bool has_recent_crash_dump(const std::filesystem::path& data_dir);

AdamModbusConfig resolve_adam_config(
    const StationServerOptions& options,
    const std::filesystem::path& data_dir,
    const EngineerSessionAuth& auth
);

MesClientConfig resolve_mes_config(
    const StationServerOptions& options,
    const std::filesystem::path& data_dir,
    const EngineerSessionAuth& auth
);

}  // namespace igbt::http_internal

#include "igbt/training_manager.hpp"
#include "training/training_internal.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <iomanip>
#include <set>
#include <sstream>
#include <stdexcept>

namespace igbt {

namespace training_internal {

std::string trim_copy(const std::string& s) {
    std::size_t first = 0;
    while (first < s.size() && std::isspace(static_cast<unsigned char>(s[first]))) {
        ++first;
    }
    std::size_t last = s.size();
    while (last > first && std::isspace(static_cast<unsigned char>(s[last - 1]))) {
        --last;
    }
    return s.substr(first, last - first);
}

std::string to_lower_copy(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return s;
}

std::string to_upper_copy(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
        return static_cast<char>(std::toupper(c));
    });
    return s;
}

int label_class_index(const std::string& label) {
    for (int i = 0; i < static_cast<int>(kLabelClasses.size()); ++i) {
        if (kLabelClasses[static_cast<std::size_t>(i)] == label) {
            return i;
        }
    }
    return -1;
}

int coco_category_id(const std::string& label) {
    for (std::size_t i = 0; i < kAllDatasetLabels.size(); ++i) {
        if (kAllDatasetLabels[i] == label) {
            return static_cast<int>(i) + 1;
        }
    }
    return 1;
}

bool is_ungrouped_tube(const std::string& tube_id) {
    const std::string cleaned = to_upper_copy(trim_copy(tube_id));
    if (cleaned.empty()) return true;
    if (cleaned == kUngroupedTubeId) return true;
    const std::string prefix = std::string(kUngroupedTubeId) + "_";
    return cleaned.rfind(prefix, 0) == 0;
}

bool is_valid_box_coords(const Box& b) {
    for (double v : b) {
        if (!std::isfinite(v)) return false;
    }
    return 0.0 <= b[0] && b[0] < b[2] && b[2] <= 1.0 &&
           0.0 <= b[1] && b[1] < b[3] && b[3] <= 1.0;
}

Box normalize_crop_box(const std::optional<Box>& maybe_box) {
    if (maybe_box.has_value() && is_valid_box_coords(*maybe_box)) {
        const Box& b = *maybe_box;
        return Box{
            std::clamp(b[0], 0.0, 1.0),
            std::clamp(b[1], 0.0, 1.0),
            std::clamp(b[2], 0.0, 1.0),
            std::clamp(b[3], 0.0, 1.0)
        };
    }
    return Box{0.0, 0.0, 1.0, 1.0};
}

std::string format_box_csv(const Box& b) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(4)
        << b[0] << "," << b[1] << "," << b[2] << "," << b[3];
    return oss.str();
}

std::string compact_utc_timestamp(bool include_date) {
    using namespace std::chrono;
    auto now = system_clock::now();
    std::time_t tt = system_clock::to_time_t(now);
    std::tm gmt{};
    gmtime_s(&gmt, &tt);
    std::ostringstream oss;
    if (include_date) {
        oss << std::put_time(&gmt, "%Y%m%d_%H%M%S");
    } else {
        oss << std::put_time(&gmt, "%H%M%S");
    }
    return oss.str();
}

bool write_json_atomic(const std::filesystem::path& p, const json& doc) {
    const std::string dumped = doc.dump(2);
    return write_file_bytes_atomic(p, dumped.data(), dumped.size());
}

std::optional<json> read_json_file(const std::filesystem::path& p) {
    std::vector<uint8_t> bytes;
    if (!read_file_bytes(p, bytes) || bytes.empty()) return std::nullopt;
    try {
        return json::parse(bytes.begin(), bytes.end());
    } catch (...) {
        return std::nullopt;
    }
}

std::string sha256_file_hex(const std::filesystem::path& p) {
    std::vector<uint8_t> bytes;
    if (!read_file_bytes(p, bytes)) {
        return {};
    }
    return sha256_hex(bytes);
}

double round_to(double val, int decimals) {
    const double scale = std::pow(10.0, decimals);
    return std::round(val * scale) / scale;
}

std::string sanitize_identifier(const std::string& raw, std::size_t max_len) {
    const std::string trimmed = trim_copy(raw);
    if (trimmed.empty()) return {};
    std::string out;
    out.reserve(std::min(trimmed.size(), max_len));
    for (char c : trimmed) {
        if (out.size() >= max_len) break;
        if (std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '-' || c == '.') {
            out.push_back(c);
        } else {
            out.push_back('_');
        }
    }
    // Disallow '..' path traversal sequences
    while (out.find("..") != std::string::npos) {
        out.replace(out.find(".."), 2, "_");
    }
    if (out == "." || out == "_") return {};
    return out;
}

std::vector<std::string> extract_json_str_set(
    const json& obj,
    std::initializer_list<const char*> keys,
    bool exclude_ungrouped,
    bool lowercase
) {
    if (!obj.is_object()) return {};
    for (const char* key : keys) {
        auto it = obj.find(key);
        if (it == obj.end() || !it->is_array() || it->empty()) continue;
        std::set<std::string> unique_vals;
        bool valid_all = true;
        for (const auto& elem : *it) {
            if (!elem.is_string()) {
                valid_all = false;
                break;
            }
            std::string s = trim_copy(elem.get<std::string>());
            if (s.empty()) {
                valid_all = false;
                break;
            }
            if (exclude_ungrouped && is_ungrouped_tube(s)) continue;
            if (lowercase) s = to_lower_copy(std::move(s));
            unique_vals.insert(std::move(s));
        }
        if (valid_all && !unique_vals.empty()) {
            return std::vector<std::string>(unique_vals.begin(), unique_vals.end());
        }
    }
    return {};
}

}  // namespace training_internal

TrainingManager::TrainingManager(std::filesystem::path data_root)
    : TrainingManager([root = std::move(data_root)]() { return root; }) {}

TrainingManager::TrainingManager(std::function<std::filesystem::path()> data_root_getter)
    : data_root_getter_(std::move(data_root_getter)) {
    if (!data_root_getter_) {
        throw std::invalid_argument("TrainingManager requires a valid data_root_getter");
    }
    status_ = json{
        {"state", "IDLE"},
        {"message", "等待启动训练"},
        {"current_epoch", 0},
        {"total_epochs", 0},
        {"progress_pct", 0},
        {"history", json::array()},
        {"latest_run", nullptr},
        {"exported", false},
        {"activated", false},
        {"activation_status", nullptr},
        {"metrics_persisted", true},
        {"metrics_write_error", nullptr},
        {"error", nullptr},
        {"updated_at_utc", utc_now_iso()},
    };
}

TrainingManager::~TrainingManager() {
    shutting_down_.store(true);
    wait_for_completion();
}

void TrainingManager::wait_for_completion() {
    std::lock_guard<std::mutex> join_lock(worker_join_mutex_);
    if (worker_thread_.joinable()) {
        worker_thread_.join();
    }
}

bool TrainingManager::is_training() const {
    std::lock_guard<std::mutex> lock(mutex_);
    const std::string st = status_.value("state", "IDLE");
    return st == "TRAINING" || st == "EXPORTING_ONNX";
}

json TrainingManager::status() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return status_;
}

std::filesystem::path TrainingManager::data_root() const {
    return data_root_getter_();
}

std::filesystem::path TrainingManager::dataset_dir() const {
    auto d = data_root() / L"dataset";
    std::error_code ec;
    std::filesystem::create_directories(d, ec);
    return d;
}

std::filesystem::path TrainingManager::manifest_path() const {
    return dataset_dir() / L"samples_manifest.csv";
}

std::filesystem::path TrainingManager::coco_json_path() const {
    return dataset_dir() / L"annotations_coco.json";
}

std::filesystem::path TrainingManager::runs_dir() const {
    auto d = data_root() / L"runs" / L"label_classifier";
    std::error_code ec;
    std::filesystem::create_directories(d, ec);
    return d;
}

json TrainingManager::import_onnx_bytes(
    const std::vector<uint8_t>& onnx_bytes,
    const std::string& version_name,
    int input_size,
    int input_height
) {
    const auto r_dir = runs_dir();
    return training::OnnxModelRegistry::import_onnx_bytes(
        r_dir,
        onnx_bytes,
        version_name,
        input_size,
        input_height,
        [this](const std::string& prefix) {
            std::lock_guard<std::mutex> lock(mutex_);
            return allocate_run_dir_unlocked(prefix);
        }
    );
}

json TrainingManager::import_onnx_bytes(
    const std::string& onnx_bytes,
    const std::string& version_name,
    int input_size,
    int input_height
) {
    const std::vector<uint8_t> vec(
        reinterpret_cast<const uint8_t*>(onnx_bytes.data()),
        reinterpret_cast<const uint8_t*>(onnx_bytes.data()) + onnx_bytes.size()
    );
    return import_onnx_bytes(vec, version_name, input_size, input_height);
}

std::vector<VerifiedModelRun> TrainingManager::find_verified_runs() const {
    return training::OnnxModelRegistry::find_verified_runs(runs_dir());
}

std::optional<VerifiedModelRun> TrainingManager::resolve_verified_run(
    const std::string& model_version,
    const std::string& expected_sha256
) const {
    return training::OnnxModelRegistry::resolve_verified_run(runs_dir(), model_version, expected_sha256);
}

std::vector<std::pair<cv::Mat, int>> TrainingManager::collect_ood_calibration_crops(int max_per_class) const {
    const int limit = std::clamp(max_per_class, 1, 2000);
    std::vector<ManifestRow> rows;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        rows = read_manifest_rows_unlocked();
    }

    std::array<int, 4> id_counts{0, 0, 0, 0};
    int ood_count = 0;
    std::vector<std::pair<cv::Mat, int>> out;

    for (const auto& r : rows) {
        int cls_idx = training_internal::label_class_index(r.label);
        if (cls_idx >= 0 && cls_idx < 4) {
            if (id_counts[static_cast<std::size_t>(cls_idx)] >= limit) continue;
        } else if (r.label == kChallengeLabel) {
            cls_idx = -1;
            if (ood_count >= limit) continue;
        } else {
            continue;
        }

        if (r.abs_path.empty()) continue;
        cv::Mat img = imread_unicode(r.abs_path, cv::IMREAD_COLOR);
        if (img.empty()) continue;

        if (cls_idx >= 0) {
            ++id_counts[static_cast<std::size_t>(cls_idx)];
        } else {
            ++ood_count;
        }
        out.emplace_back(std::move(img), cls_idx);
    }
    return out;
}

std::filesystem::path TrainingManager::save_ood_calibration_for_version(
    const std::string& model_version,
    const vision::OodCalibration& cal
) const {
    return training::OnnxModelRegistry::save_ood_calibration(runs_dir(), model_version, cal);
}

}  // namespace igbt

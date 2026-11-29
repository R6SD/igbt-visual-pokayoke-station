#include "igbt/training_manager.hpp"
#include "training_internal.hpp"

#include <opencv2/imgcodecs.hpp>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <regex>
#include <sstream>
#include <stdexcept>

namespace igbt {

namespace {

using training_internal::compact_utc_timestamp;
using training_internal::is_valid_box_coords;
using training_internal::read_json_file;
using training_internal::round_to;
using training_internal::to_lower_copy;
using training_internal::trim_copy;
using training_internal::write_json_atomic;

constexpr std::size_t kMaxInboxItems = 120;
std::atomic<uint64_t> g_inbox_seq{0};

bool is_valid_inbox_id(const std::string& id) {
    static const std::regex kIdRe("^[A-Za-z0-9_-]{3,80}$");
    return std::regex_match(id, kIdRe);
}

bool is_valid_dataset_label(const std::string& label) {
    return std::find(kAllDatasetLabels.begin(), kAllDatasetLabels.end(), label) != kAllDatasetLabels.end();
}

std::optional<Box> parse_box_csv(const std::string& csv) {
    if (csv.empty()) return std::nullopt;
    std::stringstream ss(csv);
    std::string tok;
    Box b{};
    int idx = 0;
    while (std::getline(ss, tok, ',') && idx < 4) {
        try {
            b[static_cast<std::size_t>(idx)] = std::stod(tok);
        } catch (...) {
            return std::nullopt;
        }
        ++idx;
    }
    if (idx != 4 || !is_valid_box_coords(b)) return std::nullopt;
    return b;
}

json load_inbox_doc(const std::filesystem::path& index_path) {
    auto doc_opt = read_json_file(index_path);
    if (doc_opt.has_value() && doc_opt->is_object() &&
        doc_opt->contains("items") && (*doc_opt)["items"].is_array()) {
        return *doc_opt;
    }
    return json{{"items", json::array()}};
}

}  // namespace

std::filesystem::path TrainingManager::inbox_dir() const {
    return dataset_dir() / L"_inbox";
}

json TrainingManager::enqueue_inbox_item(
    const cv::Mat& crop_bgr,
    const std::string& predicted_label,
    double confidence,
    const std::string& reason,
    const std::string& pipe_color,
    std::optional<Box> frame_box
) {
    if (crop_bgr.empty()) {
        throw std::invalid_argument("Cannot enqueue empty crop into active learning inbox");
    }
    std::string clean_pred = trim_copy(predicted_label);
    if (clean_pred.empty()) {
        clean_pred = "unknown";
    }
    std::string clean_color = to_lower_copy(trim_copy(pipe_color));
    if (clean_color != "yellow" && clean_color != "blue") {
        clean_color = "yellow";
    }
    std::string clean_reason = trim_copy(reason);
    if (clean_reason.empty()) {
        clean_reason = "UNCERTAIN_SAMPLE";
    }
    if (clean_reason.size() > 96) {
        clean_reason.resize(96);
    }

    const uint64_t seq = g_inbox_seq.fetch_add(1, std::memory_order_relaxed) + 1ULL;
    const std::string item_id = "INB_" + compact_utc_timestamp(true) + "_" + std::to_string(seq);

    std::vector<uint8_t> jpg_bytes;
    if (!cv::imencode(".jpg", crop_bgr, jpg_bytes, {cv::IMWRITE_JPEG_QUALITY, 92}) || jpg_bytes.empty()) {
        throw std::runtime_error("Failed to encode active learning inbox JPEG");
    }

    std::string box_str;
    if (frame_box.has_value() && is_valid_box_coords(*frame_box)) {
        box_str = training_internal::format_box_csv(*frame_box);
    }

    const double clamped_conf = std::isfinite(confidence) ? round_to(std::clamp(confidence, 0.0, 1.0), 4) : 0.0;
    const json entry{
        {"item_id", item_id},
        {"predicted_label", clean_pred},
        {"confidence", clamped_conf},
        {"reason", clean_reason},
        {"pipe_color", clean_color},
        {"box_xyxy", box_str},
        {"captured_at_utc", utc_now_iso()},
        {"image_url", "/api/dataset/inbox/" + item_id + "/image"}
    };

    std::lock_guard<std::mutex> lock(mutex_);
    const auto dir = inbox_dir();
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);

    const auto img_path = dir / path_from_utf8(item_id + ".jpg");
    if (!write_file_bytes_atomic(img_path, jpg_bytes.data(), jpg_bytes.size())) {
        throw std::runtime_error("Failed to persist active learning inbox image");
    }

    const auto index_path = dir / L"inbox_index.json";
    json doc = load_inbox_doc(index_path);
    json& items = doc["items"];

    while (items.size() >= kMaxInboxItems) {
        const std::string oldest_id = items.front().value("item_id", std::string(""));
        if (!oldest_id.empty() && is_valid_inbox_id(oldest_id)) {
            std::filesystem::remove(dir / path_from_utf8(oldest_id + ".jpg"), ec);
        }
        items.erase(items.begin());
    }
    items.push_back(entry);

    if (!write_json_atomic(index_path, doc)) {
        throw std::runtime_error("Failed to persist inbox_index.json");
    }
    return entry;
}

json TrainingManager::list_inbox_items(int limit) const {
    const int safe_limit = std::clamp(limit, 1, 200);
    std::lock_guard<std::mutex> lock(mutex_);
    const auto dir = inbox_dir();
    const auto index_path = dir / L"inbox_index.json";
    const json doc = load_inbox_doc(index_path);
    const json& items = doc["items"];

    json out = json::array();
    std::error_code ec;
    std::size_t total_valid = 0;
    for (auto it = items.rbegin(); it != items.rend(); ++it) {
        if (!it->is_object()) continue;
        const std::string id = it->value("item_id", std::string(""));
        if (!is_valid_inbox_id(id)) continue;
        const auto jpg = dir / path_from_utf8(id + ".jpg");
        if (!std::filesystem::is_regular_file(jpg, ec)) continue;
        ++total_valid;
        if (static_cast<int>(out.size()) < safe_limit) {
            out.push_back(*it);
        }
    }

    return json{
        {"total", total_valid},
        {"items", std::move(out)}
    };
}

std::optional<std::filesystem::path> TrainingManager::get_inbox_image_path(const std::string& item_id) const {
    const std::string clean_id = trim_copy(item_id);
    if (!is_valid_inbox_id(clean_id)) {
        return std::nullopt;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    const auto img_path = inbox_dir() / path_from_utf8(clean_id + ".jpg");
    std::error_code ec;
    if (!std::filesystem::is_regular_file(img_path, ec)) {
        return std::nullopt;
    }
    return img_path;
}

json TrainingManager::approve_inbox_item(
    const std::string& item_id,
    const std::string& label,
    const std::string& pipe_color,
    const std::string& tube_id,
    const std::string& batch_id
) {
    const std::string clean_id = trim_copy(item_id);
    const std::string clean_label = trim_copy(label);
    if (!is_valid_inbox_id(clean_id)) {
        throw std::out_of_range("Inbox item not found: " + clean_id);
    }
    if (!is_valid_dataset_label(clean_label)) {
        throw std::invalid_argument("Unsupported sample label: " + label);
    }

    cv::Mat crop_bgr;
    std::string eff_color = to_lower_copy(trim_copy(pipe_color));
    std::optional<Box> frame_box;
    std::filesystem::path img_path;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        const auto dir = inbox_dir();
        const auto index_path = dir / L"inbox_index.json";
        const json doc = load_inbox_doc(index_path);
        const json& items = doc["items"];
        const json* found = nullptr;
        for (const auto& it : items) {
            if (it.is_object() && it.value("item_id", std::string("")) == clean_id) {
                found = &it;
                break;
            }
        }
        if (found == nullptr) {
            throw std::out_of_range("Inbox item not found: " + clean_id);
        }
        if (eff_color != "yellow" && eff_color != "blue") {
            eff_color = to_lower_copy(found->value("pipe_color", std::string("yellow")));
            if (eff_color != "yellow" && eff_color != "blue") {
                eff_color = "yellow";
            }
        }
        frame_box = parse_box_csv(found->value("box_xyxy", std::string("")));
        img_path = dir / path_from_utf8(clean_id + ".jpg");
        crop_bgr = imread_unicode(img_path, cv::IMREAD_COLOR);
        if (crop_bgr.empty()) {
            throw std::out_of_range("Inbox image missing: " + clean_id);
        }
    }

    json sample = capture_sample(crop_bgr, clean_label, eff_color, tube_id, batch_id, frame_box);

    std::size_t remaining = 0;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        const auto dir = inbox_dir();
        const auto index_path = dir / L"inbox_index.json";
        json doc = load_inbox_doc(index_path);
        json kept = json::array();
        for (const auto& it : doc["items"]) {
            if (it.is_object() && it.value("item_id", std::string("")) == clean_id) {
                continue;
            }
            kept.push_back(it);
        }
        remaining = kept.size();
        doc["items"] = std::move(kept);
        write_json_atomic(index_path, doc);
        std::error_code ec;
        std::filesystem::remove(img_path, ec);
    }

    return json{
        {"approved", true},
        {"item_id", clean_id},
        {"sample", std::move(sample)},
        {"remaining", remaining}
    };
}

json TrainingManager::dismiss_inbox_item(const std::string& item_id) {
    const std::string clean_id = trim_copy(item_id);
    if (!is_valid_inbox_id(clean_id)) {
        throw std::out_of_range("Inbox item not found: " + clean_id);
    }
    std::lock_guard<std::mutex> lock(mutex_);
    const auto dir = inbox_dir();
    const auto index_path = dir / L"inbox_index.json";
    json doc = load_inbox_doc(index_path);
    json kept = json::array();
    bool erased = false;
    for (const auto& it : doc["items"]) {
        if (it.is_object() && it.value("item_id", std::string("")) == clean_id) {
            erased = true;
            continue;
        }
        kept.push_back(it);
    }
    if (!erased) {
        throw std::out_of_range("Inbox item not found: " + clean_id);
    }
    const std::size_t remaining = kept.size();
    doc["items"] = std::move(kept);
    write_json_atomic(index_path, doc);

    std::error_code ec;
    std::filesystem::remove(dir / path_from_utf8(clean_id + ".jpg"), ec);

    return json{
        {"dismissed", true},
        {"item_id", clean_id},
        {"remaining", remaining}
    };
}

}  // namespace igbt

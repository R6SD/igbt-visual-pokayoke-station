#include "igbt/training_manager.hpp"
#include "training_internal.hpp"

#include <algorithm>
#include <iomanip>
#include <map>
#include <sstream>
#include <stdexcept>
#include <unordered_set>

namespace igbt {

namespace {

using training_internal::coco_category_id;
using training_internal::is_valid_box_coords;
using training_internal::normalize_crop_box;
using training_internal::read_json_file;
using training_internal::round_to;
using training_internal::trim_copy;
using training_internal::write_json_atomic;

constexpr const char* kManifestHeader =
    "sample_id,path,label,physical_tube_id,batch_id,video_group_id,pipe_color,box_xyxy,crop_box_xyxy,source_digest,captured_at_utc";

std::optional<Box> parse_csv_box(const std::string& raw) {
    const std::string text = trim_copy(raw);
    if (text.empty()) return std::nullopt;
    std::vector<std::string> parts;
    std::size_t start = 0;
    while (start <= text.size()) {
        auto pos = text.find(',', start);
        if (pos == std::string::npos) {
            parts.push_back(text.substr(start));
            break;
        }
        parts.push_back(text.substr(start, pos - start));
        start = pos + 1;
    }
    if (parts.size() != 4) return std::nullopt;
    Box out{};
    try {
        for (std::size_t i = 0; i < 4; ++i) {
            std::size_t idx = 0;
            const std::string p = trim_copy(parts[i]);
            out[i] = std::stod(p, &idx);
            if (idx != p.size()) return std::nullopt;
        }
    } catch (...) {
        return std::nullopt;
    }
    if (!is_valid_box_coords(out)) return std::nullopt;
    return out;
}

std::string csv_escape(const std::string& field) {
    bool needs_quotes = false;
    for (char c : field) {
        if (c == ',' || c == '"' || c == '\r' || c == '\n') {
            needs_quotes = true;
            break;
        }
    }
    if (!needs_quotes) return field;
    std::string out;
    out.reserve(field.size() + 4);
    out.push_back('"');
    for (char c : field) {
        if (c == '"') {
            out.append("\"\"");
        } else {
            out.push_back(c);
        }
    }
    out.push_back('"');
    return out;
}

std::vector<std::vector<std::string>> parse_csv_records(const std::string& content) {
    std::vector<std::vector<std::string>> records;
    std::size_t i = 0;
    // Strip UTF-8 BOM if present
    if (content.size() >= 3 &&
        static_cast<unsigned char>(content[0]) == 0xEF &&
        static_cast<unsigned char>(content[1]) == 0xBB &&
        static_cast<unsigned char>(content[2]) == 0xBF) {
        i = 3;
    }

    std::vector<std::string> row;
    std::string cell;
    bool in_quotes = false;

    while (i < content.size()) {
        const char c = content[i];
        if (in_quotes) {
            if (c == '"') {
                if (i + 1 < content.size() && content[i + 1] == '"') {
                    cell.push_back('"');
                    i += 2;
                } else {
                    in_quotes = false;
                    ++i;
                }
            } else {
                cell.push_back(c);
                ++i;
            }
        } else {
            if (c == '"') {
                in_quotes = true;
                ++i;
            } else if (c == ',') {
                row.push_back(std::move(cell));
                cell.clear();
                ++i;
            } else if (c == '\r' || c == '\n') {
                if (c == '\r' && i + 1 < content.size() && content[i + 1] == '\n') {
                    ++i;
                }
                row.push_back(std::move(cell));
                cell.clear();
                bool non_empty = false;
                for (const auto& f : row) {
                    if (!f.empty()) {
                        non_empty = true;
                        break;
                    }
                }
                if (non_empty) {
                    records.push_back(std::move(row));
                }
                row.clear();
                ++i;
            } else {
                cell.push_back(c);
                ++i;
            }
        }
    }
    if (!cell.empty() || !row.empty()) {
        row.push_back(std::move(cell));
        bool non_empty = false;
        for (const auto& f : row) {
            if (!f.empty()) {
                non_empty = true;
                break;
            }
        }
        if (non_empty) {
            records.push_back(std::move(row));
        }
    }
    return records;
}

}  // namespace

std::vector<TrainingManager::ManifestRow> TrainingManager::read_manifest_rows_unlocked() const {
    const auto mpath = manifest_path();
    std::vector<uint8_t> raw_bytes;
    if (!read_file_bytes(mpath, raw_bytes) || raw_bytes.empty()) {
        return {};
    }
    const std::string content(reinterpret_cast<const char*>(raw_bytes.data()), raw_bytes.size());
    const auto records = parse_csv_records(content);
    if (records.size() < 2) {
        return {};
    }

    const auto& header = records[0];
    std::map<std::string, std::size_t> col_idx;
    for (std::size_t c = 0; c < header.size(); ++c) {
        col_idx[trim_copy(header[c])] = c;
    }

    auto get_col = [&col_idx](const std::vector<std::string>& r, const char* name) -> std::string {
        auto it = col_idx.find(name);
        if (it == col_idx.end() || it->second >= r.size()) return {};
        return trim_copy(r[it->second]);
    };

    const auto ds_root = dataset_dir();
    std::vector<ManifestRow> out;
    out.reserve(records.size() - 1);

    for (std::size_t i = 1; i < records.size(); ++i) {
        const auto& rec = records[i];
        const std::string rel_utf8 = get_col(rec, "path");
        if (rel_utf8.empty()) continue;

        std::filesystem::path img_path = path_from_utf8(rel_utf8);
        if (!img_path.is_absolute()) {
            img_path = ds_root / img_path;
        }
        if (!is_path_within(ds_root, img_path)) {
            continue;
        }
        std::error_code ec;
        if (!std::filesystem::is_regular_file(img_path, ec)) {
            continue;
        }

        ManifestRow row;
        row.sample_id = get_col(rec, "sample_id");
        row.path = rel_utf8;
        row.label = get_col(rec, "label");
        row.physical_tube_id = get_col(rec, "physical_tube_id");
        row.batch_id = get_col(rec, "batch_id");
        row.video_group_id = get_col(rec, "video_group_id");
        row.pipe_color = get_col(rec, "pipe_color");
        if (row.pipe_color.empty()) row.pipe_color = "yellow";
        row.box_xyxy = get_col(rec, "box_xyxy");
        row.crop_box_xyxy = get_col(rec, "crop_box_xyxy");
        row.source_digest = get_col(rec, "source_digest");
        row.captured_at_utc = get_col(rec, "captured_at_utc");
        row.abs_path = std::filesystem::weakly_canonical(img_path, ec);
        if (ec) row.abs_path = img_path;
        out.push_back(std::move(row));
    }
    return out;
}

void TrainingManager::write_all_manifest_rows_unlocked(const std::vector<ManifestRow>& rows) const {
    std::ostringstream oss;
    oss << "\xEF\xBB\xBF" << kManifestHeader << "\n";
    for (const auto& r : rows) {
        oss << csv_escape(r.sample_id) << ","
            << csv_escape(r.path) << ","
            << csv_escape(r.label) << ","
            << csv_escape(r.physical_tube_id) << ","
            << csv_escape(r.batch_id) << ","
            << csv_escape(r.video_group_id) << ","
            << csv_escape(r.pipe_color) << ","
            << csv_escape(r.box_xyxy) << ","
            << csv_escape(r.crop_box_xyxy) << ","
            << csv_escape(r.source_digest) << ","
            << csv_escape(r.captured_at_utc) << "\n";
    }
    const std::string data = oss.str();
    if (!write_file_bytes_atomic(manifest_path(), data.data(), data.size())) {
        throw std::runtime_error("Failed to write samples_manifest.csv atomically");
    }
}

void TrainingManager::append_manifest_row_unlocked(const ManifestRow& row) const {
    auto existing = read_manifest_rows_unlocked();
    existing.push_back(row);
    write_all_manifest_rows_unlocked(existing);
}

std::tuple<bool, bool, std::string> TrainingManager::try_unlink_in_dataset_unlocked(
    const std::filesystem::path& file_path
) const {
    const auto ds_root = dataset_dir();
    if (!is_path_within(ds_root, file_path)) {
        return {false, false, "file path outside dataset directory"};
    }
    std::error_code ec;
    const auto resolved = std::filesystem::weakly_canonical(file_path, ec);
    if (ec) {
        return {false, false, ec.message()};
    }
    if (!is_path_within(ds_root, resolved)) {
        return {false, false, "resolved file path outside dataset directory"};
    }

    if (DeleteFileW(resolved.c_str()) != 0) {
        return {true, true, ""};
    }
    const DWORD win_err = GetLastError();
    if (win_err == ERROR_FILE_NOT_FOUND || win_err == ERROR_PATH_NOT_FOUND) {
        return {true, false, ""};
    }
    return {false, false, "DeleteFileW win32 error " + std::to_string(win_err)};
}

json TrainingManager::empty_coco_doc() {
    json categories = json::array();
    for (std::size_t i = 0; i < kAllDatasetLabels.size(); ++i) {
        categories.push_back(json{
            {"id", static_cast<int>(i) + 1},
            {"name", kAllDatasetLabels[i]},
        });
    }
    return json{
        {"images", json::array()},
        {"annotations", json::array()},
        {"categories", std::move(categories)},
    };
}

std::pair<json, bool> TrainingManager::load_coco_doc_unlocked(const std::filesystem::path& coco_path) const {
    std::error_code ec;
    if (!std::filesystem::exists(coco_path, ec)) {
        if (ec) return {json{}, false};
        return {empty_coco_doc(), true};
    }
    if (!std::filesystem::is_regular_file(coco_path, ec)) {
        return {json{}, false};
    }
    auto maybe_doc = read_json_file(coco_path);
    if (!maybe_doc.has_value() || !maybe_doc->is_object()) {
        // Never overwrite an unreadable or corrupted COCO file on append/sync
        return {json{}, false};
    }
    json& doc = *maybe_doc;
    if (!doc.contains("images") || !doc["images"].is_array() ||
        !doc.contains("annotations") || !doc["annotations"].is_array()) {
        return {json{}, false};
    }
    if (!doc.contains("categories") || !doc["categories"].is_array() || doc["categories"].empty()) {
        doc["categories"] = empty_coco_doc()["categories"];
    }
    return {std::move(doc), true};
}

void TrainingManager::append_coco_entry(
    json& coco,
    int img_id,
    int ann_id,
    const std::string& sample_id,
    const std::string& rel_path,
    const std::string& label,
    const Box& crop_box_xyxy,
    int image_width,
    int image_height
) {
    const int width = std::max(1, image_width);
    const int height = std::max(1, image_height);
    const Box b = normalize_crop_box(crop_box_xyxy);
    const double x1 = std::clamp(b[0] * width, 0.0, static_cast<double>(width));
    const double y1 = std::clamp(b[1] * height, 0.0, static_cast<double>(height));
    const double x2 = std::clamp(b[2] * width, 0.0, static_cast<double>(width));
    const double y2 = std::clamp(b[3] * height, 0.0, static_cast<double>(height));
    const double bw = std::max(1.0, std::min(static_cast<double>(width) - x1, x2 - x1));
    const double bh = std::max(1.0, std::min(static_cast<double>(height) - y1, y2 - y1));

    coco["images"].push_back(json{
        {"id", img_id},
        {"file_name", rel_path},
        {"sample_id", sample_id},
        {"width", width},
        {"height", height},
    });
    coco["annotations"].push_back(json{
        {"id", ann_id},
        {"image_id", img_id},
        {"category_id", coco_category_id(label)},
        {"bbox", json::array({round_to(x1, 1), round_to(y1, 1), round_to(bw, 1), round_to(bh, 1)})},
        {"area", round_to(bw * bh, 1)},
        {"iscrowd", 0},
    });
}

bool TrainingManager::append_coco_annotations_unlocked(const std::vector<json>& entries) const {
    if (entries.empty()) return true;
    const auto cpath = coco_json_path();
    auto [coco, ok] = load_coco_doc_unlocked(cpath);
    if (!ok) return false;

    int next_img_id = 1;
    for (const auto& im : coco["images"]) {
        if (im.is_object() && im.contains("id") && im["id"].is_number_integer()) {
            next_img_id = std::max(next_img_id, im["id"].get<int>() + 1);
        }
    }
    int next_ann_id = 1;
    for (const auto& an : coco["annotations"]) {
        if (an.is_object() && an.contains("id") && an["id"].is_number_integer()) {
            next_ann_id = std::max(next_ann_id, an["id"].get<int>() + 1);
        }
    }

    for (const auto& entry : entries) {
        Box box{0.0, 0.0, 1.0, 1.0};
        if (entry.contains("crop_box_xyxy") && entry["crop_box_xyxy"].is_array() && entry["crop_box_xyxy"].size() == 4) {
            box = Box{
                entry["crop_box_xyxy"][0].get<double>(),
                entry["crop_box_xyxy"][1].get<double>(),
                entry["crop_box_xyxy"][2].get<double>(),
                entry["crop_box_xyxy"][3].get<double>()
            };
        }
        append_coco_entry(
            coco,
            next_img_id++,
            next_ann_id++,
            entry.value("sample_id", ""),
            entry.value("rel_path", ""),
            entry.value("label", "complete"),
            box,
            entry.value("image_width", kSavedSampleWidth),
            entry.value("image_height", kSavedSampleHeight)
        );
    }
    return write_json_atomic(cpath, coco);
}

void TrainingManager::sync_coco_delete_unlocked(const std::vector<std::string>& deleted_ids) const {
    if (deleted_ids.empty()) return;
    const auto cpath = coco_json_path();
    std::error_code ec;
    if (!std::filesystem::is_regular_file(cpath, ec)) return;

    auto [coco, ok] = load_coco_doc_unlocked(cpath);
    if (!ok) return;

    const std::unordered_set<std::string> del_set(deleted_ids.begin(), deleted_ids.end());
    std::unordered_set<int> removed_img_ids;

    json kept_images = json::array();
    for (const auto& im : coco["images"]) {
        if (im.is_object() && del_set.count(im.value("sample_id", "")) > 0) {
            if (im.contains("id") && im["id"].is_number_integer()) {
                removed_img_ids.insert(im["id"].get<int>());
            }
        } else {
            kept_images.push_back(im);
        }
    }
    if (removed_img_ids.empty()) return;

    json kept_anns = json::array();
    for (const auto& an : coco["annotations"]) {
        if (an.is_object() && an.contains("image_id") && an["image_id"].is_number_integer() &&
            removed_img_ids.count(an["image_id"].get<int>()) > 0) {
            continue;
        }
        kept_anns.push_back(an);
    }
    coco["images"] = std::move(kept_images);
    coco["annotations"] = std::move(kept_anns);
    write_json_atomic(cpath, coco);
}

void TrainingManager::sync_coco_update_unlocked(
    const std::string& sample_id,
    const std::string& new_rel_path,
    const std::string& new_label
) const {
    const auto cpath = coco_json_path();
    std::error_code ec;
    if (!std::filesystem::is_regular_file(cpath, ec)) return;

    auto [coco, ok] = load_coco_doc_unlocked(cpath);
    if (!ok) return;

    std::unordered_set<int> updated_img_ids;
    for (auto& im : coco["images"]) {
        if (im.is_object() && im.value("sample_id", "") == sample_id) {
            im["file_name"] = new_rel_path;
            if (im.contains("id") && im["id"].is_number_integer()) {
                updated_img_ids.insert(im["id"].get<int>());
            }
        }
    }
    if (updated_img_ids.empty()) return;

    const int cat_id = coco_category_id(new_label);
    for (auto& an : coco["annotations"]) {
        if (an.is_object() && an.contains("image_id") && an["image_id"].is_number_integer() &&
            updated_img_ids.count(an["image_id"].get<int>()) > 0) {
            an["category_id"] = cat_id;
        }
    }
    write_json_atomic(cpath, coco);
}

json TrainingManager::rebuild_coco_from_manifest() {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto rows = read_manifest_rows_unlocked();
    json coco = empty_coco_doc();
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const auto& r = rows[i];
        int img_w = kSavedSampleWidth;
        int img_h = kSavedSampleHeight;
        cv::Mat img = imread_unicode(r.abs_path, cv::IMREAD_COLOR);
        if (!img.empty()) {
            img_w = img.cols;
            img_h = img.rows;
        }
        auto maybe_box = parse_csv_box(r.crop_box_xyxy);
        if (!maybe_box.has_value() && r.sample_id.rfind("STD_", 0) == 0) {
            maybe_box = parse_csv_box(r.box_xyxy);
        }
        append_coco_entry(
            coco,
            static_cast<int>(i) + 1,
            static_cast<int>(i) + 1,
            r.sample_id,
            r.path,
            r.label.empty() ? "complete" : r.label,
            normalize_crop_box(maybe_box),
            img_w,
            img_h
        );
    }
    const auto cpath = coco_json_path();
    if (!write_json_atomic(cpath, coco)) {
        throw std::runtime_error("Failed to rebuild annotations_coco.json");
    }
    return json{
        {"rebuilt_annotations", coco["annotations"].size()},
        {"coco_path", path_to_utf8(cpath)},
    };
}

}  // namespace igbt

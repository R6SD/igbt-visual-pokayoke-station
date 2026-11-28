#include "igbt/training_manager.hpp"
#include "training_internal.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <unordered_set>

namespace igbt {

namespace {

using training_internal::compact_utc_timestamp;
using training_internal::format_box_csv;
using training_internal::is_ungrouped_tube;
using training_internal::is_valid_box_coords;
using training_internal::normalize_crop_box;
using training_internal::sanitize_identifier;
using training_internal::sha256_file_hex;
using training_internal::to_lower_copy;
using training_internal::to_upper_copy;
using training_internal::trim_copy;

constexpr std::size_t kMaxSampleUploadBytes = std::size_t{10} * 1024ULL * 1024ULL;
constexpr int kMaxDecodedDimension = 8192;
constexpr int64_t kMaxDecodedPixels = 33554432;

bool is_valid_dataset_label(const std::string& label) {
    return std::find(kAllDatasetLabels.begin(), kAllDatasetLabels.end(), label) != kAllDatasetLabels.end();
}

Box frame_box_to_crop_box(
    const std::optional<Box>& box_xyxy,
    const std::optional<Box>& crop_bounds_xyxy
) {
    if (!box_xyxy.has_value() || !is_valid_box_coords(*box_xyxy)) {
        return Box{0.0, 0.0, 1.0, 1.0};
    }
    const Box& b = *box_xyxy;
    const Box bounds = (crop_bounds_xyxy.has_value() && is_valid_box_coords(*crop_bounds_xyxy))
                           ? *crop_bounds_xyxy
                           : b;
    const double cw = bounds[2] - bounds[0];
    const double ch = bounds[3] - bounds[1];
    if (cw <= 0.0 || ch <= 0.0) {
        return Box{0.0, 0.0, 1.0, 1.0};
    }
    const double nx1 = std::clamp((b[0] - bounds[0]) / cw, 0.0, 1.0);
    const double ny1 = std::clamp((b[1] - bounds[1]) / ch, 0.0, 1.0);
    const double nx2 = std::clamp((b[2] - bounds[0]) / cw, 0.0, 1.0);
    const double ny2 = std::clamp((b[3] - bounds[1]) / ch, 0.0, 1.0);
    if (nx2 <= nx1 || ny2 <= ny1) {
        return Box{0.0, 0.0, 1.0, 1.0};
    }
    return Box{nx1, ny1, nx2, ny2};
}

}  // namespace

json TrainingManager::save_sample_image_impl(
    const cv::Mat& crop_bgr,
    const std::string& label,
    const std::string& pipe_color,
    const std::string& physical_tube_id,
    const std::string& batch_id,
    std::optional<Box> box_xyxy,
    const std::string& id_prefix,
    const std::string& box_fallback,
    const Box& coco_box_xyxy
) {
    const std::string clean_label = trim_copy(label);
    if (!is_valid_dataset_label(clean_label)) {
        throw std::invalid_argument("Unsupported sample label: " + clean_label);
    }
    const std::string clean_color = to_lower_copy(trim_copy(pipe_color));
    if (clean_color != "yellow" && clean_color != "blue") {
        throw std::invalid_argument("Unsupported pipe_color: " + clean_color);
    }
    if (crop_bgr.empty()) {
        throw std::invalid_argument("Empty ROI crop image");
    }

    const auto ds_dir = dataset_dir();
    const auto img_dir = ds_dir / path_from_utf8("images") / path_from_utf8(clean_label);
    std::error_code ec;
    std::filesystem::create_directories(img_dir, ec);

    const std::string short_lbl = to_upper_copy(clean_label.substr(0, std::min<std::size_t>(4, clean_label.size())));
    const std::string rand_suffix = to_upper_copy(random_token_hex(3)).substr(0, 5);
    const std::string sample_id = id_prefix + "_" + short_lbl + "_" + compact_utc_timestamp(false) + "_" + rand_suffix;
    const std::string rel_posix = "images/" + clean_label + "/" + sample_id + ".jpg";
    const auto abs_path = ds_dir / path_from_utf8(rel_posix);
    if (!is_path_within(ds_dir, abs_path)) {
        throw std::invalid_argument("Invalid resolved sample path");
    }

    cv::Mat resized;
    cv::resize(crop_bgr, resized, cv::Size(kSavedSampleWidth, kSavedSampleHeight), 0, 0, cv::INTER_CUBIC);
    if (!imwrite_unicode(abs_path, resized, 94)) {
        throw std::runtime_error("Failed to encode and write ROI sample JPEG");
    }
    const std::string sha = sha256_file_hex(abs_path);

    const std::string box_str = (box_xyxy.has_value() && is_valid_box_coords(*box_xyxy))
                                    ? format_box_csv(*box_xyxy)
                                    : box_fallback;
    const Box resolved_coco_box = normalize_crop_box(coco_box_xyxy);

    const std::string clean_tube = sanitize_identifier(physical_tube_id, 64);
    const std::string clean_batch = sanitize_identifier(batch_id, 64);

    ManifestRow row;
    row.sample_id = sample_id;
    row.path = rel_posix;
    row.label = clean_label;
    if (!clean_tube.empty() && !is_ungrouped_tube(clean_tube)) {
        row.physical_tube_id = clean_tube;
        row.batch_id = clean_batch.empty() ? kUngroupedBatchId : clean_batch;
        row.video_group_id = "VID_" + clean_tube;
    } else {
        row.physical_tube_id = kUngroupedTubeId;
        row.batch_id = clean_batch.empty() ? kUngroupedBatchId : clean_batch;
        row.video_group_id = kUngroupedVideoGroupId;
    }
    row.pipe_color = clean_color;
    row.box_xyxy = box_str;
    row.crop_box_xyxy = format_box_csv(resolved_coco_box);
    row.source_digest = "";
    row.captured_at_utc = utc_now_iso();
    row.abs_path = abs_path;
    row.image_sha256 = sha;

    bool coco_synced = false;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        append_manifest_row_unlocked(row);
        coco_synced = append_coco_annotations_unlocked({json{
            {"sample_id", row.sample_id},
            {"rel_path", row.path},
            {"label", row.label},
            {"crop_box_xyxy", json::array({resolved_coco_box[0], resolved_coco_box[1], resolved_coco_box[2], resolved_coco_box[3]})},
            {"image_width", resized.cols},
            {"image_height", resized.rows},
        }});
    }

    return json{
        {"sample_id", row.sample_id},
        {"path", row.path},
        {"label", row.label},
        {"physical_tube_id", row.physical_tube_id},
        {"batch_id", row.batch_id},
        {"video_group_id", row.video_group_id},
        {"pipe_color", row.pipe_color},
        {"box_xyxy", row.box_xyxy},
        {"crop_box_xyxy", row.crop_box_xyxy},
        {"source_digest", row.source_digest},
        {"captured_at_utc", row.captured_at_utc},
        {"sha256", sha},
        {"coco_synced", coco_synced},
        {"image_url", "/api/dataset/sample/" + row.sample_id + "/image"},
    };
}

json TrainingManager::capture_sample(
    const cv::Mat& frame_bgr,
    const cv::Mat& crop_bgr,
    const std::string& label,
    const std::string& pipe_color,
    const std::string& tube_id,
    const std::string& batch_id,
    std::optional<Box> frame_box,
    std::optional<Box> crop_bounds_xyxy
) {
    cv::Mat effective_crop = crop_bgr;
    if (effective_crop.empty() && !frame_bgr.empty()) {
        if (frame_box.has_value() && is_valid_box_coords(*frame_box)) {
            const Box& b = *frame_box;
            const int x1 = std::clamp(static_cast<int>(std::floor(b[0] * frame_bgr.cols)), 0, frame_bgr.cols - 1);
            const int y1 = std::clamp(static_cast<int>(std::floor(b[1] * frame_bgr.rows)), 0, frame_bgr.rows - 1);
            const int x2 = std::clamp(static_cast<int>(std::ceil(b[2] * frame_bgr.cols)), x1 + 1, frame_bgr.cols);
            const int y2 = std::clamp(static_cast<int>(std::ceil(b[3] * frame_bgr.rows)), y1 + 1, frame_bgr.rows);
            effective_crop = frame_bgr(cv::Rect(x1, y1, x2 - x1, y2 - y1)).clone();
        } else {
            effective_crop = frame_bgr;
        }
    }
    const Box coco_crop_box = frame_box_to_crop_box(frame_box, crop_bounds_xyxy);
    return save_sample_image_impl(
        effective_crop,
        label,
        pipe_color,
        tube_id,
        batch_id,
        frame_box,
        "SMP",
        "auto_tracked",
        coco_crop_box
    );
}

json TrainingManager::capture_sample(
    const cv::Mat& crop_bgr,
    const std::string& label,
    const std::string& pipe_color,
    const std::string& tube_id,
    const std::string& batch_id,
    std::optional<Box> frame_box
) {
    return capture_sample(cv::Mat{}, crop_bgr, label, pipe_color, tube_id, batch_id, frame_box, std::nullopt);
}

json TrainingManager::upload_sample_bytes(
    const std::vector<uint8_t>& image_bytes,
    const std::string& label,
    const std::string& pipe_color,
    const std::string& tube_id,
    const std::string& batch_id
) {
    if (!is_valid_dataset_label(trim_copy(label))) {
        throw std::invalid_argument("Unsupported sample label: " + label);
    }
    const std::string clean_color = to_lower_copy(trim_copy(pipe_color));
    if (clean_color != "yellow" && clean_color != "blue") {
        throw std::invalid_argument("Unsupported pipe_color: " + pipe_color);
    }
    if (image_bytes.empty()) {
        throw std::invalid_argument("Empty uploaded image bytes");
    }
    if (image_bytes.size() > kMaxSampleUploadBytes) {
        throw std::invalid_argument("Sample image exceeds maximum size limit");
    }

    const bool is_jpeg = image_bytes.size() >= 4 &&
                         image_bytes[0] == 0xFF && image_bytes[1] == 0xD8;
    const bool is_png = image_bytes.size() >= 8 &&
                        image_bytes[0] == 0x89 && image_bytes[1] == 'P' &&
                        image_bytes[2] == 'N' && image_bytes[3] == 'G' &&
                        image_bytes[4] == 0x0D && image_bytes[5] == 0x0A &&
                        image_bytes[6] == 0x1A && image_bytes[7] == 0x0A;
    if (!is_jpeg && !is_png) {
        throw std::invalid_argument("ONLY_VALID_JPEG_OR_PNG_BYTES_ACCEPTED");
    }

    cv::Mat decoded = cv::imdecode(image_bytes, cv::IMREAD_COLOR);
    if (decoded.empty() || decoded.cols < 1 || decoded.rows < 1 ||
        decoded.cols > kMaxDecodedDimension || decoded.rows > kMaxDecodedDimension ||
        static_cast<int64_t>(decoded.cols) * static_cast<int64_t>(decoded.rows) > kMaxDecodedPixels) {
        throw std::invalid_argument("Invalid, corrupted, or out-of-bounds JPEG/PNG image");
    }

    const Box full_box{0.0, 0.0, 1.0, 1.0};
    return save_sample_image_impl(
        decoded,
        label,
        clean_color,
        tube_id,
        batch_id,
        full_box,
        "UPL",
        "uploaded_image",
        full_box
    );
}

json TrainingManager::upload_sample_bytes(
    const std::string& image_bytes,
    const std::string& label,
    const std::string& pipe_color,
    const std::string& tube_id,
    const std::string& batch_id
) {
    const std::vector<uint8_t> vec(
        reinterpret_cast<const uint8_t*>(image_bytes.data()),
        reinterpret_cast<const uint8_t*>(image_bytes.data()) + image_bytes.size()
    );
    return upload_sample_bytes(vec, label, pipe_color, tube_id, batch_id);
}

json TrainingManager::list_samples(
    const std::string& label_filter,
    const std::string& search_query,
    int limit
) const {
    const std::string clean_label = trim_copy(label_filter);
    if (!clean_label.empty() && clean_label != "all" && !is_valid_dataset_label(clean_label)) {
        throw std::invalid_argument("Unsupported sample label filter: " + clean_label);
    }
    const std::string clean_query = to_lower_copy(trim_copy(search_query));
    const int clamped_limit = std::clamp(limit, 1, 2000);

    std::vector<ManifestRow> rows;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        rows = read_manifest_rows_unlocked();
    }

    json results = json::array();
    for (auto it = rows.rbegin(); it != rows.rend(); ++it) {
        if (!clean_label.empty() && clean_label != "all" && it->label != clean_label) {
            continue;
        }
        if (!clean_query.empty()) {
            const std::string haystack = to_lower_copy(
                it->sample_id + " " + it->label + " " + it->physical_tube_id + " " +
                it->batch_id + " " + it->pipe_color
            );
            if (haystack.find(clean_query) == std::string::npos) {
                continue;
            }
        }
        results.push_back(json{
            {"sample_id", it->sample_id},
            {"label", it->label},
            {"physical_tube_id", it->physical_tube_id},
            {"batch_id", it->batch_id},
            {"pipe_color", it->pipe_color.empty() ? "yellow" : it->pipe_color},
            {"box_xyxy", it->box_xyxy.empty() ? "auto_tracked" : it->box_xyxy},
            {"captured_at_utc", it->captured_at_utc},
            {"image_url", "/api/dataset/sample/" + it->sample_id + "/image"},
        });
        if (static_cast<int>(results.size()) >= clamped_limit) {
            break;
        }
    }
    return results;
}

std::optional<std::filesystem::path> TrainingManager::get_sample_image_path(const std::string& sample_id) const {
    const std::string clean_id = trim_copy(sample_id);
    if (clean_id.empty()) return std::nullopt;

    std::lock_guard<std::mutex> lock(mutex_);
    const auto ds_root = dataset_dir();
    const auto rows = read_manifest_rows_unlocked();
    for (const auto& r : rows) {
        if (r.sample_id == clean_id) {
            std::error_code ec;
            if (is_path_within(ds_root, r.abs_path) && std::filesystem::is_regular_file(r.abs_path, ec)) {
                return r.abs_path;
            }
        }
    }
    return std::nullopt;
}

json TrainingManager::update_sample_annotation(
    const std::string& sample_id,
    const std::optional<std::string>& new_label,
    const std::optional<std::string>& new_tube_id,
    const std::optional<std::string>& new_batch_id,
    const std::optional<std::string>& new_pipe_color
) {
    const std::string clean_id = trim_copy(sample_id);
    if (clean_id.empty()) {
        throw std::out_of_range("Sample not found");
    }

    std::optional<std::string> validated_label;
    if (new_label.has_value() && !trim_copy(*new_label).empty()) {
        const std::string lbl = trim_copy(*new_label);
        if (!is_valid_dataset_label(lbl)) {
            throw std::invalid_argument("Unsupported label: " + lbl);
        }
        validated_label = lbl;
    }

    std::optional<std::string> validated_color;
    if (new_pipe_color.has_value() && !trim_copy(*new_pipe_color).empty()) {
        const std::string col = to_lower_copy(trim_copy(*new_pipe_color));
        if (col != "yellow" && col != "blue") {
            throw std::invalid_argument("Unsupported pipe_color: " + col);
        }
        validated_color = col;
    }

    std::lock_guard<std::mutex> lock(mutex_);
    auto rows = read_manifest_rows_unlocked();
    ManifestRow* found = nullptr;
    bool label_changed = false;
    const auto ds_root = dataset_dir();

    for (auto& r : rows) {
        if (r.sample_id == clean_id) {
            if (validated_label.has_value() && *validated_label != r.label) {
                const auto new_dir = ds_root / path_from_utf8("images") / path_from_utf8(*validated_label);
                std::error_code ec;
                std::filesystem::create_directories(new_dir, ec);
                const std::string filename_utf8 = path_to_utf8(r.abs_path.filename());
                const std::string new_rel = "images/" + *validated_label + "/" + filename_utf8;
                const auto new_abs = ds_root / path_from_utf8(new_rel);

                if (is_path_within(ds_root, r.abs_path) && is_path_within(ds_root, new_abs) &&
                    std::filesystem::is_regular_file(r.abs_path, ec) && r.abs_path != new_abs) {
                    std::filesystem::rename(r.abs_path, new_abs, ec);
                    if (ec) {
                        std::filesystem::copy_file(r.abs_path, new_abs, std::filesystem::copy_options::overwrite_existing, ec);
                        if (ec) {
                            throw std::runtime_error("Failed to relocate relabeled sample image");
                        }
                        std::error_code rm_ec;
                        std::filesystem::remove(r.abs_path, rm_ec);
                    }
                    r.abs_path = new_abs;
                }
                r.label = *validated_label;
                r.path = new_rel;
                label_changed = true;
            }
            if (new_tube_id.has_value() && !trim_copy(*new_tube_id).empty()) {
                const std::string cleaned_tube = sanitize_identifier(*new_tube_id, 64);
                if (cleaned_tube.empty() || is_ungrouped_tube(cleaned_tube)) {
                    r.physical_tube_id = kUngroupedTubeId;
                    r.video_group_id = kUngroupedVideoGroupId;
                } else {
                    r.physical_tube_id = cleaned_tube;
                    r.video_group_id = "VID_" + cleaned_tube;
                }
            }
            if (new_batch_id.has_value() && !trim_copy(*new_batch_id).empty()) {
                const std::string cleaned_batch = sanitize_identifier(*new_batch_id, 64);
                if (!cleaned_batch.empty()) {
                    r.batch_id = cleaned_batch;
                }
            }
            if (validated_color.has_value()) {
                r.pipe_color = *validated_color;
            }
            found = &r;
            break;
        }
    }

    if (found == nullptr) {
        throw std::out_of_range("Sample not found: " + clean_id);
    }

    const ManifestRow updated = *found;
    write_all_manifest_rows_unlocked(rows);
    if (label_changed) {
        sync_coco_update_unlocked(updated.sample_id, updated.path, updated.label);
    }

    return json{
        {"sample_id", updated.sample_id},
        {"path", updated.path},
        {"label", updated.label},
        {"physical_tube_id", updated.physical_tube_id},
        {"batch_id", updated.batch_id},
        {"video_group_id", updated.video_group_id},
        {"pipe_color", updated.pipe_color},
        {"box_xyxy", updated.box_xyxy},
        {"crop_box_xyxy", updated.crop_box_xyxy},
        {"source_digest", updated.source_digest},
        {"captured_at_utc", updated.captured_at_utc},
        {"image_url", "/api/dataset/sample/" + updated.sample_id + "/image"},
    };
}

json TrainingManager::delete_sample(const std::string& sample_id) {
    const std::string clean_id = trim_copy(sample_id);
    if (clean_id.empty()) {
        throw std::out_of_range("Sample not found");
    }

    std::lock_guard<std::mutex> lock(mutex_);
    const auto rows = read_manifest_rows_unlocked();
    std::vector<ManifestRow> kept;
    kept.reserve(rows.size());
    std::optional<ManifestRow> target;

    for (const auto& r : rows) {
        if (r.sample_id == clean_id) {
            target = r;
        } else {
            kept.push_back(r);
        }
    }
    if (!target.has_value()) {
        throw std::out_of_range("Sample not found: " + clean_id);
    }

    // Unlink image file BEFORE removing manifest row; retain row if non-ENOENT unlink fails
    auto [can_remove, unlinked, err] = try_unlink_in_dataset_unlocked(target->abs_path);
    if (!can_remove) {
        throw std::runtime_error("Failed to delete sample file for " + clean_id + ": " + err);
    }

    write_all_manifest_rows_unlocked(kept);
    sync_coco_delete_unlocked({clean_id});

    return json{
        {"deleted", clean_id},
        {"deleted_file", unlinked},
        {"remaining_samples", kept.size()},
    };
}

json TrainingManager::batch_delete_samples(
    const std::vector<std::string>& sample_ids,
    const std::string& label_filter
) {
    std::unordered_set<std::string> id_set;
    for (const auto& s : sample_ids) {
        const std::string cleaned = trim_copy(s);
        if (!cleaned.empty()) {
            id_set.insert(cleaned);
        }
    }
    const std::string clean_label = trim_copy(label_filter);
    if (!clean_label.empty() && !is_valid_dataset_label(clean_label)) {
        throw std::invalid_argument("Unsupported label: " + clean_label);
    }
    if (id_set.empty() && clean_label.empty()) {
        throw std::invalid_argument("Must specify sample_ids or label to batch delete");
    }

    std::lock_guard<std::mutex> lock(mutex_);
    const auto rows = read_manifest_rows_unlocked();
    std::vector<ManifestRow> kept;
    std::vector<std::string> removed_ids;
    json failed_deletions = json::array();
    int deleted_files = 0;

    for (const auto& r : rows) {
        bool should_remove = false;
        if (!id_set.empty() && !clean_label.empty()) {
            should_remove = (id_set.count(r.sample_id) > 0) && (r.label == clean_label);
        } else if (!id_set.empty()) {
            should_remove = (id_set.count(r.sample_id) > 0);
        } else {
            should_remove = (r.label == clean_label);
        }

        if (should_remove) {
            auto [can_remove, unlinked, err] = try_unlink_in_dataset_unlocked(r.abs_path);
            if (can_remove) {
                removed_ids.push_back(r.sample_id);
                if (unlinked) ++deleted_files;
            } else {
                kept.push_back(r);
                failed_deletions.push_back(json{
                    {"sample_id", r.sample_id},
                    {"path", r.path},
                    {"error", err.empty() ? "unlink failed" : err},
                });
            }
        } else {
            kept.push_back(r);
        }
    }

    write_all_manifest_rows_unlocked(kept);
    if (!removed_ids.empty()) {
        sync_coco_delete_unlocked(removed_ids);
    }

    return json{
        {"deleted_count", removed_ids.size()},
        {"deleted_sample_ids", removed_ids},
        {"deleted_files", deleted_files},
        {"failed_count", failed_deletions.size()},
        {"failed_deletions", failed_deletions},
        {"remaining_samples", kept.size()},
    };
}

json TrainingManager::clear_dataset() {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto rows = read_manifest_rows_unlocked();
    std::vector<ManifestRow> kept;
    std::vector<std::string> removed_ids;
    json failed_deletions = json::array();
    int deleted_files = 0;

    for (const auto& r : rows) {
        auto [can_remove, unlinked, err] = try_unlink_in_dataset_unlocked(r.abs_path);
        if (can_remove) {
            removed_ids.push_back(r.sample_id);
            if (unlinked) ++deleted_files;
        } else {
            kept.push_back(r);
            failed_deletions.push_back(json{
                {"sample_id", r.sample_id},
                {"path", r.path},
                {"error", err.empty() ? "unlink failed" : err},
            });
        }
    }

    write_all_manifest_rows_unlocked(kept);
    const auto cpath = coco_json_path();
    if (kept.empty()) {
        if (DeleteFileW(cpath.c_str()) == 0) {
            const DWORD win_err = GetLastError();
            if (win_err != ERROR_FILE_NOT_FOUND && win_err != ERROR_PATH_NOT_FOUND) {
                failed_deletions.push_back(json{
                    {"sample_id", ""},
                    {"path", "annotations_coco.json"},
                    {"error", "DeleteFileW win32 error " + std::to_string(win_err)},
                });
            }
        }
    } else if (!removed_ids.empty()) {
        sync_coco_delete_unlocked(removed_ids);
    }

    json sum = build_dataset_summary_unlocked(kept);
    sum["cleared"] = failed_deletions.empty();
    sum["deleted_count"] = removed_ids.size();
    sum["deleted_files"] = deleted_files;
    sum["failed_count"] = failed_deletions.size();
    sum["failed_deletions"] = failed_deletions;
    return sum;
}

}  // namespace igbt

#include "igbt/training_manager.hpp"
#include "training_internal.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <random>
#include <set>
#include <sstream>

namespace igbt {

namespace {

using training_internal::coco_category_id;
using training_internal::format_box_csv;
using training_internal::is_ungrouped_tube;
using training_internal::round_to;
using training_internal::to_upper_copy;

std::pair<cv::Mat, Box> synthesize_roi_sample_with_box(
    const cv::Mat* base_bgr,
    const std::string& label,
    const std::string& pipe_color,
    int variant_idx,
    std::mt19937& rng
) {
    const int h = kSavedSampleHeight;
    const int w = kSavedSampleWidth;
    cv::Mat canvas(h, w, CV_8UC3);

    auto rand_int = [&rng](int lo, int hi) -> int {
        std::uniform_int_distribution<int> dist(lo, hi);
        return dist(rng);
    };

    cv::Scalar bg_color;
    if (pipe_color == "blue") {
        bg_color = cv::Scalar(
            175 + rand_int(-12, 12),
            105 + rand_int(-10, 10),
            35 + rand_int(-8, 8)
        );
    } else {
        bg_color = cv::Scalar(
            42 + rand_int(-10, 10),
            178 + rand_int(-12, 12),
            215 + rand_int(-12, 12)
        );
    }
    canvas.setTo(bg_color);

    if (base_bgr != nullptr && !base_bgr->empty()) {
        cv::Mat resized_base;
        cv::resize(*base_bgr, resized_base, cv::Size(w, h), 0, 0, cv::INTER_AREA);
        if (resized_base.channels() == 3) {
            cv::addWeighted(canvas, 0.55, resized_base, 0.45, 0.0, canvas);
        }
    }

    const int y_top = 18 + rand_int(-3, 3);
    const int y_bot = h - 18 + rand_int(-3, 3);
    cv::line(canvas, cv::Point(0, y_top), cv::Point(w, y_top), cv::Scalar(235, 240, 245), 2, cv::LINE_AA);
    cv::line(canvas, cv::Point(0, y_bot), cv::Point(w, y_bot), cv::Scalar(90, 95, 100), 2, cv::LINE_AA);

    const int lx1 = 34 + rand_int(-8, 8);
    const int ly1 = 28 + rand_int(-6, 6);
    const int lx2 = w - 34 + rand_int(-8, 8);
    const int ly2 = h - 28 + rand_int(-6, 6);

    const Box box_norm{
        round_to(static_cast<double>(lx1) / w, 4),
        round_to(static_cast<double>(ly1) / h, 4),
        round_to(static_cast<double>(lx2) / w, 4),
        round_to(static_cast<double>(ly2) / h, 4)
    };

    if (label == "complete") {
        cv::rectangle(canvas, cv::Point(lx1, ly1), cv::Point(lx2, ly2), cv::Scalar(242, 244, 246), cv::FILLED);
        cv::rectangle(canvas, cv::Point(lx1, ly1), cv::Point(lx2, ly2), cv::Scalar(180, 185, 190), 1);
        const int step = 9 + (variant_idx % 3);
        for (int bx = lx1 + 14; bx < lx2 - 16; bx += step) {
            const int bh = 22 + ((bx + variant_idx) % 14);
            cv::line(canvas, cv::Point(bx, ly1 + 18), cv::Point(bx, ly1 + 18 + bh), cv::Scalar(45, 50, 58), 2);
        }
        cv::line(canvas, cv::Point(lx1 + 14, ly2 - 18), cv::Point(lx2 - 18, ly2 - 18), cv::Scalar(70, 75, 85), 2);
    } else if (label == "crossed_out") {
        cv::rectangle(canvas, cv::Point(lx1, ly1), cv::Point(lx2, ly2), cv::Scalar(236, 238, 240), cv::FILLED);
        for (int bx = lx1 + 16; bx < lx2 - 16; bx += 11) {
            cv::line(canvas, cv::Point(bx, ly1 + 20), cv::Point(bx, ly1 + 42), cv::Scalar(65, 70, 78), 2);
        }
        const int thickness = 7 + (variant_idx % 4);
        cv::line(canvas, cv::Point(lx1 + 6, ly1 + 8), cv::Point(lx2 - 6, ly2 - 8),
                 cv::Scalar(18, 20, 24), thickness, cv::LINE_AA);
        cv::line(canvas, cv::Point(lx1 + 8, ly2 - 10), cv::Point(lx2 - 8, ly1 + 10),
                 cv::Scalar(22, 24, 28), thickness - 1, cv::LINE_AA);
    } else if (label == "covered") {
        cv::rectangle(canvas, cv::Point(lx1, ly1), cv::Point(lx2, ly2), cv::Scalar(235, 235, 235), cv::FILLED);
        const int tx1 = lx1 - 6 + rand_int(-3, 3);
        const int ty1 = ly1 - 4 + rand_int(-3, 3);
        const int tx2 = lx2 + 6 + rand_int(-3, 3);
        const int ty2 = ly2 + 4 + rand_int(-3, 3);
        const cv::Scalar tape_color = (variant_idx % 2 == 0) ? cv::Scalar(38, 72, 165) : cv::Scalar(48, 52, 58);
        cv::rectangle(canvas, cv::Point(tx1, ty1), cv::Point(tx2, ty2), tape_color, cv::FILLED);
    } else if (label == "absent") {
        for (int rx = lx1 + 15; rx < lx2 - 15; rx += 18) {
            cv::circle(canvas, cv::Point(rx, (ly1 + ly2) / 2), 4, bg_color, cv::FILLED);
        }
    } else {
        cv::rectangle(canvas, cv::Point(lx1, ly1), cv::Point(lx2, ly2), cv::Scalar(250, 252, 255), cv::FILLED);
        cv::circle(canvas, cv::Point(w / 2 + rand_int(-15, 15), h / 2), 48, cv::Scalar(255, 255, 255), cv::FILLED);
        cv::GaussianBlur(canvas, canvas, cv::Size(15, 15), 5.0);
    }

    // Add sensor grain so every generated sample has distinct SHA-256 and realistic noise
    std::mt19937 noise_rng(static_cast<uint32_t>(2026 + variant_idx * 97 + coco_category_id(label) * 13));
    std::normal_distribution<float> gauss(0.0f, 4.5f);
    for (int y = 0; y < canvas.rows; ++y) {
        auto* row_ptr = canvas.ptr<cv::Vec3b>(y);
        for (int x = 0; x < canvas.cols; ++x) {
            for (int c = 0; c < 3; ++c) {
                const float v = static_cast<float>(row_ptr[x][c]) + gauss(noise_rng);
                row_ptr[x][c] = static_cast<uint8_t>(std::clamp(std::lround(v), 0L, 255L));
            }
        }
    }

    return {canvas, box_norm};
}

}  // namespace

json TrainingManager::bootstrap_standard_dataset(std::optional<cv::Mat> live_crop) {
    struct GroupSpec {
        const char* tube_id;
        const char* batch_id;
        const char* vid_id;
        const char* pipe_color;
    };
    static constexpr std::array<GroupSpec, 4> kGroups = {{
        {"TUBE_G01", "BATCH_2026_01", "VID_G01", "yellow"},
        {"TUBE_G02", "BATCH_2026_02", "VID_G02", "blue"},
        {"TUBE_G03", "BATCH_2026_03", "VID_G03", "yellow"},
        {"TUBE_G04", "BATCH_2026_04", "VID_G04", "blue"},
    }};

    cv::Mat clean_live_crop;
    std::string live_digest;
    if (live_crop.has_value() && !live_crop->empty()) {
        clean_live_crop = live_crop->isContinuous() ? *live_crop : live_crop->clone();
        live_digest = sha256_hex(clean_live_crop.data, clean_live_crop.total() * clean_live_crop.elemSize());
    }

    // Determine target slot for live_crop strictly confined to ONE group (default TUBE_G01 = index 0)
    int assigned_live_slot = -1;
    if (!clean_live_crop.empty()) {
        std::lock_guard<std::mutex> lock(mutex_);
        const auto existing_rows = read_manifest_rows_unlocked();
        std::set<std::string> prior_groups;
        for (const auto& r : existing_rows) {
            if (!r.source_digest.empty() && r.source_digest == live_digest && !is_ungrouped_tube(r.physical_tube_id)) {
                prior_groups.insert(r.physical_tube_id);
            }
        }
        if (prior_groups.empty()) {
            assigned_live_slot = 0;  // Strictly confine live_crop to TUBE_G01!
        } else if (prior_groups.size() == 1) {
            const std::string& pinned = *prior_groups.begin();
            for (int idx = 0; idx < static_cast<int>(kGroups.size()); ++idx) {
                if (pinned == kGroups[static_cast<std::size_t>(idx)].tube_id) {
                    assigned_live_slot = idx;
                    break;
                }
            }
        }
    }

    std::mt19937 rng(202611);
    const auto ds_dir = dataset_dir();
    std::vector<ManifestRow> pending_rows;
    std::vector<json> pending_coco;
    std::vector<std::string> live_crop_groups;
    int created = 0;

    for (int g_idx = 0; g_idx < static_cast<int>(kGroups.size()); ++g_idx) {
        const auto& grp = kGroups[static_cast<std::size_t>(g_idx)];
        const bool use_live = (g_idx == assigned_live_slot && !clean_live_crop.empty());
        if (use_live) {
            live_crop_groups.emplace_back(grp.tube_id);
        }
        const cv::Mat* group_base = use_live ? &clean_live_crop : nullptr;
        const std::string group_digest = use_live ? live_digest : "";

        for (const auto& label : kLabelClasses) {
            const auto img_dir = ds_dir / path_from_utf8("images") / path_from_utf8(label);
            std::error_code ec;
            std::filesystem::create_directories(img_dir, ec);

            for (int k = 0; k < 3; ++k) {
                const int variant = g_idx * 10 + k;
                auto [img, box_norm] = synthesize_roi_sample_with_box(group_base, label, grp.pipe_color, variant, rng);
                const std::string short_lbl = to_upper_copy(label.substr(0, 4));
                const std::string suffix = to_upper_copy(random_token_hex(2));
                std::ostringstream sid_oss;
                sid_oss << "STD_" << grp.tube_id << "_" << short_lbl << "_"
                        << std::setw(2) << std::setfill('0') << (k + 1) << "_" << suffix;
                const std::string sample_id = sid_oss.str();
                const std::string rel_posix = "images/" + label + "/" + sample_id + ".jpg";
                const auto abs_path = ds_dir / path_from_utf8(rel_posix);

                if (imwrite_unicode(abs_path, img, 93)) {
                    const std::string box_csv = format_box_csv(box_norm);
                    ManifestRow row;
                    row.sample_id = sample_id;
                    row.path = rel_posix;
                    row.label = label;
                    row.physical_tube_id = grp.tube_id;
                    row.batch_id = grp.batch_id;
                    row.video_group_id = grp.vid_id;
                    row.pipe_color = grp.pipe_color;
                    row.box_xyxy = box_csv;
                    row.crop_box_xyxy = box_csv;
                    row.source_digest = group_digest;
                    row.captured_at_utc = utc_now_iso();
                    row.abs_path = abs_path;
                    pending_rows.push_back(std::move(row));

                    pending_coco.push_back(json{
                        {"sample_id", sample_id},
                        {"rel_path", rel_posix},
                        {"label", label},
                        {"crop_box_xyxy", json::array({box_norm[0], box_norm[1], box_norm[2], box_norm[3]})},
                        {"image_width", img.cols},
                        {"image_height", img.rows},
                    });
                    ++created;
                }
            }
        }
    }

    // Isolated synthetic challenge samples (no live source crop blended)
    {
        const auto chal_dir = ds_dir / path_from_utf8("images") / path_from_utf8(kChallengeLabel);
        std::error_code ec;
        std::filesystem::create_directories(chal_dir, ec);
        for (int k = 0; k < 4; ++k) {
            auto [img, box_norm] = synthesize_roi_sample_with_box(nullptr, kChallengeLabel, "yellow", 90 + k, rng);
            const std::string suffix = to_upper_copy(random_token_hex(2));
            std::ostringstream sid_oss, idx_oss;
            idx_oss << std::setw(2) << std::setfill('0') << (k + 1);
            sid_oss << "STD_CHAL_" << idx_oss.str() << "_" << suffix;
            const std::string sample_id = sid_oss.str();
            const std::string rel_posix = std::string("images/") + kChallengeLabel + "/" + sample_id + ".jpg";
            const auto abs_path = ds_dir / path_from_utf8(rel_posix);

            if (imwrite_unicode(abs_path, img, 93)) {
                const std::string box_csv = format_box_csv(box_norm);
                ManifestRow row;
                row.sample_id = sample_id;
                row.path = rel_posix;
                row.label = kChallengeLabel;
                row.physical_tube_id = "TUBE_CHAL_ISO_" + idx_oss.str();
                row.batch_id = "BATCH_CHAL_ISO_" + idx_oss.str();
                row.video_group_id = "VID_CHAL_ISO_" + idx_oss.str();
                row.pipe_color = "yellow";
                row.box_xyxy = box_csv;
                row.crop_box_xyxy = box_csv;
                row.source_digest = "";
                row.captured_at_utc = utc_now_iso();
                row.abs_path = abs_path;
                pending_rows.push_back(std::move(row));

                pending_coco.push_back(json{
                    {"sample_id", sample_id},
                    {"rel_path", rel_posix},
                    {"label", kChallengeLabel},
                    {"crop_box_xyxy", json::array({box_norm[0], box_norm[1], box_norm[2], box_norm[3]})},
                    {"image_width", img.cols},
                    {"image_height", img.rows},
                });
                ++created;
            }
        }
    }

    bool coco_synced = false;
    json sum;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        auto all_rows = read_manifest_rows_unlocked();
        all_rows.insert(all_rows.end(), pending_rows.begin(), pending_rows.end());
        write_all_manifest_rows_unlocked(all_rows);
        coco_synced = append_coco_annotations_unlocked(pending_coco);
        sum = build_dataset_summary_unlocked(all_rows);
    }

    sum["bootstrapped_count"] = created;
    sum["coco_synced"] = coco_synced;
    sum["is_synthetic_bootstrap"] = true;
    sum["dataset_origin"] = "synthetic_smoke_test";
    sum["live_crop_groups"] = live_crop_groups;
    return sum;
}

}  // namespace igbt

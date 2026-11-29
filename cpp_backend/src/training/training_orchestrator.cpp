#include "igbt/training_manager.hpp"
#include "training_internal.hpp"

#include <algorithm>
#include <iomanip>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <unordered_set>

namespace igbt {

namespace training_internal {

struct ResumeCandidateInfo {
    std::string version;
    std::filesystem::path xml_path;
    std::vector<std::string> seen_groups;
    std::vector<std::string> seen_samples;
    std::vector<std::string> seen_images;
    std::vector<std::string> seen_sources;
};

std::vector<ResumeCandidateInfo> collect_resume_candidates(
    const std::filesystem::path& runs_root,
    const std::filesystem::path& exclude_run_dir,
    std::vector<std::string>& rejections
) {
    std::error_code ec;
    struct XmlCandidate {
        std::filesystem::file_time_type mtime;
        std::filesystem::path xml_path;
    };
    std::vector<XmlCandidate> prev_xmls;
    if (std::filesystem::is_directory(runs_root, ec)) {
        for (const auto& entry : std::filesystem::directory_iterator(runs_root, ec)) {
            std::error_code d_ec;
            if (!entry.is_directory(d_ec) || entry.path() == exclude_run_dir) continue;
            const auto candidate = entry.path() / L"label_classifier.xml";
            if (std::filesystem::is_regular_file(candidate, d_ec)) {
                const auto mt = std::filesystem::last_write_time(candidate, d_ec);
                if (!d_ec) prev_xmls.push_back({mt, candidate});
            }
        }
    }
    std::sort(prev_xmls.begin(), prev_xmls.end(), [](const XmlCandidate& a, const XmlCandidate& b) {
        return a.mtime > b.mtime;
    });

    std::vector<ResumeCandidateInfo> out;
    for (const auto& cand : prev_xmls) {
        const std::string cand_ver = path_to_utf8(cand.xml_path.parent_path().filename());
        const auto meta_opt = read_json_file(cand.xml_path.parent_path() / L"metrics.json");
        if (!meta_opt.has_value() || !meta_opt->is_object()) {
            rejections.push_back(cand_ver + "(缺少历史训练溯源)");
            continue;
        }
        const json& meta = *meta_opt;
        ResumeCandidateInfo info;
        info.version = cand_ver;
        info.xml_path = cand.xml_path;
        info.seen_groups = extract_json_str_set(meta, {"seen_groups", "train_groups"}, true, false);
        info.seen_samples = extract_json_str_set(meta, {"seen_sample_ids", "train_sample_ids"}, false, false);
        info.seen_images = extract_json_str_set(meta, {"seen_image_digests", "train_image_digests"}, false, true);
        info.seen_sources = extract_json_str_set(meta, {"seen_source_digests", "train_source_digests"}, false, true);

        if (info.seen_groups.empty() && info.seen_samples.empty() && info.seen_images.empty()) {
            rejections.push_back(cand_ver + "(缺少历史训练分组溯源)");
            continue;
        }
        out.push_back(std::move(info));
    }
    return out;
}

std::string build_incremental_holdout_error(const std::vector<std::string>& rejections) {
    std::string joined;
    for (std::size_t i = 0; i < rejections.size(); ++i) {
        if (i > 0) joined += "；";
        joined += rejections[i];
    }
    if (joined.empty()) {
        return "无法在不泄漏验证/测试留出集的前提下继续增量微调：缺少未训练过的独立料管组（需 ≥2 组新料管），请关闭增量微调从零训练";
    }
    return "无法在不泄漏验证/测试留出集的前提下继续增量微调：缺少未训练过的独立料管组（需 ≥2 组新料管），请关闭增量微调从零训练（" +
           joined + "）";
}

}  // namespace training_internal

namespace {

using training_internal::is_ungrouped_tube;
using training_internal::label_class_index;
using training_internal::read_json_file;
using training_internal::round_to;
using training_internal::sanitize_identifier;
using training_internal::sha256_file_hex;
using training_internal::to_lower_copy;
using training_internal::to_upper_copy;
using training_internal::trim_copy;
using training_internal::compact_utc_timestamp;

std::pair<int, uint64_t> compute_dir_usage(const std::filesystem::path& dir) {
    std::error_code ec;
    if (!std::filesystem::is_directory(dir, ec)) {
        return {0, 0};
    }
    int count = 0;
    uint64_t total_bytes = 0;
    for (std::filesystem::recursive_directory_iterator it(
             dir, std::filesystem::directory_options::skip_permission_denied, ec);
         !ec && it != std::filesystem::recursive_directory_iterator();
         it.increment(ec)) {
        std::error_code st_ec;
        if (it->is_regular_file(st_ec)) {
            const auto sz = it->file_size(st_ec);
            if (!st_ec) {
                ++count;
                total_bytes += sz;
            }
        }
    }
    return {count, total_bytes};
}

}  // namespace

TrainingManager::GroupSplit TrainingManager::select_group_split(
    std::vector<ManifestRow>& rows,
    const std::vector<std::string>& forbidden_groups,
    const std::vector<std::string>& forbidden_samples,
    const std::vector<std::string>& forbidden_images,
    const std::vector<std::string>& forbidden_sources
) {
    std::map<std::string, std::vector<ManifestRow>> by_tube;
    std::vector<ManifestRow> ungrouped_rows;
    std::vector<ManifestRow> challenges;

    auto row_digest = [](ManifestRow& r) -> std::string {
        if (!r.image_sha256.empty()) return to_lower_copy(r.image_sha256);
        if (r.abs_path.empty()) return {};
        r.image_sha256 = to_lower_copy(sha256_file_hex(r.abs_path));
        return r.image_sha256;
    };

    for (auto& r : rows) {
        if (r.label == kChallengeLabel) {
            challenges.push_back(r);
        } else if (label_class_index(r.label) >= 0) {
            if (is_ungrouped_tube(r.physical_tube_id)) {
                ungrouped_rows.push_back(r);
            } else {
                by_tube[r.physical_tube_id].push_back(r);
            }
        }
    }

    std::vector<std::string> tube_keys;
    tube_keys.reserve(by_tube.size());
    for (const auto& [tk, _] : by_tube) {
        tube_keys.push_back(tk);
    }
    if (tube_keys.size() < 3) {
        throw std::invalid_argument("独立料管分组不足 3 组，无法构建无泄漏的 train/val/test 划分（未分组样本不计入独立料管组）");
    }

    std::unordered_set<std::string> forb_grp;
    for (const auto& g : forbidden_groups) {
        if (!is_ungrouped_tube(g)) forb_grp.insert(g);
    }
    std::unordered_set<std::string> forb_smp(forbidden_samples.begin(), forbidden_samples.end());
    std::unordered_set<std::string> forb_img;
    for (const auto& d : forbidden_images) forb_img.insert(to_lower_copy(d));
    std::unordered_set<std::string> forb_src;
    for (const auto& s : forbidden_sources) forb_src.insert(to_lower_copy(s));

    std::map<std::string, std::set<std::string>> tube_sources;
    std::map<std::string, int> source_occurrences;
    for (const auto& tk : tube_keys) {
        std::set<std::string> srcs;
        for (const auto& r : by_tube[tk]) {
            const std::string sd = to_lower_copy(trim_copy(r.source_digest));
            if (!sd.empty()) srcs.insert(sd);
        }
        for (const auto& sd : srcs) ++source_occurrences[sd];
        tube_sources[tk] = std::move(srcs);
    }
    std::set<std::string> ungrouped_sources;
    for (const auto& r : ungrouped_rows) {
        const std::string sd = to_lower_copy(trim_copy(r.source_digest));
        if (!sd.empty()) ungrouped_sources.insert(sd);
    }
    for (const auto& sd : ungrouped_sources) ++source_occurrences[sd];

    std::set<std::string> ineligible_tubes;
    for (const auto& tk : tube_keys) {
        if (forb_grp.count(tk) > 0) {
            ineligible_tubes.insert(tk);
            continue;
        }
        bool shared_src = false;
        for (const auto& sd : tube_sources[tk]) {
            if (source_occurrences[sd] > 1 || forb_src.count(sd) > 0) {
                shared_src = true;
                break;
            }
        }
        if (shared_src) {
            ineligible_tubes.insert(tk);
            continue;
        }
        bool seen_item = false;
        for (auto& r : by_tube[tk]) {
            if (!forb_smp.empty() && forb_smp.count(r.sample_id) > 0) {
                seen_item = true;
                break;
            }
            if (!forb_img.empty()) {
                const std::string dig = row_digest(r);
                if (!dig.empty() && forb_img.count(dig) > 0) {
                    seen_item = true;
                    break;
                }
            }
        }
        if (seen_item) {
            ineligible_tubes.insert(tk);
        }
    }

    std::vector<std::string> holdout_candidates;
    for (const auto& tk : tube_keys) {
        if (ineligible_tubes.count(tk) == 0) {
            holdout_candidates.push_back(tk);
        }
    }
    if (holdout_candidates.size() < 2) {
        std::string msg = "可用于验证/测试留出的未训练独立料管组不足 2 组";
        if (!ineligible_tubes.empty()) {
            msg += "（历史已训练/共享源分组：";
            bool first = true;
            for (const auto& g : ineligible_tubes) {
                if (!first) msg += ", ";
                msg += g;
                first = false;
            }
            msg += "）";
        }
        throw std::invalid_argument(msg);
    }

    std::map<std::string, std::set<std::string>> tube_labels;
    for (const auto& tk : tube_keys) {
        for (const auto& r : by_tube[tk]) {
            tube_labels[tk].insert(r.label);
        }
    }
    std::set<std::string> ungrouped_labels;
    for (const auto& r : ungrouped_rows) {
        if (label_class_index(r.label) >= 0) {
            ungrouped_labels.insert(r.label);
        }
    }

    std::map<std::string, int> class_group_counts;
    std::vector<std::string> classes_needed_from_tubes;
    for (const auto& c : kLabelClasses) {
        int cnt = 0;
        for (const auto& tk : tube_keys) {
            if (tube_labels[tk].count(c) > 0) ++cnt;
        }
        class_group_counts[c] = cnt;
        if (ungrouped_labels.count(c) == 0) {
            classes_needed_from_tubes.push_back(c);
        }
    }

    auto pair_is_valid = [&](const std::string& val_tk, const std::string& test_tk) -> bool {
        if (tube_keys.size() <= 2) return false;
        const auto& v_lbls = tube_labels[val_tk];
        const auto& t_lbls = tube_labels[test_tk];
        for (const auto& c : classes_needed_from_tubes) {
            const int rem = class_group_counts[c]
                            - (v_lbls.count(c) > 0 ? 1 : 0)
                            - (t_lbls.count(c) > 0 ? 1 : 0);
            if (rem <= 0) return false;
        }
        return true;
    };

    std::optional<std::pair<std::string, std::string>> chosen;
    std::vector<std::string> full_holdouts;
    for (const auto& tk : holdout_candidates) {
        if (tube_labels[tk].size() == kLabelClasses.size()) {
            full_holdouts.push_back(tk);
        }
    }
    if (full_holdouts.size() >= 2 &&
        pair_is_valid(full_holdouts[full_holdouts.size() - 2], full_holdouts[full_holdouts.size() - 1])) {
        chosen = {full_holdouts[full_holdouts.size() - 2], full_holdouts[full_holdouts.size() - 1]};
    }

    if (!chosen.has_value()) {
        std::tuple<int, int, std::size_t, std::size_t> best_score{-1, -1, 0, 0};
        for (std::size_t i = 0; i < holdout_candidates.size(); ++i) {
            const auto& val_tk = holdout_candidates[i];
            const int v_cnt = static_cast<int>(tube_labels[val_tk].size());
            for (std::size_t j = i + 1; j < holdout_candidates.size(); ++j) {
                const auto& test_tk = holdout_candidates[j];
                if (!pair_is_valid(val_tk, test_tk)) continue;
                const int t_cnt = static_cast<int>(tube_labels[test_tk].size());
                const auto score = std::make_tuple(v_cnt + t_cnt, std::min(v_cnt, t_cnt), i, j);
                if (!chosen.has_value() || score > best_score) {
                    best_score = score;
                    chosen = {val_tk, test_tk};
                }
            }
        }
    }

    if (!chosen.has_value()) {
        std::vector<std::string> deficient;
        for (const auto& c : classes_needed_from_tubes) {
            if (class_group_counts[c] < 3) deficient.push_back(c);
        }
        std::string msg = "当前独立料管分组布局无法构建覆盖全部 4 类的训练集";
        if (!deficient.empty()) {
            msg += "，缺少独立分组类别：";
            for (std::size_t i = 0; i < deficient.size(); ++i) {
                if (i > 0) msg += ", ";
                msg += deficient[i];
            }
        }
        throw std::invalid_argument(msg);
    }

    const auto [val_tube, test_tube] = *chosen;
    GroupSplit split;
    for (const auto& tk : tube_keys) {
        const auto& grp_rows = by_tube[tk];
        if (tk == val_tube) {
            split.val_rows.insert(split.val_rows.end(), grp_rows.begin(), grp_rows.end());
        } else if (tk == test_tube) {
            split.test_rows.insert(split.test_rows.end(), grp_rows.begin(), grp_rows.end());
        } else {
            split.train_groups.push_back(tk);
            split.train_rows.insert(split.train_rows.end(), grp_rows.begin(), grp_rows.end());
        }
    }

    // Ungrouped captures stay strictly in train_rows (never fake holdout groups)
    split.train_rows.insert(split.train_rows.end(), ungrouped_rows.begin(), ungrouped_rows.end());
    split.challenges = std::move(challenges);
    split.val_groups = {val_tube};
    split.test_groups = {test_tube};
    split.ungrouped_count = static_cast<int>(ungrouped_rows.size());

    std::set<std::string> train_classes;
    for (const auto& r : split.train_rows) train_classes.insert(r.label);
    for (const auto& c : kLabelClasses) {
        if (train_classes.count(c) == 0) {
            throw std::invalid_argument("分组划分校验未通过，训练集缺少类别：" + c);
        }
    }
    if (split.val_rows.empty() || split.test_rows.empty()) {
        throw std::invalid_argument("分组划分校验未通过，验证集或测试集为空");
    }

    return split;
}

json TrainingManager::build_dataset_summary_unlocked(const std::vector<ManifestRow>& rows) const {
    json counts = json::object();
    for (const auto& lbl : kAllDatasetLabels) {
        counts[lbl] = 0;
    }

    std::set<std::string> tubes;
    std::set<std::string> batches;
    int ungrouped_count = 0;

    for (const auto& r : rows) {
        if (counts.contains(r.label)) {
            counts[r.label] = counts[r.label].get<int>() + 1;
        }
        if (label_class_index(r.label) >= 0) {
            if (is_ungrouped_tube(r.physical_tube_id)) {
                ++ungrouped_count;
            } else {
                tubes.insert(r.physical_tube_id);
            }
            const std::string bid = trim_copy(r.batch_id);
            if (!bid.empty() && to_upper_copy(bid) != kUngroupedBatchId) {
                batches.insert(bid);
            }
        }
    }

    bool all_classes_present = true;
    for (const auto& c : kLabelClasses) {
        if (counts[c].get<int>() < 3) {
            all_classes_present = false;
            break;
        }
    }
    const bool enough_groups = tubes.size() >= 3;
    bool split_ok = false;
    std::string split_error;
    if (all_classes_present && enough_groups) {
        try {
            auto copy_rows = rows;
            (void)select_group_split(copy_rows);
            split_ok = true;
        } catch (const std::exception& ex) {
            split_error = ex.what();
        }
    }

    const bool ready = all_classes_present && enough_groups && split_ok;
    std::string reason;
    json reasons_list = json::array();
    if (ready) {
        reason = "数据集已满足分组隔离与四类均衡要求，可随时启动训练";
        reasons_list.push_back(reason);
    } else if (!split_error.empty()) {
        reason = split_error;
        reasons_list.push_back(split_error);
    } else {
        reason = "需至少 3 个独立料管组且每类（完整/划除/遮挡/脱落）至少 3 张样本；可点击「一键生成标准训练集」或实时抓拍补充";
        if (!enough_groups) {
            reasons_list.push_back("独立料管组不足 3 组（当前 " + std::to_string(tubes.size()) + " 组）");
        }
        if (!all_classes_present) {
            reasons_list.push_back("部分类别样本不足 3 张");
        }
    }

    json recent = json::array();
    const std::size_t max_recent = 16;
    for (std::size_t i = 0; i < rows.size() && i < max_recent; ++i) {
        const auto& r = rows[rows.size() - 1 - i];
        recent.push_back(json{
            {"sample_id", r.sample_id},
            {"label", r.label},
            {"physical_tube_id", r.physical_tube_id},
            {"batch_id", r.batch_id},
            {"pipe_color", r.pipe_color.empty() ? "yellow" : r.pipe_color},
            {"captured_at_utc", r.captured_at_utc},
            {"image_url", "/api/dataset/sample/" + r.sample_id + "/image"},
        });
    }

    const std::string mpath_str = path_to_utf8(manifest_path());
    const std::string cpath_str = path_to_utf8(coco_json_path());

    return json{
        {"total_samples", rows.size()},
        {"counts_by_class", counts},
        {"class_counts", counts},
        {"independent_tube_groups", tubes.size()},
        {"independent_batches", batches.size()},
        {"ungrouped_samples", ungrouped_count},
        {"ready_for_training", ready},
        {"ready_to_train", ready},
        {"readiness_reasons", reasons_list},
        {"readiness_reason", reason},
        {"manifest_path", mpath_str},
        {"coco_path", cpath_str},
        {"recent_samples", recent},
    };
}

json TrainingManager::summary() const {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto rows = read_manifest_rows_unlocked();
    return build_dataset_summary_unlocked(rows);
}

json TrainingManager::storage_stats() const {
    const auto ds_dir = dataset_dir();
    const auto r_dir = runs_dir();
    const json sum = summary();

    const auto [ds_files, ds_bytes] = compute_dir_usage(ds_dir);
    const auto [run_files, run_bytes] = compute_dir_usage(r_dir);

    int run_count = 0;
    std::error_code ec;
    if (std::filesystem::is_directory(r_dir, ec)) {
        for (const auto& entry : std::filesystem::directory_iterator(r_dir, ec)) {
            std::error_code d_ec;
            if (entry.is_directory(d_ec)) {
                ++run_count;
            }
        }
    }

    int coco_annotations = 0;
    const auto cpath = coco_json_path();
    if (std::filesystem::is_regular_file(cpath, ec)) {
        auto maybe_coco = read_json_file(cpath);
        if (maybe_coco.has_value() && maybe_coco->is_object() &&
            maybe_coco->contains("annotations") && (*maybe_coco)["annotations"].is_array()) {
            coco_annotations = static_cast<int>((*maybe_coco)["annotations"].size());
        }
    }

    return json{
        {"dataset_dir", path_to_utf8(ds_dir)},
        {"manifest_path", path_to_utf8(manifest_path())},
        {"coco_path", path_to_utf8(cpath)},
        {"total_samples", sum["total_samples"]},
        {"class_counts", sum["class_counts"]},
        {"counts_by_class", sum["counts_by_class"]},
        {"independent_tube_groups", sum["independent_tube_groups"]},
        {"coco_annotations", coco_annotations},
        {"dataset_files", ds_files},
        {"dataset_size_mb", round_to(static_cast<double>(ds_bytes) / (1024.0 * 1024.0), 3)},
        {"runs_dir", path_to_utf8(r_dir)},
        {"run_count", run_count},
        {"models_files", run_files},
        {"models_size_mb", round_to(static_cast<double>(run_bytes) / (1024.0 * 1024.0), 3)},
    };
}

std::pair<std::string, std::filesystem::path> TrainingManager::allocate_run_dir_unlocked(
    const std::string& prefix
) const {
    const auto r_dir = runs_dir();
    const std::string base_id = prefix + "_" + compact_utc_timestamp(true);
    std::string run_id = base_id;
    auto run_dir = r_dir / path_from_utf8(run_id);
    std::error_code ec;
    while (std::filesystem::exists(run_dir, ec)) {
        run_id = base_id + "_" + random_token_hex(2);
        run_dir = r_dir / path_from_utf8(run_id);
    }
    std::filesystem::create_directories(run_dir, ec);
    if (ec) {
        throw std::runtime_error("Failed to create training run directory: " + ec.message());
    }
    return {run_id, run_dir};
}

std::pair<std::vector<TrainingManager::ManifestRow>, std::filesystem::path>
TrainingManager::snapshot_manifest_for_run_unlocked(
    const std::vector<ManifestRow>& rows,
    const std::filesystem::path& run_dir
) const {
    const auto snap_dir = run_dir / L"_snapshot";
    std::error_code ec;
    std::filesystem::create_directories(snap_dir, ec);

    std::vector<ManifestRow> snapshotted;
    snapshotted.reserve(rows.size());

    for (std::size_t idx = 0; idx < rows.size(); ++idx) {
        const auto& r = rows[idx];
        std::vector<uint8_t> img_bytes;
        if (!read_file_bytes(r.abs_path, img_bytes) || img_bytes.empty()) {
            continue;
        }
        std::string ext = path_to_utf8(r.abs_path.extension());
        if (ext.empty()) ext = ".jpg";
        const std::string safe_sid = sanitize_identifier(r.sample_id.empty() ? ("row" + std::to_string(idx)) : r.sample_id, 64);
        std::ostringstream fname;
        fname << std::setw(5) << std::setfill('0') << idx << "_" << safe_sid << ext;
        const auto dst = snap_dir / path_from_utf8(fname.str());
        if (!write_file_bytes_atomic(dst, img_bytes.data(), img_bytes.size())) {
            throw std::runtime_error("Failed to snapshot dataset image for training run");
        }
        ManifestRow copy_row = r;
        copy_row.abs_path = dst;
        copy_row.image_sha256 = sha256_hex(img_bytes);
        snapshotted.push_back(std::move(copy_row));
    }
    return {std::move(snapshotted), snap_dir};
}

json TrainingManager::start_training(
    int epochs,
    int input_size,
    int batch_size,
    double lr,
    bool resume_from_latest,
    bool use_augmentation,
    OnCompleteCallback on_complete
) {
    const int clamped_epochs = std::clamp(epochs, 2, 100);
    const int clamped_input = std::clamp(input_size, 32, 512);
    const int clamped_batch = std::clamp(batch_size, 2, 128);
    const double clamped_lr = std::clamp(lr, 1e-5, 0.5);

    std::string run_id;
    std::filesystem::path run_dir;
    std::filesystem::path snapshot_dir;
    std::vector<ManifestRow> snapshotted_rows;

    {
        std::lock_guard<std::mutex> lock(mutex_);
        const std::string cur_state = status_.value("state", "IDLE");
        if (cur_state == "TRAINING" || cur_state == "EXPORTING_ONNX") {
            throw std::runtime_error("训练任务正在运行中，请等待当前训练完成");
        }

        const auto rows = read_manifest_rows_unlocked();
        const json sum = build_dataset_summary_unlocked(rows);
        if (!sum.value("ready_for_training", false)) {
            throw std::invalid_argument(sum.value("readiness_reason", "数据集未满足训练条件"));
        }

        std::tie(run_id, run_dir) = allocate_run_dir_unlocked("mlp_cpp");
        try {
            std::tie(snapshotted_rows, snapshot_dir) = snapshot_manifest_for_run_unlocked(rows, run_dir);
            auto verify_copy = snapshotted_rows;
            (void)select_group_split(verify_copy);

            if (resume_from_latest) {
                std::vector<std::string> rejections;
                const auto candidates = training_internal::collect_resume_candidates(
                    runs_dir(), run_dir, rejections
                );
                bool matched_resume = false;
                for (const auto& cand : candidates) {
                    try {
                        auto rows_copy = snapshotted_rows;
                        (void)select_group_split(
                            rows_copy,
                            cand.seen_groups,
                            cand.seen_samples,
                            cand.seen_images,
                            cand.seen_sources
                        );
                        matched_resume = true;
                        break;
                    } catch (const std::exception& split_ex) {
                        rejections.push_back(cand.version + "(" + split_ex.what() + ")");
                    }
                }
                if (!matched_resume && !rejections.empty()) {
                    throw std::invalid_argument(
                        training_internal::build_incremental_holdout_error(rejections)
                    );
                }
            }
        } catch (...) {
            std::error_code rm_ec;
            std::filesystem::remove_all(run_dir, rm_ec);
            throw;
        }

        const std::string mode_desc = resume_from_latest ? "增量微调 (Warm-Start)" : "从零初始化训练";
        status_ = json{
            {"state", "TRAINING"},
            {"message", "正在执行分组防泄漏审计与启动 C++ ANN_MLP " + mode_desc + "…"},
            {"current_epoch", 0},
            {"total_epochs", clamped_epochs},
            {"progress_pct", 5},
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

    {
        std::lock_guard<std::mutex> join_lock(worker_join_mutex_);
        if (worker_thread_.joinable()) {
            worker_thread_.join();
        }
        worker_thread_ = std::thread(
            &TrainingManager::run_training_worker,
            this,
            clamped_epochs,
            clamped_input,
            clamped_batch,
            clamped_lr,
            resume_from_latest,
            use_augmentation,
            std::move(on_complete),
            std::move(run_id),
            std::move(run_dir),
            std::move(snapshotted_rows),
            std::move(snapshot_dir)
        );
    }

    return status();
}

}  // namespace igbt

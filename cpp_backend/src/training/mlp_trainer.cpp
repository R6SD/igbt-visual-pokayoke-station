#include "igbt/training_manager.hpp"
#include "training_internal.hpp"

#include <opencv2/ml.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>

namespace igbt {

namespace {

using training_internal::extract_json_str_set;
using training_internal::label_class_index;
using training_internal::read_json_file;
using training_internal::round_to;
using training_internal::to_lower_copy;
using training_internal::write_json_atomic;

// Generate realistic shop-floor optical augmentations strictly on training crops
std::vector<cv::Mat> generate_shopfloor_augmentations(const cv::Mat& src, uint32_t seed) {
    std::vector<cv::Mat> out;
    if (src.empty()) return out;
    out.reserve(4);

    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> alpha_dist(0.86, 1.15);
    std::uniform_real_distribution<double> beta_dist(-16.0, 18.0);
    std::uniform_int_distribution<int> glare_y_dist(10, std::max(12, src.rows - 18));

    // 1. Horizontal mirror (symmetric tube/label geometry)
    cv::Mat flipped;
    cv::flip(src, flipped, 1);
    out.push_back(std::move(flipped));

    // 2. Ambient brightness & contrast jitter
    cv::Mat jittered;
    src.convertTo(jittered, -1, alpha_dist(rng), beta_dist(rng));
    out.push_back(std::move(jittered));

    // 3. Slight defocus / motion softness
    cv::Mat blurred;
    cv::GaussianBlur(src, blurred, cv::Size(3, 3), 0.85);
    out.push_back(std::move(blurred));

    // 4. Transparent tube wall specular glare highlight
    cv::Mat glare = src.clone();
    cv::Mat overlay = src.clone();
    const int gy = glare_y_dist(rng);
    cv::line(overlay, cv::Point(0, gy), cv::Point(src.cols, std::min(src.rows - 1, gy + 3)),
             cv::Scalar(248, 250, 252), 5, cv::LINE_AA);
    cv::addWeighted(glare, 0.80, overlay, 0.20, 0.0, glare);
    out.push_back(std::move(glare));

    return out;
}

std::string serialize_mlp_to_xml(const cv::Ptr<cv::ml::ANN_MLP>& mlp) {
    cv::FileStorage fs(".xml", cv::FileStorage::WRITE | cv::FileStorage::MEMORY | cv::FileStorage::FORMAT_XML);
    const std::string tag = mlp->getDefaultName().empty() ? "opencv_ml_ann_mlp" : std::string(mlp->getDefaultName());
    fs << tag << "{";
    mlp->write(fs);
    fs << "}";
    return fs.releaseAndGetString();
}

cv::Ptr<cv::ml::ANN_MLP> load_mlp_from_xml_string(const std::string& xml_str) {
    if (xml_str.empty()) return {};
    try {
        return cv::Algorithm::loadFromString<cv::ml::ANN_MLP>(xml_str);
    } catch (...) {
        return {};
    }
}

void apply_terminal_run_status(
    json& status,
    const char* state,
    const std::string& message,
    const json& err_val,
    bool exported,
    bool activated,
    const char* activation_status,
    bool persisted,
    const json& run_summary
) {
    status["state"] = state;
    status["message"] = message;
    status["error"] = err_val;
    status["progress_pct"] = 100;
    status["exported"] = exported;
    status["activated"] = activated;
    status["activation_status"] = activation_status;
    status["metrics_persisted"] = persisted;
    status["metrics_write_error"] = run_summary.value("metrics_write_error", json(nullptr));
    status["latest_run"] = run_summary;
    status["updated_at_utc"] = utc_now_iso();
}

struct EvalSummary {
    int samples{0};
    double accuracy{0.0};
    std::array<std::array<int, 4>, 4> matrix{};
    int complete_false_accept{0};
};

EvalSummary evaluate_mlp(
    const cv::Ptr<cv::ml::ANN_MLP>& model,
    const std::vector<cv::Mat>& feats,
    const std::vector<int>& labels
) {
    EvalSummary res;
    res.samples = static_cast<int>(feats.size());
    for (auto& r : res.matrix) r.fill(0);
    int correct = 0;
    cv::Mat out;
    for (std::size_t i = 0; i < feats.size(); ++i) {
        model->predict(feats[i], out);
        int best_c = 0;
        float best_v = out.at<float>(0, 0);
        for (int c = 1; c < 4; ++c) {
            const float v = out.at<float>(0, c);
            if (v > best_v) {
                best_v = v;
                best_c = c;
            }
        }
        const int t_idx = labels[i];
        res.matrix[static_cast<std::size_t>(t_idx)][static_cast<std::size_t>(best_c)] += 1;
        if (best_c == t_idx) ++correct;
    }
    res.accuracy = round_to(static_cast<double>(correct) / std::max(1, res.samples), 4);
    // False accept onto complete (column 0 when true class != 0, plus row 0 off-diagonal safety metric)
    int fa = 0;
    for (int t = 1; t < 4; ++t) {
        fa += res.matrix[static_cast<std::size_t>(t)][0];
    }
    res.complete_false_accept = fa;
    return res;
}

std::pair<bool, double> verify_mlp_round_trip_parity(
    const cv::Ptr<cv::ml::ANN_MLP>& mlp,
    const cv::Ptr<cv::ml::ANN_MLP>& reloaded_mlp,
    const std::vector<cv::Mat>& test_feats
) {
    double max_abs_diff = 0.0;
    bool parity_ok = true;
    const std::size_t check_count = std::min<std::size_t>(8, test_feats.size());
    for (std::size_t i = 0; i < check_count; ++i) {
        cv::Mat out_mem;
        cv::Mat out_disk;
        mlp->predict(test_feats[i], out_mem);
        reloaded_mlp->predict(test_feats[i], out_disk);
        for (int c = 0; c < 4; ++c) {
            const float a = out_mem.at<float>(0, c);
            const float b = out_disk.at<float>(0, c);
            if (!std::isfinite(a) || !std::isfinite(b)) {
                parity_ok = false;
            } else {
                max_abs_diff = std::max(max_abs_diff, static_cast<double>(std::abs(a - b)));
            }
        }
    }
    if (max_abs_diff >= 1e-4) {
        parity_ok = false;
    }
    return {parity_ok, max_abs_diff};
}

}  // namespace

void TrainingManager::run_training_worker(
    int epochs,
    int input_size,
    int batch_size,
    double lr,
    bool resume_from_latest,
    bool use_augmentation,
    OnCompleteCallback on_complete,
    std::string run_id,
    std::filesystem::path run_dir,
    std::vector<ManifestRow> snapshotted_rows,
    std::filesystem::path snapshot_dir
) {
    struct SnapshotCleaner {
        std::filesystem::path dir;
        ~SnapshotCleaner() {
            if (!dir.empty()) {
                std::error_code ec;
                std::filesystem::remove_all(dir, ec);
            }
        }
    } cleaner{std::move(snapshot_dir)};

    try {
        const double t_start = monotonic_seconds();
        const std::string manifest_str = path_to_utf8(manifest_path());

        cv::Ptr<cv::ml::ANN_MLP> mlp;
        std::string resumed_from;
        std::vector<std::string> resumed_seen_groups;
        std::vector<std::string> resumed_seen_samples;
        std::vector<std::string> resumed_seen_images;
        std::vector<std::string> resumed_seen_sources;
        std::optional<GroupSplit> chosen_split;

        if (resume_from_latest) {
            const auto r_dir = runs_dir();
            std::error_code ec;
            struct XmlCandidate {
                std::filesystem::file_time_type mtime;
                std::filesystem::path xml_path;
            };
            std::vector<XmlCandidate> prev_xmls;
            if (std::filesystem::is_directory(r_dir, ec)) {
                for (const auto& entry : std::filesystem::directory_iterator(r_dir, ec)) {
                    std::error_code d_ec;
                    if (!entry.is_directory(d_ec) || entry.path() == run_dir) continue;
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

            std::vector<std::string> rejections;
            for (const auto& cand : prev_xmls) {
                const std::string cand_ver = path_to_utf8(cand.xml_path.parent_path().filename());
                const auto meta_opt = read_json_file(cand.xml_path.parent_path() / L"metrics.json");
                if (!meta_opt.has_value() || !meta_opt->is_object()) {
                    rejections.push_back(cand_ver + "(缺少历史训练溯源)");
                    continue;
                }
                const json& meta = *meta_opt;
                auto seen_grp = extract_json_str_set(meta, {"seen_groups", "train_groups"}, true, false);
                auto seen_smp = extract_json_str_set(meta, {"seen_sample_ids", "train_sample_ids"}, false, false);
                auto seen_img = extract_json_str_set(meta, {"seen_image_digests", "train_image_digests"}, false, true);
                auto seen_src = extract_json_str_set(meta, {"seen_source_digests", "train_source_digests"}, false, true);

                if (seen_grp.empty() && seen_smp.empty() && seen_img.empty()) {
                    rejections.push_back(cand_ver + "(缺少历史训练分组溯源)");
                    continue;
                }

                GroupSplit cand_split;
                try {
                    auto rows_copy = snapshotted_rows;
                    cand_split = select_group_split(rows_copy, seen_grp, seen_smp, seen_img, seen_src);
                } catch (const std::exception& split_ex) {
                    rejections.push_back(cand_ver + "(" + split_ex.what() + ")");
                    continue;
                }

                std::vector<uint8_t> xml_bytes;
                if (!read_file_bytes(cand.xml_path, xml_bytes) || xml_bytes.empty()) continue;
                const std::string xml_str(reinterpret_cast<const char*>(xml_bytes.data()), xml_bytes.size());
                auto loaded_mlp = load_mlp_from_xml_string(xml_str);
                if (!loaded_mlp || loaded_mlp->empty()) continue;

                const cv::Mat ls = loaded_mlp->getLayerSizes();
                if (ls.total() != 4) continue;
                cv::Mat ls_int;
                ls.convertTo(ls_int, CV_32S);
                if (ls_int.at<int>(0) != 64 || ls_int.at<int>(3) != 4) continue;

                mlp = loaded_mlp;
                resumed_from = cand_ver;
                resumed_seen_groups = std::move(seen_grp);
                resumed_seen_samples = std::move(seen_smp);
                resumed_seen_images = std::move(seen_img);
                resumed_seen_sources = std::move(seen_src);
                chosen_split = std::move(cand_split);
                break;
            }

            if (resumed_from.empty() && !rejections.empty()) {
                std::string joined;
                for (std::size_t i = 0; i < rejections.size(); ++i) {
                    if (i > 0) joined += "；";
                    joined += rejections[i];
                }
                throw std::invalid_argument(
                    "无法在不泄漏验证/测试留出集的前提下继续增量微调：" + joined +
                    "。请补充未训练过的独立料管组，或关闭增量微调从零训练。"
                );
            }
        }

        if (!chosen_split.has_value()) {
            chosen_split = select_group_split(snapshotted_rows);
        }

        const GroupSplit& split = *chosen_split;

        // Build training feature matrix X_train (N x 64 CV_32F) & target matrix Y_train (N x 4 CV_32F)
        std::vector<cv::Mat> x_train_list;
        std::vector<int> y_train_idx;
        for (std::size_t idx = 0; idx < split.train_rows.size(); ++idx) {
            const auto& r = split.train_rows[idx];
            const int cls_idx = label_class_index(r.label);
            if (cls_idx < 0) continue;
            cv::Mat img = imread_unicode(r.abs_path, cv::IMREAD_COLOR);
            if (img.empty()) continue;

            x_train_list.push_back(extract_label_features(img));
            y_train_idx.push_back(cls_idx);

            if (use_augmentation) {
                const uint32_t aug_seed = static_cast<uint32_t>(
                    std::size_t{2026} + idx * std::size_t{31} + static_cast<std::size_t>(cls_idx) * std::size_t{7}
                );
                const auto augs = generate_shopfloor_augmentations(img, aug_seed);
                for (const auto& aug : augs) {
                    x_train_list.push_back(extract_label_features(aug));
                    y_train_idx.push_back(cls_idx);
                }
            }
        }

        if (x_train_list.size() < 4) {
            throw std::runtime_error("有效训练特征样本不足 4 张，无法训练 ANN_MLP");
        }

        auto build_eval_set = [](const std::vector<ManifestRow>& eval_rows) {
            std::vector<cv::Mat> feats;
            std::vector<int> labels;
            feats.reserve(eval_rows.size());
            labels.reserve(eval_rows.size());
            for (const auto& r : eval_rows) {
                const int cls_idx = label_class_index(r.label);
                if (cls_idx < 0) continue;
                cv::Mat img = imread_unicode(r.abs_path, cv::IMREAD_COLOR);
                if (img.empty()) continue;
                feats.push_back(extract_label_features(img));
                labels.push_back(cls_idx);
            }
            return std::make_pair(std::move(feats), std::move(labels));
        };

        auto [val_feats, val_labels] = build_eval_set(split.val_rows);
        auto [test_feats, test_labels] = build_eval_set(split.test_rows);
        if (val_feats.empty() || test_feats.empty()) {
            throw std::runtime_error("验证集或测试集图像读取为空");
        }

        // Deterministic shuffle of training samples
        std::vector<std::size_t> perm(x_train_list.size());
        std::iota(perm.begin(), perm.end(), 0);
        std::mt19937 shuf_rng(2026);
        std::shuffle(perm.begin(), perm.end(), shuf_rng);

        const int n_train = static_cast<int>(perm.size());
        cv::Mat x_train(n_train, 64, CV_32F);
        cv::Mat y_train(n_train, 4, CV_32F, cv::Scalar(-1.0f));
        for (int i = 0; i < n_train; ++i) {
            x_train_list[perm[static_cast<std::size_t>(i)]].copyTo(x_train.row(i));
            y_train.at<float>(i, y_train_idx[perm[static_cast<std::size_t>(i)]]) = 1.0f;
        }

        if (!mlp) {
            mlp = cv::ml::ANN_MLP::create();
            cv::Mat layer_sizes = (cv::Mat_<int>(1, 4) << 64, 32, 16, 4);
            mlp->setLayerSizes(layer_sizes);
            mlp->setActivationFunction(cv::ml::ANN_MLP::SIGMOID_SYM, 0.0, 0.0);
        }

        const double dw0 = std::clamp(lr * 20.0, 0.015, 0.12);
        mlp->setTrainMethod(cv::ml::ANN_MLP::RPROP, dw0, 1e-6);
        const int iters_per_epoch = std::clamp(240 / std::max(2, epochs), 10, 30);
        mlp->setTermCriteria(cv::TermCriteria(
            cv::TermCriteria::MAX_ITER | cv::TermCriteria::EPS,
            iters_per_epoch,
            1e-5
        ));

        auto train_data = cv::ml::TrainData::create(x_train, cv::ml::ROW_SAMPLE, y_train);

        json history = json::array();
        double best_val_acc = -1.0;
        double best_train_loss = 1e9;
        std::string best_xml_str;

        for (int ep = 1; ep <= epochs; ++ep) {
            if (shutting_down_.load()) {
                throw std::runtime_error("训练线程收到停机信号已中止");
            }
            int flags = 0;
            if (ep > 1 || !resumed_from.empty()) {
                flags = cv::ml::ANN_MLP::UPDATE_WEIGHTS |
                        cv::ml::ANN_MLP::NO_INPUT_SCALE |
                        cv::ml::ANN_MLP::NO_OUTPUT_SCALE;
            }
            mlp->train(train_data, flags);

            cv::Mat preds;
            mlp->predict(x_train, preds);
            cv::Mat diff = preds - y_train;
            const double mse = cv::mean(diff.mul(diff))[0];
            const double train_loss = round_to(mse, 4);

            const EvalSummary val_res = evaluate_mlp(mlp, val_feats, val_labels);
            history.push_back(json{
                {"epoch", ep},
                {"train_loss", train_loss},
                {"val_accuracy", val_res.accuracy},
            });

            if (val_res.accuracy > best_val_acc ||
                (val_res.accuracy == best_val_acc && train_loss <= best_train_loss)) {
                best_val_acc = val_res.accuracy;
                best_train_loss = train_loss;
                best_xml_str = serialize_mlp_to_xml(mlp);
            }

            {
                std::lock_guard<std::mutex> lock(mutex_);
                std::ostringstream msg_oss;
                msg_oss << "正在训练 OpenCV ANN_MLP：第 " << ep << "/" << epochs
                        << " 轮 (Loss: " << std::fixed << std::setprecision(4) << train_loss
                        << ", 验证集准确率: " << std::setprecision(1) << (val_res.accuracy * 100.0) << "%)";
                status_["state"] = "TRAINING";
                status_["message"] = msg_oss.str();
                status_["current_epoch"] = ep;
                status_["total_epochs"] = epochs;
                status_["progress_pct"] = static_cast<int>(10 + (static_cast<double>(ep) / epochs) * 75.0);
                status_["history"] = history;
                status_["updated_at_utc"] = utc_now_iso();
            }
        }

        if (!best_xml_str.empty()) {
            auto restored = load_mlp_from_xml_string(best_xml_str);
            if (restored && !restored->empty()) {
                mlp = restored;
            }
        } else {
            best_xml_str = serialize_mlp_to_xml(mlp);
        }

        {
            std::lock_guard<std::mutex> lock(mutex_);
            status_["state"] = "EXPORTING_ONNX";
            status_["message"] = "正在序列化 C++ ANN_MLP 权重产物并执行一致性自检…";
            status_["progress_pct"] = 90;
            status_["updated_at_utc"] = utc_now_iso();
        }

        const auto xml_path = run_dir / L"label_classifier.xml";
        if (!write_file_bytes_atomic(xml_path, best_xml_str.data(), best_xml_str.size())) {
            throw std::runtime_error("写入 label_classifier.xml 失败");
        }

        // Verify disk round-trip reload & numerical parity
        std::vector<uint8_t> disk_xml_bytes;
        if (!read_file_bytes(xml_path, disk_xml_bytes) || disk_xml_bytes.empty()) {
            throw std::runtime_error("读取验证 label_classifier.xml 失败");
        }
        const std::string disk_xml_str(reinterpret_cast<const char*>(disk_xml_bytes.data()), disk_xml_bytes.size());
        auto reloaded_mlp = load_mlp_from_xml_string(disk_xml_str);
        if (!reloaded_mlp || reloaded_mlp->empty()) {
            throw std::runtime_error("重载验证 label_classifier.xml 失败");
        }

        const auto [parity_ok, max_abs_diff] = verify_mlp_round_trip_parity(mlp, reloaded_mlp, test_feats);

        const EvalSummary val_final = evaluate_mlp(reloaded_mlp, val_feats, val_labels);
        const EvalSummary test_final = evaluate_mlp(reloaded_mlp, test_feats, test_labels);
        const std::string xml_sha = sha256_hex(disk_xml_bytes);
        const std::string xml_path_str = path_to_utf8(xml_path);
        const double elapsed_s = round_to(std::max(0.01, monotonic_seconds() - t_start), 2);

        // Provenance sets
        std::set<std::string> train_sample_ids;
        std::set<std::string> train_image_digests;
        std::set<std::string> train_source_digests;
        bool any_synthetic = false;
        for (const auto& r : split.train_rows) {
            if (!r.sample_id.empty()) train_sample_ids.insert(r.sample_id);
            if (!r.image_sha256.empty()) train_image_digests.insert(to_lower_copy(r.image_sha256));
            if (!r.source_digest.empty()) train_source_digests.insert(to_lower_copy(r.source_digest));
            if (r.sample_id.rfind("STD_", 0) == 0) any_synthetic = true;
        }
        bool holdout_has_synthetic = false;
        for (const auto& r : split.val_rows) {
            if (r.sample_id.rfind("STD_", 0) == 0) holdout_has_synthetic = true;
        }
        for (const auto& r : split.test_rows) {
            if (r.sample_id.rfind("STD_", 0) == 0) holdout_has_synthetic = true;
        }
        any_synthetic = any_synthetic || holdout_has_synthetic;

        std::set<std::string> cum_groups(resumed_seen_groups.begin(), resumed_seen_groups.end());
        cum_groups.insert(split.train_groups.begin(), split.train_groups.end());
        std::set<std::string> cum_samples(resumed_seen_samples.begin(), resumed_seen_samples.end());
        cum_samples.insert(train_sample_ids.begin(), train_sample_ids.end());
        std::set<std::string> cum_images(resumed_seen_images.begin(), resumed_seen_images.end());
        cum_images.insert(train_image_digests.begin(), train_image_digests.end());
        std::set<std::string> cum_sources(resumed_seen_sources.begin(), resumed_seen_sources.end());
        cum_sources.insert(train_source_digests.begin(), train_source_digests.end());

        json cm_rows = json::array();
        for (int r = 0; r < 4; ++r) {
            cm_rows.push_back(json::array({
                test_final.matrix[static_cast<std::size_t>(r)][0],
                test_final.matrix[static_cast<std::size_t>(r)][1],
                test_final.matrix[static_cast<std::size_t>(r)][2],
                test_final.matrix[static_cast<std::size_t>(r)][3],
            }));
        }

        json run_summary = json{
            {"model_name", "opencv-mlp-cpp-igbt"},
            {"model_version", run_id},
            {"architecture", "cv::ml::ANN_MLP(64-32-16-4)"},
            {"artifact_format", "opencv_mlp"},
            {"resumed_from", resumed_from.empty() ? json(nullptr) : json(resumed_from)},
            {"use_augmentation", use_augmentation},
            {"input_size", input_size},
            {"batch_size", batch_size},
            {"epochs", epochs},
            {"elapsed_seconds", elapsed_s},
            {"train_samples", split.train_rows.size()},
            {"val_samples", split.val_rows.size()},
            {"test_samples", split.test_rows.size()},
            {"challenge_samples", split.challenges.size()},
            {"train_groups", split.train_groups},
            {"seen_groups", cum_groups},
            {"train_sample_ids", train_sample_ids},
            {"seen_sample_ids", cum_samples},
            {"train_image_digests", train_image_digests},
            {"seen_image_digests", cum_images},
            {"train_source_digests", train_source_digests},
            {"seen_source_digests", cum_sources},
            {"val_groups", split.val_groups},
            {"test_groups", split.test_groups},
            {"contains_synthetic_bootstrap", any_synthetic},
            {"evaluation_kind", holdout_has_synthetic ? "synthetic_smoke_test" : "independent_holdout"},
            {"independent_holdout_verified", !holdout_has_synthetic},
            {"val_accuracy", val_final.accuracy},
            {"test_accuracy", test_final.accuracy},
            {"confusion_matrix", json{
                {"labels", kLabelClasses},
                {"matrix", cm_rows},
            }},
            {"complete_false_accept_total", test_final.complete_false_accept},
            {"onnx_max_abs_diff", round_to(max_abs_diff, 7)},
            {"onnx_parity_ok", parity_ok},
            {"onnx_parity_passed", parity_ok},
            {"artifact_verified", parity_ok},
            {"model_path", xml_path_str},
            {"onnx_path", xml_path_str},
            {"sha256", xml_sha},
            {"onnx_sha256", xml_sha},
            {"weights_sha256", xml_sha},
            {"manifest_path", manifest_str},
            {"exported", parity_ok},
            {"activated", false},
            {"activation_status", on_complete ? "pending" : "exported_only"},
            {"activation_error", nullptr},
            {"completed_at_utc", utc_now_iso()},
        };

        const auto metrics_path = run_dir / L"metrics.json";
        if (!parity_ok) {
            std::error_code rm_ec;
            std::filesystem::remove(xml_path, rm_ec);
            const std::string err_msg = "ANN_MLP 序列化自检未通过，已阻止模型部署";
            run_summary["activation_status"] = "blocked_parity_failed";
            run_summary["activation_error"] = err_msg;
            write_json_atomic(metrics_path, run_summary);

            std::lock_guard<std::mutex> lock(mutex_);
            apply_terminal_run_status(
                status_, "FAILED", err_msg, err_msg, false, false, "blocked_parity_failed", true, run_summary
            );
            return;
        }

        write_json_atomic(metrics_path, run_summary);

        if (!on_complete) {
            std::lock_guard<std::mutex> lock(mutex_);
            std::ostringstream done_oss;
            done_oss << "C++ ANN_MLP 训练完成（测试集准确率 "
                     << std::fixed << std::setprecision(1) << (test_final.accuracy * 100.0)
                     << "%，已导出待激活）";
            apply_terminal_run_status(
                status_, "COMPLETED", done_oss.str(), nullptr, true, false, "exported_only", true, run_summary
            );
            return;
        }

        // Keep state in-progress while calling on_complete BEFORE marking COMPLETED!
        {
            std::lock_guard<std::mutex> lock(mutex_);
            status_["state"] = "EXPORTING_ONNX";
            status_["message"] = "模型自检通过，正在写入注册表并热加载至实时相机引擎…";
            status_["progress_pct"] = 95;
            status_["exported"] = true;
            status_["activated"] = false;
            status_["activation_status"] = "pending";
            status_["updated_at_utc"] = utc_now_iso();
        }

        bool activated = false;
        std::string activation_error;
        try {
            activated = on_complete(run_summary);
            if (!activated) {
                activation_error = "部署回调返回 false（实时引擎未切换到新模型）";
            }
        } catch (const std::exception& cb_ex) {
            activated = false;
            activation_error = cb_ex.what();
        } catch (...) {
            activated = false;
            activation_error = "部署回调抛出未知异常";
        }

        run_summary["activated"] = activated;
        run_summary["activation_status"] = activated ? "activated" : "activation_failed";
        run_summary["activation_error"] = activation_error.empty() ? json(nullptr) : json(activation_error);
        const bool persisted = write_json_atomic(metrics_path, run_summary);
        run_summary["metrics_persisted"] = persisted;
        run_summary["metrics_write_error"] = persisted ? json(nullptr) : json("metrics.json 写入失败");

        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (activated) {
                std::ostringstream done_oss;
                done_oss << "C++ ANN_MLP 训练完成（测试集准确率 "
                         << std::fixed << std::setprecision(1) << (test_final.accuracy * 100.0)
                         << "%，已热加载至实时相机引擎）";
                apply_terminal_run_status(
                    status_, "COMPLETED", done_oss.str(), nullptr, true, true, "activated", persisted, run_summary
                );
            } else {
                const std::string fail_msg = "模型产物已保存，但热加载激活失败：" + activation_error;
                apply_terminal_run_status(
                    status_, "FAILED", fail_msg, fail_msg, true, false, "activation_failed", persisted, run_summary
                );
            }
        }
    } catch (const std::exception& ex) {
        std::lock_guard<std::mutex> lock(mutex_);
        status_["state"] = "FAILED";
        status_["message"] = std::string("训练异常终止：") + ex.what();
        status_["error"] = ex.what();
        status_["updated_at_utc"] = utc_now_iso();
    } catch (...) {
        std::lock_guard<std::mutex> lock(mutex_);
        status_["state"] = "FAILED";
        status_["message"] = "训练异常终止：未知错误";
        status_["error"] = "unknown error";
        status_["updated_at_utc"] = utc_now_iso();
    }
}

}  // namespace igbt

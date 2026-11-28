#include "http_internal.hpp"

#include <cstdio>
#include <iomanip>
#include <sstream>

namespace igbt {

json StationHttpServer::load_verified_model_into_camera(
    const std::filesystem::path& model_path,
    const std::string& artifact_format,
    const std::string& model_version,
    const std::string& expected_sha256,
    int input_size,
    int input_height,
    const std::filesystem::path& ood_calibration_path
) {
    std::error_code ec;
    if (!std::filesystem::is_regular_file(model_path, ec)) {
        throw DatabaseHttpError(404, "MODEL_ARTIFACT_UNAVAILABLE");
    }

    std::vector<uint8_t> raw_bytes;
    if (!read_file_bytes(model_path, raw_bytes) || raw_bytes.empty()) {
        throw DatabaseHttpError(404, "MODEL_ARTIFACT_UNAVAILABLE");
    }

    const std::string actual_sha = sha256_hex(raw_bytes);
    const std::string expected_norm = http_internal::to_lower_ascii(expected_sha256);
    if (expected_norm.empty() || !constant_time_equals(actual_sha, expected_norm)) {
        throw DatabaseHttpError(409, "MODEL_SHA256_MISMATCH");
    }

    const std::string ext = http_internal::to_lower_ascii(model_path.extension().string());
    const bool is_mlp = (artifact_format == "opencv_mlp" || ext == ".xml");
    try {
        if (is_mlp) {
            return camera_.load_mlp_model(model_path, model_version, expected_norm, ood_calibration_path);
        }
        return camera_.load_onnx_model(
            model_path, model_version, expected_norm, input_size, input_height, ood_calibration_path
        );
    } catch (const DatabaseHttpError&) {
        throw;
    } catch (const std::exception& exc) {
        const std::string msg = exc.what();
        if (msg.find("SHA256") != std::string::npos || msg.find("sha256") != std::string::npos) {
            throw DatabaseHttpError(409, "MODEL_SHA256_MISMATCH");
        }
        throw DatabaseHttpError(422, "MODEL_ARTIFACT_LOAD_FAILED:" + msg);
    }
}

bool StationHttpServer::autoload_latest_verified_model() {
    try {
        const std::string stride_env = auth_.get_env_value("IGBT_HAND_GLOVE_FRAME_STRIDE");
        if (!stride_env.empty()) {
            try {
                camera_.set_hand_glove_frame_stride(std::stoi(stride_env));
            } catch (const std::exception& exc) {
                std::fprintf(stderr, "[StationHttpServer] Ignoring invalid IGBT_HAND_GLOVE_FRAME_STRIDE=%s: %s\n", stride_env.c_str(), exc.what());
            }
        }
        std::filesystem::path hg_path;
        const std::string hg_env = auth_.get_env_value("IGBT_HAND_GLOVE_ONNX");
        if (!hg_env.empty()) {
            hg_path = path_from_utf8(hg_env);
        } else if (!options_.data_dir.empty()) {
            hg_path = options_.data_dir / "models" / "nanodet_hand_glove.onnx";
        }
        std::error_code ec;
        if (!hg_path.empty() && std::filesystem::is_regular_file(hg_path, ec)) {
            std::string sidecar_sha;
            auto sha_path = hg_path;
            sha_path += ".sha256";
            std::vector<uint8_t> sha_bytes;
            if (std::filesystem::is_regular_file(sha_path, ec) && read_file_bytes(sha_path, sha_bytes)) {
                std::string raw(sha_bytes.begin(), sha_bytes.end());
                std::istringstream iss(raw);
                iss >> sidecar_sha;
                sidecar_sha = http_internal::to_lower_ascii(sidecar_sha);
            }
            try {
                camera_.load_hand_glove_onnx_model(hg_path, "nanodet-plus-m-auto", sidecar_sha);
            } catch (const std::exception& exc) {
                std::fprintf(stderr, "[StationHttpServer] Auto-load hand-glove ONNX skipped: %s\n", exc.what());
            }
        }
    } catch (const std::exception& exc) {
        std::fprintf(stderr, "[StationHttpServer] Hand-glove autoload skipped: %s\n", exc.what());
    }

    try {
        const auto runs = training_.find_verified_runs();
        for (const auto& run : runs) {
            try {
                load_verified_model_into_camera(
                    run.model_path,
                    run.artifact_format,
                    run.model_version,
                    run.sha256,
                    run.input_width,
                    run.input_height,
                    run.ood_calibration_path
                );
                return true;
            } catch (...) {
                continue;
            }
        }
    } catch (const std::exception& exc) {
        std::fprintf(stderr, "[StationHttpServer] Label model autoload skipped: %s\n", exc.what());
    }
    return false;
}

bool StationHttpServer::on_training_completed(const json& run_summary) {
    try {
        if (run_summary.contains("onnx_parity_ok") && run_summary["onnx_parity_ok"] == false) {
            return false;
        }
        if (run_summary.contains("artifact_verified") && run_summary["artifact_verified"] == false) {
            return false;
        }

        std::string path_str = run_summary.value("model_path", "");
        if (path_str.empty()) path_str = run_summary.value("onnx_path", "");
        std::string expected_sha = http_internal::to_lower_ascii(run_summary.value("sha256", ""));
        if (expected_sha.empty()) expected_sha = http_internal::to_lower_ascii(run_summary.value("onnx_sha256", ""));
        const std::string model_version = run_summary.value("model_version", "");
        if (path_str.empty() || expected_sha.empty() || model_version.empty()) {
            return false;
        }

        const std::string model_name = run_summary.value("model_name", "opencv-mlp-cpp-igbt");
        const std::string artifact_format = run_summary.value("artifact_format", "opencv_mlp");
        const int input_size = run_summary.contains("input_size")
                                   ? http_internal::parse_optional_input_size(run_summary["input_size"], kDefaultInputSize)
                                   : kDefaultInputSize;

        const auto model_path = path_from_utf8(path_str);
        std::vector<uint8_t> raw_bytes;
        if (!read_file_bytes(model_path, raw_bytes) || raw_bytes.empty()) {
            return false;
        }
        const std::string actual_sha = sha256_hex(raw_bytes);
        if (!constant_time_equals(actual_sha, expected_sha)) {
            return false;
        }

        load_verified_model_into_camera(model_path, artifact_format, model_version, expected_sha, input_size);
        try {
            red_rabbit_.trigger_challenge("MODEL_OR_OPTICS_CHANGE", "", "trainer-pipeline");
        } catch (const std::exception& exc) {
            std::fprintf(stderr, "[StationHttpServer] Post-training RedRabbit trigger skipped: %s\n", exc.what());
        }

        const double test_acc = run_summary.value("test_accuracy", 0.0) * 100.0;
        const int train_n = run_summary.value("train_samples", 0);
        const int val_n = run_summary.value("val_samples", 0);
        const int test_n = run_summary.value("test_samples", 0);
        std::ostringstream notes_oss;
        notes_oss << std::fixed << std::setprecision(1)
                  << "测试集准确率: " << test_acc << "% · 格式: " << artifact_format
                  << " · 样本(训练/验证/测试): " << train_n << "/" << val_n << "/" << test_n;

        db_.register_model(
            model_name,
            model_version,
            expected_sha,
            "reviewed",
            notes_oss.str(),
            "trainer-pipeline"
        );
        return true;
    } catch (const std::exception& exc) {
        std::fprintf(stderr, "[StationHttpServer] on_training_completed failed: %s\n", exc.what());
        return false;
    } catch (...) {
        std::fprintf(stderr, "[StationHttpServer] on_training_completed failed: unknown error\n");
        return false;
    }
}

}  // namespace igbt

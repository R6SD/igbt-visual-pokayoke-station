#include "http_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <regex>
#include <set>
#include <string>
#include <vector>

namespace igbt {

using http_internal::clean_optional_header;
using http_internal::get_int_query;
using http_internal::get_opt_header;
using http_internal::kMaxOnnxUploadBytes;
using http_internal::parse_json_body_or_throw;
using http_internal::parse_optional_input_size;
using http_internal::send_json;
using http_internal::to_lower_ascii;
using http_internal::wrap_handler;

namespace {

std::filesystem::path resolve_data_subpath_or_throw(
    const std::filesystem::path& data_dir,
    const std::string& raw_path,
    const char* err_code
) {
    if (raw_path.empty() || raw_path.find('\0') != std::string::npos || data_dir.empty()) {
        throw DatabaseHttpError(422, err_code);
    }
    const std::filesystem::path parsed = path_from_utf8(raw_path);
    for (const auto& comp : parsed) {
        if (comp == "..") {
            throw DatabaseHttpError(422, err_code);
        }
    }

    std::filesystem::path candidate = parsed;
    if (parsed.is_relative() && !parsed.has_root_name() && !parsed.has_root_directory()) {
        candidate = data_dir / "models" / parsed;
    }

    std::error_code ec;
    const auto base_canon = std::filesystem::weakly_canonical(data_dir, ec);
    if (ec) {
        throw DatabaseHttpError(422, err_code);
    }
    const auto target_canon = std::filesystem::weakly_canonical(candidate, ec);
    if (ec || target_canon == base_canon || !is_path_within(base_canon, target_canon)) {
        throw DatabaseHttpError(422, err_code);
    }
    return target_canon;
}

}  // namespace

void StationHttpServer::register_model_routes() {
    svr_.Post("/api/models", wrap_handler([this](const httplib::Request& req, httplib::Response& res) {
        const std::string actor = auth_.require_admin_token(get_opt_header(req, "X-Admin-Token"));
        const json body = parse_json_body_or_throw(req);
        if (!body.is_object()) throw DatabaseHttpError(422, "INVALID_MODEL_PAYLOAD");
        static const std::set<std::string> kAllowed = {
            "model_name", "model_version", "sha256", "license_status", "notes"
        };
        for (auto it = body.begin(); it != body.end(); ++it) {
            if (kAllowed.find(it.key()) == kAllowed.end()) {
                throw DatabaseHttpError(422, "EXTRA_FIELD_FORBIDDEN:" + it.key());
            }
        }
        if (!body.contains("model_name") || !body["model_name"].is_string() ||
            !body.contains("model_version") || !body["model_version"].is_string() ||
            !body.contains("sha256") || !body["sha256"].is_string()) {
            throw DatabaseHttpError(422, "MISSING_REQUIRED_MODEL_FIELDS");
        }
        std::string license_status = body.value("license_status", "unknown");
        std::string notes = body.value("notes", "");
        send_json(res, 200, db_.register_model(
            body["model_name"].get<std::string>(),
            body["model_version"].get<std::string>(),
            body["sha256"].get<std::string>(),
            license_status,
            notes,
            actor
        ));
    }));

    svr_.Get("/api/models", wrap_handler([this](const httplib::Request& req, httplib::Response& res) {
        send_json(res, 200, db_.list_models(get_int_query(req, "limit", 50)));
    }));

    svr_.Post("/api/models/import_onnx", wrap_handler([this](const httplib::Request& req, httplib::Response& res) {
        const std::string actor = auth_.require_admin_token(get_opt_header(req, "X-Admin-Token"));
        if (req.body.empty()) {
            throw DatabaseHttpError(400, "EMPTY_ONNX_MODEL_BODY");
        }
        if (req.body.size() > kMaxOnnxUploadBytes) {
            throw DatabaseHttpError(413, "ONNX_MODEL_EXCEEDS_MAX_SIZE");
        }

        std::string version_name;
        if (auto hv = clean_optional_header(get_opt_header(req, "X-Model-Version")); hv.has_value()) {
            version_name = *hv;
        } else if (req.has_param("version")) {
            version_name = req.get_param_value("version");
        } else if (req.has_param("model_version")) {
            version_name = req.get_param_value("model_version");
        }

        int input_size = kDefaultInputSize;
        if (auto hs = clean_optional_header(get_opt_header(req, "X-Input-Size"), 16); hs.has_value()) {
            input_size = parse_optional_input_size(json(*hs), kDefaultInputSize);
        } else if (req.has_param("input_size")) {
            input_size = parse_optional_input_size(json(req.get_param_value("input_size")), kDefaultInputSize);
        }

        int input_height = 0;
        if (auto hh = clean_optional_header(get_opt_header(req, "X-Input-Height"), 16); hh.has_value()) {
            input_height = parse_optional_input_size(json(*hh), 0);
        } else if (req.has_param("input_height")) {
            input_height = parse_optional_input_size(json(req.get_param_value("input_height")), 0);
        }

        json imported = training_.import_onnx_bytes(req.body, version_name, input_size, input_height);
        const std::string model_version = imported.value("model_version", "");
        const std::string model_name = imported.value("model_name", "onnx-imported-cpp-igbt");
        std::string sha = to_lower_ascii(imported.value("sha256", ""));
        if (sha.empty()) sha = to_lower_ascii(imported.value("onnx_sha256", ""));
        std::string path_str = imported.value("model_path", "");
        if (path_str.empty()) path_str = imported.value("onnx_path", "");
        const int actual_w = imported.value("input_width", imported.value("input_size", input_size));
        const int actual_h = imported.value("input_height", input_height > 0 ? input_height : actual_w);

        json load_info = load_verified_model_into_camera(
            path_from_utf8(path_str),
            "onnx",
            model_version,
            sha,
            actual_w,
            actual_h
        );
        red_rabbit_.trigger_challenge("MODEL_OR_OPTICS_CHANGE", "", actor);
        json reg = db_.register_model(
            model_name,
            model_version,
            sha,
            "reviewed",
            "外部导入 ONNX 模型 (OpenCV DNN C++20 校验通过)",
            actor
        );

        json out = imported;
        out["imported"] = true;
        out["activated"] = true;
        out["model_id"] = reg["model_id"];
        for (auto it = load_info.begin(); it != load_info.end(); ++it) {
            out[it.key()] = it.value();
        }
        send_json(res, 200, out);
    }));

    svr_.Post("/api/models/hand_glove/load", wrap_handler([this](const httplib::Request& req, httplib::Response& res) {
        const std::string actor = auth_.require_admin_token(get_opt_header(req, "X-Admin-Token"));
        const json body = parse_json_body_or_throw(req);
        if (!body.is_object() || !body.contains("onnx_path") || !body["onnx_path"].is_string()) {
            throw DatabaseHttpError(422, "INVALID_HAND_GLOVE_ONNX_PAYLOAD");
        }
        const std::string raw_path = body["onnx_path"].get<std::string>();
        if (raw_path.empty()) {
            throw DatabaseHttpError(422, "INVALID_HAND_GLOVE_ONNX_PAYLOAD");
        }
        const std::string model_version =
            (body.contains("model_version") && body["model_version"].is_string())
                ? body["model_version"].get<std::string>()
                : "nanodet-plus-m";
        const std::string expected_sha =
            (body.contains("expected_sha256") && body["expected_sha256"].is_string())
                ? to_lower_ascii(body["expected_sha256"].get<std::string>())
                : "";
        int frame_stride = 1;
        if (body.contains("frame_stride")) {
            if (!body["frame_stride"].is_number_integer()) {
                throw DatabaseHttpError(422, "INVALID_FRAME_STRIDE");
            }
            frame_stride = std::clamp(body["frame_stride"].get<int>(), 1, 8);
        }

        const std::filesystem::path target_path = resolve_data_subpath_or_throw(
            options_.data_dir, raw_path, "INVALID_MODEL_PATH"
        );
        try {
            const json st = camera_.load_hand_glove_onnx_model(target_path, model_version, expected_sha, frame_stride);
            red_rabbit_.trigger_challenge("MODEL_OR_OPTICS_CHANGE", "", actor);
            send_json(res, 200, json{
                {"loaded", true},
                {"hand_glove_detector", st}
            });
        } catch (const DatabaseHttpError&) {
            throw;
        } catch (const std::exception& exc) {
            const std::string msg = exc.what();
            if (msg.find("NOT_FOUND") != std::string::npos || msg.find("READ_FAILED") != std::string::npos) {
                throw DatabaseHttpError(404, msg);
            }
            if (msg.find("SHA256") != std::string::npos) {
                throw DatabaseHttpError(409, msg);
            }
            throw DatabaseHttpError(422, msg);
        }
    }));

    svr_.Get("/api/models/ood/status", wrap_handler([this](const httplib::Request&, httplib::Response& res) {
        send_json(res, 200, camera_.label_ood_status_json());
    }));

    svr_.Post("/api/models/ood/calibration", wrap_handler([this](const httplib::Request& req, httplib::Response& res) {
        const std::string actor = auth_.require_admin_token(get_opt_header(req, "X-Admin-Token"));
        const json body = parse_json_body_or_throw(req);
        if (!body.is_object()) {
            throw DatabaseHttpError(422, "INVALID_OOD_CALIBRATION_PAYLOAD");
        }

        const bool has_cal_path = body.contains("calibration_path") && body["calibration_path"].is_string();
        std::filesystem::path target_cal_path;
        if (has_cal_path) {
            target_cal_path = resolve_data_subpath_or_throw(
                options_.data_dir,
                body["calibration_path"].get<std::string>(),
                "INVALID_OOD_CALIBRATION_PATH"
            );
        }

        const json cur_status = camera_.label_ood_status_json();
        if (cur_status.value("model_kind", "heuristic") == "heuristic") {
            throw DatabaseHttpError(409, "NO_ACTIVE_NEURAL_MODEL");
        }

        json next_status;
        std::filesystem::path saved_cal_path;
        if (has_cal_path) {
            try {
                next_status = camera_.load_ood_calibration_file(target_cal_path);
            } catch (const std::invalid_argument& ex) {
                throw DatabaseHttpError(409, ex.what());
            } catch (const std::exception& ex) {
                const std::string msg = ex.what();
                if (msg.find("NOT_FOUND") != std::string::npos) {
                    throw DatabaseHttpError(404, msg);
                }
                if (msg.find("NO_ACTIVE_NEURAL_MODEL") != std::string::npos) {
                    throw DatabaseHttpError(409, msg);
                }
                throw DatabaseHttpError(422, msg);
            }
        } else {
            std::string parse_err;
            auto parsed = vision::OodCalibration::from_json(body, parse_err);
            if (!parsed.has_value()) {
                throw DatabaseHttpError(422, parse_err.empty() ? "INVALID_OOD_CALIBRATION_PAYLOAD" : parse_err);
            }
            try {
                next_status = camera_.load_ood_calibration(*parsed);
            } catch (const std::invalid_argument& ex) {
                throw DatabaseHttpError(409, ex.what());
            } catch (const std::exception& ex) {
                const std::string msg = ex.what();
                if (msg.find("NO_ACTIVE_NEURAL_MODEL") != std::string::npos) {
                    throw DatabaseHttpError(409, msg);
                }
                throw DatabaseHttpError(422, msg);
            }
            const std::string active_ver = cur_status.value("model_version", "");
            if (!active_ver.empty()) {
                try {
                    saved_cal_path = training_.save_ood_calibration_for_version(active_ver, *parsed);
                } catch (const std::exception& exc) {
                    std::fprintf(stderr, "[StationHttpServer] Save OOD calibration skipped: %s\n", exc.what());
                }
            }
        }

        red_rabbit_.trigger_challenge("MODEL_OR_OPTICS_CHANGE", "", actor);
        send_json(res, 200, json{
            {"loaded", true},
            {"calibration_path", path_to_utf8(saved_cal_path)},
            {"label_ood_classifier", next_status}
        });
    }));

    svr_.Post("/api/models/ood/calibrate", wrap_handler([this](const httplib::Request& req, httplib::Response& res) {
        const std::string actor = auth_.require_admin_token(get_opt_header(req, "X-Admin-Token"));
        const json cur_status = camera_.label_ood_status_json();
        if (cur_status.value("model_kind", "heuristic") == "heuristic") {
            throw DatabaseHttpError(409, "NO_ACTIVE_NEURAL_MODEL");
        }

        json body = json::object();
        if (!req.body.empty()) {
            try {
                body = json::parse(req.body);
            } catch (...) {
                throw DatabaseHttpError(422, "INVALID_JSON_BODY");
            }
            if (!body.is_object()) {
                throw DatabaseHttpError(422, "INVALID_OOD_CALIBRATE_PAYLOAD");
            }
        }

        double quantile = 0.98;
        if (body.contains("quantile")) {
            if (!body["quantile"].is_number() || body["quantile"].is_boolean()) {
                throw DatabaseHttpError(422, "INVALID_OOD_QUANTILE");
            }
            quantile = body["quantile"].get<double>();
            if (!std::isfinite(quantile) || quantile < 0.5 || quantile >= 1.0) {
                throw DatabaseHttpError(422, "INVALID_OOD_QUANTILE");
            }
        }

        double prob_threshold = 0.85;
        if (body.contains("prob_threshold")) {
            if (!body["prob_threshold"].is_number() || body["prob_threshold"].is_boolean()) {
                throw DatabaseHttpError(422, "INVALID_OOD_PROB_THRESHOLD");
            }
            prob_threshold = body["prob_threshold"].get<double>();
            if (!std::isfinite(prob_threshold) || prob_threshold < 0.0 || prob_threshold > 1.0) {
                throw DatabaseHttpError(422, "INVALID_OOD_PROB_THRESHOLD");
            }
        }

        double reg_lambda = 1e-3;
        if (body.contains("reg_lambda")) {
            if (!body["reg_lambda"].is_number() || body["reg_lambda"].is_boolean()) {
                throw DatabaseHttpError(422, "INVALID_OOD_REG_LAMBDA");
            }
            reg_lambda = body["reg_lambda"].get<double>();
            if (!std::isfinite(reg_lambda) || reg_lambda <= 0.0) {
                throw DatabaseHttpError(422, "INVALID_OOD_REG_LAMBDA");
            }
        }

        bool fit_temperature = true;
        if (body.contains("fit_temperature")) {
            if (!body["fit_temperature"].is_boolean()) {
                throw DatabaseHttpError(422, "INVALID_FIT_TEMPERATURE");
            }
            fit_temperature = body["fit_temperature"].get<bool>();
        }

        int max_per_class = 150;
        if (body.contains("max_samples_per_class")) {
            if (!body["max_samples_per_class"].is_number_integer()) {
                throw DatabaseHttpError(422, "INVALID_MAX_SAMPLES_PER_CLASS");
            }
            max_per_class = std::clamp(body["max_samples_per_class"].get<int>(), 1, 2000);
        }

        bool persist = true;
        if (body.contains("persist")) {
            if (!body["persist"].is_boolean()) {
                throw DatabaseHttpError(422, "INVALID_PERSIST_FLAG");
            }
            persist = body["persist"].get<bool>();
        }

        const auto crops = training_.collect_ood_calibration_crops(max_per_class);
        vision::OodCalibration cal;
        try {
            cal = camera_.calibrate_active_model_ood(
                crops, quantile, prob_threshold, reg_lambda, fit_temperature
            );
        } catch (const std::invalid_argument& ex) {
            throw DatabaseHttpError(422, ex.what());
        } catch (const std::exception& ex) {
            const std::string msg = ex.what();
            if (msg.find("NO_ACTIVE_NEURAL_MODEL") != std::string::npos) {
                throw DatabaseHttpError(409, msg);
            }
            throw DatabaseHttpError(422, msg);
        }

        std::filesystem::path saved_path;
        if (persist && !cal.model_version.empty()) {
            try {
                saved_path = training_.save_ood_calibration_for_version(cal.model_version, cal);
            } catch (const std::exception& exc) {
                std::fprintf(stderr, "[StationHttpServer] Persist calibrated OOD skipped: %s\n", exc.what());
            }
        }

        red_rabbit_.trigger_challenge("MODEL_OR_OPTICS_CHANGE", "", actor);
        send_json(res, 200, json{
            {"calibrated", true},
            {"calibration_path", path_to_utf8(saved_path)},
            {"calibration", cal.to_json(false)},
            {"label_ood_classifier", camera_.label_ood_status_json()}
        });
    }));

    svr_.Post("/api/models/ood/config", wrap_handler([this](const httplib::Request& req, httplib::Response& res) {
        const std::string actor = auth_.require_admin_token(get_opt_header(req, "X-Admin-Token"));
        const json body = parse_json_body_or_throw(req);
        if (!body.is_object()) {
            throw DatabaseHttpError(422, "INVALID_OOD_CONFIG_PAYLOAD");
        }

        const json cur = camera_.label_ood_status_json();
        const json cur_cfg = cur.value("gate_config", json::object());
        vision::OodGateConfig cfg{};
        cfg.gate_enabled = cur_cfg.value("gate_enabled", true);
        cfg.alarm_streak_threshold = cur_cfg.value("alarm_streak_threshold", 5);
        cfg.require_calibration_for_onnx = cur_cfg.value("require_calibration_for_onnx", false);
        if (cur_cfg.contains("prob_threshold_override") && cur_cfg["prob_threshold_override"].is_number()) {
            cfg.prob_threshold_override = cur_cfg["prob_threshold_override"].get<double>();
        }
        if (cur_cfg.contains("energy_threshold_override") && cur_cfg["energy_threshold_override"].is_number()) {
            cfg.energy_threshold_override = cur_cfg["energy_threshold_override"].get<double>();
        }
        if (cur_cfg.contains("mahalanobis_threshold_override") && cur_cfg["mahalanobis_threshold_override"].is_number()) {
            cfg.mahalanobis_threshold_override = cur_cfg["mahalanobis_threshold_override"].get<double>();
        }

        if (body.contains("gate_enabled")) {
            if (!body["gate_enabled"].is_boolean()) throw DatabaseHttpError(422, "INVALID_GATE_ENABLED");
            cfg.gate_enabled = body["gate_enabled"].get<bool>();
        }
        if (body.contains("alarm_streak_threshold")) {
            if (!body["alarm_streak_threshold"].is_number_integer()) throw DatabaseHttpError(422, "INVALID_ALARM_STREAK_THRESHOLD");
            const int v = body["alarm_streak_threshold"].get<int>();
            if (v < 1 || v > 30) throw DatabaseHttpError(422, "INVALID_ALARM_STREAK_THRESHOLD");
            cfg.alarm_streak_threshold = v;
        }
        if (body.contains("require_calibration_for_onnx")) {
            if (!body["require_calibration_for_onnx"].is_boolean()) throw DatabaseHttpError(422, "INVALID_REQUIRE_CALIBRATION_FLAG");
            cfg.require_calibration_for_onnx = body["require_calibration_for_onnx"].get<bool>();
        }
        if (body.contains("prob_threshold_override")) {
            if (body["prob_threshold_override"].is_null()) {
                cfg.prob_threshold_override.reset();
            } else if (body["prob_threshold_override"].is_number() && !body["prob_threshold_override"].is_boolean()) {
                const double v = body["prob_threshold_override"].get<double>();
                if (!std::isfinite(v) || v < 0.0 || v > 1.0) throw DatabaseHttpError(422, "INVALID_PROB_THRESHOLD_OVERRIDE");
                cfg.prob_threshold_override = v;
            } else {
                throw DatabaseHttpError(422, "INVALID_PROB_THRESHOLD_OVERRIDE");
            }
        }
        if (body.contains("energy_threshold_override")) {
            if (body["energy_threshold_override"].is_null()) {
                cfg.energy_threshold_override.reset();
            } else if (body["energy_threshold_override"].is_number() && !body["energy_threshold_override"].is_boolean()) {
                const double v = body["energy_threshold_override"].get<double>();
                if (!std::isfinite(v)) throw DatabaseHttpError(422, "INVALID_ENERGY_THRESHOLD_OVERRIDE");
                cfg.energy_threshold_override = v;
            } else {
                throw DatabaseHttpError(422, "INVALID_ENERGY_THRESHOLD_OVERRIDE");
            }
        }
        if (body.contains("mahalanobis_threshold_override")) {
            if (body["mahalanobis_threshold_override"].is_null()) {
                cfg.mahalanobis_threshold_override.reset();
            } else if (body["mahalanobis_threshold_override"].is_number() && !body["mahalanobis_threshold_override"].is_boolean()) {
                const double v = body["mahalanobis_threshold_override"].get<double>();
                if (!std::isfinite(v) || v < 0.0) throw DatabaseHttpError(422, "INVALID_MAHALANOBIS_THRESHOLD_OVERRIDE");
                cfg.mahalanobis_threshold_override = v;
            } else {
                throw DatabaseHttpError(422, "INVALID_MAHALANOBIS_THRESHOLD_OVERRIDE");
            }
        }

        const json st = camera_.set_ood_gate_config(cfg);
        red_rabbit_.trigger_challenge("MODEL_OR_OPTICS_CHANGE", "", actor);
        send_json(res, 200, json{{"updated", true}, {"label_ood_classifier", st}});
    }));

    svr_.Post("/api/models/:model_id/activate", wrap_handler([this](const httplib::Request& req, httplib::Response& res) {
        const std::string actor = auth_.require_admin_token(get_opt_header(req, "X-Admin-Token"));
        const std::string model_id = req.path_params.at("model_id");
        auto row_opt = db_.get_model_by_id(model_id);
        if (!row_opt.has_value()) {
            throw DatabaseHttpError(404, "MODEL_NOT_FOUND");
        }

        const std::string version = (*row_opt)["model_version"].get<std::string>();
        const std::string expected_sha = to_lower_ascii((*row_opt)["sha256"].get<std::string>());

        static const std::regex kVerRe("^[A-Za-z0-9._-]{1,80}$");
        if (version.empty() || version == "." || version == ".." ||
            version.find("..") != std::string::npos || !std::regex_match(version, kVerRe)) {
            throw DatabaseHttpError(404, "MODEL_ARTIFACT_UNAVAILABLE");
        }

        const auto runs_root = training_.runs_dir();
        const auto run_dir = runs_root / path_from_utf8(version);
        if (!is_path_within(runs_root, run_dir)) {
            throw DatabaseHttpError(404, "MODEL_ARTIFACT_UNAVAILABLE");
        }

        int input_size = kDefaultInputSize;
        int input_height = 0;
        std::string artifact_format;
        const auto metrics_path = run_dir / "metrics.json";
        std::vector<uint8_t> meta_bytes;
        if (read_file_bytes(metrics_path, meta_bytes) && !meta_bytes.empty()) {
            const json meta = json::parse(meta_bytes.begin(), meta_bytes.end(), nullptr, false);
            if (!meta.is_discarded() && meta.is_object()) {
                if (meta.contains("input_width")) {
                    input_size = parse_optional_input_size(meta["input_width"], kDefaultInputSize);
                } else if (meta.contains("input_size")) {
                    input_size = parse_optional_input_size(meta["input_size"], kDefaultInputSize);
                }
                if (meta.contains("input_height")) {
                    input_height = parse_optional_input_size(meta["input_height"], 0);
                }
                artifact_format = meta.value("artifact_format", "");
            }
        }

        std::error_code ec;
        const auto xml_candidate = run_dir / "label_classifier.xml";
        const auto onnx_candidate = run_dir / "label_classifier.onnx";
        std::filesystem::path chosen_path;
        std::string chosen_format;

        if (artifact_format == "opencv_mlp" && std::filesystem::is_regular_file(xml_candidate, ec)) {
            chosen_path = xml_candidate;
            chosen_format = "opencv_mlp";
        } else if (artifact_format == "onnx" && std::filesystem::is_regular_file(onnx_candidate, ec)) {
            chosen_path = onnx_candidate;
            chosen_format = "onnx";
        } else if (std::filesystem::is_regular_file(xml_candidate, ec)) {
            chosen_path = xml_candidate;
            chosen_format = "opencv_mlp";
        } else if (std::filesystem::is_regular_file(onnx_candidate, ec)) {
            chosen_path = onnx_candidate;
            chosen_format = "onnx";
        } else {
            throw DatabaseHttpError(404, "MODEL_ARTIFACT_UNAVAILABLE");
        }

        std::filesystem::path cal_candidate = run_dir / L"ood_calibration.json";
        if (!std::filesystem::is_regular_file(cal_candidate, ec)) {
            cal_candidate.clear();
        }

        json info = load_verified_model_into_camera(
            chosen_path, chosen_format, version, expected_sha, input_size, input_height, cal_candidate
        );
        red_rabbit_.trigger_challenge("MODEL_OR_OPTICS_CHANGE", "", actor);
        json resp{
            {"activated", true},
            {"mode", chosen_format == "opencv_mlp" ? "opencv_mlp" : "onnx_runtime"}
        };
        if (info.is_object()) {
            for (auto it = info.begin(); it != info.end(); ++it) {
                resp[it.key()] = it.value();
            }
        }
        send_json(res, 200, resp);
    }));

    svr_.Delete("/api/models/:model_id", wrap_handler([this](const httplib::Request& req, httplib::Response& res) {
        auth_.require_admin_token(get_opt_header(req, "X-Admin-Token"));
        const std::string model_id = req.path_params.at("model_id");
        const std::string active_ver = camera_.get_state_json().value("model_version", "");
        send_json(res, 200, db_.delete_model(model_id, active_ver));
    }));
}

}  // namespace igbt

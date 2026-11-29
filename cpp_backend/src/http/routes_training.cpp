#include "http_internal.hpp"

#include <algorithm>
#include <cmath>
#include <regex>
#include <set>
#include <string>
#include <vector>

namespace igbt {

using http_internal::clean_optional_header;
using http_internal::get_int_query;
using http_internal::get_opt_header;
using http_internal::is_all_digits;
using http_internal::kMaxEvidenceUploadBytes;
using http_internal::parse_json_body_or_throw;
using http_internal::send_json;
using http_internal::to_lower_ascii;
using http_internal::trim_mime_header;
using http_internal::validate_explicit_crop_box;
using http_internal::wrap_handler;

void StationHttpServer::register_training_routes() {
    svr_.Get("/api/dataset/summary", wrap_handler([this](const httplib::Request&, httplib::Response& res) {
        send_json(res, 200, training_.summary());
    }));

    svr_.Get("/api/dataset/samples", wrap_handler([this](const httplib::Request& req, httplib::Response& res) {
        std::string label = req.has_param("label") ? req.get_param_value("label") : "";
        std::string q = req.has_param("q") ? req.get_param_value("q") : "";
        int limit = get_int_query(req, "limit", 200);
        send_json(res, 200, training_.list_samples(label, q, limit));
    }));

    svr_.Get("/api/dataset/auto_capture", wrap_handler([this](const httplib::Request&, httplib::Response& res) {
        send_json(res, 200, camera_.get_auto_capture().to_json());
    }));

    svr_.Post("/api/dataset/auto_capture", wrap_handler([this](const httplib::Request& req, httplib::Response& res) {
        auth_.require_admin_token(get_opt_header(req, "X-Admin-Token"));
        const json body = parse_json_body_or_throw(req);
        if (!body.is_object()) {
            throw DatabaseHttpError(422, "INVALID_AUTO_CAPTURE_PAYLOAD");
        }

        AutoCaptureConfig cfg = camera_.get_auto_capture();
        if (body.contains("enabled")) {
            if (!body["enabled"].is_boolean()) throw DatabaseHttpError(422, "INVALID_ENABLED_FLAG");
            cfg.enabled = body["enabled"].get<bool>();
        }
        if (body.contains("every_n_frames") && !body["every_n_frames"].is_null()) {
            if (!body["every_n_frames"].is_number_integer() || body["every_n_frames"].is_boolean()) {
                throw DatabaseHttpError(422, "INVALID_EVERY_N_FRAMES");
            }
            int n = body["every_n_frames"].get<int>();
            if (n < 1 || n > 1000) throw DatabaseHttpError(422, "EVERY_N_FRAMES_OUT_OF_RANGE");
            cfg.every_n_frames = n;
        }
        if (body.contains("label") && !body["label"].is_null()) {
            if (!body["label"].is_string()) throw DatabaseHttpError(422, "INVALID_LABEL");
            std::string lbl = body["label"].get<std::string>();
            if (std::find(kAllDatasetLabels.begin(), kAllDatasetLabels.end(), lbl) == kAllDatasetLabels.end()) {
                throw DatabaseHttpError(422, "INVALID_SAMPLE_LABEL:" + lbl);
            }
            cfg.label = lbl;
        }
        if (body.contains("pipe_color") && !body["pipe_color"].is_null()) {
            if (!body["pipe_color"].is_string()) throw DatabaseHttpError(422, "INVALID_PIPE_COLOR");
            std::string col = body["pipe_color"].get<std::string>();
            if (col != "yellow" && col != "blue") {
                throw DatabaseHttpError(422, "INVALID_PIPE_COLOR:" + col);
            }
            cfg.pipe_color = col;
        }
        if (body.contains("physical_tube_id") && !body["physical_tube_id"].is_null()) {
            if (!body["physical_tube_id"].is_string()) throw DatabaseHttpError(422, "INVALID_PHYSICAL_TUBE_ID");
            std::string tid = body["physical_tube_id"].get<std::string>();
            cfg.physical_tube_id = tid.empty() ? "UNGROUPED" : tid;
        }
        if (body.contains("max_samples") && !body["max_samples"].is_null()) {
            if (!body["max_samples"].is_number_integer() || body["max_samples"].is_boolean()) {
                throw DatabaseHttpError(422, "INVALID_MAX_SAMPLES");
            }
            int m = body["max_samples"].get<int>();
            if (m < 1 || m > 10000) throw DatabaseHttpError(422, "MAX_SAMPLES_OUT_OF_RANGE");
            cfg.max_samples = m;
        }
        if (body.contains("min_diff_mad") && !body["min_diff_mad"].is_null()) {
            if (!body["min_diff_mad"].is_number() || body["min_diff_mad"].is_boolean()) {
                throw DatabaseHttpError(422, "INVALID_MIN_DIFF_MAD");
            }
            double mad = body["min_diff_mad"].get<double>();
            if (!std::isfinite(mad) || mad < 0.0 || mad > 255.0) {
                throw DatabaseHttpError(422, "MIN_DIFF_MAD_OUT_OF_RANGE");
            }
            cfg.min_diff_mad = mad;
        }
        if (cfg.enabled && body.value("reset_count", true)) {
            cfg.captured_count = 0;
        }

        send_json(res, 200, camera_.set_auto_capture(cfg).to_json());
    }));

    svr_.Post("/api/dataset/upload", wrap_handler([this](const httplib::Request& req, httplib::Response& res) {
        auth_.require_admin_token(get_opt_header(req, "X-Admin-Token"));

        auto raw_label = get_opt_header(req, "X-Sample-Label");
        if (!raw_label.has_value()) {
            throw DatabaseHttpError(422, "MISSING_X_SAMPLE_LABEL");
        }
        const std::string clean_label = clean_optional_header(raw_label, 64).value_or("");
        if (std::find(kAllDatasetLabels.begin(), kAllDatasetLabels.end(), clean_label) == kAllDatasetLabels.end()) {
            throw DatabaseHttpError(422, "INVALID_SAMPLE_LABEL:" + clean_label);
        }

        std::string clean_color = to_lower_ascii(
            clean_optional_header(get_opt_header(req, "X-Pipe-Color"), 32).value_or("yellow")
        );
        if (clean_color.empty()) clean_color = "yellow";
        if (clean_color != "yellow" && clean_color != "blue") {
            throw DatabaseHttpError(422, "INVALID_PIPE_COLOR:" + clean_color);
        }

        if (auto cl = get_opt_header(req, "Content-Length"); cl.has_value()) {
            if (!is_all_digits(*cl) || std::stoull(*cl) > kMaxEvidenceUploadBytes) {
                throw DatabaseHttpError(413, "SAMPLE_IMAGE_TOO_LARGE_OR_INVALID_LENGTH");
            }
        }
        if (req.body.empty()) {
            throw DatabaseHttpError(400, "EMPTY_SAMPLE_IMAGE_BODY");
        }
        if (req.body.size() > kMaxEvidenceUploadBytes) {
            throw DatabaseHttpError(413, "SAMPLE_IMAGE_EXCEEDS_MAX_SIZE");
        }

        const std::string mime = trim_mime_header(req.get_header_value("Content-Type"));
        if (!mime.empty() && mime != "image/jpeg" && mime != "image/jpg" &&
            mime != "image/png" && mime != "application/octet-stream") {
            throw DatabaseHttpError(415, "ONLY_JPEG_OR_PNG_SAMPLE_IS_ACCEPTED");
        }

        const bool is_jpeg = req.body.size() >= 2 &&
                             static_cast<uint8_t>(req.body[0]) == 0xFF &&
                             static_cast<uint8_t>(req.body[1]) == 0xD8;
        const bool is_png = req.body.size() >= 8 &&
                            req.body.compare(0, 8, "\x89PNG\r\n\x1a\n", 8) == 0;
        if (!(is_jpeg || is_png)) {
            throw DatabaseHttpError(415, "ONLY_VALID_JPEG_OR_PNG_BYTES_ACCEPTED");
        }

        const std::string tube_id = clean_optional_header(get_opt_header(req, "X-Tube-Id")).value_or("");
        const std::string batch_id = clean_optional_header(get_opt_header(req, "X-Batch-Id")).value_or("");
        send_json(res, 200, training_.upload_sample_bytes(req.body, clean_label, clean_color, tube_id, batch_id));
    }));

    svr_.Post("/api/dataset/capture", wrap_handler([this](const httplib::Request& req, httplib::Response& res) {
        auth_.require_admin_token(get_opt_header(req, "X-Admin-Token"));
        const json body = parse_json_body_or_throw(req);
        if (!body.is_object() || !body.contains("label") || !body["label"].is_string()) {
            throw DatabaseHttpError(422, "INVALID_DATASET_CAPTURE_PAYLOAD");
        }
        static const std::set<std::string> kAllowed = {
            "label", "pipe_color", "physical_tube_id", "batch_id", "box"
        };
        for (auto it = body.begin(); it != body.end(); ++it) {
            if (kAllowed.find(it.key()) == kAllowed.end()) {
                throw DatabaseHttpError(422, "EXTRA_FIELD_FORBIDDEN:" + it.key());
            }
        }

        const std::string label = body["label"].get<std::string>();
        if (std::find(kAllDatasetLabels.begin(), kAllDatasetLabels.end(), label) == kAllDatasetLabels.end()) {
            throw DatabaseHttpError(422, "INVALID_SAMPLE_LABEL:" + label);
        }
        std::string pipe_color = "yellow";
        if (body.contains("pipe_color") && !body["pipe_color"].is_null()) {
            if (!body["pipe_color"].is_string()) throw DatabaseHttpError(422, "INVALID_PIPE_COLOR");
            pipe_color = body["pipe_color"].get<std::string>();
            if (pipe_color != "yellow" && pipe_color != "blue") {
                throw DatabaseHttpError(422, "INVALID_PIPE_COLOR:" + pipe_color);
            }
        }
        std::string tube_id;
        if (body.contains("physical_tube_id") && !body["physical_tube_id"].is_null()) {
            if (!body["physical_tube_id"].is_string()) throw DatabaseHttpError(422, "INVALID_PHYSICAL_TUBE_ID");
            tube_id = body["physical_tube_id"].get<std::string>();
        }
        std::string batch_id;
        if (body.contains("batch_id") && !body["batch_id"].is_null()) {
            if (!body["batch_id"].is_string()) throw DatabaseHttpError(422, "INVALID_BATCH_ID");
            batch_id = body["batch_id"].get<std::string>();
        }
        std::optional<Box> explicit_box;
        if (body.contains("box")) {
            explicit_box = validate_explicit_crop_box(body["box"]);
        }

        auto snap = camera_.get_atomic_capture(explicit_box, true);
        if (!snap.has_frame() || snap.crop_bgr.empty()) {
            throw DatabaseHttpError(503, "当前未获取到实时摄像头画面");
        }

        json sample = training_.capture_sample(
            snap.frame_bgr,
            snap.crop_bgr,
            label,
            pipe_color,
            tube_id,
            batch_id,
            snap.crop_box
        );

        if (snap.frame_jpeg.empty()) {
            sample["evidence_archived"] = false;
            sample["evidence_error"] = "EVIDENCE_ENCODE_FAILED";
            send_json(res, 200, sample);
            return;
        }

        try {
            json arch = db_.archive_dataset_sample_evidence(
                snap.frame_jpeg,
                sample,
                label,
                pipe_color,
                snap.state,
                LiveCameraEngine::generate_live_cycle_id()
            );
            for (auto it = arch.begin(); it != arch.end(); ++it) {
                sample[it.key()] = it.value();
            }
        } catch (const std::exception& exc) {
            sample["evidence_archived"] = false;
            sample["evidence_error"] = std::string("EVIDENCE_ARCHIVE_FAILED:") + exc.what();
        }
        send_json(res, 200, sample);
    }));

    svr_.Post("/api/dataset/bootstrap", wrap_handler([this](const httplib::Request& req, httplib::Response& res) {
        auth_.require_admin_token(get_opt_header(req, "X-Admin-Token"));
        cv::Mat live_crop = camera_.get_tracked_crop_bgr();
        std::optional<cv::Mat> opt_crop;
        if (!live_crop.empty()) opt_crop = live_crop;
        send_json(res, 200, training_.bootstrap_standard_dataset(opt_crop));
    }));

    svr_.Post("/api/dataset/batch_delete", wrap_handler([this](const httplib::Request& req, httplib::Response& res) {
        auth_.require_admin_token(get_opt_header(req, "X-Admin-Token"));
        const json body = parse_json_body_or_throw(req);
        if (!body.is_object()) throw DatabaseHttpError(422, "INVALID_BATCH_DELETE_PAYLOAD");
        for (auto it = body.begin(); it != body.end(); ++it) {
            if (it.key() != "sample_ids" && it.key() != "label") {
                throw DatabaseHttpError(422, "EXTRA_FIELD_FORBIDDEN:" + it.key());
            }
        }

        std::vector<std::string> sample_ids;
        if (body.contains("sample_ids") && !body["sample_ids"].is_null()) {
            if (!body["sample_ids"].is_array()) throw DatabaseHttpError(422, "INVALID_SAMPLE_IDS");
            static const std::regex kSampleIdRe("^[A-Za-z0-9_-]{3,80}$");
            for (const auto& item : body["sample_ids"]) {
                if (!item.is_string()) throw DatabaseHttpError(422, "INVALID_SAMPLE_ID");
                std::string sid = item.get<std::string>();
                if (!std::regex_match(sid, kSampleIdRe)) {
                    throw DatabaseHttpError(422, "INVALID_SAMPLE_ID:" + sid);
                }
                sample_ids.push_back(std::move(sid));
            }
        }

        std::string label_filter;
        if (body.contains("label") && !body["label"].is_null()) {
            if (!body["label"].is_string()) throw DatabaseHttpError(422, "INVALID_LABEL");
            label_filter = body["label"].get<std::string>();
            if (std::find(kAllDatasetLabels.begin(), kAllDatasetLabels.end(), label_filter) == kAllDatasetLabels.end()) {
                throw DatabaseHttpError(422, "INVALID_SAMPLE_LABEL:" + label_filter);
            }
        }

        if (sample_ids.empty() && label_filter.empty()) {
            throw DatabaseHttpError(422, "MUST_SPECIFY_SAMPLE_IDS_OR_LABEL");
        }
        send_json(res, 200, training_.batch_delete_samples(sample_ids, label_filter));
    }));

    svr_.Post("/api/dataset/clear", wrap_handler([this](const httplib::Request& req, httplib::Response& res) {
        auth_.require_admin_token(get_opt_header(req, "X-Admin-Token"));
        send_json(res, 200, training_.clear_dataset());
    }));

    svr_.Get("/api/dataset/coco", wrap_handler([this](const httplib::Request&, httplib::Response& res) {
        const auto coco_path = training_.coco_json_path();
        std::vector<uint8_t> bytes;
        if (!read_file_bytes(coco_path, bytes) || bytes.empty()) {
            send_json(res, 200, json{
                {"images", json::array()},
                {"annotations", json::array()},
                {"categories", json::array()}
            });
            return;
        }
        res.status = 200;
        res.set_header("Content-Disposition", "attachment; filename=\"igbt_annotations_coco.json\"");
        res.set_content(reinterpret_cast<const char*>(bytes.data()), bytes.size(), "application/json; charset=utf-8");
    }));

    svr_.Get("/api/dataset/sample/:sample_id/image", wrap_handler([this](const httplib::Request& req, httplib::Response& res) {
        const std::string sample_id = req.path_params.at("sample_id");
        static const std::regex kSampleIdRe("^[A-Za-z0-9_-]{3,80}$");
        if (!std::regex_match(sample_id, kSampleIdRe)) {
            throw DatabaseHttpError(404, "SAMPLE_NOT_FOUND");
        }
        auto img_path = training_.get_sample_image_path(sample_id);
        std::vector<uint8_t> bytes;
        if (!img_path.has_value() || !read_file_bytes(*img_path, bytes) || bytes.empty()) {
            throw DatabaseHttpError(404, "SAMPLE_NOT_FOUND");
        }
        res.status = 200;
        res.set_header("Cache-Control", "no-store");
        res.set_content(reinterpret_cast<const char*>(bytes.data()), bytes.size(), "image/jpeg");
    }));

    svr_.Patch("/api/dataset/sample/:sample_id", wrap_handler([this](const httplib::Request& req, httplib::Response& res) {
        auth_.require_admin_token(get_opt_header(req, "X-Admin-Token"));
        const std::string sample_id = req.path_params.at("sample_id");
        const json body = parse_json_body_or_throw(req);
        if (!body.is_object()) throw DatabaseHttpError(422, "INVALID_SAMPLE_UPDATE_PAYLOAD");
        static const std::set<std::string> kAllowed = {
            "label", "physical_tube_id", "batch_id", "pipe_color"
        };
        for (auto it = body.begin(); it != body.end(); ++it) {
            if (kAllowed.find(it.key()) == kAllowed.end()) {
                throw DatabaseHttpError(422, "EXTRA_FIELD_FORBIDDEN:" + it.key());
            }
        }

        auto opt_str_field = [&](const char* k) -> std::optional<std::string> {
            if (!body.contains(k) || body[k].is_null()) return std::nullopt;
            if (!body[k].is_string()) throw DatabaseHttpError(422, std::string("INVALID_FIELD:") + k);
            return body[k].get<std::string>();
        };

        auto new_label = opt_str_field("label");
        if (new_label.has_value() &&
            std::find(kAllDatasetLabels.begin(), kAllDatasetLabels.end(), *new_label) == kAllDatasetLabels.end()) {
            throw DatabaseHttpError(422, "INVALID_SAMPLE_LABEL:" + *new_label);
        }
        auto new_color = opt_str_field("pipe_color");
        if (new_color.has_value() && *new_color != "yellow" && *new_color != "blue") {
            throw DatabaseHttpError(422, "INVALID_PIPE_COLOR:" + *new_color);
        }

        try {
            send_json(res, 200, training_.update_sample_annotation(
                sample_id,
                new_label,
                opt_str_field("physical_tube_id"),
                opt_str_field("batch_id"),
                new_color
            ));
        } catch (const std::out_of_range&) {
            throw DatabaseHttpError(404, "SAMPLE_NOT_FOUND");
        }
    }));

    svr_.Delete("/api/dataset/sample/:sample_id", wrap_handler([this](const httplib::Request& req, httplib::Response& res) {
        auth_.require_admin_token(get_opt_header(req, "X-Admin-Token"));
        try {
            send_json(res, 200, training_.delete_sample(req.path_params.at("sample_id")));
        } catch (const std::out_of_range&) {
            throw DatabaseHttpError(404, "SAMPLE_NOT_FOUND");
        }
    }));

    svr_.Post("/api/dataset/sample/:sample_id/relabel", wrap_handler([this](const httplib::Request& req, httplib::Response& res) {
        auth_.require_admin_token(get_opt_header(req, "X-Admin-Token"));
        const std::string sample_id = req.path_params.at("sample_id");
        const json body = parse_json_body_or_throw(req);
        if (!body.is_object() || !body.contains("label") || !body["label"].is_string()) {
            throw DatabaseHttpError(422, "INVALID_RELABEL_PAYLOAD");
        }
        static const std::set<std::string> kAllowed = {"label", "physical_tube_id", "batch_id", "pipe_color"};
        for (auto it = body.begin(); it != body.end(); ++it) {
            if (kAllowed.find(it.key()) == kAllowed.end()) {
                throw DatabaseHttpError(422, "EXTRA_FIELD_FORBIDDEN:" + it.key());
            }
        }
        const std::string new_label = body["label"].get<std::string>();
        if (std::find(kAllDatasetLabels.begin(), kAllDatasetLabels.end(), new_label) == kAllDatasetLabels.end()) {
            throw DatabaseHttpError(422, "INVALID_SAMPLE_LABEL:" + new_label);
        }
        auto opt_str = [&](const char* k) -> std::optional<std::string> {
            if (!body.contains(k) || body[k].is_null()) return std::nullopt;
            if (!body[k].is_string()) throw DatabaseHttpError(422, std::string("INVALID_FIELD:") + k);
            return body[k].get<std::string>();
        };
        auto new_color = opt_str("pipe_color");
        if (new_color.has_value() && *new_color != "yellow" && *new_color != "blue") {
            throw DatabaseHttpError(422, "INVALID_PIPE_COLOR:" + *new_color);
        }
        try {
            send_json(res, 200, training_.update_sample_annotation(
                sample_id,
                new_label,
                opt_str("physical_tube_id"),
                opt_str("batch_id"),
                new_color
            ));
        } catch (const std::out_of_range&) {
            throw DatabaseHttpError(404, "SAMPLE_NOT_FOUND");
        }
    }));

    svr_.Get("/api/dataset/inbox", wrap_handler([this](const httplib::Request& req, httplib::Response& res) {
        const int limit = get_int_query(req, "limit", 100);
        send_json(res, 200, training_.list_inbox_items(limit));
    }));

    svr_.Get("/api/dataset/inbox/:item_id/image", wrap_handler([this](const httplib::Request& req, httplib::Response& res) {
        const std::string item_id = req.path_params.at("item_id");
        static const std::regex kIdRe("^[A-Za-z0-9_-]{3,80}$");
        if (!std::regex_match(item_id, kIdRe)) {
            throw DatabaseHttpError(404, "INBOX_ITEM_NOT_FOUND");
        }
        auto img_path = training_.get_inbox_image_path(item_id);
        std::vector<uint8_t> bytes;
        if (!img_path.has_value() || !read_file_bytes(*img_path, bytes) || bytes.empty()) {
            throw DatabaseHttpError(404, "INBOX_ITEM_NOT_FOUND");
        }
        res.status = 200;
        res.set_header("Cache-Control", "no-store");
        res.set_content(reinterpret_cast<const char*>(bytes.data()), bytes.size(), "image/jpeg");
    }));

    svr_.Post("/api/dataset/inbox/capture", wrap_handler([this](const httplib::Request& req, httplib::Response& res) {
        auth_.require_admin_token(get_opt_header(req, "X-Admin-Token"));
        json body = req.body.empty() ? json::object() : parse_json_body_or_throw(req);
        if (!body.is_object()) throw DatabaseHttpError(422, "INVALID_INBOX_CAPTURE_PAYLOAD");
        static const std::set<std::string> kAllowed = {"reason", "pipe_color", "box"};
        for (auto it = body.begin(); it != body.end(); ++it) {
            if (kAllowed.find(it.key()) == kAllowed.end()) {
                throw DatabaseHttpError(422, "EXTRA_FIELD_FORBIDDEN:" + it.key());
            }
        }
        std::optional<Box> explicit_box;
        if (body.contains("box")) {
            explicit_box = validate_explicit_crop_box(body["box"]);
        }
        auto snap = camera_.get_atomic_capture(explicit_box, true);
        if (!snap.has_frame() || snap.crop_bgr.empty()) {
            throw DatabaseHttpError(503, "当前未获取到实时摄像头画面");
        }
        const std::string reason = body.value("reason", std::string("MANUAL_INBOX_FLAG"));
        const std::string pred = snap.state.is_object() ? snap.state.value("label_status", std::string("unknown")) : "unknown";
        const double conf = (snap.state.is_object() && snap.state.contains("label_confidence") &&
                             snap.state["label_confidence"].is_number())
                                ? snap.state["label_confidence"].get<double>()
                                : 0.0;
        std::string pipe_color = body.contains("pipe_color") && body["pipe_color"].is_string()
                                     ? body["pipe_color"].get<std::string>()
                                     : (snap.state.is_object() ? snap.state.value("pipe_color", std::string("yellow")) : "yellow");
        if (pipe_color != "yellow" && pipe_color != "blue") pipe_color = "yellow";
        send_json(res, 200, training_.enqueue_inbox_item(
            snap.crop_bgr, pred, conf, reason, pipe_color, snap.crop_box
        ));
    }));

    svr_.Post("/api/dataset/inbox/:item_id/approve", wrap_handler([this](const httplib::Request& req, httplib::Response& res) {
        auth_.require_admin_token(get_opt_header(req, "X-Admin-Token"));
        const std::string item_id = req.path_params.at("item_id");
        const json body = parse_json_body_or_throw(req);
        if (!body.is_object() || !body.contains("label") || !body["label"].is_string()) {
            throw DatabaseHttpError(422, "INVALID_INBOX_APPROVE_PAYLOAD");
        }
        static const std::set<std::string> kAllowed = {
            "label", "physical_tube_id", "batch_id", "pipe_color"
        };
        for (auto it = body.begin(); it != body.end(); ++it) {
            if (kAllowed.find(it.key()) == kAllowed.end()) {
                throw DatabaseHttpError(422, "EXTRA_FIELD_FORBIDDEN:" + it.key());
            }
        }
        const std::string label = body["label"].get<std::string>();
        if (std::find(kAllDatasetLabels.begin(), kAllDatasetLabels.end(), label) == kAllDatasetLabels.end()) {
            throw DatabaseHttpError(422, "INVALID_SAMPLE_LABEL:" + label);
        }
        std::string pipe_color;
        if (body.contains("pipe_color") && !body["pipe_color"].is_null()) {
            if (!body["pipe_color"].is_string()) throw DatabaseHttpError(422, "INVALID_PIPE_COLOR");
            pipe_color = body["pipe_color"].get<std::string>();
            if (!pipe_color.empty() && pipe_color != "yellow" && pipe_color != "blue") {
                throw DatabaseHttpError(422, "INVALID_PIPE_COLOR:" + pipe_color);
            }
        }
        std::string tube_id;
        if (body.contains("physical_tube_id") && !body["physical_tube_id"].is_null()) {
            if (!body["physical_tube_id"].is_string()) throw DatabaseHttpError(422, "INVALID_PHYSICAL_TUBE_ID");
            tube_id = body["physical_tube_id"].get<std::string>();
        }
        std::string batch_id;
        if (body.contains("batch_id") && !body["batch_id"].is_null()) {
            if (!body["batch_id"].is_string()) throw DatabaseHttpError(422, "INVALID_BATCH_ID");
            batch_id = body["batch_id"].get<std::string>();
        }
        try {
            send_json(res, 200, training_.approve_inbox_item(item_id, label, pipe_color, tube_id, batch_id));
        } catch (const std::out_of_range&) {
            throw DatabaseHttpError(404, "INBOX_ITEM_NOT_FOUND");
        }
    }));

    svr_.Delete("/api/dataset/inbox/:item_id", wrap_handler([this](const httplib::Request& req, httplib::Response& res) {
        auth_.require_admin_token(get_opt_header(req, "X-Admin-Token"));
        try {
            send_json(res, 200, training_.dismiss_inbox_item(req.path_params.at("item_id")));
        } catch (const std::out_of_range&) {
            throw DatabaseHttpError(404, "INBOX_ITEM_NOT_FOUND");
        }
    }));

    svr_.Get("/api/training/status", wrap_handler([this](const httplib::Request&, httplib::Response& res) {
        send_json(res, 200, training_.status());
    }));

    svr_.Post("/api/training/start", wrap_handler([this](const httplib::Request& req, httplib::Response& res) {
        auth_.require_admin_token(get_opt_header(req, "X-Admin-Token"));
        json body = req.body.empty() ? json::object() : parse_json_body_or_throw(req);
        if (!body.is_object()) throw DatabaseHttpError(422, "INVALID_TRAINING_PAYLOAD");
        static const std::set<std::string> kAllowed = {
            "epochs", "input_size", "batch_size", "learning_rate", "resume_from_latest", "use_augmentation"
        };
        for (auto it = body.begin(); it != body.end(); ++it) {
            if (kAllowed.find(it.key()) == kAllowed.end()) {
                throw DatabaseHttpError(422, "EXTRA_FIELD_FORBIDDEN:" + it.key());
            }
        }

        auto get_int_bounded = [&](const char* k, int def_v, int min_v, int max_v) -> int {
            if (!body.contains(k)) return def_v;
            if (!body[k].is_number_integer() || body[k].is_boolean()) {
                throw DatabaseHttpError(422, std::string("INVALID_INT_FIELD:") + k);
            }
            int v = body[k].get<int>();
            if (v < min_v || v > max_v) {
                throw DatabaseHttpError(422, std::string("FIELD_OUT_OF_RANGE:") + k);
            }
            return v;
        };

        const int epochs = get_int_bounded("epochs", 8, 2, 50);
        const int input_size = get_int_bounded("input_size", kDefaultInputSize, 64, 320);
        const int batch_size = get_int_bounded("batch_size", 8, 2, 64);

        double lr = 0.0025;
        if (body.contains("learning_rate")) {
            if (!body["learning_rate"].is_number() || body["learning_rate"].is_boolean()) {
                throw DatabaseHttpError(422, "INVALID_LEARNING_RATE");
            }
            lr = body["learning_rate"].get<double>();
            if (!std::isfinite(lr) || lr <= 0.0 || lr > 0.1) {
                throw DatabaseHttpError(422, "LEARNING_RATE_OUT_OF_RANGE");
            }
        }

        bool resume_from_latest = true;
        if (body.contains("resume_from_latest")) {
            if (!body["resume_from_latest"].is_boolean()) throw DatabaseHttpError(422, "INVALID_RESUME_FLAG");
            resume_from_latest = body["resume_from_latest"].get<bool>();
        }
        bool use_augmentation = true;
        if (body.contains("use_augmentation")) {
            if (!body["use_augmentation"].is_boolean()) throw DatabaseHttpError(422, "INVALID_AUGMENTATION_FLAG");
            use_augmentation = body["use_augmentation"].get<bool>();
        }

        try {
            json started = training_.start_training(
                epochs,
                input_size,
                batch_size,
                lr,
                resume_from_latest,
                use_augmentation,
                [this](const json& summary) { return on_training_completed(summary); }
            );
            send_json(res, 200, started);
        } catch (const std::exception& exc) {
            throw DatabaseHttpError(422, exc.what());
        }
    }));
}

}  // namespace igbt

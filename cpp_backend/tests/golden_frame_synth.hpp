#pragma once

#include "igbt/common.hpp"

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

namespace igbt::golden {

struct GoldenSliceSpec {
    std::string filename;
    std::string kind;
    std::string description;
};

inline std::vector<uint8_t> encode_png_bytes(const cv::Mat& bgr) {
    std::vector<uint8_t> out;
    if (bgr.empty() || !cv::imencode(".png", bgr, out)) {
        throw std::runtime_error("Failed to encode golden PNG frame");
    }
    return out;
}

inline cv::Mat load_png_utf8(const std::filesystem::path& file_path, std::string* out_sha256 = nullptr) {
    std::vector<uint8_t> bytes;
    if (!read_file_bytes(file_path, bytes) || bytes.empty()) {
        throw std::runtime_error("Missing golden PNG file: " + path_to_utf8(file_path));
    }
    if (out_sha256 != nullptr) *out_sha256 = sha256_hex(bytes);
    cv::Mat decoded = cv::imdecode(bytes, cv::IMREAD_COLOR);
    if (decoded.empty() || decoded.cols != kDefaultCameraWidth || decoded.rows != kDefaultCameraHeight) {
        throw std::runtime_error("Invalid golden 720P PNG file: " + path_to_utf8(file_path));
    }
    return decoded;
}

inline cv::Mat make_clean_desk_bg() {
    cv::Mat img(kDefaultCameraHeight, kDefaultCameraWidth, CV_8UC3, cv::Scalar(96, 100, 104));
    for (int y = 0; y < img.rows; y += 8) {
        cv::line(img, cv::Point(0, y), cv::Point(img.cols, y), cv::Scalar(106, 110, 114), 1);
    }
    for (int x = 0; x < img.cols; x += 48) {
        cv::line(img, cv::Point(x, 0), cv::Point(x, img.rows), cv::Scalar(90, 94, 98), 1);
    }
    return img;
}

inline void draw_glove_pair(cv::Mat& img, const std::string& glove_style) {
    const int w = img.cols, h = img.rows;
    const cv::Rect left_r(static_cast<int>(0.17 * w), static_cast<int>(0.47 * h),
                          static_cast<int>(0.09 * w), static_cast<int>(0.30 * h));
    const cv::Rect right_r(static_cast<int>(0.74 * w), static_cast<int>(0.47 * h),
                           static_cast<int>(0.09 * w), static_cast<int>(0.30 * h));
    if (glove_style == "esd_white" || glove_style == "esd_gray") {
        const cv::Scalar c = (glove_style == "esd_white") ? cv::Scalar(235, 238, 240) : cv::Scalar(146, 148, 150);
        cv::rectangle(img, left_r, c, cv::FILLED);
        cv::rectangle(img, right_r, c, cv::FILLED);
    } else if (glove_style == "esd_black") {
        for (const auto& r : {left_r, right_r}) {
            for (int y = r.y; y < r.y + r.height; ++y) {
                for (int x = r.x; x < r.x + r.width; ++x) {
                    const uint8_t v = (((x / 3) + (y / 3)) % 2 == 0) ? 14 : 42;
                    img.at<cv::Vec3b>(y, x) = cv::Vec3b(v, v, v);
                }
            }
        }
    }
}

inline cv::Mat make_golden_scene(const std::string& kind) {
    if (kind == "bg_clean") return make_clean_desk_bg();
    cv::Mat img = make_clean_desk_bg();
    const int w = img.cols, h = img.rows;
    const cv::Rect tube_rect(static_cast<int>(0.16 * w), static_cast<int>(0.425 * h),
                             static_cast<int>(0.68 * w), static_cast<int>(0.15 * h));
    if (kind == "asym_left_bright" || kind == "asym_right_bright_flip") {
        const int tw3 = tube_rect.width / 3;
        cv::rectangle(img, tube_rect, cv::Scalar(30, 170, 210), cv::FILLED);
        cv::rectangle(img, cv::Rect(tube_rect.x, tube_rect.y, tw3, tube_rect.height),
                      cv::Scalar(130, 220, 245), cv::FILLED);
        cv::rectangle(img, cv::Rect(tube_rect.x + tube_rect.width - tw3, tube_rect.y, tw3, tube_rect.height),
                      cv::Scalar(15, 105, 130), cv::FILLED);
        cv::rectangle(img, tube_rect, cv::Scalar(20, 110, 150), 2);
    } else {
        cv::rectangle(img, tube_rect, cv::Scalar(35, 185, 225), cv::FILLED);
        cv::rectangle(img, tube_rect, cv::Scalar(25, 125, 165), 3);
    }

    const cv::Rect label_rect(static_cast<int>(0.39 * w), static_cast<int>(0.432 * h),
                              static_cast<int>(0.22 * w), static_cast<int>(0.136 * h));
    if (kind == "esd_gray" || kind == "esd_black") {
        draw_glove_pair(img, kind);
    } else if (kind == "asym_left_bright" || kind == "asym_right_bright_flip") {
        cv::rectangle(img, cv::Rect(static_cast<int>(0.21 * w), static_cast<int>(0.53 * h),
                                    static_cast<int>(0.08 * w), static_cast<int>(0.23 * h)),
                      cv::Scalar(146, 148, 150), cv::FILLED);
        cv::rectangle(img, cv::Rect(static_cast<int>(0.71 * w), static_cast<int>(0.53 * h),
                                    static_cast<int>(0.08 * w), static_cast<int>(0.23 * h)),
                      cv::Scalar(146, 148, 150), cv::FILLED);
    } else if (kind != "bare_hand_touch") {
        draw_glove_pair(img, "esd_white");
    }

    if (kind == "yellow_absent") {
        for (int x = label_rect.x + 8; x < label_rect.x + label_rect.width - 8; x += 12) {
            cv::rectangle(img, cv::Rect(x, label_rect.y + 12, 7, label_rect.height - 24),
                          cv::Scalar(32, 165, 205), cv::FILLED);
            cv::rectangle(img, cv::Rect(x, label_rect.y + 12, 7, label_rect.height - 24),
                          cv::Scalar(20, 120, 155), 1);
        }
    } else if (kind == "yellow_covered") {
        cv::rectangle(img, label_rect, cv::Scalar(42, 48, 200), cv::FILLED);
        for (int x = label_rect.x + 10; x < label_rect.x + label_rect.width - 10; x += 10) {
            cv::line(img, cv::Point(x, label_rect.y + 6), cv::Point(x, label_rect.y + label_rect.height - 6),
                     cv::Scalar(18, 24, 110), 2);
        }
    } else if (kind == "ood_anomalous_tube") {
        cv::rectangle(img, label_rect, cv::Scalar(115, 115, 115), cv::FILLED);
        for (int x = label_rect.x + 8; x < label_rect.x + label_rect.width - 8; x += 8) {
            cv::line(img, cv::Point(x, label_rect.y + 8), cv::Point(x, label_rect.y + label_rect.height - 8),
                     cv::Scalar(80, 85, 90), 2);
            cv::line(img, cv::Point(x + 4, label_rect.y + 8), cv::Point(x + 4, label_rect.y + label_rect.height - 8),
                     cv::Scalar(150, 155, 160), 2);
        }
    } else {
        cv::rectangle(img, label_rect, cv::Scalar(228, 230, 232), cv::FILLED);
        const bool is_x = (kind == "yellow_crossed_out");
        if (is_x) {
            for (int x = label_rect.x + 14; x < label_rect.x + label_rect.width - 14; x += 22) {
                cv::rectangle(img, cv::Rect(x, label_rect.y + 10, 5, label_rect.height - 20),
                              cv::Scalar(24, 26, 28), cv::FILLED);
            }
            const cv::Scalar mark_c(20, 22, 25);
            cv::line(img, cv::Point(label_rect.x + 10, label_rect.y + 8),
                     cv::Point(label_rect.x + label_rect.width - 10, label_rect.y + label_rect.height - 8),
                     mark_c, 12);
            cv::line(img, cv::Point(label_rect.x + label_rect.width - 10, label_rect.y + 8),
                     cv::Point(label_rect.x + 10, label_rect.y + label_rect.height - 8),
                     mark_c, 12);
        } else {
            for (int r = 0; r < 4; ++r) {
                const int ly = label_rect.y + 16 + r * 18;
                if (ly + 4 < label_rect.y + label_rect.height - 8) {
                    for (int c = 0; c < 11; ++c) {
                        const int lx = label_rect.x + 14 + c * 22;
                        if (lx + 6 < label_rect.x + label_rect.width - 10) {
                            cv::rectangle(img, cv::Rect(lx, ly, 6, 4), cv::Scalar(68, 72, 76), cv::FILLED);
                        }
                    }
                }
            }
        }
    }

    if (kind == "yellow_contact") {
        cv::rectangle(img, cv::Rect(static_cast<int>(0.46 * w), static_cast<int>(0.44 * h),
                                    static_cast<int>(0.18 * w), static_cast<int>(0.34 * h)),
                      cv::Scalar(235, 238, 240), cv::FILLED);
    } else if (kind == "strong_glare") {
        cv::rectangle(img, cv::Rect(label_rect.x, label_rect.y, label_rect.width, label_rect.height / 2),
                      cv::Scalar(255, 255, 255), cv::FILLED);
    } else if (kind == "bare_hand_touch") {
        cv::rectangle(img, cv::Rect(static_cast<int>(0.38 * w), static_cast<int>(0.44 * h),
                                    static_cast<int>(0.16 * w), static_cast<int>(0.30 * h)),
                      cv::Scalar(132, 162, 212), cv::FILLED);
    } else if (kind == "tube_align_blinded") {
        cv::rectangle(img, cv::Rect(static_cast<int>(0.28 * w), static_cast<int>(0.38 * h),
                                    static_cast<int>(0.44 * w), static_cast<int>(0.24 * h)),
                      cv::Scalar(255, 255, 255), cv::FILLED);
    } else if (kind == "asym_right_bright_flip") {
        cv::Mat flipped;
        cv::flip(img, flipped, 1);
        return flipped;
    }
    return img;
}

inline std::vector<GoldenSliceSpec> golden_slice_specs() {
    return {
        {"00_bg_clean.png", "bg_clean", "Clean ESD workbench background"},
        {"01_yellow_complete.png", "yellow_complete", "Yellow tube + white ESD gloves + complete label"},
        {"02_yellow_contact.png", "yellow_contact", "Yellow tube + white glove contacting central label ROI"},
        {"03_yellow_crossed_out.png", "yellow_crossed_out", "Yellow tube + Class A crossed-out label"},
        {"04_yellow_covered.png", "yellow_covered", "Yellow tube + Class B opaque craft-tape covered label"},
        {"05_yellow_absent.png", "yellow_absent", "Yellow tube + Class C / initial absent label"},
        {"06_strong_glare_invalid.png", "strong_glare", "Specular glare over label ROI (VIEW_INVALID)"},
        {"07_asym_left_bright.png", "asym_left_bright", "Asymmetric tube bright-left baseline"},
        {"08_asym_right_bright_flip.png", "asym_right_bright_flip", "180-deg horizontally flipped tube (TUBE_SWAP_SUSPECTED)"},
        {"09_esd_gray_glove.png", "esd_gray", "Gray ESD gloves in grip zones"},
        {"10_esd_black_glove.png", "esd_black", "Carbon-textured black ESD gloves in grip zones"},
        {"11_bare_hand_touch.png", "bare_hand_touch", "Bare skin hand touching tube in work zone"},
        {"12_tube_align_blinded.png", "tube_align_blinded", "Midband specular blind triggering TUBE_ALIGN_FAIL"},
        {"13_ood_anomalous_tube.png", "ood_anomalous_tube", "Anomalous OOD label pattern"},
    };
}

inline std::vector<uint8_t> build_golden_dual_onnx(int in_w, int in_h) {
    auto pb_varint = [](std::vector<uint8_t>& out, uint64_t v) {
        while (v >= 0x80ULL) {
            out.push_back(static_cast<uint8_t>((v & 0x7FULL) | 0x80ULL));
            v >>= 7;
        }
        out.push_back(static_cast<uint8_t>(v));
    };
    auto pb_tag = [&](std::vector<uint8_t>& out, int field, int wire) {
        pb_varint(out, static_cast<uint64_t>((field << 3) | wire));
    };
    auto pb_bytes = [&](std::vector<uint8_t>& out, int field, const void* data, std::size_t len) {
        pb_tag(out, field, 2);
        pb_varint(out, len);
        const auto* p = static_cast<const uint8_t*>(data);
        out.insert(out.end(), p, p + len);
    };
    auto pb_str = [&](std::vector<uint8_t>& out, int field, const std::string& s) {
        pb_bytes(out, field, s.data(), s.size());
    };
    auto pb_int64 = [&](std::vector<uint8_t>& out, int field, int64_t v) {
        pb_tag(out, field, 0);
        pb_varint(out, static_cast<uint64_t>(v));
    };
    auto pb_attr_int = [&](const std::string& name, int64_t val) {
        std::vector<uint8_t> b;
        pb_str(b, 1, name);
        pb_int64(b, 3, val);
        pb_int64(b, 20, 2);
        return b;
    };
    auto pb_tensor_f32 = [&](const std::string& name, const std::vector<int64_t>& dims, const std::vector<float>& vals) {
        std::vector<uint8_t> b;
        for (int64_t d : dims) pb_int64(b, 1, d);
        pb_int64(b, 2, 1);
        pb_str(b, 8, name);
        pb_bytes(b, 9, vals.data(), vals.size() * sizeof(float));
        return b;
    };
    auto pb_value_info = [&](const std::string& name, const std::vector<int64_t>& dims) {
        std::vector<uint8_t> shape;
        for (int64_t d : dims) {
            std::vector<uint8_t> dim;
            pb_int64(dim, 1, d);
            pb_bytes(shape, 1, dim.data(), dim.size());
        }
        std::vector<uint8_t> tp, type_p, vi;
        pb_int64(tp, 1, 1);
        pb_bytes(tp, 2, shape.data(), shape.size());
        pb_bytes(type_p, 1, tp.data(), tp.size());
        pb_str(vi, 1, name);
        pb_bytes(vi, 2, type_p.data(), type_p.size());
        return vi;
    };
    auto pb_node = [&](const std::string& op, const std::string& name,
                       const std::vector<std::string>& inputs, const std::vector<std::string>& outputs,
                       const std::vector<std::vector<uint8_t>>& attrs = {}) {
        std::vector<uint8_t> n;
        for (const auto& i : inputs) pb_str(n, 1, i);
        for (const auto& o : outputs) pb_str(n, 2, o);
        pb_str(n, 3, name);
        pb_str(n, 4, op);
        for (const auto& a : attrs) pb_bytes(n, 5, a.data(), a.size());
        return n;
    };

    const std::vector<float> w1 = {
        1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.5f, 0.5f, 0.5f,
        0.5f, -0.5f, 0.0f, 0.0f, 0.5f, -0.5f, 0.5f, 0.0f, -0.5f, -0.25f, 0.5f, -0.25f
    };
    const std::vector<float> b1(8, 0.0f);
    // blobFromImage swaps BGR->RGB: c0=R, c1=G, c2=B in [0..1]
    const std::vector<float> w2 = {
        3.0f,  3.0f,  3.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,   // complete (bright white)
       -3.0f, -3.0f, -3.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,   // crossed_out (dark)
        4.0f, -3.0f, -2.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,   // covered (crimson tape R>>G,B)
        1.0f,  3.0f, -4.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,   // absent (yellow tube R,G>>B)
    };
    const std::vector<float> b2 = {-4.5f, 1.8f, -1.0f, -1.2f};

    std::vector<uint8_t> graph;
    for (const auto& nd : {
             pb_node("GlobalAveragePool", "gap", {"input"}, {"gap_out"}),
             pb_node("Flatten", "flat", {"gap_out"}, {"flat_out"}, {pb_attr_int("axis", 1)}),
             pb_node("Gemm", "penultimate_feat", {"flat_out", "W1", "B1"}, {"penultimate_feat"}, {pb_attr_int("transB", 1)}),
             pb_node("Gemm", "logits", {"penultimate_feat", "W2", "B2"}, {"logits"}, {pb_attr_int("transB", 1)})
         }) {
        pb_bytes(graph, 1, nd.data(), nd.size());
    }
    pb_str(graph, 2, "igbt_golden_dual_net");
    for (const auto& t : {
             pb_tensor_f32("W1", {8, 3}, w1), pb_tensor_f32("B1", {8}, b1),
             pb_tensor_f32("W2", {4, 8}, w2), pb_tensor_f32("B2", {4}, b2)
         }) {
        pb_bytes(graph, 5, t.data(), t.size());
    }
    const auto vi_in = pb_value_info("input", {1, 3, in_h, in_w});
    const auto vi_logits = pb_value_info("logits", {1, 4});
    const auto vi_feat = pb_value_info("penultimate_feat", {1, 8});
    pb_bytes(graph, 11, vi_in.data(), vi_in.size());
    pb_bytes(graph, 12, vi_logits.data(), vi_logits.size());
    pb_bytes(graph, 12, vi_feat.data(), vi_feat.size());

    std::vector<uint8_t> opset, model;
    pb_int64(opset, 2, 11);
    pb_int64(model, 1, 7);
    pb_str(model, 2, "igbt-golden");
    pb_bytes(model, 7, graph.data(), graph.size());
    pb_bytes(model, 8, opset.data(), opset.size());
    return model;
}

}  // namespace igbt::golden

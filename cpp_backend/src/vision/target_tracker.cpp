#include <igbt/vision_engine.hpp>
#include "vision_internal.hpp"

#include <algorithm>
#include <array>
#include <cmath>

namespace igbt {

namespace {

using vision_internal::box_to_json;
using vision_internal::round_to;

std::pair<double, double> box_iou_and_overlap(const Box& a, const Box& b) {
    const double ix1 = std::max(a[0], b[0]);
    const double iy1 = std::max(a[1], b[1]);
    const double ix2 = std::min(a[2], b[2]);
    const double iy2 = std::min(a[3], b[3]);
    const double iw = std::max(0.0, ix2 - ix1);
    const double ih = std::max(0.0, iy2 - iy1);
    const double inter = iw * ih;
    if (inter <= 0.0) {
        return {0.0, 0.0};
    }
    const double area_a = std::max(1e-6, (a[2] - a[0]) * (a[3] - a[1]));
    const double area_b = std::max(1e-6, (b[2] - b[0]) * (b[3] - b[1]));
    return {inter / (area_a + area_b - inter), inter / area_b};
}

Box ema_box(const std::optional<Box>& prev, const Box& curr, double alpha = 0.45) {
    if (!prev.has_value()) {
        return {
            round_to(curr[0], 4),
            round_to(curr[1], 4),
            round_to(curr[2], 4),
            round_to(curr[3], 4),
        };
    }
    const Box& p = *prev;
    return {
        round_to(p[0] * (1.0 - alpha) + curr[0] * alpha, 4),
        round_to(p[1] * (1.0 - alpha) + curr[1] * alpha, 4),
        round_to(p[2] * (1.0 - alpha) + curr[2] * alpha, 4),
        round_to(p[3] * (1.0 - alpha) + curr[3] * alpha, 4),
    };
}

Box clamp_box(double x1, double y1, double x2, double y2, double min_w = 0.04, double min_h = 0.04) {
    const double cx = std::clamp((x1 + x2) * 0.5, min_w * 0.5, 1.0 - min_w * 0.5);
    const double cy = std::clamp((y1 + y2) * 0.5, min_h * 0.5, 1.0 - min_h * 0.5);
    const double hw = std::clamp((x2 - x1) * 0.5, min_w * 0.5, 0.48);
    const double hh = std::clamp((y2 - y1) * 0.5, min_h * 0.5, 0.48);
    const double bx1 = std::max(0.01, std::min(0.99 - min_w, cx - hw));
    const double by1 = std::max(0.01, std::min(0.99 - min_h, cy - hh));
    const double bx2 = std::min(0.99, std::max(bx1 + min_w, cx + hw));
    const double by2 = std::min(0.99, std::max(by1 + min_h, cy + hh));
    return {round_to(bx1, 4), round_to(by1, 4), round_to(bx2, 4), round_to(by2, 4)};
}

}  // namespace

void LiveCameraEngine::reset_tracking_state() {
    bg_small_.release();
    prev_small_.release();
    tracked_label_box_.reset();
    tracked_tube_box_.reset();
    label_rel_offset_ = {0.0, 0.0, 0.30, 0.72};
    tracked_left_glove_.reset();
    tracked_right_glove_.reset();
    tracked_bare_hand_.reset();
    left_glove_ttl_ = 0;
    right_glove_ttl_ = 0;
    bare_hand_ttl_ = 0;
    label_ttl_ = 0;
    tube_ttl_ = 0;
    target_locked_ = false;
    target_confidence_ = 0.0;
    tube_aligner_.reset();
    hand_glove_detector_.reset_state();
}

std::pair<std::optional<Box>, double> LiveCameraEngine::detect_tube_body(
    const cv::Mat& hsv,
    const cv::Mat& edges,
    const cv::Mat& edges_dilated,
    const cv::Mat& fg_diff,
    const cv::Mat& person_exclusion,
    int sw,
    int sh,
    bool already_locked,
    bool extra_glove_present,
    const Box& workzone_roi
) const {
    const Box wz = valid_box(workzone_roi) ? workzone_roi : Box{0.04, 0.04, 0.96, 0.96};
    const int wx1 = std::clamp(static_cast<int>(std::floor(wz[0] * sw)), 0, sw - 1);
    const int wy1 = std::clamp(static_cast<int>(std::floor(wz[1] * sh)), 0, sh - 1);
    const int wx2 = std::clamp(static_cast<int>(std::ceil(wz[2] * sw)), wx1 + 1, sw);
    const int wy2 = std::clamp(static_cast<int>(std::ceil(wz[3] * sh)), wy1 + 1, sh);
    cv::Mat workzone_mask = cv::Mat::zeros(sh, sw, CV_8U);
    workzone_mask(cv::Rect(wx1, wy1, wx2 - wx1, wy2 - wy1)).setTo(255);

    cv::Mat yellow_tube, blue_tube, color_tube, fg_tube, tube_mask, not_person;
    cv::inRange(hsv, cv::Scalar(15, 45, 65), cv::Scalar(42, 255, 255), yellow_tube);
    cv::inRange(hsv, cv::Scalar(92, 45, 55), cv::Scalar(138, 255, 255), blue_tube);
    cv::compare(person_exclusion, 0, not_person, cv::CMP_EQ);
    cv::bitwise_and(not_person, workzone_mask, not_person);

    cv::bitwise_or(yellow_tube, blue_tube, color_tube);
    cv::bitwise_and(color_tube, not_person, color_tube);

    cv::Mat fg_gt;
    cv::compare(fg_diff, 14.0f, fg_gt, cv::CMP_GT);
    cv::bitwise_and(fg_gt, edges_dilated, fg_tube);
    cv::bitwise_and(fg_tube, not_person, fg_tube);

    cv::bitwise_or(color_tube, fg_tube, tube_mask);
    cv::morphologyEx(
        tube_mask,
        tube_mask,
        cv::MORPH_CLOSE,
        cv::getStructuringElement(cv::MORPH_RECT, cv::Size(19, 5))
    );
    cv::morphologyEx(
        tube_mask,
        tube_mask,
        cv::MORPH_OPEN,
        cv::getStructuringElement(cv::MORPH_RECT, cv::Size(5, 3))
    );
    cv::bitwise_and(tube_mask, workzone_mask, tube_mask);

    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(tube_mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

    std::optional<Box> best_box;
    double best_score = -1.0;
    const bool glove_present =
        extra_glove_present || tracked_left_glove_.has_value() || tracked_right_glove_.has_value();

    for (const auto& cnt : contours) {
        const double area = cv::contourArea(cnt);
        if (area < sw * sh * 0.010 || area > sw * sh * 0.42) continue;
        const cv::Rect r = cv::boundingRect(cnt);
        const double rw_norm = static_cast<double>(r.width) / sw;
        const double rh_norm = static_cast<double>(r.height) / sh;
        double aspect = static_cast<double>(r.width) / std::max(1, r.height);
        if (rw_norm < 0.16 || rh_norm < 0.030 || rh_norm > 0.48) {
            continue;
        }
        if (rh_norm > 0.30 || aspect < 2.0) {
            const cv::RotatedRect rr = cv::minAreaRect(cnt);
            const double long_side = std::max(rr.size.width, rr.size.height);
            const double short_side = std::max(1.0f, std::min(rr.size.width, rr.size.height));
            const double rot_aspect = long_side / short_side;
            if (long_side / sw < 0.16 || short_side / sh < 0.030 || short_side / sh > 0.25 || rot_aspect < 2.2) {
                continue;
            }
            aspect = rot_aspect;
        }

        const double cx = (r.x + r.width * 0.5) / sw;
        const double cy = (r.y + r.height * 0.5) / sh;
        if (cx < wz[0] || cx > wz[2] || cy < std::max(0.10, wz[1]) || cy > std::min(0.88, wz[3])) continue;
        if (person_exclusion.at<uint8_t>(
                std::clamp(static_cast<int>(cy * sh), 0, sh - 1),
                std::clamp(static_cast<int>(cx * sw), 0, sw - 1)) > 0) {
            continue;
        }

        const double denom = static_cast<double>(r.width * r.height);
        const double patch_color = static_cast<double>(cv::countNonZero(color_tube(r))) / denom;
        const double patch_edge = static_cast<double>(cv::countNonZero(edges(r))) / denom;
        const double patch_fg = static_cast<double>(cv::countNonZero(fg_gt(r))) / denom;

        bool supported = false;
        if (already_locked) {
            supported = patch_color >= 0.12 || (patch_edge >= 0.06 && patch_fg >= 0.12);
        } else {
            supported = (patch_color >= 0.28 && (patch_fg >= 0.12 || glove_present || aspect >= 2.6)) ||
                        (patch_edge >= 0.10 && patch_fg >= 0.24 && glove_present);
        }
        if (!supported) continue;

        const Box cand_box = clamp_box(
            static_cast<double>(r.x) / sw,
            static_cast<double>(r.y) / sh,
            static_cast<double>(r.x + r.width) / sw,
            static_cast<double>(r.y + r.height) / sh,
            0.16,
            0.05
        );
        double continuity = 0.0;
        if (tracked_tube_box_.has_value()) {
            const auto [iou_p, cov_p] = box_iou_and_overlap(cand_box, *tracked_tube_box_);
            continuity = iou_p * 2.0 + cov_p * 0.8;
        }
        const double score = patch_color * 2.2 + patch_edge * 1.4 + std::min(aspect, 6.0) * 0.25 + continuity;
        if (score > best_score) {
            best_score = score;
            best_box = cand_box;
        }
    }

    // Sustain lock across C-class 1200ms removal window even if contour splits across central label window
    if (!best_box.has_value() && already_locked && tracked_tube_box_.has_value()) {
        const Box& tb = *tracked_tube_box_;
        const int px1 = std::clamp(static_cast<int>(tb[0] * sw), 0, sw - 2);
        const int py1 = std::clamp(static_cast<int>(tb[1] * sh), 0, sh - 2);
        const int px2 = std::clamp(static_cast<int>(tb[2] * sw), px1 + 2, sw);
        const int py2 = std::clamp(static_cast<int>(tb[3] * sh), py1 + 2, sh);
        const cv::Rect reg(px1, py1, px2 - px1, py2 - py1);
        const double denom = static_cast<double>(reg.width * reg.height);
        const double reg_color = static_cast<double>(cv::countNonZero(color_tube(reg))) / denom;
        const double reg_edge = static_cast<double>(cv::countNonZero(edges(reg))) / denom;
        const double reg_fg = static_cast<double>(cv::countNonZero(fg_gt(reg))) / denom;
        const bool glove_holding =
            (tracked_left_glove_.has_value() && box_iou_and_overlap(*tracked_left_glove_, tb).first > 0.02) ||
            (tracked_right_glove_.has_value() && box_iou_and_overlap(*tracked_right_glove_, tb).first > 0.02);
        if (reg_color >= 0.12 || (reg_edge >= 0.07 && reg_fg >= 0.11) || (glove_holding && reg_color >= 0.05)) {
            best_box = tb;
            best_score = std::max(0.85, reg_color * 2.0 + reg_edge);
        }
    }

    return {best_box, best_score};
}

Box LiveCameraEngine::project_label_window(const Box& tube_box) const {
    const double tw = std::max(0.10, tube_box[2] - tube_box[0]);
    const double th = std::max(0.06, tube_box[3] - tube_box[1]);
    const double tcx = (tube_box[0] + tube_box[2]) * 0.5;
    const double tcy = (tube_box[1] + tube_box[3]) * 0.5;
    const double lcx = tcx + label_rel_offset_[0] * tw;
    const double lcy = tcy + label_rel_offset_[1] * th;
    const double lw = std::clamp(label_rel_offset_[2] * tw, 0.11, 0.24);
    const double lh = std::clamp(label_rel_offset_[3] * th, 0.084, 0.18);
    return clamp_box(lcx - lw * 0.5, lcy - lh * 0.5, lcx + lw * 0.5, lcy + lh * 0.5, 0.08, 0.06);
}

LiveCameraEngine::TrackResult LiveCameraEngine::track_dynamic_targets(
    const cv::Mat& frame,
    const std::string& work_mode,
    const std::optional<double>& calibrated_tube_height_norm,
    const Box& workzone_roi
) {
    constexpr int sw = 384;
    constexpr int sh = 216;
    const Box wz = valid_box(workzone_roi) ? workzone_roi : Box{0.04, 0.04, 0.96, 0.96};
    const int wx1 = std::clamp(static_cast<int>(std::floor(wz[0] * sw)), 0, sw - 1);
    const int wy1 = std::clamp(static_cast<int>(std::floor(wz[1] * sh)), 0, sh - 1);
    const int wx2 = std::clamp(static_cast<int>(std::ceil(wz[2] * sw)), wx1 + 1, sw);
    const int wy2 = std::clamp(static_cast<int>(std::ceil(wz[3] * sh)), wy1 + 1, sh);
    cv::Mat workzone_mask = cv::Mat::zeros(sh, sw, CV_8U);
    workzone_mask(cv::Rect(wx1, wy1, wx2 - wx1, wy2 - wy1)).setTo(255);
    cv::Mat outside_wz;
    cv::bitwise_not(workzone_mask, outside_wz);
    cv::Mat small, gray_u8, gray, blur;
    cv::resize(frame, small, cv::Size(sw, sh), 0, 0, cv::INTER_AREA);
    cv::cvtColor(small, gray_u8, cv::COLOR_BGR2GRAY);
    gray_u8.convertTo(gray, CV_32F);
    cv::GaussianBlur(gray, blur, cv::Size(5, 5), 0.0);

    if (bg_small_.empty() || bg_small_.size() != blur.size()) {
        bg_small_ = blur.clone();
    }
    if (prev_small_.empty() || prev_small_.size() != blur.size()) {
        prev_small_ = blur.clone();
    }

    cv::Mat fg_diff, motion_diff;
    cv::absdiff(blur, bg_small_, fg_diff);
    cv::absdiff(blur, prev_small_, motion_diff);
    cv::addWeighted(prev_small_, 0.55, blur, 0.45, 0.0, prev_small_);

    for (int y = 0; y < sh; ++y) {
        const float* mp = motion_diff.ptr<float>(y);
        const float* bp = blur.ptr<float>(y);
        float* bgp = bg_small_.ptr<float>(y);
        for (int x = 0; x < sw; ++x) {
            if (mp[x] < 7.0f) {
                bgp[x] = bgp[x] * 0.992f + bp[x] * 0.008f;
            }
        }
    }

    // Build face/neck/collar exclusion mask (pure core/imgproc, zero objdetect link dependency)
    cv::Mat person_exclusion = cv::Mat::zeros(sh, sw, CV_8U);

    cv::Mat ycrcb, hsv;
    cv::cvtColor(small, ycrcb, cv::COLOR_BGR2YCrCb);
    cv::cvtColor(small, hsv, cv::COLOR_BGR2HSV);

    cv::Mat skin_mask = cv::Mat::zeros(sh, sw, CV_8U);
    for (int y = 0; y < sh; ++y) {
        const auto* hp = hsv.ptr<cv::Vec3b>(y);
        const auto* yp = ycrcb.ptr<cv::Vec3b>(y);
        uint8_t* sp = skin_mask.ptr<uint8_t>(y);
        for (int x = 0; x < sw; ++x) {
            if (hp[x][2] >= 125 &&
                yp[x][1] >= 137 && yp[x][1] <= 174 &&
                yp[x][2] >= 80 && yp[x][2] <= 122) {
                sp[x] = 255;
            }
        }
    }

    // Exclude upper-half head/face/neck blobs and upper-center skin column
    {
        const int top_h = static_cast<int>(sh * 0.44);
        cv::Mat upper_skin = skin_mask(cv::Rect(0, 0, sw, top_h)).clone();
        cv::morphologyEx(upper_skin, upper_skin, cv::MORPH_OPEN,
                         cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(7, 7)));
        std::vector<std::vector<cv::Point>> head_cnts;
        cv::findContours(upper_skin, head_cnts, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
        for (const auto& hc : head_cnts) {
            const double h_area = cv::contourArea(hc);
            if (h_area < sw * sh * 0.008) continue;
            const cv::Rect hr = cv::boundingRect(hc);
            if (hr.y < static_cast<int>(sh * 0.25) && hr.width >= 24 && hr.height >= 24) {
                const int ex1 = std::max(0, static_cast<int>(hr.x - hr.width * 0.25));
                const int ey1 = 0;
                const int ex2 = std::min(sw, static_cast<int>(hr.x + hr.width * 1.25));
                const int ey2 = std::min(static_cast<int>(sh * 0.54), static_cast<int>(hr.y + hr.height * 1.45));
                if (ex2 > ex1 && ey2 > ey1) {
                    person_exclusion(cv::Rect(ex1, ey1, ex2 - ex1, ey2 - ey1)).setTo(255);
                }
            }
        }
    }

    cv::Rect top_center(static_cast<int>(sw * 0.30), 0, static_cast<int>(sw * 0.40), static_cast<int>(sh * 0.40));
    if (static_cast<double>(cv::countNonZero(skin_mask(top_center))) /
            static_cast<double>(top_center.area()) > 0.08) {
        person_exclusion(cv::Rect(static_cast<int>(sw * 0.30), 0,
                                  static_cast<int>(sw * 0.40), static_cast<int>(sh * 0.50)))
            .setTo(255);
    }
    cv::bitwise_or(person_exclusion, outside_wz, person_exclusion);

    // Specular glare isolation (pure white clipped highlights V>=250, S<=15)
    cv::Mat specular_mask = cv::Mat::zeros(sh, sw, CV_8U);
    cv::Mat clipped_mask = cv::Mat::zeros(sh, sw, CV_8U);
    for (int y = 0; y < sh; ++y) {
        const auto* hp = hsv.ptr<cv::Vec3b>(y);
        uint8_t* sp = specular_mask.ptr<uint8_t>(y);
        uint8_t* cp = clipped_mask.ptr<uint8_t>(y);
        for (int x = 0; x < sw; ++x) {
            if (hp[x][2] >= 250 && hp[x][1] <= 15) {
                sp[x] = 255;
            }
            if (hp[x][2] >= 248 && hp[x][1] <= 18) {
                cp[x] = 255;
            }
        }
    }

    // A & B. NanoDet-Plus-m ONNX / Enhanced Heuristic Hand & ESD Glove Detection
    vision::HandGloveInferResult hand_res = hand_glove_detector_.detect_candidates(
        frame, hsv, skin_mask, fg_diff, motion_diff, person_exclusion, specular_mask, clipped_mask
    );
    vision::HandGloveDetector::summarize_detections(hand_res);
    const bool extra_glove_present = hand_res.left_glove.has_value() || hand_res.right_glove.has_value();

    // C. Elongated Tube Body + Rectangular White Label Tracking
    cv::Mat blur_u8, edges, edges_dilated, bright_patch, label_candidates_mask, mot_gt_75;
    blur.convertTo(blur_u8, CV_8U);
    cv::Canny(blur_u8, edges, 55, 150);
    cv::dilate(edges, edges_dilated, cv::getStructuringElement(cv::MORPH_RECT, cv::Size(5, 5)));
    cv::compare(motion_diff, 7.5f, mot_gt_75, cv::CMP_GT);

    bright_patch = cv::Mat::zeros(sh, sw, CV_8U);
    for (int y = 0; y < sh; ++y) {
        const auto* hp = hsv.ptr<cv::Vec3b>(y);
        const uint8_t* pp = person_exclusion.ptr<uint8_t>(y);
        uint8_t* bp = bright_patch.ptr<uint8_t>(y);
        for (int x = 0; x < sw; ++x) {
            if (pp[x] == 0 && !(hp[x][2] >= 252 && hp[x][1] <= 12) && hp[x][2] > 175 && hp[x][1] < 55) {
                bp[x] = 255;
            }
        }
    }
    cv::bitwise_and(bright_patch, edges_dilated, label_candidates_mask);
    cv::morphologyEx(
        label_candidates_mask,
        label_candidates_mask,
        cv::MORPH_CLOSE,
        cv::getStructuringElement(cv::MORPH_RECT, cv::Size(11, 7))
    );
    cv::bitwise_and(label_candidates_mask, workzone_mask, label_candidates_mask);

    std::vector<std::vector<cv::Point>> feature_contours;
    cv::findContours(label_candidates_mask, feature_contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    std::optional<Box> best_label_box;
    double best_score = -1.0;

    for (const auto& cnt : feature_contours) {
        const double area = cv::contourArea(cnt);
        if (area < sw * sh * 0.0035 || area > sw * sh * 0.060) continue;
        const cv::Rect r = cv::boundingRect(cnt);
        const double aspect = static_cast<double>(r.width) / std::max(1, r.height);
        if (aspect < 1.20 || aspect > 4.2) continue;
        const double rectangularity = area / std::max(1.0, static_cast<double>(r.width * r.height));
        if (rectangularity < 0.58) continue;

        const double cx = (r.x + r.width * 0.5) / sw;
        const double cy = (r.y + r.height * 0.5) / sh;
        if (cx < std::max(0.08, wz[0]) || cx > std::min(0.92, wz[2]) ||
            cy < std::max(0.08, wz[1]) || cy > std::min(0.84, wz[3])) {
            continue;
        }
        if (person_exclusion.at<uint8_t>(
                std::clamp(static_cast<int>(cy * sh), 0, sh - 1),
                std::clamp(static_cast<int>(cx * sw), 0, sw - 1)) > 0) {
            continue;
        }

        const double denom = static_cast<double>(r.width * r.height);
        if (static_cast<double>(cv::countNonZero(specular_mask(r))) / denom > 0.45) {
            continue;
        }
        const double patch_bright = static_cast<double>(cv::countNonZero(bright_patch(r))) / denom;
        const double patch_edge = static_cast<double>(cv::countNonZero(edges(r))) / denom;
        const double patch_motion = static_cast<double>(cv::countNonZero(mot_gt_75(r))) / denom;
        if (patch_bright < 0.35 || patch_edge < 0.09) continue;

        const double glove_bonus = (extra_glove_present || tracked_left_glove_.has_value() || tracked_right_glove_.has_value()) ? 0.45 : 0.0;
        const double score = patch_bright * 1.4 + patch_edge * 2.5 + rectangularity * 1.2 + patch_motion * 1.8 + glove_bonus;
        if (score > best_score) {
            best_score = score;
            const double hw = std::clamp((static_cast<double>(r.width) / sw) * 0.65, 0.055, 0.11);
            const double hh = std::clamp((static_cast<double>(r.height) / sh) * 0.65, 0.042, 0.085);
            best_label_box = Box{
                std::max(0.04, cx - hw),
                std::max(0.06, cy - hh),
                std::min(0.96, cx + hw),
                std::min(0.94, cy + hh),
            };
        }
    }

    const auto [tube_body_box, tube_body_score] = detect_tube_body(
        hsv, edges, edges_dilated, fg_diff, person_exclusion, sw, sh, target_locked_, extra_glove_present, wz
    );

    const double min_lock_score = (work_mode == "strict") ? 1.72 : 1.20;
    const bool label_detected = best_label_box.has_value() && best_score >= min_lock_score;
    const bool tube_detected = tube_body_box.has_value();

    if (label_detected) {
        const Box locked_lbl = ema_box(tracked_label_box_, *best_label_box, 0.45);
        tracked_label_box_ = locked_lbl;
        label_ttl_ = 6;
        target_locked_ = true;
        target_confidence_ = round_to(std::clamp(0.65 + best_score * 0.12, 0.78, 0.98), 3);
        Box locked_tube{};
        if (tube_detected) {
            locked_tube = ema_box(tracked_tube_box_, *tube_body_box, 0.42);
            tracked_tube_box_ = locked_tube;
            tube_ttl_ = 10;
        } else {
            const double lc_x = (locked_lbl[0] + locked_lbl[2]) * 0.5;
            const double lc_y = (locked_lbl[1] + locked_lbl[3]) * 0.5;
            const double tx1 = std::max(0.05, std::min(lc_x - 0.24, tracked_left_glove_.has_value() ? (*tracked_left_glove_)[0] : lc_x - 0.24));
            const double tx2 = std::min(0.95, std::max(lc_x + 0.24, tracked_right_glove_.has_value() ? (*tracked_right_glove_)[2] : lc_x + 0.24));
            const double ty1 = std::max(0.08, lc_y - 0.095);
            const double ty2 = std::min(0.92, lc_y + 0.095);
            locked_tube = ema_box(tracked_tube_box_, Box{tx1, ty1, tx2, ty2}, 0.42);
            tracked_tube_box_ = locked_tube;
            tube_ttl_ = std::max(tube_ttl_, 6);
        }
        const double tw = std::max(0.10, locked_tube[2] - locked_tube[0]);
        const double th = std::max(0.06, locked_tube[3] - locked_tube[1]);
        const double tcx = (locked_tube[0] + locked_tube[2]) * 0.5;
        const double tcy = (locked_tube[1] + locked_tube[3]) * 0.5;
        const double lcx = (locked_lbl[0] + locked_lbl[2]) * 0.5;
        const double lcy = (locked_lbl[1] + locked_lbl[3]) * 0.5;
        const double lw = locked_lbl[2] - locked_lbl[0];
        const double lh = locked_lbl[3] - locked_lbl[1];
        label_rel_offset_ = {
            std::clamp((lcx - tcx) / tw, -0.35, 0.35),
            std::clamp((lcy - tcy) / th, -0.35, 0.35),
            std::clamp(lw / tw, 0.18, 0.55),
            std::clamp(lh / th, 0.45, 1.0),
        };
    } else if (tube_detected) {
        // Tube remains visible while label is covered or peeled off (C-class 1200ms confirmation)
        const Box locked_tube = ema_box(tracked_tube_box_, *tube_body_box, 0.35);
        tracked_tube_box_ = locked_tube;
        tube_ttl_ = 10;
        if (label_ttl_ > 0) --label_ttl_;
        const Box projected = project_label_window(locked_tube);
        tracked_label_box_ = ema_box(tracked_label_box_, projected, 0.35);
        target_locked_ = true;
        target_confidence_ = round_to(std::clamp(0.72 + tube_body_score * 0.08, 0.80, 0.95), 3);
    } else if ((label_ttl_ > 0 || tube_ttl_ > 0) && tracked_label_box_.has_value()) {
        if (label_ttl_ > 0) --label_ttl_;
        if (tube_ttl_ > 0) --tube_ttl_;
        target_locked_ = true;
    } else {
        tracked_label_box_.reset();
        tracked_tube_box_.reset();
        target_locked_ = false;
        target_confidence_ = 0.0;
    }

    // Finalize hand/glove detections with label-isolation guardrail #2 and hysteresis
    vision::HandGloveDetector::filter_label_isolation(hand_res.detections, tracked_label_box_);
    vision::HandGloveDetector::summarize_detections(hand_res);

    if (hand_res.left_glove.has_value()) {
        tracked_left_glove_ = ema_box(tracked_left_glove_, *hand_res.left_glove, 0.50);
        left_glove_ttl_ = 5;
    } else if (left_glove_ttl_ > 0) {
        --left_glove_ttl_;
    } else {
        tracked_left_glove_.reset();
    }

    if (hand_res.right_glove.has_value()) {
        tracked_right_glove_ = ema_box(tracked_right_glove_, *hand_res.right_glove, 0.50);
        right_glove_ttl_ = 5;
    } else if (right_glove_ttl_ > 0) {
        --right_glove_ttl_;
    } else {
        tracked_right_glove_.reset();
    }

    if (hand_res.bare_hand.has_value()) {
        tracked_bare_hand_ = ema_box(tracked_bare_hand_, *hand_res.bare_hand, 0.50);
        bare_hand_ttl_ = 5;
    } else if (bare_hand_ttl_ > 0) {
        --bare_hand_ttl_;
    } else {
        tracked_bare_hand_.reset();
    }

    TrackResult tr{};
    tr.tube_box = tracked_tube_box_;
    tr.label_box = tracked_label_box_;
    tr.left_glove = tracked_left_glove_;
    tr.right_glove = tracked_right_glove_;
    tr.bare_hand = tracked_bare_hand_;
    tr.left_glove_class = hand_res.left_glove_class;
    tr.right_glove_class = hand_res.right_glove_class;
    tr.white_glove_glare_warning = hand_res.white_glove_glare_warning;
    tr.target_locked = target_locked_;

    bool raw_bare_touching = false;
    if (target_locked_ && tracked_label_box_.has_value()) {
        const Box lb = *tracked_label_box_;
        Box tb{};
        if (tracked_tube_box_.has_value()) {
            tb = *tracked_tube_box_;
        } else {
            const double lc_x = (lb[0] + lb[2]) * 0.5;
            const double lc_y = (lb[1] + lb[3]) * 0.5;
            tb = Box{
                std::max(0.05, lc_x - 0.24),
                std::max(0.08, lc_y - 0.095),
                std::min(0.95, lc_x + 0.24),
                std::min(0.92, lc_y + 0.095),
            };
            tracked_tube_box_ = tb;
            tr.tube_box = tb;
        }

        std::optional<Box> dyn_left_grip;
        std::optional<Box> dyn_right_grip;
        if (lb[0] - 0.03 > tb[0] + 0.02) {
            dyn_left_grip = Box{tb[0], tb[1], lb[0] - 0.03, tb[3]};
        }
        if (tb[2] - 0.02 > lb[2] + 0.03) {
            dyn_right_grip = Box{lb[2] + 0.03, tb[1], tb[2], tb[3]};
        }

        for (const auto& gopt : {tracked_left_glove_, tracked_right_glove_}) {
            if (!gopt.has_value()) continue;
            const auto [iou, cov] = box_iou_and_overlap(*gopt, lb);
            if (iou > 0.04 || cov > 0.10) {
                const bool in_end_grip =
                    (dyn_left_grip.has_value() && overlap_of_box_fraction(*gopt, *dyn_left_grip) >= 0.40) ||
                    (dyn_right_grip.has_value() && overlap_of_box_fraction(*gopt, *dyn_right_grip) >= 0.40);
                if (!in_end_grip || cov >= 0.25) {
                    tr.contact_active = true;
                    break;
                }
            }
        }

        if (hand_res.bare_hand.has_value()) {
            const auto [iou_t, cov_t] = box_iou_and_overlap(*hand_res.bare_hand, tb);
            const auto [iou_l, cov_l] = box_iou_and_overlap(*hand_res.bare_hand, lb);
            if (iou_t > 0.01 || cov_t > 0.03 || iou_l > 0.01 || cov_l > 0.03) {
                if (work_mode == "strict") {
                    raw_bare_touching = true;
                } else if (iou_l > 0.04 || cov_l > 0.10) {
                    tr.contact_active = true;
                }
            }
        }

        tr.tracked_objects.push_back(json{
            {"kind", "tube"},
            {"label", "料管目标"},
            {"box", box_to_json(tracked_tube_box_)},
            {"confidence", round_to(std::max(0.82, target_confidence_), 3)},
        });
        tr.tracked_objects.push_back(json{
            {"kind", "label"},
            {"label", "防呆标签"},
            {"box", box_to_json(tracked_label_box_)},
            {"confidence", round_to(std::max(0.85, target_confidence_), 3)},
        });
    }

    const vision::HysteresisState hyst =
        hand_glove_detector_.update_hysteresis(hand_res.bare_hand.has_value(), raw_bare_touching);
    tr.bare_hand_hysteresis_active = hyst.bare_hand_active;
    tr.bare_hand_violation_triggered = hyst.bare_hand_violation;
    tr.bare_hand_touching_part = raw_bare_touching || hyst.bare_hand_violation;
    tr.hand_detector_meta = hand_glove_detector_.status_json();

    std::vector<Box> align_hand_boxes;
    if (tracked_left_glove_.has_value()) align_hand_boxes.push_back(*tracked_left_glove_);
    if (tracked_right_glove_.has_value()) align_hand_boxes.push_back(*tracked_right_glove_);
    if (tracked_bare_hand_.has_value()) align_hand_boxes.push_back(*tracked_bare_hand_);
    if (tr.target_locked && tr.tube_box.has_value()) {
        tr.tube_align = tube_aligner_.align(
            frame,
            tr.tube_box,
            align_hand_boxes,
            tr.label_box,
            calibrated_tube_height_norm
        );
    } else {
        tr.tube_align = tube_aligner_.align(
            frame,
            std::nullopt,
            align_hand_boxes,
            std::nullopt,
            calibrated_tube_height_norm
        );
    }

    auto glove_label_zh = [](const std::string& cls_name, const std::string& side) -> std::string {
        if (cls_name == "esd_gray") return side + "手套(灰ESD)";
        if (cls_name == "esd_black") return side + "手套(黑ESD)";
        return side + "手套(合规)";
    };

    if (tracked_left_glove_.has_value()) {
        tr.tracked_objects.push_back(json{
            {"kind", "glove_left"},
            {"label", glove_label_zh(tr.left_glove_class, "左")},
            {"class_name", tr.left_glove_class.empty() ? "esd_white" : tr.left_glove_class},
            {"box", box_to_json(tracked_left_glove_)},
            {"confidence", 0.94},
        });
    }
    if (tracked_right_glove_.has_value()) {
        tr.tracked_objects.push_back(json{
            {"kind", "glove_right"},
            {"label", glove_label_zh(tr.right_glove_class, "右")},
            {"class_name", tr.right_glove_class.empty() ? "esd_white" : tr.right_glove_class},
            {"box", box_to_json(tracked_right_glove_)},
            {"confidence", 0.94},
        });
    }
    if (tracked_bare_hand_.has_value()) {
        tr.tracked_objects.push_back(json{
            {"kind", "bare_hand_violation"},
            {"label", tr.bare_hand_touching_part ? "裸手违规" : "裸手警告"},
            {"box", box_to_json(tracked_bare_hand_)},
            {"confidence", 0.95},
        });
    }

    return tr;
}

}  // namespace igbt

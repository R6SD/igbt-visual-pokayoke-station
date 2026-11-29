#include <igbt/vision_engine.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <sstream>

namespace igbt {

namespace {

std::string label_cn(const std::string& cls) {
    if (cls == "complete") return "完整";
    if (cls == "crossed_out") return "A类·已划除";
    if (cls == "covered") return "B类·已遮挡";
    if (cls == "absent") return "C类·已脱落";
    if (cls == "ood_unknown") return "OOD·未知异常";
    return "未入位/待定";
}

// Dynamic runtime loader for gdi32.dll so we render crisp Microsoft YaHei CJK HUD tags
// without adding gdi32 to static CMake link dependencies.
struct DynamicGdi32 {
    using CreateCompatibleDCFn = HDC(WINAPI*)(HDC);
    using DeleteDCFn = BOOL(WINAPI*)(HDC);
    using CreateFontWFn = HFONT(WINAPI*)(int, int, int, int, int, DWORD, DWORD, DWORD, DWORD, DWORD, DWORD, DWORD, DWORD, LPCWSTR);
    using SelectObjectFn = HGDIOBJ(WINAPI*)(HDC, HGDIOBJ);
    using DeleteObjectFn = BOOL(WINAPI*)(HGDIOBJ);
    using GetTextExtentPoint32WFn = BOOL(WINAPI*)(HDC, LPCWSTR, int, LPSIZE);
    using CreateDIBSectionFn = HBITMAP(WINAPI*)(HDC, const BITMAPINFO*, UINT, VOID**, HANDLE, DWORD);
    using SetBkModeFn = int(WINAPI*)(HDC, int);
    using SetTextColorFn = COLORREF(WINAPI*)(HDC, COLORREF);
    using TextOutWFn = BOOL(WINAPI*)(HDC, int, int, LPCWSTR, int);
    using GdiFlushFn = BOOL(WINAPI*)();

    HMODULE mod{nullptr};
    CreateCompatibleDCFn pCreateCompatibleDC{nullptr};
    DeleteDCFn pDeleteDC{nullptr};
    CreateFontWFn pCreateFontW{nullptr};
    SelectObjectFn pSelectObject{nullptr};
    DeleteObjectFn pDeleteObject{nullptr};
    GetTextExtentPoint32WFn pGetTextExtentPoint32W{nullptr};
    CreateDIBSectionFn pCreateDIBSection{nullptr};
    SetBkModeFn pSetBkMode{nullptr};
    SetTextColorFn pSetTextColor{nullptr};
    TextOutWFn pTextOutW{nullptr};
    GdiFlushFn pGdiFlush{nullptr};
    bool ok{false};

    template <typename Fn>
    static Fn load_sym(HMODULE m, const char* name) {
        const FARPROC proc = GetProcAddress(m, name);
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wcast-function-type"
#endif
        return reinterpret_cast<Fn>(proc);
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif
    }

    DynamicGdi32() : mod(LoadLibraryW(L"gdi32.dll")) {
        if (!mod) return;
        pCreateCompatibleDC = load_sym<CreateCompatibleDCFn>(mod, "CreateCompatibleDC");
        pDeleteDC = load_sym<DeleteDCFn>(mod, "DeleteDC");
        pCreateFontW = load_sym<CreateFontWFn>(mod, "CreateFontW");
        pSelectObject = load_sym<SelectObjectFn>(mod, "SelectObject");
        pDeleteObject = load_sym<DeleteObjectFn>(mod, "DeleteObject");
        pGetTextExtentPoint32W = load_sym<GetTextExtentPoint32WFn>(mod, "GetTextExtentPoint32W");
        pCreateDIBSection = load_sym<CreateDIBSectionFn>(mod, "CreateDIBSection");
        pSetBkMode = load_sym<SetBkModeFn>(mod, "SetBkMode");
        pSetTextColor = load_sym<SetTextColorFn>(mod, "SetTextColor");
        pTextOutW = load_sym<TextOutWFn>(mod, "TextOutW");
        pGdiFlush = load_sym<GdiFlushFn>(mod, "GdiFlush");
        ok = pCreateCompatibleDC && pDeleteDC && pCreateFontW && pSelectObject &&
             pDeleteObject && pGetTextExtentPoint32W && pCreateDIBSection &&
             pSetBkMode && pSetTextColor && pTextOutW && pGdiFlush;
    }

    static const DynamicGdi32& instance() {
        static DynamicGdi32 inst;
        return inst;
    }
};

}  // namespace

cv::Mat LiveCameraEngine::render_gdi_badge(const std::string& utf8_text, const cv::Scalar& bg_bgr) {
    const auto& gdi = DynamicGdi32::instance();
    const std::wstring wtext = path_from_utf8(utf8_text).wstring();

    if (gdi.ok && !wtext.empty()) {
        HDC hdc = gdi.pCreateCompatibleDC(nullptr);
        if (hdc) {
            HFONT hfont = gdi.pCreateFontW(
                -15, 0, 0, 0, FW_SEMIBOLD, FALSE, FALSE, FALSE,
                DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
                CLEARTYPE_QUALITY, DEFAULT_PITCH | FF_SWISS, L"Microsoft YaHei"
            );
            HGDIOBJ old_font = hfont ? gdi.pSelectObject(hdc, hfont) : nullptr;
            SIZE sz{64, 18};
            gdi.pGetTextExtentPoint32W(hdc, wtext.c_str(), static_cast<int>(wtext.size()), &sz);
            const int bw = std::max(44, static_cast<int>(sz.cx) + 16);
            const int bh = std::max(24, static_cast<int>(sz.cy) + 8);

            BITMAPINFO bmi{};
            bmi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
            bmi.bmiHeader.biWidth = bw;
            bmi.bmiHeader.biHeight = -bh;  // top-down
            bmi.bmiHeader.biPlanes = 1;
            bmi.bmiHeader.biBitCount = 32;
            bmi.bmiHeader.biCompression = BI_RGB;

            void* bits = nullptr;
            HBITMAP hbmp = gdi.pCreateDIBSection(hdc, &bmi, DIB_RGB_COLORS, &bits, nullptr, 0);
            if (hbmp && bits) {
                HGDIOBJ old_bmp = gdi.pSelectObject(hdc, hbmp);
                auto* px = static_cast<uint8_t*>(bits);
                const uint8_t b = static_cast<uint8_t>(std::clamp(bg_bgr[0], 0.0, 255.0));
                const uint8_t g = static_cast<uint8_t>(std::clamp(bg_bgr[1], 0.0, 255.0));
                const uint8_t r = static_cast<uint8_t>(std::clamp(bg_bgr[2], 0.0, 255.0));
                const std::size_t pixel_count = static_cast<std::size_t>(bw) * static_cast<std::size_t>(bh);
                for (std::size_t i = 0; i < pixel_count; ++i) {
                    const std::size_t base = i * std::size_t{4};
                    px[base + 0] = b;
                    px[base + 1] = g;
                    px[base + 2] = r;
                    px[base + 3] = 255;
                }
                gdi.pSetBkMode(hdc, TRANSPARENT);
                gdi.pSetTextColor(hdc, RGB(255, 255, 255));
                gdi.pTextOutW(hdc, 8, (bh - sz.cy) / 2, wtext.c_str(), static_cast<int>(wtext.size()));
                gdi.pGdiFlush();

                cv::Mat bgra(bh, bw, CV_8UC4, bits);
                cv::Mat bgr;
                cv::cvtColor(bgra, bgr, cv::COLOR_BGRA2BGR);

                gdi.pSelectObject(hdc, old_bmp);
                gdi.pDeleteObject(hbmp);
                if (old_font) gdi.pSelectObject(hdc, old_font);
                if (hfont) gdi.pDeleteObject(hfont);
                gdi.pDeleteDC(hdc);
                return bgr;
            }
            if (hbmp) gdi.pDeleteObject(hbmp);
            if (old_font) gdi.pSelectObject(hdc, old_font);
            if (hfont) gdi.pDeleteObject(hfont);
            gdi.pDeleteDC(hdc);
        }
    }

    // Pure OpenCV fallback
    const int bw = std::max(60, static_cast<int>(utf8_text.size()) * 9 + 16);
    const int bh = 24;
    cv::Mat fallback(bh, bw, CV_8UC3, bg_bgr);
    cv::putText(fallback, utf8_text, cv::Point(6, 17), cv::FONT_HERSHEY_SIMPLEX, 0.48, cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
    return fallback;
}

void LiveCameraEngine::draw_unicode_badge(
    cv::Mat& img_bgr,
    int x,
    int y,
    const std::string& utf8_text,
    const cv::Scalar& bg_bgr
) {
    if (img_bgr.empty() || utf8_text.empty()) return;
    std::ostringstream key_ss;
    key_ss << utf8_text << "|" << static_cast<int>(bg_bgr[0]) << ","
           << static_cast<int>(bg_bgr[1]) << "," << static_cast<int>(bg_bgr[2]);
    const std::string key = key_ss.str();

    auto it = badge_cache_.find(key);
    if (it == badge_cache_.end()) {
        if (badge_cache_.size() >= 256) {
            badge_cache_.clear();
        }
        it = badge_cache_.emplace(key, render_gdi_badge(utf8_text, bg_bgr)).first;
    }

    const cv::Mat& badge = it->second;
    if (badge.empty() || badge.cols > img_bgr.cols || badge.rows > img_bgr.rows) return;
    const int x0 = std::clamp(x, 0, img_bgr.cols - badge.cols);
    const int y0 = std::clamp(y, 0, img_bgr.rows - badge.rows);
    badge.copyTo(img_bgr(cv::Rect(x0, y0, badge.cols, badge.rows)));
}

std::tuple<std::vector<uint8_t>, std::vector<uint8_t>, cv::Mat> LiveCameraEngine::draw_hud(
    const cv::Mat& frame,
    const ROISet& rois,
    const std::optional<Box>& tube_box,
    const std::optional<Box>& label_box,
    const std::optional<Box>& left_glove,
    const std::optional<Box>& right_glove,
    const std::optional<Box>& bare_hand,
    bool contact_active,
    bool bare_hand_violation,
    bool alarm_latched,
    bool target_locked,
    bool view_valid,
    const std::string& label_status,
    std::optional<double> label_conf,
    const std::string& work_mode,
    bool show_aux,
    const vision::TubeAlignResult* tube_align
) {
    cv::Mat hud = frame.clone();
    const int h = hud.rows;
    const int w = hud.cols;

    auto draw_dynamic_box = [&](
        const std::optional<Box>& box,
        const cv::Scalar& color_bgr,
        const std::string& tag,
        int thick = 2,
        bool dashed = false
    ) {
        if (!valid_optional_box(box)) return;
        const Box& b = *box;
        const int x1 = static_cast<int>(b[0] * w);
        const int y1 = static_cast<int>(b[1] * h);
        const int x2 = static_cast<int>(b[2] * w);
        const int y2 = static_cast<int>(b[3] * h);
        if (dashed) {
            cv::rectangle(hud, cv::Point(x1, y1), cv::Point(x2, y2), color_bgr, 1, cv::LINE_AA);
        } else {
            cv::rectangle(hud, cv::Point(x1, y1), cv::Point(x2, y2), color_bgr, thick, cv::LINE_AA);
            const int cl = std::max(10, std::min({24, (x2 - x1) / 5, (y2 - y1) / 5}));
            const std::array<std::array<int, 4>, 4> corners = {{
                {x1, y1, 1, 1}, {x2, y1, -1, 1}, {x1, y2, 1, -1}, {x2, y2, -1, -1}
            }};
            for (const auto& c : corners) {
                cv::line(hud, cv::Point(c[0], c[1]), cv::Point(c[0] + c[2] * cl, c[1]), color_bgr, thick + 2, cv::LINE_AA);
                cv::line(hud, cv::Point(c[0], c[1]), cv::Point(c[0], c[1] + c[3] * cl), color_bgr, thick + 2, cv::LINE_AA);
            }
            const int mx = (x1 + x2) / 2;
            const int my = (y1 + y2) / 2;
            cv::line(hud, cv::Point(mx - 8, my), cv::Point(mx + 8, my), color_bgr, 1, cv::LINE_AA);
            cv::line(hud, cv::Point(mx, my - 8), cv::Point(mx, my + 8), color_bgr, 1, cv::LINE_AA);
        }
        draw_unicode_badge(hud, x1, std::max(4, y1 - 28), tag, color_bgr);
    };

    if (show_aux) {
        draw_dynamic_box(rois.tube_roi, cv::Scalar(110, 115, 125), "辅助·料管区", 1, true);
        draw_dynamic_box(rois.left_grip_zone, cv::Scalar(110, 115, 125), "辅助·左握持", 1, true);
        draw_dynamic_box(rois.right_grip_zone, cv::Scalar(110, 115, 125), "辅助·右握持", 1, true);
    }

    if (left_glove.has_value()) {
        draw_dynamic_box(left_glove, cv::Scalar(70, 165, 45), "左手套", 2);
    }
    if (right_glove.has_value()) {
        draw_dynamic_box(right_glove, cv::Scalar(70, 165, 45), "右手套", 2);
    }

    if (bare_hand.has_value()) {
        const Box bh_box = *bare_hand;
        if (work_mode == "strict") {
            const std::string tag = bare_hand_violation ? "裸手违规" : "裸手警告";
            draw_dynamic_box(bh_box, cv::Scalar(35, 45, 210), tag, 3);
        } else {
            const std::string side = ((bh_box[0] + bh_box[2]) * 0.5 < 0.50) ? "左手·调试" : "右手·调试";
            draw_dynamic_box(bh_box, cv::Scalar(185, 130, 30), side, 2);
        }
    }

    Box active_crop_box{0.41, 0.42, 0.59, 0.58};
    if (target_locked && label_box.has_value()) {
        if (tube_box.has_value()) {
            draw_dynamic_box(tube_box, cv::Scalar(215, 125, 35), "料管目标", 2);
        }
        const std::string lbl = label_cn(label_status);
        const int pct = static_cast<int>(std::llround(label_conf.value_or(0.0) * 100.0));
        cv::Scalar label_color;
        std::string label_tag;
        if (bare_hand_violation || alarm_latched) {
            label_color = cv::Scalar(35, 45, 210);
            label_tag = "违规闭锁";
        } else if (label_status == "ood_unknown") {
            label_color = cv::Scalar(35, 45, 210);
            label_tag = "OOD·未知异常";
        } else if (contact_active) {
            label_color = cv::Scalar(15, 130, 230);
            label_tag = "手套接触中";
        } else if (view_valid) {
            label_color = cv::Scalar(55, 155, 35);
            label_tag = "标签·" + lbl + " " + std::to_string(pct) + "%";
        } else {
            label_color = cv::Scalar(45, 65, 205);
            label_tag = "标签·" + lbl;
        }
        const Box active_lbl = *label_box;
        draw_dynamic_box(active_lbl, label_color, label_tag, 2);
        active_crop_box = active_lbl;
    }

    if (tube_align != nullptr) {
        if (tube_align->status == vision::TubeAlignStatus::ALIGNED && tube_align->has_quad) {
            const cv::Scalar quad_col(235, 200, 45);
            for (int i = 0; i < 4; ++i) {
                const auto& a = tube_align->quad_norm[i];
                const auto& b = tube_align->quad_norm[(i + 1) % 4];
                cv::line(
                    hud,
                    cv::Point(static_cast<int>(a.x * w), static_cast<int>(a.y * h)),
                    cv::Point(static_cast<int>(b.x * w), static_cast<int>(b.y * h)),
                    quad_col,
                    2,
                    cv::LINE_AA
                );
            }
        } else if (tube_align->status == vision::TubeAlignStatus::TUBE_ALIGN_FAIL) {
            const Box warn_box = tube_box.value_or(Box{0.25, 0.35, 0.75, 0.65});
            draw_dynamic_box(warn_box, cv::Scalar(35, 45, 210), "对齐失败·禁止放行", 3);
        }
    }

    const double lcx = (active_crop_box[0] + active_crop_box[2]) * 0.5;
    const double lcy = (active_crop_box[1] + active_crop_box[3]) * 0.5;
    const double lw = std::max(0.14, (active_crop_box[2] - active_crop_box[0]) * 1.15);
    const double lh = std::max(0.11, lw * (9.0 / 16.0));
    const Box dyn_crop_box{
        std::max(0.0, std::min(1.0 - lw, lcx - lw * 0.5)),
        std::max(0.0, std::min(1.0 - lh, lcy - lh * 0.5)),
        std::min(1.0, std::max(lw, lcx + lw * 0.5)),
        std::min(1.0, std::max(lh, lcy + lh * 0.5)),
    };

    cv::Mat label_crop = crop_norm(frame, dyn_crop_box);
    cv::Mat crop_resized;
    cv::resize(label_crop, crop_resized, cv::Size(480, 270), 0, 0, cv::INTER_CUBIC);
    cv::line(crop_resized, cv::Point(240 - 14, 135), cv::Point(240 + 14, 135), cv::Scalar(45, 185, 110), 1, cv::LINE_AA);
    cv::line(crop_resized, cv::Point(240, 135 - 14), cv::Point(240, 135 + 14), cv::Scalar(45, 185, 110), 1, cv::LINE_AA);

    cv::Mat hud_stream = hud;
    if (hud.cols != kDefaultCameraWidth || hud.rows != kDefaultCameraHeight) {
        cv::resize(hud, hud_stream, cv::Size(kDefaultCameraWidth, kDefaultCameraHeight), 0, 0, cv::INTER_AREA);
    }

    std::vector<uint8_t> hud_bytes;
    std::vector<uint8_t> crop_bytes;
    cv::imencode(".jpg", hud_stream, hud_bytes, {cv::IMWRITE_JPEG_QUALITY, 90});
    cv::imencode(".jpg", crop_resized, crop_bytes, {cv::IMWRITE_JPEG_QUALITY, 92});
    return {std::move(hud_bytes), std::move(crop_bytes), std::move(label_crop)};
}

}  // namespace igbt

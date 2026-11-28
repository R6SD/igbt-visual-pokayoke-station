#include <igbt/evidence/watermark_renderer.hpp>

#include <algorithm>
#include <chrono>
#include <ctime>
#include <iomanip>
#include <sstream>
#include <vector>

namespace igbt::evidence {

namespace {

struct WatermarkGdi32 {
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

    WatermarkGdi32() : mod(LoadLibraryW(L"gdi32.dll")) {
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

    static const WatermarkGdi32& instance() {
        static WatermarkGdi32 inst;
        return inst;
    }
};

std::string join_parts(const std::vector<std::string>& parts) {
    std::string out;
    for (std::size_t i = 0; i < parts.size(); ++i) {
        if (parts[i].empty()) continue;
        if (!out.empty()) out += " | ";
        out += parts[i];
    }
    return out;
}

void draw_utf8_line_on_roi(
    cv::Mat& roi_bgr,
    int x,
    int y,
    const std::string& utf8_text,
    COLORREF rgb_color
) {
    if (roi_bgr.empty() || utf8_text.empty()) return;
    const auto& gdi = WatermarkGdi32::instance();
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

            const int tw = std::clamp(static_cast<int>(sz.cx) + 4, 8, std::max(8, roi_bgr.cols - x));
            const int th = std::clamp(static_cast<int>(sz.cy) + 2, 16, std::max(16, roi_bgr.rows - y));

            BITMAPINFO bmi{};
            bmi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
            bmi.bmiHeader.biWidth = tw;
            bmi.bmiHeader.biHeight = -th;
            bmi.bmiHeader.biPlanes = 1;
            bmi.bmiHeader.biBitCount = 32;
            bmi.bmiHeader.biCompression = BI_RGB;

            void* bits = nullptr;
            HBITMAP hbmp = gdi.pCreateDIBSection(hdc, &bmi, DIB_RGB_COLORS, &bits, nullptr, 0);
            if (hbmp && bits) {
                HGDIOBJ old_bmp = gdi.pSelectObject(hdc, hbmp);
                for (int r = 0; r < th; ++r) {
                    const uint8_t* src_row = roi_bgr.ptr<uint8_t>(y + r);
                    auto* dst_row = static_cast<uint8_t*>(bits) + static_cast<std::size_t>(r) * static_cast<std::size_t>(tw) * std::size_t{4};
                    for (int c = 0; c < tw; ++c) {
                        const std::size_t sb = static_cast<std::size_t>(x + c) * std::size_t{3};
                        const std::size_t db = static_cast<std::size_t>(c) * std::size_t{4};
                        dst_row[db + 0] = src_row[sb + 0];
                        dst_row[db + 1] = src_row[sb + 1];
                        dst_row[db + 2] = src_row[sb + 2];
                        dst_row[db + 3] = 255;
                    }
                }

                gdi.pSetBkMode(hdc, TRANSPARENT);
                gdi.pSetTextColor(hdc, RGB(8, 10, 14));
                gdi.pTextOutW(hdc, 1, 1, wtext.c_str(), static_cast<int>(wtext.size()));
                gdi.pSetTextColor(hdc, rgb_color);
                gdi.pTextOutW(hdc, 0, 0, wtext.c_str(), static_cast<int>(wtext.size()));
                gdi.pGdiFlush();

                cv::Mat bgra(th, tw, CV_8UC4, bits);
                cv::Mat bgr;
                cv::cvtColor(bgra, bgr, cv::COLOR_BGRA2BGR);
                bgr.copyTo(roi_bgr(cv::Rect(x, y, tw, th)));

                gdi.pSelectObject(hdc, old_bmp);
                gdi.pDeleteObject(hbmp);
                if (old_font) gdi.pSelectObject(hdc, old_font);
                if (hfont) gdi.pDeleteObject(hfont);
                gdi.pDeleteDC(hdc);
                return;
            }
            if (hbmp) gdi.pDeleteObject(hbmp);
            if (old_font) gdi.pSelectObject(hdc, old_font);
            if (hfont) gdi.pDeleteObject(hfont);
            gdi.pDeleteDC(hdc);
        }
    }

    const int baseline_y = std::min(roi_bgr.rows - 4, y + 15);
    cv::putText(
        roi_bgr,
        utf8_text,
        cv::Point(x, baseline_y),
        cv::FONT_HERSHEY_SIMPLEX,
        0.46,
        cv::Scalar(GetBValue(rgb_color), GetGValue(rgb_color), GetRValue(rgb_color)),
        1,
        cv::LINE_AA
    );
}

}  // namespace

std::string format_local_timestamp_ms() {
    using namespace std::chrono;
    const auto now = system_clock::now();
    const auto ms = duration_cast<milliseconds>(now.time_since_epoch()) % 1000;
    const std::time_t tt = system_clock::to_time_t(now);
    std::tm local_tm{};
    localtime_s(&local_tm, &tt);
    std::ostringstream oss;
    oss << std::put_time(&local_tm, "%Y-%m-%d %H:%M:%S")
        << '.' << std::setw(3) << std::setfill('0') << ms.count();
    return oss.str();
}

void burn_traceability_watermark(
    cv::Mat& frame_bgr,
    const StationEvidencePolicy& policy,
    const WatermarkMetadata& meta
) {
    if (!policy.watermark_enabled || frame_bgr.empty() || frame_bgr.channels() != 3) {
        return;
    }

    std::vector<std::string> line1_parts;
    if (policy.wm_show_timestamp) {
        line1_parts.push_back(meta.timestamp_local_ms.empty() ? format_local_timestamp_ms() : meta.timestamp_local_ms);
    }
    if (policy.wm_show_lan_ip) {
        std::string ip_part = "IP:" + (meta.lan_ip.empty() ? std::string("127.0.0.1") : meta.lan_ip);
        if (meta.ip_drift) ip_part += "(漂移)";
        line1_parts.push_back(std::move(ip_part));
    }
    if (policy.wm_show_line_station) {
        const std::string line_s = meta.line_name.empty() ? policy.line_name : meta.line_name;
        const std::string st_s = meta.station_id.empty() ? policy.station_id : meta.station_id;
        line1_parts.push_back(line_s + " / " + st_s);
    }
    if (policy.wm_show_operator_id) {
        const std::string op_s = meta.operator_id.empty() ? policy.operator_id : meta.operator_id;
        line1_parts.push_back("工号:" + op_s);
    }

    std::vector<std::string> line2_parts;
    if (policy.wm_show_cycle_lot) {
        if (!meta.cycle_id.empty()) {
            line2_parts.push_back("周期:" + meta.cycle_id);
        }
        if (!meta.lot_id.empty()) {
            line2_parts.push_back("批次:" + meta.lot_id);
        }
    }
    if (policy.wm_show_reason) {
        const std::string outcome_s = meta.outcome.empty() ? "EVENT" : meta.outcome;
        std::string tag = "判定:" + outcome_s;
        if (!meta.reason.empty()) {
            tag += " (" + meta.reason + ")";
        }
        line2_parts.push_back(std::move(tag));
    }

    const std::string line1 = join_parts(line1_parts);
    const std::string line2 = join_parts(line2_parts);
    if (line1.empty() && line2.empty()) {
        return;
    }

    const int banner_h = (!line1.empty() && !line2.empty()) ? 50 : 28;
    if (frame_bgr.rows <= banner_h + 4 || frame_bgr.cols < 120) {
        return;
    }

    cv::Mat footer = frame_bgr(cv::Rect(0, frame_bgr.rows - banner_h, frame_bgr.cols, banner_h));
    cv::Mat dark(footer.size(), footer.type(), cv::Scalar(16, 20, 26));
    cv::addWeighted(dark, 0.72, footer, 0.28, 0.0, footer);
    cv::line(footer, cv::Point(0, 0), cv::Point(footer.cols - 1, 0), cv::Scalar(58, 72, 92), 1, cv::LINE_AA);

    const bool is_alarm = (meta.outcome == "ALARM" || meta.outcome == "FAULT");
    const COLORREF line2_col = is_alarm ? RGB(255, 195, 110) : RGB(225, 240, 255);
    if (!line1.empty() && !line2.empty()) {
        draw_utf8_line_on_roi(footer, 12, 5, line1, RGB(248, 250, 252));
        draw_utf8_line_on_roi(footer, 12, 27, line2, line2_col);
    } else if (!line1.empty()) {
        draw_utf8_line_on_roi(footer, 12, 5, line1, RGB(248, 250, 252));
    } else {
        draw_utf8_line_on_roi(footer, 12, 5, line2, line2_col);
    }
}

}  // namespace igbt::evidence

#include <igbt/vision/camera_enumerator.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <map>
#include <regex>
#include <thread>
#include <tuple>
#include <utility>

#ifdef _WIN32
#include <windows.h>
#include <dshow.h>
#include <objbase.h>
#include <oleauto.h>
#endif

namespace igbt::vision {

namespace {

std::string ascii_lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char ch) {
        return static_cast<char>(std::tolower(ch));
    });
    return s;
}

std::string ascii_upper(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char ch) {
        return static_cast<char>(std::toupper(ch));
    });
    return s;
}

bool ascii_iequals(const std::string& a, const std::string& b) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (std::tolower(static_cast<unsigned char>(a[i])) !=
            std::tolower(static_cast<unsigned char>(b[i]))) {
            return false;
        }
    }
    return true;
}

std::optional<int> parse_legacy_camera_index(const std::string& preferred) {
    if (preferred.empty()) return std::nullopt;
    const std::string upper = ascii_upper(preferred);
    std::string digits;
    if (upper.rfind("CAM_", 0) == 0 && upper.size() > 4) {
        digits = upper.substr(4);
    } else if (upper.size() > 1 && upper[0] == 'C') {
        digits = upper.substr(1);
    } else {
        digits = upper;
    }
    if (digits.empty()) return std::nullopt;
    for (unsigned char ch : digits) {
        if (!std::isdigit(ch)) return std::nullopt;
    }
    try {
        const int idx = std::stoi(digits);
        if (idx >= 0 && idx <= 31) return idx;
    } catch (...) {
        return std::nullopt;
    }
    return std::nullopt;
}

#ifdef _WIN32

template <typename T>
class ComPtr {
public:
    ComPtr() = default;
    ~ComPtr() { reset(); }
    ComPtr(const ComPtr&) = delete;
    ComPtr& operator=(const ComPtr&) = delete;
    ComPtr(ComPtr&& other) noexcept : ptr_(other.ptr_) { other.ptr_ = nullptr; }
    ComPtr& operator=(ComPtr&& other) noexcept {
        if (this != &other) {
            reset();
            ptr_ = other.ptr_;
            other.ptr_ = nullptr;
        }
        return *this;
    }

    void reset(T* p = nullptr) {
        if (ptr_ != nullptr) {
            ptr_->Release();
        }
        ptr_ = p;
    }

    T* get() const { return ptr_; }
    T* operator->() const { return ptr_; }
    T** put() {
        reset();
        return &ptr_;
    }
    explicit operator bool() const { return ptr_ != nullptr; }

private:
    T* ptr_{nullptr};
};

class ScopedComMta {
public:
    ScopedComMta() {
        const HRESULT hr = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
        initialized_ = (hr == S_OK || hr == S_FALSE);
    }
    ~ScopedComMta() {
        if (initialized_) {
            CoUninitialize();
        }
    }
    ScopedComMta(const ScopedComMta&) = delete;
    ScopedComMta& operator=(const ScopedComMta&) = delete;

private:
    bool initialized_{false};
};

std::string wide_to_utf8(const wchar_t* wstr) {
    if (wstr == nullptr || *wstr == L'\0') return "";
    const int needed = WideCharToMultiByte(CP_UTF8, 0, wstr, -1, nullptr, 0, nullptr, nullptr);
    if (needed <= 1) return "";
    std::string out(static_cast<std::size_t>(needed - 1), '\0');
    WideCharToMultiByte(CP_UTF8, 0, wstr, -1, out.data(), needed, nullptr, nullptr);
    return out;
}

std::string read_prop_bag_string(IPropertyBag* bag, const wchar_t* key) {
    if (bag == nullptr || key == nullptr) return "";
    VARIANT var;
    VariantInit(&var);
    std::string result;
    if (SUCCEEDED(bag->Read(key, &var, nullptr))) {
        if (var.vt == VT_BSTR && var.bstrVal != nullptr) {
            result = wide_to_utf8(var.bstrVal);
        }
    }
    VariantClear(&var);
    return result;
}

void free_media_type_ptr(AM_MEDIA_TYPE* pmt) {
    if (pmt == nullptr) return;
    if (pmt->cbFormat != 0 && pmt->pbFormat != nullptr) {
        CoTaskMemFree(pmt->pbFormat);
        pmt->pbFormat = nullptr;
        pmt->cbFormat = 0;
    }
    if (pmt->pUnk != nullptr) {
        pmt->pUnk->Release();
        pmt->pUnk = nullptr;
    }
    CoTaskMemFree(pmt);
}

std::vector<CameraStreamMode> query_filter_modes(IBaseFilter* filter) {
    if (filter == nullptr) return {};

    ComPtr<IEnumPins> enum_pins;
    if (FAILED(filter->EnumPins(enum_pins.put())) || !enum_pins) {
        return {};
    }

    // Key: (width, height) -> best mode (prefer MJPG, highest FPS)
    std::map<std::pair<int, int>, CameraStreamMode> dedup;
    ComPtr<IPin> pin;
    while (enum_pins->Next(1, pin.put(), nullptr) == S_OK) {
        PIN_DIRECTION dir = PINDIR_INPUT;
        if (FAILED(pin->QueryDirection(&dir)) || dir != PINDIR_OUTPUT) {
            continue;
        }
        ComPtr<IAMStreamConfig> stream_cfg;
        if (FAILED(pin->QueryInterface(IID_IAMStreamConfig, reinterpret_cast<void**>(stream_cfg.put()))) || !stream_cfg) {
            continue;
        }
        int count = 0;
        int size = 0;
        if (FAILED(stream_cfg->GetNumberOfCapabilities(&count, &size)) || count <= 0) {
            continue;
        }
        if (size != static_cast<int>(sizeof(VIDEO_STREAM_CONFIG_CAPS))) {
            continue;
        }
        for (int i = 0; i < count; ++i) {
            AM_MEDIA_TYPE* pmt = nullptr;
            VIDEO_STREAM_CONFIG_CAPS scc{};
            const HRESULT cap_hr = stream_cfg->GetStreamCaps(i, &pmt, reinterpret_cast<BYTE*>(&scc));
            if (FAILED(cap_hr) || pmt == nullptr) {
                free_media_type_ptr(pmt);
                continue;
            }
            if (pmt->formattype == FORMAT_VideoInfo &&
                pmt->cbFormat >= sizeof(VIDEOINFOHEADER) &&
                pmt->pbFormat != nullptr) {
                const auto* vih = reinterpret_cast<const VIDEOINFOHEADER*>(pmt->pbFormat);
                const int w = static_cast<int>(vih->bmiHeader.biWidth);
                const int h = std::abs(static_cast<int>(vih->bmiHeader.biHeight));
                std::string fourcc;
                if (pmt->subtype == MEDIASUBTYPE_MJPG) {
                    fourcc = "MJPG";
                } else if (pmt->subtype == MEDIASUBTYPE_YUY2) {
                    fourcc = "YUY2";
                } else if (pmt->subtype == MEDIASUBTYPE_NV12) {
                    fourcc = "NV12";
                }
                if (w >= 320 && h >= 240 && !fourcc.empty()) {
                    const LONGLONG min_interval = std::max<LONGLONG>(1, scc.MinFrameInterval);
                    const double fps = std::round((10000000.0 / static_cast<double>(min_interval)) * 10.0) / 10.0;
                    const auto key = std::make_pair(w, h);
                    auto it = dedup.find(key);
                    const int score = (fourcc == "MJPG" ? 10000 : 0) + static_cast<int>(fps * 10.0);
                    if (it == dedup.end()) {
                        dedup.emplace(key, CameraStreamMode{w, h, fps, fourcc});
                    } else {
                        const int cur_score =
                            (it->second.fourcc == "MJPG" ? 10000 : 0) + static_cast<int>(it->second.max_fps * 10.0);
                        if (score > cur_score) {
                            it->second = CameraStreamMode{w, h, fps, fourcc};
                        }
                    }
                }
            }
            free_media_type_ptr(pmt);
        }
    }

    std::vector<CameraStreamMode> modes;
    modes.reserve(dedup.size());
    for (auto& kv : dedup) {
        modes.push_back(std::move(kv.second));
    }
    std::sort(modes.begin(), modes.end(), [](const CameraStreamMode& a, const CameraStreamMode& b) {
        if (a.width == 1280 && a.height == 720 && !(b.width == 1280 && b.height == 720)) return true;
        if (b.width == 1280 && b.height == 720 && !(a.width == 1280 && a.height == 720)) return false;
        const long long area_a = static_cast<long long>(a.width) * a.height;
        const long long area_b = static_cast<long long>(b.width) * b.height;
        if (area_a != area_b) return area_a > area_b;
        return a.max_fps > b.max_fps;
    });
    if (modes.size() > 16) {
        modes.resize(16);
    }
    return modes;
}

std::vector<CameraDeviceInfo> enumerate_dshow_cameras_worker(
    bool include_modes,
    const std::string& skip_modes_device_path = ""
) {
    ScopedComMta com_guard;
    std::vector<CameraDeviceInfo> out;

    ComPtr<ICreateDevEnum> dev_enum;
    const HRESULT create_hr = CoCreateInstance(
        CLSID_SystemDeviceEnum,
        nullptr,
        CLSCTX_INPROC_SERVER,
        IID_ICreateDevEnum,
        reinterpret_cast<void**>(dev_enum.put())
    );
    if (FAILED(create_hr) || !dev_enum) {
        return out;
    }

    ComPtr<IEnumMoniker> enum_moniker;
    const HRESULT enum_hr = dev_enum->CreateClassEnumerator(CLSID_VideoInputDeviceCategory, enum_moniker.put(), 0);
    if (enum_hr != S_OK || !enum_moniker) {
        return out;
    }

    int index = 0;
    ComPtr<IMoniker> moniker;
    while (enum_moniker->Next(1, moniker.put(), nullptr) == S_OK) {
        CameraDeviceInfo info;
        info.dshow_index = index;

        ComPtr<IPropertyBag> prop_bag;
        if (SUCCEEDED(moniker->BindToStorage(nullptr, nullptr, IID_IPropertyBag,
                                             reinterpret_cast<void**>(prop_bag.put()))) && prop_bag) {
            info.friendly_name = read_prop_bag_string(prop_bag.get(), L"FriendlyName");
            info.device_path = read_prop_bag_string(prop_bag.get(), L"DevicePath");
        }
        if (info.friendly_name.empty()) {
            info.friendly_name = "Camera #" + std::to_string(index);
        }

        const ParsedDevicePath parsed = parse_dshow_device_path(info.device_path);
        info.vid = parsed.vid;
        info.pid = parsed.pid;
        info.instance_id = parsed.instance_id;
        info.is_usb = parsed.is_usb;
        info.is_virtual = is_virtual_camera_device(info.friendly_name, info.device_path);

        const bool skip_active_probe =
            !skip_modes_device_path.empty() &&
            !info.device_path.empty() &&
            ascii_iequals(info.device_path, skip_modes_device_path);
        if (include_modes && !info.is_virtual && !skip_active_probe) {
            ComPtr<IBaseFilter> filter;
            if (SUCCEEDED(moniker->BindToObject(nullptr, nullptr, IID_IBaseFilter,
                                                reinterpret_cast<void**>(filter.put()))) && filter) {
                info.supported_modes = query_filter_modes(filter.get());
            }
        }

        out.push_back(std::move(info));
        ++index;
    }
    return out;
}

#endif

}  // namespace

json CameraStreamMode::to_json() const {
    return json{
        {"width", width},
        {"height", height},
        {"max_fps", max_fps},
        {"fourcc", fourcc}
    };
}

json CameraDeviceInfo::to_json() const {
    json modes_json = json::array();
    for (const auto& m : supported_modes) {
        modes_json.push_back(m.to_json());
    }
    return json{
        {"dshow_index", dshow_index},
        {"friendly_name", friendly_name},
        {"device_path", device_path},
        {"vid", vid},
        {"pid", pid},
        {"instance_id", instance_id},
        {"is_usb", is_usb},
        {"is_virtual", is_virtual},
        {"supported_modes", std::move(modes_json)}
    };
}

ParsedDevicePath parse_dshow_device_path(const std::string& device_path) {
    ParsedDevicePath parsed{};
    if (device_path.empty()) return parsed;

    const std::string lower = ascii_lower(device_path);
    parsed.is_usb = (lower.find("usb#") != std::string::npos);

    static const std::regex kVidRe("vid_([0-9a-f]{4})", std::regex::icase);
    static const std::regex kPidRe("pid_([0-9a-f]{4})", std::regex::icase);
    std::smatch m;
    if (std::regex_search(lower, m, kVidRe) && m.size() >= 2) {
        parsed.vid = ascii_upper(m[1].str());
    }
    if (std::regex_search(lower, m, kPidRe) && m.size() >= 2) {
        parsed.pid = ascii_upper(m[1].str());
    }

    // DirectShow path format: \\?\usb#vid_046d&pid_082d&mi_00#7&2a3b4c5&0&0000#{guid}\global
    std::vector<std::string> parts;
    std::size_t start = 0;
    while (start <= lower.size()) {
        const std::size_t pos = lower.find('#', start);
        if (pos == std::string::npos) {
            parts.push_back(lower.substr(start));
            break;
        }
        parts.push_back(lower.substr(start, pos - start));
        start = pos + 1;
    }
    if (parts.size() >= 3 && !parts[2].empty() && parts[2][0] != '{') {
        parsed.instance_id = parts[2];
    }
    return parsed;
}

bool is_virtual_camera_device(const std::string& friendly_name, const std::string& device_path) {
    const std::string name_lower = ascii_lower(friendly_name);
    for (const char* kw : {
             "obs virtual", "obs-camera", "snap camera", "manycam",
             "droidcam", "iriun", "epoccam", "xsplit", "virtual camera",
             "virtual webcam", "ndi video", "splitcam"
         }) {
        if (name_lower.find(kw) != std::string::npos) {
            return true;
        }
    }
    if (!device_path.empty()) {
        const std::string path_lower = ascii_lower(device_path);
        if (path_lower.rfind("@device:sw:", 0) == 0 ||
            path_lower.find("\\\\?\\sw#") != std::string::npos ||
            path_lower.find("root#image") != std::string::npos) {
            return true;
        }
    }
    return false;
}

std::vector<CameraStreamMode> default_usb_camera_modes() {
    return {
        CameraStreamMode{1280, 720, 30.0, "MJPG"},
        CameraStreamMode{1920, 1080, 30.0, "MJPG"},
        CameraStreamMode{640, 480, 30.0, "MJPG"},
    };
}

std::vector<CameraDeviceInfo> enumerate_dshow_cameras(
    bool include_modes,
    const std::string& skip_modes_device_path
) {
#ifdef _WIN32
    std::vector<CameraDeviceInfo> result;
    std::thread worker([&]() {
        result = enumerate_dshow_cameras_worker(include_modes, skip_modes_device_path);
    });
    if (worker.joinable()) {
        worker.join();
    }
    return result;
#else
    (void)include_modes;
    (void)skip_modes_device_path;
    return {};
#endif
}

long map_pct_to_uvc_range(const UvcPropRange& range, int pct) {
    if (!range.supported || range.max <= range.min) {
        return range.default_val;
    }
    const double clamped_pct = std::clamp(static_cast<double>(pct), 0.0, 100.0) / 100.0;
    const double raw = static_cast<double>(range.min) +
                       clamped_pct * static_cast<double>(range.max - range.min);
    const long step = std::max<long>(1L, range.step);
    const long offset = static_cast<long>(std::llround((raw - static_cast<double>(range.min)) /
                                                       static_cast<double>(step)));
    return std::clamp(range.min + offset * step, range.min, range.max);
}

json UvcPropRange::to_json() const {
    return json{
        {"supported", supported},
        {"min", min},
        {"max", max},
        {"step", step},
        {"default", default_val},
        {"caps_flags", caps_flags},
        {"value", current_val},
        {"flags", current_flags}
    };
}

json UniversalOpticsCaps::to_json() const {
    return json{
        {"ok", ok},
        {"device_path", device_path},
        {"sharpness_applied", sharpness_applied},
        {"powerline_applied", powerline_applied},
        {"backlight_applied", backlight_applied},
        {"sharpness", sharpness.to_json()},
        {"powerline", powerline.to_json()},
        {"backlight_comp", backlight_comp.to_json()},
        {"gain", gain.to_json()}
    };
}

UniversalOpticsCaps apply_dshow_proc_amp_universal(
    const std::string& preferred_device_id,
    int sharpness_pct,
    int powerline_hz,
    int backlight_comp
) {
    UniversalOpticsCaps caps{};
#ifdef _WIN32
    std::thread worker([&]() {
        ScopedComMta com_guard;
        // Resolve which moniker matches preferred_device_id so we apply controls
        // to the exact physical camera filter without hardcoding vendor ranges.
        const std::vector<CameraDeviceInfo> devices = enumerate_dshow_cameras_worker(false);
        const auto resolved = resolve_camera_target(devices, preferred_device_id, 0);
        const int target_idx = resolved.has_value() ? resolved->dshow_index : 0;
        if (resolved.has_value()) {
            caps.device_path = resolved->device_path;
        }

        ComPtr<ICreateDevEnum> dev_enum;
        if (FAILED(CoCreateInstance(CLSID_SystemDeviceEnum, nullptr, CLSCTX_INPROC_SERVER,
                                    IID_ICreateDevEnum, reinterpret_cast<void**>(dev_enum.put()))) ||
            !dev_enum) {
            return;
        }
        ComPtr<IEnumMoniker> enum_moniker;
        if (dev_enum->CreateClassEnumerator(CLSID_VideoInputDeviceCategory, enum_moniker.put(), 0) != S_OK ||
            !enum_moniker) {
            return;
        }

        ComPtr<IMoniker> moniker;
        int index = 0;
        while (enum_moniker->Next(1, moniker.put(), nullptr) == S_OK) {
            if (index == target_idx) {
                ComPtr<IBaseFilter> filter;
                if (SUCCEEDED(moniker->BindToObject(nullptr, nullptr, IID_IBaseFilter,
                                                    reinterpret_cast<void**>(filter.put()))) &&
                    filter) {
                    ComPtr<IAMVideoProcAmp> proc_amp;
                    if (SUCCEEDED(filter->QueryInterface(IID_IAMVideoProcAmp,
                                                         reinterpret_cast<void**>(proc_amp.put()))) &&
                        proc_amp) {
                        caps.ok = true;
                        auto query_range = [&](long prop_id) {
                            UvcPropRange r{};
                            if (SUCCEEDED(proc_amp->GetRange(prop_id, &r.min, &r.max, &r.step, &r.default_val,
                                                             &r.caps_flags))) {
                                r.supported = true;
                                if (r.step <= 0) r.step = 1;
                                proc_amp->Get(prop_id, &r.current_val, &r.current_flags);
                            }
                            return r;
                        };

                        constexpr long kPowerlineProp = 13;  // KSPROPERTY_VIDEOPROCAMP_POWERLINE_FREQUENCY
                        caps.sharpness = query_range(VideoProcAmp_Sharpness);
                        caps.powerline = query_range(kPowerlineProp);
                        caps.backlight_comp = query_range(VideoProcAmp_BacklightCompensation);
                        caps.gain = query_range(VideoProcAmp_Gain);

                        if (caps.sharpness.supported && sharpness_pct >= 0) {
                            const long target_sharp = map_pct_to_uvc_range(caps.sharpness, sharpness_pct);
                            const long flags = VideoProcAmp_Flags_Manual;
                            if (SUCCEEDED(proc_amp->Set(VideoProcAmp_Sharpness, target_sharp, flags))) {
                                caps.sharpness_applied = true;
                                proc_amp->Get(VideoProcAmp_Sharpness, &caps.sharpness.current_val,
                                              &caps.sharpness.current_flags);
                            }
                        }

                        if (caps.powerline.supported) {
                            long pl_target = caps.powerline.default_val;
                            if (powerline_hz == 0) {
                                pl_target = 0;
                            } else if (powerline_hz == 50) {
                                pl_target = 1;
                            } else if (powerline_hz == 60) {
                                pl_target = 2;
                            } else {
                                pl_target = (caps.powerline.max >= 3) ? 3 : 1;
                            }
                            pl_target = std::clamp(pl_target, caps.powerline.min, caps.powerline.max);
                            if (SUCCEEDED(proc_amp->Set(kPowerlineProp, pl_target, VideoProcAmp_Flags_Manual))) {
                                caps.powerline_applied = true;
                                proc_amp->Get(kPowerlineProp, &caps.powerline.current_val,
                                              &caps.powerline.current_flags);
                            }
                        }

                        if (caps.backlight_comp.supported) {
                            const long bl_target = (backlight_comp != 0)
                                                       ? std::clamp(caps.backlight_comp.min + 1L,
                                                                    caps.backlight_comp.min,
                                                                    caps.backlight_comp.max)
                                                       : caps.backlight_comp.min;
                            if (SUCCEEDED(proc_amp->Set(VideoProcAmp_BacklightCompensation, bl_target,
                                                        VideoProcAmp_Flags_Manual))) {
                                caps.backlight_applied = true;
                                proc_amp->Get(VideoProcAmp_BacklightCompensation,
                                              &caps.backlight_comp.current_val,
                                              &caps.backlight_comp.current_flags);
                            }
                        }
                    }
                }
                break;
            }
            ++index;
        }
    });
    if (worker.joinable()) {
        worker.join();
    }
#else
    (void)preferred_device_id;
    (void)sharpness_pct;
    (void)powerline_hz;
    (void)backlight_comp;
#endif
    return caps;
}

std::optional<CameraDeviceInfo> resolve_camera_target(
    const std::vector<CameraDeviceInfo>& devices,
    const std::string& preferred_device_id,
    int fallback_index
) {
    if (devices.empty()) return std::nullopt;

    // 1. Exact DevicePath match (case-insensitive)
    if (!preferred_device_id.empty()) {
        for (const auto& d : devices) {
            if (!d.device_path.empty() && ascii_iequals(d.device_path, preferred_device_id)) {
                return d;
            }
        }
    }

    // 2. USB VID + PID + topological InstanceID match
    const ParsedDevicePath pref_parsed = parse_dshow_device_path(preferred_device_id);
    if (!pref_parsed.vid.empty() && !pref_parsed.pid.empty() && !pref_parsed.instance_id.empty()) {
        for (const auto& d : devices) {
            if (d.vid == pref_parsed.vid &&
                d.pid == pref_parsed.pid &&
                ascii_iequals(d.instance_id, pref_parsed.instance_id)) {
                return d;
            }
        }
        // Secondary fallback on matching VID+PID physical non-virtual device
        for (const auto& d : devices) {
            if (!d.is_virtual && d.vid == pref_parsed.vid && d.pid == pref_parsed.pid) {
                return d;
            }
        }
    }

    // 3. Exact FriendlyName match
    if (!preferred_device_id.empty()) {
        for (const auto& d : devices) {
            if (!d.friendly_name.empty() && ascii_iequals(d.friendly_name, preferred_device_id)) {
                return d;
            }
        }
    }

    // 4. Legacy index string ("CAM_0", "C0", "0") when valid
    if (const auto legacy_idx = parse_legacy_camera_index(preferred_device_id); legacy_idx.has_value()) {
        for (const auto& d : devices) {
            if (d.dshow_index == *legacy_idx && !d.is_virtual) {
                return d;
            }
        }
    }

    // 5. Generic placeholder / auto-discovery: prefer first physical USB non-virtual camera
    for (const auto& d : devices) {
        if (d.is_usb && !d.is_virtual) {
            return d;
        }
    }
    for (const auto& d : devices) {
        if (!d.is_virtual) {
            return d;
        }
    }
    for (const auto& d : devices) {
        if (d.dshow_index == fallback_index) {
            return d;
        }
    }
    return devices.front();
}

}  // namespace igbt::vision

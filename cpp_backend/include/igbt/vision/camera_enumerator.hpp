#pragma once

#include <igbt/common.hpp>

#include <optional>
#include <string>
#include <vector>

namespace igbt::vision {

struct CameraStreamMode {
    int width{0};
    int height{0};
    double max_fps{0.0};
    std::string fourcc;

    json to_json() const;
};

struct ParsedDevicePath {
    std::string vid;
    std::string pid;
    std::string instance_id;
    bool is_usb{false};
};

struct CameraDeviceInfo {
    int dshow_index{0};
    std::string friendly_name;
    std::string device_path;
    std::string vid;
    std::string pid;
    std::string instance_id;
    bool is_usb{false};
    bool is_virtual{false};
    std::vector<CameraStreamMode> supported_modes;

    json to_json() const;
};

struct UvcPropRange {
    bool supported{false};
    long min{0};
    long max{0};
    long step{1};
    long default_val{0};
    long caps_flags{0};
    long current_val{0};
    long current_flags{0};

    json to_json() const;
};

struct UniversalOpticsCaps {
    bool ok{false};
    std::string device_path;
    UvcPropRange sharpness;
    UvcPropRange powerline;
    UvcPropRange backlight_comp;
    UvcPropRange gain;
    bool sharpness_applied{false};
    bool powerline_applied{false};
    bool backlight_applied{false};

    json to_json() const;
};

ParsedDevicePath parse_dshow_device_path(const std::string& device_path);

bool is_virtual_camera_device(const std::string& friendly_name, const std::string& device_path);

std::vector<CameraStreamMode> default_usb_camera_modes();

std::vector<CameraDeviceInfo> enumerate_dshow_cameras(
    bool include_modes = true,
    const std::string& skip_modes_device_path = ""
);

long map_pct_to_uvc_range(const UvcPropRange& range, int pct);

UniversalOpticsCaps apply_dshow_proc_amp_universal(
    const std::string& preferred_device_id,
    int sharpness_pct,
    int powerline_hz,
    int backlight_comp
);

std::optional<CameraDeviceInfo> resolve_camera_target(
    const std::vector<CameraDeviceInfo>& devices,
    const std::string& preferred_device_id,
    int fallback_index = 0
);

}  // namespace igbt::vision

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif

#include <winsock2.h>
#include <ws2tcpip.h>
#include <iphlpapi.h>

#include <igbt/evidence/evidence_policy.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <iomanip>
#include <set>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace igbt::evidence {

namespace {

std::string wide_to_utf8(const wchar_t* wstr) {
    if (wstr == nullptr || wstr[0] == L'\0') return {};
    const int len = WideCharToMultiByte(CP_UTF8, 0, wstr, -1, nullptr, 0, nullptr, nullptr);
    if (len <= 1) return {};
    std::string out(static_cast<std::size_t>(len - 1), '\0');
    WideCharToMultiByte(CP_UTF8, 0, wstr, -1, out.data(), len, nullptr, nullptr);
    return out;
}

std::string to_lower_str(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return s;
}

std::string to_upper_str(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
        return static_cast<char>(std::toupper(c));
    });
    return s;
}

bool contains_ci(const std::string& haystack, const char* needle) {
    const std::string h = to_lower_str(haystack);
    return h.find(needle) != std::string::npos;
}

bool is_virtual_adapter_name(const std::string& name, const std::string& desc) {
    static constexpr std::array<const char*, 12> kVirtualKeywords = {
        "vmware", "virtualbox", "vbox", "hyper-v", "wsl", "vethernet",
        "tailscale", "zerotier", "wireguard", "tap-windows", "radmin", "hamachi"
    };
    for (const char* kw : kVirtualKeywords) {
        if (contains_ci(name, kw) || contains_ci(desc, kw)) {
            return true;
        }
    }
    return contains_ci(name, "loopback") || contains_ci(desc, "loopback");
}

bool is_private_lan_ipv4(uint32_t host_order_ip) {
    const uint8_t b0 = static_cast<uint8_t>((host_order_ip >> 24U) & 0xFFU);
    const uint8_t b1 = static_cast<uint8_t>((host_order_ip >> 16U) & 0xFFU);
    if (b0 == 10U) return true;
    if (b0 == 172U && b1 >= 16U && b1 <= 31U) return true;
    if (b0 == 192U && b1 == 168U) return true;
    if (b0 == 100U && b1 >= 64U && b1 <= 127U) return true;
    return false;
}

std::string format_mac_bytes(const BYTE* addr, ULONG len) {
    if (addr == nullptr || len == 0) return {};
    const std::size_t count = std::min<std::size_t>(len, 8);
    std::ostringstream oss;
    oss << std::hex << std::uppercase << std::setfill('0');
    for (std::size_t i = 0; i < count; ++i) {
        if (i > 0) oss << ':';
        oss << std::setw(2) << static_cast<unsigned int>(addr[i]);
    }
    return oss.str();
}

int adapter_priority(const NetworkAdapterInfo& a) {
    int score = 0;
    if (!a.is_virtual) score += 100;
    if (a.is_private_lan) score += 40;
    if (a.has_gateway) score += 20;
    return score;
}

}  // namespace

json NetworkAdapterInfo::to_json() const {
    return json{
        {"name", name},
        {"description", description},
        {"mac", mac},
        {"ipv4", ipv4},
        {"has_gateway", has_gateway},
        {"is_private_lan", is_private_lan},
        {"is_virtual", is_virtual}
    };
}

json NetworkIdentitySnapshot::to_json() const {
    json adapter_arr = json::array();
    for (const auto& a : adapters) {
        adapter_arr.push_back(a.to_json());
    }
    return json{
        {"adapters", std::move(adapter_arr)},
        {"resolved_ip", resolved_ip},
        {"resolved_mac", resolved_mac},
        {"resolved_adapter_name", resolved_adapter_name},
        {"ip_drift_detected", ip_drift_detected},
        {"expected_fixed_ip", expected_fixed_ip},
        {"enforce_fixed_ip", enforce_fixed_ip}
    };
}

std::vector<NetworkAdapterInfo> detect_lan_adapters() {
    std::vector<NetworkAdapterInfo> out;
    ULONG buf_len = 16384;
    std::vector<uint8_t> buffer(buf_len);
    const ULONG flags = GAA_FLAG_INCLUDE_GATEWAYS | GAA_FLAG_SKIP_ANYCAST | GAA_FLAG_SKIP_MULTICAST;

    ULONG rc = NO_ERROR;
    for (int attempt = 0; attempt < 3; ++attempt) {
        auto* addrs = reinterpret_cast<PIP_ADAPTER_ADDRESSES>(buffer.data());
        rc = GetAdaptersAddresses(AF_INET, flags, nullptr, addrs, &buf_len);
        if (rc == ERROR_BUFFER_OVERFLOW) {
            buffer.assign(buf_len, 0);
            continue;
        }
        break;
    }
    if (rc != NO_ERROR) {
        return out;
    }

    const auto* cur = reinterpret_cast<const IP_ADAPTER_ADDRESSES*>(buffer.data());
    for (; cur != nullptr; cur = cur->Next) {
        if (cur->OperStatus != IfOperStatusUp) continue;
        if (cur->IfType == IF_TYPE_SOFTWARE_LOOPBACK) continue;

        const std::string friendly = wide_to_utf8(cur->FriendlyName);
        const std::string desc = wide_to_utf8(cur->Description);
        const bool is_virt = is_virtual_adapter_name(friendly, desc);
        const bool has_gw = (cur->FirstGatewayAddress != nullptr);
        const std::string mac = format_mac_bytes(cur->PhysicalAddress, cur->PhysicalAddressLength);

        for (const auto* uni = cur->FirstUnicastAddress; uni != nullptr; uni = uni->Next) {
            if (uni->Address.lpSockaddr == nullptr || uni->Address.lpSockaddr->sa_family != AF_INET) {
                continue;
            }
            const auto* sin = reinterpret_cast<const sockaddr_in*>(uni->Address.lpSockaddr);
            char ip_buf[INET_ADDRSTRLEN]{};
            if (InetNtopA(AF_INET, &sin->sin_addr, ip_buf, INET_ADDRSTRLEN) == nullptr) {
                continue;
            }
            const std::string ipv4(ip_buf);
            const uint32_t host_ip = ntohl(sin->sin_addr.S_un.S_addr);
            const uint8_t b0 = static_cast<uint8_t>((host_ip >> 24U) & 0xFFU);
            const uint8_t b1 = static_cast<uint8_t>((host_ip >> 16U) & 0xFFU);
            if (b0 == 127U || (b0 == 169U && b1 == 254U)) {
                continue;
            }

            NetworkAdapterInfo info;
            info.name = friendly;
            info.description = desc;
            info.mac = mac;
            info.ipv4 = ipv4;
            info.has_gateway = has_gw;
            info.is_private_lan = is_private_lan_ipv4(host_ip);
            info.is_virtual = is_virt;
            out.push_back(std::move(info));
        }
    }

    std::stable_sort(out.begin(), out.end(), [](const NetworkAdapterInfo& a, const NetworkAdapterInfo& b) {
        return adapter_priority(a) > adapter_priority(b);
    });
    return out;
}

NetworkIdentitySnapshot resolve_network_identity(const StationEvidencePolicy& policy) {
    NetworkIdentitySnapshot snap;
    snap.adapters = detect_lan_adapters();
    snap.enforce_fixed_ip = policy.enforce_fixed_ip;
    snap.expected_fixed_ip = policy.expected_fixed_ip;

    const NetworkAdapterInfo* chosen = nullptr;
    const std::string target_mac = to_upper_str(policy.bound_adapter_mac);
    if (!target_mac.empty()) {
        for (const auto& a : snap.adapters) {
            if (to_upper_str(a.mac) == target_mac) {
                chosen = &a;
                break;
            }
        }
    }
    if (chosen == nullptr) {
        for (const auto& a : snap.adapters) {
            if (!a.is_virtual) {
                chosen = &a;
                break;
            }
        }
    }
    if (chosen == nullptr && !snap.adapters.empty()) {
        chosen = &snap.adapters.front();
    }

    if (chosen != nullptr) {
        snap.resolved_ip = chosen->ipv4;
        snap.resolved_mac = chosen->mac;
        snap.resolved_adapter_name = chosen->name;
    }

    if (policy.enforce_fixed_ip && !policy.expected_fixed_ip.empty() &&
        snap.resolved_ip != policy.expected_fixed_ip) {
        snap.ip_drift_detected = true;
    }
    return snap;
}

json evidence_policy_to_json(const StationEvidencePolicy& policy) {
    return json{
        {"line_name", policy.line_name},
        {"station_id", policy.station_id},
        {"operator_id", policy.operator_id},
        {"bound_adapter_mac", policy.bound_adapter_mac},
        {"enforce_fixed_ip", policy.enforce_fixed_ip},
        {"expected_fixed_ip", policy.expected_fixed_ip},
        {"watermark_enabled", policy.watermark_enabled},
        {"wm_show_timestamp", policy.wm_show_timestamp},
        {"wm_show_lan_ip", policy.wm_show_lan_ip},
        {"wm_show_line_station", policy.wm_show_line_station},
        {"wm_show_operator_id", policy.wm_show_operator_id},
        {"wm_show_cycle_lot", policy.wm_show_cycle_lot},
        {"wm_show_reason", policy.wm_show_reason},
        {"retain_raw_frames", policy.retain_raw_frames},
        {"video_enabled", policy.video_enabled},
        {"video_container", policy.video_container},
        {"video_codec", policy.video_codec},
        {"video_fps", policy.video_fps},
        {"rate_control_mode", policy.rate_control_mode},
        {"crf", policy.crf},
        {"target_bitrate_kbps", policy.target_bitrate_kbps},
        {"max_bitrate_kbps", policy.max_bitrate_kbps},
        {"disable_audio", true}
    };
}

StationEvidencePolicy evidence_policy_from_json(
    const json& j,
    const StationEvidencePolicy& base
) {
    StationEvidencePolicy out = base;
    if (!j.is_object()) {
        out.disable_audio = true;
        return out;
    }

    auto read_str = [&](const char* k, std::string& dst) {
        if (j.contains(k) && j[k].is_string()) {
            dst = j[k].get<std::string>();
        }
    };
    auto read_bool = [&](const char* k, bool& dst) {
        if (j.contains(k) && j[k].is_boolean()) {
            dst = j[k].get<bool>();
        }
    };

    read_str("line_name", out.line_name);
    read_str("station_id", out.station_id);
    read_str("operator_id", out.operator_id);
    read_str("bound_adapter_mac", out.bound_adapter_mac);
    read_bool("enforce_fixed_ip", out.enforce_fixed_ip);
    read_str("expected_fixed_ip", out.expected_fixed_ip);

    read_bool("watermark_enabled", out.watermark_enabled);
    read_bool("wm_show_timestamp", out.wm_show_timestamp);
    read_bool("wm_show_lan_ip", out.wm_show_lan_ip);
    read_bool("wm_show_line_station", out.wm_show_line_station);
    read_bool("wm_show_operator_id", out.wm_show_operator_id);
    read_bool("wm_show_cycle_lot", out.wm_show_cycle_lot);
    read_bool("wm_show_reason", out.wm_show_reason);
    read_bool("retain_raw_frames", out.retain_raw_frames);

    read_bool("video_enabled", out.video_enabled);
    read_str("video_container", out.video_container);
    read_str("video_codec", out.video_codec);
    if (j.contains("video_fps") && j["video_fps"].is_number_integer() && !j["video_fps"].is_boolean()) {
        const int fps = j["video_fps"].get<int>();
        if (fps == 5 || fps == 15 || fps == 25 || fps == 30) {
            out.video_fps = fps;
        }
    }
    read_str("rate_control_mode", out.rate_control_mode);
    if (j.contains("crf") && j["crf"].is_number_integer() && !j["crf"].is_boolean()) {
        out.crf = std::clamp(j["crf"].get<int>(), 16, 35);
    }
    if (j.contains("target_bitrate_kbps") && j["target_bitrate_kbps"].is_number_integer() &&
        !j["target_bitrate_kbps"].is_boolean()) {
        out.target_bitrate_kbps = std::clamp(j["target_bitrate_kbps"].get<int>(), 150, 12000);
    }
    if (j.contains("max_bitrate_kbps") && j["max_bitrate_kbps"].is_number_integer() &&
        !j["max_bitrate_kbps"].is_boolean()) {
        out.max_bitrate_kbps = std::clamp(j["max_bitrate_kbps"].get<int>(), out.target_bitrate_kbps, 20000);
    } else if (out.max_bitrate_kbps < out.target_bitrate_kbps) {
        out.max_bitrate_kbps = std::clamp(out.target_bitrate_kbps * 2, out.target_bitrate_kbps, 20000);
    }

    if (out.line_name.empty()) out.line_name = "一线";
    if (out.station_id.empty()) out.station_id = "ST-01";
    if (out.operator_id.empty()) out.operator_id = "OP_STATION_01";
    if (out.video_container != "fmp4" && out.video_container != "mp4" && out.video_container != "mkv") {
        out.video_container = "fmp4";
    }
    if (out.video_codec != "auto_h264" && out.video_codec != "h264_hw" &&
        out.video_codec != "h264_x264" && out.video_codec != "h265" &&
        out.video_codec != "av1" && out.video_codec != "mjpeg") {
        out.video_codec = "auto_h264";
    }
    if (out.rate_control_mode != "crf" && out.rate_control_mode != "vbr" && out.rate_control_mode != "cbr") {
        out.rate_control_mode = "crf";
    }
    out.disable_audio = true;
    return out;
}

StationEvidencePolicy validate_evidence_policy_patch(
    const json& payload,
    const StationEvidencePolicy& current
) {
    if (!payload.is_object()) {
        throw std::invalid_argument("INVALID_EVIDENCE_POLICY_PAYLOAD");
    }

    static const std::set<std::string> kAllowed = {
        "line_name", "station_id", "operator_id", "bound_adapter_mac",
        "enforce_fixed_ip", "expected_fixed_ip",
        "watermark_enabled", "wm_show_timestamp", "wm_show_lan_ip",
        "wm_show_line_station", "wm_show_operator_id", "wm_show_cycle_lot",
        "wm_show_reason", "retain_raw_frames",
        "video_enabled", "video_container", "video_codec", "video_fps",
        "rate_control_mode", "crf", "target_bitrate_kbps", "max_bitrate_kbps",
        "disable_audio"
    };

    static const std::set<std::string> kReadOnlyMetadata = {
        "updated_at_utc", "changed_by"
    };

    for (auto it = payload.begin(); it != payload.end(); ++it) {
        if (kAllowed.find(it.key()) == kAllowed.end() &&
            kReadOnlyMetadata.find(it.key()) == kReadOnlyMetadata.end()) {
            throw std::invalid_argument("EXTRA_FIELD_FORBIDDEN:" + it.key());
        }
    }

    StationEvidencePolicy next = current;
    auto check_str = [&](const char* k, std::string& dst, std::size_t max_len, bool allow_empty) {
        if (!payload.contains(k)) return;
        if (!payload[k].is_string()) {
            throw std::invalid_argument(std::string("INVALID_POLICY_STRING:") + k);
        }
        std::string s = payload[k].get<std::string>();
        while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.erase(s.begin());
        while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.pop_back();
        if ((!allow_empty && s.empty()) || s.size() > max_len) {
            throw std::invalid_argument(std::string("INVALID_POLICY_STRING:") + k);
        }
        dst = std::move(s);
    };
    auto check_bool = [&](const char* k, bool& dst) {
        if (!payload.contains(k)) return;
        if (!payload[k].is_boolean()) {
            throw std::invalid_argument(std::string("INVALID_POLICY_BOOL:") + k);
        }
        dst = payload[k].get<bool>();
    };

    if (payload.contains("disable_audio")) {
        if (!payload["disable_audio"].is_boolean() || !payload["disable_audio"].get<bool>()) {
            throw std::invalid_argument("AUDIO_RECORDING_LOCKED_DISABLED");
        }
    }

    check_str("line_name", next.line_name, 64, false);
    check_str("station_id", next.station_id, 64, false);
    check_str("operator_id", next.operator_id, 64, false);
    check_str("bound_adapter_mac", next.bound_adapter_mac, 32, true);
    check_bool("enforce_fixed_ip", next.enforce_fixed_ip);
    check_str("expected_fixed_ip", next.expected_fixed_ip, 45, true);

    check_bool("watermark_enabled", next.watermark_enabled);
    check_bool("wm_show_timestamp", next.wm_show_timestamp);
    check_bool("wm_show_lan_ip", next.wm_show_lan_ip);
    check_bool("wm_show_line_station", next.wm_show_line_station);
    check_bool("wm_show_operator_id", next.wm_show_operator_id);
    check_bool("wm_show_cycle_lot", next.wm_show_cycle_lot);
    check_bool("wm_show_reason", next.wm_show_reason);
    check_bool("retain_raw_frames", next.retain_raw_frames);

    check_bool("video_enabled", next.video_enabled);
    if (payload.contains("video_container")) {
        if (!payload["video_container"].is_string()) throw std::invalid_argument("INVALID_VIDEO_CONTAINER");
        const std::string c = payload["video_container"].get<std::string>();
        if (c != "fmp4" && c != "mp4" && c != "mkv") {
            throw std::invalid_argument("INVALID_VIDEO_CONTAINER");
        }
        next.video_container = c;
    }
    if (payload.contains("video_codec")) {
        if (!payload["video_codec"].is_string()) throw std::invalid_argument("INVALID_VIDEO_CODEC");
        const std::string c = payload["video_codec"].get<std::string>();
        if (c != "auto_h264" && c != "h264_hw" && c != "h264_x264" &&
            c != "h265" && c != "av1" && c != "mjpeg") {
            throw std::invalid_argument("INVALID_VIDEO_CODEC");
        }
        next.video_codec = c;
    }
    if (payload.contains("video_fps")) {
        if (!payload["video_fps"].is_number_integer() || payload["video_fps"].is_boolean()) {
            throw std::invalid_argument("INVALID_VIDEO_FPS");
        }
        const int fps = payload["video_fps"].get<int>();
        if (fps != 5 && fps != 15 && fps != 25 && fps != 30) {
            throw std::invalid_argument("INVALID_VIDEO_FPS");
        }
        next.video_fps = fps;
    }
    if (payload.contains("rate_control_mode")) {
        if (!payload["rate_control_mode"].is_string()) throw std::invalid_argument("INVALID_RATE_CONTROL_MODE");
        const std::string m = payload["rate_control_mode"].get<std::string>();
        if (m != "crf" && m != "vbr" && m != "cbr") {
            throw std::invalid_argument("INVALID_RATE_CONTROL_MODE");
        }
        next.rate_control_mode = m;
    }
    if (payload.contains("crf")) {
        if (!payload["crf"].is_number_integer() || payload["crf"].is_boolean()) {
            throw std::invalid_argument("INVALID_CRF_VALUE");
        }
        const int val = payload["crf"].get<int>();
        if (val < 16 || val > 35) throw std::invalid_argument("INVALID_CRF_VALUE");
        next.crf = val;
    }
    if (payload.contains("target_bitrate_kbps")) {
        if (!payload["target_bitrate_kbps"].is_number_integer() || payload["target_bitrate_kbps"].is_boolean()) {
            throw std::invalid_argument("INVALID_TARGET_BITRATE_KBPS");
        }
        const int val = payload["target_bitrate_kbps"].get<int>();
        if (val < 150 || val > 12000) throw std::invalid_argument("INVALID_TARGET_BITRATE_KBPS");
        next.target_bitrate_kbps = val;
    }
    if (payload.contains("max_bitrate_kbps")) {
        if (!payload["max_bitrate_kbps"].is_number_integer() || payload["max_bitrate_kbps"].is_boolean()) {
            throw std::invalid_argument("INVALID_MAX_BITRATE_KBPS");
        }
        const int val = payload["max_bitrate_kbps"].get<int>();
        if (val < 200 || val > 20000) throw std::invalid_argument("INVALID_MAX_BITRATE_KBPS");
        next.max_bitrate_kbps = val;
    }
    if (next.max_bitrate_kbps < next.target_bitrate_kbps) {
        if (payload.contains("max_bitrate_kbps")) {
            throw std::invalid_argument("INVALID_BITRATE_RANGE");
        }
        next.max_bitrate_kbps = std::clamp(next.target_bitrate_kbps * 2, next.target_bitrate_kbps, 20000);
    }

    next.disable_audio = true;
    return next;
}

RingBufferFpsConfig ring_buffer_params_for_fps(int video_fps) {
    if (video_fps == 30) {
        return RingBufferFpsConfig{1, 50, 50, 25};
    }
    if (video_fps == 25) {
        return RingBufferFpsConfig{1, 50, 50, 25};
    }
    if (video_fps == 15) {
        return RingBufferFpsConfig{2, 45, 25, 13};
    }
    return RingBufferFpsConfig{5, 25, 10, 5};
}

}  // namespace igbt::evidence

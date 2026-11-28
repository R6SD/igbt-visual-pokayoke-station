#include <igbt/evidence/ffmpeg_video_encoder.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <mutex>
#include <sstream>
#include <thread>

namespace igbt::evidence {

namespace {

class ScopedHandle {
public:
    explicit ScopedHandle(HANDLE h = nullptr) : handle_(h) {}
    ~ScopedHandle() { reset(); }
    ScopedHandle(const ScopedHandle&) = delete;
    ScopedHandle& operator=(const ScopedHandle&) = delete;

    HANDLE get() const noexcept { return handle_; }
    bool valid() const noexcept { return handle_ != nullptr && handle_ != INVALID_HANDLE_VALUE; }

    void reset(HANDLE next = nullptr) noexcept {
        if (handle_ != nullptr && handle_ != INVALID_HANDLE_VALUE) {
            CloseHandle(handle_);
        }
        handle_ = next;
    }

    HANDLE release() noexcept {
        HANDLE h = handle_;
        handle_ = nullptr;
        return h;
    }

private:
    HANDLE handle_{nullptr};
};

std::wstring quote_win32_arg(const std::wstring& arg) {
    if (arg.empty()) return L"\"\"";
    if (arg.find_first_of(L" \t\n\v\"") == std::wstring::npos) {
        return arg;
    }
    std::wstring out = L"\"";
    for (std::size_t i = 0; i < arg.size(); ++i) {
        std::size_t backslashes = 0;
        while (i < arg.size() && arg[i] == L'\\') {
            ++backslashes;
            ++i;
        }
        if (i == arg.size()) {
            out.append(backslashes * 2, L'\\');
            break;
        }
        if (arg[i] == L'"') {
            out.append(backslashes * 2 + 1, L'\\');
            out.push_back(L'"');
        } else {
            out.append(backslashes, L'\\');
            out.push_back(arg[i]);
        }
    }
    out.push_back(L'"');
    return out;
}

std::wstring build_command_line(
    const std::filesystem::path& exe,
    const std::vector<std::string>& args
) {
    std::wstring cmd = quote_win32_arg(exe.wstring());
    for (const auto& a : args) {
        cmd.push_back(L' ');
        cmd += quote_win32_arg(path_from_utf8(a).wstring());
    }
    return cmd;
}

bool run_probe_command(
    const std::filesystem::path& exe,
    const std::vector<std::string>& args,
    std::string& out_text,
    DWORD timeout_ms = 5000
) {
    out_text.clear();
    SECURITY_ATTRIBUTES sa{sizeof(SECURITY_ATTRIBUTES), nullptr, TRUE};
    HANDLE r_raw = nullptr;
    HANDLE w_raw = nullptr;
    if (!CreatePipe(&r_raw, &w_raw, &sa, 0)) {
        return false;
    }
    ScopedHandle read_h(r_raw);
    ScopedHandle write_h(w_raw);
    SetHandleInformation(read_h.get(), HANDLE_FLAG_INHERIT, 0);

    STARTUPINFOW si{};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdOutput = write_h.get();
    si.hStdError = write_h.get();
    si.hStdInput = nullptr;

    PROCESS_INFORMATION pi{};
    std::wstring cmd = build_command_line(exe, args);
    const BOOL ok = CreateProcessW(
        exe.c_str(),
        cmd.data(),
        nullptr,
        nullptr,
        TRUE,
        CREATE_NO_WINDOW,
        nullptr,
        nullptr,
        &si,
        &pi
    );
    write_h.reset();
    if (!ok) {
        return false;
    }

    ScopedHandle proc_h(pi.hProcess);
    ScopedHandle thread_h(pi.hThread);

    std::string buf;
    std::array<char, 4096> chunk{};
    DWORD nread = 0;
    while (ReadFile(read_h.get(), chunk.data(), static_cast<DWORD>(chunk.size()), &nread, nullptr) && nread > 0) {
        if (buf.size() < 262144) {
            buf.append(chunk.data(), static_cast<std::size_t>(nread));
        }
    }

    const DWORD wait_rc = WaitForSingleObject(proc_h.get(), timeout_ms);
    if (wait_rc == WAIT_TIMEOUT) {
        TerminateProcess(proc_h.get(), 1);
        return false;
    }
    DWORD exit_code = 1;
    GetExitCodeProcess(proc_h.get(), &exit_code);
    out_text = std::move(buf);
    return exit_code == 0;
}

std::string make_kbps_str(int kbps) {
    return std::to_string(std::max(64, kbps)) + "k";
}

void append_encoder_rate_args(
    const std::string& encoder,
    const StationEvidencePolicy& policy,
    std::vector<std::string>& args
) {
    const std::string& mode = policy.rate_control_mode;
    const int crf_val = std::clamp(policy.crf, 16, 35);
    const int target_kbps = std::clamp(policy.target_bitrate_kbps, 150, 12000);
    const int max_kbps = std::max(target_kbps, std::clamp(policy.max_bitrate_kbps, 200, 20000));
    const int buf_kbps = std::max(max_kbps * 2, target_kbps * 2);

    if (encoder == "libx264" || encoder == "libx265") {
        args.push_back("-preset");
        args.push_back(encoder == "libx264" ? "veryfast" : "fast");
        if (mode == "crf") {
            args.push_back("-crf");
            args.push_back(std::to_string(crf_val));
            args.push_back("-maxrate");
            args.push_back(make_kbps_str(max_kbps));
            args.push_back("-bufsize");
            args.push_back(make_kbps_str(buf_kbps));
        } else if (mode == "cbr") {
            args.push_back("-b:v");
            args.push_back(make_kbps_str(target_kbps));
            args.push_back("-minrate");
            args.push_back(make_kbps_str(target_kbps));
            args.push_back("-maxrate");
            args.push_back(make_kbps_str(target_kbps));
            args.push_back("-bufsize");
            args.push_back(make_kbps_str(target_kbps));
        } else {
            args.push_back("-b:v");
            args.push_back(make_kbps_str(target_kbps));
            args.push_back("-maxrate");
            args.push_back(make_kbps_str(max_kbps));
            args.push_back("-bufsize");
            args.push_back(make_kbps_str(buf_kbps));
        }
        return;
    }

    if (encoder == "libsvtav1") {
        args.push_back("-preset");
        args.push_back("8");
        if (mode == "crf") {
            args.push_back("-crf");
            args.push_back(std::to_string(std::clamp(crf_val + 4, 20, 42)));
        } else {
            args.push_back("-b:v");
            args.push_back(make_kbps_str(target_kbps));
        }
        return;
    }

    if (encoder == "h264_qsv") {
        if (mode == "crf") {
            args.push_back("-global_quality");
            args.push_back(std::to_string(crf_val));
        } else {
            args.push_back("-b:v");
            args.push_back(make_kbps_str(target_kbps));
            args.push_back("-maxrate");
            args.push_back(make_kbps_str(max_kbps));
        }
        return;
    }

    if (encoder == "h264_nvenc") {
        args.push_back("-preset");
        args.push_back("p4");
        if (mode == "crf") {
            args.push_back("-rc");
            args.push_back("vbr");
            args.push_back("-cq");
            args.push_back(std::to_string(crf_val));
            args.push_back("-b:v");
            args.push_back("0");
            args.push_back("-maxrate");
            args.push_back(make_kbps_str(max_kbps));
        } else {
            args.push_back("-b:v");
            args.push_back(make_kbps_str(target_kbps));
            args.push_back("-maxrate");
            args.push_back(make_kbps_str(max_kbps));
            args.push_back("-bufsize");
            args.push_back(make_kbps_str(buf_kbps));
        }
        return;
    }

    if (encoder == "h264_amf") {
        if (mode == "crf") {
            args.push_back("-rc");
            args.push_back("cqp");
            args.push_back("-qp_i");
            args.push_back(std::to_string(crf_val));
            args.push_back("-qp_p");
            args.push_back(std::to_string(crf_val));
        } else {
            args.push_back("-b:v");
            args.push_back(make_kbps_str(target_kbps));
            args.push_back("-maxrate");
            args.push_back(make_kbps_str(max_kbps));
        }
        return;
    }

    if (encoder == "mjpeg") {
        if (mode == "crf") {
            const int q = std::clamp(2 + (crf_val - 16) / 2, 2, 16);
            args.push_back("-q:v");
            args.push_back(std::to_string(q));
        } else {
            args.push_back("-b:v");
            args.push_back(make_kbps_str(target_kbps));
        }
        return;
    }

    // h264_mf, hevc_mf, libopenh264 (bitrate-driven)
    const int effective_kbps = (mode == "crf")
        ? std::clamp(static_cast<int>(target_kbps * (23.0 / std::max(16, crf_val))), 200, max_kbps)
        : target_kbps;
    args.push_back("-b:v");
    args.push_back(make_kbps_str(effective_kbps));
    if (mode != "cbr") {
        args.push_back("-maxrate");
        args.push_back(make_kbps_str(std::max(effective_kbps, max_kbps)));
        args.push_back("-bufsize");
        args.push_back(make_kbps_str(std::max(effective_kbps * 2, buf_kbps)));
    }
}

bool try_encode_with_encoder(
    const std::filesystem::path& ffmpeg_exe,
    const std::vector<cv::Mat>& normalized_frames,
    int width,
    int height,
    int input_fps,
    const std::string& encoder,
    const StationEvidencePolicy& policy,
    const std::filesystem::path& tmp_path,
    std::string& error_detail
) {
    error_detail.clear();
    std::vector<std::string> args = {
        "-hide_banner",
        "-loglevel", "error",
        "-y",
        "-f", "rawvideo",
        "-pix_fmt", "bgr24",
        "-s", std::to_string(width) + "x" + std::to_string(height),
        "-framerate", std::to_string(std::max(1, input_fps)),
        "-i", "pipe:0",
        "-an",
        "-c:v", encoder,
        "-r", std::to_string(policy.video_fps),
        "-pix_fmt", (encoder == "mjpeg") ? "yuvj420p" : "yuv420p",
        "-g", std::to_string(std::max(5, policy.video_fps))
    };

    append_encoder_rate_args(encoder, policy, args);

    if (policy.video_container == "mkv") {
        args.push_back("-f");
        args.push_back("matroska");
    } else if (policy.video_container == "mp4") {
        args.push_back("-f");
        args.push_back("mp4");
        args.push_back("-movflags");
        args.push_back("+faststart");
    } else {
        args.push_back("-f");
        args.push_back("mp4");
        args.push_back("-movflags");
        args.push_back("+frag_keyframe+empty_moov+default_base_moof");
    }
    args.push_back(path_to_utf8(tmp_path));

    ScopedHandle job(CreateJobObjectW(nullptr, nullptr));
    if (job.valid()) {
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION jeli{};
        jeli.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        SetInformationJobObject(job.get(), JobObjectExtendedLimitInformation, &jeli, sizeof(jeli));
    }

    SECURITY_ATTRIBUTES sa{sizeof(SECURITY_ATTRIBUTES), nullptr, TRUE};
    HANDLE in_r_raw = nullptr;
    HANDLE in_w_raw = nullptr;
    if (!CreatePipe(&in_r_raw, &in_w_raw, &sa, 0)) {
        error_detail = "CREATE_STDIN_PIPE_FAILED";
        return false;
    }
    ScopedHandle stdin_read(in_r_raw);
    ScopedHandle stdin_write(in_w_raw);
    SetHandleInformation(stdin_write.get(), HANDLE_FLAG_INHERIT, 0);

    HANDLE err_r_raw = nullptr;
    HANDLE err_w_raw = nullptr;
    if (!CreatePipe(&err_r_raw, &err_w_raw, &sa, 0)) {
        error_detail = "CREATE_STDERR_PIPE_FAILED";
        return false;
    }
    ScopedHandle stderr_read(err_r_raw);
    ScopedHandle stderr_write(err_w_raw);
    SetHandleInformation(stderr_read.get(), HANDLE_FLAG_INHERIT, 0);

    STARTUPINFOW si{};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdInput = stdin_read.get();
    si.hStdOutput = stderr_write.get();
    si.hStdError = stderr_write.get();

    PROCESS_INFORMATION pi{};
    std::wstring cmd = build_command_line(ffmpeg_exe, args);
    const DWORD create_flags = BELOW_NORMAL_PRIORITY_CLASS | CREATE_NO_WINDOW;
    if (!CreateProcessW(
            ffmpeg_exe.c_str(),
            cmd.data(),
            nullptr,
            nullptr,
            TRUE,
            create_flags,
            nullptr,
            nullptr,
            &si,
            &pi)) {
        error_detail = "CREATE_FFMPEG_PROCESS_FAILED";
        return false;
    }

    stdin_read.reset();
    stderr_write.reset();

    ScopedHandle proc_h(pi.hProcess);
    ScopedHandle thread_h(pi.hThread);
    if (job.valid()) {
        AssignProcessToJobObject(job.get(), proc_h.get());
    }

    std::string stderr_buf;
    std::thread err_reader([&]() {
        std::array<char, 2048> chunk{};
        DWORD nread = 0;
        while (ReadFile(stderr_read.get(), chunk.data(), static_cast<DWORD>(chunk.size()), &nread, nullptr) && nread > 0) {
            if (stderr_buf.size() < 16384) {
                stderr_buf.append(chunk.data(), static_cast<std::size_t>(nread));
            }
        }
    });

    bool write_ok = true;
    const std::size_t frame_bytes = static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * std::size_t{3};
    for (const auto& frame : normalized_frames) {
        std::size_t sent = 0;
        const uint8_t* ptr = frame.data;
        while (sent < frame_bytes) {
            const DWORD chunk_sz = static_cast<DWORD>(std::min<std::size_t>(frame_bytes - sent, 65536));
            DWORD written = 0;
            if (!WriteFile(stdin_write.get(), ptr + sent, chunk_sz, &written, nullptr) || written == 0) {
                write_ok = false;
                break;
            }
            sent += static_cast<std::size_t>(written);
        }
        if (!write_ok) break;
    }
    stdin_write.reset();

    const DWORD wait_rc = WaitForSingleObject(proc_h.get(), 25000);
    if (wait_rc == WAIT_TIMEOUT) {
        TerminateProcess(proc_h.get(), 1);
    }
    DWORD exit_code = 1;
    GetExitCodeProcess(proc_h.get(), &exit_code);

    if (err_reader.joinable()) {
        err_reader.join();
    }

    if (wait_rc == WAIT_TIMEOUT) {
        error_detail = "FFMPEG_ENCODE_TIMEOUT";
        return false;
    }
    if (!write_ok || exit_code != 0) {
        error_detail = stderr_buf.empty() ? ("FFMPEG_EXIT_" + std::to_string(exit_code)) : stderr_buf;
        return false;
    }
    return true;
}

}  // namespace

bool FfmpegCapabilities::has_encoder(const std::string& name) const {
    return std::find(encoders.begin(), encoders.end(), name) != encoders.end();
}

json FfmpegCapabilities::to_json() const {
    return json{
        {"available", available},
        {"executable_path", executable_path},
        {"version_line", version_line},
        {"encoders", encoders}
    };
}

std::filesystem::path find_ffmpeg_executable() {
    std::error_code ec;
    wchar_t env_buf[MAX_PATH * 4]{};
    const DWORD env_len = GetEnvironmentVariableW(L"IGBT_FFMPEG_BIN", env_buf, static_cast<DWORD>(std::size(env_buf)));
    if (env_len > 0 && env_len < std::size(env_buf)) {
        std::filesystem::path p(env_buf);
        if (std::filesystem::is_regular_file(p, ec)) return p;
    }

    wchar_t mod_buf[MAX_PATH * 4]{};
    const DWORD mod_len = GetModuleFileNameW(nullptr, mod_buf, static_cast<DWORD>(std::size(mod_buf)));
    if (mod_len > 0) {
        const auto beside_exe = std::filesystem::path(mod_buf).parent_path() / L"ffmpeg.exe";
        if (std::filesystem::is_regular_file(beside_exe, ec)) return beside_exe;
    }

    wchar_t path_buf[MAX_PATH * 4]{};
    if (SearchPathW(nullptr, L"ffmpeg.exe", nullptr, static_cast<DWORD>(std::size(path_buf)), path_buf, nullptr) > 0) {
        std::filesystem::path p(path_buf);
        if (std::filesystem::is_regular_file(p, ec)) return p;
    }

    const std::filesystem::path msys_ff(L"D:\\msys2\\ucrt64\\bin\\ffmpeg.exe");
    if (std::filesystem::is_regular_file(msys_ff, ec)) {
        return msys_ff;
    }
    return {};
}

FfmpegCapabilities probe_ffmpeg_capabilities(bool force_refresh) {
    static std::mutex probe_mtx;
    static bool initialized = false;
    static FfmpegCapabilities cached;

    std::lock_guard<std::mutex> lk(probe_mtx);
    if (initialized && !force_refresh) {
        return cached;
    }

    FfmpegCapabilities caps;
    const auto exe = find_ffmpeg_executable();
    if (exe.empty()) {
        cached = caps;
        initialized = true;
        return cached;
    }

    std::string ver_out;
    if (!run_probe_command(exe, {"-version"}, ver_out, 4000)) {
        cached = caps;
        initialized = true;
        return cached;
    }

    caps.available = true;
    caps.executable_path = path_to_utf8(exe);
    {
        std::istringstream iss(ver_out);
        std::string first_line;
        if (std::getline(iss, first_line)) {
            while (!first_line.empty() && (first_line.back() == '\r' || first_line.back() == '\n')) {
                first_line.pop_back();
            }
            caps.version_line = std::move(first_line);
        }
    }

    static constexpr std::array<const char*, 10> kTrackedEncoders = {
        "h264_mf", "h264_qsv", "h264_nvenc", "h264_amf",
        "libopenh264", "libx264", "hevc_mf", "libx265",
        "libsvtav1", "mjpeg"
    };
    std::string enc_out;
    if (run_probe_command(exe, {"-hide_banner", "-encoders"}, enc_out, 4000)) {
        std::istringstream iss(enc_out);
        std::string line;
        while (std::getline(iss, line)) {
            if (line.size() < 10 || line[1] != 'V') continue;
            std::istringstream lss(line);
            std::string flags, enc_name;
            if (!(lss >> flags >> enc_name)) continue;
            for (const char* tracked : kTrackedEncoders) {
                if (enc_name == tracked) {
                    caps.encoders.push_back(enc_name);
                    break;
                }
            }
        }
    }

    cached = caps;
    initialized = true;
    return cached;
}

std::vector<std::string> select_encoder_chain(
    const StationEvidencePolicy& policy,
    const FfmpegCapabilities& caps
) {
    std::vector<std::string> preferred;
    if (policy.video_codec == "h264_hw" || policy.video_codec == "auto_h264") {
        preferred = {"h264_mf", "h264_qsv", "h264_nvenc", "h264_amf", "libopenh264", "libx264"};
    } else if (policy.video_codec == "h264_x264") {
        preferred = {"libx264", "h264_mf", "libopenh264"};
    } else if (policy.video_codec == "h265") {
        preferred = {"hevc_mf", "libx265", "h264_mf", "libx264"};
    } else if (policy.video_codec == "av1") {
        preferred = {"libsvtav1", "h264_mf", "libx264"};
    } else if (policy.video_codec == "mjpeg") {
        preferred = {"mjpeg", "h264_mf", "libx264"};
    }

    std::vector<std::string> out;
    for (const auto& name : preferred) {
        if (caps.has_encoder(name)) {
            out.push_back(name);
        }
    }
    return out;
}

VideoEncodeResult encode_frames_to_video(
    const std::vector<cv::Mat>& frames_bgr,
    int input_fps,
    const StationEvidencePolicy& policy,
    const std::filesystem::path& output_path_no_ext
) {
    VideoEncodeResult res;
    res.output_fps = policy.video_fps;
    const auto t0 = std::chrono::steady_clock::now();

    if (frames_bgr.empty()) {
        res.error = "NO_FRAMES_TO_ENCODE";
        return res;
    }

    const FfmpegCapabilities caps = probe_ffmpeg_capabilities(false);
    if (!caps.available || caps.executable_path.empty()) {
        res.error = "FFMPEG_NOT_AVAILABLE";
        return res;
    }

    const std::vector<std::string> candidates = select_encoder_chain(policy, caps);
    if (candidates.empty()) {
        res.error = "NO_SUPPORTED_VIDEO_ENCODER";
        return res;
    }

    int target_w = 0;
    int target_h = 0;
    std::vector<cv::Mat> normalized;
    normalized.reserve(frames_bgr.size());
    for (const auto& raw : frames_bgr) {
        if (raw.empty()) continue;
        cv::Mat bgr;
        if (raw.channels() == 3) {
            bgr = raw;
        } else if (raw.channels() == 4) {
            cv::cvtColor(raw, bgr, cv::COLOR_BGRA2BGR);
        } else {
            cv::cvtColor(raw, bgr, cv::COLOR_GRAY2BGR);
        }
        if (target_w == 0) {
            target_w = (bgr.cols / 2) * 2;
            target_h = (bgr.rows / 2) * 2;
            if (target_w < 16 || target_h < 16) {
                res.error = "INVALID_FRAME_DIMENSIONS";
                return res;
            }
        }
        if (bgr.cols != target_w || bgr.rows != target_h) {
            cv::Mat resized;
            cv::resize(bgr, resized, cv::Size(target_w, target_h), 0, 0, cv::INTER_AREA);
            bgr = resized;
        }
        if (!bgr.isContinuous()) {
            bgr = bgr.clone();
        }
        normalized.push_back(std::move(bgr));
    }

    if (normalized.empty()) {
        res.error = "NO_VALID_FRAMES_TO_ENCODE";
        return res;
    }

    const std::string ext = (policy.video_container == "mkv") ? ".mkv" : ".mp4";
    const std::string mime = (policy.video_container == "mkv") ? "video/x-matroska" : "video/mp4";
    std::filesystem::path final_path = output_path_no_ext;
    final_path += ext;

    std::error_code ec;
    if (final_path.has_parent_path()) {
        std::filesystem::create_directories(final_path.parent_path(), ec);
    }

    const std::filesystem::path ffmpeg_exe = path_from_utf8(caps.executable_path);
    std::string last_err;
    for (const auto& encoder : candidates) {
        std::filesystem::path tmp_path = final_path;
        tmp_path += L".tmp_" + std::to_wstring(GetCurrentProcessId()) + L"_" +
                    path_from_utf8(random_token_hex(4)).wstring() + path_from_utf8(ext).wstring();

        std::string err;
        const bool ok = try_encode_with_encoder(
            ffmpeg_exe,
            normalized,
            target_w,
            target_h,
            input_fps,
            encoder,
            policy,
            tmp_path,
            err
        );
        if (ok && std::filesystem::is_regular_file(tmp_path, ec)) {
            const uint64_t fsz = std::filesystem::file_size(tmp_path, ec);
            if (!ec && fsz > 0) {
                std::filesystem::rename(tmp_path, final_path, ec);
                if (ec) {
                    std::filesystem::remove(final_path, ec);
                    ec.clear();
                    std::filesystem::rename(tmp_path, final_path, ec);
                }
                if (!ec && std::filesystem::is_regular_file(final_path, ec)) {
                    std::vector<uint8_t> bytes;
                    if (read_file_bytes(final_path, bytes) && !bytes.empty()) {
                        res.ok = true;
                        res.file_path = final_path;
                        res.mime_type = mime;
                        res.encoder_used = encoder;
                        res.sha256 = sha256_hex(bytes);
                        res.size_bytes = bytes.size();
                        res.encoded_frames = static_cast<int>(normalized.size());
                        const auto t1 = std::chrono::steady_clock::now();
                        res.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                        return res;
                    }
                }
            }
        }
        std::filesystem::remove(tmp_path, ec);
        last_err = encoder + ": " + (err.empty() ? "UNKNOWN_FAIL" : err);
    }

    const auto t1 = std::chrono::steady_clock::now();
    res.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    res.error = last_err.empty() ? "ENCODE_FAILED" : last_err;
    return res;
}

}  // namespace igbt::evidence

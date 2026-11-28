# Changelog

All notable technical changes to the IGBT 单管透明料管视觉防呆系统 are documented in this file.

## [v4.9.0] - 2026-11-29

### Added
- **工位网络身份与局域网 IP 自动识别**（`cpp_backend/include/igbt/evidence/evidence_policy.hpp`、`cpp_backend/src/evidence/evidence_policy.cpp`、`cpp_backend/CMakeLists.txt` 链接 `iphlpapi`）
  - 通过 Windows 原生 `GetAdaptersAddresses` 枚举物理局域网 IPv4 适配器，自动过滤回环地址、`169.254.*`（APIPA）及常见虚拟网卡。
  - 支持固定物理网卡 MAC 绑定、`enforce_fixed_ip` 漂移检测告警，以及可配置的 `line_name`（预设 `一线` / `二线` / `三线` 或自定义）、`station_id` 与 `operator_id`（替代默认硬编码 `"OP_STATION_01"`）。
  - 数据库新增 `station_evidence_policy` 单例持久化表（`schema_migrator.cpp`、`config_optics_repo.cpp`、`database.hpp`）。
- **GDI 毫秒级中文追溯水印与双保留机制**（`cpp_backend/include/igbt/evidence/watermark_renderer.hpp`、`cpp_backend/src/evidence/watermark_renderer.cpp`）
  - 动态加载 `gdi32.dll` 微软雅黑字体在画面底部深色半透明条烧录毫秒时间戳（`.mmm`）、局域网 IP、产线/工位、工号、周期/工单批次及判定原因（附 OpenCV 兜底路径）。
  - 实时 MJPEG 流保持轻量无水印，报警单帧、手拍抓拍与连拍视频帧烧录追溯水印；开启 `retain_raw_frames` 时保留无水印原始连拍帧供模型复盘训练。
- **FFmpeg 纯无声（`-an`）可配置视频归档与 HTTP Range 流**（`cpp_backend/include/igbt/evidence/ffmpeg_video_encoder.hpp`、`cpp_backend/src/evidence/ffmpeg_video_encoder.cpp`、`cpp_backend/include/igbt/async_evidence_writer.hpp`）
  - 永久锁定禁用音频录制与编码（`-an`），`PUT /api/evidence/policy` 提交 `disable_audio: false` 时以 HTTP `422 AUDIO_RECORDING_LOCKED_DISABLED` 拒绝。
  - 支持封装容器（`fmp4` / `mp4` / `mkv`）、编码器（`auto_h264` / `h264_hw` / `h264_x264` / `h265` / `av1` / `mjpeg`）、保存帧率（`5` / `15` / `25` / `30 FPS`，`30 FPS` 自动切换为 25 FPS 满帧环形缓冲 `stride=1, pre=50, post=50` 并编码 30 FPS 封装流）及码率控制（`crf` / `vbr` / `cbr` 与目标/峰值 kbps）。
  - 异步写盘后回调 `StationDatabase::register_burst_video_evidence()` 入库 `anomaly_video` 资产（`evidence_model_repo.cpp`、`vision_evidence_dispatch.cpp`、`model_and_frame_access.cpp`）。
- **HTTP 接口与前端 HMI 联调能力**
  - `routes_station.cpp` 新增 `GET /api/system/network`、`GET/PUT /api/evidence/policy`，补齐 `GET /api/diagnostics/runtime` 身份/策略/FFmpeg 字段，并修复离线/持久化态 `/api/state` 透传 `station_identity`、`evidence_policy` 与 `operator_anon_id`。
  - `routes_audit.cpp` 升级 `GET /api/evidence/:evidence_id/file` 支持 `Accept-Ranges: bytes`、`206 Partial Content` 与 `416`。
  - 前端新增 `src/features/settings/EvidencePolicyCard.tsx` 并挂载于 `SettingsSubView.tsx`；扩展 `StationTopbar.tsx`、`Filmstrip.tsx`、`RecordsSubView.tsx`、`StationModals.tsx`、`useStationController.ts`、`App.tsx`、`types/station.ts` 与 `index.css`，支持顶栏工位 IP 展示、漂移横幅及弹窗原生静音 `<video controls>` 回放与下载。

### Changed & Fixed
- 更新 `cpp_backend/scripts/run_static_analysis.ps1` 将 `^src/evidence/.*` 纳入严格 0 警告检查。
- 修正 `routes_audit.cpp` 字符串裁剪为 `resize()` 消除 `cppcheck [uselessCallsSubstr]` 告警；分离前端 `imageEv` 与 `anomaly_video` 匹配逻辑，避免视频路径写入 `<img>` 缩略图。
- 同步更新 `项目索引.md`、`docs/模块地图.md` 与 `项目记忆.md`。

### Verification Summary
- **C++20 后端**：`cmake --build cpp_backend/build -j 8` 零错误零告警；`ctest --test-dir cpp_backend/build --output-on-failure` **2/2 通过**（`test_cpp_station` 14/14 含真实 `ffmpeg.exe` 8.0.1 30 FPS `fmp4`、`ffprobe` 零音轨校验与 `206`/`416` Range 测试；720P 黄金帧回放 `14/14`、`FN=0`、`206` 帧 `P50=3.11 ms` / `P95=4.203 ms`）。
- **C++ 静态分析**：`run_static_analysis.ps1` 顺序运行 `-Mode strict`（37 TU）与 `-Mode diff`（38 TU）均 `[PASS]`（0 严控告警 / 0 基线回归）。
- **前端 HMI**：`npm run check:typography`（2 CSS + 47 TS/TSX）、`npm run typecheck`、`npx eslint src --max-warnings 0`、`npm run test`（Vitest 5 套件 9 测试，含 `EvidencePolicyAndVideo.test.tsx`）、`npm run build`（刷新 `web/dist`）及 `npm run test:e2e`（Playwright Chromium 6 项）均通过。

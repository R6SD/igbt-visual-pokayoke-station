import {
  Camera,
  ClipboardList,
  Clock,
  Cpu,
  Database,
  Globe,
  HardDrive,
  Inbox,
  Server,
  ShieldCheck,
  Sliders,
  Video,
} from "lucide-react"
import type { Data } from "@/lib/station"

export type Role = "operator" | "engineer"
export type EngineerModule = "monitor" | "ai_studio" | "audit" | "settings"
export type MonitorInspectorTab = "runtime" | "optics"
export type AiStudioTab = "collect" | "inbox" | "train"
export type AuditTab = "records" | "mes" | "storage"
export type SettingsCategory = "camera" | "station_network" | "evidence_video" | "safety_mode" | "history"
export type EngineerSubTab = MonitorInspectorTab | AiStudioTab | AuditTab | SettingsCategory
export type CycleFilter = "ALL" | "PASS" | "ALARM" | "VIEW_INVALID"
export type SampleLabel = "complete" | "crossed_out" | "covered" | "absent" | "unknown_challenge"
export type AutoCaptureLabel = "complete" | "crossed_out" | "covered" | "absent"
export type SampleFilter = "" | SampleLabel

export interface CameraStreamMode {
  width: number
  height: number
  max_fps: number
  fourcc: string
}

export interface CameraDeviceInfo {
  dshow_index: number
  friendly_name: string
  device_path: string
  vid: string
  pid: string
  instance_id: string
  is_usb: boolean
  is_virtual: boolean
  active?: boolean
  supported_modes: CameraStreamMode[]
}

export interface CameraActiveSummary {
  camera_name: string
  camera_device_id: string
  camera_device_path: string
  dshow_index: number
  vid: string
  pid: string
  width: number
  height: number
  requested_width?: number
  requested_height?: number
  online: boolean
  backend: string
}

export interface CameraDevicesResponse {
  devices: CameraDeviceInfo[]
  active: CameraActiveSummary
}

export interface AutoCaptureState {
  enabled: boolean
  every_n_frames: number
  label: AutoCaptureLabel
  pipe_color: string
  physical_tube_id: string
  max_samples: number
  captured_count: number
}

export interface NetworkAdapterInfo {
  name: string
  description: string
  mac: string
  ipv4: string
  has_gateway: boolean
  is_private_lan: boolean
  is_virtual: boolean
}

export interface NetworkIdentitySnapshot {
  adapters: NetworkAdapterInfo[]
  resolved_ip: string
  resolved_mac: string
  resolved_adapter_name: string
  ip_drift_detected: boolean
  expected_fixed_ip: string
  enforce_fixed_ip: boolean
}

export type VideoContainer = "fmp4" | "mp4" | "mkv"
export type VideoCodec = "auto_h264" | "h264_hw" | "h264_x264" | "h265" | "av1" | "mjpeg"
export type VideoFps = 5 | 15 | 25 | 30
export type RateControlMode = "crf" | "vbr" | "cbr"

export interface StationEvidencePolicy {
  line_name: string
  station_id: string
  operator_id: string
  bound_adapter_mac: string
  enforce_fixed_ip: boolean
  expected_fixed_ip: string
  watermark_enabled: boolean
  wm_show_timestamp: boolean
  wm_show_lan_ip: boolean
  wm_show_line_station: boolean
  wm_show_operator_id: boolean
  wm_show_cycle_lot: boolean
  wm_show_reason: boolean
  retain_raw_frames: boolean
  video_enabled: boolean
  video_container: VideoContainer
  video_codec: VideoCodec
  video_fps: VideoFps
  rate_control_mode: RateControlMode
  crf: number
  target_bitrate_kbps: number
  max_bitrate_kbps: number
  disable_audio: true
}

export interface FfmpegCapabilities {
  available: boolean
  executable_path: string
  version_line: string
  encoders: string[]
}

export const defaultEvidencePolicy: StationEvidencePolicy = {
  line_name: "一线",
  station_id: "ST-01",
  operator_id: "OP_STATION_01",
  bound_adapter_mac: "",
  enforce_fixed_ip: false,
  expected_fixed_ip: "",
  watermark_enabled: true,
  wm_show_timestamp: true,
  wm_show_lan_ip: true,
  wm_show_line_station: true,
  wm_show_operator_id: true,
  wm_show_cycle_lot: true,
  wm_show_reason: true,
  retain_raw_frames: true,
  video_enabled: true,
  video_container: "fmp4",
  video_codec: "auto_h264",
  video_fps: 5,
  rate_control_mode: "crf",
  crf: 23,
  target_bitrate_kbps: 600,
  max_bitrate_kbps: 1200,
  disable_audio: true,
}

export const lineNamePresets = ["一线", "二线", "三线"] as const
export const videoFpsOptions: VideoFps[] = [5, 15, 25, 30]
export const videoContainerOptions: { id: VideoContainer; label: string }[] = [
  { id: "fmp4", label: "fMP4 (推荐防断电)" },
  { id: "mp4", label: "标准 MP4" },
  { id: "mkv", label: "MKV" },
]
export const videoCodecOptions: { id: VideoCodec; label: string }[] = [
  { id: "auto_h264", label: "自动优先 H.264 硬件加速" },
  { id: "h264_hw", label: "H.264 硬件编码 (MF / QSV / NVENC / AMF)" },
  { id: "h264_x264", label: "H.264 软件编码 (libx264)" },
  { id: "h265", label: "H.265 / HEVC (高压缩比)" },
  { id: "av1", label: "AV1 (libsvtav1)" },
  { id: "mjpeg", label: "Motion JPEG (超低 CPU)" },
]
export const rateControlOptions: { id: RateControlMode; label: string }[] = [
  { id: "crf", label: "CRF 恒定画质" },
  { id: "vbr", label: "VBR 动态码率" },
  { id: "cbr", label: "CBR 恒定码率" },
]

export interface ConfirmDialogState {
  title: string
  description: string
  consequences?: string[]
  confirmLabel: string
  tone: "warn" | "danger"
  requireCheckLabel?: string
  requiresInventory?: boolean
  onConfirm: () => Promise<void>
}

export interface StoredEngineerSession {
  token: string
  expiresAt: number
  lastActiveAt: number
  idleTimeoutMs: number
}

export const ENGINEER_SESSION_KEY = "igbt_engineer_session_v1"
export const IDLE_LOCK_MS = 30 * 60 * 1000
export const DEFAULT_CAMERA_WIDTH = 1280
export const DEFAULT_CAMERA_HEIGHT = 720
export const POLL_TIMEOUT_MS = 4000
export const MIN_ROI_SPAN = 0.005

export const roiNames = ["tube_roi", "label_roi", "label_contact_roi", "left_grip_zone", "right_grip_zone"]
export const roiLabels: Record<string, string> = {
  tube_roi: "料管整体",
  label_roi: "防呆标签",
  label_contact_roi: "标签接触",
  left_grip_zone: "左握持区",
  right_grip_zone: "右握持区",
}
export const roiColors = ["#e2531b", "#2f6fdb", "#d43d8f", "#8a5cd6", "#1e9b55"]

export const defaultStandardRois: Record<string, [number, number, number, number]> = {
  tube_roi: [0.16, 0.42, 0.84, 0.58],
  label_roi: [0.43, 0.45, 0.57, 0.55],
  label_contact_roi: [0.4, 0.38, 0.6, 0.62],
  left_grip_zone: [0.16, 0.34, 0.31, 0.82],
  right_grip_zone: [0.69, 0.34, 0.84, 0.82],
}

export const simScenarios: { id: string; label: string; tone?: string }[] = [
  { id: "a_pass", label: "划除放行" },
  { id: "b_pass", label: "遮挡放行" },
  { id: "c_pass", label: "脱落放行" },
  { id: "alarm", label: "未处理报警", tone: "bad" },
  { id: "glare_invalid", label: "反光受阻", tone: "warn" },
  { id: "reset", label: "恢复实时" },
]

export const thresholdFields: [string, string, string][] = [
  ["hand_glove_confidence", "手套置信", "0.01"],
  ["label_min_confidence", "分类置信", "0.01"],
  ["label_min_margin", "置信差值", "0.01"],
  ["stable_state_ms", "稳定毫秒", "1"],
  ["c_absent_duration_ms", "脱落确认(ms)", "100"],
  ["min_stable_frames", "稳定帧数", "1"],
  ["min_laplacian_variance", "清晰下限", "0.1"],
  ["min_brightness", "亮度下限", "1"],
  ["max_brightness", "亮度上限", "1"],
  ["max_overexposed_fraction", "反光上限", "0.01"],
]

export type DenoiseMode = "off" | "balanced" | "low_light"

export interface UvcPropRange {
  supported: boolean
  min: number
  max: number
  step: number
  default: number
  value: number
}

export interface UniversalOpticsCaps {
  ok: boolean
  device_path: string
  sharpness_applied: boolean
  powerline_applied: boolean
  backlight_applied: boolean
  sharpness: UvcPropRange
  powerline: UvcPropRange
  backlight_comp: UvcPropRange
  gain: UvcPropRange
}

export interface InboxItem {
  item_id: string
  predicted_label: string
  confidence: number
  reason: string
  pipe_color: string
  box_xyxy: string
  captured_at_utc: string
  image_url: string
}

export interface HoldoutPrediction {
  sample_id: string
  true_label: string
  pred_label: string
  confidence: number
  margin: number
  is_error: boolean
  image_url: string
}

export const engineerModules: { id: EngineerModule; label: string; title: string; icon: typeof Camera }[] = [
  { id: "monitor", label: "监看", title: "实时监看与画质", icon: Camera },
  { id: "ai_studio", label: "模型", title: "AI 工坊", icon: Cpu },
  { id: "audit", label: "追溯", title: "追溯审计", icon: ClipboardList },
  { id: "settings", label: "设置", title: "系统设置", icon: Sliders },
]

export const aiStudioTabs: { id: AiStudioTab; label: string; icon: typeof Database }[] = [
  { id: "collect", label: "采集标注", icon: Database },
  { id: "inbox", label: "难例审核", icon: Inbox },
  { id: "train", label: "训练部署", icon: Cpu },
]

export const auditTabs: { id: AuditTab; label: string; icon: typeof ClipboardList }[] = [
  { id: "records", label: "周期记录", icon: ClipboardList },
  { id: "mes", label: "MES 发件箱", icon: Server },
  { id: "storage", label: "存储管理", icon: HardDrive },
]

export const settingsCategories: { id: SettingsCategory; label: string; icon: typeof Sliders }[] = [
  { id: "camera", label: "相机硬件", icon: Camera },
  { id: "station_network", label: "工位网卡", icon: Globe },
  { id: "evidence_video", label: "水印录像", icon: Video },
  { id: "safety_mode", label: "安全与权限", icon: ShieldCheck },
  { id: "history", label: "配置历史", icon: Clock },
]

export const sampleClassDefs: {
  id: SampleLabel
  title: string
  short: string
}[] = [
  { id: "complete", title: "抓拍 · 完整", short: "完整" },
  { id: "crossed_out", title: "抓拍 · 已划除", short: "已划除" },
  { id: "covered", title: "抓拍 · 已遮挡", short: "已遮挡" },
  { id: "absent", title: "抓拍 · 已脱落", short: "已脱落" },
  { id: "unknown_challenge", title: "抓拍 · 挑战", short: "挑战" },
]

export const sampleFilterOptions: { id: SampleFilter; label: string }[] = [
  { id: "", label: "全部" },
  { id: "complete", label: "完整" },
  { id: "crossed_out", label: "已划除" },
  { id: "covered", label: "已遮挡" },
  { id: "absent", label: "已脱落" },
  { id: "unknown_challenge", label: "挑战" },
]

export function parseAutoCapture(raw: unknown): AutoCaptureState | null {
  if (!raw || typeof raw !== "object") return null
  const src =
    "auto_capture" in (raw as Record<string, unknown>) &&
    typeof (raw as Record<string, unknown>).auto_capture === "object" &&
    (raw as Record<string, unknown>).auto_capture !== null
      ? ((raw as Record<string, unknown>).auto_capture as Record<string, unknown>)
      : (raw as Record<string, unknown>)
  if (typeof src.enabled !== "boolean" && src.captured_count === undefined && src.every_n_frames === undefined) {
    return null
  }
  const rawLabel = String(src.label || "complete")
  const validLabel: AutoCaptureLabel =
    rawLabel === "crossed_out" || rawLabel === "covered" || rawLabel === "absent" ? rawLabel : "complete"
  return {
    enabled: Boolean(src.enabled),
    every_n_frames: Math.max(1, Number(src.every_n_frames) || 10),
    label: validLabel,
    pipe_color: String(src.pipe_color || "yellow"),
    physical_tube_id: String(src.physical_tube_id || "UNGROUPED"),
    max_samples: Math.max(1, Number(src.max_samples) || 200),
    captured_count: Math.max(0, Number(src.captured_count) || 0),
  }
}

export function toHeaderValue(raw: string, fallback: string): string {
  const trimmed = raw.trim()
  if (!trimmed) return fallback
  if (/^[\x20-\x7E]+$/.test(trimmed)) return trimmed
  return encodeURIComponent(trimmed)
}

export function isValidRoiBox(box: unknown): box is [number, number, number, number] {
  if (!Array.isArray(box) || box.length !== 4) return false
  const [x1, y1, x2, y2] = box.map(Number)
  if (![x1, y1, x2, y2].every(Number.isFinite)) return false
  return x1 >= 0 && y1 >= 0 && x2 <= 1 && y2 <= 1 && x2 - x1 >= MIN_ROI_SPAN && y2 - y1 >= MIN_ROI_SPAN
}

export function isEditableTarget(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false
  if (target.isContentEditable) return true
  return Boolean(target.closest('input, textarea, select, [contenteditable="true"]'))
}

export function isInteractiveTarget(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false
  if (target.isContentEditable) return true
  return Boolean(
    target.closest(
      'button, a[href], input, select, textarea, summary, details, [contenteditable="true"], [role="button"], [role="link"], [role="tab"], [role="switch"], [role="checkbox"], [role="radio"], [role="menuitem"], [role="combobox"], [role="listbox"], [role="option"], [role="slider"]'
    )
  )
}

const RANGE_COMMIT_KEYS = new Set([
  "ArrowLeft",
  "ArrowRight",
  "ArrowUp",
  "ArrowDown",
  "Home",
  "End",
  "PageUp",
  "PageDown",
])

export function isRangeCommitKey(key: string): boolean {
  return RANGE_COMMIT_KEYS.has(key)
}

export function readStoredThemePreference(): "light" | "dark" {
  const q = new URLSearchParams(window.location.search).get("theme")
  if (q === "dark" || q === "light") return q
  try {
    return window.localStorage.getItem("igbt-ui-theme") === "light" ? "light" : "dark"
  } catch {
    return "dark"
  }
}

export function writeStoredThemePreference(nextTheme: "light" | "dark"): void {
  try {
    window.localStorage.setItem("igbt-ui-theme", nextTheme)
  } catch {
    /* 保留内存状态 */
  }
}

export function getClassCounts(ds: Data): Record<string, number> {
  return ds?.class_counts || ds?.counts_by_class || {}
}

export function isDatasetReady(ds: Data): boolean {
  return Boolean(ds?.ready_to_train ?? ds?.ready_for_training)
}

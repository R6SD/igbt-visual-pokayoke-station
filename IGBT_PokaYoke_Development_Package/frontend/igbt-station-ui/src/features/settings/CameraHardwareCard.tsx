import { useCallback, useEffect, useRef, useState } from "react"
import { Camera, Check, FlipHorizontal2, RefreshCw } from "lucide-react"
import { api } from "@/api/stationClient"
import type { Data } from "@/lib/station"
import {
  DEFAULT_CAMERA_HEIGHT,
  DEFAULT_CAMERA_WIDTH,
  type CameraActiveSummary,
  type CameraDeviceInfo,
  type CameraDevicesResponse,
  type CameraStreamMode,
  type EngineerModule,
  type EngineerSubTab,
} from "@/types/station"

const fallbackModes: CameraStreamMode[] = [
  { width: 1280, height: 720, max_fps: 30, fourcc: "MJPG" },
  { width: 1920, height: 1080, max_fps: 30, fourcc: "MJPG" },
  { width: 640, height: 480, max_fps: 30, fourcc: "MJPG" },
]

function formatModeKey(w: number, h: number): string {
  return `${w}x${h}`
}

function pickBestModeForDevice(dev: CameraDeviceInfo | undefined, desiredMode: string): string {
  const devModes =
    dev && Array.isArray(dev.supported_modes) && dev.supported_modes.length > 0
      ? dev.supported_modes
      : fallbackModes
  if (devModes.some((m) => formatModeKey(m.width, m.height) === desiredMode)) {
    return desiredMode
  }
  const preferred = devModes.find((m) => m.width === 1280 && m.height === 720) ?? devModes[0]
  return preferred ? formatModeKey(preferred.width, preferred.height) : "1280x720"
}

function parseModeKey(key: string): { width: number; height: number } {
  const [wStr, hStr] = key.split("x")
  return {
    width: Number(wStr) || DEFAULT_CAMERA_WIDTH,
    height: Number(hStr) || DEFAULT_CAMERA_HEIGHT,
  }
}

export function CameraHardwareCard({
  state,
  config,
  token,
  mirrorHorizontal,
  togglingMirror,
  flash,
  onToggleMirror,
  onSaved,
  onNavigate,
}: {
  state: Data
  config: Data
  token: string
  mirrorHorizontal: boolean
  togglingMirror: boolean
  flash: (s: string) => void
  onToggleMirror: (mirror: boolean) => void
  onSaved: () => void | Promise<void>
  onNavigate: (module: EngineerModule, subTab?: EngineerSubTab) => void
}) {
  const [devices, setDevices] = useState<CameraDeviceInfo[]>([])
  const [active, setActive] = useState<CameraActiveSummary | null>(null)
  const [selectedPath, setSelectedPath] = useState<string>(() =>
    String(state.camera_device_path || config.camera_device_id || "")
  )
  const [selectedMode, setSelectedMode] = useState<string>(() =>
    formatModeKey(
      Number(config.camera_width || state.camera_width) || DEFAULT_CAMERA_WIDTH,
      Number(config.camera_height || state.camera_height) || DEFAULT_CAMERA_HEIGHT
    )
  )
  const [scanning, setScanning] = useState(false)
  const [applying, setApplying] = useState(false)
  const [loadError, setLoadError] = useState("")
  const fallbackDefaultsRef = useRef({
    deviceId: String(config.camera_device_id || ""),
    width: Number(config.camera_width || state.camera_width) || DEFAULT_CAMERA_WIDTH,
    height: Number(config.camera_height || state.camera_height) || DEFAULT_CAMERA_HEIGHT,
  })
  useEffect(() => {
    fallbackDefaultsRef.current = {
      deviceId: String(config.camera_device_id || ""),
      width: Number(config.camera_width || state.camera_width) || DEFAULT_CAMERA_WIDTH,
      height: Number(config.camera_height || state.camera_height) || DEFAULT_CAMERA_HEIGHT,
    }
  }, [config.camera_device_id, config.camera_height, config.camera_width, state.camera_height, state.camera_width])

  const applyDevicesResponse = useCallback((res: CameraDevicesResponse) => {
    const list = Array.isArray(res.devices) ? res.devices : []
    setDevices(list)
    if (res.active) setActive(res.active)

    const fallback = fallbackDefaultsRef.current
    const w = Number(res.active?.requested_width || fallback.width) || DEFAULT_CAMERA_WIDTH
    const h = Number(res.active?.requested_height || fallback.height) || DEFAULT_CAMERA_HEIGHT
    const desiredMode = formatModeKey(w, h)

    setSelectedPath((prev) => {
      const nextPath =
        prev && list.some((d) => (d.device_path || `CAM_${d.dshow_index}`) === prev)
          ? prev
          : (() => {
              const activeDev = list.find((d) => d.active) || list.find((d) => !d.is_virtual) || list[0]
              if (activeDev) return activeDev.device_path || `CAM_${activeDev.dshow_index}`
              return String(res.active?.camera_device_path || fallback.deviceId || "")
            })()
      const nextDev = list.find((d) => (d.device_path || `CAM_${d.dshow_index}`) === nextPath) || list[0]
      setSelectedMode(pickBestModeForDevice(nextDev, desiredMode))
      return nextPath
    })
  }, [])

  const scanDevices = useCallback(
    async (notify = false) => {
      setScanning(true)
      try {
        const res = await api<CameraDevicesResponse>("/api/camera/devices?rescan=1", {}, token)
        applyDevicesResponse(res)
        setLoadError("")
        if (notify) {
          const count = Array.isArray(res.devices) ? res.devices.length : 0
          flash(count > 0 ? `已识别 ${count} 台相机设备` : "未检测到可用物理相机")
        }
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err)
        setLoadError(msg)
        if (notify) flash(`扫描相机失败：${msg}`)
      } finally {
        setScanning(false)
      }
    },
    [applyDevicesResponse, flash, token]
  )

  useEffect(() => {
    const controller = new AbortController()
    let activeFlag = true
    void api<CameraDevicesResponse>("/api/camera/devices?rescan=1", { signal: controller.signal }, token)
      .then((res) => {
        if (!activeFlag) return
        applyDevicesResponse(res)
        setLoadError("")
      })
      .catch((err) => {
        if (!activeFlag || (err instanceof DOMException && err.name === "AbortError")) return
        setLoadError(err instanceof Error ? err.message : String(err))
      })
    return () => {
      activeFlag = false
      controller.abort()
    }
  }, [applyDevicesResponse, token])

  const currentDevice =
    devices.find((d) => (d.device_path || `CAM_${d.dshow_index}`) === selectedPath) || devices[0]
  const rawModes =
    currentDevice && Array.isArray(currentDevice.supported_modes) && currentDevice.supported_modes.length > 0
      ? currentDevice.supported_modes
      : fallbackModes
  const modes = rawModes.some((m) => formatModeKey(m.width, m.height) === selectedMode)
    ? rawModes
    : [
        ...rawModes,
        {
          ...parseModeKey(selectedMode),
          max_fps: 30,
          fourcc: "MJPG",
        },
      ]

  const applySelection = async () => {
    if (!token) return flash("请重新登录")
    const targetPath =
      selectedPath ||
      currentDevice?.device_path ||
      (currentDevice ? `CAM_${currentDevice.dshow_index}` : String(config.camera_device_id || "CAM_STATION_01"))
    const { width, height } = parseModeKey(selectedMode)
    setApplying(true)
    try {
      const res = await api<{
        selected?: CameraActiveSummary
        devices?: CameraDevicesResponse
      }>(
        "/api/camera/select",
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            device_path: targetPath,
            width,
            height,
          }),
        },
        token
      )
      if (res.devices) applyDevicesResponse(res.devices)
      flash(
        `已绑定相机：${res.selected?.camera_name || currentDevice?.friendly_name || targetPath} (${width} × ${height})`
      )
      await onSaved()
    } catch (err) {
      flash(`相机绑定失败：${err instanceof Error ? err.message : String(err)}`)
    } finally {
      setApplying(false)
    }
  }

  const activeName =
    active?.camera_name ||
    (state.camera_name ? String(state.camera_name) : "") ||
    currentDevice?.friendly_name ||
    "未检测到相机"
  const activeVidPid =
    active?.vid && active?.pid
      ? `${active.vid}:${active.pid}`
      : currentDevice?.vid && currentDevice?.pid
        ? `${currentDevice.vid}:${currentDevice.pid}`
        : "—"
  const activeRes = `${Number(state.camera_width || active?.width) || DEFAULT_CAMERA_WIDTH} × ${
    Number(state.camera_height || active?.height) || DEFAULT_CAMERA_HEIGHT
  }`

  return (
    <div className="settings-card-grid">
      <section className="settings-card" aria-label="相机硬件自动识别与绑定">
        <div className="settings-card-head">
          <h3>
            <Camera size={16} aria-hidden="true" />
            相机硬件自动识别
          </h3>
          <button
            type="button"
            className="btn ghost sm"
            disabled={scanning}
            onClick={() => void scanDevices(true)}
          >
            <RefreshCw size={14} aria-hidden="true" />
            {scanning ? "扫描中…" : "重新扫描硬件"}
          </button>
        </div>

        <div className="camera-active-strip" aria-label="当前在线硬件摘要">
          <div className="camera-active-cell">
            <span>已识别硬件名称</span>
            <b title={activeName}>{activeName}</b>
          </div>
          <div className="camera-active-cell">
            <span>USB VID:PID</span>
            <b className="mono">{activeVidPid}</b>
          </div>
          <div className="camera-active-cell">
            <span>当前分辨率</span>
            <b className="mono">{activeRes}</b>
          </div>
          <div className="camera-active-cell">
            <span>接入状态</span>
            <b style={{ color: state.camera_status === "ONLINE" ? "var(--ok)" : "var(--warn)" }}>
              {state.camera_status === "ONLINE" ? "DirectShow 在线" : "待机 / 离线"}
            </b>
          </div>
        </div>

        {loadError && (
          <div className="evidence-hint-row" role="status">
            <span>硬件枚举提示：{loadError}</span>
          </div>
        )}

        <div className="field">
          <label htmlFor="settings-camera-hardware">选择识别到的相机硬件</label>
          <select
            id="settings-camera-hardware"
            className="rr-input rr-select"
            value={selectedPath}
            onChange={(e) => {
              const nextPath = e.target.value
              setSelectedPath(nextPath)
              const nextDev = devices.find((d) => (d.device_path || `CAM_${d.dshow_index}`) === nextPath)
              setSelectedMode((curMode) => pickBestModeForDevice(nextDev, curMode))
            }}
          >
            {devices.length === 0 ? (
              <option value={selectedPath || "CAM_STATION_01"}>
                {activeName !== "未检测到相机" ? activeName : "暂无 DirectShow 硬件设备"}
              </option>
            ) : (
              devices.map((dev) => {
                const value = dev.device_path || `CAM_${dev.dshow_index}`
                const ids = dev.vid && dev.pid ? ` [${dev.vid}:${dev.pid}]` : ""
                const kindTag = dev.is_virtual ? " [虚拟设备]" : dev.is_usb ? " · 物理 USB" : ""
                return (
                  <option key={value} value={value}>
                    {`${dev.friendly_name}${ids}${kindTag}`}
                  </option>
                )
              })
            )}
          </select>
          <div className="evidence-hint-row">
            <span>系统通过 Windows DirectShow DevicePath 固化绑定物理 USB 口，插拔重连不漂移。</span>
          </div>
        </div>

        <div className="field">
          <label htmlFor="settings-camera-mode">硬件原生分辨率与帧率档位</label>
          <select
            id="settings-camera-mode"
            className="rr-input rr-select mono"
            value={selectedMode}
            onChange={(e) => setSelectedMode(e.target.value)}
          >
            {modes.map((m) => {
              const key = formatModeKey(m.width, m.height)
              const rec = m.width === 1280 && m.height === 720 ? " (推荐 720P)" : ""
              return (
                <option key={key} value={key}>
                  {`${m.width} × ${m.height} · ${m.fourcc} @ ${Math.round(m.max_fps || 30)} FPS${rec}`}
                </option>
              )
            })}
          </select>
        </div>

        <button
          type="button"
          className="btn block"
          disabled={applying || scanning}
          onClick={() => void applySelection()}
        >
          <Check size={16} aria-hidden="true" />
          {applying ? "应用中…" : "应用并绑定相机"}
        </button>
      </section>

      <section className="settings-card" aria-label="光学画面与标定联动">
        <div className="settings-card-head">
          <h3>画面方向与标定联动</h3>
          <span className="tag plain mono">
            {config.roi_config_version && config.roi_config_version !== "ROI_UNCALIBRATED"
              ? String(config.roi_config_version)
              : "未标定"}
          </span>
        </div>

        <div className="toggle-row">
          <div className="toggle-copy">
            <b>
              <FlipHorizontal2 size={16} aria-hidden="true" />
              水平镜像画面
            </b>
          </div>
          <button
            type="button"
            role="switch"
            aria-checked={mirrorHorizontal}
            aria-label="水平镜像开关"
            disabled={togglingMirror}
            className={`studio-switch ${mirrorHorizontal ? "on" : ""}`}
            onClick={() => onToggleMirror(!mirrorHorizontal)}
          >
            <span className="studio-switch-thumb" />
          </button>
        </div>

        <div className="evidence-hint-row">
          <span>若操作员视角与镜头物理左右相反，请开启水平镜像以对齐左手套与右手套位置。</span>
        </div>

        <div className="evidence-hint-row">
          <span>切换分辨率后，建议进入「实时监看 &gt; 画质与视野」复核光学降噪、工作区与阈值设置。</span>
        </div>

        <button
          type="button"
          className="btn ghost block"
          onClick={() => onNavigate("monitor", "optics")}
        >
          前往画质与视野调控
        </button>
      </section>
    </div>
  )
}

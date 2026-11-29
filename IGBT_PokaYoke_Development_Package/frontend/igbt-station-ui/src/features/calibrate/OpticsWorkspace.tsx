import { useCallback, useState } from "react"
import NumberFlow from "@number-flow/react"
import { Aperture, Crosshair, FlipHorizontal, Sliders } from "lucide-react"
import { m } from "motion/react"
import { api } from "@/api/stationClient"
import { CameraFrame } from "@/components/CameraFrame"
import { CalibrationBench } from "@/features/calibrate/CalibrationBench"
import { CameraOpticsCard } from "@/features/optics/CameraOpticsCard"
import { buildSafeConfigPayload, fmt, toFiniteNumber, type Data } from "@/lib/station"
import {
  isRangeCommitKey,
  isValidRoiBox,
  roiNames,
  type DenoiseMode,
  type EngineerModule,
  type EngineerSubTab,
  type UniversalOpticsCaps,
} from "@/types/station"

const DENOISE_OPTIONS: { id: DenoiseMode; label: string }[] = [
  { id: "off", label: "关闭" },
  { id: "balanced", label: "均衡降噪" },
  { id: "low_light", label: "弱光增强" },
]

const POWERLINE_OPTIONS: { hz: number; label: string }[] = [
  { hz: 50, label: "50 Hz" },
  { hz: 60, label: "60 Hz" },
  { hz: -1, label: "自动" },
  { hz: 0, label: "关闭" },
]

const WORKZONE_PRESETS: { id: string; label: string; box: [number, number, number, number] }[] = [
  { id: "full", label: "全画面 (4% 边距)", box: [0.04, 0.04, 0.96, 0.96] },
  { id: "mid", label: "标准中区 (10%)", box: [0.1, 0.1, 0.9, 0.9] },
  { id: "center", label: "紧凑中心 (16%)", box: [0.16, 0.16, 0.84, 0.84] },
]

function boxApproxEqual(a: unknown, b: [number, number, number, number]): boolean {
  if (!Array.isArray(a) || a.length !== 4) return false
  return b.every((v, i) => Math.abs(Number(a[i]) - v) < 0.015)
}

export function OpticsInspectorControls({
  state,
  config,
  token,
  flash,
  onSaved,
  onOpenLegacyBench,
}: {
  state: Data
  config: Data
  token: string
  flash: (s: string) => void
  onSaved: () => Promise<void>
  onOpenLegacyBench: () => void
}) {
  const optics: Data = state.camera_optics && typeof state.camera_optics === "object" ? state.camera_optics : {}
  const hw3a: Data = state.hardware_3a && typeof state.hardware_3a === "object" ? state.hardware_3a : {}
  const univCaps = hw3a.universal_caps as UniversalOpticsCaps | undefined

  const serverDenoise = (optics.denoise_mode || state.denoise_mode || "balanced") as DenoiseMode
  const serverSharpness = toFiniteNumber(optics.sharpness_pct) ?? 15
  const serverPowerline = toFiniteNumber(optics.powerline_hz) ?? 50

  const [sharpnessDraft, setSharpnessDraft] = useState<number | null>(null)
  const sharpnessVal = sharpnessDraft ?? Math.max(0, serverSharpness)
  const [busyKey, setBusyKey] = useState("")

  const updateOptics = useCallback(
    async (patch: Record<string, unknown>, label: string) => {
      if (!token) {
        flash("请先解锁管理权限")
        return
      }
      setBusyKey(label)
      try {
        await api<Data>(
          "/api/camera/optics",
          {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(patch),
          },
          token
        )
        flash(`已更新${label}`)
        await onSaved()
      } catch (err) {
        flash(`光学配置失败：${err instanceof Error ? err.message : err}`)
      } finally {
        setBusyKey("")
      }
    },
    [token, flash, onSaved]
  )

  const updateWorkzoneConfig = useCallback(
    async (overrides: { roi_lock_enabled?: boolean; workzone_roi?: [number, number, number, number] }, label: string) => {
      if (!token) {
        flash("请先解锁管理权限")
        return
      }
      if (overrides.roi_lock_enabled === true) {
        const bothEnds = config?.camera_covers_both_ends !== false
        const required = bothEnds ? roiNames : roiNames.slice(0, 3)
        const rois = config?.rois && typeof config.rois === "object" ? (config.rois as Data) : {}
        const hasAll = required.every((k) => isValidRoiBox(rois[k]))
        if (!hasAll) {
          flash("请先在「五区坐标微调画布」完成标定后再启用严格锁定")
          return
        }
      }
      setBusyKey(label)
      try {
        const body = buildSafeConfigPayload(config, overrides)
        await api<Data>(
          "/api/config",
          {
            method: "PUT",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(body),
          },
          token
        )
        flash(`已保存${label}`)
        await onSaved()
      } catch (err) {
        flash(`视野策略保存失败：${err instanceof Error ? err.message : err}`)
      } finally {
        setBusyKey("")
      }
    },
    [config, token, flash, onSaved]
  )

  const roiLockEnabled = Boolean(config.roi_lock_enabled ?? state.roi_lock_enabled ?? false)
  const denoiseMs = toFiniteNumber(state.denoise_ms) ?? 0
  const sharpCap = univCaps?.sharpness

  const commitSharpnessDraft = () => {
    if (sharpnessDraft === null || sharpnessDraft === serverSharpness) {
      setSharpnessDraft(null)
      return
    }
    const nextSharpness = sharpnessDraft
    void updateOptics({ sharpness_pct: nextSharpness }, "锐度参数").finally(() =>
      setSharpnessDraft(null)
    )
  }

  return (
    <div className="optics-desk-grid">
      <section className="optics-control-card" aria-label="实时时间降噪">
        <div className="inspector-section-head">
          <h3>实时画面降噪</h3>
          <span className="tag plain mono">
            <NumberFlow
              className="num-flow"
              value={denoiseMs}
              format={{ minimumFractionDigits: 2, maximumFractionDigits: 2 }}
            />{" "}
            ms
          </span>
        </div>
        <div className="seg-toggle" role="group" aria-label="降噪模式选择">
          {DENOISE_OPTIONS.map((opt) => {
            const active = serverDenoise === opt.id
            return (
              <button
                key={opt.id}
                type="button"
                className={`seg-btn ${active ? "on" : ""}`}
                disabled={busyKey === "降噪模式"}
                aria-pressed={active}
                onClick={() => void updateOptics({ denoise_mode: opt.id }, "降噪模式")}
              >
                {active && (
                  <m.span
                    layoutId="denoise-seg-pill"
                    className="seg-btn-pill"
                    transition={{ type: "spring", stiffness: 420, damping: 34 }}
                    aria-hidden="true"
                  />
                )}
                <span>{opt.label}</span>
              </button>
            )
          })}
        </div>
      </section>

      <section className="optics-control-card" aria-label="通用 UVC 硬件画质">
        <div className="inspector-section-head">
          <h3>通用相机硬件调控</h3>
          <span className="tag plain">UVC 自动适配</span>
        </div>

        <div>
          <div className="optics-slider-head">
            <label htmlFor="uvc-sharpness-range">硬件锐度（低锐度降噪更纯净）</label>
            <span className="mono">
              <NumberFlow className="num-flow" value={sharpnessVal} />%
            </span>
          </div>
          <input
            id="uvc-sharpness-range"
            type="range"
            className="optics-range-input"
            min={0}
            max={100}
            step={1}
            aria-label="硬件锐度百分比"
            value={sharpnessVal}
            onChange={(e) => setSharpnessDraft(Number(e.target.value))}
            onMouseUp={commitSharpnessDraft}
            onTouchEnd={commitSharpnessDraft}
            onKeyUp={(e) => {
              if (isRangeCommitKey(e.key)) {
                commitSharpnessDraft()
              }
            }}
          />
        </div>

        <div>
          <div className="optics-slider-head" style={{ marginBottom: 8 }}>
            <span>工频抗闪烁</span>
            <span className="sub-cap">{serverPowerline === 50 ? "中国/欧标 50Hz" : serverPowerline === 60 ? "60Hz" : "驱动自适"}</span>
          </div>
          <div className="seg-toggle" role="group" aria-label="工频抗闪烁频率">
            {POWERLINE_OPTIONS.map((opt) => {
              const active = serverPowerline === opt.hz
              return (
                <button
                  key={opt.hz}
                  type="button"
                  className={`seg-btn ${active ? "on" : ""}`}
                  disabled={busyKey === "工频抗闪烁"}
                  aria-pressed={active}
                  onClick={() => void updateOptics({ powerline_hz: opt.hz }, "工频抗闪烁")}
                >
                  {active && (
                    <m.span
                      layoutId="powerline-seg-pill"
                      className="seg-btn-pill"
                      transition={{ type: "spring", stiffness: 420, damping: 34 }}
                      aria-hidden="true"
                    />
                  )}
                  <span>{opt.label}</span>
                </button>
              )
            })}
          </div>
        </div>

        <div className="optics-badge-row">
          <span className="optics-cap-pill">
            {sharpCap?.supported
              ? `锐度硬件范围 ${sharpCap.min}..${sharpCap.max}`
              : "锐度由驱动默认控制"}
          </span>
          <span className="optics-cap-pill">
            {univCaps?.powerline?.supported ? "抗闪烁硬件已接管" : "工频自适"}
          </span>
        </div>
      </section>

      <CameraOpticsCard
        state={state}
        config={config}
        valid={Boolean(state.view_valid)}
        token={token}
        flash={flash}
        onRefresh={onSaved}
      />

      <section className="optics-control-card" aria-label="有效工作区与免锁框策略">
        <div className="inspector-section-head">
          <h3>视野跟踪范围</h3>
          <span className="tag pass">{roiLockEnabled ? "五区锁定" : "全幅免锁框"}</span>
        </div>
        <div className="optics-slider-head">
          <span className="sub-cap">默认全画面动态跟踪管体与标签，可选边距过滤背景干扰</span>
        </div>
        <div className="optics-badge-row">
          {WORKZONE_PRESETS.map((p) => {
            const active = !roiLockEnabled && boxApproxEqual(config.workzone_roi, p.box)
            return (
              <button
                key={p.id}
                type="button"
                className={`btn ghost sm ${active ? "btn-active" : ""}`}
                disabled={busyKey !== ""}
                onClick={() =>
                  void updateWorkzoneConfig({ roi_lock_enabled: false, workzone_roi: p.box }, "工作区范围")
                }
              >
                {p.label}
              </button>
            )
          })}
        </div>
      </section>

      <details className="legacy-roi-collapse">
        <summary>
          <span>固定治具五区严格锁定（可选高级）</span>
          <span>{roiLockEnabled ? "已开启" : "已关闭"}</span>
        </summary>
        <div style={{ display: "flex", flexDirection: "column", gap: 12, marginTop: 16 }}>
          <div className="toggle-row">
            <div className="toggle-copy">
              <b>严格校验五区位置漂移</b>
              <span>仅硬治具固定工位开启</span>
            </div>
            <button
              type="button"
              role="switch"
              aria-checked={roiLockEnabled}
              aria-label="严格校验五区开关"
              disabled={busyKey !== ""}
              className={`studio-switch ${roiLockEnabled ? "on" : ""}`}
              onClick={() =>
                void updateWorkzoneConfig({ roi_lock_enabled: !roiLockEnabled }, "五区严格锁定状态")
              }
            >
              <span className="studio-switch-thumb" />
            </button>
          </div>
          <button
            type="button"
            className="btn ghost sm block"
            onClick={onOpenLegacyBench}
          >
            <Sliders size={16} aria-hidden="true" />
            打开五区坐标微调画布
          </button>
        </div>
      </details>
    </div>
  )
}

export function OpticsWorkspace({
  state,
  config,
  token,
  mirrorHorizontal,
  togglingMirror,
  flash,
  onSaved,
  onToggleAuxRois,
  onToggleMirror,
  onNavigate,
}: {
  state: Data
  config: Data
  token: string
  mirrorHorizontal: boolean
  togglingMirror: boolean
  flash: (s: string) => void
  onSaved: () => Promise<void>
  onToggleAuxRois: (show: boolean) => void
  onToggleMirror: (mirror: boolean) => void
  onNavigate: (module: EngineerModule, subTab?: EngineerSubTab) => void
}) {
  const [showLegacyBench, setShowLegacyBench] = useState(false)

  if (showLegacyBench) {
    return (
      <div className="studio-workspace">
        <div className="studio-subbar">
          <span className="sub">固定治具五区严格标定模式（高级）</span>
          <div className="studio-subbar-right">
            <button type="button" className="btn ghost sm" onClick={() => setShowLegacyBench(false)}>
              返回实时监看与画质
            </button>
          </div>
        </div>
        <CalibrationBench
          state={state}
          config={config}
          token={token}
          mirrorHorizontal={mirrorHorizontal}
          togglingMirror={togglingMirror}
          flash={flash}
          onSaved={onSaved}
          onToggleAuxRois={onToggleAuxRois}
          onToggleMirror={onToggleMirror}
          onNavigate={onNavigate}
        />
      </div>
    )
  }

  const optics: Data = state.camera_optics && typeof state.camera_optics === "object" ? state.camera_optics : {}
  const online = state.camera_status === "ONLINE"
  const frameSrc = online ? String(state.live_stream_url || "/api/camera/stream") : undefined
  const auxOn = Boolean(state.show_auxiliary_rois)
  const roiLockEnabled = Boolean(config.roi_lock_enabled ?? state.roi_lock_enabled ?? false)
  const denoiseMs = toFiniteNumber(state.denoise_ms) ?? 0
  const sharpnessVal = toFiniteNumber(optics.sharpness_pct) ?? 15
  const sharpnessCaption = sharpnessVal < 0 ? "自动" : `${sharpnessVal}%`

  return (
    <section className="studio-split" aria-label="光学画质与视野工作台">
      <div className="studio-canvas">
        <header className="studio-canvas-bar">
          <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
            <h2>光学画质与实时视野</h2>
            <span className="tag plain">
              {roiLockEnabled ? "固定五区锁定" : "全画面动态跟踪（免锁框）"}
            </span>
          </div>
          <div className="right">
            <button
              type="button"
              className={`btn ghost sm ${mirrorHorizontal ? "btn-active" : ""}`}
              disabled={togglingMirror}
              onClick={() => onToggleMirror(!mirrorHorizontal)}
            >
              <FlipHorizontal size={16} aria-hidden="true" />
              {mirrorHorizontal ? "镜像开" : "镜像关"}
            </button>
            <button
              type="button"
              className={`btn ghost sm ${auxOn ? "btn-active" : ""}`}
              onClick={() => onToggleAuxRois(!auxOn)}
            >
              <Crosshair size={16} aria-hidden="true" />
              辅助框
            </button>
          </div>
        </header>

        <div className="studio-canvas-body">
          <div className="canvas-16x9">
            <CameraFrame
              src={frameSrc}
              alt="16:9 全景实时光学画面"
              fill
              focusLocked={Boolean(state.view_valid)}
              emptyTitle="等待相机连接"
              captions={{
                tl: (
                  <>
                    <Aperture size={14} aria-hidden="true" />
                    <span>{String(state.camera_name || "UVC 通用相机")}</span>
                  </>
                ),
                tr: <span className="mono">{`${Number(state.camera_width || 1280)}×${Number(state.camera_height || 720)} · ${fmt(state.fps, 1)} FPS`}</span>,
                bl: <span className="mono">{`降噪耗时 ${denoiseMs.toFixed(2)} ms · 锐度 ${sharpnessCaption}`}</span>,
              }}
            />
          </div>
        </div>
      </div>

      <aside className="studio-inspector" aria-label="光学与降噪调控面板">
        <div className="studio-inspector-scroll-wrap">
          <div className="studio-inspector-body">
            <OpticsInspectorControls
              state={state}
              config={config}
              token={token}
              flash={flash}
              onSaved={onSaved}
              onOpenLegacyBench={() => setShowLegacyBench(true)}
            />
          </div>
        </div>
      </aside>
    </section>
  )
}

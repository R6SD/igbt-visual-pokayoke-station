import { useCallback, useEffect, useRef, useState } from "react"
import { Crosshair, FlipHorizontal2, Upload } from "lucide-react"
import { api } from "@/api/stationClient"
import tubeBlueImg from "@/assets/showcase/tube-blue.jpg"
import tubeYellowImg from "@/assets/showcase/tube-yellow.jpg"
import { Input } from "@/components/ui/input"
import { EvidencePolicyCard } from "@/features/settings/EvidencePolicyCard"
import { dateTimeOf, type Data } from "@/lib/station"
import {
  DEFAULT_CAMERA_HEIGHT,
  DEFAULT_CAMERA_WIDTH,
  defaultStandardRois,
  isValidRoiBox,
  roiColors,
  roiLabels,
  roiNames,
  thresholdFields,
} from "@/types/station"

export function SettingsSubView({
  state,
  config,
  history,
  token,
  mirrorHorizontal,
  togglingMirror,
  flash,
  onSaved,
  onToggleAuxRois,
  onToggleMirror,
  onSwitchWorkMode,
}: {
  state: Data
  config: Data
  history: Data[]
  token: string
  mirrorHorizontal: boolean
  togglingMirror: boolean
  flash: (s: string) => void
  onSaved: () => void
  onToggleAuxRois: (show: boolean) => void
  onToggleMirror: (mirror: boolean) => void
  onSwitchWorkMode: (mode: "debug" | "strict") => void
}) {
  const [rois, setRois] = useState<Data>(() =>
    config.rois && Object.keys(config.rois).length > 0 ? config.rois : defaultStandardRois
  )
  const [width, setWidth] = useState(String(config.camera_width || DEFAULT_CAMERA_WIDTH))
  const [height, setHeight] = useState(String(config.camera_height || DEFAULT_CAMERA_HEIGHT))
  const [device, setDevice] = useState(config.camera_device_id || "CAM_0")
  const [both, setBoth] = useState(config.camera_covers_both_ends !== false)
  const [thresholds, setThresholds] = useState<Data>(config.thresholds || {})
  const [target, setTarget] = useState(roiNames[0])
  const [image, setImage] = useState<HTMLImageElement | null>(null)
  const [drag, setDrag] = useState<[number, number] | null>(null)
  const [canvasSize, setCanvasSize] = useState<[number, number]>([DEFAULT_CAMERA_WIDTH, DEFAULT_CAMERA_HEIGHT])
  const canvasRefElem = useRef<HTMLCanvasElement | null>(null)

  const activeRois = both ? roiNames : roiNames.slice(0, 3)
  const showAux = Boolean(state.show_auxiliary_rois)
  const workMode = state.work_mode === "strict" ? "strict" : "debug"
  const debugBypassRr = state.red_rabbit?.debug_bypass_enabled !== false
  const [togglingBypass, setTogglingBypass] = useState(false)

  const toggleDebugBypassRr = async () => {
    setTogglingBypass(true)
    try {
      const next = !debugBypassRr
      await api<Data>(
        "/api/red_rabbit/debug_bypass",
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ enabled: next }),
        },
        token
      )
      flash(next ? "桌面调试免首检已开启（仅产线严格模式强制弹出）" : "已关闭桌面调试免首检")
      await onSaved()
    } catch (err) {
      flash(`切换失败：${err instanceof Error ? err.message : String(err)}`)
    } finally {
      setTogglingBypass(false)
    }
  }

  const loadPresetFrame = useCallback((src: string) => {
    const im = new Image()
    im.onload = () => {
      setImage(im)
      setCanvasSize([im.naturalWidth || DEFAULT_CAMERA_WIDTH, im.naturalHeight || DEFAULT_CAMERA_HEIGHT])
    }
    im.src = src
  }, [])

  const prevMirrorRef = useRef<boolean>(mirrorHorizontal)

  useEffect(() => {
    const im = new Image()
    im.onload = () => {
      setImage(im)
      setCanvasSize([im.naturalWidth || DEFAULT_CAMERA_WIDTH, im.naturalHeight || DEFAULT_CAMERA_HEIGHT])
    }
    im.onerror = () => loadPresetFrame(tubeYellowImg)
    im.src = `/api/camera/frame.jpg?t=${Date.now()}`
  }, [loadPresetFrame])

  useEffect(() => {
    if (prevMirrorRef.current === mirrorHorizontal) return
    prevMirrorRef.current = mirrorHorizontal
    const timer = window.setTimeout(() => {
      loadPresetFrame(`/api/camera/frame.jpg?t=${Date.now()}`)
    }, 180)
    return () => window.clearTimeout(timer)
  }, [mirrorHorizontal, loadPresetFrame])

  useEffect(() => {
    const canvas = canvasRefElem.current
    if (!canvas) return
    const ctx = canvas.getContext("2d")
    if (!ctx) return
    const W = canvas.width
    const H = canvas.height
    const u = Math.max(1, W / 960)

    ctx.clearRect(0, 0, W, H)
    ctx.fillStyle = "#14171c"
    ctx.fillRect(0, 0, W, H)

    if (image) {
      ctx.drawImage(image, 0, 0, W, H)
    }

    Object.entries(rois).forEach(([k, b]: [string, unknown]) => {
      if (!Array.isArray(b) || b.length !== 4) return
      const coords = b.map(Number)
      const i = roiNames.indexOf(k)
      const color = roiColors[i < 0 ? 0 : i]
      const rx = coords[0] * W
      const ry = coords[1] * H
      const rw = (coords[2] - coords[0]) * W
      const rh = (coords[3] - coords[1]) * H
      const on = target === k

      ctx.fillStyle = `${color}${on ? "26" : "14"}`
      ctx.fillRect(rx, ry, rw, rh)
      ctx.strokeStyle = color
      ctx.lineWidth = (on ? 2.5 : 1.5) * u
      ctx.setLineDash(on ? [] : [6 * u, 4 * u])
      ctx.strokeRect(rx, ry, rw, rh)
      ctx.setLineDash([])

      const text = roiLabels[k] || k
      ctx.font = '600 16px "Geist Variable", "Microsoft YaHei UI", sans-serif'
      const tw = ctx.measureText(text).width + 16
      const boxH = 24
      ctx.fillStyle = color
      ctx.fillRect(rx, ry - boxH < 0 ? ry : ry - boxH, tw, boxH)
      ctx.fillStyle = "#fff"
      ctx.fillText(text, rx + 8, (ry - boxH < 0 ? ry : ry - boxH) + 18)
    })
  }, [rois, image, target, canvasSize])

  const point = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const r = e.currentTarget.getBoundingClientRect()
    return [
      Math.max(0, Math.min(1, (e.clientX - r.left) / r.width)),
      Math.max(0, Math.min(1, (e.clientY - r.top) / r.height)),
    ] as [number, number]
  }

  const loadImage = (f?: File) => {
    if (!f) return
    const url = URL.createObjectURL(f)
    const im = new Image()
    im.onload = () => {
      setImage(im)
      setCanvasSize([im.naturalWidth || DEFAULT_CAMERA_WIDTH, im.naturalHeight || DEFAULT_CAMERA_HEIGHT])
      URL.revokeObjectURL(url)
    }
    im.onerror = () => {
      URL.revokeObjectURL(url)
      flash("无法解析所选图片")
    }
    im.src = url
  }

  const save = async () => {
    if (!token) return flash("请重新登录")
    const required = both ? roiNames : roiNames.slice(0, 3)
    const invalidRois = required.filter((k) => !isValidRoiBox(rois[k]))
    if (invalidRois.length > 0) {
      return flash(`区域无效：${invalidRois.map((k) => roiLabels[k]).join("、")}`)
    }
    try {
      await api(
        "/api/config",
        {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            camera_device_id: device || "CAM_DEFAULT",
            camera_width: Number(width) || DEFAULT_CAMERA_WIDTH,
            camera_height: Number(height) || DEFAULT_CAMERA_HEIGHT,
            camera_covers_both_ends: both,
            rois: Object.fromEntries(Object.entries(rois).filter(([k]) => required.includes(k))),
            thresholds,
          }),
        },
        token
      )
      flash("参数已保存")
      onSaved()
    } catch (e) {
      flash(`保存失败：${e instanceof Error ? e.message : e}`)
    }
  }

  return (
    <div className="studio-split">
      <section className="studio-canvas" aria-label="五区标定画布">
        <header className="studio-canvas-bar">
          <h2>五区标定</h2>
          <span className="sub">{roiLabels[target]}</span>
          <div className="right">
            <button
              type="button"
              className="btn sm"
              onClick={() => loadPresetFrame(`/api/camera/frame.jpg?t=${Date.now()}`)}
            >
              实时帧
            </button>
            <button type="button" className="btn ghost sm" onClick={() => loadPresetFrame(tubeYellowImg)}>
              黄管
            </button>
            <button type="button" className="btn ghost sm" onClick={() => loadPresetFrame(tubeBlueImg)}>
              蓝管
            </button>
            <button
              type="button"
              className="btn ghost sm"
              onClick={() => {
                setBoth(true)
                setRois(defaultStandardRois)
              }}
            >
              重置
            </button>
            <label htmlFor="settings-roi-image" className="btn ghost sm file-btn">
              <Upload size={14} aria-hidden="true" />
              载入
              <input
                id="settings-roi-image"
                type="file"
                accept="image/*"
                onChange={(e) => loadImage(e.target.files?.[0])}
              />
            </label>
          </div>
        </header>

        <div className="studio-canvas-body">
          <div className="canvas-16x9 canvas-box">
            <canvas
              ref={canvasRefElem}
              width={canvasSize[0]}
              height={canvasSize[1]}
              onPointerDown={(e) => {
                if (!image) return flash("请先载入参考帧")
                e.currentTarget.setPointerCapture(e.pointerId)
                setDrag(point(e))
              }}
              onPointerUp={(e) => {
                if (!drag) return
                const p = point(e)
                const box: [number, number, number, number] = [
                  Math.min(drag[0], p[0]),
                  Math.min(drag[1], p[1]),
                  Math.max(drag[0], p[0]),
                  Math.max(drag[1], p[1]),
                ]
                setDrag(null)
                if (!isValidRoiBox(box)) {
                  flash("选区过小")
                  return
                }
                setRois((r: Data) => ({ ...r, [target]: box }))
              }}
              onPointerCancel={() => setDrag(null)}
            />
          </div>
        </div>

        <div className="roi-bar" aria-label="选择标定区">
          {activeRois.map((r, i) => (
            <button key={r} type="button" className={target === r ? "on" : ""} onClick={() => setTarget(r)}>
              <div className="roi-bar-top">
                <i style={{ background: roiColors[i] }} />
                <span>{roiLabels[r]}</span>
              </div>
              <code className="mono">
                {Array.isArray(rois[r]) ? rois[r].map((v: number) => v.toFixed(2)).join(" ") : "未标定"}
              </code>
            </button>
          ))}
        </div>
      </section>

      <aside className="studio-inspector" aria-label="参数设置栏">
        <div className="studio-inspector-scroll-wrap">
          <div className="studio-inspector-body">
            <section className="inspector-section">
              <div className="inspector-section-head">
                <h3>画面与模式</h3>
                <button type="button" className="btn sm" onClick={() => void save()}>
                  保存
                </button>
              </div>

              <div className="toggle-row">
                <div className="toggle-copy">
                  <b>
                    <FlipHorizontal2 size={16} aria-hidden="true" />
                    水平镜像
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

              <div className="toggle-row">
                <div className="toggle-copy">
                  <b>
                    <Crosshair size={16} aria-hidden="true" />
                    辅助标定框
                  </b>
                </div>
                <button
                  type="button"
                  role="switch"
                  aria-checked={showAux}
                  aria-label="辅助标定框开关"
                  className={`studio-switch ${showAux ? "on" : ""}`}
                  onClick={() => onToggleAuxRois(!showAux)}
                >
                  <span className="studio-switch-thumb" />
                </button>
              </div>

              <div className="sim-bar" style={{ width: "100%", display: "grid", gridTemplateColumns: "1fr 1fr" }}>
                <button
                  type="button"
                  className={`sim-btn ${workMode === "debug" ? "busy" : ""}`}
                  onClick={() => onSwitchWorkMode("debug")}
                >
                  桌面调试
                </button>
                <button
                  type="button"
                  className={`sim-btn ${workMode === "strict" ? "busy" : ""}`}
                  onClick={() => onSwitchWorkMode("strict")}
                >
                  车间严格
                </button>
              </div>

              <div className="toggle-row">
                <div className="toggle-copy">
                  <b>桌面调试免首检</b>
                </div>
                <button
                  type="button"
                  role="switch"
                  aria-checked={debugBypassRr}
                  aria-label="桌面调试免首检开关"
                  disabled={togglingBypass}
                  className={`studio-switch ${debugBypassRr ? "on" : ""}`}
                  onClick={() => void toggleDebugBypassRr()}
                >
                  <span className="studio-switch-thumb" />
                </button>
              </div>
              <div className="evidence-hint-row">
                <span>仅在「桌面调试」模式跳过开机红兔首检，切回「车间严格」立即强制弹出</span>
              </div>
            </section>

            <section className="inspector-section">
              <div className="inspector-section-head">
                <h3>光学阈值</h3>
              </div>
              <div className="th-grid">
                {thresholdFields.map(([key, lbl, step]) => (
                  <div className="th-row" key={key}>
                    <label htmlFor={`threshold-${key}`}>{lbl}</label>
                    <Input
                      id={`threshold-${key}`}
                      type="number"
                      step={step}
                      value={thresholds[key] ?? ""}
                      placeholder="默认"
                      onChange={(e) =>
                        setThresholds((t: Data) => ({
                          ...t,
                          [key]: e.target.value === "" ? null : Number(e.target.value),
                        }))
                      }
                    />
                  </div>
                ))}
              </div>
            </section>

            <section className="inspector-section">
              <div className="inspector-section-head">
                <h3>相机规格</h3>
                <span className="tag plain mono">720P · 25 FPS</span>
              </div>
              <div className="field">
                <label htmlFor="settings-camera-device">设备编号</label>
                <Input
                  id="settings-camera-device"
                  value={device}
                  placeholder="如C0"
                  onChange={(e) => setDevice(e.target.value)}
                  className="mono"
                />
              </div>
              <div className="grid grid-cols-2 gap-4">
                <div className="field">
                  <label htmlFor="settings-camera-width">画面宽度</label>
                  <Input
                    id="settings-camera-width"
                    type="number"
                    value={width}
                    placeholder="1280"
                    onChange={(e) => setWidth(e.target.value)}
                    className="mono"
                  />
                </div>
                <div className="field">
                  <label htmlFor="settings-camera-height">画面高度</label>
                  <Input
                    id="settings-camera-height"
                    type="number"
                    value={height}
                    placeholder="720"
                    onChange={(e) => setHeight(e.target.value)}
                    className="mono"
                  />
                </div>
              </div>
              <label className="check">
                <input type="checkbox" checked={both} onChange={(e) => setBoth(e.target.checked)} />
                双端覆盖
              </label>
              <button type="button" className="btn block" onClick={() => void save()}>
                保存配置
              </button>
            </section>

            <EvidencePolicyCard token={token} flash={flash} onSaved={onSaved} />

            <details className="inspector-group">
              <summary>
                <span>版本历史</span>
                <span className="mono">{history.length}</span>
              </summary>
              <div className="inspector-group-body">
                {history.length ? (
                  <ol className="timeline">
                    {history.slice(0, 10).map((h) => (
                      <li key={h.config_version}>
                        <div className="row-main">
                          <b className="mono">#{h.config_version}</b>
                          <span className="mono">{h.roi_config_version}</span>
                        </div>
                        <time>{dateTimeOf(h.created_at_utc)}</time>
                      </li>
                    ))}
                  </ol>
                ) : (
                  <div className="empty">暂无历史</div>
                )}
              </div>
            </details>
          </div>
        </div>
      </aside>
    </div>
  )
}

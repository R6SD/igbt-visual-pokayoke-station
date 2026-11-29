import { useCallback, useEffect, useRef, useState } from "react"
import { Crosshair, FlipHorizontal2, Save, Upload } from "lucide-react"
import { api } from "@/api/stationClient"
import tubeBlueImg from "@/assets/showcase/tube-blue.jpg"
import tubeYellowImg from "@/assets/showcase/tube-yellow.jpg"
import { Input } from "@/components/ui/input"
import { buildSafeConfigPayload, type Data } from "@/lib/station"
import {
  DEFAULT_CAMERA_HEIGHT,
  DEFAULT_CAMERA_WIDTH,
  defaultStandardRois,
  isValidRoiBox,
  roiColors,
  roiLabels,
  roiNames,
  thresholdFields,
  type EngineerModule,
  type EngineerSubTab,
} from "@/types/station"

export function CalibrationBench({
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
  onSaved: () => void | Promise<void>
  onToggleAuxRois: (show: boolean) => void
  onToggleMirror: (mirror: boolean) => void
  onNavigate: (module: EngineerModule, subTab?: EngineerSubTab) => void
}) {
  const [rois, setRois] = useState<Data>(() =>
    config.rois && Object.keys(config.rois).length > 0 ? config.rois : defaultStandardRois
  )
  const [both, setBoth] = useState(config.camera_covers_both_ends !== false)
  const [thresholds, setThresholds] = useState<Data>(config.thresholds || {})
  const [target, setTarget] = useState(roiNames[0])
  const [image, setImage] = useState<HTMLImageElement | null>(null)
  const [drag, setDrag] = useState<[number, number] | null>(null)
  const [dragCurrent, setDragCurrent] = useState<[number, number] | null>(null)
  const [saving, setSaving] = useState(false)
  const [canvasSize, setCanvasSize] = useState<[number, number]>([
    Number(config.camera_width || state.camera_width) || DEFAULT_CAMERA_WIDTH,
    Number(config.camera_height || state.camera_height) || DEFAULT_CAMERA_HEIGHT,
  ])
  const canvasRefElem = useRef<HTMLCanvasElement | null>(null)
  const dirtyRef = useRef(false)

  const activeRois = both ? roiNames : roiNames.slice(0, 3)
  const effectiveTarget = activeRois.includes(target) ? target : "label_roi"
  const showAux = Boolean(state.show_auxiliary_rois)
  const boundCamId = String(
    config.camera_device_id || state.camera_device_path || state.camera_device_id || "CAM_STATION_01"
  )
  const boundCamW = Number(config.camera_width || state.camera_width) || DEFAULT_CAMERA_WIDTH
  const boundCamH = Number(config.camera_height || state.camera_height) || DEFAULT_CAMERA_HEIGHT

  useEffect(() => {
    if (dirtyRef.current) return
    const nextRois = config.rois && Object.keys(config.rois).length > 0 ? config.rois : defaultStandardRois
    const nextBoth = config.camera_covers_both_ends !== false
    const nextThresholds = config.thresholds || {}
    setRois((prev: Data) => (JSON.stringify(prev) === JSON.stringify(nextRois) ? prev : nextRois))
    setBoth((prev) => (prev === nextBoth ? prev : nextBoth))
    setThresholds((prev: Data) =>
      JSON.stringify(prev) === JSON.stringify(nextThresholds) ? prev : nextThresholds
    )
  }, [config])

  const loadPresetFrame = useCallback(
    (src: string, onFail?: () => void) => {
      const im = new Image()
      im.onload = () => {
        setImage(im)
        setCanvasSize([im.naturalWidth || DEFAULT_CAMERA_WIDTH, im.naturalHeight || DEFAULT_CAMERA_HEIGHT])
      }
      im.onerror = () => {
        if (onFail) {
          onFail()
        } else {
          flash("相机当前离线，无法获取实时帧")
        }
      }
      im.src = src
    },
    [flash]
  )

  const prevMirrorRef = useRef<boolean>(mirrorHorizontal)

  useEffect(() => {
    loadPresetFrame(`/api/camera/frame.jpg?t=${Date.now()}`, () => loadPresetFrame(tubeYellowImg))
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
    ctx.fillStyle = "#0b0f14"
    ctx.fillRect(0, 0, W, H)

    if (image) {
      ctx.drawImage(image, 0, 0, W, H)
    }

    activeRois.forEach((k) => {
      const b = rois[k]
      if (!Array.isArray(b) || b.length !== 4) return
      const coords = b.map(Number)
      const i = roiNames.indexOf(k)
      const color = roiColors[i < 0 ? 0 : i]
      const rx = coords[0] * W
      const ry = coords[1] * H
      const rw = (coords[2] - coords[0]) * W
      const rh = (coords[3] - coords[1]) * H
      const on = effectiveTarget === k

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
      ctx.fillStyle = "#ffffff"
      ctx.fillText(text, rx + 8, (ry - boxH < 0 ? ry : ry - boxH) + 18)
    })

    if (drag && dragCurrent) {
      const x1 = Math.min(drag[0], dragCurrent[0]) * W
      const y1 = Math.min(drag[1], dragCurrent[1]) * H
      const x2 = Math.max(drag[0], dragCurrent[0]) * W
      const y2 = Math.max(drag[1], dragCurrent[1]) * H
      const i = roiNames.indexOf(effectiveTarget)
      const color = roiColors[i < 0 ? 0 : i]
      ctx.fillStyle = `${color}33`
      ctx.fillRect(x1, y1, x2 - x1, y2 - y1)
      ctx.strokeStyle = color
      ctx.lineWidth = 2.5 * u
      ctx.setLineDash([4 * u, 4 * u])
      ctx.strokeRect(x1, y1, x2 - x1, y2 - y1)
      ctx.setLineDash([])
    }
  }, [rois, image, effectiveTarget, canvasSize, activeRois, drag, dragCurrent])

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
    setSaving(true)
    try {
      const payload = buildSafeConfigPayload(config, {
        camera_device_id: boundCamId,
        camera_width: boundCamW,
        camera_height: boundCamH,
        camera_covers_both_ends: both,
        rois: Object.fromEntries(Object.entries(rois).filter(([k]) => required.includes(k))),
        thresholds,
      })
      await api(
        "/api/config",
        {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        },
        token
      )
      dirtyRef.current = false
      flash("五区标定与光学阈值已保存")
      await onSaved()
    } catch (e) {
      flash(`保存失败：${e instanceof Error ? e.message : String(e)}`)
    } finally {
      setSaving(false)
    }
  }

  return (
    <div className="studio-split">
      <section className="studio-canvas" aria-label="五区标定画布">
        <header className="studio-canvas-bar">
          <h2>五区标定</h2>
          <span className="sub">当前选中：{roiLabels[effectiveTarget]}</span>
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
                dirtyRef.current = true
                setBoth(true)
                setRois(defaultStandardRois)
              }}
            >
              重置
            </button>
            <label htmlFor="calibrate-roi-image" className="btn ghost sm file-btn">
              <Upload size={14} aria-hidden="true" />
              载入
              <input
                id="calibrate-roi-image"
                type="file"
                accept="image/*"
                onChange={(e) => {
                  loadImage(e.target.files?.[0])
                  e.currentTarget.value = ""
                }}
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
                const p = point(e)
                setDrag(p)
                setDragCurrent(p)
              }}
              onPointerMove={(e) => {
                if (!drag) return
                setDragCurrent(point(e))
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
                setDragCurrent(null)
                if (!isValidRoiBox(box)) {
                  flash("选区过小")
                  return
                }
                dirtyRef.current = true
                setRois((r: Data) => ({ ...r, [effectiveTarget]: box }))
              }}
              onPointerCancel={() => {
                setDrag(null)
                setDragCurrent(null)
              }}
            />
          </div>
        </div>

        <div className="roi-bar" aria-label="选择标定区">
          {activeRois.map((r, i) => (
            <button key={r} type="button" className={effectiveTarget === r ? "on" : ""} onClick={() => setTarget(r)}>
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

      <aside className="studio-inspector" aria-label="标定与光学阈值栏">
        <div className="studio-inspector-scroll-wrap">
          <div className="studio-inspector-body">
            <section className="inspector-section">
              <div className="inspector-section-head">
                <h3>标定与视角</h3>
                <span className="tag plain mono">
                  {config.roi_config_version && config.roi_config_version !== "ROI_UNCALIBRATED"
                    ? String(config.roi_config_version)
                    : "未标定"}
                </span>
              </div>

              <div className="evidence-hint-row">
                <span>当前绑定相机：{String(state.camera_name || "待识别")}</span>
                <span className="mono">{`${boundCamW} × ${boundCamH}`}</span>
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

              <label className="check">
                <input
                  type="checkbox"
                  checked={both}
                  onChange={(e) => {
                    const checked = e.target.checked
                    dirtyRef.current = true
                    setBoth(checked)
                    if (!checked && !roiNames.slice(0, 3).includes(target)) {
                      setTarget("label_roi")
                    }
                  }}
                />
                双端覆盖（同时标定左右握持区）
              </label>

              <button
                type="button"
                className="btn ghost sm block"
                onClick={() => onNavigate("settings", "camera")}
              >
                切换相机硬件或分辨率
              </button>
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
                      onChange={(e) => {
                        dirtyRef.current = true
                        setThresholds((t: Data) => ({
                          ...t,
                          [key]: e.target.value === "" ? null : Number(e.target.value),
                        }))
                      }}
                    />
                  </div>
                ))}
              </div>
              <button type="button" className="btn block" disabled={saving} onClick={() => void save()}>
                <Save size={16} aria-hidden="true" />
                {saving ? "保存中…" : "保存标定与阈值"}
              </button>
            </section>
          </div>
        </div>
      </aside>
    </div>
  )
}

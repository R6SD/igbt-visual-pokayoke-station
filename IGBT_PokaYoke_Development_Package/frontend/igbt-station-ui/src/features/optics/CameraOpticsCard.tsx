import { useCallback, useEffect, useRef, useState } from "react"
import { Sparkles } from "lucide-react"
import { api } from "@/api/stationClient"
import { OpticalGauges } from "@/components/OpticalGauges"
import { toFiniteNumber, type Data } from "@/lib/station"
import { isRangeCommitKey } from "@/types/station"

export function CameraOpticsCard({
  state,
  config,
  valid,
  token,
  flash,
  onRefresh,
}: {
  state: Data
  config: Data
  valid: boolean
  token: string
  flash: (s: string) => void
  onRefresh: () => Promise<void>
}) {
  const [opticsBusy, setOpticsBusy] = useState(false)
  const [draftOptics, setDraftOptics] = useState<{ exposure?: number; gain?: number; focus?: number }>({})
  const opticsCommitTimerRef = useRef<number | null>(null)
  const opticsPendingPatchRef = useRef<{ exposure?: number; gain?: number; focus?: number }>({})
  const isDraggingRef = useRef(false)
  const inFlightPatchRef = useRef<Promise<void> | null>(null)

  const submitOpticsPatch = useCallback(
    async (patch: Record<string, unknown>, quiet = false) => {
      if (!token) {
        flash("请先解锁工程师权限")
        return
      }
      setOpticsBusy(true)
      const p = (async () => {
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
          if (!quiet) flash("光学参数已应用并锁定")
          await onRefresh()
        } catch (err) {
          flash(`光学参数设置失败：${err instanceof Error ? err.message : err}`)
        } finally {
          setOpticsBusy(false)
        }
      })()
      inFlightPatchRef.current = p
      try {
        await p
      } finally {
        if (inFlightPatchRef.current === p) {
          inFlightPatchRef.current = null
        }
      }
    },
    [token, flash, onRefresh]
  )

  const queueOpticsSliderPatch = useCallback(
    (key: "exposure" | "gain" | "focus", val: number) => {
      setDraftOptics((prev) => ({ ...prev, [key]: val }))
      opticsPendingPatchRef.current = { ...opticsPendingPatchRef.current, [key]: val }
      if (opticsCommitTimerRef.current !== null) {
        window.clearTimeout(opticsCommitTimerRef.current)
      }
      opticsCommitTimerRef.current = window.setTimeout(() => {
        const pending = { ...opticsPendingPatchRef.current }
        opticsPendingPatchRef.current = {}
        opticsCommitTimerRef.current = null
        if (Object.keys(pending).length > 0) {
          void submitOpticsPatch({ ...pending, lock_3a: true }, true).finally(() => {
            if (!isDraggingRef.current) {
              setDraftOptics({})
            }
          })
        }
      }, 180)
    },
    [submitOpticsPatch]
  )

  const flushOpticsSliderPatch = useCallback(() => {
    isDraggingRef.current = false
    if (opticsCommitTimerRef.current !== null) {
      window.clearTimeout(opticsCommitTimerRef.current)
      opticsCommitTimerRef.current = null
    }
    const pending = { ...opticsPendingPatchRef.current }
    opticsPendingPatchRef.current = {}
    if (Object.keys(pending).length > 0) {
      void submitOpticsPatch({ ...pending, lock_3a: true }, true).finally(() => {
        if (!isDraggingRef.current) {
          setDraftOptics({})
        }
      })
    } else if (inFlightPatchRef.current) {
      void inFlightPatchRef.current.finally(() => {
        if (!isDraggingRef.current) {
          setDraftOptics({})
        }
      })
    } else {
      setDraftOptics({})
    }
  }, [submitOpticsPatch])

  const startOpticsSliderDrag = useCallback(() => {
    isDraggingRef.current = true
  }, [])

  useEffect(() => {
    const onWindowRelease = () => {
      if (isDraggingRef.current) {
        flushOpticsSliderPatch()
      }
    }
    window.addEventListener("pointerup", onWindowRelease)
    window.addEventListener("pointercancel", onWindowRelease)
    return () => {
      window.removeEventListener("pointerup", onWindowRelease)
      window.removeEventListener("pointercancel", onWindowRelease)
      if (opticsCommitTimerRef.current !== null) {
        window.clearTimeout(opticsCommitTimerRef.current)
      }
    }
  }, [flushOpticsSliderPatch])

  const handleAutoCalibrate = useCallback(async () => {
    if (!token) {
      flash("请先解锁工程师权限")
      return
    }
    setOpticsBusy(true)
    try {
      await api<Data>("/api/camera/optics/auto_calibrate", { method: "POST" }, token)
      flash("已启动闭环防反光校准…")
      await onRefresh()
    } catch (err) {
      flash(`启动防反光校准失败：${err instanceof Error ? err.message : err}`)
    } finally {
      setOpticsBusy(false)
    }
  }, [token, flash, onRefresh])

  const optics: Data = state.camera_optics && typeof state.camera_optics === "object" ? state.camera_optics : {}
  const hw3a: Data = state.hardware_3a && typeof state.hardware_3a === "object" ? state.hardware_3a : {}
  const cameraOnline = state.camera_status === "ONLINE"
  const autoCalibrating = Boolean(optics.auto_calibrating ?? hw3a.auto_calibrating)
  const lock3a = optics.lock_3a !== false
  const backlightOff = (toFiniteNumber(optics.backlight_comp) ?? 0) === 0
  const hwExp = toFiniteNumber(hw3a.exposure?.value)
  const optExp = toFiniteNumber(optics.exposure)
  const liveExp = hwExp ?? optExp
  const hwGain = toFiniteNumber(hw3a.gain?.value)
  const optGain = toFiniteNumber(optics.gain)
  const liveGain = hwGain ?? optGain
  const hwFocus = toFiniteNumber(hw3a.focus?.value)
  const optFocus = toFiniteNumber(optics.focus)
  const liveFocusRaw = hwFocus ?? optFocus

  const expDisplay = !cameraOnline || liveExp === null || liveExp === -1 ? "—" : `${liveExp.toFixed(0)} EV`
  const gainDisplay = !cameraOnline || liveGain === null || liveGain < 0 ? "—" : liveGain.toFixed(0)
  const focusDisplay = !cameraOnline || liveFocusRaw === null || liveFocusRaw < 0 ? "—" : liveFocusRaw.toFixed(0)

  const expVal =
    draftOptics.exposure ?? (optExp !== null && optExp <= -2 ? optExp : liveExp !== null && liveExp <= -2 ? liveExp : -7)
  const gainVal =
    draftOptics.gain ?? (optGain !== null && optGain >= 0 ? optGain : liveGain !== null && liveGain >= 0 ? liveGain : 0)
  const focusVal =
    draftOptics.focus ??
    (optFocus !== null && optFocus >= 0 ? optFocus : liveFocusRaw !== null && liveFocusRaw >= 0 ? liveFocusRaw : 35)

  return (
    <section className="inspector-section">
      <div className="inspector-section-head">
        <h3>光学指标</h3>
        <span className={`tag ${valid ? "pass" : "warn"}`}>{valid ? "有效" : "受阻"}</span>
      </div>
      <OpticalGauges
        laplacianVariance={state.laplacian_variance}
        minLaplacian={config.thresholds?.min_laplacian_variance}
        overexposedFraction={state.overexposed_fraction}
        maxOverexposed={config.thresholds?.max_overexposed_fraction}
        brightness={state.brightness}
        minBrightness={config.thresholds?.min_brightness}
        maxBrightness={config.thresholds?.max_brightness}
        viewValid={state.view_valid}
      />
      <div className="optics-panel">
        <div className="optics-meta">
          <span className="mono">
            {`曝光 ${expDisplay} · 增益 ${gainDisplay} · 焦距 ${focusDisplay}`}
          </span>
          <span className={`tag ${autoCalibrating ? "warn" : lock3a ? "pass" : "plain"}`}>
            {autoCalibrating ? "校准中…" : lock3a ? "已锁 3A" : "自动 3A"}
          </span>
        </div>
        <button
          type="button"
          className="btn sm block"
          disabled={opticsBusy || autoCalibrating}
          onClick={() => void handleAutoCalibrate()}
        >
          <Sparkles size={16} aria-hidden="true" />
          {autoCalibrating ? "防反光校准中…" : "一键防反光校准"}
        </button>
        <details className="optics-details">
          <summary>
            <span>硬件 3A 参数微调</span>
            <span>{lock3a ? "手动锁定" : "自动模式"}</span>
          </summary>
          <div className="optics-details-body">
            <div className="toggle-row">
              <div className="toggle-copy">
                <b>手动锁死 3A</b>
              </div>
              <button
                type="button"
                role="switch"
                aria-checked={lock3a}
                aria-label="手动锁死 3A 开关"
                disabled={opticsBusy}
                className={`studio-switch ${lock3a ? "on" : ""}`}
                onClick={() => void submitOpticsPatch({ lock_3a: !lock3a })}
              >
                <span className="studio-switch-thumb" />
              </button>
            </div>
            <div className="toggle-row">
              <div className="toggle-copy">
                <b>关闭背光补偿</b>
              </div>
              <button
                type="button"
                role="switch"
                aria-checked={backlightOff}
                aria-label="关闭背光补偿开关"
                disabled={opticsBusy}
                className={`studio-switch ${backlightOff ? "on" : ""}`}
                onClick={() => void submitOpticsPatch({ backlight_comp: backlightOff ? 1 : 0 })}
              >
                <span className="studio-switch-thumb" />
              </button>
            </div>
            {lock3a && (
              <div className="optics-sliders">
                <div className="optics-slider-row">
                  <div className="optics-slider-head">
                    <label htmlFor="optics-exposure">曝光 (EV)</label>
                    <span className="mono">{expVal.toFixed(0)}</span>
                  </div>
                  <input
                    id="optics-exposure"
                    type="range"
                    min={-11}
                    max={-2}
                    step={1}
                    value={Math.max(-11, Math.min(-2, Math.round(expVal)))}
                    className="optics-range"
                    onPointerDown={startOpticsSliderDrag}
                    onChange={(e) => queueOpticsSliderPatch("exposure", Number(e.target.value))}
                    onPointerUp={flushOpticsSliderPatch}
                    onPointerCancel={flushOpticsSliderPatch}
                    onKeyUp={(e) => {
                      if (isRangeCommitKey(e.key)) flushOpticsSliderPatch()
                    }}
                    onBlur={flushOpticsSliderPatch}
                  />
                </div>
                <div className="optics-slider-row">
                  <div className="optics-slider-head">
                    <label htmlFor="optics-gain">增益</label>
                    <span className="mono">{gainVal.toFixed(0)}</span>
                  </div>
                  <input
                    id="optics-gain"
                    type="range"
                    min={0}
                    max={255}
                    step={8}
                    value={Math.max(0, Math.min(255, Math.round(gainVal)))}
                    className="optics-range"
                    onPointerDown={startOpticsSliderDrag}
                    onChange={(e) => queueOpticsSliderPatch("gain", Number(e.target.value))}
                    onPointerUp={flushOpticsSliderPatch}
                    onPointerCancel={flushOpticsSliderPatch}
                    onKeyUp={(e) => {
                      if (isRangeCommitKey(e.key)) flushOpticsSliderPatch()
                    }}
                    onBlur={flushOpticsSliderPatch}
                  />
                </div>
                <div className="optics-slider-row">
                  <div className="optics-slider-head">
                    <label htmlFor="optics-focus">焦距</label>
                    <span className="mono">{focusVal.toFixed(0)}</span>
                  </div>
                  <input
                    id="optics-focus"
                    type="range"
                    min={0}
                    max={255}
                    step={5}
                    value={Math.max(0, Math.min(255, Math.round(focusVal)))}
                    className="optics-range"
                    onPointerDown={startOpticsSliderDrag}
                    onChange={(e) => queueOpticsSliderPatch("focus", Number(e.target.value))}
                    onPointerUp={flushOpticsSliderPatch}
                    onPointerCancel={flushOpticsSliderPatch}
                    onKeyUp={(e) => {
                      if (isRangeCommitKey(e.key)) flushOpticsSliderPatch()
                    }}
                    onBlur={flushOpticsSliderPatch}
                  />
                </div>
              </div>
            )}
          </div>
        </details>
      </div>
    </section>
  )
}

import { useState } from "react"
import { Camera, Eye, FlipHorizontal2 } from "lucide-react"
import { api } from "@/api/stationClient"
import { Andon } from "@/components/Andon"
import { CameraFrame } from "@/components/CameraFrame"
import { CollectInspectorCards } from "@/features/collect/CollectInspectorCards"
import { MonitorInspectorCards, MonitorPinnedCrop } from "@/features/monitor/MonitorInspectorCards"
import { C_LIMIT_MS, reasonOf, timeOf, type Data } from "@/lib/station"
import {
  DEFAULT_CAMERA_HEIGHT,
  DEFAULT_CAMERA_WIDTH,
  getClassCounts,
  sampleClassDefs,
  type ConfirmDialogState,
  type EngineerStep,
  type RecordsSettingsTab,
} from "@/types/station"

export function LiveStudioWorkspace({
  mode,
  state,
  config,
  evidence,
  cycles,
  datasetSummary,
  token,
  simulating,
  mirrorHorizontal,
  togglingMirror,
  shutterKey = 0,
  onSimulate,
  onSwitchWorkMode,
  onToggleAuxRois,
  onToggleMirror,
  onManualCapture,
  onRefresh,
  onStorageChanged,
  onConfirm,
  flash,
  onGoStep,
}: {
  mode: "monitor" | "collect"
  state: Data
  config: Data
  evidence: Data[]
  cycles: Data[]
  datasetSummary: Data
  token: string
  simulating: string
  mirrorHorizontal: boolean
  togglingMirror: boolean
  shutterKey?: number
  onSimulate: (scenario: string) => void
  onSwitchWorkMode: (mode: "debug" | "strict") => void
  onToggleAuxRois: (show: boolean) => void
  onToggleMirror: (mirror: boolean) => void
  onManualCapture: () => void
  onRefresh: () => Promise<void>
  onStorageChanged: () => Promise<void>
  onConfirm: (dialog: ConfirmDialogState) => void
  flash: (s: string) => void
  onGoStep: (step: EngineerStep, subTab?: RecordsSettingsTab) => void
}) {
  const [clearing, setClearing] = useState(false)
  const [manualBox, setManualBox] = useState<[number, number, number, number] | null>(null)
  const [dragStart, setDragStart] = useState<[number, number] | null>(null)
  const [galleryReloadTick, setGalleryReloadTick] = useState(0)

  const valid = state.view_valid === true
  const online = state.camera_status === "ONLINE"
  const timer = Math.max(0, Number(state.c_timer_ms || 0))
  const litSegments = Math.min(12, Math.floor((timer / C_LIMIT_MS) * 12))
  const showAux = Boolean(state.show_auxiliary_rois)
  const isAlarmLatched = Boolean(state.alarm_latched || state.outcome === "ALARM" || state.bare_hand_violation)
  const workMode = state.work_mode === "strict" ? "strict" : "debug"
  const counts = getClassCounts(datasetSummary)
  const liveSrc = (online && state.live_stream_url) || state.latest_evidence_url || evidence[0]?.url
  const cropSrc = online && state.live_crop_url ? String(state.live_crop_url) : undefined

  const normPoint = (e: React.PointerEvent<HTMLDivElement>): [number, number] => {
    const r = e.currentTarget.getBoundingClientRect()
    return [
      Math.max(0, Math.min(1, (e.clientX - r.left) / r.width)),
      Math.max(0, Math.min(1, (e.clientY - r.top) / r.height)),
    ]
  }

  const bumpGalleryReload = () => setGalleryReloadTick((n) => n + 1)

  const requestClearAllSamples = () => {
    const total = Number(datasetSummary.total_samples || 0)
    if (total === 0) return flash("样本库已空")
    onConfirm({
      title: "清空训练样本",
      description: `确认清空全部 ${total} 张训练样本吗？`,
      consequences: ["删除全部训练切片与 COCO 标注索引", "不影响业务周期与运行模型"],
      confirmLabel: "确认清空",
      tone: "danger",
      onConfirm: async () => {
        setClearing(true)
        try {
          await api<Data>("/api/dataset/clear", { method: "POST" }, token)
          flash("已清空训练样本")
          await onRefresh()
          bumpGalleryReload()
          void onStorageChanged()
        } catch (err) {
          flash(`清空失败：${err instanceof Error ? err.message : err}`)
        } finally {
          setClearing(false)
        }
      },
    })
  }

  return (
    <div className="studio-split">
      <section className="studio-canvas" aria-label={mode === "monitor" ? "实时监控舞台" : "采集标注画布"}>
        {mode === "monitor" && (
          <div className="studio-andon-slot">
            <Andon
              compact
              state={state}
              guide={{
                title: state.result_reason
                  ? reasonOf(state.result_reason)
                  : valid
                    ? "动态锁定中"
                    : reasonOf(state.view_valid_reasons?.[0]) || "视野无效",
              }}
              meta={[
                { label: "周期编号", value: state.cycle_id || "—" },
                { label: "更新时间", value: timeOf(state.updated_at_utc) },
              ]}
            />
          </div>
        )}

        <header className="studio-canvas-bar">
          {mode === "monitor" ? (
            <>
              <h2>全景画面</h2>
              <span className="sub mono">720P · 25 FPS</span>
              <div className="right">
                {isAlarmLatched && (
                  <button
                    type="button"
                    className="btn bad sm"
                    onClick={() => onSimulate("reset")}
                  >
                    报警复位
                  </button>
                )}
                <button
                  type="button"
                  className={`btn ghost sm ${mirrorHorizontal ? "btn-active" : ""}`}
                  disabled={togglingMirror}
                  onClick={() => onToggleMirror(!mirrorHorizontal)}
                >
                  <FlipHorizontal2 size={16} aria-hidden="true" />
                  {mirrorHorizontal ? "镜像开" : "镜像关"}
                </button>
                <button type="button" className="btn ghost sm" onClick={() => onToggleAuxRois(!showAux)}>
                  <Eye size={16} aria-hidden="true" />
                  {showAux ? "隐藏框" : "辅助框"}
                </button>
                <button type="button" className="btn ghost sm" onClick={onManualCapture}>
                  <Camera size={16} aria-hidden="true" />
                  抓拍
                </button>
              </div>
            </>
          ) : (
            <>
              <h2>拉框采集</h2>
              {manualBox && (
                <span className="sub mono">
                  [{manualBox.map((v) => v.toFixed(2)).join(", ")}]
                </span>
              )}
              <div className="right">
                {manualBox && (
                  <button type="button" className="btn ghost sm" onClick={() => setManualBox(null)}>
                    清除选框
                  </button>
                )}
                <a className="btn ghost sm" href="/api/dataset/coco" target="_blank" rel="noreferrer">
                  导出 COCO
                </a>
                <button
                  type="button"
                  className="btn ghost sm btn-outline-bad"
                  disabled={clearing}
                  onClick={requestClearAllSamples}
                >
                  {clearing ? "清空中…" : "清空样本"}
                </button>
              </div>
            </>
          )}
        </header>

        <div className="studio-canvas-body">
          {mode === "collect" ? (
            <div
              className="canvas-16x9 bbox-stage"
              onPointerDown={(e) => {
                e.currentTarget.setPointerCapture(e.pointerId)
                const p = normPoint(e)
                setDragStart(p)
                setManualBox([p[0], p[1], Math.min(1, p[0] + 0.01), Math.min(1, p[1] + 0.01)])
              }}
              onPointerMove={(e) => {
                if (!dragStart) return
                const p = normPoint(e)
                setManualBox([
                  Math.min(dragStart[0], p[0]),
                  Math.min(dragStart[1], p[1]),
                  Math.max(dragStart[0], p[0]),
                  Math.max(dragStart[1], p[1]),
                ])
              }}
              onPointerUp={(e) => {
                if (!dragStart) return
                const p = normPoint(e)
                const x1 = Math.min(dragStart[0], p[0])
                const y1 = Math.min(dragStart[1], p[1])
                const x2 = Math.max(dragStart[0], p[0])
                const y2 = Math.max(dragStart[1], p[1])
                setDragStart(null)
                if (x2 - x1 < 0.02 || y2 - y1 < 0.02) {
                  setManualBox(null)
                } else {
                  setManualBox([x1, y1, x2, y2])
                }
              }}
            >
              <CameraFrame
                fill
                src={liveSrc}
                alt="16:9 实时采集画面"
                focusLocked={online && valid}
                emptyTitle="等待相机画面"
              />
              {manualBox && (
                <div
                  className="bbox-rect"
                  style={{
                    left: `${manualBox[0] * 100}%`,
                    top: `${manualBox[1] * 100}%`,
                    width: `${(manualBox[2] - manualBox[0]) * 100}%`,
                    height: `${(manualBox[3] - manualBox[1]) * 100}%`,
                  }}
                >
                  <span className="bbox-rect-tag">
                    {Math.round((manualBox[2] - manualBox[0]) * (Number(state.camera_width) || DEFAULT_CAMERA_WIDTH))}×
                    {Math.round((manualBox[3] - manualBox[1]) * (Number(state.camera_height) || DEFAULT_CAMERA_HEIGHT))}
                  </span>
                </div>
              )}
            </div>
          ) : (
            <div className="canvas-16x9">
              <CameraFrame
                fill
                src={liveSrc}
                alt="16:9 实时追踪画面"
                shutterKey={shutterKey}
                focusLocked={online && valid}
                emptyTitle="等待相机画面"
                errorTitle="画面不可用"
              />
            </div>
          )}
        </div>

        {mode === "collect" && (
          <div className="studio-class-strip" aria-label="类别样本计数">
            {sampleClassDefs.map((c) => (
              <div className="studio-class-cell" key={c.id}>
                <span>{c.short}</span>
                <b className="mono">{counts[c.id] || 0}</b>
              </div>
            ))}
          </div>
        )}
      </section>

      <aside className="studio-inspector" aria-label={mode === "monitor" ? "实时诊断栏" : "样本采集栏"}>
        {mode === "monitor" && (
          <MonitorPinnedCrop
            state={state}
            online={online}
            valid={valid}
            cropSrc={cropSrc}
            timer={timer}
            litSegments={litSegments}
            isAlarmLatched={isAlarmLatched}
            simulating={simulating}
            onResetAlarm={() => onSimulate("reset")}
          />
        )}

        <div className="studio-inspector-scroll-wrap">
          <div className="studio-inspector-body">
            {mode === "monitor" ? (
              <MonitorInspectorCards
                state={state}
                config={config}
                valid={valid}
                workMode={workMode}
                simulating={simulating}
                token={token}
                flash={flash}
                onRefresh={onRefresh}
                onSimulate={onSimulate}
                onSwitchWorkMode={onSwitchWorkMode}
                onGoStep={onGoStep}
              />
            ) : (
              <CollectInspectorCards
                mode={mode}
                state={state}
                cycles={cycles}
                datasetSummary={datasetSummary}
                counts={counts}
                manualBox={manualBox}
                externalReloadTick={galleryReloadTick}
                token={token}
                flash={flash}
                onRefresh={onRefresh}
                onStorageChanged={onStorageChanged}
                onConfirm={onConfirm}
                onRequestClearAllSamples={requestClearAllSamples}
                onSamplesMutated={bumpGalleryReload}
                onGoStep={onGoStep}
              />
            )}
          </div>
        </div>
      </aside>
    </div>
  )
}

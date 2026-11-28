import { Pin, RotateCcw } from "lucide-react"
import { CameraFrame } from "@/components/CameraFrame"
import { CameraOpticsCard } from "@/features/optics/CameraOpticsCard"
import {
  cameraText,
  formatCTimerSeconds,
  human,
  labelText,
  pipeText,
  type Data,
} from "@/lib/station"
import {
  simScenarios,
  type EngineerStep,
  type RecordsSettingsTab,
} from "@/types/station"

export function MonitorPinnedCrop({
  state,
  online,
  valid,
  cropSrc,
  timer,
  litSegments,
  isAlarmLatched,
  simulating,
  onResetAlarm,
}: {
  state: Data
  online: boolean
  valid: boolean
  cropSrc?: string
  timer: number
  litSegments: number
  isAlarmLatched: boolean
  simulating: string
  onResetAlarm: () => void
}) {
  return (
    <section className="inspector-pinned-crop" aria-label="标签特写置顶区">
      <div className="inspector-section-head">
        <div className="flex items-center gap-2">
          <h3>标签特写</h3>
          <span className="pin-badge">
            <Pin size={14} aria-hidden="true" />
            4× 置顶
          </span>
        </div>
        <span className="mono" style={{ fontSize: 14, color: "var(--ink-2)" }}>
          {state.label_confidence != null ? `${(Number(state.label_confidence) * 100).toFixed(1)}%` : "—"}
        </span>
      </div>
      <div className="inspector-crop-frame">
        <CameraFrame
          fill
          src={cropSrc}
          alt="标签 4 倍特写"
          focusLocked={Boolean(online && valid && cropSrc)}
          emptyTitle={online ? "无特写流" : "等待入位"}
          errorTitle="特写不可用"
        />
      </div>
      <div className="inspector-verdict-row">
        <div>
          <small>标签状态</small>
          <b style={{ color: isAlarmLatched ? "var(--bad)" : undefined }}>
            {state.bare_hand_violation ? "裸手违规" : labelText[state.label_status] || human(state.label_status)}
          </b>
        </div>
        <div style={{ textAlign: "right" }}>
          <small>当前料管</small>
          <b>{pipeText(state.pipe_color)}</b>
        </div>
      </div>
      <div style={{ display: "grid", gap: 8 }}>
        <div className="flex items-baseline justify-between">
          <span style={{ fontSize: 14, color: "var(--ink-2)" }}>脱落确认</span>
          <span className="mono" style={{ fontSize: 14, fontWeight: 600 }}>
            {formatCTimerSeconds(timer, 2)} / 1.20s
          </span>
        </div>
        <div className={`segments ${litSegments >= 12 ? "done" : ""}`}>
          {Array.from({ length: 12 }, (_, i) => (
            <i key={i} className={i < litSegments ? "on" : ""} />
          ))}
        </div>
      </div>
      {isAlarmLatched && (
        <button
          type="button"
          className="btn btn-danger block"
          onClick={onResetAlarm}
          disabled={simulating !== ""}
        >
          <RotateCcw size={16} aria-hidden="true" />
          报警复位
        </button>
      )}
    </section>
  )
}

export function MonitorInspectorCards({
  state,
  config,
  valid,
  workMode,
  simulating,
  token,
  flash,
  onRefresh,
  onSimulate,
  onSwitchWorkMode,
  onGoStep,
}: {
  state: Data
  config: Data
  valid: boolean
  workMode: "debug" | "strict"
  simulating: string
  token: string
  flash: (s: string) => void
  onRefresh: () => Promise<void>
  onSimulate: (scenario: string) => void
  onSwitchWorkMode: (mode: "debug" | "strict") => void
  onGoStep: (step: EngineerStep, subTab?: RecordsSettingsTab) => void
}) {
  const steps = ["VERIFY_INITIAL", "READY", "INSPECTING", "PASS"]
  const stepNames = ["核验", "就绪", "检验", "放行"]
  const currentIdx = steps.indexOf(state.fsm_state)
  const trackedList: Data[] = Array.isArray(state.tracked_objects) ? state.tracked_objects : []
  const gripText = (v: unknown) => (v === true ? "在位" : v === false ? "未入画" : "—")

  return (
    <>
      <section className="inspector-section">
        <div className="inspector-section-head">
          <h3>运行状态</h3>
          <span className={`tag ${valid ? "pass" : "warn"}`}>{human(state.fsm_state || "WAIT_PART")}</span>
        </div>
        <div className="fsm-track">
          {steps.map((s, i) => (
            <div key={s} className={`fsm-step ${i === currentIdx ? "now" : i < currentIdx ? "past" : ""}`}>
              {stepNames[i]}
            </div>
          ))}
        </div>
        <div className="inspector-mini-grid">
          <div className="inspector-mini-cell">
            <small>相机连接</small>
            <b>{cameraText[state.camera_status] || "未知"}</b>
          </div>
          <div className="inspector-mini-cell">
            <small>手套状态</small>
            <b style={{ color: state.bare_hand_violation ? "var(--bad)" : undefined }}>
              {state.bare_hand_violation
                ? "裸手违规"
                : state.bare_hand_detected
                  ? "裸手警告"
                  : state.glove_compliant
                    ? "合规"
                    : "待检"}
            </b>
          </div>
          <div className="inspector-mini-cell">
            <small>左手握持</small>
            <b>{gripText(state.left_grip_active)}</b>
          </div>
          <div className="inspector-mini-cell">
            <small>右手握持</small>
            <b>{gripText(state.right_grip_active)}</b>
          </div>
        </div>
        {trackedList.length > 0 && (
          <div className="flex flex-wrap gap-2">
            {trackedList.map((obj, idx) => (
              <span
                key={idx}
                className="tag plain mono"
                title={
                  Array.isArray(obj.box)
                    ? `[${obj.box.map((v: number) => Number(v).toFixed(2)).join(", ")}]`
                    : undefined
                }
              >
                {obj.label}
              </span>
            ))}
          </div>
        )}
      </section>

      <CameraOpticsCard
        state={state}
        config={config}
        valid={valid}
        token={token}
        flash={flash}
        onRefresh={onRefresh}
      />

      <section className="inspector-section">
        <div className="inspector-section-head">
          <h3>工况演练</h3>
          <span className="tag plain">{workMode === "strict" ? "车间严格" : "桌面调试"}</span>
        </div>
        <div className="grid grid-cols-2 gap-3">
          {simScenarios.map((item) => (
            <button
              key={item.id}
              type="button"
              disabled={simulating !== ""}
              className={`btn ghost sm ${item.tone === "bad" ? "btn-outline-bad" : ""}`}
              onClick={() => onSimulate(item.id)}
            >
              {simulating === item.id ? "执行中…" : item.label}
            </button>
          ))}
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
        <div className="grid grid-cols-3 gap-3">
          <button
            type="button"
            className="btn ghost sm block"
            onClick={() => onGoStep("records_settings", "records")}
          >
            周期记录
          </button>
          <button
            type="button"
            className="btn ghost sm block"
            onClick={() => onGoStep("records_settings", "storage")}
          >
            存储管理
          </button>
          <button
            type="button"
            className="btn ghost sm block"
            onClick={() => onGoStep("records_settings", "settings")}
          >
            系统参数
          </button>
        </div>
      </section>
    </>
  )
}

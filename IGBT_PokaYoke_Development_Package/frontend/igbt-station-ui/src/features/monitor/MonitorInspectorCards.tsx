import NumberFlow from "@number-flow/react"
import { RotateCcw } from "lucide-react"
import {
  cameraText,
  human,
  labelText,
  pipeText,
  type Data,
} from "@/lib/station"
import {
  simScenarios,
  type EngineerModule,
  type EngineerSubTab,
} from "@/types/station"

export function MonitorInspectorCards({
  state,
  valid,
  workMode,
  simulating,
  isAlarmLatched = false,
  totalCount = 0,
  passCount = 0,
  alarmCount = 0,
  avgTaktTime = null,
  statsScope = "recent",
  onSimulate,
  onSwitchWorkMode,
  onNavigate,
}: {
  state: Data
  config?: Data
  valid: boolean
  workMode: "debug" | "strict"
  simulating: string
  token?: string
  flash?: (s: string) => void
  onRefresh?: () => Promise<void>
  isAlarmLatched?: boolean
  totalCount?: number
  passCount?: number
  alarmCount?: number
  avgTaktTime?: number | null
  statsScope?: "all" | "recent"
  onSimulate: (scenario: string) => void
  onSwitchWorkMode: (mode: "debug" | "strict") => void
  onNavigate: (module: EngineerModule, subTab?: EngineerSubTab) => void
}) {
  const steps = ["VERIFY_INITIAL", "READY", "INSPECTING", "PASS"]
  const stepNames = ["核验", "就绪", "检验", "放行"]
  const currentIdx = steps.indexOf(state.fsm_state)
  const trackedList: Data[] = Array.isArray(state.tracked_objects) ? state.tracked_objects : []
  const gripText = (v: unknown) => (v === true ? "在位" : v === false ? "未入画" : "—")
  const yieldRate = totalCount > 0 ? `${((passCount / totalCount) * 100).toFixed(1)}%` : "—"
  const totalLabel = statsScope === "all" ? "累计总数" : "近期总数"

  return (
    <>
      <section className="inspector-section" aria-label="工位实时统计">
        <div className="inspector-section-head">
          <h3>工位实时统计</h3>
          <span className="tag plain mono">
            {avgTaktTime ? `节拍 ${avgTaktTime.toFixed(1)}s` : "待首管计拍"}
          </span>
        </div>
        <div className="op-stats">
          <div className="op-stat">
            <b><NumberFlow className="num-flow" value={totalCount} /></b>
            <span>{totalLabel}</span>
          </div>
          <div className="op-stat">
            <b style={{ color: "var(--ok)" }}><NumberFlow className="num-flow" value={passCount} /></b>
            <span>放行</span>
          </div>
          <div className="op-stat">
            <b style={{ color: alarmCount ? "var(--bad)" : undefined }}><NumberFlow className="num-flow" value={alarmCount} /></b>
            <span>报警</span>
          </div>
          <div className="op-stat">
            <b>{yieldRate}</b>
            <span>良率</span>
          </div>
        </div>
      </section>

      <section className="inspector-section">
        <div className="inspector-section-head">
          <h3>运行状态与手套</h3>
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
            <small>防静电手套</small>
            <b style={{ color: state.bare_hand_violation ? "var(--bad)" : undefined }}>
              {state.bare_hand_violation
                ? "裸手违规"
                : state.bare_hand_detected
                  ? "裸手警告"
                  : state.glove_compliant
                    ? "合规"
                    : "待核验"}
            </b>
          </div>
          <div className="inspector-mini-cell">
            <small>左手 / 右手</small>
            <b>{`${gripText(state.left_grip_active)} / ${gripText(state.right_grip_active)}`}</b>
          </div>
          <div className="inspector-mini-cell">
            <small>当前标签 / 管色</small>
            <b>{`${labelText[state.label_status] || human(state.label_status)} · ${pipeText(state.pipe_color)}`}</b>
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
        {isAlarmLatched && (
          <button
            type="button"
            className="btn btn-danger block"
            onClick={() => onSimulate("reset")}
            disabled={simulating !== ""}
          >
            <RotateCcw size={16} aria-hidden="true" />
            报警复位
          </button>
        )}
      </section>

      <section className="inspector-section">
        <div className="inspector-section-head">
          <h3>工况演练与快捷入口</h3>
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
            onClick={() => onNavigate("monitor", "optics")}
          >
            画质视野
          </button>
          <button
            type="button"
            className="btn ghost sm block"
            onClick={() => onNavigate("audit", "records")}
          >
            追溯记录
          </button>
          <button
            type="button"
            className="btn ghost sm block"
            onClick={() => onNavigate("settings", "camera")}
          >
            相机配置
          </button>
        </div>
      </section>
    </>
  )
}

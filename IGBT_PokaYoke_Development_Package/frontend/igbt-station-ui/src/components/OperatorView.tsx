import { RotateCcw } from "lucide-react"
import { CameraFrame } from "@/components/CameraFrame"
import { type Data, reasonOf } from "@/lib/station"

interface OperatorViewProps {
  state: Data
  evidence?: Data[]
  shutterKey?: number
  streamPaused?: boolean
  onResetAlarm?: () => void
}

export function OperatorView({
  state,
  evidence = [],
  shutterKey = 0,
  streamPaused = false,
  onResetAlarm,
}: OperatorViewProps) {
  const online = state.camera_status === "ONLINE"
  const frameSrc = (online && state.live_stream_url) || state.latest_evidence_url || evidence[0]?.url
  const reopenCount = Number(state.camera_usb_diagnostics?.reopen_count ?? 0)
  const recoveryKey = online ? `${reopenCount}` : false
  const focusLocked = online && state.view_valid === true
  const isAlarmLatched = Boolean(state.alarm_latched || state.outcome === "ALARM" || state.bare_hand_violation)
  const isPass = state.outcome === "PASS" && !isAlarmLatched
  const cTimer = Math.max(0, Number(state.c_timer_ms || 0))
  const cLimit = Math.max(0, Number(state.c_absent_duration_ms ?? 400))
  const isCountingC = !isAlarmLatched && !isPass && (cTimer > 0 || state.fsm_state === "VERIFY_C_ABSENT")
  const isViewBlocked = online && state.view_valid === false && !isAlarmLatched && !isPass && !isCountingC

  const frameStateClass = isAlarmLatched
    ? "is-alarm"
    : isPass
      ? "is-pass"
      : isCountingC || isViewBlocked
        ? "is-warn"
        : ""

  const showCapsule = isAlarmLatched || isPass || isCountingC || isViewBlocked

  let capsuleTone: "pass" | "alarm" | "warn" = "pass"
  let badgeText = "放行"
  let msgText = "合格放行"

  if (isAlarmLatched) {
    capsuleTone = "alarm"
    badgeText = "报警"
    msgText = state.bare_hand_violation
      ? "防呆报警闭锁 · 检测到裸手违规"
      : `防呆报警闭锁 · ${reasonOf(state.result_reason, cLimit) || "请核查后复位"}`
  } else if (isPass) {
    capsuleTone = "pass"
    badgeText = "放行"
    msgText = reasonOf(state.result_reason, cLimit) || "合格放行"
  } else if (isCountingC) {
    capsuleTone = "warn"
    badgeText = "脱落确认"
    msgText = `${(cTimer / 1000).toFixed(2)}s / ${(cLimit / 1000).toFixed(2)}s`
  } else if (isViewBlocked) {
    capsuleTone = "warn"
    badgeText = "视野受阻"
    msgText = reasonOf(state.view_valid_reasons?.[0], cLimit) || "请保持料管正对镜头"
  }

  return (
    <div className="op-monitor-stage">
      <div className={`op-monitor-frame ${frameStateClass}`}>
        <CameraFrame
          fill
          src={frameSrc}
          alt="16:9 全景实时目检画面"
          shutterKey={shutterKey}
          streamPaused={streamPaused}
          recoveryKey={recoveryKey}
          focusLocked={focusLocked}
          emptyTitle="等待相机画面"
          errorTitle="画面不可用"
          captions={{
            tr: (
              <span className="mono" style={{ fontSize: 14 }}>
                {online ? "720P · 25 FPS" : "相机离线"}
              </span>
            ),
          }}
        />

        {showCapsule && (
          <section
            className={`op-verdict-capsule ${capsuleTone}`}
            role="region"
            aria-label="工位判定状态"
          >
            <strong className="op-verdict-badge">{badgeText}</strong>
            <span className="op-verdict-msg">{msgText}</span>
            {isAlarmLatched && onResetAlarm && (
              <button type="button" className="btn btn-danger sm" onClick={onResetAlarm}>
                <RotateCcw size={16} aria-hidden="true" />
                报警复位
              </button>
            )}
          </section>
        )}
      </div>
    </div>
  )
}

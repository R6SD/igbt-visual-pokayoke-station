import { useEffect, useState, type RefObject } from "react"
import { useAutoAnimate } from "@formkit/auto-animate/react"
import { AnimatePresence, m } from "motion/react"
import {
  AlertTriangle,
  Bell,
  BellRing,
  Moon,
  RefreshCw,
  Settings,
  Sun,
  X,
} from "lucide-react"
import { BrandLogo } from "@/components/BrandLogo"
import { fmt, reasonOf, type Data } from "@/lib/station"
import type { Role } from "@/types/station"

export interface SystemAlertItem {
  id: string
  severity: "bad" | "warn"
  title: string
  detail: string
  code: string
}

export function collectSystemAlerts(error: string, state: Data): SystemAlertItem[] {
  const alerts: SystemAlertItem[] = []
  const identity = state.station_identity as Data | undefined

  if (error) {
    alerts.push({
      id: "service_offline",
      severity: "bad",
      title: "工位服务离线闭锁",
      detail: `工位服务离线闭锁：${error}`,
      code: "API_UNAVAILABLE",
    })
    return alerts
  }

  if (state.hardware_fault_locked) {
    const code = String(state.hal_dio?.fault_reason || state.result_reason || "MODBUS_WATCHDOG_TIMEOUT")
    alerts.push({
      id: "dio_fault",
      severity: "bad",
      title: "DIO 硬件看门狗故障闭锁",
      detail: `DIO 硬件看门狗故障闭锁：${reasonOf(code)}`,
      code,
    })
  }

  if (state.mes_blocking) {
    const code = String(state.mes_block_reason || state.result_reason || "MES_HEARTBEAT_TIMEOUT")
    alerts.push({
      id: "mes_blocking",
      severity: "bad",
      title: "MES 管控闭锁",
      detail: `MES 管控闭锁：${reasonOf(code)}`,
      code,
    })
  } else if (state.mes?.degradation_mode === "WHITELIST_ACTIVE") {
    alerts.push({
      id: "mes_whitelist",
      severity: "warn",
      title: "受控白名单离线作业中",
      detail: `受控白名单离线作业中（Lot：${state.mes?.active_lot?.lot_id || "—"}）：剩余 ${Number(state.mes?.whitelist?.remaining_tubes ?? 0)} 管 · 剩余 ${Math.ceil(Number(state.mes?.whitelist?.remaining_ms ?? 0) / 60000)} 分钟`,
      code: "WHITELIST_ACTIVE",
    })
  }

  if (identity?.ip_drift_detected) {
    alerts.push({
      id: "ip_drift",
      severity: "bad",
      title: "工位局域网 IP 漂移告警",
      detail: `工位局域网 IP 漂移告警：预期固定 IP ${String(identity.expected_fixed_ip || "—")}，当前识别为 ${String(identity.resolved_ip || "127.0.0.1")}`,
      code: "IP_DRIFT_DETECTED",
    })
  }

  if (state.tube_align_failed) {
    const code = String(state.tube_alignment?.fail_reason || "TUBE_ALIGN_FAIL")
    alerts.push({
      id: "tube_align",
      severity: "bad",
      title: "料管透视对齐失败阻断",
      detail: `料管透视对齐失败阻断：${reasonOf(code)}（连续 ${Number(state.tube_alignment?.consecutive_failures || 3)} 帧 · κ=${fmt(state.tube_alignment?.condition_number, 2)} · Δθ=${fmt(state.tube_alignment?.parallel_diff_deg, 1)}°）`,
      code,
    })
  }

  if (state.ood_rejected || state.result_reason === "STATE_OOD_UNKNOWN") {
    const code = String(state.ood_reason || state.result_reason || "STATE_OOD_UNKNOWN")
    alerts.push({
      id: "ood_reject",
      severity: "bad",
      title: "未知异常(OOD)门控拒识",
      detail: `未知异常(OOD)门控拒识：${reasonOf(code)}（E=${fmt(state.ood_energy, 2)} · Dₘ=${fmt(state.ood_mahalanobis, 2)} · 连续 ${Number(state.ood_streak || 0)} 帧）`,
      code,
    })
  }

  if (state.bare_hand_violation) {
    alerts.push({
      id: "bare_hand_violation",
      severity: "bad",
      title: "防静电手套违规闭锁",
      detail: "检测到裸手直接触碰料管/标签，请在规范佩戴手套后复位报警。",
      code: "BARE_HAND_VIOLATION",
    })
  }

  const rrState = String(state.red_rabbit?.state || "")
  if (rrState === "CHALLENGE_HARD_LOCK") {
    alerts.push({
      id: "red_rabbit_lock",
      severity: "bad",
      title: "红兔防错挑战硬闭锁",
      detail: "挑战超时或连续点检未过，需管理员核查并写入哈希审计链解锁。",
      code: "CHALLENGE_HARD_LOCK",
    })
  } else if (rrState === "CHALLENGE_REQUIRED") {
    alerts.push({
      id: "red_rabbit_required",
      severity: "warn",
      title: "红兔换班点检待执行",
      detail: "请完成首检或周期金样点检后放行生产。",
      code: "CHALLENGE_REQUIRED",
    })
  }

  const camStatus = String(state.camera_status || "")
  const initializing = Array.isArray(state.view_valid_reasons) && state.view_valid_reasons.includes("CAMERA_INITIALIZING")
  if (camStatus && camStatus !== "ONLINE" && !initializing) {
    alerts.push({
      id: "camera_offline",
      severity: "warn",
      title: "视觉相机未在线",
      detail: "当前未检测到可用相机流，请在「设置 > 相机硬件」重新绑定。",
      code: "CAMERA_NOT_CONNECTED",
    })
  }

  return alerts
}

export function StationAlertSlot({ error, state }: { error: string; state: Data }) {
  const [open, setOpen] = useState(false)
  const [filter, setFilter] = useState<"all" | "bad" | "warn">("all")
  const [alertListRef] = useAutoAnimate<HTMLDivElement>()
  const alerts = collectSystemAlerts(error, state)
  const top = alerts[0]
  const tone = top ? top.severity : "ok"
  const workModeText = state.work_mode === "strict" ? "车间严格" : "桌面调试"
  const filteredAlerts = alerts.filter((item) => filter === "all" || item.severity === filter)

  useEffect(() => {
    if (!open) return
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault()
        setOpen(false)
      }
    }
    window.addEventListener("keydown", onKey)
    return () => window.removeEventListener("keydown", onKey)
  }, [open])

  return (
    <div className="topbar-bell-wrap">
      <button
        type="button"
        className={`topbar-bell-btn ${tone}`}
        aria-expanded={open}
        aria-haspopup="dialog"
        aria-label={alerts.length > 0 ? `系统通知：${alerts.length} 条待处理告警` : "系统通知：暂无告警"}
        title={top ? top.title : "通知中心"}
        onClick={() => setOpen((v) => !v)}
      >
        {top ? <BellRing size={18} aria-hidden="true" /> : <Bell size={18} aria-hidden="true" />}
        {alerts.length > 0 && (
          <span className="topbar-bell-count mono" role="status">
            {alerts.length}
          </span>
        )}
      </button>

      <AnimatePresence>
        {open && (
          <>
            <div
              className="topbar-alert-backdrop"
              aria-hidden="true"
              onClick={() => setOpen(false)}
            />
            <m.div
              className="topbar-alert-popover"
              role="dialog"
              aria-label="系统通知中心"
              initial={{ opacity: 0, y: -6, scale: 0.985 }}
              animate={{ opacity: 1, y: 0, scale: 1 }}
              transition={{ duration: 0.16, ease: [0.22, 1, 0.36, 1] }}
            >
              <div className="topbar-alert-popover-head">
                <h2>{alerts.length > 0 ? `通知中心（${alerts.length} 条待处理）` : "通知中心"}</h2>
                <button
                  type="button"
                  className="icon-btn"
                  aria-label="关闭通知中心"
                  onClick={() => setOpen(false)}
                >
                  <X size={16} aria-hidden="true" />
                </button>
              </div>

              {alerts.length > 0 && (
                <div className="topbar-bell-filters" role="group" aria-label="通知分级筛选">
                  {[
                    { id: "all" as const, label: `全部 (${alerts.length})` },
                    { id: "bad" as const, label: `严重闭锁 (${alerts.filter((a) => a.severity === "bad").length})` },
                    { id: "warn" as const, label: `运行提醒 (${alerts.filter((a) => a.severity === "warn").length})` },
                  ].map((tab) => (
                    <button
                      key={tab.id}
                      type="button"
                      className={`btn ghost sm ${filter === tab.id ? "btn-active" : ""}`}
                      onClick={() => setFilter(tab.id)}
                    >
                      {tab.label}
                    </button>
                  ))}
                </div>
              )}

              <div ref={alertListRef} className="topbar-alert-list">
                {filteredAlerts.length > 0 ? (
                  filteredAlerts.map((item) => (
                    <div key={item.id} className={`topbar-alert-item ${item.severity}`} role={item.severity === "bad" ? "alert" : "status"}>
                      <AlertTriangle size={16} aria-hidden="true" />
                      <div className="topbar-alert-item-main">
                        <strong>{item.title}</strong>
                        <span>{item.detail}</span>
                      </div>
                      <code>{item.code}</code>
                    </div>
                  ))
                ) : (
                  <div className="topbar-alert-item ok">
                    <span className="lamp ok" aria-hidden="true" />
                    <div className="topbar-alert-item-main">
                      <strong>暂无异常通知</strong>
                      <span>
                        相机：{String(state.camera_name || "待检测")} · 模式：{workModeText} · 全链路检测运行中。
                      </span>
                    </div>
                    <code>OK</code>
                  </div>
                )}
              </div>
            </m.div>
          </>
        )}
      </AnimatePresence>
    </div>
  )
}

export function StationTopbar({
  role,
  connected,
  currentTime,
  theme,
  error = "",
  refreshing,
  state,
  loginTriggerRef,
  onToggleTheme,
  onOpenAuthModal,
  onRefresh,
  onExitEngineer,
}: {
  role: Role
  connected: boolean
  currentTime: Date
  theme: "light" | "dark"
  rrState?: string
  rrBadgeTone?: string
  rrBadgeLabel?: string
  error?: string
  refreshing: boolean
  state: Data
  loginTriggerRef: RefObject<HTMLButtonElement | null>
  onToggleTheme: () => void
  onOpenAuthModal: () => void
  onOpenRrAudit?: () => void
  onRefresh: () => void
  onExitEngineer: () => void
}) {
  const identity = state?.station_identity as Data | undefined
  const identityText = identity
    ? `${String(identity.line_name || "一线")} · ${String(identity.station_id || "ST-01")}${
        identity.resolved_ip ? ` · ${String(identity.resolved_ip)}` : ""
      }`
    : ""

  if (role === "operator") {
    return (
      <header className="topbar operator-topbar">
        <div className="op-brand">
          <BrandLogo />
          <h1>晶界智检</h1>
        </div>

        <div className="spacer" />

        <div className="meta">
          <span className={`lamp ${connected ? "ok" : "bad"}`} aria-hidden="true" />
          <span>{connected ? "在线" : "离线"}</span>
        </div>
        <span className="clock">{currentTime.toLocaleTimeString("zh-CN", { hour12: false })}</span>
        <StationAlertSlot error={error} state={state} />
        <button
          type="button"
          className="icon-btn"
          aria-label={theme === "light" ? "切换深色模式" : "切换浅色模式"}
          title={theme === "light" ? "深色模式" : "浅色模式"}
          onClick={onToggleTheme}
        >
          {theme === "light" ? <Moon size={16} aria-hidden="true" /> : <Sun size={16} aria-hidden="true" />}
        </button>
        <button
          ref={loginTriggerRef}
          type="button"
          className="btn sm"
          aria-label="设置"
          onClick={onOpenAuthModal}
        >
          <Settings size={16} aria-hidden="true" />
          设置
        </button>
      </header>
    )
  }

  return (
    <header className="topbar studio-topbar">
      <div className="op-brand studio-brand">
        <BrandLogo />
        <h1>晶界智检</h1>
      </div>

      {identityText && (
        <span
          className={`tag topbar-identity-tag mono ${identity?.ip_drift_detected ? "bad" : "plain"}`}
          title={
            identity?.resolved_adapter_name
              ? `${String(identity.resolved_adapter_name)} (${String(identity.resolved_mac || "")})`
              : identityText
          }
        >
          <span className="topbar-identity-text">{identityText}</span>
        </span>
      )}

      <div className="spacer" />

      <div className="meta">
        <span className={`lamp ${connected ? "ok" : "bad"}`} aria-hidden="true" />
        <span>{connected ? "在线" : "离线"}</span>
      </div>
      <span className="clock">{currentTime.toLocaleTimeString("zh-CN", { hour12: false })}</span>
      <StationAlertSlot error={error} state={state} />
      <button
        type="button"
        className="icon-btn"
        aria-label={theme === "light" ? "切换深色模式" : "切换浅色模式"}
        title="切换明暗 (T)"
        onClick={onToggleTheme}
      >
        {theme === "light" ? <Moon size={16} aria-hidden="true" /> : <Sun size={16} aria-hidden="true" />}
      </button>
      <button
        type="button"
        className={`icon-btn ${refreshing ? "busy" : ""}`}
        aria-label="刷新数据"
        title="刷新数据"
        onClick={onRefresh}
      >
        <RefreshCw size={16} aria-hidden="true" />
      </button>
      <button
        type="button"
        className="btn ghost sm"
        onClick={onExitEngineer}
      >
        返回监看
      </button>
    </header>
  )
}

export function StationStatusbar({
  camW,
  camH,
  state,
  mirrorHorizontal,
  workMode,
}: {
  camW: number
  camH: number
  state: Data
  mirrorHorizontal: boolean
  workMode: "debug" | "strict"
}) {
  return (
    <footer className="studio-statusbar" aria-label="运行遥测栏">
      {state.camera_name && (
        <span className="mono">{String(state.camera_name)}</span>
      )}
      <span className="mono">{`${camW} × ${camH}`}</span>
      <span className="mono">
        {state.fps != null ? `${fmt(state.fps, 1)} FPS` : "25.0 FPS"}
        {state.inference_ms ? ` · ${state.inference_ms} ms` : ""}
      </span>
      <span>
        镜像：<b className={mirrorHorizontal ? "sb-ok" : "sb-muted"}>{mirrorHorizontal ? "开" : "关"}</b>
      </span>
      <span>{workMode === "strict" ? "车间严格" : "桌面调试"}</span>
      <span className="studio-sb-engine mono">
        {state.inference_backend || state.model_version || "C++20 · 720P 25FPS"}
      </span>
      <span className="sep" />
      <span className="studio-sb-keys">
        <kbd>空格</kbd> 抓拍
        <kbd>T</kbd> 明暗
      </span>
    </footer>
  )
}

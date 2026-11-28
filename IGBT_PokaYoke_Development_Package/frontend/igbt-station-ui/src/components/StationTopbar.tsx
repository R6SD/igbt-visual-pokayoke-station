import type { RefObject } from "react"
import {
  AlertTriangle,
  Globe,
  Lock,
  LogOut,
  Moon,
  RefreshCw,
  ShieldAlert,
  ShieldCheck,
  Sun,
} from "lucide-react"
import { fmt, reasonOf, type Data } from "@/lib/station"
import { engineerSteps, type EngineerStep, type Role } from "@/types/station"

export function StationTopbar({
  role,
  connected,
  currentTime,
  theme,
  rrState,
  rrBadgeTone,
  rrBadgeLabel,
  step,
  datasetTotalSamples,
  isTraining,
  trainingProgressPct,
  modelsCount,
  totalCount,
  refreshing,
  state,
  loginTriggerRef,
  engineerEntryFocusRef,
  onToggleTheme,
  onOpenAuthModal,
  onSelectStep,
  onOpenRrAudit,
  onOpenShowcase,
  onRefresh,
  onExitEngineer,
}: {
  role: Role
  connected: boolean
  currentTime: Date
  theme: "light" | "dark"
  rrState: string
  rrBadgeTone: string
  rrBadgeLabel: string
  step: EngineerStep
  datasetTotalSamples: number
  isTraining: boolean
  trainingProgressPct: number
  modelsCount: number
  totalCount: number
  refreshing: boolean
  state?: Data
  loginTriggerRef: RefObject<HTMLButtonElement | null>
  engineerEntryFocusRef: RefObject<HTMLButtonElement | null>
  onToggleTheme: () => void
  onOpenAuthModal: () => void
  onSelectStep: (next: EngineerStep) => void
  onOpenRrAudit: () => void
  onOpenShowcase: () => void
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
          <span className="rail-brand-mark" aria-hidden="true" />
          <h1>晶界智检</h1>
        </div>
        <div className="spacer" />
        {identityText && (
          <span
            className={`tag mono ${identity?.ip_drift_detected ? "bad" : "plain"}`}
            title={
              identity?.resolved_adapter_name
                ? `${String(identity.resolved_adapter_name)} (${String(identity.resolved_mac || "")})`
                : "工位网络身份"
            }
          >
            {identityText}
          </span>
        )}
        <div className="meta" title="Red Rabbit 换班挑战状态">
          {rrState === "PROD_READY" ? (
            <ShieldCheck size={16} aria-hidden="true" />
          ) : (
            <ShieldAlert size={16} aria-hidden="true" />
          )}
          <span className={`lamp ${rrBadgeTone}`} aria-hidden="true" />
          <span>{rrBadgeLabel}</span>
        </div>
        <div className="meta">
          <span className={`lamp ${connected ? "ok" : "bad"}`} aria-hidden="true" />
          <span>{connected ? "在线" : "离线"}</span>
        </div>
        <span className="clock">{currentTime.toLocaleTimeString("zh-CN", { hour12: false })}</span>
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
          onClick={onOpenAuthModal}
        >
          <Lock size={16} aria-hidden="true" />
          工程师登录
        </button>
      </header>
    )
  }

  return (
    <header className="topbar studio-topbar">
      <div className="op-brand studio-brand">
        <span className="rail-brand-mark" aria-hidden="true" />
        <h1>晶界智检</h1>
      </div>

      <nav className="studio-stepper" aria-label="工程师工作流">
        {engineerSteps.map((item) => {
          const Icon = item.icon
          const active = step === item.id
          const badge =
            item.id === "collect"
              ? `${datasetTotalSamples}`
              : item.id === "train"
                ? isTraining
                  ? `${trainingProgressPct}%`
                  : `${modelsCount}`
                : item.id === "records_settings" && totalCount > 0
                  ? `${totalCount}`
                  : null

          return (
            <button
              key={item.id}
              ref={item.id === "monitor" ? engineerEntryFocusRef : undefined}
              type="button"
              className={`studio-step-btn ${active ? "on" : ""}`}
              aria-current={active ? "step" : undefined}
              onClick={() => onSelectStep(item.id)}
            >
              <Icon size={16} aria-hidden="true" />
              <span>{item.label}</span>
              {badge !== null && <span className="studio-step-badge mono">{badge}</span>}
            </button>
          )
        })}
      </nav>

      <div className="spacer" />

      {identityText && (
        <span
          className={`tag mono ${identity?.ip_drift_detected ? "bad" : "plain"}`}
          title={
            identity?.resolved_adapter_name
              ? `${String(identity.resolved_adapter_name)} (${String(identity.resolved_mac || "")})`
              : "工位网络身份"
          }
        >
          {identityText}
        </span>
      )}
      <span className="tag plain mono">C++20 · 720P 25FPS</span>
      <button
        type="button"
        className="btn ghost sm"
        title="查看红兔点检与 SHA-256 哈希链审计"
        onClick={onOpenRrAudit}
      >
        {rrState === "PROD_READY" ? (
          <ShieldCheck size={16} aria-hidden="true" />
        ) : (
          <ShieldAlert size={16} aria-hidden="true" />
        )}
        红兔审计
      </button>
      <div className="meta">
        <span className={`lamp ${connected ? "ok" : "bad"}`} aria-hidden="true" />
        <span>{connected ? "在线" : "离线"}</span>
      </div>
      <span className="clock">{currentTime.toLocaleTimeString("zh-CN", { hour12: false })}</span>
      <button
        type="button"
        className="btn ghost sm"
        title="产品官网"
        onClick={onOpenShowcase}
      >
        <Globe size={16} aria-hidden="true" />
        官网
      </button>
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
        className="btn sm"
        onClick={onExitEngineer}
      >
        <LogOut size={16} aria-hidden="true" />
        退出
      </button>
    </header>
  )
}

export function StationStatusBanners({ error, state }: { error: string; state: Data }) {
  const identity = state.station_identity as Data | undefined
  return (
    <>
      {error && (
        <div className="banner studio-banner" role="alert">
          <AlertTriangle size={16} aria-hidden="true" />
          <span>工位服务离线闭锁</span>
          <code>{error}</code>
        </div>
      )}

      {!error && identity?.ip_drift_detected && (
        <div className="banner studio-banner" role="alert">
          <AlertTriangle size={16} aria-hidden="true" />
          <span>
            工位局域网 IP 漂移告警：预期固定 IP {String(identity.expected_fixed_ip || "—")}，当前识别为{" "}
            {String(identity.resolved_ip || "127.0.0.1")}
          </span>
          <code>IP_DRIFT_DETECTED</code>
        </div>
      )}

      {!error && state.hardware_fault_locked && (
        <div className="banner studio-banner" role="alert">
          <AlertTriangle size={16} aria-hidden="true" />
          <span>
            DIO 硬件看门狗故障闭锁：
            {reasonOf(state.hal_dio?.fault_reason || state.result_reason || "MODBUS_WATCHDOG_TIMEOUT")}
          </span>
          <code>{String(state.hal_dio?.fault_reason || state.result_reason || "FAULT")}</code>
        </div>
      )}

      {!error && !state.hardware_fault_locked && state.mes_blocking && (
        <div className="banner studio-banner" role="alert">
          <AlertTriangle size={16} aria-hidden="true" />
          <span>
            MES 管控闭锁：
            {reasonOf(state.mes_block_reason || state.result_reason || "MES_HEARTBEAT_TIMEOUT")}
          </span>
          <code>{String(state.mes_block_reason || "MES_BLOCKED")}</code>
        </div>
      )}

      {!error && !state.hardware_fault_locked && !state.mes_blocking && state.mes?.degradation_mode === "WHITELIST_ACTIVE" && (
        <div
          className="banner studio-banner"
          role="status"
          style={{ background: "var(--warn-tint)", color: "var(--warn)" }}
        >
          <AlertTriangle size={16} aria-hidden="true" />
          <span>
            受控白名单离线作业中（Lot：{state.mes?.active_lot?.lot_id || "—"}）：剩余{" "}
            {Number(state.mes?.whitelist?.remaining_tubes ?? 0)} 管 · 剩余{" "}
            {Math.ceil(Number(state.mes?.whitelist?.remaining_ms ?? 0) / 60000)} 分钟
          </span>
          <code>WHITELIST_ACTIVE</code>
        </div>
      )}

      {!error && !state.hardware_fault_locked && state.tube_align_failed && (
        <div className="banner studio-banner" role="alert">
          <AlertTriangle size={16} aria-hidden="true" />
          <span>
            料管透视对齐失败阻断：
            {reasonOf(state.tube_alignment?.fail_reason || "TUBE_ALIGN_FAIL")}
            （连续 {Number(state.tube_alignment?.consecutive_failures || 3)} 帧 · κ=
            {fmt(state.tube_alignment?.condition_number, 2)} · Δθ=
            {fmt(state.tube_alignment?.parallel_diff_deg, 1)}°）
          </span>
          <code>{String(state.tube_alignment?.fail_reason || "TUBE_ALIGN_FAIL")}</code>
        </div>
      )}

      {!error && !state.hardware_fault_locked && !state.tube_align_failed && (state.ood_rejected || state.result_reason === "STATE_OOD_UNKNOWN") && (
        <div className="banner studio-banner" role="alert">
          <AlertTriangle size={16} aria-hidden="true" />
          <span>
            未知异常(OOD)门控拒识：
            {reasonOf(state.ood_reason || state.result_reason || "STATE_OOD_UNKNOWN")}
            （E={fmt(state.ood_energy, 2)} · Dₘ={fmt(state.ood_mahalanobis, 2)} · 连续{" "}
            {Number(state.ood_streak || 0)} 帧）
          </span>
          <code>{String(state.ood_reason || state.result_reason || "STATE_OOD_UNKNOWN")}</code>
        </div>
      )}
    </>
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

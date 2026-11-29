import { useState } from "react"
import NumberFlow from "@number-flow/react"
import { Crosshair, Globe, Lock, ShieldCheck, Timer } from "lucide-react"
import { api } from "@/api/stationClient"
import { CameraHardwareCard } from "@/features/settings/CameraHardwareCard"
import { EvidencePolicyCard } from "@/features/settings/EvidencePolicyCard"
import { buildSafeConfigPayload, dateTimeOf, toFiniteNumber, type Data } from "@/lib/station"
import {
  isRangeCommitKey,
  settingsCategories,
  type EngineerModule,
  type EngineerSubTab,
  type SettingsCategory,
} from "@/types/station"

const C_ABSENT_PRESETS: { ms: number; label: string }[] = [
  { ms: 0, label: "0ms 即时" },
  { ms: 400, label: "0.4s 默认" },
  { ms: 800, label: "0.8s 稳妥" },
  { ms: 1200, label: "1.2s 严苛" },
]

export function SystemSettingsView({
  activeCategory,
  onChangeCategory,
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
  onOpenRrAudit,
  onOpenShowcase,
  onLockSession,
  onNavigate,
}: {
  activeCategory: SettingsCategory
  onChangeCategory: (category: SettingsCategory) => void
  state: Data
  config: Data
  history: Data[]
  token: string
  mirrorHorizontal: boolean
  togglingMirror: boolean
  flash: (s: string) => void
  onSaved: () => void | Promise<void>
  onToggleAuxRois: (show: boolean) => void
  onToggleMirror: (mirror: boolean) => void
  onSwitchWorkMode: (mode: "debug" | "strict") => void
  onOpenRrAudit: () => void
  onOpenShowcase: () => void
  onLockSession?: () => void
  onNavigate: (module: EngineerModule, subTab?: EngineerSubTab) => void
}) {
  const [togglingBypass, setTogglingBypass] = useState(false)
  const [cConfirmDraft, setCConfirmDraft] = useState<number | null>(null)
  const [savingConfirmMs, setSavingConfirmMs] = useState(false)
  const workMode = state.work_mode === "strict" ? "strict" : "debug"
  const showAux = Boolean(state.show_auxiliary_rois)
  const debugBypassRr = state.red_rabbit?.debug_bypass_enabled !== false
  const currentMeta = settingsCategories.find((c) => c.id === activeCategory) || settingsCategories[0]
  const rawCConfirmMs = toFiniteNumber(config?.thresholds?.c_absent_duration_ms ?? state.c_absent_duration_ms) ?? 400
  const serverCConfirmMs = Math.max(0, Math.min(1500, Math.round(rawCConfirmMs)))
  const activeCConfirmMs = cConfirmDraft ?? serverCConfirmMs

  const commitCConfirmDraft = () => {
    if (cConfirmDraft === null || cConfirmDraft === serverCConfirmMs) {
      setCConfirmDraft(null)
      return
    }
    void saveCConfirmMs(cConfirmDraft)
  }

  const saveCConfirmMs = async (ms: number) => {
    const clamped = Math.max(0, Math.min(1500, Math.round(ms)))
    setSavingConfirmMs(true)
    try {
      const payload = buildSafeConfigPayload(config, {
        thresholds: { c_absent_duration_ms: clamped },
      })
      await api<Data>(
        "/api/config",
        {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        },
        token
      )
      flash(`已保存 C 类脱落防抖确认：${clamped} ms`)
      await onSaved()
    } catch (err) {
      flash(`防抖时长保存失败：${err instanceof Error ? err.message : String(err)}`)
    } finally {
      setSavingConfirmMs(false)
      setCConfirmDraft(null)
    }
  }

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

  return (
    <div className="settings-center" aria-label="系统配置中心">
      <aside className="settings-nav" aria-label="配置分类导航">
        <p className="settings-nav-title">系统参数域</p>
        {settingsCategories.map((cat) => {
          const Icon = cat.icon
          const selected = activeCategory === cat.id
          return (
            <button
              key={cat.id}
              type="button"
              aria-current={selected ? "page" : undefined}
              className={`settings-nav-btn ${selected ? "on" : ""}`}
              onClick={() => onChangeCategory(cat.id)}
            >
              <Icon size={16} aria-hidden="true" />
              <span>{cat.label}</span>
            </button>
          )
        })}
      </aside>

      <div className="settings-content">
        <div className="settings-stage">
          <div className="settings-stage-head">
            <h2 className="settings-section-title">{currentMeta.label}</h2>
            <span className="tag plain mono">
              {config.roi_config_version && config.roi_config_version !== "ROI_UNCALIBRATED"
                ? `配置 #${config.config_version ?? 0} · ${config.roi_config_version}`
                : "未完成五区标定"}
            </span>
          </div>

          {activeCategory === "camera" && (
            <CameraHardwareCard
              state={state}
              config={config}
              token={token}
              mirrorHorizontal={mirrorHorizontal}
              togglingMirror={togglingMirror}
              flash={flash}
              onToggleMirror={onToggleMirror}
              onSaved={onSaved}
              onNavigate={onNavigate}
            />
          )}

          {activeCategory === "station_network" && (
            <EvidencePolicyCard
              section="identity"
              token={token}
              flash={flash}
              onSaved={onSaved}
            />
          )}

          {activeCategory === "evidence_video" && (
            <EvidencePolicyCard
              section="evidence"
              token={token}
              flash={flash}
              onSaved={onSaved}
            />
          )}

          {activeCategory === "safety_mode" && (
            <div className="settings-card-grid">
              <section className="settings-card" aria-label="登录与权限管理">
                <div className="settings-card-head">
                  <h3>
                    <Lock size={16} aria-hidden="true" />
                    登录与权限管理
                  </h3>
                  <span className="tag pass">后台管理已解锁</span>
                </div>
                <div className="evidence-hint-row">
                  <span>工程权限凭证有效（30 分钟无操作自动锁定），完成参数调整后可随时切回普通纯净监看界面。</span>
                </div>
                {onLockSession && (
                  <button
                    type="button"
                    className="btn ghost btn-outline-bad block"
                    onClick={onLockSession}
                  >
                    <Lock size={16} aria-hidden="true" />
                    锁定并返回普通监看
                  </button>
                )}
              </section>

              <section className="settings-card" aria-label="C 类脱落确认智能防抖">
                <div className="settings-card-head">
                  <h3>
                    <Timer size={16} aria-hidden="true" />
                    C 类脱落确认智能防抖
                  </h3>
                  <span className="tag plain mono">
                    <NumberFlow className="num-flow" value={activeCConfirmMs} /> ms
                  </span>
                </div>
                <div className="evidence-hint-row">
                  <span>用于过滤操作员手部遮挡或单帧反光引起的「假脱落」。已解除 1.2s 强制锁死，推荐智能默认 0.4s（可设为 0ms 即时）。</span>
                </div>
                <div className="c-debounce-grid">
                  {C_ABSENT_PRESETS.map((preset) => (
                    <button
                      key={preset.ms}
                      type="button"
                      className={`btn ghost sm ${activeCConfirmMs === preset.ms ? "btn-active" : ""}`}
                      disabled={savingConfirmMs}
                      onClick={() => void saveCConfirmMs(preset.ms)}
                    >
                      {preset.label}
                    </button>
                  ))}
                </div>
                <input
                  type="range"
                  className="optics-range-input"
                  min={0}
                  max={1500}
                  step={100}
                  aria-label="C 类脱落防抖时长毫秒"
                  value={activeCConfirmMs}
                  disabled={savingConfirmMs}
                  onChange={(e) => setCConfirmDraft(Number(e.target.value))}
                  onMouseUp={commitCConfirmDraft}
                  onTouchEnd={commitCConfirmDraft}
                  onKeyUp={(e) => {
                    if (isRangeCommitKey(e.key)) {
                      commitCConfirmDraft()
                    }
                  }}
                />
              </section>

              <section className="settings-card" aria-label="工位运行与首检策略">
                <div className="settings-card-head">
                  <h3>
                    <ShieldCheck size={16} aria-hidden="true" />
                    工位模式与红兔免检策略
                  </h3>
                  <span className={`tag ${workMode === "strict" ? "warn" : "plain"}`}>
                    {workMode === "strict" ? "车间严格" : "桌面调试"}
                  </span>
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
                  <span>仅在「桌面调试」模式跳过开机红兔首检；切回「车间严格」立即强制弹出，硬锁状态永不跳过。</span>
                </div>

                <div className="toggle-row">
                  <div className="toggle-copy">
                    <b>
                      <Crosshair size={16} aria-hidden="true" />
                      辅助标定框默认显示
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
              </section>

              <section className="settings-card" aria-label="安全审计与产品资料">
                <div className="settings-card-head">
                  <h3>合规审计与系统介绍</h3>
                </div>
                <div className="evidence-hint-row">
                  <span>随时查看 Red Rabbit 换班金样测试流水、硬闭锁原因与 SHA-256 防篡改哈希链。</span>
                </div>
                <button type="button" className="btn ghost block" onClick={onOpenRrAudit}>
                  <ShieldCheck size={16} aria-hidden="true" />
                  打开红兔审计抽屉
                </button>
                <button type="button" className="btn ghost block" onClick={onOpenShowcase}>
                  <Globe size={16} aria-hidden="true" />
                  浏览产品架构介绍页
                </button>
              </section>
            </div>
          )}

          {activeCategory === "history" && (
            <section className="settings-card" aria-label="配置版本变更历史">
              <div className="settings-card-head">
                <h3>配置版本历史</h3>
                <span className="tag plain mono">共 {history.length} 条</span>
              </div>
              {history.length > 0 ? (
                <div style={{ overflowX: "auto" }}>
                  <table className="grid-table">
                    <thead>
                      <tr>
                        <th>版本号</th>
                        <th>标定代号</th>
                        <th>修改人</th>
                        <th>分辨率</th>
                        <th>变更时间</th>
                      </tr>
                    </thead>
                    <tbody>
                      {history.map((h) => (
                        <tr key={h.config_version}>
                          <td className="mono" style={{ fontWeight: 600 }}>
                            #{h.config_version}
                          </td>
                          <td className="mono">{h.roi_config_version}</td>
                          <td className="mono">{h.changed_by || "engineer"}</td>
                          <td className="mono">
                            {h.config?.camera_width && h.config?.camera_height
                              ? `${h.config.camera_width} × ${h.config.camera_height}`
                              : "—"}
                          </td>
                          <td>{dateTimeOf(h.created_at_utc)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              ) : (
                <div className="empty">暂无配置变更记录</div>
              )}
            </section>
          )}
        </div>
      </div>
    </div>
  )
}

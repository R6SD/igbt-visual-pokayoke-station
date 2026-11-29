import { useCallback, useEffect, useRef, useState } from "react"
import NumberFlow from "@number-flow/react"
import { m } from "motion/react"
import { api } from "@/api/stationClient"
import { LiveStudioWorkspace } from "@/features/monitor/LiveStudioWorkspace"
import { InboxReviewCard } from "@/features/training/InboxReviewCard"
import { TrainDeployStep } from "@/features/training/TrainDeployStep"
import { labelText, type Data } from "@/lib/station"
import {
  aiStudioTabs,
  isEditableTarget,
  sampleClassDefs,
  type AiStudioTab,
  type ConfirmDialogState,
  type EngineerModule,
  type EngineerSubTab,
  type SampleLabel,
} from "@/types/station"

export function AiStudioView({
  activeTab,
  onChangeTab,
  state,
  config,
  evidence,
  cycles,
  models,
  datasetSummary,
  trainingStatus,
  trainingError,
  token,
  simulating,
  mirrorHorizontal,
  togglingMirror,
  shutterKey,
  streamPaused = false,
  onSimulate,
  onSwitchWorkMode,
  onToggleAuxRois,
  onToggleMirror,
  onManualCapture,
  onRefresh,
  onStorageChanged,
  onConfirm,
  flash,
  onNavigate,
}: {
  activeTab: AiStudioTab
  onChangeTab: (tab: AiStudioTab) => void
  state: Data
  config: Data
  evidence: Data[]
  cycles: Data[]
  models: Data[]
  datasetSummary: Data
  trainingStatus: Data
  trainingError: string
  token: string
  simulating: string
  mirrorHorizontal: boolean
  togglingMirror: boolean
  shutterKey?: number
  streamPaused?: boolean
  onSimulate: (scenario: string) => void
  onSwitchWorkMode: (mode: "debug" | "strict") => void
  onToggleAuxRois: (show: boolean) => void
  onToggleMirror: (mirror: boolean) => void
  onManualCapture: () => void
  onRefresh: () => Promise<void>
  onStorageChanged: () => Promise<void>
  onConfirm: (dialog: ConfirmDialogState) => void
  flash: (s: string) => void
  onNavigate: (module: EngineerModule, subTab?: EngineerSubTab) => void
}) {
  const tabRefs = useRef<Partial<Record<AiStudioTab, HTMLButtonElement | null>>>({})
  const isTraining = trainingStatus.state === "TRAINING" || trainingStatus.state === "EXPORTING_ONNX"
  const [inboxCount, setInboxCount] = useState(0)
  const [activeHotkeyLabel, setActiveHotkeyLabel] = useState<SampleLabel>("complete")

  useEffect(() => {
    let active = true
    void api<{ total?: number }>("/api/dataset/inbox?limit=1")
      .then((res) => {
        if (active && typeof res.total === "number") {
          setInboxCount(res.total)
        }
      })
      .catch(() => {
        /* wait for manual/tab refresh */
      })
    return () => {
      active = false
    }
  }, [activeTab])

  const captureByHotkey = useCallback(
    async (lbl: SampleLabel) => {
      setActiveHotkeyLabel(lbl)
      if (!token) {
        flash("请先解锁工程师权限")
        return
      }
      try {
        const pipe = state.pipe_color === "blue" ? "blue" : "yellow"
        await api<Data>(
          "/api/dataset/capture",
          {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ label: lbl, pipe_color: pipe }),
          },
          token
        )
        flash(`快捷键已采集：${labelText[lbl] || lbl}`)
        await onRefresh()
      } catch (err) {
        flash(`采集失败：${err instanceof Error ? err.message : err}`)
      }
    },
    [token, state.pipe_color, flash, onRefresh]
  )

  useEffect(() => {
    if (activeTab !== "collect") return
    const hotLabels = sampleClassDefs.slice(0, 4).map((c) => c.id)
    const interactiveSel =
      'button, a, summary, [role="switch"], [role="combobox"], input, select, textarea'
    const isGuardedEl = (el: EventTarget | null) => {
      if (!(el instanceof HTMLElement)) return false
      return el.isContentEditable || Boolean(el.closest(interactiveSel))
    }
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.defaultPrevented || e.repeat || e.ctrlKey || e.metaKey || e.altKey) return
      if (document.querySelector('[role="dialog"], [role="alertdialog"]')) return
      if (isEditableTarget(e.target) || isGuardedEl(e.target)) return
      if (e.key >= "1" && e.key <= "4") {
        e.preventDefault()
        const targetLabel = hotLabels[Number(e.key) - 1]
        if (targetLabel) void captureByHotkey(targetLabel)
      } else if (e.code === "Space") {
        if (isGuardedEl(document.activeElement)) return
        e.preventDefault()
        void captureByHotkey(activeHotkeyLabel)
      }
    }
    window.addEventListener("keydown", onKeyDown)
    return () => window.removeEventListener("keydown", onKeyDown)
  }, [activeTab, activeHotkeyLabel, captureByHotkey])

  const handleKeyDown = (e: React.KeyboardEvent<HTMLButtonElement>, currentId: AiStudioTab) => {
    const idx = aiStudioTabs.findIndex((t) => t.id === currentId)
    let nextIdx = -1
    if (e.key === "ArrowRight") nextIdx = (idx + 1) % aiStudioTabs.length
    else if (e.key === "ArrowLeft") nextIdx = (idx - 1 + aiStudioTabs.length) % aiStudioTabs.length
    else if (e.key === "Home") nextIdx = 0
    else if (e.key === "End") nextIdx = aiStudioTabs.length - 1
    if (nextIdx >= 0) {
      e.preventDefault()
      const next = aiStudioTabs[nextIdx].id
      onChangeTab(next)
      tabRefs.current[next]?.focus()
    }
  }

  return (
    <div className="studio-step4">
      <div className="studio-subbar">
        <div className="ai-tabs" role="tablist" aria-label="AI 工坊子模块">
          {aiStudioTabs.map((tab) => {
            const Icon = tab.icon
            const selected = activeTab === tab.id
            return (
              <button
                key={tab.id}
                ref={(el) => {
                  tabRefs.current[tab.id] = el
                }}
                id={`ai-tab-${tab.id}`}
                type="button"
                role="tab"
                tabIndex={selected ? 0 : -1}
                aria-selected={selected}
                aria-controls="ai-tabpanel"
                className={`ai-tab-btn ${selected ? "on" : ""}`}
                onClick={() => onChangeTab(tab.id)}
                onKeyDown={(e) => handleKeyDown(e, tab.id)}
              >
                {selected && (
                  <m.span
                    layoutId="ai-studio-tab-pill"
                    className="ai-tab-pill"
                    transition={{ type: "spring", stiffness: 420, damping: 34 }}
                    aria-hidden="true"
                  />
                )}
                <Icon size={16} aria-hidden="true" />
                <span>{tab.label}</span>
                {tab.id === "inbox" && inboxCount > 0 && (
                  <span className="mono">
                    (<NumberFlow className="num-flow" value={inboxCount} />)
                  </span>
                )}
              </button>
            )
          })}
        </div>

        <div className="studio-subbar-right">
          {activeTab === "collect" && (
            <div style={{ display: "inline-flex", alignItems: "center", gap: 8, fontSize: 14, color: "var(--ink-2)" }}>
              <kbd className="hotkey-cap">1</kbd><span>完整</span>
              <kbd className="hotkey-cap">2</kbd><span>划除</span>
              <kbd className="hotkey-cap">3</kbd><span>遮挡</span>
              <kbd className="hotkey-cap">4</kbd><span>脱落</span>
              <kbd className="hotkey-cap">Space</kbd><span>抓拍({labelText[activeHotkeyLabel] || activeHotkeyLabel})</span>
            </div>
          )}
          <span className="tag plain mono">样本 {Number(datasetSummary.total_samples || 0)}</span>
          <span className={`tag ${isTraining ? "warn" : "plain"} mono`}>
            {isTraining
              ? `训练中 ${Number(trainingStatus.progress_pct || 0)}%`
              : `已注册模型 ${models.length}`}
          </span>
        </div>
      </div>

      <div
        id="ai-tabpanel"
        role="tabpanel"
        aria-labelledby={`ai-tab-${activeTab}`}
        style={{ flex: 1, minHeight: 0, display: "flex", flexDirection: "column", overflow: "hidden" }}
      >
        {activeTab === "collect" ? (
          <LiveStudioWorkspace
            mode="collect"
            state={state}
            config={config}
            evidence={evidence}
            cycles={cycles}
            datasetSummary={datasetSummary}
            token={token}
            simulating={simulating}
            mirrorHorizontal={mirrorHorizontal}
            togglingMirror={togglingMirror}
            shutterKey={shutterKey}
            streamPaused={streamPaused}
            onSimulate={onSimulate}
            onSwitchWorkMode={onSwitchWorkMode}
            onToggleAuxRois={onToggleAuxRois}
            onToggleMirror={onToggleMirror}
            onManualCapture={onManualCapture}
            onRefresh={onRefresh}
            onStorageChanged={onStorageChanged}
            onConfirm={onConfirm}
            flash={flash}
            onNavigate={onNavigate}
          />
        ) : activeTab === "inbox" ? (
          <InboxReviewCard
            token={token}
            flash={flash}
            onDatasetChanged={onRefresh}
            onCountChange={setInboxCount}
          />
        ) : (
          <TrainDeployStep
            state={state}
            config={config}
            models={models}
            datasetSummary={datasetSummary}
            trainingStatus={trainingStatus}
            trainingError={trainingError}
            token={token}
            flash={flash}
            onSaved={onRefresh}
            onGoCollect={() => onChangeTab("collect")}
          />
        )}
      </div>
    </div>
  )
}

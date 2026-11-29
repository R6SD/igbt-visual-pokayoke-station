import { useRef } from "react"
import { Camera, RefreshCw, Trash2 } from "lucide-react"
import { api } from "@/api/stationClient"
import type { FilmstripItem } from "@/components/Filmstrip"
import { MesOutboxPanel } from "@/features/audit/MesOutboxPanel"
import { RecordsSubView } from "@/features/audit/RecordsSubView"
import { StorageManagerSubView } from "@/features/audit/StorageManagerSubView"
import type { Data } from "@/lib/station"
import {
  auditTabs,
  type AuditTab,
  type ConfirmDialogState,
  type EngineerModule,
  type EngineerSubTab,
} from "@/types/station"

export function AuditHubView({
  activeTab,
  onChangeTab,
  state,
  models,
  datasetSummary,
  storageOverview,
  storageLoading,
  storageError,
  isInventoryAvailable,
  cycles,
  evidence,
  events,
  eventsLoading,
  eventsError,
  selectedCycleId,
  filmstripItems,
  activeSnapshot,
  passCount,
  alarmCount,
  totalCount,
  token,
  flash,
  onConfirm,
  onSelectCycle,
  onRetryEvents,
  onClearSelectedCycle,
  onOpenSnapshot,
  onManualCapture,
  onSaved,
  onRefreshStorage,
  onNavigate,
}: {
  activeTab: AuditTab
  onChangeTab: (tab: AuditTab) => void
  state: Data
  models: Data[]
  datasetSummary: Data
  storageOverview: Data | null
  storageLoading: boolean
  storageError: string
  isInventoryAvailable: () => boolean
  cycles: Data[]
  evidence: Data[]
  events: Data[]
  eventsLoading: boolean
  eventsError: string
  selectedCycleId: string
  filmstripItems: FilmstripItem[]
  activeSnapshot: FilmstripItem | null
  passCount: number
  alarmCount: number
  totalCount: number
  token: string
  flash: (s: string) => void
  onConfirm: (dialog: ConfirmDialogState) => void
  onSelectCycle: (cycleId: string) => void
  onRetryEvents: () => void
  onClearSelectedCycle: () => void
  onOpenSnapshot: (item: FilmstripItem) => void
  onManualCapture: () => void
  onSaved: () => Promise<void>
  onRefreshStorage: () => void
  onNavigate: (module: EngineerModule, subTab?: EngineerSubTab) => void
}) {
  const subTabRefs = useRef<Partial<Record<AuditTab, HTMLButtonElement | null>>>({})

  const handleSubTabKeyDown = (e: React.KeyboardEvent<HTMLButtonElement>, currentId: AuditTab) => {
    const idx = auditTabs.findIndex((t) => t.id === currentId)
    let nextIdx = -1
    if (e.key === "ArrowRight") nextIdx = (idx + 1) % auditTabs.length
    else if (e.key === "ArrowLeft") nextIdx = (idx - 1 + auditTabs.length) % auditTabs.length
    else if (e.key === "Home") nextIdx = 0
    else if (e.key === "End") nextIdx = auditTabs.length - 1
    if (nextIdx >= 0) {
      e.preventDefault()
      const nextTab = auditTabs[nextIdx].id
      onChangeTab(nextTab)
      subTabRefs.current[nextTab]?.focus()
    }
  }

  const requestPurgeSimulated = () => {
    onConfirm({
      title: "清理演练数据",
      description: "确认清理全部模拟演练周期（CYC_*）及其关联事件与证据图吗？",
      consequences: ["仅删除模拟演练产生的记录", "保留真实产线周期、训练样本与模型"],
      confirmLabel: "确认清理",
      tone: "warn",
      onConfirm: async () => {
        try {
          const res = await api<Data>(
            "/api/cycles/purge",
            {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ scope: "simulated_only", confirm: true }),
            },
            token
          )
          onClearSelectedCycle()
          flash(`已清理 ${res.deleted_cycles ?? 0} 条演练记录`)
          await onSaved()
        } catch (err) {
          flash(`清理失败：${err instanceof Error ? err.message : err}`)
        }
      },
    })
  }

  return (
    <div className="studio-step4">
      <div className="studio-subbar">
        <div className="studio-subtabs" role="tablist" aria-label="追溯与审计">
          {auditTabs.map((tab) => {
            const Icon = tab.icon
            const selected = activeTab === tab.id
            return (
              <button
                key={tab.id}
                ref={(el) => {
                  subTabRefs.current[tab.id] = el
                }}
                id={`audit-tab-${tab.id}`}
                type="button"
                role="tab"
                tabIndex={selected ? 0 : -1}
                aria-selected={selected}
                aria-controls="audit-tabpanel"
                className={`studio-subtab ${selected ? "on" : ""}`}
                onClick={() => onChangeTab(tab.id)}
                onKeyDown={(e) => handleSubTabKeyDown(e, tab.id)}
              >
                <Icon size={16} aria-hidden="true" />
                {tab.label}
              </button>
            )
          })}
        </div>

        <div className="studio-subbar-right">
          {activeTab === "records" ? (
            <>
              <span className="tag plain mono">总计 {totalCount}</span>
              <span className="tag pass mono">放行 {passCount}</span>
              <span className="tag alarm mono">报警 {alarmCount}</span>
              <button
                type="button"
                className="btn ghost sm btn-outline-bad"
                onClick={requestPurgeSimulated}
              >
                <Trash2 size={14} aria-hidden="true" />
                清理演练
              </button>
              <button type="button" className="btn sm" onClick={onManualCapture}>
                <Camera size={14} aria-hidden="true" />
                抓拍
              </button>
            </>
          ) : activeTab === "storage" ? (
            <button
              type="button"
              className="btn ghost sm"
              disabled={storageLoading}
              onClick={onRefreshStorage}
            >
              <RefreshCw size={14} aria-hidden="true" />
              {storageLoading ? "刷新中…" : "刷新统计"}
            </button>
          ) : (
            <span className={`tag ${state.mes?.connected ? "pass" : state.mes?.enabled ? "warn" : "plain"} mono`}>
              {!state.mes?.enabled
                ? "MES 未启用"
                : state.mes?.connected
                  ? `MES 在线 · ${state.mes?.active_lot?.lot_id || "未绑Lot"}`
                  : `MES 离线 · 待传 ${state.mes?.outbox_counts?.pending ?? 0}`}
            </span>
          )}
        </div>
      </div>

      <div
        id="audit-tabpanel"
        role="tabpanel"
        aria-labelledby={`audit-tab-${activeTab}`}
        style={{ flex: 1, minHeight: 0, display: "flex", flexDirection: "column", overflow: "hidden" }}
      >
        {activeTab === "records" ? (
          <RecordsSubView
            cycles={cycles}
            evidence={evidence}
            events={events}
            eventsLoading={eventsLoading}
            eventsError={eventsError}
            selectedCycleId={selectedCycleId}
            filmstripItems={filmstripItems}
            activeSnapshot={activeSnapshot}
            token={token}
            flash={flash}
            onConfirm={onConfirm}
            onSelectCycle={onSelectCycle}
            onRetryEvents={onRetryEvents}
            onClearSelectedCycle={onClearSelectedCycle}
            onOpenSnapshot={onOpenSnapshot}
            onSaved={onSaved}
          />
        ) : activeTab === "storage" ? (
          <StorageManagerSubView
            state={state}
            models={models}
            datasetSummary={datasetSummary}
            storageOverview={storageOverview}
            storageLoading={storageLoading}
            storageError={storageError}
            isInventoryAvailable={isInventoryAvailable}
            token={token}
            flash={flash}
            onConfirm={onConfirm}
            onSaved={onSaved}
            onRefreshStorage={onRefreshStorage}
            onClearSelectedCycle={onClearSelectedCycle}
            onChangeSubTab={onChangeTab}
            onNavigate={onNavigate}
          />
        ) : (
          <MesOutboxPanel state={state} token={token} flash={flash} onUpdated={onSaved} />
        )}
      </div>
    </div>
  )
}

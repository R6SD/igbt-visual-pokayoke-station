import { AlertTriangle, Copy, Database, HardDrive, Lock, RefreshCw, ShieldAlert, Trash2 } from "lucide-react"
import { api } from "@/api/stationClient"
import { dateTimeOf, fmt, type Data } from "@/lib/station"
import {
  getClassCounts,
  sampleClassDefs,
  type AuditTab,
  type ConfirmDialogState,
  type EngineerModule,
  type EngineerSubTab,
} from "@/types/station"

export function StorageManagerSubView({
  state,
  models,
  datasetSummary,
  storageOverview,
  storageLoading,
  storageError,
  isInventoryAvailable,
  token,
  flash,
  onConfirm,
  onSaved,
  onRefreshStorage,
  onClearSelectedCycle,
  onChangeSubTab,
  onNavigate,
}: {
  state: Data
  models: Data[]
  datasetSummary: Data
  storageOverview: Data | null
  storageLoading: boolean
  storageError: string
  isInventoryAvailable: () => boolean
  token: string
  flash: (s: string) => void
  onConfirm: (dialog: ConfirmDialogState) => void
  onSaved: () => Promise<void>
  onRefreshStorage: () => void
  onClearSelectedCycle: () => void
  onChangeSubTab: (tab: AuditTab) => void
  onNavigate: (module: EngineerModule, subTab?: EngineerSubTab) => void
}) {
  const bdb = storageOverview?.business_db || {}
  const tables = bdb.tables || {}
  const ds = storageOverview?.training_dataset || {}
  const ma = storageOverview?.model_artifacts || {}
  const hasInventory = Boolean(storageOverview?.business_db && storageOverview.business_db.tables && !storageError)
  const formatInventoryCount = (value: unknown) =>
    typeof value === "number" && Number.isFinite(value) ? String(value) : "—"
  const classCounts = ds.class_counts || getClassCounts(datasetSummary)
  const activeModelVersion = ma.active_model_version || state.model_version || ""

  const sqliteTableItems = [
    { key: "cycles", name: "周期", count: hasInventory ? tables.cycles : undefined },
    { key: "events", name: "事件", count: hasInventory ? tables.events : undefined },
    { key: "evidence", name: "证据", count: hasInventory ? tables.evidence : undefined },
    { key: "configuration_history", name: "参数", count: hasInventory ? tables.configuration_history : undefined },
    { key: "model_registry", name: "模型", count: hasInventory ? tables.model_registry : undefined },
  ]

  const copyHash = (hash: string) => {
    navigator.clipboard
      .writeText(hash)
      .then(() => flash("已复制 SHA256"))
      .catch(() => flash("复制失败"))
  }

  const handleActivateModel = async (modelId: string, modelVer: string) => {
    try {
      await api<Data>(`/api/models/${encodeURIComponent(modelId)}/activate`, { method: "POST" }, token)
      flash(`已启用 ${modelVer}`)
      await onSaved()
    } catch (err) {
      flash(`切换失败：${err instanceof Error ? err.message : err}`)
    }
  }

  const requestDeleteModel = (m: Data) => {
    const modelId = String(m.model_id)
    const modelVer = String(m.model_version)
    onConfirm({
      title: "销毁模型版本",
      description: `确认永久销毁模型 ${m.model_name} (${modelVer}) 吗？`,
      consequences: ["删除数据库模型记录及磁盘权重目录", "运行中模型受保护不会被误删"],
      confirmLabel: "确认销毁",
      tone: "danger",
      onConfirm: async () => {
        try {
          await api<Data>(`/api/models/${encodeURIComponent(modelId)}`, { method: "DELETE" }, token)
          flash(`已销毁 ${modelVer}`)
          await onSaved()
        } catch (err) {
          flash(`销毁失败：${err instanceof Error ? err.message : err}`)
        }
      },
    })
  }

  const requestPurgeSimulated = () => {
    onConfirm({
      title: "清理演练周期",
      description: "确认清理全部演练周期（CYC_*）及对应事件与证据图片吗？",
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
          flash(`已清理 ${res.deleted_cycles ?? 0} 条演练周期`)
          await onSaved()
        } catch (err) {
          flash(`清理失败：${err instanceof Error ? err.message : err}`)
        }
      },
    })
  }

  const requestClearTrainingSamples = () => {
    const totalSamples = Number(ds.total_samples ?? datasetSummary.total_samples ?? 0)
    onConfirm({
      title: "清空训练样本",
      description: `确认清空全部 ${totalSamples} 张训练样本吗？`,
      confirmLabel: "确认清空",
      tone: "danger",
      onConfirm: async () => {
        try {
          await api<Data>("/api/dataset/clear", { method: "POST" }, token)
          flash("已清空训练样本")
          await onSaved()
        } catch (err) {
          flash(`清空失败：${err instanceof Error ? err.message : err}`)
        }
      },
    })
  }

  const requestDestroyAllBusiness = () => {
    if (!hasInventory) {
      flash("请先刷新统计")
      return
    }
    const cyclesText = formatInventoryCount(tables.cycles)
    const eventsText = formatInventoryCount(tables.events)
    const evidenceText = formatInventoryCount(tables.evidence)
    onConfirm({
      title: "重置业务数据库",
      description: "高危操作：永久清空全部检测周期、状态事件与磁盘证据快照，并执行 VACUUM 压缩。",
      consequences: [
        `删除 ${cyclesText} 条周期、${eventsText} 条事件与 ${evidenceText} 条证据`,
        "保留系统参数历史与模型版本库",
      ],
      confirmLabel: "确认销毁并压缩",
      tone: "danger",
      requireCheckLabel: "确认永久删除全部业务周期与证据快照",
      requiresInventory: true,
      onConfirm: async () => {
        if (!isInventoryAvailable()) {
          flash("存储统计已失效，已中止")
          return
        }
        try {
          const res = await api<Data>(
            "/api/cycles/purge",
            {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ scope: "all", confirm: true }),
            },
            token
          )
          onClearSelectedCycle()
          flash(`已清空 ${res.deleted_cycles ?? 0} 条周期并完成压缩`)
          await onSaved()
        } catch (err) {
          flash(`执行失败：${err instanceof Error ? err.message : err}`)
        }
      },
    })
  }

  return (
    <div className="storage-layout" aria-label="存储管理中心">
      {storageError && (
        <div className="auth-error" role="alert" style={{ justifyContent: "space-between" }}>
          <span className="inline-flex items-center gap-2">
            <AlertTriangle size={16} aria-hidden="true" />
            <span>统计获取失败：{storageError}</span>
          </span>
          <button
            type="button"
            className="btn ghost sm"
            disabled={storageLoading}
            onClick={onRefreshStorage}
          >
            <RefreshCw size={14} aria-hidden="true" />
            重试
          </button>
        </div>
      )}

      <div className="storage-arch-grid">
        <section
          className="panel storage-card"
          title={`${bdb.db_path || "data/station.db"} · ${bdb.evidence_dir || "data/evidence"}`}
        >
          <header className="panel-head">
            <h2 className="flex items-center gap-2">
              <HardDrive size={16} aria-hidden="true" />
              业务数据库
            </h2>
            <div className="right mono">
              {hasInventory ? `${fmt(bdb.db_size_kb, 1)} KB` : "—"}
            </div>
          </header>

          <div className="storage-metric-grid" aria-label="业务表行数">
            {sqliteTableItems.map((t) => (
              <div className="storage-metric-cell" key={t.key} title={t.key}>
                <b>{hasInventory ? (t.count ?? "—") : "—"}</b>
                <small>{t.name}</small>
              </div>
            ))}
          </div>

          <footer className="storage-card-foot">
            <button type="button" className="btn ghost sm" onClick={() => onChangeSubTab("records")}>
              周期记录
            </button>
          </footer>
        </section>

        <section
          className="panel storage-card"
          title={`${ds.dataset_dir || "data/dataset"} · ${ma.runs_dir || "data/runs/label_classifier"}`}
        >
          <header className="panel-head">
            <h2 className="flex items-center gap-2">
              <Database size={16} aria-hidden="true" />
              样本与模型库
            </h2>
            <div className="right mono">
              {`${fmt(ds.dataset_size_mb, 2)} MB`}
            </div>
          </header>

          <div className="storage-metric-grid" aria-label="类别切片数">
            {sampleClassDefs.map((c) => (
              <div className="storage-metric-cell" key={c.id}>
                <b>{classCounts[c.id] ?? 0}</b>
                <small>{c.short}</small>
              </div>
            ))}
          </div>

          <footer className="storage-card-foot">
            <button type="button" className="btn ghost sm" onClick={() => onNavigate("ai_studio", "collect")}>
              采集标注
            </button>
            <button type="button" className="btn sm" onClick={() => onNavigate("ai_studio", "train")}>
              训练部署
            </button>
          </footer>
        </section>
      </div>

      <section className="panel" aria-label="模型管理">
        <header className="panel-head">
          <h2>模型管理</h2>
          <div className="right">
            <span className="protected-lock-badge">
              <Lock size={14} aria-hidden="true" />
              运行模型受保护
            </span>
          </div>
        </header>

        <div style={{ overflowX: "auto" }}>
          <table className="grid-table">
            <thead>
              <tr>
                <th>模型版本</th>
                <th>状态</th>
                <th>操作</th>
              </tr>
            </thead>
            <tbody>
              {models.length > 0 ? (
                models.map((m) => {
                  const isActive = Boolean(activeModelVersion && m.model_version === activeModelVersion)
                  const rowTip = `${m.model_name} · SHA256: ${m.sha256 || "—"} · ${dateTimeOf(m.created_at_utc)}${m.notes ? ` · ${m.notes}` : ""}`
                  return (
                    <tr key={m.model_id} title={rowTip}>
                      <td className="mono" style={{ fontWeight: 600 }}>
                        {m.model_version}
                      </td>
                      <td>
                        {isActive ? (
                          <span className="protected-lock-badge">
                            <Lock size={14} aria-hidden="true" />
                            运行中
                          </span>
                        ) : (
                          <span className="tag plain">已归档</span>
                        )}
                      </td>
                      <td>
                        <div className="row-actions">
                          <button
                            type="button"
                            className="icon-btn"
                            onClick={() => copyHash(String(m.sha256 || ""))}
                            title="复制 SHA256"
                            aria-label={`复制 ${m.model_version} 哈希`}
                          >
                            <Copy size={14} aria-hidden="true" />
                          </button>
                          {!isActive && (
                            <>
                              <button
                                type="button"
                                className="btn ghost sm"
                                onClick={() => void handleActivateModel(String(m.model_id), String(m.model_version))}
                              >
                                启用
                              </button>
                              <button
                                type="button"
                                className="btn ghost sm btn-outline-bad"
                                onClick={() => requestDeleteModel(m)}
                              >
                                销毁
                              </button>
                            </>
                          )}
                        </div>
                      </td>
                    </tr>
                  )
                })
              ) : (
                <tr>
                  <td colSpan={3}>
                    <div className="empty">暂无模型</div>
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </section>

      <section className="panel" aria-label="数据清理">
        <header className="panel-head">
          <h2>数据清理</h2>
        </header>
        <div className="danger-action-grid">
          <div className="danger-action-card">
            <h3>清理演练周期</h3>
            <button
              type="button"
              className="btn ghost btn-outline-bad block"
              onClick={requestPurgeSimulated}
            >
              <Trash2 size={16} aria-hidden="true" />
              清理演练
            </button>
          </div>

          <div className="danger-action-card">
            <h3>清空训练样本</h3>
            <button
              type="button"
              className="btn ghost btn-outline-bad block"
              onClick={requestClearTrainingSamples}
            >
              <Trash2 size={16} aria-hidden="true" />
              清空样本
            </button>
          </div>

          <div className="danger-action-card severe">
            <h3>重置业务数据库</h3>
            <button
              type="button"
              className="btn btn-danger block"
              disabled={storageLoading || !hasInventory}
              onClick={requestDestroyAllBusiness}
            >
              <ShieldAlert size={16} aria-hidden="true" />
              {hasInventory ? "全量销毁并压缩" : "请先刷新统计"}
            </button>
          </div>
        </div>
      </section>
    </div>
  )
}

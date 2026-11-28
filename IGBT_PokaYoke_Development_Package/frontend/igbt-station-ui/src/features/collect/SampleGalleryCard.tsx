import { useEffect, useRef, useState } from "react"
import { Trash2 } from "lucide-react"
import { api, isAbortError } from "@/api/stationClient"
import { labelText, type Data } from "@/lib/station"
import {
  POLL_TIMEOUT_MS,
  sampleFilterOptions,
  type ConfirmDialogState,
  type SampleFilter,
} from "@/types/station"

export function SampleGalleryCard({
  mode,
  datasetSummary,
  counts,
  autoCapturedCount,
  externalReloadTick,
  token,
  flash,
  onRefresh,
  onStorageChanged,
  onConfirm,
  onRequestClearAllSamples,
}: {
  mode: "monitor" | "collect"
  datasetSummary: Data
  counts: Record<string, number>
  autoCapturedCount: number
  externalReloadTick: number
  token: string
  flash: (s: string) => void
  onRefresh: () => Promise<void>
  onStorageChanged: () => Promise<void>
  onConfirm: (dialog: ConfirmDialogState) => void
  onRequestClearAllSamples: () => void
}) {
  const [sampleFilter, setSampleFilter] = useState<SampleFilter>("")
  const [samplesLoadedFilter, setSamplesLoadedFilter] = useState<SampleFilter | null>(null)
  const [samples, setSamples] = useState<Data[]>([])
  const [samplesLoading, setSamplesLoading] = useState(false)
  const [selectedSampleIds, setSelectedSampleIds] = useState<string[]>([])
  const [localReloadTick, setLocalReloadTick] = useState(0)
  const [bulkBusy, setBulkBusy] = useState(false)

  const recentSamplesRef = useRef<Data[]>([])
  useEffect(() => {
    recentSamplesRef.current = Array.isArray(datasetSummary.recent_samples) ? datasetSummary.recent_samples : []
  }, [datasetSummary.recent_samples])

  const reloadSamples = () => {
    setLocalReloadTick((n) => n + 1)
  }

  useEffect(() => {
    if (mode !== "collect") return
    let cancelled = false
    const controller = new AbortController()
    const requestedFilter = sampleFilter
    const params = new URLSearchParams({ limit: "200" })
    if (requestedFilter) params.set("label", requestedFilter)
    const timer = window.setTimeout(async () => {
      if (cancelled) return
      setSamplesLoading(true)
      try {
        const res = await api<Data>(
          `/api/dataset/samples?${params.toString()}`,
          { signal: controller.signal },
          "",
          POLL_TIMEOUT_MS
        )
        if (cancelled) return
        const list: Data[] = Array.isArray(res)
          ? res
          : Array.isArray(res?.samples)
            ? res.samples
            : Array.isArray(res?.items)
              ? res.items
              : []
        setSamples(list)
        setSamplesLoadedFilter(requestedFilter)
        const validSet = new Set(list.map((s) => String(s.sample_id)))
        setSelectedSampleIds((prev) => prev.filter((id) => validSet.has(id)))
      } catch (err) {
        if (!cancelled && !isAbortError(err)) {
          const fallback = recentSamplesRef.current
          const filtered = requestedFilter ? fallback.filter((s) => s.label === requestedFilter) : fallback
          setSamples(filtered)
          setSamplesLoadedFilter(requestedFilter)
          const validSet = new Set(filtered.map((s) => String(s.sample_id)))
          setSelectedSampleIds((prev) => prev.filter((id) => validSet.has(id)))
        }
      } finally {
        if (!cancelled) setSamplesLoading(false)
      }
    }, 0)
    return () => {
      cancelled = true
      controller.abort()
      window.clearTimeout(timer)
    }
  }, [mode, sampleFilter, externalReloadTick, localReloadTick, datasetSummary.total_samples, autoCapturedCount])

  const samplesSynced = !samplesLoading && samplesLoadedFilter === sampleFilter
  const visibleSampleIds = samplesSynced ? samples.map((s) => String(s.sample_id)) : []
  const selectedIdSet = new Set(selectedSampleIds)
  const allVisibleSelected =
    samplesSynced && visibleSampleIds.length > 0 && visibleSampleIds.every((id) => selectedIdSet.has(id))
  const activeFilterLabel = sampleFilterOptions.find((o) => o.id === sampleFilter)?.label || "全部"

  const toggleSampleSelection = (sampleId: string) => {
    if (!samplesSynced) return
    setSelectedSampleIds((prev) =>
      prev.includes(sampleId) ? prev.filter((id) => id !== sampleId) : [...prev, sampleId]
    )
  }

  const toggleSelectAllVisible = () => {
    if (!samplesSynced) return
    setSelectedSampleIds(allVisibleSelected ? [] : visibleSampleIds)
  }

  const requestBatchDeleteSelected = () => {
    if (!samplesSynced) return
    const ids = [...selectedSampleIds]
    if (ids.length === 0) return
    onConfirm({
      title: "批量删除样本",
      description: `确认删除选中的 ${ids.length} 张样本吗？`,
      confirmLabel: `删除 ${ids.length} 张`,
      tone: "danger",
      onConfirm: async () => {
        setBulkBusy(true)
        try {
          const res = await api<Data>(
            "/api/dataset/batch_delete",
            {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ sample_ids: ids }),
            },
            token
          )
          setSelectedSampleIds([])
          flash(`已删除 ${res.deleted_count ?? ids.length} 张样本`)
          await onRefresh()
          reloadSamples()
          void onStorageChanged()
        } catch (err) {
          flash(`删除失败：${err instanceof Error ? err.message : err}`)
        } finally {
          setBulkBusy(false)
        }
      },
    })
  }

  const requestClearCurrentClass = () => {
    if (!samplesSynced) return
    if (!sampleFilter) {
      onRequestClearAllSamples()
      return
    }
    const classCount = Number(counts[sampleFilter] || samples.length || 0)
    if (classCount === 0) return flash("该类别暂无样本")
    onConfirm({
      title: `清空 ${activeFilterLabel}`,
      description: `确认清空 ${activeFilterLabel} 共 ${classCount} 张样本吗？`,
      confirmLabel: "确认清空",
      tone: "danger",
      onConfirm: async () => {
        setBulkBusy(true)
        try {
          const res = await api<Data>(
            "/api/dataset/batch_delete",
            {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ label: sampleFilter }),
            },
            token
          )
          setSelectedSampleIds([])
          flash(`已清空 ${res.deleted_count ?? classCount} 张样本`)
          await onRefresh()
          reloadSamples()
          void onStorageChanged()
        } catch (err) {
          flash(`清空失败：${err instanceof Error ? err.message : err}`)
        } finally {
          setBulkBusy(false)
        }
      },
    })
  }

  const handleChangeSampleLabel = async (sampleId: string, newLabel: string) => {
    try {
      await api(
        `/api/dataset/sample/${encodeURIComponent(sampleId)}`,
        {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ label: newLabel }),
        },
        token
      )
      flash(`已改为 ${labelText[newLabel] || newLabel}`)
      await onRefresh()
      reloadSamples()
    } catch (err) {
      flash(`修改失败：${err instanceof Error ? err.message : err}`)
    }
  }

  const requestDeleteSingleSample = (smp: Data) => {
    const sampleId = String(smp.sample_id)
    onConfirm({
      title: "删除样本",
      description: `确认删除样本 ${sampleId} 吗？`,
      confirmLabel: "删除",
      tone: "danger",
      onConfirm: async () => {
        try {
          await api(`/api/dataset/sample/${encodeURIComponent(sampleId)}`, { method: "DELETE" }, token)
          setSelectedSampleIds((prev) => prev.filter((id) => id !== sampleId))
          flash(`已删除 ${sampleId}`)
          await onRefresh()
          reloadSamples()
          void onStorageChanged()
        } catch (err) {
          flash(`删除失败：${err instanceof Error ? err.message : err}`)
        }
      },
    })
  }

  return (
    <section className="inspector-section">
      <div className="inspector-section-head">
        <h3>样本图库</h3>
        <span className="mono" style={{ fontSize: 14, color: "var(--ink-2)" }}>
          {!samplesSynced ? "加载中…" : `${samples.length} / ${datasetSummary.total_samples || 0}`}
        </span>
      </div>

      <div className="filter-chip-bar" role="group" aria-label="类别筛选">
        {sampleFilterOptions.map((opt) => {
          const cnt = opt.id === "" ? Number(datasetSummary.total_samples || 0) : Number(counts[opt.id] || 0)
          const active = sampleFilter === opt.id
          return (
            <button
              key={opt.id || "all"}
              type="button"
              aria-pressed={active}
              className={`filter-chip ${active ? "on" : ""}`}
              onClick={() => {
                setSampleFilter(opt.id)
                setSelectedSampleIds([])
              }}
            >
              <span>{opt.label}</span>
              <em>{cnt}</em>
            </button>
          )
        })}
      </div>

      <div className="sample-bulk-bar">
        <label className="check" style={{ fontSize: 14 }}>
          <input
            type="checkbox"
            checked={allVisibleSelected}
            disabled={!samplesSynced || samples.length === 0 || bulkBusy}
            onChange={toggleSelectAllVisible}
          />
          <span>{selectedSampleIds.length > 0 ? `已选 ${selectedSampleIds.length}` : "全选"}</span>
        </label>
        <div className="sample-bulk-actions">
          <button
            type="button"
            className="btn ghost sm btn-outline-bad"
            disabled={!samplesSynced || selectedSampleIds.length === 0 || bulkBusy}
            onClick={requestBatchDeleteSelected}
          >
            <Trash2 size={14} aria-hidden="true" />
            删除选中
          </button>
          <button
            type="button"
            className="btn ghost sm btn-outline-bad"
            disabled={!samplesSynced || samples.length === 0 || bulkBusy}
            onClick={requestClearCurrentClass}
          >
            {sampleFilter ? `清空${activeFilterLabel}` : "清空全部"}
          </button>
        </div>
      </div>

      {!samplesSynced ? (
        <div className="empty">加载中…</div>
      ) : samples.length > 0 ? (
        <div className="sample-grid">
          {samples.map((smp) => {
            const sid = String(smp.sample_id)
            const checked = selectedIdSet.has(sid)
            const tip = `${sid} · ${smp.physical_tube_id || "未分组"}`
            return (
              <div key={sid} className={`sample-thumb-card ${checked ? "selected" : ""}`} title={tip}>
                <label className="sample-thumb-check">
                  <input
                    type="checkbox"
                    checked={checked}
                    disabled={!samplesSynced || bulkBusy}
                    aria-label={`选择 ${sid}`}
                    onChange={() => toggleSampleSelection(sid)}
                  />
                </label>
                <img src={smp.image_url} alt={sid} loading="lazy" />
                <div className="sample-thumb-meta">
                  <select
                    aria-label={`类别 ${sid}`}
                    value={smp.label}
                    className="sample-label-select"
                    onChange={(e) => void handleChangeSampleLabel(sid, e.target.value)}
                  >
                    <option value="complete">完整</option>
                    <option value="crossed_out">已划除</option>
                    <option value="covered">已遮挡</option>
                    <option value="absent">已脱落</option>
                    <option value="unknown_challenge">挑战</option>
                  </select>
                  <button
                    type="button"
                    className="sample-del-btn"
                    onClick={() => requestDeleteSingleSample(smp)}
                  >
                    删除
                  </button>
                </div>
              </div>
            )
          })}
        </div>
      ) : (
        <div className="empty">暂无样本</div>
      )}
    </section>
  )
}

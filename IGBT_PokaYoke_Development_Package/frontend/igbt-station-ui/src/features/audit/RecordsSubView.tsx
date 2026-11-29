import { useState } from "react"
import { useAutoAnimate } from "@formkit/auto-animate/react"
import { AlertTriangle, RefreshCw } from "lucide-react"
import { api } from "@/api/stationClient"
import { Filmstrip, type FilmstripItem } from "@/components/Filmstrip"
import { OutcomeTag } from "@/components/StationModals"
import { dateTimeOf, human, pipeText, reasonOf, timeOf, type Data } from "@/lib/station"
import type { ConfirmDialogState, CycleFilter } from "@/types/station"

export function RecordsSubView({
  cycles,
  evidence,
  events,
  eventsLoading,
  eventsError,
  selectedCycleId,
  filmstripItems,
  activeSnapshot,
  token,
  flash,
  onConfirm,
  onSelectCycle,
  onRetryEvents,
  onClearSelectedCycle,
  onOpenSnapshot,
  onSaved,
}: {
  cycles: Data[]
  evidence: Data[]
  events: Data[]
  eventsLoading: boolean
  eventsError: string
  selectedCycleId: string
  filmstripItems: FilmstripItem[]
  activeSnapshot: FilmstripItem | null
  token: string
  flash: (s: string) => void
  onConfirm: (dialog: ConfirmDialogState) => void
  onSelectCycle: (cycleId: string) => void
  onRetryEvents: () => void
  onClearSelectedCycle: () => void
  onOpenSnapshot: (item: FilmstripItem) => void
  onSaved: () => Promise<void>
}) {
  const [filter, setFilter] = useState<CycleFilter>("ALL")
  const [tbodyRef] = useAutoAnimate<HTMLTableSectionElement>()

  const filteredCycles = cycles.filter((c) => {
    if (filter === "ALL") return true
    if (filter === "ALARM") return c.final_outcome === "ALARM" || c.final_outcome === "FAULT"
    return c.final_outcome === filter
  })

  const requestDeleteCycle = (cycleId: string) => {
    onConfirm({
      title: "删除周期",
      description: `确认永久删除周期 ${cycleId} 及其证据文件吗？`,
      confirmLabel: "删除",
      tone: "danger",
      onConfirm: async () => {
        try {
          await api<Data>(`/api/cycles/${encodeURIComponent(cycleId)}`, { method: "DELETE" }, token)
          if (selectedCycleId === cycleId) {
            onClearSelectedCycle()
          }
          flash(`已删除 ${cycleId}`)
          await onSaved()
        } catch (err) {
          flash(`删除失败：${err instanceof Error ? err.message : err}`)
        }
      },
    })
  }

  return (
    <div className="records-layout">
      <div className="records-filmstrip">
        <Filmstrip items={filmstripItems} selectedId={activeSnapshot?.id || selectedCycleId} onSelect={onOpenSnapshot} />
      </div>

      <div className="records-split">
        <section className="panel records-pane">
          <header className="panel-head">
            <h2>周期列表</h2>
            <span className="sub mono">{filteredCycles.length}</span>
            <div className="right">
              <div className="sim-bar" role="group" aria-label="判定筛选">
                {(
                  [
                    ["ALL", "全部"],
                    ["PASS", "放行"],
                    ["ALARM", "报警"],
                    ["VIEW_INVALID", "受阻"],
                  ] as [CycleFilter, string][]
                ).map(([val, lbl]) => (
                  <button
                    key={val}
                    type="button"
                    className={`sim-btn ${filter === val ? "busy" : ""}`}
                    onClick={() => setFilter(val)}
                  >
                    {lbl}
                  </button>
                ))}
              </div>
            </div>
          </header>
          <div className="records-scroll">
            <table className="grid-table records-table">
              <thead>
                <tr>
                  <th>周期编号</th>
                  <th>判定结果</th>
                  <th>操作</th>
                </tr>
              </thead>
              <tbody ref={tbodyRef}>
                {filteredCycles.length ? (
                  filteredCycles.map((row) => {
                    const imageEv = evidence.find((e) => e.cycle_id === row.cycle_id && e.kind !== "anomaly_video")
                    const videoEv = evidence.find((e) => e.cycle_id === row.cycle_id && e.kind === "anomaly_video")
                    const vMeta =
                      videoEv?.metadata && typeof videoEv.metadata === "object"
                        ? (videoEv.metadata as Data)
                        : null
                    const rowTip = `${pipeText(row.pipe_color)} · ${dateTimeOf(row.updated_at_utc)} · ${reasonOf(row.result_reason) || "—"}`
                    return (
                      <tr
                        key={row.cycle_id}
                        className={`click ${selectedCycleId === row.cycle_id ? "sel" : ""}`}
                        title={rowTip}
                        onClick={() => onSelectCycle(row.cycle_id)}
                      >
                        <td className="mono">{row.cycle_id}</td>
                        <td>
                          <div className="row-actions">
                            <OutcomeTag value={row.final_outcome} />
                            {videoEv?.url && <span className="tag plain">视频</span>}
                          </div>
                        </td>
                        <td>
                          <div className="row-actions">
                            <button
                              type="button"
                              className="btn ghost sm"
                              onClick={(e) => {
                                e.stopPropagation()
                                onOpenSnapshot({
                                  id: row.cycle_id,
                                  cycleId: row.cycle_id,
                                  outcome: row.final_outcome || "WAITING",
                                  url: imageEv?.url,
                                  videoUrl: videoEv?.url,
                                  videoCodec: typeof vMeta?.video_codec === "string" ? vMeta.video_codec : undefined,
                                  videoContainer:
                                    typeof vMeta?.video_container === "string" ? vMeta.video_container : undefined,
                                  videoMimeType: typeof videoEv?.mime_type === "string" ? videoEv.mime_type : undefined,
                                  videoFps: typeof vMeta?.video_fps === "number" ? vMeta.video_fps : undefined,
                                  videoSizeBytes:
                                    typeof vMeta?.size_bytes === "number" ? vMeta.size_bytes : undefined,
                                  timestamp: row.updated_at_utc || row.created_at_utc || "",
                                  kind: imageEv?.kind || videoEv?.kind,
                                  pipeColor: row.pipe_color,
                                  labelStatus: row.initial_label,
                                  reason: row.result_reason,
                                })
                              }}
                            >
                              {videoEv?.url ? "查看/视频" : "查看"}
                            </button>
                            <button
                              type="button"
                              className="btn ghost sm btn-outline-bad"
                              aria-label={`删除 ${row.cycle_id}`}
                              onClick={(e) => {
                                e.stopPropagation()
                                requestDeleteCycle(String(row.cycle_id))
                              }}
                            >
                              删除
                            </button>
                          </div>
                        </td>
                      </tr>
                    )
                  })
                ) : (
                  <tr>
                    <td colSpan={3}>
                      <div className="empty">暂无记录</div>
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </section>

        <section className="panel records-pane">
          <header className="panel-head">
            <h2>状态时间线</h2>
            <span className="sub mono">{selectedCycleId || ""}</span>
            <div className="right mono">
              {eventsLoading ? "加载中…" : `${events.length}`}
            </div>
          </header>
          <div className="records-scroll">
            {eventsLoading && events.length === 0 ? (
              <div className="empty">加载中…</div>
            ) : eventsError ? (
              <div className="panel-body">
                <div className="auth-error" role="alert">
                  <AlertTriangle size={16} aria-hidden="true" />
                  <span>{eventsError}</span>
                </div>
                <div>
                  <button type="button" className="btn ghost sm" onClick={onRetryEvents}>
                    <RefreshCw size={14} aria-hidden="true" />
                    重试
                  </button>
                </div>
              </div>
            ) : events.length ? (
              <ol className="timeline">
                {events.map((row) => (
                  <li key={row.event_id} title={reasonOf(row.reason) || undefined}>
                    <div className="row-main">
                      <b>{human(row.event_type)}</b>
                      <span>{`${human(row.state_before)} → ${human(row.state_after)}`}</span>
                    </div>
                    <time>{timeOf(row.created_at_utc)}</time>
                  </li>
                ))}
              </ol>
            ) : (
              <div className="empty">{selectedCycleId ? "暂无事件" : "选择左侧周期"}</div>
            )}
          </div>
        </section>
      </div>
    </div>
  )
}
